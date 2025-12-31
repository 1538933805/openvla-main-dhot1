"""
对应文件夹位置： openvla-main/vla-scripts/finetune.py
finetune.py

Simple script for parameter-efficient fine-tuning of OpenVLA models loaded through the HuggingFace AutoClasses, using
HuggingFace PEFT library for low-rank adaptation (LoRA).

Notes & Benchmarks:
    - Requires PEFT (`pip install peft==0.11.1`)
    - LoRA fine-tuning (see parameters below -- no quantization, LoRA rank = 32, target_modules = all-linear):
        + One 48 GB GPU can fit a Batch Size of 12
        + One 80 GB GPU can fit a Batch Size of 24

Run with:
    - [Single GPU]: python 3_finetune.py
    - [Single Node Multi-GPU (= $K) ]: torchrun --standalone --nnodes 1 --nproc-per-node $K 3_finetune.py

============================================================================
断点续训使用说明 (Resume Training from Checkpoint)
============================================================================
1. 默认每5步保存一次LoRA checkpoint (save_steps=5)
2. checkpoint保存位置: runs/{run_name}/lora_adapter/
3. 自动续训: resume_from_checkpoint="auto" 会自动检测并加载已有checkpoint
4. 手动续训: 设置 resume_from_checkpoint="path/to/lora_adapter" 和 resume_step=N

示例 - 从第100步继续训练:
    cfg.resume_from_checkpoint = "runs/openvla-7b+xxx/lora_adapter"
    cfg.resume_step = 100

LoRA保存模式说明:
    save_merged_model=True:  保存完整合并模型 (~15GB), 可直接加载推理
    save_merged_model=False: 只保存LoRA适配器 (~400MB), 推理时需先加载基础模型
============================================================================
"""

import os
import csv
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict

import draccus
import torch
import torch.distributed as dist
import tqdm
from accelerate import PartialState
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
from transformers import AutoConfig, AutoImageProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast

import wandb
from prismatic.models.backbones.llm.prompting import PurePromptBuilder, VicunaV15ChatPromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets import RLDSBatchTransform, RLDSDataset
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ============================================================================
# CSV日志记录器 - 用于记录训练过程中的loss等指标
# ============================================================================
class TrainingLogger:
    """训练日志记录器，将metrics保存到CSV文件，支持断点续训"""
    
    def __init__(self, log_dir: Path, resume: bool = False):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / "training_log.csv"
        self.fieldnames = ["step", "timestamp", "loss", "action_accuracy", "l1_loss", "learning_rate"]
        self.logs: List[Dict] = []
        
        if resume and self.csv_path.exists():
            # 断点续训：读取已有的日志
            self._load_existing_logs()
            print(f"[Logger] Loaded {len(self.logs)} existing log entries from: {self.csv_path}")
        else:
            # 新训练：创建新的CSV文件
            self._init_csv()
            print(f"[Logger] Created new training log at: {self.csv_path}")
    
    def _init_csv(self):
        """初始化CSV文件，写入表头"""
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()
    
    def _load_existing_logs(self):
        """加载已有的CSV日志"""
        try:
            with open(self.csv_path, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # 转换数据类型
                    log_entry = {
                        "step": int(row["step"]),
                        "timestamp": row["timestamp"],
                        "loss": float(row["loss"]),
                        "action_accuracy": float(row["action_accuracy"]),
                        "l1_loss": float(row["l1_loss"]),
                        "learning_rate": float(row["learning_rate"])
                    }
                    self.logs.append(log_entry)
        except Exception as e:
            print(f"[Logger] Warning: Failed to load existing logs: {e}")
            self._init_csv()
    
    def log(self, step: int, loss: float, action_accuracy: float, l1_loss: float, learning_rate: float):
        """记录一条训练日志"""
        log_entry = {
            "step": step,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "loss": round(loss, 6),
            "action_accuracy": round(action_accuracy, 6),
            "l1_loss": round(l1_loss, 6),
            "learning_rate": learning_rate
        }
        self.logs.append(log_entry)
        
        # 追加写入CSV
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(log_entry)
    
    def get_last_step(self) -> int:
        """获取最后一步的step数，用于自动resume"""
        if not self.logs:
            return 0
        return self.logs[-1]["step"]
    
    def get_summary(self) -> str:
        """获取训练摘要"""
        if not self.logs:
            return "No training logs yet."
        
        recent_logs = self.logs[-10:]  # 最近10条
        avg_loss = sum(log["loss"] for log in recent_logs) / len(recent_logs)
        avg_acc = sum(log["action_accuracy"] for log in recent_logs) / len(recent_logs)
        
        return f"Total steps: {len(self.logs)}, Recent avg loss: {avg_loss:.4f}, Recent avg acc: {avg_acc:.4f}"


# ============ 手动设置项目根目录 ============
PROJECT_ROOT = Path("D:/0_Projects_2025/_1_openvla-oft/openvla-main")
DATA_ROOT_DIR: Path = PROJECT_ROOT / "_datasets/_DHOT"          # 数据集目录
DATASET_NAME: str = "_teach1_dataset_tfrecord"                  # Name of fine-tuning dataset
# DATASET_NAME: str = "dhot_asu_merged"                           # Name of fine-tuning dataset
# ==========================================


# ============================================================================
# 自动注册新数据集到OXE配置
# ============================================================================
def auto_register_dataset_to_oxe(dataset_name: str, data_root_dir: Path) -> bool:
    """
    自动检测并注册新数据集到OXE配置文件。
    
    如果数据集未在OXE中注册，会自动：
    1. 在 configs.py 中添加数据集配置
    2. 在 transforms.py 中添加转换函数映射
    
    Args:
        dataset_name: 数据集名称
        data_root_dir: 数据集根目录
    
    Returns:
        True 如果已注册或成功注册，False 如果失败
    """
    from prismatic.vla.datasets.rlds.oxe.configs import OXE_DATASET_CONFIGS
    from prismatic.vla.datasets.rlds.oxe.transforms import OXE_STANDARDIZATION_TRANSFORMS
    
    # 检查是否已注册
    if dataset_name in OXE_DATASET_CONFIGS:
        print(f"[OK] Dataset '{dataset_name}' is already registered in OXE config")
        return True
    
    print(f"[WARN] Dataset '{dataset_name}' not registered in OXE, attempting auto-registration...")
    
    # 查找数据集目录
    dataset_path = data_root_dir / dataset_name
    if not dataset_path.exists():
        print(f"[ERROR] Dataset directory not found: {dataset_path}")
        return False
    
    # 查找版本目录和features.json
    versions = [d for d in dataset_path.iterdir() if d.is_dir()]
    if not versions:
        print(f"[ERROR] No version directory found: {dataset_path}")
        return False
    
    version_dir = versions[0]
    features_file = version_dir / "features.json"
    if not features_file.exists():
        print(f"[ERROR] features.json not found: {features_file}")
        return False
    
    # 读取features.json分析数据集结构
    import json
    with open(features_file, 'r') as f:
        features = json.load(f)
    
    # 动态添加到配置字典（运行时注册）
    from prismatic.vla.datasets.rlds.oxe.configs import ActionEncoding, StateEncoding
    
    # 默认配置（适用于大多数简单数据集）
    new_config = {
        "image_obs_keys": {"primary": "image", "secondary": None, "wrist": None},
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": [None, None, None, None, None, None, None, None],
        "state_encoding": StateEncoding.NONE,
        "action_encoding": ActionEncoding.EEF_POS,
    }
    
    # 注册到运行时配置
    OXE_DATASET_CONFIGS[dataset_name] = new_config
    OXE_STANDARDIZATION_TRANSFORMS[dataset_name] = None  # 无需额外转换
    
    print(f"[OK] Auto-registered dataset '{dataset_name}' at runtime")
    print(f"     Config: image_obs_keys={{primary: 'image'}}, action_encoding=EEF_POS")
    print(f"")
    print(f"     [NOTE] This is a temporary registration. For permanent config, edit:")
    print(f"     - prismatic/vla/datasets/rlds/oxe/configs.py")
    print(f"     - prismatic/vla/datasets/rlds/oxe/transforms.py")
    
    return True


# # === Utilities ===
# # fmt: off
# def create_vision_transform(vla: nn.Module, input_size: int) -> Callable[[Image.Image], torch.Tensor]:
#     """Gets image transform for the vision encoder."""
#     data_cfg = timm.data.resolve_model_data_config(vla.vision_backbone)
#     data_cfg["input_size"] = (3, input_size, input_size)
#     return timm.data.create_transform(
#         input_size=data_cfg["input_size"],
#         interpolation=data_cfg["interpolation"],
#         mean=data_cfg["mean"],
#         std=data_cfg["std"],
#         crop_pct=1.0,           # Set to 1.0 to disable cropping
#         crop_mode="center",     # Default crop mode --> no-op when `crop_pct == 1.0`
#         is_training=False,      # Disable image_aug when loading transform; handled by RLDS dataloader
#     )
#
# # fmt: on


@dataclass
class FinetuneConfig:
    # fmt: off
    vla_path: str = "openvla/openvla-7b"                            # Path to OpenVLA model (on HuggingFace Hub)

    # ==================================================================================
    # 数据集配置说明
    # ==================================================================================
    # data_root_dir: 数据集的父目录（包含数据集文件夹的目录）
    # dataset_name: 数据集文件夹名称
    # 
    # 例如数据集路径为: D:/project/_datasets/_DHOT/_teach1_dataset_tfrecord/0.1.0/
    # 则设置为:
    #   data_root_dir = Path("D:/project/_datasets/_DHOT")
    #   dataset_name = "_teach1_dataset_tfrecord"
    #
    # ⚠ 新数据集注册说明：
    # 如果使用新的自定义数据集，需要在OXE配置中注册（本脚本会自动尝试注册）。
    # 如需手动注册或自定义配置，请编辑以下两个文件：
    #   1. prismatic/vla/datasets/rlds/oxe/configs.py - 添加数据集配置
    #      示例:
    #      "your_dataset_name": {
    #          "image_obs_keys": {"primary": "image", "secondary": None, "wrist": None},
    #          "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
    #          "state_obs_keys": [None, None, None, None, None, None, None, None],
    #          "state_encoding": StateEncoding.NONE,
    #          "action_encoding": ActionEncoding.EEF_POS,
    #      },
    #
    #   2. prismatic/vla/datasets/rlds/oxe/transforms.py - 添加转换函数
    #      示例:
    #      "your_dataset_name": None,  # None表示数据已是标准格式，无需转换
    # ==================================================================================
    
    # Directory Paths - 使用动态获取的项目路径
    data_root_dir: Path = PROJECT_ROOT / DATA_ROOT_DIR              # 数据集目录
    dataset_name: str = DATASET_NAME                                # Name of fine-tuning dataset
    run_root_dir: Path = PROJECT_ROOT / "runs"                      # Path to directory to store logs & checkpoints
    adapter_tmp_dir: Path = Path("adapter-tmp")                     # Temporary directory for LoRA weights before fusing

    # Fine-tuning Parameters
    # 手动降低batch_size，防止显存溢出（默认16）
    batch_size: int = 1                                            # Fine-tuning batch size
    max_steps: int = 200_000                                        # Max number of fine-tuning steps
    save_steps: int = 2                                             # 每隔多少步保存一次checkpoint（设小一点方便断点续训）
    learning_rate: float = 5e-4                                     # Fine-tuning learning rate
    grad_accumulation_steps: int = 1                                # Gradient accumulation steps
    image_aug: bool = True                                          # Whether to train with image augmentations
    shuffle_buffer_size: int = 100_000                              # Dataloader shuffle buffer size (can reduce if OOM)
    save_latest_checkpoint_only: bool = True                        # Whether to save only one checkpoint per run and
                                                                    #   continually overwrite the latest checkpoint
                                                                    #   (If False, saves all checkpoints)
    
    # ==================================================================================
    # 断点续训配置
    # ==================================================================================
    # resume_from_checkpoint: 从指定的LoRA checkpoint恢复训练
    #   - None: 从头开始训练
    #   - "auto": 自动从run_dir/lora_adapter加载（如果存在）
    #   - "path/to/lora_adapter": 指定LoRA适配器路径
    # resume_step: 恢复训练的起始步数（用于日志和保存）
    #   - -1 或 "auto": 自动从CSV日志读取最后的step
    #   - 0: 从头开始计数
    #   - N (正整数): 从第N步开始
    # ==================================================================================
    resume_from_checkpoint: Optional[str] = "auto"                  # None/"auto"/具体路径
    resume_step: int = -1                                           # -1=自动从CSV读取, 0=从头, N=指定步数

    # LoRA Arguments
    use_lora: bool = True                                           # Whether to use LoRA fine-tuning
    lora_rank: int = 32                                             # Rank of LoRA weight matrix
    lora_dropout: float = 0.0                                       # Dropout applied to LoRA weights
    use_quantization: bool = False                                  # Whether to 4-bit quantize VLA for LoRA fine-tuning
                                                                    #   => CAUTION: Reduces memory but hurts performance
    
    # ==================================================================================
    # LoRA 保存方式说明
    # ==================================================================================
    # save_merged_model=True:  保存合并后的完整模型 (~15GB)，推理时直接加载
    # save_merged_model=False: 只保存LoRA适配器 (~400MB)，推理时需要先加载基础模型再加载适配器
    #
    # 推理时加载LoRA适配器的代码示例:
    #   from peft import PeftModel
    #   base_model = AutoModelForVision2Seq.from_pretrained("openvla/openvla-7b", ...)
    #   model = PeftModel.from_pretrained(base_model, "path/to/lora_adapter")
    # ==================================================================================
    save_merged_model: bool = False                                 # True=保存完整模型(~15GB), False=只保存LoRA适配器(~400MB)

    # Tracking Parameters
    wandb_project: str = "openvla"                                  # Name of W&B project to log to (use default!)
    wandb_entity: Optional[str] = None                              # 设为None使用自己的账号，或设为你的wandb用户名
    use_wandb: bool = False                                         # 是否启用wandb日志（设为False禁用）
    run_id_note: Optional[str] = None                               # Extra note for logging, Weights & Biases

    # fmt: on


@draccus.wrap()
def finetune(cfg: FinetuneConfig) -> None:
    print(f"Fine-tuning OpenVLA Model `{cfg.vla_path}` on `{cfg.dataset_name}`")

    # [自动注册] 检查并自动注册新数据集到OXE配置
    if not auto_register_dataset_to_oxe(cfg.dataset_name, cfg.data_root_dir):
        raise RuntimeError(f"无法注册数据集 '{cfg.dataset_name}'，请检查数据集路径和格式")

    # [Validate] Ensure GPU Available & Set Device / Distributed Context
    assert torch.cuda.is_available(), "Fine-tuning assumes at least one GPU is available!"
    
    # 检查是否为分布式训练环境
    use_ddp = dist.is_initialized() or ("WORLD_SIZE" in os.environ and int(os.environ.get("WORLD_SIZE", 1)) > 1)
    
    if use_ddp:
        distributed_state = PartialState()
        device_id = distributed_state.local_process_index
        is_main_process = distributed_state.is_main_process
    else:
        # 单GPU模式
        device_id = 0
        is_main_process = True
        distributed_state = None
        print("Running in single GPU mode (no DDP)")
    
    torch.cuda.set_device(device_id)
    torch.cuda.empty_cache()

    # Configure Unique Experiment ID & Log Directory
    exp_id = (
        f"{cfg.vla_path.split('/')[-1]}+{cfg.dataset_name}"
        f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}"
    )
    if cfg.use_lora:
        exp_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
    if cfg.use_quantization:
        exp_id += "+q-4bit"
    if cfg.run_id_note is not None:
        exp_id += f"--{cfg.run_id_note}"
    if cfg.image_aug:
        exp_id += "--image_aug"

    # Start =>> Build Directories
    run_dir, adapter_dir = cfg.run_root_dir / exp_id, cfg.adapter_tmp_dir / exp_id
    os.makedirs(run_dir, exist_ok=True)

    # Quantization Config =>> only if LoRA fine-tuning
    quantization_config = None
    if cfg.use_quantization:
        assert cfg.use_lora, "Quantized training only supported for LoRA fine-tuning!"
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )

    # Register OpenVLA model to HF Auto Classes (not needed if the model is on HF Hub)
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    # Load OpenVLA Processor and Model using HF AutoClasses
    processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.vla_path,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    # Device Placement =>> note that BitsAndBytes automatically handles for quantized training
    if cfg.use_quantization:
        vla = prepare_model_for_kbit_training(vla)
    else:
        vla = vla.to(device_id)

    # [LoRA] Wrap Model w/ PEFT `LoraConfig` =>> by default we set `target_modules=all-linear`
    # 用于追踪是否实际加载了已有的LoRA（用于CSV日志的resume判断）
    actually_resumed_from_lora = False
    
    if cfg.use_lora:
        # 检查是否需要从checkpoint恢复
        resume_path = None
        if cfg.resume_from_checkpoint == "auto":
            # 自动检测是否存在已保存的LoRA适配器
            auto_resume_path = run_dir / "lora_adapter"
            if auto_resume_path.exists():
                resume_path = auto_resume_path
                print(f"[Resume] Found existing LoRA adapter at: {resume_path}")
        elif cfg.resume_from_checkpoint is not None:
            resume_path = Path(cfg.resume_from_checkpoint)
            if not resume_path.exists():
                print(f"[WARN] Specified checkpoint not found: {resume_path}, starting from scratch")
                resume_path = None
        
        if resume_path is not None:
            # 从已有的LoRA checkpoint恢复
            print(f"[Resume] Loading LoRA weights from: {resume_path}")
            vla = PeftModel.from_pretrained(vla, resume_path, is_trainable=True)
            actually_resumed_from_lora = True  # 标记实际加载了LoRA
            print(f"[Resume] Successfully loaded LoRA adapter (step will be auto-detected from CSV)")
        else:
            # 从头开始训练，创建新的LoRA配置
            print("[Train] Starting fresh LoRA training...")
            lora_config = LoraConfig(
                r=cfg.lora_rank,
                lora_alpha=min(cfg.lora_rank, 16),
                lora_dropout=cfg.lora_dropout,
                target_modules="all-linear",
                init_lora_weights="gaussian",
            )
            vla = get_peft_model(vla, lora_config)
        
        vla.print_trainable_parameters()

    # Wrap VLA in PyTorch DDP Wrapper for Multi-GPU Training (only if distributed)
    if use_ddp:
        vla = DDP(vla, device_ids=[device_id], find_unused_parameters=True, gradient_as_bucket_view=True)

    # Create Optimizer =>> note that we default to a simple constant learning rate!
    trainable_params = [param for param in vla.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate)

    # Create Action Tokenizer
    action_tokenizer = ActionTokenizer(processor.tokenizer)

    # Load Fine-tuning Dataset =>> note that we use an RLDS-formatted dataset following Open X-Embodiment by default.
    #   =>> If you want to use a non-RLDS dataset (e.g., a standard PyTorch Dataset) see the following commented block.
    #   =>> Note that our training code does not loop over epochs because the RLDS loader does this implicitly; if using
    #       your own Dataset, make sure to add the appropriate logic to the training loop!
    #
    # ---
    # from prismatic.vla.datasets import DummyDataset
    #
    # vla_dataset = DummyDataset(
    #     action_tokenizer,
    #     processor.tokenizer,
    #     image_transform=processor.image_processor.apply_transform,
    #     prompt_builder_fn=PurePromptBuilder if "v01" not in cfg.vla_path else VicunaV15ChatPromptBuilder,
    # )
    # ---
    batch_transform = RLDSBatchTransform(
        action_tokenizer,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder if "v01" not in cfg.vla_path else VicunaV15ChatPromptBuilder,
    )
    vla_dataset = RLDSDataset(
        cfg.data_root_dir,
        cfg.dataset_name,
        batch_transform,
        resize_resolution=tuple(vla.module.config.image_sizes if use_ddp else vla.config.image_sizes),
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=cfg.image_aug,
    )

    # [Important] Save Dataset Statistics =>> used to de-normalize actions for inference!
    if is_main_process:
        save_dataset_statistics(vla_dataset.dataset_statistics, run_dir)

    # Create Collator and DataLoader
    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )
    dataloader = DataLoader(
        vla_dataset,
        batch_size=cfg.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,  # Important =>> Set to 0 if using RLDS; TFDS rolls its own parallelism!
    )

    # Initialize Logging =>> W&B
    if is_main_process and cfg.use_wandb:
        wandb.init(entity=cfg.wandb_entity, project=cfg.wandb_project, name=f"ft+{exp_id}")

    # Initialize CSV Logger (支持断点续训)
    csv_logger = None
    start_step = cfg.resume_step  # 默认使用配置中的值
    
    if is_main_process:
        # 修复：使用actually_resumed_from_lora判断是否真的加载了LoRA，而不是只看resume_step
        resume_training = actually_resumed_from_lora or (cfg.resume_from_checkpoint is not None and cfg.resume_step > 0)
        csv_logger = TrainingLogger(run_dir, resume=resume_training)
        
        # 自动设置resume_step：当resume_step=-1时，从CSV日志读取最后的step
        if cfg.resume_step < 0 and actually_resumed_from_lora:
            last_step = csv_logger.get_last_step()
            if last_step > 0:
                start_step = last_step
                print(f"[Resume] Auto-detected last step from CSV: {start_step}")
            else:
                start_step = 0
                print(f"[Resume] No previous steps found in CSV, starting from 0")
        elif cfg.resume_step >= 0:
            start_step = cfg.resume_step

    # Deque to store recent train metrics (used for computing smoothened metrics for gradient accumulation)
    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_action_accuracies = deque(maxlen=cfg.grad_accumulation_steps)
    recent_l1_losses = deque(maxlen=cfg.grad_accumulation_steps)

    # Train!
    print(f"\n{'='*60}")
    print(f"Training Configuration:")
    print(f"  - Start step: {start_step}")
    print(f"  - Max steps: {cfg.max_steps}")
    print(f"  - Save every: {cfg.save_steps} steps")
    print(f"  - Save mode: {'LoRA only (~400MB)' if not cfg.save_merged_model else 'Merged model (~15GB)'}")
    print(f"  - CSV log: {run_dir / 'training_log.csv'}")
    print(f"{'='*60}\n")
    
    with tqdm.tqdm(total=cfg.max_steps, initial=start_step, leave=False) as progress:
        vla.train()
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(dataloader):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output: CausalLMOutputWithPast = vla(
                    input_ids=batch["input_ids"].to(device_id),
                    attention_mask=batch["attention_mask"].to(device_id),
                    pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device_id),
                    labels=batch["labels"],
                )
                loss = output.loss

            # Normalize loss to account for gradient accumulation
            normalized_loss = loss / cfg.grad_accumulation_steps

            # Backward pass
            normalized_loss.backward()

            # Compute Accuracy and L1 Loss for Logging
            action_logits = output.logits[:, (vla.module if use_ddp else vla).vision_backbone.featurizer.patch_embed.num_patches : -1]
            action_preds = action_logits.argmax(dim=2)
            action_gt = batch["labels"][:, 1:].to(action_preds.device)
            mask = action_gt > action_tokenizer.action_token_begin_idx

            # Compute Accuracy
            correct_preds = (action_preds == action_gt) & mask
            action_accuracy = correct_preds.sum().float() / mask.sum().float()

            # Compute L1 Loss on Predicted (Continuous) Actions
            continuous_actions_pred = torch.tensor(
                action_tokenizer.decode_token_ids_to_actions(action_preds[mask].cpu().numpy())
            )
            continuous_actions_gt = torch.tensor(
                action_tokenizer.decode_token_ids_to_actions(action_gt[mask].cpu().numpy())
            )
            action_l1_loss = torch.nn.functional.l1_loss(continuous_actions_pred, continuous_actions_gt)

            # Store recent train metrics
            recent_losses.append(loss.item())
            recent_action_accuracies.append(action_accuracy.item())
            recent_l1_losses.append(action_l1_loss.item())

            # Compute gradient step index (加上起始步数)
            gradient_step_idx = (batch_idx // cfg.grad_accumulation_steps) + start_step

            # Compute smoothened train metrics
            #   =>> Equal to current step metrics when not using gradient accumulation
            #   =>> Otherwise, equal to the average of metrics observed over micro-batches used for gradient accumulation
            smoothened_loss = sum(recent_losses) / len(recent_losses)
            smoothened_action_accuracy = sum(recent_action_accuracies) / len(recent_action_accuracies)
            smoothened_l1_loss = sum(recent_l1_losses) / len(recent_l1_losses)

            # Push Metrics to W&B (every 10 gradient steps)
            if is_main_process and cfg.use_wandb and gradient_step_idx % 10 == 0:
                wandb.log(
                    {
                        "train_loss": smoothened_loss,
                        "action_accuracy": smoothened_action_accuracy,
                        "l1_loss": smoothened_l1_loss,
                    },
                    step=gradient_step_idx,
                )
            
            # Log to CSV (every gradient step)
            if is_main_process and csv_logger is not None and (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                csv_logger.log(
                    step=gradient_step_idx,
                    loss=smoothened_loss,
                    action_accuracy=smoothened_action_accuracy,
                    l1_loss=smoothened_l1_loss,
                    learning_rate=cfg.learning_rate
                )
                # 每10步打印一次训练状态
                if gradient_step_idx % 10 == 0:
                    print(f"[Step {gradient_step_idx}] Loss: {smoothened_loss:.4f}, Acc: {smoothened_action_accuracy:.4f}, L1: {smoothened_l1_loss:.4f}")

            # Optimizer Step
            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                progress.update()

            # Save Model Checkpoint =>> by default, only keeps the latest checkpoint, continually overwriting it!
            if gradient_step_idx > 0 and gradient_step_idx % cfg.save_steps == 0:
                if is_main_process:
                    print(f"Saving Model Checkpoint for Step {gradient_step_idx}")

                    # If LoRA, we first save adapter weights, then merge into full model; otherwise, default save!
                    save_dir = adapter_dir if cfg.use_lora else run_dir

                    # Save Processor & Weights
                    processor.save_pretrained(run_dir)
                    (vla.module if use_ddp else vla).save_pretrained(save_dir)

                # Wait for processor and adapter weights to be saved by main process
                if use_ddp:
                    dist.barrier()

                if cfg.use_lora:
                    if cfg.save_merged_model:
                        # 方式1: 合并LoRA到基础模型，保存完整模型 (~15GB)
                        base_vla = AutoModelForVision2Seq.from_pretrained(
                            cfg.vla_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
                        )
                        merged_vla = PeftModel.from_pretrained(base_vla, adapter_dir)
                        merged_vla = merged_vla.merge_and_unload()
                        if is_main_process:
                            if cfg.save_latest_checkpoint_only:
                                merged_vla.save_pretrained(run_dir)
                                print(f"Saved MERGED Model for Step {gradient_step_idx} at: {run_dir}")
                            else:
                                checkpoint_dir = Path(str(run_dir) + f"--{gradient_step_idx}_chkpt")
                                os.makedirs(checkpoint_dir, exist_ok=True)
                                save_dataset_statistics(vla_dataset.dataset_statistics, checkpoint_dir)
                                processor.save_pretrained(checkpoint_dir)
                                merged_vla.save_pretrained(checkpoint_dir)
                                print(f"Saved MERGED Model for Step {gradient_step_idx} at: {checkpoint_dir}")
                    else:
                        # 方式2: 只保存LoRA适配器 (~400MB)，类似AI绘画的LoRA
                        if is_main_process:
                            # LoRA适配器已经在上面保存到adapter_dir了，这里复制到run_dir
                            lora_save_dir = run_dir / "lora_adapter"
                            if cfg.save_latest_checkpoint_only:
                                import shutil
                                if lora_save_dir.exists():
                                    shutil.rmtree(lora_save_dir)
                                shutil.copytree(adapter_dir, lora_save_dir)
                                print(f"Saved LoRA Adapter for Step {gradient_step_idx} at: {lora_save_dir}")
                                print(f"  -> Adapter size: ~400MB (vs ~15GB for merged model)")
                                print(f"  -> To load: PeftModel.from_pretrained(base_model, '{lora_save_dir}')")
                            else:
                                checkpoint_dir = Path(str(run_dir) + f"--{gradient_step_idx}_chkpt")
                                lora_save_dir = checkpoint_dir / "lora_adapter"
                                os.makedirs(checkpoint_dir, exist_ok=True)
                                save_dataset_statistics(vla_dataset.dataset_statistics, checkpoint_dir)
                                processor.save_pretrained(checkpoint_dir)
                                shutil.copytree(adapter_dir, lora_save_dir)
                                print(f"Saved LoRA Adapter for Step {gradient_step_idx} at: {lora_save_dir}")

                # Block on Main Process Checkpointing
                if use_ddp:
                    dist.barrier()

            # Stop training when max_steps is reached
            if gradient_step_idx == cfg.max_steps:
                print(f"Max step {cfg.max_steps} reached! Stopping training...")
                break


if __name__ == "__main__":
    finetune()






""" 一些问题解答1
好问题！让我帮你分析代码，回答这些问题： 

Read [](file:///d%3A/0_Projects_2025/_1_openvla-oft/openvla-main/_%E4%B8%AA%E4%BA%BA1_start1/3_finetune.py#80-80), lines 80 to 120

Read [](file:///d%3A/0_Projects_2025/_1_openvla-oft/openvla-main/_%E4%B8%AA%E4%BA%BA1_start1/3_finetune.py#340-340), lines 340 to 395

Read [](file:///d%3A/0_Projects_2025/_1_openvla-oft/openvla-main/_%E4%B8%AA%E4%BA%BA1_start1/1_getting_started.py)

Read [](file:///d%3A/0_Projects_2025/_1_openvla-oft/openvla-main/vla-scripts/deploy.py#1-1), lines 1 to 100

现在我来详细回答你的问题：

---

## 1. Fine-tune 的模型是什么？

**是的，使用的是 LoRA (Low-Rank Adaptation) 微调**。根据配置：

```python
use_lora: bool = True              # 启用LoRA
lora_rank: int = 32                # LoRA秩
```

从训练输出可以看到：
```
trainable params: 110,828,288 || all params: 7,652,065,472 || trainable%: 1.4483
```
- 总参数：~7.6B（完整的OpenVLA-7B）
- 可训练参数：~110M（只有 **1.45%**，这就是LoRA层）

---

## 2. LoRA 模型有多大？

**LoRA适配器本身非常小：约 400-500MB**

但代码会将 LoRA **合并**到基础模型中保存，所以最终保存的是完整模型（~15GB）。

保存逻辑在 3_finetune.py#L358-L368：
```python
# 先保存LoRA适配器到临时目录
(vla.module if use_ddp else vla).save_pretrained(adapter_dir)  # adapter-tmp/

# 然后合并到基础模型
base_vla = AutoModelForVision2Seq.from_pretrained(cfg.vla_path, ...)
merged_vla = PeftModel.from_pretrained(base_vla, adapter_dir)
merged_vla = merged_vla.merge_and_unload()  # 合并权重

# 最终保存合并后的完整模型
merged_vla.save_pretrained(run_dir)
```

---

## 3. 模型会存放到哪里？

根据配置：
```python
run_root_dir: Path = PROJECT_ROOT / "runs"
adapter_tmp_dir: Path = Path("adapter-tmp")
```

**保存位置**：
```
D:\0_Projects_2025\_1_openvla-oft\openvla-main\
├── runs\
│   └── openvla-7b+_teach1_dataset_tfrecord+b1+lr-0.0005+lora-r32+dropout-0.0--image_aug\
│       ├── config.json           # 模型配置
│       ├── model-*.safetensors   # 合并后的完整模型权重
│       ├── dataset_statistics.json  # 数据集统计（用于动作反归一化）
│       └── ...
└── adapter-tmp\                   # 临时LoRA适配器（保存后可删除）
```

---

## 4. 用微调模型做预测的代码在哪？

有两个可用的推理代码：

### 方式一：1_getting_started.py
简单直接的推理，只需修改模型路径：

```python
# 原来加载预训练模型
vla = AutoModelForVision2Seq.from_pretrained("openvla/openvla-7b", ...)

# 改为加载你微调后的模型
vla = AutoModelForVision2Seq.from_pretrained(
    "D:/0_Projects_2025/_1_openvla-oft/openvla-main/runs/openvla-7b+...",  # 你的checkpoint路径
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
).to("cuda:0")

# 然后预测
action = vla.predict_action(**inputs, unnorm_key="asu_table_top_converted_externally_to_rlds", ...)
```

### 方式二：deploy.py
提供 REST API 服务器：
```bash
python vla-scripts/deploy.py --openvla_path "runs/openvla-7b+..." 
```

---

## 总结表格

| 项目 | 内容 |
|------|------|
| 微调方式 | LoRA (rank=32) |
| 可训练参数 | ~110M (1.45%) |
| LoRA适配器大小 | ~400-500MB |
| 最终保存大小 | ~15GB（合并后的完整模型） |
| 保存路径 | `runs/openvla-7b+{dataset}+...` |
| 推理代码 | 1_getting_started.py 或 deploy.py |
"""