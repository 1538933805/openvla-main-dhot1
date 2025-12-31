"""
4_inference_with_lora.py

使用 LoRA 适配器进行推理的示例代码。
类似于 AI 绘画中分别加载基础模型和 LoRA 的方式。

两种加载方式:
1. 加载合并后的完整模型 (save_merged_model=True 时保存的)
2. 分别加载基础模型 + LoRA 适配器 (save_merged_model=False 时保存的)
"""

import torch
from pathlib import Path
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel

# ============ 配置 ============
PROJECT_ROOT = Path("D:/0_Projects_2025/_1_openvla-oft/openvla-main")

# 基础模型路径 (HuggingFace Hub 或本地)
BASE_MODEL_PATH = "openvla/openvla-7b"

# LoRA 适配器路径 (微调后保存的)
LORA_ADAPTER_PATH = PROJECT_ROOT / "runs/openvla-7b+_teach1_dataset_tfrecord+b1+lr-0.0005+lora-r32+dropout-0.0--image_aug/lora_adapter"

# 或者: 合并后的完整模型路径
MERGED_MODEL_PATH = PROJECT_ROOT / "runs/openvla-7b+_teach1_dataset_tfrecord+b1+lr-0.0005+lora-r32+dropout-0.0--image_aug"

# 数据集统计文件 (用于动作反归一化)
DATASET_STATS_PATH = PROJECT_ROOT / "runs/openvla-7b+_teach1_dataset_tfrecord+b1+lr-0.0005+lora-r32+dropout-0.0--image_aug/dataset_statistics.json"

# 测试图片
TEST_IMAGE_PATH = PROJECT_ROOT / "_个人1_start1/test1.png"
# ==============================


def load_model_method1_merged():
    """
    方式1: 加载合并后的完整模型
    
    优点: 加载简单，推理速度略快
    缺点: 模型文件大 (~15GB)
    """
    print("=" * 60)
    print("方式1: 加载合并后的完整模型")
    print("=" * 60)
    
    processor = AutoProcessor.from_pretrained(MERGED_MODEL_PATH, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        MERGED_MODEL_PATH,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to("cuda:0")
    
    return processor, vla


def load_model_method2_lora():
    """
    方式2: 分别加载基础模型 + LoRA 适配器 (类似 AI 绘画)
    
    优点: LoRA 文件小 (~400MB)，可以灵活切换不同的 LoRA
    缺点: 需要两步加载
    """
    print("=" * 60)
    print("方式2: 分别加载基础模型 + LoRA 适配器")
    print("=" * 60)
    
    # Step 1: 加载基础模型 (openvla-7b)
    print("Step 1: Loading base model...")
    processor = AutoProcessor.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    base_vla = AutoModelForVision2Seq.from_pretrained(
        BASE_MODEL_PATH,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    
    # Step 2: 加载 LoRA 适配器
    print(f"Step 2: Loading LoRA adapter from {LORA_ADAPTER_PATH}...")
    vla = PeftModel.from_pretrained(base_vla, LORA_ADAPTER_PATH)
    vla = vla.to("cuda:0")
    
    # (可选) 合并 LoRA 到基础模型，提高推理速度
    # vla = vla.merge_and_unload()
    
    print("Model loaded successfully!")
    return processor, vla


def load_dataset_statistics():
    """加载数据集统计信息 (用于动作反归一化)"""
    import json
    if DATASET_STATS_PATH.exists():
        with open(DATASET_STATS_PATH, 'r') as f:
            stats = json.load(f)
            print(f"[Stats] Found dataset keys: {list(stats.keys())}")
            return stats
    return None


def register_dataset_stats(vla, dataset_stats):
    """
    将自定义数据集的统计信息注册到模型中。
    这样模型才能正确进行动作的反归一化。
    """
    if dataset_stats is None:
        return
    
    # 获取模型当前的 norm_stats
    if hasattr(vla, 'norm_stats') and vla.norm_stats is not None:
        print(f"[Stats] Model has {len(vla.norm_stats)} existing dataset stats")
        # 更新 (添加新的数据集统计到现有的)
        vla.norm_stats.update(dataset_stats)
    else:
        # 直接设置
        vla.norm_stats = dataset_stats
    
    print(f"[Stats] Registered custom dataset stats. Available keys: {list(vla.norm_stats.keys())[-5:]}")  # 只显示最后5个


def predict_action(processor, vla, image_path, instruction, unnorm_key):
    """使用模型预测动作"""
    # 加载图片
    image = Image.open(image_path).convert("RGB")
    
    # 构建提示词
    prompt = f"In: What action should the robot take to {instruction}?\nOut:"
    
    # 预处理
    inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
    
    # 预测动作
    # 注意: 如果使用自定义数据集，需要指定 unnorm_key 为你的数据集名称
    action = vla.predict_action(
        **inputs, 
        unnorm_key=unnorm_key,  # 数据集名称，用于反归一化
        do_sample=False
    )
    
    return action


def main():
    print("\n" + "=" * 60)
    print("OpenVLA + LoRA 推理示例")
    print("=" * 60 + "\n")
    
    # ============ 你的数据集名称 ============
    DATASET_NAME = "_teach1_dataset_tfrecord"  # 必须与训练时使用的数据集名称一致
    # ========================================
    
    # 选择加载方式
    USE_LORA_METHOD = True  # True: 使用 LoRA 加载, False: 使用合并模型
    
    if USE_LORA_METHOD:
        # 检查 LoRA 适配器是否存在
        if not LORA_ADAPTER_PATH.exists():
            print(f"[ERROR] LoRA adapter not found at: {LORA_ADAPTER_PATH}")
            print("Please run fine-tuning first with save_merged_model=False")
            return
        processor, vla = load_model_method2_lora()
    else:
        # 检查合并模型是否存在
        if not MERGED_MODEL_PATH.exists():
            print(f"[ERROR] Merged model not found at: {MERGED_MODEL_PATH}")
            print("Please run fine-tuning first with save_merged_model=True")
            return
        processor, vla = load_model_method1_merged()
    
    # 加载并注册数据集统计信息（关键步骤！）
    dataset_stats = load_dataset_statistics()
    if dataset_stats:
        register_dataset_stats(vla, dataset_stats)
        print(f"Loaded and registered dataset statistics from: {DATASET_STATS_PATH}")
    else:
        print(f"[WARN] Dataset statistics not found at: {DATASET_STATS_PATH}")
        print("Action predictions will not be unnormalized correctly!")
    
    # 预测动作
    print("\n" + "-" * 40)
    print("Predicting action...")
    print("-" * 40)
    
    if TEST_IMAGE_PATH.exists():
        action = predict_action(processor, vla, TEST_IMAGE_PATH, "pick up the object", DATASET_NAME)
        print(f"\nPredicted action: {action}")
        print(f"Action type: {type(action)}")
        
        # 转换为numpy数组方便查看
        import numpy as np
        if hasattr(action, 'cpu'):
            action = action.cpu().numpy()
        action = np.array(action).flatten()
        
        print(f"Action shape: {action.shape}")
        if len(action) >= 7:
            print(f"  - XYZ translation: {action[:3]}")
            print(f"  - RPY rotation:    {action[3:6]}")
            print(f"  - Gripper:         {action[6]}")
        else:
            print(f"  - Full action: {action}")
    else:
        print(f"[WARN] Test image not found: {TEST_IMAGE_PATH}")
        print("Please provide a test image.")


if __name__ == "__main__":
    main()
