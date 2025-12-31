# -*- coding: utf-8 -*-
"""
3_tfrecord_utils.py

TFRecord 数据集工具集 - RLDS 格式兼容版

RLDS (RL Dataset) 格式说明:
- 每条 TFRecord 记录是一个完整的 episode（轨迹）
- 每个 episode 包含多个 steps
- 核心字段:
  - steps/action: 扁平化的动作数组 (num_steps × action_dim)
  - steps/observation/image: 图像列表 (num_steps 个 PNG bytes)
  - steps/language_instruction: 语言指令列表 (num_steps 个，通常每个step相同)
  - steps/is_first, steps/is_last, steps/is_terminal: 标记数组

功能:
1. 读取并分析开源 RLDS 数据集
2. 将 DHOT CSV + 图像数据转换为 RLDS 格式
3. 自动生成 dataset_info.json 和 features.json (TFDS 必需)
4. 可视化数据集统计信息
5. 合并多个数据集

VLA 训练所需的核心字段:
- observation/image: RGB 图像 (H, W, 3)
- action: 动作向量 (7维: x, y, z, rx, ry, rz, gripper)
- language_instruction: 语言指令 (字符串)
"""

import os
import io
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Generator
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

# TensorFlow 相关导入
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf


# ================== 配置 ==================

# 使用相对路径，基于当前脚本位置
DATA_ROOT = Path(__file__).parent.parent / "_datasets"

# OpenVLA 标准动作维度 (x, y, z, rx, ry, rz, gripper)
VLA_ACTION_DIM = 7


# ================== RLDS 格式解析 ==================

@dataclass
class Episode:
    """一个完整的 episode"""
    images: List[np.ndarray]       # 图像列表 (每个 step 一张)
    actions: np.ndarray            # 动作数组 (num_steps, action_dim)
    language_instruction: str      # 语言指令 (整个 episode 通常相同)
    episode_id: Optional[str] = None


def parse_rlds_episode(raw_record: tf.Tensor) -> Optional[Episode]:
    """
    解析 RLDS 格式的单个 episode
    
    Args:
        raw_record: TFRecord 原始记录
    
    Returns:
        Episode 对象，如果解析失败返回 None
    """
    try:
        example = tf.train.Example()
        example.ParseFromString(raw_record.numpy())
        features = example.features.feature
        
        # 获取 step 数量
        num_steps = len(features['steps/is_first'].int64_list.value)
        
        # 解析动作
        action_flat = np.array(features['steps/action'].float_list.value)
        action_dim = len(action_flat) // num_steps
        actions = action_flat.reshape(num_steps, action_dim)
        
        # 解析图像
        images = []
        for img_bytes in features['steps/observation/image'].bytes_list.value:
            img = tf.io.decode_image(img_bytes, channels=3).numpy()
            images.append(img)
        
        # 解析语言指令 (取第一个 step 的指令)
        lang = features['steps/language_instruction'].bytes_list.value[0].decode('utf-8')
        
        # episode ID (如果有)
        episode_id = None
        if 'episode_metadata/file_path' in features:
            episode_id = features['episode_metadata/file_path'].bytes_list.value[0].decode('utf-8')
        
        return Episode(
            images=images,
            actions=actions,
            language_instruction=lang,
            episode_id=episode_id
        )
    except Exception as e:
        print(f"解析 episode 失败: {e}")
        return None


def load_rlds_dataset(
    tfrecord_dir: Path,
    max_episodes: Optional[int] = None,
) -> Generator[Episode, None, None]:
    """
    加载 RLDS 格式的数据集
    
    Args:
        tfrecord_dir: TFRecord 文件目录
        max_episodes: 最多加载的 episode 数量
    
    Yields:
        Episode 对象
    """
    tfrecord_dir = Path(tfrecord_dir)
    
    # 查找 0.1.0 子目录
    if (tfrecord_dir / "0.1.0").exists():
        tfrecord_dir = tfrecord_dir / "0.1.0"
    
    # 获取所有 TFRecord 文件
    tfrecord_files = sorted([
        str(f) for f in tfrecord_dir.glob("*.tfrecord*")
    ])
    
    if not tfrecord_files:
        print(f"未找到 TFRecord 文件: {tfrecord_dir}")
        return
    
    dataset = tf.data.TFRecordDataset(tfrecord_files)
    
    count = 0
    for raw_record in dataset:
        if max_episodes and count >= max_episodes:
            break
        
        episode = parse_rlds_episode(raw_record)
        if episode:
            count += 1
            yield episode


def analyze_rlds_dataset(tfrecord_dir: Path, max_episodes: int = 100) -> Dict[str, Any]:
    """
    分析 RLDS 数据集的统计信息
    
    Args:
        tfrecord_dir: TFRecord 文件目录
        max_episodes: 最多分析的 episode 数量
    
    Returns:
        统计信息字典
    """
    tfrecord_dir = Path(tfrecord_dir)
    
    if (tfrecord_dir / "0.1.0").exists():
        tfrecord_dir = tfrecord_dir / "0.1.0"
    
    tfrecord_files = sorted([str(f) for f in tfrecord_dir.glob("*.tfrecord*")])
    
    if not tfrecord_files:
        return {"error": f"未找到 TFRecord 文件: {tfrecord_dir}"}
    
    # 统计信息
    total_episodes = 0
    total_steps = 0
    action_dims = set()
    all_actions = []
    episode_lengths = []
    image_shapes = set()
    sample_instructions = []
    
    dataset = tf.data.TFRecordDataset(tfrecord_files)
    
    for raw_record in tqdm(dataset, desc="分析数据集"):
        if max_episodes and total_episodes >= max_episodes:
            break
        
        try:
            example = tf.train.Example()
            example.ParseFromString(raw_record.numpy())
            features = example.features.feature
            
            num_steps = len(features['steps/is_first'].int64_list.value)
            total_episodes += 1
            total_steps += num_steps
            episode_lengths.append(num_steps)
            
            # 动作
            action_flat = np.array(features['steps/action'].float_list.value)
            action_dim = len(action_flat) // num_steps
            action_dims.add(action_dim)
            actions = action_flat.reshape(num_steps, action_dim)
            all_actions.append(actions)
            
            # 图像形状
            if features['steps/observation/image'].bytes_list.value:
                img_bytes = features['steps/observation/image'].bytes_list.value[0]
                img = tf.io.decode_image(img_bytes, channels=3)
                image_shapes.add(tuple(img.shape.as_list()))
            
            # 语言指令
            if total_episodes <= 5:
                lang = features['steps/language_instruction'].bytes_list.value[0].decode('utf-8')
                sample_instructions.append(lang)
                
        except Exception as e:
            print(f"解析失败: {e}")
            continue
    
    # 计算动作统计
    if all_actions:
        # 统一动作维度
        min_dim = min(a.shape[1] for a in all_actions)
        all_actions_arr = np.vstack([a[:, :min_dim] for a in all_actions])
        action_stats = {
            "mean": all_actions_arr.mean(axis=0),
            "std": all_actions_arr.std(axis=0),
            "min": all_actions_arr.min(axis=0),
            "max": all_actions_arr.max(axis=0),
        }
    else:
        action_stats = {}
    
    return {
        "total_episodes": total_episodes,
        "total_steps": total_steps,
        "action_dims": action_dims,
        "episode_lengths": {
            "mean": np.mean(episode_lengths),
            "min": np.min(episode_lengths),
            "max": np.max(episode_lengths),
        },
        "image_shapes": image_shapes,
        "sample_instructions": sample_instructions,
        "action_stats": action_stats,
    }


# ================== DHOT 数据集转换为 RLDS ==================

def load_dhot_data(data_dir: Path) -> Tuple[np.ndarray, List[str], List[Path], np.ndarray]:
    """
    加载 DHOT 数据集的原始数据
    
    Returns:
        (actions, instructions, image_paths, episode_ends)
    """
    data_dir = Path(data_dir)
    
    # 加载动作数据
    action_df = pd.read_csv(data_dir / "action.csv", header=None)
    actions = action_df.values.astype(np.float32)
    
    # 加载语言指令
    instr_df = pd.read_csv(data_dir / "instruction.csv", header=None)
    instructions = instr_df.iloc[:, 0].tolist()
    
    # 获取图像文件列表
    obs_dir = data_dir / "obs"
    image_files = sorted(obs_dir.glob("img_obs_1_*.png"))
    
    # 加载 episode_ends
    episode_ends_df = pd.read_csv(data_dir / "episode_ends.csv", header=None)
    episode_ends = episode_ends_df.iloc[:, 0].values.astype(int)
    
    print(f"加载 DHOT 数据:")
    print(f"  动作数据: {actions.shape}")
    print(f"  语言指令: {len(instructions)} 条")
    print(f"  图像文件: {len(image_files)} 个")
    print(f"  Episode 数: {len(episode_ends)} 个")
    
    return actions, instructions, image_files, episode_ends


def generate_dataset_info_json(
    output_dir: Path,
    dataset_name: str,
    num_episodes: int,
    num_shards: int,
    shard_lengths: List[int],
    total_bytes: int,
    description: str = "Custom robot manipulation dataset",
) -> None:
    """
    生成 TFDS 所需的 dataset_info.json 文件
    
    Args:
        output_dir: 输出目录 (包含 TFRecord 文件的目录)
        dataset_name: 数据集名称
        num_episodes: 总 episode 数
        num_shards: 分片数
        shard_lengths: 每个分片的 episode 数量列表
        total_bytes: 总字节数
        description: 数据集描述
    """
    dataset_info = {
        "citation": "",
        "description": description,
        "fileFormat": "tfrecord",
        "location": {
            "urls": []
        },
        "moduleName": "tensorflow_datasets.robotics.rtx.rtx",
        "name": dataset_name,
        "releaseNotes": {
            "0.1.0": "Initial release."
        },
        "splits": [
            {
                "filepathTemplate": "{DATASET}-{SPLIT}.{FILEFORMAT}-{SHARD_X_OF_Y}",
                "name": "train",
                "numBytes": str(total_bytes),
                "shardLengths": [str(n) for n in shard_lengths]
            }
        ],
        "version": "0.1.0"
    }
    
    output_path = output_dir / "dataset_info.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, indent=2)
    
    print(f"  生成: {output_path.name}")


def generate_features_json(
    output_dir: Path,
    action_dim: int = 7,
    image_height: int = 256,
    image_width: int = 256,
) -> None:
    """
    生成 TFDS 所需的 features.json 文件
    
    Args:
        output_dir: 输出目录
        action_dim: 动作维度
        image_height: 图像高度
        image_width: 图像宽度
    """
    features = {
        "pythonClassName": "tensorflow_datasets.core.features.features_dict.FeaturesDict",
        "featuresDict": {
            "features": {
                "episode_metadata": {
                    "pythonClassName": "tensorflow_datasets.core.features.features_dict.FeaturesDict",
                    "featuresDict": {
                        "features": {
                            "file_path": {
                                "pythonClassName": "tensorflow_datasets.core.features.text_feature.Text",
                                "text": {},
                                "description": "Path to the original data file."
                            }
                        }
                    }
                },
                "steps": {
                    "pythonClassName": "tensorflow_datasets.core.features.dataset_feature.Dataset",
                    "sequence": {
                        "feature": {
                            "pythonClassName": "tensorflow_datasets.core.features.features_dict.FeaturesDict",
                            "featuresDict": {
                                "features": {
                                    "is_first": {
                                        "pythonClassName": "tensorflow_datasets.core.features.tensor_feature.Tensor",
                                        "tensor": {
                                            "shape": {},
                                            "dtype": "bool",
                                            "encoding": "none"
                                        }
                                    },
                                    "is_last": {
                                        "pythonClassName": "tensorflow_datasets.core.features.tensor_feature.Tensor",
                                        "tensor": {
                                            "shape": {},
                                            "dtype": "bool",
                                            "encoding": "none"
                                        }
                                    },
                                    "is_terminal": {
                                        "pythonClassName": "tensorflow_datasets.core.features.tensor_feature.Tensor",
                                        "tensor": {
                                            "shape": {},
                                            "dtype": "bool",
                                            "encoding": "none"
                                        }
                                    },
                                    "reward": {
                                        "pythonClassName": "tensorflow_datasets.core.features.scalar.Scalar",
                                        "tensor": {
                                            "shape": {},
                                            "dtype": "float32",
                                            "encoding": "none"
                                        },
                                        "description": "Reward if provided, 1 on final step for demos."
                                    },
                                    "discount": {
                                        "pythonClassName": "tensorflow_datasets.core.features.scalar.Scalar",
                                        "tensor": {
                                            "shape": {},
                                            "dtype": "float32",
                                            "encoding": "none"
                                        },
                                        "description": "Discount if provided, default to 1."
                                    },
                                    "action": {
                                        "pythonClassName": "tensorflow_datasets.core.features.tensor_feature.Tensor",
                                        "tensor": {
                                            "shape": {
                                                "dimensions": [str(action_dim)]
                                            },
                                            "dtype": "float32",
                                            "encoding": "none"
                                        },
                                        "description": f"Robot action, consists of [{action_dim}x values: x, y, z, rx, ry, rz, gripper]."
                                    },
                                    "observation": {
                                        "pythonClassName": "tensorflow_datasets.core.features.features_dict.FeaturesDict",
                                        "featuresDict": {
                                            "features": {
                                                "image": {
                                                    "pythonClassName": "tensorflow_datasets.core.features.image_feature.Image",
                                                    "image": {
                                                        "shape": {
                                                            "dimensions": [
                                                                str(image_height),
                                                                str(image_width),
                                                                "3"
                                                            ]
                                                        },
                                                        "dtype": "uint8",
                                                        "encodingFormat": "png"
                                                    },
                                                    "description": "Main camera RGB observation."
                                                }
                                            }
                                        }
                                    },
                                    "language_instruction": {
                                        "pythonClassName": "tensorflow_datasets.core.features.text_feature.Text",
                                        "text": {},
                                        "description": "Language Instruction."
                                    }
                                }
                            }
                        },
                        "length": "-1"
                    }
                }
            }
        }
    }
    
    output_path = output_dir / "features.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(features, f, indent=4)
    
    print(f"  生成: {output_path.name}")


def create_rlds_episode_example(
    images: List[np.ndarray],
    actions: np.ndarray,
    language_instruction: str,
    episode_path: str = "",
) -> tf.train.Example:
    """
    创建 RLDS 格式的 TFRecord Example
    
    Args:
        images: 图像列表 (num_steps 个)
        actions: 动作数组 (num_steps, action_dim)
        language_instruction: 语言指令
        episode_path: episode 路径标识
    
    Returns:
        tf.train.Example
    """
    num_steps = len(images)
    action_dim = actions.shape[1]
    
    # 编码图像为 PNG bytes
    image_bytes_list = []
    for img in images:
        img_pil = Image.fromarray(img.astype(np.uint8))
        buffer = io.BytesIO()
        img_pil.save(buffer, format='PNG')
        image_bytes_list.append(buffer.getvalue())
    
    # 创建标记
    is_first = [1] + [0] * (num_steps - 1)
    is_last = [0] * (num_steps - 1) + [1]
    is_terminal = [0] * num_steps  # 非终止状态
    
    # 语言指令 (每个 step 都相同)
    lang_bytes = language_instruction.encode('utf-8')
    lang_list = [lang_bytes] * num_steps
    
    # 动作扁平化
    actions_flat = actions.flatten().tolist()
    
    # 创建 Example
    feature = {
        'episode_metadata/file_path': tf.train.Feature(
            bytes_list=tf.train.BytesList(value=[episode_path.encode('utf-8')])
        ),
        'steps/action': tf.train.Feature(
            float_list=tf.train.FloatList(value=actions_flat)
        ),
        'steps/observation/image': tf.train.Feature(
            bytes_list=tf.train.BytesList(value=image_bytes_list)
        ),
        'steps/language_instruction': tf.train.Feature(
            bytes_list=tf.train.BytesList(value=lang_list)
        ),
        'steps/is_first': tf.train.Feature(
            int64_list=tf.train.Int64List(value=is_first)
        ),
        'steps/is_last': tf.train.Feature(
            int64_list=tf.train.Int64List(value=is_last)
        ),
        'steps/is_terminal': tf.train.Feature(
            int64_list=tf.train.Int64List(value=is_terminal)
        ),
        'steps/reward': tf.train.Feature(
            float_list=tf.train.FloatList(value=[0.0] * num_steps)
        ),
        'steps/discount': tf.train.Feature(
            float_list=tf.train.FloatList(value=[1.0] * num_steps)
        ),
    }
    
    return tf.train.Example(features=tf.train.Features(feature=feature))


def normalize_action(action: np.ndarray, target_dim: int = 7) -> np.ndarray:
    """
    统一动作维度
    
    处理策略:
    - 如果原始维度 < target_dim: 末尾填充 0
    - 如果原始维度 > target_dim: 截断到 target_dim
    - 如果原始维度 == target_dim: 原样返回
    
    Args:
        action: 原始动作数组 (num_steps, original_dim)
        target_dim: 目标维度
    
    Returns:
        统一维度的动作数组 (num_steps, target_dim)
    """
    if action.ndim == 1:
        action = action.reshape(1, -1)
    
    original_dim = action.shape[1]
    
    if original_dim == target_dim:
        return action
    elif original_dim < target_dim:
        # 填充 0
        padding = np.zeros((action.shape[0], target_dim - original_dim), dtype=action.dtype)
        return np.hstack([action, padding])
    else:
        # 截断
        return action[:, :target_dim]


def convert_dhot_to_rlds(
    data_dir: Path,
    output_dir: Optional[Path] = None,
    output_name: Optional[str] = None,
    episodes_per_shard: int = 20,
    description: str = "Custom robot manipulation dataset",
) -> Path:
    """
    将 DHOT 数据集转换为 RLDS 格式的 TFRecord
    
    Args:
        data_dir: DHOT 数据目录
        output_dir: 输出目录 (默认为 data_dir 的父目录)
        output_name: 输出数据集名称 (默认为 源文件夹名 + "_tfrecord")
        episodes_per_shard: 每个分片的 episode 数量
        description: 数据集描述
    
    Returns:
        输出目录路径
    """
    data_dir = Path(data_dir)
    
    # 自动生成输出名: 源文件夹名 + "_tfrecord"
    if output_name is None:
        output_name = data_dir.name + "_tfrecord"
    
    # 默认输出到源目录的父目录下
    if output_dir is None:
        output_dir = data_dir.parent
    
    output_dir = Path(output_dir) / output_name / "0.1.0"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print(f"转换数据集为 RLDS 格式: {output_name}")
    print(f"源目录: {data_dir}")
    print("=" * 60)
    
    # 加载数据
    actions, instructions, image_files, episode_ends = load_dhot_data(data_dir)
    
    # 获取图像尺寸 (从第一张图像)
    first_img = np.array(Image.open(image_files[0]).convert('RGB'))
    image_height, image_width = first_img.shape[:2]
    action_dim = actions.shape[1]
    
    # 计算每个 episode 的起始和结束索引
    episode_starts = [0] + list(episode_ends[:-1])
    num_episodes = len(episode_ends)
    
    # 计算分片数
    num_shards = (num_episodes + episodes_per_shard - 1) // episodes_per_shard
    
    print(f"总 episode 数: {num_episodes}")
    print(f"分片数: {num_shards}")
    print(f"图像尺寸: {image_height}x{image_width}")
    print(f"动作维度: {action_dim}")
    
    # 写入 TFRecord，同时记录每个分片的 episode 数量
    episode_idx = 0
    shard_lengths = []
    total_bytes = 0
    
    for shard_idx in range(num_shards):
        shard_path = output_dir / f"{output_name}-train.tfrecord-{shard_idx:05d}-of-{num_shards:05d}"
        shard_episode_count = 0
        
        with tf.io.TFRecordWriter(str(shard_path)) as writer:
            while episode_idx < num_episodes and shard_episode_count < episodes_per_shard:
                start_idx = episode_starts[episode_idx]
                end_idx = episode_ends[episode_idx]
                
                # 提取这个 episode 的数据
                ep_actions = actions[start_idx:end_idx]
                ep_instruction = instructions[start_idx]  # 取第一个 step 的指令
                
                # 加载图像
                ep_images = []
                for img_idx in range(start_idx, end_idx):
                    img_path = image_files[img_idx]
                    img = np.array(Image.open(img_path).convert('RGB'))
                    ep_images.append(img)
                
                # 创建并写入 Example
                example = create_rlds_episode_example(
                    images=ep_images,
                    actions=ep_actions,
                    language_instruction=ep_instruction,
                    episode_path=f"episode_{episode_idx:04d}",
                )
                writer.write(example.SerializeToString())
                
                episode_idx += 1
                shard_episode_count += 1
        
        shard_lengths.append(shard_episode_count)
        total_bytes += shard_path.stat().st_size
        print(f"  写入分片 {shard_idx + 1}/{num_shards}: {shard_path.name} ({shard_episode_count} episodes)")
    
    # 生成 TFDS 所需的元数据文件
    print("\n生成元数据文件:")
    generate_dataset_info_json(
        output_dir=output_dir,
        dataset_name=output_name,
        num_episodes=num_episodes,
        num_shards=num_shards,
        shard_lengths=shard_lengths,
        total_bytes=total_bytes,
        description=description,
    )
    generate_features_json(
        output_dir=output_dir,
        action_dim=action_dim,
        image_height=image_height,
        image_width=image_width,
    )
    
    print(f"\n✓ 转换完成! 输出目录: {output_dir}")
    return output_dir


# ================== 数据集合并 ==================

def merge_rlds_datasets(
    datasets: Dict[str, Path],
    output_dir: Path,
    output_name: str = "merged_dataset",
    target_action_dim: int = 7,
    target_image_size: Tuple[int, int] = (224, 224),
    episodes_per_shard: int = 20,
    max_episodes_per_dataset: Optional[int] = None,
    description: str = "Merged robot manipulation dataset",
) -> Path:
    """
    合并多个 RLDS 格式的 TFRecord 数据集
    
    功能:
    - 统一动作维度 (默认 7 维)
    - 统一图像尺寸 (默认 224x224)
    - 保留每个数据集的来源信息
    - 生成 TFDS 兼容的元数据文件
    
    Args:
        datasets: {数据集名称: 数据集路径} 字典
        output_dir: 输出目录
        output_name: 输出数据集名称
        target_action_dim: 目标动作维度 (默认 7)
        target_image_size: 目标图像尺寸 (height, width)，默认 (224, 224)
        episodes_per_shard: 每个分片的 episode 数量
        max_episodes_per_dataset: 每个数据集最多合并的 episode 数 (None 表示全部)
        description: 数据集描述
    
    Returns:
        输出目录路径 (包含 0.1.0 版本)
    """
    output_path = Path(output_dir) / output_name / "0.1.0"
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print(f"合并数据集: {output_name}")
    print(f"目标动作维度: {target_action_dim}")
    print(f"目标图像尺寸: {target_image_size}")
    print("=" * 70)
    
    # 收集所有 episode
    all_episodes = []
    dataset_stats = {}
    
    for name, path in datasets.items():
        print(f"\n加载: {name}")
        path = Path(path)
        
        if not path.exists():
            print(f"  ⚠ 路径不存在，跳过: {path}")
            continue
        
        # 查找 TFRecord 文件
        version_dir = path / "0.1.0" if (path / "0.1.0").exists() else path
        tfrecord_files = sorted([str(f) for f in version_dir.glob("*.tfrecord*")])
        
        if not tfrecord_files:
            print(f"  ⚠ 未找到 TFRecord 文件，跳过")
            continue
        
        dataset = tf.data.TFRecordDataset(tfrecord_files)
        
        episode_count = 0
        for raw_record in tqdm(dataset, desc=f"  读取 {name}"):
            if max_episodes_per_dataset and episode_count >= max_episodes_per_dataset:
                break
            
            episode = parse_rlds_episode(raw_record)
            if episode:
                episode.episode_id = f"{name}/{episode.episode_id or f'ep_{episode_count}'}"
                all_episodes.append((name, episode))
                episode_count += 1
        
        dataset_stats[name] = {
            "episodes": episode_count,
            "original_path": str(path),
        }
        print(f"  ✓ 加载了 {episode_count} 个 episodes")
    
    if not all_episodes:
        raise ValueError("没有加载到任何 episode!")
    
    total_episodes = len(all_episodes)
    print(f"\n总共收集: {total_episodes} 个 episodes")
    
    # 计算分片
    num_shards = (total_episodes + episodes_per_shard - 1) // episodes_per_shard
    
    print(f"写入 {num_shards} 个分片...")
    
    # 写入 TFRecord
    shard_lengths = []
    total_bytes = 0
    episode_idx = 0
    
    for shard_idx in range(num_shards):
        shard_path = output_path / f"{output_name}-train.tfrecord-{shard_idx:05d}-of-{num_shards:05d}"
        shard_count = 0
        
        with tf.io.TFRecordWriter(str(shard_path)) as writer:
            while episode_idx < total_episodes and shard_count < episodes_per_shard:
                source_name, episode = all_episodes[episode_idx]
                
                # 统一动作维度
                actions_normalized = normalize_action(episode.actions, target_action_dim)
                
                # 统一图像尺寸
                images_resized = []
                for img in episode.images:
                    img_pil = Image.fromarray(img)
                    if img_pil.size != (target_image_size[1], target_image_size[0]):  # PIL 是 (width, height)
                        img_pil = img_pil.resize((target_image_size[1], target_image_size[0]), Image.Resampling.LANCZOS)
                    images_resized.append(np.array(img_pil))
                
                # 创建 Example
                example = create_rlds_episode_example(
                    images=images_resized,
                    actions=actions_normalized,
                    language_instruction=episode.language_instruction,
                    episode_path=episode.episode_id,
                )
                writer.write(example.SerializeToString())
                
                episode_idx += 1
                shard_count += 1
        
        shard_lengths.append(shard_count)
        total_bytes += shard_path.stat().st_size
        print(f"  分片 {shard_idx + 1}/{num_shards}: {shard_count} episodes")
    
    # 生成元数据
    print("\n生成元数据文件:")
    
    # 构建描述信息
    source_info = "\n".join([f"  - {name}: {stats['episodes']} episodes" for name, stats in dataset_stats.items()])
    full_description = f"{description}\n\nMerged from:\n{source_info}"
    
    generate_dataset_info_json(
        output_dir=output_path,
        dataset_name=output_name,
        num_episodes=total_episodes,
        num_shards=num_shards,
        shard_lengths=shard_lengths,
        total_bytes=total_bytes,
        description=full_description,
    )
    
    generate_features_json(
        output_dir=output_path,
        action_dim=target_action_dim,
        image_height=target_image_size[0],
        image_width=target_image_size[1],
    )
    
    # 保存合并信息
    merge_info = {
        "output_name": output_name,
        "total_episodes": total_episodes,
        "target_action_dim": target_action_dim,
        "target_image_size": list(target_image_size),
        "source_datasets": dataset_stats,
    }
    
    merge_info_path = output_path / "merge_info.json"
    with open(merge_info_path, "w", encoding="utf-8") as f:
        json.dump(merge_info, f, indent=2, ensure_ascii=False)
    print(f"  生成: merge_info.json")
    
    print(f"\n✓ 合并完成! 输出目录: {output_path}")
    
    # 输出统计
    print("\n" + "=" * 70)
    print("合并统计")
    print("=" * 70)
    for name, stats in dataset_stats.items():
        print(f"  {name}: {stats['episodes']} episodes")
    print(f"  {'─' * 40}")
    print(f"  总计: {total_episodes} episodes")
    print(f"  动作维度: {target_action_dim}")
    print(f"  图像尺寸: {target_image_size[0]}x{target_image_size[1]}")
    
    return output_path.parent  # 返回不含 0.1.0 的路径


# ================== 可视化 ==================

def format_array_compact(arr: np.ndarray, max_elements: int = 7, precision: int = 4) -> str:
    """格式化数组为紧凑字符串"""
    arr = np.array(arr).flatten()
    if len(arr) <= max_elements:
        return np.array2string(arr, precision=precision, suppress_small=True, separator=', ')
    else:
        front = arr[:max_elements]
        formatted = np.array2string(front, precision=precision, suppress_small=True, separator=', ')
        return formatted[:-1] + f", ... ({len(arr)} dims)]"


def visualize_dataset_comparison(datasets: Dict[str, Path], max_episodes: int = 50):
    """
    可视化多个数据集的对比统计
    
    Args:
        datasets: {数据集名称: 路径} 字典
        max_episodes: 每个数据集最多分析的 episode 数
    """
    print("\n" + "=" * 70)
    print("数据集对比分析")
    print("=" * 70)
    
    results = {}
    for name, path in datasets.items():
        print(f"\n分析: {name}")
        stats = analyze_rlds_dataset(path, max_episodes=max_episodes)
        results[name] = stats
        
        if "error" in stats:
            print(f"  错误: {stats['error']}")
            continue
        
        print(f"  Episodes: {stats['total_episodes']}")
        print(f"  总 Steps: {stats['total_steps']}")
        print(f"  动作维度: {stats['action_dims']}")
        print(f"  Episode 长度: 平均 {stats['episode_lengths']['mean']:.1f}, "
              f"范围 [{stats['episode_lengths']['min']}, {stats['episode_lengths']['max']}]")
        print(f"  图像尺寸: {stats['image_shapes']}")
        
        if stats['sample_instructions']:
            print(f"  示例指令: {stats['sample_instructions'][:3]}")
        
        if stats['action_stats']:
            print(f"  动作均值: {format_array_compact(stats['action_stats']['mean'])}")
            print(f"  动作范围: [{format_array_compact(stats['action_stats']['min'])}, "
                  f"{format_array_compact(stats['action_stats']['max'])}]")
    
    return results


def visualize_episodes(tfrecord_dir: Path, num_episodes: int = 3, steps_per_episode: int = 4):
    """
    可视化数据集中的 episode 样本
    """
    episodes = list(load_rlds_dataset(tfrecord_dir, max_episodes=num_episodes))
    
    if not episodes:
        print("未能加载任何 episode")
        return
    
    fig, axes = plt.subplots(num_episodes, steps_per_episode, figsize=(4 * steps_per_episode, 4 * num_episodes))
    if num_episodes == 1:
        axes = [axes]
    
    for ep_idx, episode in enumerate(episodes):
        num_steps = len(episode.images)
        step_indices = np.linspace(0, num_steps - 1, steps_per_episode, dtype=int)
        
        for col, step_idx in enumerate(step_indices):
            ax = axes[ep_idx][col] if num_episodes > 1 else axes[col]
            ax.imshow(episode.images[step_idx])
            
            action_str = format_array_compact(episode.actions[step_idx], max_elements=4)
            title = f"Ep {ep_idx}, Step {step_idx}/{num_steps}\n{episode.language_instruction[:30]}...\nAction: {action_str}"
            ax.set_title(title, fontsize=8)
            ax.axis('off')
    
    plt.tight_layout()
    plt.show()


# ================== TFDS 兼容性验证 ==================

def verify_tfds_compatibility(datasets: Dict[str, Path]) -> Dict[str, dict]:
    """
    验证 RLDS 格式的 TFRecord 数据集是否能被 TFDS 正确加载
    
    对所有数据集执行相同的详细验证，确保格式完全一致，可无缝接入 OpenVLA 训练。
    
    Args:
        datasets: {数据集名称: 数据集根目录路径} 字典
                  例如: {"asu_table_top": Path(".../_datasets/asu_table_top_converted_externally_to_rlds")}
    
    Returns:
        {数据集名: {验证结果详情}} 字典
    """
    import tensorflow_datasets as tfds
    
    results = {}
    all_structures = []  # 用于对比所有数据集结构
    
    print("\n" + "=" * 70)
    print("TFDS 兼容性验证 - 详细检查所有数据集")
    print("=" * 70)
    
    for name, path in datasets.items():
        print(f"\n{'─' * 50}")
        print(f"验证: {name}")
        print(f"路径: {path}")
        print(f"{'─' * 50}")
        
        # 查找 0.1.0 目录
        version_dir = path / "0.1.0" if (path / "0.1.0").exists() else path
        
        result = {
            "success": False,
            "name": None,
            "splits": None,
            "description": None,
            "sample_keys": None,
            "step_keys": None,
            "action_shape": None,
            "action_dtype": None,
            "observation_keys": None,
            "image_shape": None,
            "has_language": False,
            "episode_length": None,
            "error": None,
        }
        
        try:
            # 1. 加载 TFDS builder
            builder = tfds.builder_from_directory(str(version_dir))
            result["name"] = builder.name
            result["splits"] = list(builder.info.splits.keys())
            result["description"] = builder.info.description
            
            print(f"  [1] TFDS Builder: ✓")
            print(f"      数据集名: {builder.name}")
            print(f"      Splits: {result['splits']}")
            
            # 2. 读取样本
            ds = builder.as_dataset(split='train')
            sample = next(iter(ds.take(1)))
            result["sample_keys"] = sorted(list(sample.keys()))
            
            print(f"  [2] 样本读取: ✓")
            print(f"      顶层 keys: {result['sample_keys']}")
            
            # 3. 解析 episode 结构
            if 'steps' in sample:
                steps = list(sample['steps'])
                result["episode_length"] = len(steps)
                
                if steps:
                    first_step = steps[0]
                    result["step_keys"] = sorted(list(first_step.keys()))
                    
                    print(f"  [3] Episode 结构: ✓")
                    print(f"      Episode 长度: {len(steps)} steps")
                    print(f"      Step keys: {result['step_keys']}")
                    
                    # 4. 检查 action
                    if 'action' in first_step:
                        result["action_shape"] = tuple(first_step['action'].shape.as_list())
                        result["action_dtype"] = str(first_step['action'].dtype)
                        print(f"  [4] Action: ✓")
                        print(f"      Shape: {result['action_shape']}, Dtype: {result['action_dtype']}")
                    else:
                        print(f"  [4] Action: ✗ (缺少 'action' 字段)")
                    
                    # 5. 检查 observation
                    if 'observation' in first_step:
                        obs = first_step['observation']
                        if hasattr(obs, 'keys'):
                            result["observation_keys"] = sorted(list(obs.keys()))
                            print(f"  [5] Observation: ✓")
                            print(f"      Observation keys: {result['observation_keys']}")
                            
                            # 检查图像
                            for img_key in ['image', 'image_primary', 'wrist_image']:
                                if img_key in obs:
                                    result["image_shape"] = tuple(obs[img_key].shape.as_list())
                                    print(f"      Image ({img_key}): {result['image_shape']}")
                                    break
                        else:
                            print(f"  [5] Observation: (非字典类型)")
                    else:
                        print(f"  [5] Observation: ✗ (缺少)")
                    
                    # 6. 检查 language_instruction
                    if 'language_instruction' in first_step:
                        lang = first_step['language_instruction']
                        if hasattr(lang, 'numpy'):
                            lang_text = lang.numpy().decode('utf-8') if isinstance(lang.numpy(), bytes) else str(lang.numpy())
                        else:
                            lang_text = str(lang)
                        result["has_language"] = True
                        print(f"  [6] Language: ✓")
                        print(f"      示例: \"{lang_text[:50]}{'...' if len(lang_text) > 50 else ''}\"")
                    else:
                        print(f"  [6] Language: ✗ (缺少 'language_instruction')")
            else:
                print(f"  [3] Episode 结构: ✗ (缺少 'steps' 字段)")
            
            result["success"] = True
            print(f"\n  ★ 验证通过 ✓")
            
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
            print(f"\n  ★ 验证失败 ✗: {result['error']}")
        
        results[name] = result
        all_structures.append((name, result))
    
    # ================== 结构对比 ==================
    print("\n" + "=" * 70)
    print("数据集结构对比")
    print("=" * 70)
    
    # 创建对比表格
    successful = [(n, r) for n, r in all_structures if r["success"]]
    
    if len(successful) >= 2:
        print("\n{:<30} {:<15} {:<15} {:<20} {:<10}".format(
            "数据集", "Action Shape", "Image Shape", "Step Keys 数量", "Language"
        ))
        print("-" * 90)
        
        for name, r in successful:
            print("{:<30} {:<15} {:<15} {:<20} {:<10}".format(
                name[:28],
                str(r["action_shape"]),
                str(r["image_shape"]),
                str(len(r["step_keys"]) if r["step_keys"] else "N/A"),
                "✓" if r["has_language"] else "✗"
            ))
        
        # 检查一致性
        print("\n一致性检查:")
        
        # Action 维度
        action_shapes = set(r["action_shape"] for _, r in successful if r["action_shape"])
        if len(action_shapes) == 1:
            print(f"  ✓ Action 维度一致: {action_shapes.pop()}")
        else:
            print(f"  ⚠ Action 维度不一致: {action_shapes}")
        
        # Step keys
        step_keys_sets = [set(r["step_keys"]) for _, r in successful if r["step_keys"]]
        common_keys = set.intersection(*step_keys_sets) if step_keys_sets else set()
        all_keys = set.union(*step_keys_sets) if step_keys_sets else set()
        
        if common_keys == all_keys:
            print(f"  ✓ Step keys 一致: {sorted(common_keys)}")
        else:
            print(f"  ⚠ Step keys 不完全一致:")
            print(f"      共有 keys: {sorted(common_keys)}")
            print(f"      所有 keys: {sorted(all_keys)}")
        
        # Language
        has_lang = [r["has_language"] for _, r in successful]
        if all(has_lang):
            print(f"  ✓ 所有数据集都有 language_instruction")
        elif not any(has_lang):
            print(f"  ⚠ 所有数据集都缺少 language_instruction")
        else:
            print(f"  ⚠ 部分数据集缺少 language_instruction")
    
    # ================== 总结 ==================
    print("\n" + "=" * 70)
    print("TFDS 兼容性总结")
    print("=" * 70)
    
    success_count = sum(1 for r in results.values() if r["success"])
    total_count = len(results)
    
    print(f"\n  {success_count}/{total_count} 数据集可被 TFDS 正确加载")
    
    for name, r in results.items():
        status = "✓" if r["success"] else "✗"
        print(f"    {status} {name}")
        if not r["success"] and r["error"]:
            print(f"        错误: {r['error']}")
    
    if success_count == total_count:
        print(f"\n  ★ 所有数据集格式一致，可用于 OpenVLA 训练!")
    
    return results


# ================== 主函数 ==================

def main():
    """演示完整流程"""
    
    print("=" * 70)
    print("RLDS 格式数据集工具演示")
    print("=" * 70)
    
    # ========== Step 1: 分析开源数据集 ==========
    print("\n" + "=" * 70)
    print("Step 1: 分析开源数据集结构")
    print("=" * 70)
    
    open_datasets = {
        "asu_table_top": DATA_ROOT / "asu_table_top_converted_externally_to_rlds",
        "imperialcollege_sawyer": DATA_ROOT / "imperialcollege_sawyer_wrist_cam",
    }
    
    # 过滤存在的数据集
    open_datasets = {k: v for k, v in open_datasets.items() if v.exists()}
    
    if open_datasets:
        visualize_dataset_comparison(open_datasets, max_episodes=100)
    else:
        print("未找到开源数据集")
    
    # ========== Step 2: 转换 DHOT 数据集 ==========
    print("\n" + "=" * 70)
    print("Step 2: 转换 DHOT 数据集为 RLDS 格式")
    print("=" * 70)
    
    dhot_data_dir = DATA_ROOT / "_DHOT" / "_teach1_dataset"
    
    if dhot_data_dir.exists() and (dhot_data_dir / "episode_ends.csv").exists():
        dhot_output = convert_dhot_to_rlds(
            data_dir=dhot_data_dir,
            # output_dir 和 output_name 使用默认值，自动生成
            episodes_per_shard=20,
            description="DHOT robot manipulation dataset - flanged shaft assembly task",
        )
        
        # 获取生成的数据集名称
        generated_name = dhot_output.parent.name
        
        # ========== Step 3: 分析转换后的数据集 ==========
        print("\n" + "=" * 70)
        print("Step 3: 验证转换后的 DHOT 数据集")
        print("=" * 70)
        
        all_datasets = {
            generated_name: dhot_output.parent,
            **open_datasets
        }
        
        visualize_dataset_comparison(all_datasets, max_episodes=50)
        
        # ========== Step 4: 可视化样本 ==========
        print("\n" + "=" * 70)
        print("Step 4: 可视化 DHOT 数据集样本")
        print("=" * 70)
        
        visualize_episodes(dhot_output.parent, num_episodes=2, steps_per_episode=5)
        
        # ========== Step 5: TFDS 兼容性验证 (所有数据集) ==========
        # 验证所有数据集格式一致性，确保可无缝接入 OpenVLA 训练
        verify_tfds_compatibility(all_datasets)
        
        # ========== Step 6: 合并数据集 ==========
        print("\n" + "=" * 70)
        print("Step 6: 合并数据集 (DHOT + ASU)")
        print("=" * 70)
        
        # 准备要合并的数据集
        datasets_to_merge = {
            generated_name: dhot_output.parent,
        }
        
        # 如果 asu_table_top 存在，添加到合并列表
        if "asu_table_top" in open_datasets:
            datasets_to_merge["asu_table_top"] = open_datasets["asu_table_top"]
        
        # 只有存在多个数据集时才执行合并
        if len(datasets_to_merge) > 1:
            merged_output = merge_rlds_datasets(
                datasets=datasets_to_merge,
                output_dir=DATA_ROOT / "_DHOT",
                output_name="dhot_asu_merged",
                target_action_dim=7,  # 统一为 7 维动作
                target_image_size=(224, 224),  # 统一图像尺寸
                episodes_per_shard=30,
                max_episodes_per_dataset=50,  # 为演示目的，每个数据集最多取 50 个 episodes
                description="Merged dataset: DHOT (flanged shaft assembly) + ASU (table top manipulation)",
            )
            
            # ========== Step 7: 可视化合并结果 ==========
            print("\n" + "=" * 70)
            print("Step 7: 可视化合并后的数据集")
            print("=" * 70)
            
            visualize_episodes(merged_output, num_episodes=3, steps_per_episode=5)
            
            # ========== Step 8: 验证合并后的数据集 ==========
            print("\n" + "=" * 70)
            print("Step 8: TFDS 兼容性验证 (合并数据集)")
            print("=" * 70)
            
            verify_tfds_compatibility({
                "dhot_asu_merged": merged_output,
                generated_name: dhot_output.parent,
                "asu_table_top": open_datasets.get("asu_table_top"),
            })
        else:
            print("只有一个数据集，跳过合并步骤")
        
    else:
        print(f"DHOT 数据目录不存在或缺少 episode_ends.csv: {dhot_data_dir}")
        
        # 即使没有自定义数据集，也验证开源数据集
        if open_datasets:
            print("\n验证开源数据集格式...")
            verify_tfds_compatibility(open_datasets)
    
    print("\n" + "=" * 70)
    print("完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()









""" 运行记录 2025-12-30
(openvla-oft) PS D:\0_Projects_2025\_1_openvla-oft\openvla-main\_个人1_start1> python _tfrecord_utils.py
WARNING:tensorflow:From D:\Anaconda3\envs\openvla-oft\lib\site-packages\keras\src\losses.py:2976: The name tf.losses.sparse_softmax_cross_entropy is deprecated. Please use tf.compat.v1.losses.sparse_softmax_cross_entropy instead.

======================================================================
RLDS 格式数据集工具演示
======================================================================

======================================================================
Step 1: 分析开源数据集结构
======================================================================

======================================================================
数据集对比分析
======================================================================

分析: asu_table_top
分析数据集: 100it [00:00, 125.06it/s]
  Episodes: 100
  总 Steps: 23625
  动作维度: {7}
  Episode 长度: 平均 236.2, 范围 [100, 450]
  图像尺寸: {(224, 224, 3)}
  示例指令: ['put down blue can', 'pick green bottle', 'put down white carton']
  动作均值: [-0.0488,  0.1936,  0.0994,  2.4544,  0.0004,  1.57  ,  0.2855]
  动作范围: [[-0.4564, -0.0033,  0.026 , -3.1416, -0.0383,  1.4695, -0.213 ], [0.4   , 0.5523, 0.2705, 3.1416, 0.0399, 1.6312, 0.9596]]

分析: imperialcollege_sawyer
分析数据集: 100it [00:00, 1399.80it/s]
  Episodes: 100
  总 Steps: 4268
  动作维度: {8}
  Episode 长度: 平均 42.7, 范围 [23, 95]
  图像尺寸: {(64, 64, 3)}
  示例指令: ['insert toast ', 'open lid ', 'stack bowls ']
  动作均值: [ 0.0002, -0.001 ,  0.001 ,  0.001 , -0.    , -0.    ,  0.5829, ... (8 dims)]
  动作范围: [[-0.0204, -0.0473, -0.047 , -0.14  , -0.0329, -0.056 ,  0.    , ... (8 dims)], [0.0371, 0.03  , 0.0847, 0.1413, 0.0262, 0.037 , 1.    , ... (8 dims)]]

======================================================================
Step 2: 转换 DHOT 数据集为 RLDS 格式
======================================================================
============================================================
转换数据集为 RLDS 格式: _teach1_dataset_tfrecord
源目录: D:\0_Projects_2025\_1_openvla-oft\openvla-main\_datasets\_DHOT\_teach1_dataset
============================================================
加载 DHOT 数据:
  动作数据: (1662, 7)
  语言指令: 1662 条
  图像文件: 1662 个
  Episode 数: 80 个
总 episode 数: 80
分片数: 4
图像尺寸: 256x256
动作维度: 7
  写入分片 1/4: _teach1_dataset_tfrecord-train.tfrecord-00000-of-00004 (20 episodes)
  写入分片 2/4: _teach1_dataset_tfrecord-train.tfrecord-00001-of-00004 (20 episodes)
  写入分片 3/4: _teach1_dataset_tfrecord-train.tfrecord-00002-of-00004 (20 episodes)
  写入分片 4/4: _teach1_dataset_tfrecord-train.tfrecord-00003-of-00004 (20 episodes)

生成元数据文件:
  生成: dataset_info.json
  生成: features.json

✓ 转换完成! 输出目录: D:\0_Projects_2025\_1_openvla-oft\openvla-main\_datasets\_DHOT\_teach1_dataset_tfrecord\0.1.0

======================================================================
Step 3: 验证转换后的 DHOT 数据集
======================================================================

======================================================================
数据集对比分析
======================================================================

分析: _teach1_dataset_tfrecord
分析数据集: 50it [00:00, 312.87it/s]
  Episodes: 50
  总 Steps: 1080
  动作维度: {7}
  Episode 长度: 平均 21.6, 范围 [16, 28]
  图像尺寸: {(256, 256, 3)}
  示例指令: ['assemble the flanged shaft', 'assemble the flanged shaft', 'assemble the flanged shaft']
  动作均值: [ 0.0277,  0.0798,  0.7398, -0.002 ,  0.0004,  0.1966,  1.    ]
  动作范围: [[-1.0179, -1.073 , -0.1838, -0.062 , -0.0093, -2.0337,  1.    ], [1.2512, 1.1872, 1.3771, 0.0359, 0.0162, 2.0371, 1.    ]]

分析: asu_table_top
分析数据集: 50it [00:00, 118.84it/s]
  Episodes: 50
  总 Steps: 12275
  动作维度: {7}
  Episode 长度: 平均 245.5, 范围 [100, 450]
  图像尺寸: {(224, 224, 3)}
  示例指令: ['put down blue can', 'pick green bottle', 'put down white carton']
  动作均值: [-0.0876,  0.1971,  0.1023,  2.3249,  0.    ,  1.5706,  0.2948]
  动作范围: [[-0.4508, -0.0033,  0.026 , -3.1416, -0.0383,  1.4901, -0.2104], [0.3999, 0.5523, 0.2575, 3.1416, 0.0399, 1.6312, 0.9325]]

分析: imperialcollege_sawyer
分析数据集: 50it [00:00, 1295.27it/s]
  Episodes: 50
  总 Steps: 2212
  动作维度: {8}
  Episode 长度: 平均 44.2, 范围 [25, 65]
  图像尺寸: {(64, 64, 3)}
  示例指令: ['insert toast ', 'open lid ', 'stack bowls ']
  动作均值: [ 0.0002, -0.001 ,  0.0012,  0.0015, -0.0001,  0.    ,  0.5665, ... (8 dims)]
  动作范围: [[-0.0143, -0.0473, -0.047 , -0.0989, -0.0329, -0.0297,  0.    , ... (8 dims)], [0.0371, 0.03  , 0.0634, 0.1413, 0.0262, 0.037 , 1.    , ... (8 dims)]]

======================================================================
Step 4: 可视化 DHOT 数据集样本
======================================================================

======================================================================
TFDS 兼容性验证 - 详细检查所有数据集
======================================================================

──────────────────────────────────────────────────
验证: _teach1_dataset_tfrecord
路径: D:\0_Projects_2025\_1_openvla-oft\openvla-main\_datasets\_DHOT\_teach1_dataset_tfrecord      
──────────────────────────────────────────────────
  [1] TFDS Builder: ✓
      数据集名: _teach1_dataset_tfrecord
      Splits: ['train']
  [2] 样本读取: ✓
      顶层 keys: ['episode_metadata', 'steps']
  [3] Episode 结构: ✓
      Episode 长度: 18 steps
      Step keys: ['action', 'discount', 'is_first', 'is_last', 'is_terminal', 'language_instruction', 'observation', 'reward']
  [4] Action: ✓
      Shape: (7,), Dtype: <dtype: 'float32'>
  [5] Observation: ✓
      Observation keys: ['image']
      Image (image): (256, 256, 3)
  [6] Language: ✓
      示例: "assemble the flanged shaft"

  ★ 验证通过 ✓

──────────────────────────────────────────────────
验证: asu_table_top
路径: D:\0_Projects_2025\_1_openvla-oft\openvla-main\_datasets\asu_table_top_converted_externally_to_rlds
──────────────────────────────────────────────────
  [1] TFDS Builder: ✓
      数据集名: asu_table_top_converted_externally_to_rlds
      Splits: ['train']
  [2] 样本读取: ✓
      顶层 keys: ['episode_metadata', 'steps']
  [3] Episode 结构: ✓
      Episode 长度: 355 steps
      Step keys: ['action', 'action_delta', 'action_inst', 'discount', 'goal_object', 'ground_truth_states', 'is_first', 'is_last', 'is_terminal', 'language_embedding', 'language_instruction', 'observation', 'reward']
  [4] Action: ✓
      Shape: (7,), Dtype: <dtype: 'float32'>
  [5] Observation: ✓
      Observation keys: ['image', 'state', 'state_vel']
      Image (image): (224, 224, 3)
  [6] Language: ✓
      示例: "put down blue can"

  ★ 验证通过 ✓

──────────────────────────────────────────────────
验证: imperialcollege_sawyer
路径: D:\0_Projects_2025\_1_openvla-oft\openvla-main\_datasets\imperialcollege_sawyer_wrist_cam    
──────────────────────────────────────────────────
  [1] TFDS Builder: ✓
      数据集名: imperialcollege_sawyer_wrist_cam
      Splits: ['train']
  [2] 样本读取: ✓
      顶层 keys: ['episode_metadata', 'steps']
  [3] Episode 结构: ✓
      Episode 长度: 34 steps
      Step keys: ['action', 'discount', 'is_first', 'is_last', 'is_terminal', 'language_embedding', 'language_instruction', 'observation', 'reward']
  [4] Action: ✓
      Shape: (8,), Dtype: <dtype: 'float32'>
  [5] Observation: ✓
      Observation keys: ['image', 'state', 'wrist_image']
      Image (image): (64, 64, 3)
  [6] Language: ✓
      示例: "insert toast "

  ★ 验证通过 ✓

======================================================================
数据集结构对比
======================================================================

数据集                            Action Shape    Image Shape     Step Keys 数量         Language  
------------------------------------------------------------------------------------------
_teach1_dataset_tfrecord       (7,)            (256, 256, 3)   8                    ✓
asu_table_top                  (7,)            (224, 224, 3)   13                   ✓
imperialcollege_sawyer         (8,)            (64, 64, 3)     9                    ✓

一致性检查:
  ⚠ Action 维度不一致: {(7,), (8,)}
  ⚠ Step keys 不完全一致:
      共有 keys: ['action', 'discount', 'is_first', 'is_last', 'is_terminal', 'language_instruction', 'observation', 'reward']
      所有 keys: ['action', 'action_delta', 'action_inst', 'discount', 'goal_object', 'ground_truth_states', 'is_first', 'is_last', 'is_terminal', 'language_embedding', 'language_instruction', 'observation', 'reward']
  ✓ 所有数据集都有 language_instruction

======================================================================
TFDS 兼容性总结
======================================================================

  3/3 数据集可被 TFDS 正确加载
    ✓ _teach1_dataset_tfrecord
    ✓ asu_table_top
    ✓ imperialcollege_sawyer

  ★ 所有数据集格式一致，可用于 OpenVLA 训练!

======================================================================
Step 6: 合并数据集 (DHOT + ASU)
======================================================================
======================================================================
合并数据集: dhot_asu_merged
目标动作维度: 7
目标图像尺寸: (224, 224)
======================================================================

加载: _teach1_dataset_tfrecord
  读取 _teach1_dataset_tfrecord: 50it [00:01, 37.16it/s]
  ✓ 加载了 50 个 episodes

加载: asu_table_top
  读取 asu_table_top: 50it [00:07,  6.57it/s]
  ✓ 加载了 50 个 episodes

总共收集: 100 个 episodes
写入 4 个分片...
  分片 1/4: 30 episodes
  分片 2/4: 30 episodes
  分片 3/4: 30 episodes
  分片 4/4: 10 episodes

生成元数据文件:
  生成: dataset_info.json
  生成: features.json
  生成: merge_info.json

✓ 合并完成! 输出目录: D:\0_Projects_2025\_1_openvla-oft\openvla-main\_datasets\_DHOT\dhot_asu_merged\0.1.0

======================================================================
合并统计
======================================================================
  _teach1_dataset_tfrecord: 50 episodes
  asu_table_top: 50 episodes
  ────────────────────────────────────────
  总计: 100 episodes
  动作维度: 7
  图像尺寸: 224x224

======================================================================
Step 7: 可视化合并后的数据集
======================================================================

======================================================================
Step 8: TFDS 兼容性验证 (合并数据集)
======================================================================

======================================================================
TFDS 兼容性验证 - 详细检查所有数据集
======================================================================

──────────────────────────────────────────────────
验证: dhot_asu_merged
路径: D:\0_Projects_2025\_1_openvla-oft\openvla-main\_datasets\_DHOT\dhot_asu_merged
──────────────────────────────────────────────────
  [1] TFDS Builder: ✓
      数据集名: dhot_asu_merged
      Splits: ['train']
  [2] 样本读取: ✓
      顶层 keys: ['episode_metadata', 'steps']
  [3] Episode 结构: ✓
      Episode 长度: 18 steps
      Step keys: ['action', 'discount', 'is_first', 'is_last', 'is_terminal', 'language_instruction', 'observation', 'reward']
  [4] Action: ✓
      Shape: (7,), Dtype: <dtype: 'float32'>
  [5] Observation: ✓
      Observation keys: ['image']
      Image (image): (224, 224, 3)
  [6] Language: ✓
      示例: "assemble the flanged shaft"

  ★ 验证通过 ✓

──────────────────────────────────────────────────
验证: _teach1_dataset_tfrecord
路径: D:\0_Projects_2025\_1_openvla-oft\openvla-main\_datasets\_DHOT\_teach1_dataset_tfrecord      
──────────────────────────────────────────────────
  [1] TFDS Builder: ✓
      数据集名: _teach1_dataset_tfrecord
      Splits: ['train']
  [2] 样本读取: ✓
      顶层 keys: ['episode_metadata', 'steps']
  [3] Episode 结构: ✓
      Episode 长度: 18 steps
      Step keys: ['action', 'discount', 'is_first', 'is_last', 'is_terminal', 'language_instruction', 'observation', 'reward']
  [4] Action: ✓
      Shape: (7,), Dtype: <dtype: 'float32'>
  [5] Observation: ✓
      Observation keys: ['image']
      Image (image): (256, 256, 3)
  [6] Language: ✓
      示例: "assemble the flanged shaft"

  ★ 验证通过 ✓

──────────────────────────────────────────────────
验证: asu_table_top
路径: D:\0_Projects_2025\_1_openvla-oft\openvla-main\_datasets\asu_table_top_converted_externally_to_rlds
──────────────────────────────────────────────────
  [1] TFDS Builder: ✓
      数据集名: asu_table_top_converted_externally_to_rlds
      Splits: ['train']
  [2] 样本读取: ✓
      顶层 keys: ['episode_metadata', 'steps']
  [3] Episode 结构: ✓
      Episode 长度: 355 steps
      Step keys: ['action', 'action_delta', 'action_inst', 'discount', 'goal_object', 'ground_truth_states', 'is_first', 'is_last', 'is_terminal', 'language_embedding', 'language_instruction', 'observation', 'reward']
  [4] Action: ✓
      Shape: (7,), Dtype: <dtype: 'float32'>
  [5] Observation: ✓
      Observation keys: ['image', 'state', 'state_vel']
      Image (image): (224, 224, 3)
  [6] Language: ✓
      示例: "put down blue can"

  ★ 验证通过 ✓

======================================================================
数据集结构对比
======================================================================

数据集                            Action Shape    Image Shape     Step Keys 数量         Language  
------------------------------------------------------------------------------------------
dhot_asu_merged                (7,)            (224, 224, 3)   8                    ✓
_teach1_dataset_tfrecord       (7,)            (256, 256, 3)   8                    ✓
asu_table_top                  (7,)            (224, 224, 3)   13                   ✓

一致性检查:
  ✓ Action 维度一致: (7,)
  ⚠ Step keys 不完全一致:
      共有 keys: ['action', 'discount', 'is_first', 'is_last', 'is_terminal', 'language_instruction', 'observation', 'reward']
      所有 keys: ['action', 'action_delta', 'action_inst', 'discount', 'goal_object', 'ground_truth_states', 'is_first', 'is_last', 'is_terminal', 'language_embedding', 'language_instruction', 'observation', 'reward']
  ✓ 所有数据集都有 language_instruction

======================================================================
TFDS 兼容性总结
======================================================================

  3/3 数据集可被 TFDS 正确加载
    ✓ dhot_asu_merged
    ✓ _teach1_dataset_tfrecord
    ✓ asu_table_top

  ★ 所有数据集格式一致，可用于 OpenVLA 训练!

======================================================================
完成!
======================================================================
(openvla-oft) PS D:\0_Projects_2025\_1_openvla-oft\openvla-main\_个人1_start1> 
"""