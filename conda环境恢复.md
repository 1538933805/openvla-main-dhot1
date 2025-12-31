# Conda 环境恢复指南

本项目使用 `openvla-oft` conda 环境，提供两种恢复方式。

---

## 环境文件说明

| 文件 | 大小 | 说明 |
|------|------|------|
| `openvla-oft_env.tar.gz` | ~3GB | 离线打包的完整环境（推荐离线使用） |
| `environment_openvla-oft.yml` | - | 完整依赖配置（需联网） |
| `environment_openvla-oft_no-builds.yml` | - | 跨平台依赖配置（需联网） |

---

## 方式一：离线恢复（推荐）

适用于无网络或网络较慢的环境。

### Windows

```powershell
# 1. 创建目标目录（选择你想放环境的位置）
mkdir D:\Anaconda3\envs\openvla-oft

# 2. 解压环境包
tar -xzf openvla-oft_env.tar.gz -C D:\Anaconda3\envs\openvla-oft

# 3. 激活环境
conda activate openvla-oft

# 4. 修复路径（首次使用必须执行）
conda-unpack
```

### Linux / macOS

```bash
# 1. 创建目标目录
mkdir -p ~/anaconda3/envs/openvla-oft

# 2. 解压环境包
tar -xzf openvla-oft_env.tar.gz -C ~/anaconda3/envs/openvla-oft

# 3. 激活环境
source ~/anaconda3/envs/openvla-oft/bin/activate

# 4. 修复路径（首次使用必须执行）
conda-unpack
```

> ⚠️ **注意**：离线包是在 Windows 上打包的，跨平台（如 Linux）使用可能存在兼容性问题，建议使用方式二。

---

## 方式二：在线恢复

适用于有网络连接的环境。

```bash
# 使用完整配置文件
conda env create -f environment_openvla-oft.yml

# 或使用跨平台配置（推荐跨系统使用）
conda env create -f environment_openvla-oft_no-builds.yml

# 激活环境
conda activate openvla-oft
```

---

## 环境关键信息

- **Python 版本**: 3.10.16
- **PyTorch**: 2.2.0+cu121 (CUDA 12.1)
- **TensorFlow**: 2.15.0
- **Transformers**: 4.40.1
- **CUDA 要求**: 12.1+

### 主要依赖包

```
torch==2.2.0+cu121
torchvision==0.17.0+cu121
transformers==4.40.1
accelerate==1.6.0
peft==0.11.1
tensorflow==2.15.0
tensorflow-datasets==4.9.3
timm==0.9.10
wandb==0.19.9
```

---

## 验证安装

激活环境后运行以下命令验证：

```python
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import tensorflow as tf; print(f'TensorFlow: {tf.__version__}')"
```

期望输出：
```
PyTorch: 2.2.0+cu121, CUDA: True
Transformers: 4.40.1
TensorFlow: 2.15.0
```

---

## 常见问题

### Q1: `conda-unpack` 命令找不到？
确保已激活环境后再运行，或直接执行：
```bash
# Windows
D:\Anaconda3\envs\openvla-oft\Scripts\conda-unpack.exe

# Linux/macOS
~/anaconda3/envs/openvla-oft/bin/conda-unpack
```

### Q2: CUDA 不可用？
- 确保目标机器安装了 NVIDIA 驱动
- 驱动版本需支持 CUDA 12.1+
- 检查：`nvidia-smi`

### Q3: 跨平台迁移失败？
Windows 打包的环境直接迁移到 Linux 可能失败，建议：
1. 使用 `environment_openvla-oft_no-builds.yml` 在线安装
2. 或在目标平台重新打包

---

## 打包日期

**2025-12-31** | Windows 10/11 x64 | Conda 4.14.0
