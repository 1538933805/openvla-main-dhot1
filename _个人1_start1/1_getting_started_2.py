# Install minimal dependencies (`torch`, `transformers`, `timm`, `tokenizers`, ...)
# > pip install -r https://raw.githubusercontent.com/openvla/openvla/main/requirements-min.txt
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import json
import numpy as np
import os

import torch

# Load Processor & VLA
processor = AutoProcessor.from_pretrained("openvla/openvla-7b-finetuned-libero-10", trust_remote_code=True)

vla = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b-finetuned-libero-10", 
    # attn_implementation="flash_attention_2",  # [Optional] Requires `flash_attn`
    torch_dtype=torch.bfloat16, 
    low_cpu_mem_usage=True, 
    trust_remote_code=True
).to("cuda:0")

# Grab image input & format prompt
# image: Image.Image = get_from_camera(...)
# 加载本地测试图片（替代摄像头输入）
image = Image.open("./_个人1_start1/test1.png").convert("RGB")
# prompt = "In: What action should the robot take to {<INSTRUCTION>}?\nOut:"
prompt = "In: What action should the robot take to {Move Up!!!}?\nOut:"

# Predict Action (7-DoF; un-normalize for Libero-10)
inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
action = vla.predict_action(**inputs, unnorm_key="libero_10", do_sample=True)

# Execute...
# robot.act(action, ...)
print("Predicted action:", action)
print("Action type:", type(action))
print("Action shape:", action.shape if hasattr(action, 'shape') else "No shape attribute")


# 检查 action 的结构
if isinstance(action, tuple):
    print('action[0]形状: ', action[0].shape)
    print('action[1]形状: ', action[1].shape)
    
    # 创建目录（如果不存在）
    os.makedirs('./_个人1_start1/csv', exist_ok=True)
    np.savetxt('./_个人1_start1/csv/action_array_0.csv', action[0], delimiter=',')
else:
    # action 直接是数组
    print('action 形状: ', action.shape)
    
    # 创建目录（如果不存在）
    os.makedirs('./_个人1_start1/csv', exist_ok=True)
    np.savetxt('./_个人1_start1/csv/action_array_0.csv', action, delimiter=',')



"将action转换为json"
# 根据 action 的结构进行处理
if isinstance(action, tuple):
    # 提取 action 的两个部分
    action_array = action[0].tolist()  # 将 numpy.ndarray 转为 Python 列表
    hidden_state = action[1].detach().cpu().float().numpy().tolist()   # 将 torch.Tensor 转为 Python 列表
    
    # 构建可序列化的字典
    action_dict = {
        "action_array": action_array,
        "hidden_state": hidden_state
    }
else:
    # action 直接是数组
    action_array = action.tolist() if isinstance(action, np.ndarray) else action.detach().cpu().numpy().tolist()
    
    # 构建可序列化的字典
    action_dict = {
        "action_array": action_array
    }

# 创建目录（如果不存在）
os.makedirs("./_个人1_start1/json", exist_ok=True)

# 保存为 JSON 文件
with open("./_个人1_start1/json/action_output.json", "w") as f:
    json.dump(action_dict, f, indent=4)  # indent=4 使 JSON 更易读

print("Action saved to action_output.json")

"""
说明
action[0] 是一个 numpy.ndarray，我们使用 .tolist() 转为 Python 列表。
action[1] 是一个 torch.Tensor，需要先移动到 CPU（.cpu()），再转为 numpy.ndarray（.numpy()），最后转为 Python 列表（.tolist()）。
json.dump() 会将数据写入 JSON 文件，indent=4 使其更易读。
恢复数据时，需要将列表转回 numpy.ndarray 和 torch.Tensor。
"""

"读取json文件"
# 加载 JSON 文件
with open("./_个人1_start1/json/action_output.json", "r") as f:
    loaded_data = json.load(f)

# 恢复数据
action_array_restored = np.array(loaded_data["action_array"])

if "hidden_state" in loaded_data:
    hidden_state_restored = torch.tensor(loaded_data["hidden_state"])
    restored_action = (action_array_restored, hidden_state_restored)
else:
    restored_action = action_array_restored

print("Restored action:", restored_action)