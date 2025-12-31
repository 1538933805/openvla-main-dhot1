# Install minimal dependencies (`torch`, `transformers`, `timm`, `tokenizers`, ...)
# > pip install -r https://raw.githubusercontent.com/openvla/openvla/main/requirements-min.txt
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import json
import numpy as np
import torch

# Load Processor & VLA
processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)

vla = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b", 
    # attn_implementation="flash_attention_2",  # [Optional] Requires `flash_attn`
    torch_dtype=torch.bfloat16, 
    low_cpu_mem_usage=True, 
    trust_remote_code=True
).to("cuda:0")

# 加载本地测试图片（替代摄像头输入）
image = Image.open("./_个人1_start1/test1.png").convert("RGB")

# 编写提示词（prompt）
prompt = "In: What actions should the robot take to {Move Up}?\nOut:"

# 处理输入
inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)

print("inputs:\n", inputs)
print("inputs.shape:\n", inputs.pixel_values.shape)
for k, v in inputs.items():
    print(f"{k}: {v.shape}")

# ============= 方法1: 使用 generate() 生成动作序列 =============
print("\n" + "="*60)
print("方法1: 使用 generate() 生成动作序列")
print("="*60)

# 设置生成参数
generated_ids = vla.generate(
    **inputs,
    max_new_tokens=512,  # 生成更多 token 以获取动作序列
    do_sample=False,
    temperature=1.0,
)

print(f"Generated token IDs shape: {generated_ids.shape}")
print(f"Generated token IDs: {generated_ids}")

# 解码生成的 tokens
generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(f"\nGenerated text:\n{generated_text}")

# 从生成的文本中提取动作序列
# OpenVLA 生成的动作通常是格式化的文本，需要解析
print(f"\nRaw generated text for parsing:\n{generated_text}")

# ============= 方法2: 循环调用 predict_action() 生成序列 =============
print("\n" + "="*60)
print("方法2: 循环调用 predict_action() 生成动作序列")
print("="*60)

num_steps = 10  # 预测多少步
action_sequence = []

for step in range(num_steps):
    # 每次预测一个动作
    action = vla.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
    
    # action 是一个元组: (action_array, hidden_state)
    action_array = action[0]  # 7-DoF 动作
    
    print(f"Step {step + 1}: {action_array}")
    action_sequence.append(action_array)
    
    # 注意: 这种方法得到的是相同的预测，因为输入没有变化
    # 在真实场景中，需要执行动作后更新图像再预测

# 将动作序列转换为 numpy 数组
action_sequence = np.array(action_sequence)
print(f"\nAction sequence shape: {action_sequence.shape}")
print(f"Action sequence:\n{action_sequence}")

# 保存动作序列
np.savetxt('./_个人1_start1/csv/action_sequence.csv', action_sequence, delimiter=',')
print("\nAction sequence saved to action_sequence.csv")

# ============= 方法3: 使用 generate() 并解析 action tokens =============
print("\n" + "="*60)
print("方法3: 使用 generate() 并手动解析 action tokens")
print("="*60)

# OpenVLA 使用特殊的 action tokenizer 来编码/解码动作
# 动作被编码为特殊的 token
try:
    # 获取 action tokenizer
    action_tokenizer = vla.get_action_tokenizer()
    
    # 设置生成参数以生成多个动作
    generated_ids = vla.generate(
        **inputs,
        max_new_tokens=256,  # 每个动作大约需要 7-10 个 token
        do_sample=False,
        num_return_sequences=1,
    )
    
    # 获取生成的 token IDs（跳过输入部分）
    input_length = inputs.input_ids.shape[1]
    generated_tokens = generated_ids[:, input_length:]
    
    print(f"Generated action tokens shape: {generated_tokens.shape}")
    print(f"Generated action tokens: {generated_tokens}")
    
    # 尝试解码动作 tokens
    # 注意：这需要根据 OpenVLA 的具体实现来调整
    decoded_actions = []
    
    # OpenVLA 的动作 token 通常是连续的，每 7 个 token 表示一个 7-DoF 动作
    # 但具体格式需要查看 action_tokenizer 的实现
    
    print("\nNote: 动作序列的解析需要根据 OpenVLA 的 action tokenizer 实现")
    print("action_tokenizer 方法:", dir(action_tokenizer))
    
except Exception as e:
    print(f"方法3 遇到错误: {e}")
    print("OpenVLA 可能没有直接的方法来生成多步动作序列")

# ============= 总结 =============
print("\n" + "="*60)
print("总结")
print("="*60)
print("""
OpenVLA 模型主要设计用于单步动作预测，而不是多步序列预测。

如果需要多步动作序列，有以下几种方案：

1. **闭环预测**（推荐）:
   - 预测一个动作 -> 执行动作 -> 获取新图像 -> 预测下一个动作
   - 这是最符合 OpenVLA 设计理念的方式

2. **开环预测**（当前方法2）:
   - 用相同输入预测多次
   - 结果会是相同的动作重复多次（因为输入相同）

3. **批量预测**:
   - 使用不同的图像或 prompt 批量预测
   - 需要准备多个输入

4. **微调模型**:
   - 如果需要真正的序列预测，可能需要修改或微调模型架构
""")

# 保存最终的动作序列到 JSON
action_sequence_list = action_sequence.tolist()
output_data = {
    "num_steps": num_steps,
    "action_sequence": action_sequence_list,
    "action_shape": list(action_sequence.shape),
    "note": "相同输入会产生相同的预测，实际应用中需要闭环控制"
}

with open("./_个人1_start1/json/action_sequence_output.json", "w") as f:
    json.dump(output_data, f, indent=4)

print("\nAction sequence data saved to action_sequence_output.json")











""" 输出备份1
(openvla-oft) PS D:\0_Projects_2025\_1_openvla-oft\openvla-main> & D:/Anaconda3/envs/openvla-oft/python.exe d:/0_Projects_2025/_1_openvla-oft/openvla-main/_个人1_start1/1_getting_started_预测动作序 列.py
2025-12-30 11:39:46.308790: I tensorflow/core/util/port.cc:113] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
WARNING:tensorflow:From D:\Anaconda3\envs\openvla-oft\lib\site-packages\keras\src\losses.py:2976: The name tf.losses.sparse_softmax_cross_entropy is deprecated. Please use tf.compat.v1.losses.sparse_softmax_cross_entropy instead.

D:\Anaconda3\envs\openvla-oft\lib\site-packages\huggingface_hub\file_download.py:896: FutureWarning: `resume_download` is deprecated and will be removed in version 1.0.0. Downloads always resume when possible. If you want to force a new download, use `force_download=True`.
  warnings.warn(
D:\Anaconda3\envs\openvla-oft\lib\site-packages\huggingface_hub\file_download.py:896: FutureWarning: `resume_download` is deprecated and will be removed in version 1.0.0. Downloads always resume when possible. If you want to force a new download, use `force_download=True`.
  warnings.warn(
Loading checkpoint shards: 100%|████████████████████████████████████| 3/3 [00:00<00:00,  6.04it/s]
D:\Anaconda3\envs\openvla-oft\lib\site-packages\huggingface_hub\file_download.py:896: FutureWarning: `resume_download` is deprecated and will be removed in version 1.0.0. Downloads always resume when possible. If you want to force a new download, use `force_download=True`.
  warnings.warn(
inputs:
 {'input_ids': tensor([[    1,   512, 29901,  1724,  8820,   881,   278, 19964,  2125,   304,
           426, 16619,  5020, 29913, 29973,    13,  3744, 29901]],
       device='cuda:0'), 'attention_mask': tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]],
       device='cuda:0'), 'pixel_values': tensor([[[[-2.6562e-01, -2.3242e-01, -2.1484e-01,  ..., -1.1953e+00,
           -1.2109e+00, -1.1562e+00],
          [-2.6562e-01, -2.4902e-01, -1.4648e-01,  ..., -1.2109e+00,
           -1.2109e+00, -1.1562e+00],
          [-3.3398e-01, -2.4902e-01, -1.9727e-01,  ..., -1.2578e+00,
           -1.2266e+00, -1.2109e+00],
          ...,
          [-7.9688e-01, -7.6562e-01, -7.3047e-01,  ...,  6.6016e-01,
            5.8984e-01,  6.6016e-01],
          [-7.9688e-01, -7.8125e-01, -7.4609e-01,  ...,  5.7422e-01,
            5.2344e-01,  6.7578e-01],
          [-7.9688e-01, -8.1641e-01, -7.4609e-01,  ...,  5.8984e-01,
            5.0781e-01,  5.8984e-01]],

         [[ 1.6724e-02,  5.1758e-02,  5.1758e-02,  ..., -1.0547e+00,
           -1.0703e+00, -1.0156e+00],
          [-7.8583e-04,  1.6724e-02,  1.2207e-01,  ..., -1.0703e+00,
           -1.0703e+00, -1.0156e+00],
          [-3.5889e-02,  3.4180e-02,  6.9336e-02,  ..., -1.1094e+00,
           -1.0547e+00, -1.0391e+00],
          ...,
          [-6.3281e-01, -6.1328e-01, -5.4297e-01,  ...,  8.7500e-01,
            8.3984e-01,  9.1016e-01],
          [-5.7812e-01, -5.6250e-01, -5.2734e-01,  ...,  8.3984e-01,
            7.8906e-01,  9.2969e-01],
          [-5.7812e-01, -5.9766e-01, -5.6250e-01,  ...,  8.5938e-01,
            8.0469e-01,  8.7500e-01]],

         [[ 4.6094e-01,  4.7852e-01,  5.3125e-01,  ..., -7.2656e-01,
           -7.4219e-01, -6.9141e-01],
          [ 4.6094e-01,  4.9609e-01,  6.1719e-01,  ..., -7.2656e-01,
           -7.4219e-01, -6.9141e-01],
          [ 3.9062e-01,  4.6094e-01,  5.3125e-01,  ..., -7.9688e-01,
           -7.4219e-01, -7.0703e-01],
          ...,
          [-1.6797e-01, -1.3281e-01, -8.0078e-02,  ...,  1.2969e+00,
            1.2500e+00,  1.3203e+00],
          [-1.3281e-01, -1.1523e-01, -8.0078e-02,  ...,  1.2109e+00,
            1.1797e+00,  1.3359e+00],
          [-1.6797e-01, -1.8457e-01, -1.3281e-01,  ...,  1.2109e+00,
            1.1797e+00,  1.2656e+00]],

         [[-1.5332e-01, -1.3770e-01, -1.2988e-01,  ..., -5.7812e-01,
           -5.8594e-01, -5.6250e-01],
          [-1.5332e-01, -1.4551e-01, -9.8145e-02,  ..., -5.8594e-01,
           -5.8594e-01, -5.6250e-01],
          [-1.8457e-01, -1.4551e-01, -1.2158e-01,  ..., -6.0938e-01,
           -5.9375e-01, -5.8594e-01],
          ...,
          [-3.9648e-01, -3.8086e-01, -3.6523e-01,  ...,  2.7148e-01,
            2.3926e-01,  2.7148e-01],
          [-3.9648e-01, -3.8867e-01, -3.7305e-01,  ...,  2.3145e-01,
            2.0801e-01,  2.7930e-01],
          [-3.9648e-01, -4.0430e-01, -3.7305e-01,  ...,  2.3926e-01,
            2.0020e-01,  2.3926e-01]],

         [[-8.2520e-02, -6.6895e-02, -6.6895e-02,  ..., -5.6250e-01,
           -5.7031e-01, -5.4688e-01],
          [-9.0332e-02, -8.2520e-02, -3.5400e-02,  ..., -5.7031e-01,
           -5.7031e-01, -5.4688e-01],
          [-1.0596e-01, -7.4707e-02, -5.8838e-02,  ..., -5.8594e-01,
           -5.6250e-01, -5.5469e-01],
          ...,
          [-3.7305e-01, -3.6523e-01, -3.3398e-01,  ...,  3.0273e-01,
            2.8711e-01,  3.1836e-01],
          [-3.4961e-01, -3.4180e-01, -3.2617e-01,  ...,  2.8711e-01,
            2.6367e-01,  3.2617e-01],
          [-3.4961e-01, -3.5742e-01, -3.4180e-01,  ...,  2.9492e-01,
            2.7148e-01,  3.0273e-01]],

         [[ 1.9653e-02,  2.7466e-02,  5.1025e-02,  ..., -5.1562e-01,
           -5.2344e-01, -4.9805e-01],
          [ 1.9653e-02,  3.5400e-02,  9.0332e-02,  ..., -5.1562e-01,
           -5.2344e-01, -4.9805e-01],
          [-1.1780e-02,  1.9653e-02,  5.1025e-02,  ..., -5.4688e-01,
           -5.2344e-01, -5.0781e-01],
          ...,
          [-2.6367e-01, -2.4707e-01, -2.2363e-01,  ...,  3.9648e-01,
            3.7305e-01,  4.0430e-01],
          [-2.4707e-01, -2.3926e-01, -2.2363e-01,  ...,  3.5742e-01,
            3.4180e-01,  4.1211e-01],
          [-2.6367e-01, -2.7148e-01, -2.4707e-01,  ...,  3.5742e-01,
            3.4180e-01,  3.8086e-01]]]], device='cuda:0', dtype=torch.bfloat16)}
inputs.shape:
 torch.Size([1, 6, 224, 224])
input_ids: torch.Size([1, 18])
attention_mask: torch.Size([1, 18])
pixel_values: torch.Size([1, 6, 224, 224])

============================================================
方法1: 使用 generate() 生成动作序列
============================================================
D:\Anaconda3\envs\openvla-oft\lib\site-packages\timm\models\vision_transformer.py:87: UserWarning: 1Torch was not compiled with flash attention. (Triggered internally at ..\aten\src\ATen\native\transformers\cuda\sdp_utils.cpp:263.)
  x = F.scaled_dot_product_attention(
Generated token IDs shape: torch.Size([1, 26])
Generated token IDs: tensor([[    1,   512, 29901,  1724,  8820,   881,   278, 19964,  2125,   304,
           426, 16619,  5020, 29913, 29973,    13,  3744, 29901, 31880, 31804,
         31829, 31874, 31863, 31857, 31872,     2]], device='cuda:0')

Generated text:
In: What actions should the robot take to {Move Up}?
Out:ً들群ự健ਿŸ

Raw generated text for parsing:
In: What actions should the robot take to {Move Up}?
Out:ً들群ự健ਿŸ

============================================================
方法2: 循环调用 predict_action() 生成动作序列
============================================================
Step 1: -0.0026692039756214085
Step 2: -0.0026692039756214085
Step 3: -0.0026692039756214085
Step 4: -0.0026692039756214085
Step 5: -0.0026692039756214085
Step 6: -0.0026692039756214085
Step 7: -0.0026692039756214085
Step 8: -0.0026692039756214085
Step 9: -0.0026692039756214085
Step 10: -0.0026692039756214085

Action sequence shape: (10,)
Action sequence:
[-0.0026692 -0.0026692 -0.0026692 -0.0026692 -0.0026692 -0.0026692
 -0.0026692 -0.0026692 -0.0026692 -0.0026692]

Action sequence saved to action_sequence.csv

============================================================
方法3: 使用 generate() 并手动解析 action tokens
============================================================
方法3 遇到错误: 'OpenVLAForActionPrediction' object has no attribute 'get_action_tokenizer'        
OpenVLA 可能没有直接的方法来生成多步动作序列

============================================================
总结
============================================================

OpenVLA 模型主要设计用于单步动作预测，而不是多步序列预测。

如果需要多步动作序列，有以下几种方案：

1. **闭环预测**（推荐）:
   - 预测一个动作 -> 执行动作 -> 获取新图像 -> 预测下一个动作
   - 这是最符合 OpenVLA 设计理念的方式

2. **开环预测**（当前方法2）:
   - 用相同输入预测多次
   - 结果会是相同的动作重复多次（因为输入相同）

3. **批量预测**:
   - 使用不同的图像或 prompt 批量预测
   - 需要准备多个输入

4. **微调模型**:
   - 如果需要真正的序列预测，可能需要修改或微调模型架构


Action sequence data saved to action_sequence_output.json
"""