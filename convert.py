import os
import io
import pyarrow.parquet as pq
from tqdm import tqdm
import soundfile as sf
import numpy as np

# ==================== 请根据实际情况修改这两个路径 ====================
input_dir = r"C:\Users\chenx\Desktop\这学期作业\语音信号\gtcrn-main\gtcrn-main\VoiceBank-DEMAND-16k\data"
output_root = r"C:\Users\chenx\Desktop\这学期作业\语音信号\data\VoiceBank-DEMAND-16k"
# ====================================================================

# 创建输出目录结构
for split in ['train', 'test']:
    for typ in ['clean', 'noisy']:
        os.makedirs(os.path.join(output_root, split, typ), exist_ok=True)

def process_parquet_files(file_list, split_name):
    """处理一组 parquet 分片，提取 clean 和 noisy 音频并保存为 wav"""
    for shard_idx, file_path in enumerate(tqdm(file_list, desc=f"Processing {split_name}")):
        table = pq.read_table(file_path)
        for sample_idx in range(table.num_rows):
            # 获取音频字节流
            clean_bytes = table.column('clean')[sample_idx].as_py()
            noisy_bytes = table.column('noisy')[sample_idx].as_py()
            
            # 从字节流解码音频
            clean_audio, clean_sr = sf.read(io.BytesIO(clean_bytes['bytes']))
            noisy_audio, noisy_sr = sf.read(io.BytesIO(noisy_bytes['bytes']))
            
            # 保存 clean 音频
            clean_path = os.path.join(output_root, split_name, 'clean',
                                      f"{split_name}_{shard_idx:05d}_{sample_idx:06d}.wav")
            sf.write(clean_path, clean_audio, clean_sr)

            # 保存 noisy 音频
            noisy_path = os.path.join(output_root, split_name, 'noisy',
                                      f"{split_name}_{shard_idx:05d}_{sample_idx:06d}.wav")
            sf.write(noisy_path, noisy_audio, noisy_sr)

# 获取输入目录下所有 parquet 文件
all_files = [os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.endswith('.parquet')]
train_files = [f for f in all_files if 'train' in os.path.basename(f)]
test_files  = [f for f in all_files if 'test' in os.path.basename(f)]

print(f"找到 {len(train_files)} 个训练分片, {len(test_files)} 个测试分片")

# 开始转换
if train_files:
    process_parquet_files(train_files, 'train')
if test_files:
    process_parquet_files(test_files, 'test')

print("转换完成！输出目录：", output_root)