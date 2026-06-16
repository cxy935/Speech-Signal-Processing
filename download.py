# download_dataset.py
from huggingface_hub import snapshot_download
import os

# 设置镜像站，提升国内下载速度
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 开始下载，本地会自动断点续传，非常省心
snapshot_download(
    repo_id="JacobLinCool/VoiceBank-DEMAND-16k",
    repo_type="dataset",
    local_dir="./VoiceBank-DEMAND-16k",
    resume_download=True
)