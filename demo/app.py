"""GTCRN Speech Enhancement Interactive Demo."""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import streamlit as st

DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from inference import (
    CHECKPOINTS,
    HOP_LENGTH,
    N_FFT,
    SAMPLE_RATE,
    TEST_CLEAN_DIR,
    TEST_NOISY_DIR,
    WIN_LENGTH,
    enhance_offline,
    enhance_streaming,
    get_device,
    list_test_wavs,
    load_local_wav,
    load_stream_model,
    preprocess_audio,
)
from visualization import plot_spectrograms, plot_waveforms

st.set_page_config(
    page_title="GTCRN 语音降噪 Demo",
    page_icon="🎙️",
    layout="wide",
)

st.title("GTCRN 语音降噪交互式 Demo")
st.markdown(
    "基于 [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) 的轻量级语音增强模型，"
    "支持 VoiceBank-DEMAND 测试样本或自定义带噪音频，可视化对比降噪效果。"
)


@st.cache_resource(show_spinner="正在加载 GTCRN 模型...")
def cached_load_model(checkpoint_name: str):
    return load_stream_model(checkpoint_name)


def compute_metrics(reference: np.ndarray, estimate: np.ndarray, sample_rate: int):
    metrics = {}
    min_len = min(len(reference), len(estimate))
    ref = reference[:min_len]
    est = estimate[:min_len]

    try:
        from pesq import pesq

        metrics["PESQ"] = float(pesq(sample_rate, ref, est, "wb"))
    except Exception as exc:
        metrics["PESQ"] = f"不可用 ({exc})"

    try:
        from pystoi import stoi

        metrics["STOI"] = float(stoi(ref, est, sample_rate, extended=False))
    except Exception as exc:
        metrics["STOI"] = f"不可用 ({exc})"

    return metrics


def read_uploaded_audio(uploaded_file):
    audio_bytes = uploaded_file.read()
    audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    return audio, sr


test_noisy_files = list_test_wavs("noisy")
test_clean_files = list_test_wavs("clean")

with st.sidebar:
    st.header("设置")
    checkpoint_name = st.selectbox(
        "预训练权重",
        options=list(CHECKPOINTS.keys()),
        format_func=lambda key: CHECKPOINTS[key]["label"],
        index=0,
    )
    inference_mode = st.radio(
        "推理模式",
        options=["streaming", "offline"],
        format_func=lambda x: "流式推理 (Streaming)" if x == "streaming" else "离线推理 (Offline)",
        index=0,
    )
    device = get_device()
    st.info(f"运行设备: `{device}`")

    st.divider()
    st.subheader("STFT 参数 (GTCRN 官方配置)")
    st.write(f"- 采样率: {SAMPLE_RATE} Hz")
    st.write(f"- n_fft: {N_FFT} (窗长 {WIN_LENGTH / SAMPLE_RATE * 1000:.0f} ms)")
    st.write(f"- hop_length: {HOP_LENGTH} (帧移 {HOP_LENGTH / SAMPLE_RATE * 1000:.0f} ms)")

    st.divider()
    st.subheader("干净参考音频")
    if test_clean_files:
        clean_ref_name = st.selectbox(
            "VoiceBank-DEMAND test/clean",
            options=test_clean_files,
            index=0,
        )
    else:
        clean_ref_name = None
        st.warning("未找到 VoiceBank-DEMAND-16k/test/clean 目录")

input_mode = st.radio(
    "输入方式",
    options=["dataset", "upload"],
    format_func=lambda x: "VoiceBank 测试集样本" if x == "dataset" else "上传自定义音频",
    horizontal=True,
)

noisy_file = None
dataset_sample = None

if input_mode == "dataset":
    if not test_noisy_files:
        st.error(f"未找到测试集带噪文件: {TEST_NOISY_DIR}")
    else:
        dataset_sample = st.selectbox(
            "选择带噪样本 (test/noisy)",
            options=test_noisy_files,
            index=0,
        )
        if dataset_sample in test_clean_files:
            st.caption(f"将自动配对干净参考: `test/clean/{dataset_sample}`")
        else:
            st.caption(f"将使用侧边栏指定的干净参考: `test/clean/{clean_ref_name}`")
else:
    noisy_file = st.file_uploader(
        "上传带噪音频 (WAV)",
        type=["wav"],
        help="支持任意采样率，会自动重采样到 16 kHz 单声道",
    )
    if clean_ref_name:
        st.caption(f"PESQ/STOI 将使用侧边栏干净参考: `test/clean/{clean_ref_name}`")

process = st.button("开始降噪", type="primary", use_container_width=True)

if process:
    if input_mode == "dataset" and not test_noisy_files:
        st.stop()
    if input_mode == "upload" and noisy_file is None:
        st.error("请先上传带噪音频文件。")
        st.stop()

    try:
        stream_model, offline_model, device = cached_load_model(checkpoint_name)
    except Exception as exc:
        st.error(f"模型加载失败: {exc}")
        st.stop()

    if input_mode == "dataset":
        noisy_raw, noisy_sr = load_local_wav(TEST_NOISY_DIR / dataset_sample)
        clean_name = dataset_sample if dataset_sample in test_clean_files else clean_ref_name
    else:
        noisy_raw, noisy_sr = read_uploaded_audio(noisy_file)
        clean_name = clean_ref_name

    noisy, sr = preprocess_audio(noisy_raw, noisy_sr)

    clean = None
    if clean_name and (TEST_CLEAN_DIR / clean_name).exists():
        clean_raw, clean_sr = load_local_wav(TEST_CLEAN_DIR / clean_name)
        clean, _ = preprocess_audio(clean_raw, clean_sr)
        min_len = min(len(noisy), len(clean))
        noisy = noisy[:min_len]
        clean = clean[:min_len]

    progress = st.progress(0.0, text="正在处理...")
    status = st.empty()
    start = time.perf_counter()

    if inference_mode == "streaming":
        def update_progress(ratio: float):
            progress.progress(ratio, text=f"流式推理中... {ratio * 100:.1f}%")

        enhanced = enhance_streaming(
            stream_model,
            noisy,
            device,
            progress_callback=update_progress,
        )
    else:
        progress.progress(0.5, text="离线推理中...")
        enhanced = enhance_offline(offline_model, noisy, device)
        progress.progress(1.0, text="完成")

    elapsed = time.perf_counter() - start
    min_len = min(len(noisy), len(enhanced))
    noisy = noisy[:min_len]
    enhanced = enhanced[:min_len]
    if clean is not None:
        clean = clean[:min_len]

    progress.progress(1.0, text="处理完成")
    status.success(
        f"降噪完成 | 时长 {min_len / sr:.2f}s | 耗时 {elapsed:.2f}s | "
        f"RTF {elapsed / (min_len / sr):.3f}"
    )

    st.divider()
    st.subheader("音频试听")

    audio_col1, audio_col2, audio_col3 = st.columns(3)
    with audio_col1:
        st.markdown("**带噪输入**")
        st.audio(noisy, sample_rate=sr)
    with audio_col2:
        st.markdown("**降噪输出**")
        st.audio(enhanced, sample_rate=sr)
        wav_buffer = io.BytesIO()
        sf.write(wav_buffer, enhanced, sr, format="WAV")
        st.download_button(
            label="下载降噪音频",
            data=wav_buffer.getvalue(),
            file_name="enhanced.wav",
            mime="audio/wav",
            use_container_width=True,
        )
    with audio_col3:
        if clean is not None:
            st.markdown(f"**干净参考** (`{clean_name}`)")
            st.audio(clean, sample_rate=sr)

    if clean is not None:
        st.subheader("客观评价指标 (相对干净参考)")
        metric_col1, metric_col2 = st.columns(2)
        noisy_metrics = compute_metrics(clean, noisy, sr)
        enhanced_metrics = compute_metrics(clean, enhanced, sr)

        with metric_col1:
            st.markdown("**带噪输入**")
            st.metric("PESQ", noisy_metrics["PESQ"])
            st.metric("STOI", noisy_metrics["STOI"])
        with metric_col2:
            st.markdown("**降噪输出**")
            st.metric("PESQ", enhanced_metrics["PESQ"])
            st.metric("STOI", enhanced_metrics["STOI"])

    st.subheader("波形对比")
    wave_fig = plot_waveforms(noisy, enhanced, sr, clean=clean)
    st.pyplot(wave_fig, use_container_width=True)

    st.subheader("语谱图对比")
    spec_fig = plot_spectrograms(noisy, enhanced, sr, clean=clean)
    st.pyplot(spec_fig, use_container_width=True)

else:
    st.info("选择测试集样本或上传带噪音频后，点击「开始降噪」即可体验。")

    with st.expander("使用说明"):
        st.markdown(
            """
            1. 权重从本地 `checkpoints/` 加载（vctk / dns3）。
            2. 推荐使用 **VoiceBank 测试集样本**，带噪与干净音频自动配对。
            3. 也可上传自定义 WAV；PESQ/STOI 使用侧边栏指定的 `test/clean` 参考音频。
            4. **流式推理**按 STFT 帧逐帧处理（hop=16 ms），模拟实时部署场景。
            5. 启动命令：`streamlit run demo/app.py`
            """
        )
