# Experiment Summary

Auto-generated from 13 TensorBoard run(s).

## Results Table

| Run ID | 结构 | 损失模式 | TFA r | PCGrad | Epoch | loss_sisnr | ≈SI-SNR(dB) | loss_stoi | val_stoi | val_pesq | RTF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20260601_152858_sisnr_pcgrad | GTCRN | sisnr (A) | - | no | 27 | - | - | - | - | - | - |
| 20260601_153002_sisnr_pcgrad | GTCRN | sisnr (A) | - | no | 199 | -15.2968 | 15.30 | 1.5212 | - | - | - |
| 20260606_173836_baseline_sis | GTCRN | sisnr (A) | - | no | 9 | -14.5795 | 14.58 | 1.5091 | - | - | 0.0005 |
| 20260606_180346_tfa1_r4_sisn | GTCRN+TFA | sisnr (A) | 4 | no | 9 | -14.5599 | 14.56 | 0.4900 | - | - | 0.0006 |
| 20260606_183243_tfa1_r8_sisn | GTCRN+TFA | sisnr (A) | 8 | no | 9 | -14.4555 | 14.46 | 1.5064 | - | - | 0.0006 |
| 20260608_112148_baseline_sis | GTCRN | sisnr (A) | - | no | 49 | -15.0818 | 15.08 | 1.5183 | 0.9310 | 2.6294 | 0.0007 |
| 20260608_115035_baseline_sis | GTCRN | sisnr (A) | - | no | 49 | -14.8831 | 14.88 | 1.5140 | 0.9299 | 2.6665 | 0.0009 |
| 20260608_135318_baseline_fix | GTCRN | fixed (B) | - | no | 30 | -14.9592 | 14.96 | 1.5113 | 0.9290 | 2.6352 | 0.0008 |
| 20260608_142439_tfa1_r4_sisn | GTCRN+TFA | sisnr (A) | 4 | no | 49 | -15.1001 | 15.10 | 0.4820 | 0.9317 | 2.6573 | 0.0009 |
| 20260608_153005_baseline_fix | GTCRN | fixed (B) | - | yes | 30 | -14.9431 | 14.94 | 0.4811 | 0.9303 | 2.6805 | 0.0007 |
| 20260608_172943_tfa1_r8_sisn | GTCRN+TFA | sisnr (A) | 8 | no | 49 | -15.0910 | 15.09 | 1.5186 | 0.9281 | 2.6697 | 0.0009 |
| 20260608_184040_baseline_unc | GTCRN | uncertainty (C) | - | no | 49 | -15.1487 | 15.15 | 1.5193 | 0.9314 | 2.7050 | 0.0005 |
| 20260608_211241_baseline_unc | GTCRN | uncertainty (C) | - | yes | 28 | -14.9549 | 14.95 | 0.4799 | 0.9299 | 2.6864 | 0.0007 |


### TFA 消融解读

- **训练损失 loss_sisnr**：baseline ≈ -14.5795 (~14.58 dB)，TFA-r4 ≈ -14.5599，TFA-r8 ≈ -14.4555。
  TFA-r8 近似 SI-SNR 较 baseline 变化 0.12 dB（同 epoch 数下对比）。
- **STOI 代理损失 loss_stoi**（越低越好）：baseline 0.4900，TFA-r4 **0.4900**，TFA-r8 1.5064。
- **推理 RTF**：baseline 0.0005，TFA-r4 0.0006 （相对开销约 +19%），均远小于 1，满足实时推理。

> **指标说明**：`loss_sisnr` 为负 SI-SNR，近似 dB = −loss_sisnr；`loss_stoi` 为 1−平均帧相关（可 >1），**不是** 0~1 的标准 STOI；标准 STOI 见 `val_stoi`（若已安装 pystoi）。
