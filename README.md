# OmniEEG Challenge 2026 复赛

v12.0 将 `emotion_01` 的训练从 35 轮延长到 56 轮，并调整学习率。111 名公开被试的五折平衡准确率从 **66.09% 提高到 67.41%**。第二组种子的五折复核为 66.12% → 66.87%。分设备的结果见[验证报告](validation-v12.0.md)。

| 下载 | 用途 |
|---|---|
| [官方资源池训练包](https://github.com/xiaobri/OminiEEG/releases/download/v12.0/OmniEEG-w006-training-only.zip) | 在官方资源池重训全部 14 项任务并生成正式交付材料，附运行说明。 |
| [本地开发参考包](https://github.com/xiaobri/OminiEEG/releases/download/v12.0/OmniEEG-development-reference.zip) | 离线重放，包含本地验证用的 14 份任务权重及对应代码。 |
| [校验文件](https://github.com/xiaobri/OminiEEG/releases/download/v12.0/SHA256SUMS.txt) | 核对两份下载文件的 SHA-256。 |

正式运行时使用平台显示的作业 ID 和镜像标识。预检通过后，将作业输出的完整 `player_package` 放入本队 COS，再向官网上传同一版本的 ZIP。训练包中的入口会核对代码、配置、各任务权重、ZIP 与收据。[运行说明](official-training/README.zh.md) · [主办方提交页](https://challenge.omni-intel.cn/submit)

前一版的六项模型更新及验证结果见 [v11.7 归档](https://github.com/xiaobri/OminiEEG/releases/tag/v11.7)。
