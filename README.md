# OmniEEG Challenge 2026 复赛

## v12.0.1 提交清单更新

[下载完整 player_package（ZIP）](https://github.com/xiaobri/OminiEEG/releases/download/v12.0.1/OmniEEG-v12.0-player_package-v1.0.zip) · [下载 SHA-256 清单](https://github.com/xiaobri/OminiEEG/releases/download/v12.0.1/SHA256SUMS.txt)

本次仅更新 v12.0 开发包的 `manifest.json`，补入 `manifest_version`、推理入口、接口版本和六个 `artifacts` 分组。其余 103 个文件与 v12.0 逐字节一致，包含 14 份任务权重和共享的 CBraMod 权重。请下载上方完整 ZIP，GitHub 自动生成的 Source code 压缩包不含权重。

ZIP 的 SHA-256 为 `2960be4975e2d79fcdd6a2848620b3f5d848a3c56faf5e99c18fe545c0cbaa6d`。将 ZIP 和 SHA256SUMS.txt 下载到同一个空目录后，在 Linux 中执行以下命令即可核对 ZIP 和解压后的 104 个文件。

```bash
unzip OmniEEG-v12.0-player_package-v1.0.zip
sha256sum -c SHA256SUMS.txt
```

目录和解压副本均通过本地哈希核对及 14 项推理接口测试。此开发包没有官方作业号，尚未运行组委会 rc8 预检。模型验证结果见 [v12.0 公开数据复核](https://github.com/xiaobri/OminiEEG/blob/v12.0.1/validation-v12.0.md)。

## 模型与训练

v12.0 将 `emotion_01` 的训练从 35 轮延长到 56 轮，并调整学习率。111 名公开被试的五折平衡准确率从 **66.09% 提高到 67.41%**。第二组种子的五折复核为 66.12% → 66.87%。分设备的结果见[验证报告](validation-v12.0.md)。

[v12.0 训练包及原始开发附件](https://github.com/xiaobri/OminiEEG/releases/tag/v12.0) · [共享资源池训练说明](official-training/README.zh.md) · [v11.7 归档](https://github.com/xiaobri/OminiEEG/releases/tag/v11.7)

正式作业使用平台实际作业 ID 和镜像标识。旧版训练包仍使用原清单，重训后请按组委会最新规范核对清单并运行官方哈希刷新和预检。将通过预检的完整 `player_package` 目录上传到本队 COS，向[官网](https://challenge.omni-intel.cn/submit)提交同一份目录生成的 ZIP。
