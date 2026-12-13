# OmniEEG Challenge 2026 复赛

## v12.0.2 公开 rc8 预检通过

[下载完整 ZIP](https://github.com/xiaobri/OminiEEG/releases/download/v12.0.2/OmniEEG-v12.0.2-player_package.zip) · [下载预检报告](https://github.com/xiaobri/OminiEEG/releases/download/v12.0.2/validation_results.json) · [下载 SHA-256 清单](https://github.com/xiaobri/OminiEEG/releases/download/v12.0.2/SHA256SUMS.txt)

**请使用 v12.0.2 的完整 ZIP。** v12.0.1 无法通过组委会 rc8 预检。GitHub 自动生成的 Source code 不含权重。

v12.0.2 按 v1.0 规范用任务名索引 `tasks`，在 `artifacts` 中列出六组材料，用官方脚本重新生成 `file_sha256`，并修复评测器调用 `load_model` 和 `predict` 时导入包内模块的问题。沿用 v12.0 的 14 份任务权重和共享 CBraMod 权重。14 个任务各抽取 4 个公开窗口，修复前后的预测分数逐字节一致。

本地使用组委会公开评测包 `1.0.0-rc8`。完整目录和解压副本均通过预检，清单登记的 103 个文件全部通过 SHA-256 校验。解压副本在 CPU 和 CUDA 上都通过了 `disease_01`、`motor_02` 两个模拟任务。预检不执行训练，也不代表隐藏测试成绩。此开发包没有官方训练作业号。

ZIP 的 SHA-256 为 `2bf689bb84400385e91c99015612bc88b08ab4b87b5fdc351c23ebbf953d1f6f`。在空目录中下载 ZIP 和 SHA256SUMS.txt，然后执行以下命令，核对 ZIP 及解压后的 104 个文件。

```bash
unzip OmniEEG-v12.0.2-player_package.zip
sha256sum -c SHA256SUMS.txt
```

按[官网提交页](https://challenge.omni-intel.cn/submit)的要求，将解压出的完整 `player_package/` 上传至本队 COS，并将同一个 ZIP 上传至官网。预检报告和 SHA-256 清单放在包外。修改文件后需重新计算哈希、预检并同步更新两处。

## 模型与训练

v12.0 将 `emotion_01` 的训练从 35 轮延长到 56 轮，并调整学习率。111 名公开被试的五折平衡准确率从 **66.09% 提高到 67.41%**。第二组种子的五折复核为 66.12% → 66.87%。分设备的结果见[验证报告](validation-v12.0.md)。

[v12.0 训练包及原始开发附件](https://github.com/xiaobri/OminiEEG/releases/tag/v12.0) · [共享资源池训练说明](official-training/README.zh.md) · [v11.7 归档](https://github.com/xiaobri/OminiEEG/releases/tag/v11.7)

正式作业使用平台实际作业 ID 和镜像标识。归档的 v12.0 训练包仍使用旧格式，重新训练时请采用 v12.0.2 的推理入口与清单格式，并对实际生成的文件重新运行官方哈希刷新和预检。
