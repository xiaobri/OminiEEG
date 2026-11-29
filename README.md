# OmniEEG Challenge 2026 复赛

v8 更新刺激识别和睡眠分期。沿用 v7.2 报告的三次公开被试划分，14 项平均平衡准确率由 63.90% 提高到 65.17%。覆盖全部 30 名刺激识别被试的五折验证中，平衡准确率由 30.42% 提高到 54.81%。[逐项验证与被试差异](validation-v8.md)

[下载 v8 完整开发包](https://github.com/xiaobri/OminiEEG/releases/download/v8/OmniEEG-semi-14.zip) · [v7.2 归档](https://github.com/xiaobri/OminiEEG/releases/tag/v7.2)

附件 SHA-256 为 `acfa9c90905ce814c95a54fb3fb0a8e073a0d42b9e616f7b7a15debf78cbafe5`。

## 在主办方共享资源池重建

解压附件，进入 `submission` 目录，将 `PLATFORM_JOB_ID` 设置为本次平台作业的真实 ID。

```bash
python training/rebuild_all.py --downstream-dir /path/to/downstream --work-dir /path/to/work --output /path/to/OmniEEG-official.zip --platform-job-id "$PLATFORM_JOB_ID"
```

提交此次作业生成的 ZIP 和该次任务 ID。收据将任务 ID 与源码配置、14 份 checkpoint 及 ZIP 的哈希绑定。[任务清单](submission/manifest.json) · [官方手册](https://challenge.omni-intel.cn/handbook.html)
