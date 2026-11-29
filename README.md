# OmniEEG Challenge 2026 复赛

v9 更新 motor_02。沿用 v8 的两组公开被试划分，14 项平均平衡准确率分别由 65.17% 提高至 65.45%、由 65.79% 提高至 65.97%。[验证与被试差异](validation-v9.md)

[下载 v9 完整开发包](https://github.com/xiaobri/OminiEEG/releases/download/v9/OmniEEG-semi-14.zip) · [v8 归档](https://github.com/xiaobri/OminiEEG/releases/tag/v8)

附件 SHA-256 为 `87ef67a0d3c935e2298bb8d6dddc9e5fa88e675b2153e012e5b07474d6dcbb75`。

## 在主办方共享资源池重建

解压附件，进入 `submission` 目录，将 `PLATFORM_JOB_ID` 设置为本次平台作业的真实 ID。

```bash
python training/rebuild_all.py --downstream-dir /path/to/downstream --work-dir /path/to/work --output /path/to/OmniEEG-official.zip --platform-job-id "$PLATFORM_JOB_ID"
```

提交此次作业生成的 ZIP 和该次任务 ID。收据将任务 ID 与源码配置、14 份 checkpoint 及 ZIP 的哈希绑定。[任务清单](submission/manifest.json) · [官方手册](https://challenge.omni-intel.cn/handbook.html)
