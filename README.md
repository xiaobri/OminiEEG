# OmniEEG Challenge 2026 复赛

v10 更新 reliability_02。两组公开被试划分上，14 项平均平衡准确率分别由 65.45% 提高至 65.62%、由 65.97% 提高至 66.16%。[验证报告](validation-v10.md)

[下载 v10 开发包](https://github.com/xiaobri/OminiEEG/releases/download/v10/OmniEEG-semi-14.zip) · [v9 归档](https://github.com/xiaobri/OminiEEG/releases/tag/v9)

附件 SHA-256 为 `367c89f933d06f672fdf784501e2183a7b748c6b9bcdef8d7da36d09a7ebf1d6`。

## 在主办方共享资源池重建

解压附件，进入 `submission` 目录，将 `PLATFORM_JOB_ID` 设置为本次平台作业的真实 ID。

```bash
python training/rebuild_all.py --downstream-dir /path/to/downstream --work-dir /path/to/work --output /path/to/OmniEEG-official.zip --platform-job-id "$PLATFORM_JOB_ID"
```

提交此次作业生成的 ZIP 和该次任务 ID。收据将任务 ID 与源码配置、14 份 checkpoint 及 ZIP 的哈希绑定。[任务清单](submission/manifest.json) · [官方手册](https://challenge.omni-intel.cn/handbook.html)
