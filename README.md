# OmniEEG Challenge 2026 复赛

[下载 v11.7 已核验开发包](https://github.com/xiaobri/OminiEEG/releases/download/v11.7/OmniEEG-semi-14.zip) · [本版本验证报告](validation-v11.7.md) · [v10 归档](https://github.com/xiaobri/OminiEEG/releases/tag/v10)

本版本更新 disease_02、motor_01、sleep_01、sleep_02、ssvep_01、disease_01。每项任务使用一份 checkpoint，各任务共用公开 CBraMod 初始权重。

附件 SHA-256 为 `5f866b4d13c6a1be588120e1655f8d10bdc661456557e39e4c1a7b62c25410c3`。

## 在主办方共享资源池重建

解压完整开发包，进入 submission 目录。将 PLATFORM_JOB_ID 与 PLATFORM_IMAGE 分别设为本次官方作业的真实 ID 和实际镜像标识，替换下方数据与工作目录。

```bash
python training/rebuild_all.py --downstream-dir /path/to/downstream --work-dir /path/to/work --output /path/to/OmniEEG-official.zip --platform-job-id "$PLATFORM_JOB_ID" --platform-image "$PLATFORM_IMAGE"
```

在主办方指定环境中对当次作业的 ZIP 解压运行官方校验器。提交该 ZIP 和该次作业的 ID，保留同目录的 .receipt.json 以核对代码、配置、14 份任务权重和完整压缩包的 SHA-256。[主办方手册](https://challenge.omni-intel.cn/handbook.html?dl=1)
