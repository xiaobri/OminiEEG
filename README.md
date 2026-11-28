# OmniEEG Challenge 2026 复赛

[下载 v6 本地研发包](https://github.com/xiaobri/OminiEEG/releases/download/v6/OmniEEG-semi-14.zip) · [保留的 v5.1 版本](https://github.com/xiaobri/OminiEEG/releases/tag/v5.1)

七个分赛道共 14 项任务使用相同的公开 CBraMod 初始权重。每项任务使用一个 checkpoint，对每个 EEG 窗口独立预测。固定留出被试上，14 项平均平衡准确率从 62.97% 提高至 **63.90%**，增加 0.93 个百分点。赛事排名由组委会按分赛道名次计算。[各任务与分赛道实测结果](validation-v6.md)

开发包 SHA-256 为 `fae53f0debcc73fe9ee5b38bf45382e5224c8657e72cd74b54c8b3996984f816`。正式提交使用主办方共享资源池产出的 ZIP 和该平台的真实作业 ID。[官方参赛手册](https://challenge.omni-intel.cn/handbook.html)

## 在主办方资源池重建

在平台作业中将 `PLATFORM_JOB_ID` 设置为该次真实作业 ID，在解压后的 `submission` 目录执行以下命令。

```bash
python training/rebuild_all.py --downstream-dir /path/to/downstream --work-dir /path/to/work --output /path/to/OmniEEG-official.zip --platform-job-id "$PLATFORM_JOB_ID"
```

输出 ZIP 旁的收据记录作业 ID、代码配置、14 份 checkpoint 与最终 ZIP 的 SHA-256。[归档推理与数据说明](submission/README.md) · [任务与权重清单](submission/manifest.json) · [训练配置](submission/training/train_config.yaml)
