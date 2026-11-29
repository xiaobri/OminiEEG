# OmniEEG Challenge 2026 复赛

v7.2 更新了情绪识别与睡眠分期的各一项任务。公开数据上三次按被试重新划分，14 项平均平衡准确率从 v6 的 63.73% 提高至 63.90%。在睡眠窗口缺失导联时，使用训练被试的特征均值处理对应输入。排名取决于主办方隐藏评测和分赛道积分。[逐任务实测与复核](validation-v7.2.md)

[下载 v7.2 本地研发包](https://github.com/xiaobri/OminiEEG/releases/download/v7.2/OmniEEG-semi-14.zip) · [v6 归档](https://github.com/xiaobri/OminiEEG/releases/tag/v6)

附件 SHA-256 为 `0cb85004160553de8440c1475e1886302876a84a27064afe9c44479ff3c1fd63`。

## 在主办方资源池重建

解压后进入 `submission` 目录。将 `PLATFORM_JOB_ID` 设置为本次平台作业的真实 ID。

```bash
python training/rebuild_all.py --downstream-dir /path/to/downstream --work-dir /path/to/work --output /path/to/OmniEEG-official.zip --platform-job-id "$PLATFORM_JOB_ID"
```

输出收据将平台作业 ID 与 ZIP、源码配置和 14 份 checkpoint 的哈希关联。[归档说明](submission/README.md) · [任务清单](submission/manifest.json) · [官方手册](https://challenge.omni-intel.cn/handbook.html)
