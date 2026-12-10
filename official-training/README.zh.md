# OmniEEG 复赛官方资源池训练工作件

此工作件供队伍在主办方共享资源池运行。解压后有 14 项训练及推理源码、配置、公开的 CBraMod 基座和交付校验工具。最终任务权重由本次共享资源池作业生成。网站参赛提交文件是作业输出的 `OmniEEG-semi-14-emotion-refit.zip`。

候选仅更换 `emotion_01` 的训练配置。模型使用 `domain_rdrop__lr171_ep180`、公开训练划分的全部 111 名被试及种子 431，训练 56 轮，保留单次训练后段的参数平均。其余 13 项采用 v11.7 已锁定的模型及训练配置。所有任务从赛事公开训练数据和同一公开基座重训。配置和来源说明见 `refit_source/README.md`。

## 运行

在共享资源池创建训练作业。选择兼容 CUDA、支持 BF16 的组委会镜像，将公开下游数据、匹配版本的公开评测包和持久化输出目录挂载到作业中。Python 依赖见 `refit_source/training/requirements.txt`。将下列示例中的路径、作业 ID 和镜像标识替换为平台实际值。

```bash
export PLATFORM_JOB_ID='平台显示的本次作业 ID'
export PLATFORM_IMAGE='平台显示的完整镜像标签或 digest'
export DOWNSTREAM_DIR='/挂载目录/downstream'
export RC8_DIR='/挂载目录/官方评测包'
export WORK_DIR='/持久卷/omini-w006/work'
export OUTPUT_DIR='/持久卷/omini-w006/delivery'
bash run_official.sh
```

默认使用本次作业对 PyTorch 可见的 GPU。数据目录下应能找到 `public-release/public_alias_20261118_001` 和 `public_release_metadata/public_alias_20261118_001`。断线后先查看原作业的状态。若重启同一平台作业，可用同一份源码、相同参数和持久目录重新运行，已完成并通过哈希核验的单项权重将复用。新作业 ID 会使用独立的训练目录。全流程用时随平台卡数、数据读取速度和并发任务变化，请以各任务的 `train.log` 为准。

## 交付

1. 运行结束时检查官方 `validate_submission.py` 成功退出。
2. 在 `$OUTPUT_DIR/OmniEEG-semi-14-emotion-refit.receipt.json` 查看本次官方作业 ID、代码与配置 SHA-256、14 项 checkpoint 的独立 SHA-256、公共基座和最终 ZIP 的 SHA-256。
3. 将 `$OUTPUT_DIR/player_package/` 完整上传到本队 COS，再向官网上传同目录的 `OmniEEG-semi-14-emotion-refit.zip`。两处内容在本地已逐文件比对。若修改了材料，需重新生成哈希、重新预检并同步两处。提交后保留平台作业记录和网站回执。

赛事交付方式见[官网提交页](https://challenge.omni-intel.cn/submit)。
