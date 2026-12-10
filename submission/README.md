# OmniEEG Challenge 2026 复赛 · 全部十四项任务

本文件随本地开发参考包分发。正式参赛需要在主办方资源池用本次实际作业号重训，并通过该作业生成的 ZIP 交付。此本地包没有官方作业号。

### emotion_01 开发权重的复现

本地权重使用 PyTorch 2.4.0+cu121 的 CPU FP32 运算、16 个线程、种子 431、111 名公开训练被试的 9,324 个窗口和 56 轮 R-Drop 训练。单模型训练后期 26 轮的参数按原 longtail 方法平均。完整状态在训练末尾生成一份任务权重。当前开发权重的源码、训练数组和权重校验值见 training/development_emotion_identity.json。以下命令从公开 Lance 数据重建该开发权重。

```bash
python training/rebuild_development_emotion.py --downstream-dir /path/to/downstream --work-dir /path/to/fresh_cpu_work --output /path/to/development-emotion_01.pt
```

下文的 GPU 重建入口用于正式资源池。CUDA BF16 与本地 CPU FP32 使用不同的数值路径。正式成绩、作业号和材料哈希均以正式资源池本次产生的文件为准。


每个公开任务对应一个分类器和一个 checkpoint。使用 CBraMod 的任务共用同一份公开预训练权重。推理根据任务代号选择模型和对应的标签顺序，输入为单个 EEG 窗口及其通道掩码。一个窗口的预测独立于同批的其他窗口。开发阶段比较的其他候选和训练种子不参与该窗口的预测。

## 离线推理

在提交包根目录加载 `predict.py`。评测接口调用 `load_model(model_dir, task_info, device)`，其中 `model_dir` 可以是含 `model_config.json` 的根目录或其 `checkpoints` 子目录。`predict(model, batch)` 返回 CPU float32 张量，形状为批大小乘类别数，各列依照 `task_info["label_values"]`。输入以发布版通道顺序和原始采样率传入。通道掩码缺省时，全部输入通道视为有效。模型仅依赖包内文件以及 Python、PyTorch、NumPy。

所有拟合后的特征变换参数、空间滤波器、模板和分类权重均在训练后固定。各模型仅接收信号和通道有效性。用于划分和重加权的公开被试标识只在训练端使用。

## 可复现训练

运行环境为 Linux、Python 3.10、PyTorch 2.4.0+cu121、NumPy 2.2.6，训练另用 SciPy 1.15.3、scikit-learn 1.7.2、pylance 14.0.3、pyarrow 25.0.1，树模型适配用 LightGBM 4.6.0。端到端适配器在支持 BF16 的 CUDA 设备上训练。本地开发设备为 RTX A6000。官方评测材料标注公开评测包 1.0.0-rc8。本开发包的实测软件版本如上，正式复现时使用主办方为该作业指定的镜像。

训练依赖的实测版本见 `training/requirements.txt`。如训练环境缺少这些包，可用 `python -m pip install -r training/requirements.txt` 安装。

在包含复赛下游数据的环境中，从解压后的提交包目录执行以下命令。将示例路径换为自己的发布目录和可写本地目录。可用不同 GPU 并行运行不同任务。

```bash
CUDA_VISIBLE_DEVICES=0 python training/train.py \
  --task motor_01 \
  --downstream-dir /path/to/downstream \
  --work-dir /path/to/work \
  --output /path/to/retrained/motor_01.pt
```

`downstream` 下应有 `public-release/public_alias_20261118_001` 以及 `public_release_metadata/public_alias_20261118_001/public_train_window_metadata`。读取程序按 Lance 行顺序解码信号，逐条与官方窗口元数据核对标签、样本 ID、被试 ID。重跑同一任务使用相同数据版本、环境与空的输出文件路径。首次运行会缓存数组和确定性特征。运行十四个任务时依次将 `--task` 和输出文件名替换成 `model_config.json` 的十四个任务名。种子和每个任务锁定的算法、训练轮数列在 `training/train_config.yaml`。不同设备或软件版本可能造成浮点舍入差异。

候选按公开开发被试分折选型，再换被试划分和训练种子复核。`stimulus_02` 的原开发池有两名被试，分别以一人训练、另一人验证。v5.1 的历史取舍使用过该留出集。本次实验先冻结选型，再对原留出被试统一复测。交付权重使用种子 431 在各任务的全部公开训练窗口上拟合。用 `--partition development --seed 431` 可单独复训开发集模型，训练范围记录于对应的 splits.json。

## 数据与外部权重

下游训练使用比赛公开发布的十四项数据。决赛 OpenNeuro 语料没有用于复赛训练。训练过程使用 CBraMod 官方公开参数和源代码。使用基座的任务以公开参数初始化。SSVEP 的模板与空间投影由本任务的公开训练被试拟合，公开 CBraMod 对当前信号的编码也进入同一个分类器。

- 公开模型代码采用 MIT 许可。固定版本为 `b9e961003214326972c567eff390e75b0287e32a`，包内附有 `cbra/LICENSE`。适配时只调整了打包所需的相对导入。[作者代码](https://github.com/wjq-learning/CBraMod/tree/b9e961003214326972c567eff390e75b0287e32a)
- 公开权重采用 Apache-2.0 许可。固定版本为 `500543c7e30bda1b22bfd51a49301b238dee21fd`。包内 `assets/cbramod-pretrained.pth` 的 SHA-256 为 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`。[作者公开权重](https://huggingface.co/weighting666/CBraMod/tree/500543c7e30bda1b22bfd51a49301b238dee21fd)
- 复赛数据和评测接口以赛事发布版本为准。[复赛材料说明](https://github.com/xiaobri/OminiEEG/blob/main/%E5%A4%8D%E8%B5%9B%E6%9D%90%E6%96%99%E8%AF%B4%E6%98%8E.md)

在组委会指定的训练或复现环境中，可按上述命令将各任务输出写到独立目录，并按相应任务名称放入 `checkpoints`。替换任何文件后，按当次官方评测包的示例核对 manifest 字段，在该包目录执行 `refresh_submission_hashes.py` 和 `validate_submission.py`，最终 ZIP 解压后须再次运行预检。系统镜像、队伍资格与实际上传状态以赛事平台为准。

## 本版本任务配置

| 任务 ID | 单模型训练配置 |
|---|---|
| disease_01 | research/corr_sw_multisine__lr75_ep100，用三个正交正弦窗估计每个频带的交叉谱矩阵，与公共骨干特征一同输入原分类器。 |
| disease_02 | clinical_connected，结合源被试群体内稳定的频谱或连接特征、各人之间的变化与正则化判别。 |
| emotion_01 | research/domain_rdrop__lr171_ep180 · longtail |
| emotion_02 | neural（9 轮） |
| motor_01 | research/domain_spatialinit_mi_mirror_gradual_rdrop_qualitygrid，感觉运动区相邻排列联合单窗导联质量调制 |
| motor_02 | research/domain_mi_white_strong_segment，训练时在同一被试、同类运动想象试次间交换一段信号 |
| reliability_01 | montage（24 轮） |
| reliability_02 | envelope_modulation，在保留原有频谱的基础上，加入单窗短时包络峰值和三个频段的包络调制能量 |
| sleep_01 | research/event_bipolar_mix_long_wave_both，在当前睡眠窗口内提取包络的二阶幅度变化和导联间相位一致性，并与原双极导联事件特征共同训练。 |
| sleep_02 | sleep_rhythm_ridge，单窗 24 个局部频率成分、纺锤频段中心与离散度、突出程度及频率变化，与冻结的 CBraMod 表示共同输入一个分类头。 训练时在不同公开训练受试者之间按同分期、同导联掩码混合窗口特征，推理仍为单窗单模型。 |
| ssvep_01 | research/harm_tdca_shiftbank_context_paircontext，单一分类头学习同一窗口内各刺激目标的响应如何帮助区分其他目标。 |
| ssvep_02 | research/harm_tdca_context |
| stimulus_01 | band_contrast（24 轮） |
| stimulus_02 | montage（13 轮） |

## 在主办方共享 GPU 池重建整包

解压完整附件后，在 submission 目录执行以下命令。程序使用配置中固定的种子和训练轮数重新训练 14 项任务，将新权重和重新计算的 manifest 写入一个新 ZIP。工作目录保留每项任务的训练日志和权重哈希，重试时可以续用此前完成的任务。正式提交的算力任务 ID 以共享平台作业记录为准。

```bash
python training/rebuild_all.py --downstream-dir /path/to/downstream --work-dir /path/to/work --output /path/to/OmniEEG-official.zip --platform-job-id "$PLATFORM_JOB_ID" --platform-image "$PLATFORM_IMAGE"
```

拿到官方评测包后，请按其说明对新 ZIP 解压出的 submission 运行 validate_submission.py。

在赛事共享资源池运行整包重建时，将 `PLATFORM_JOB_ID` 设为本次平台控制台显示的真实作业 ID。脚本将该 ID、代码和配置的 SHA-256、14 份 checkpoint 的 SHA-256 和最终 ZIP 的 SHA-256 写入同目录的 `.receipt.json`。每项完成后释放中间信号与特征缓存，保留经核验的权重和收据，以便在两张卡上续跑。

## 研究与开发来源

候选仅使用本届发布的公开下游训练数据。模型选型使用按被试隔离的开发划分。每个任务的每个窗口只由一个固定 checkpoint 出分。正式版本须在主办方共享算力重训并保存作业记录。

SSVEP 的 tdca 配置从训练被试学习含时延和谐波投影的判别子空间。用于训练分类头的模板按被试交叉拟合。预测新窗口时使用固定模板和公共骨干。[任务判别成分分析原文](https://doi.org/10.1109/TNSRE.2021.3114340)

相关矩阵配置使用单窗滤波器组和切空间描述，并将公共骨干表示输入同一个分类头。带 sw 的配置在训练期间用切片 Wasserstein 距离约束源域嵌入。[CorSW 论文](https://doi.org/10.1145/3770855.3818864)

带 mi_mirror 的运动想象配置从训练被试估计左右电极镜像对应的类别排列，并以逐一剔除训练被试检查映射稳定性。镜像增强仅用于训练。

R-Drop 在训练时对同一批窗口做两次随机前向传播，以双向 KL 散度约束两次类别分布。评测时关闭 dropout，仅执行一次前向传播。[R-Drop 原文（NeurIPS 2021）](https://proceedings.neurips.cc/paper_files/paper/2021/hash/5a66b9200f29ac3fa0ae244cc2a51b39-Abstract.html)

空间滤波初始化从按训练被试、类别等权的多频段协方差中求判别方向，并用这些方向初始化同一套可训练导联投影。

带 mi_white 的配置从当前运动想象窗口的背景频段估计正则化空间变换，同时保留用于解码的运动节律。每个窗口独立处理。

睡眠耦合配置在单个 30 秒窗口内计算慢波相位、快慢纺锤波包络、频带能量比和同窗电极间的能量差。分类头结合这些特征和公共骨干表示给出一次睡眠分期预测。

为使同型 GPU 上的独立训练可复现，ssvep_02、reliability_02 使用确定性的 CUDA 运算。可靠性频谱头以固定权重矩阵计算自适应均值池化的反向梯度。

全部 14 项的共同初始骨干为 CBraMod，包内文件为 `assets/cbramod-pretrained.pth`，SHA-256 为 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`。[主办方骨干与推理规则](https://challenge.omni-intel.cn/?lang=en#faq)

短窗 SSVEP（`ssvep_01`）训练也启用确定性 CUDA 运算。训练入口在 GPU 初始化前设置 cuBLAS 工作区，并沿用锁定的模型、种子、数据和训练轮数。

短窗 SSVEP 的四个响应分量在确定性训练模式下按固定顺序累加。公开接口默认沿用原有的累加计算。

## v7 单窗模型的训练更新

带 tail 的配置在同一次训练后段逐轮平均参数和批归一化的源域统计量，最终保存一份 checkpoint。longtail 将原训练时长乘以 1.4 后取整，再执行同样的参数平均。


## v7.1 睡眠分期更新

在 sleep_01 的单个 30 秒窗口内，从具有相同参考电极、同一半球的额、中央和枕区导联计算电位差。模型在原始导联及其差分上提取慢波和纺锤波等事件特征，与同一 CBraMod 表示共同进入单一分类头。其余 13 项沿用本地 v7 的训练配置。

## v7.2 睡眠导联掩码

sleep_01 根据当前窗口的掩码判断原导联和差分导联是否可用。缺失导联的事件特征取训练时保存在 checkpoint 中的该导联均值，使其标准化结果为零。其余可用导联继续使用同一窗口实测特征。

## v8 训练与推理

每项更新均用公开训练被试做成对验证。一次推理使用该任务的一个 checkpoint，以当前窗口及其通道掩码为输入。

频带特征模型比较同一窗口内不同时间尺度的绝对和相对频带能量、导联差分和时间变化，与公开 CBraMod 表示一起输入同一个分类头。

## v9 训练与推理

各任务从同一份公开 CBraMod 初始权重出发。训练所用的被试统计来自当前训练划分。每个任务加载一个 checkpoint，每个窗口独立预测。

## v10 复现

使用本包的训练入口及配置从赛事指定的公开训练数据重建。每个任务使用一个 checkpoint，推理仅处理当前窗口。

正式复现时将 PLATFORM_IMAGE 设为该次共享资源池作业实际显示的镜像 tag 或 digest。重建入口把此标识写入输出 ZIP 内的 README，并重新计算 manifest 和收据。
