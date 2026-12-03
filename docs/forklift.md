# Fast-JEPA 叉车实验

云端主机：SSH `fast_jepa`。工作目录：`/mnt/data/usr/yuanyh/Fast-JEPA`。
所有输出、缓存、临时文件均保存在 `/mnt/data/usr/yuanyh` 下；源数据只读。

## 当前实验的数据契约

数据根目录：`/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/train`。
2026-12-01 实查：3487 回合、577106 帧、10 FPS，单路 `undistorted_image`。

- 每个样本只读取当前一张图，解码为 128×128 的 uint8 RGB，六个槽复制相同图像。
  训练时各槽共用同一随机裁剪，验证中心裁剪为 112×112；上 GPU 后归一化到 [-1,1]。
- `robot_pose_in_current` 是 `[16,4]`，顺序为 x、y、sin_yaw、cos_yaw。
  `fork_joint_trajectory` 是 `[16,3]`，顺序为 mast_tilt、lift、sideshift。
  按点拼接得到 `targets[B,16,7]`。
- 16 点沿用源字段的全部原生槽位，第 0 点包含当前点；不静默移成 t+1…t+16，
  也不把 16 个轨迹航点解释成 16 个视频帧或固定 1.6 秒。
- 保留默认模型动作接口：当前计划按点展平为 112 维，默认动作 Embedder 线性层映射至 192 维，
  默认 Actor 输出 112 维。六个监督槽使用同一当前计划，未新增模型层。
- `previous_action` 是同回合上一帧的完整真实计划，在六个槽中重复。
  回合起点沿用归一化后的物理零计划；当前标签不作为 Actor 的历史条件。
- 推理的两个历史图和视觉 goal 都取当前图，保留原 `get_action(..., horizon=1)` 计算。
  这里 horizon=1 代表一个完整计划块；输出还原为 `[B,16,7]`，再拆为车辆 `[B,16,4]`、
  货叉 `[B,16,3]` 两个命名数组。
- 逐维 MinMax、保存统计、完整回合划分与原有适配规则保持一致。保留 5% 完整回合做验证，
  不用原生 mask 筛选。归一化契约为 schema 4，新旧多帧缓存不会混用。

`training/` 中原始 encoder、Actor、FastWorldModel、损失和优化器实现没有修改。
复制当前图会让目标视觉状态静止、latent intent 为零；仍执行原损失，但这项实验不等同于
原论文的未来视觉目标规划实验。实际输入包括当前图和真实上一计划，不能称为纯图像策略。

## 数据缓存边界

字段解析在 `forklift_data/`，训练编排在 `forklift_training/`。
解码分片、滚动池、rank/worker 分片、READY 等待、缓存生命周期都只在根 `rolling_cache/` 中实现。
项目侧仅调用该工具的公开入口。

分片默认 512 样本；window 必须整除分片大小且大于每卡 batch，
`loaders×window` 必须可被每卡 batch×卡数整除。配置错误直接报错。
双缓冲池由各 rank 共享，预算按一次共享占用计算，不乘 GPU 数。
训练缓存和验证缓存只由 rank 0 构建，其余 rank 等待 READY。
滚动工具已分片的训练 IterableDataset 不再套分布式 sampler。

持久解码缓存与输出保存在 /mnt/data/usr/yuanyh；仅滚动双缓冲池放在
/dev/shm/fast-jepa-runs/{run-name}，避免训练 batch 通过 CPFS mmap 读写。
rolling_cache 单独校验临时池根必须位于工作区或 /dev/shm，每个 run 使用独立
目录和锁。容器需给 /dev/shm 足够空间；当前 per-GPU batch 256、window 512、
loaders 8 的双池占用约 2.29 GiB，容量不足会在启动时明确失败。
CPFS 不支持文件 Unix socket，工具只对本进程使用 Linux 抽象 Unix socket，
不修改 Python 标准库或系统网络配置；运行环境固定 Linux CPython 3.10。
DataLoader 使用 spawn 启动 worker；工具只序列化缓存路径与共享布局契约，
子进程重新打开已有布局，不清空父进程的共享池。
正常关闭先停止所有 rank 的 DataLoader 消费者，再同步并关闭共享池。
首次完整数据构建仍需解码视频；持久缓存命中后才进入稳态训练。

## 单机双 GPU

已安装环境：项目 `.venv/bin/python`，Python 3.10、PyTorch 2.7.1+cu128、CUDA 12.8。
两张卡通过一个 torchrun 启动器启动两个 Lightning DDP 进程；batch 参数按每卡计算。

```bash
NPROC_PER_NODE=2 bash scripts/train_forklift_distributed.sh \
  --steps 10000 --batch-size 256 --workers 4 \
  --rolling-window-size 512 --rolling-loaders 8
```

启动器只生成一次带微秒时间戳的输出目录，并显式传给所有 rank，默认在
`outputs/forklift/` 下；可用 `--output` 指定新的空目录。
完整回合划分、配置和元数据由 rank 0 写入；所有 rank 一起调用 Lightning checkpoint 保存。
训练结束计算并核对各 rank 的模型参数 SHA-256，写入 `run_metadata.json`。

2026-12-02 开发机验证：两张 RTX PRO 5000 72GB、2-rank NCCL、每卡 batch 256、
global batch 512、workers 4、window 512、loaders 8，完成 1,000 步和两次验证。
稳态记录约 5.99 step/s；模型参数同步 SHA-256 核验通过。模型显存约 12.1 GiB/卡；
在运行时显存超过 10 GiB 的采样点中，两卡平均利用率约 82%/87%、中位数 88%/94%；
约 83% 的成对采样点两卡均达到 80%。第 1,000 步验证 pred_loss≈0.0028、
动作 MAE≈0.0247，loss 与 MAE 有限，未见 OOM 或 DDP 不同步。此前 4-GPU DLC 是
每卡 batch 128、workers 16、window 256，并把滚动池放在 CPFS；新方案每 rank 4 workers、
将池放 tmpfs，并启用 fused SDPA。4-GPU 每卡 256 会使 global batch 增至 1,024；
若要近似保持原来 100,000 步、global batch 512 的样本曝光量，可从 50,000 步开始验证，
但梯度批量仍然改变。4-GPU 规模及长程收敛仍需正式任务确认，不能由双卡短跑替代。

DDP 验证使用 DistributedSampler，为让各 rank 长度相同可能重复尾部样本；
元数据记录该口径。严格不重复的完整留出集评估应使用独立单卡评估入口。

小规模验证可增加 `--episode-indices configs/forklift_smoke_episodes.json`，
该固定 JSON 选前四个回合，不依赖旧实验产物。

输出包含配置、schema 4 归一化、回合划分、逐步指标、最终权重，
以及 `checkpoints/training_step_N.ckpt`、`checkpoints/training_state.ckpt` 完整状态。
恢复时用 `--resume` 指向完整状态文件，`--output` 仍选择新的空目录，保持数据根、回合选择、
种子与计划总步数一致。滚动迭代位置不提供逐样本精确续传，可能重放当前轮次部分样本。

## MLflow 指标

DLC 启动计划默认开启 MLflow，训练和验证标量及超参数记录到
`https://mlflow.seer-robotics.cn` 的 `pretrain-fm` 实验。可用
`--no-mlflow` 关闭。PAI 提交时从 4080 的
`/home/yyh/project/aliyun/aliyun_agent/.env.secret` 读取
`MLFLOW_TRACKING_USERNAME`、`MLFLOW_TRACKING_PASSWORD`，仅作为 PAI 私有环境变量传递；
凭据不进入仓库、快照、`plan.json` 或 `command.sh`。logger 不上传模型文件，
权重和完整 checkpoint 仍保存在 DLC 输出目录。环境安装脚本固定
`mlflow-skinny==3.14.0` 及受 `requirements-blackwell.lock` 约束的客户端依赖。
直接在 DSW 运行时，默认不启用 MLflow；只有显式设置 `MLFLOW_ENABLE=1` 并提供
tracking URI、experiment name 和 Basic Auth 环境变量才会连接服务。
截至本次配置，已做 mock logger/PAI 的本地测试，没有向远端 MLflow 写入测试 run；
此前成功的 DLC smoke 在集成前完成，不会自动回填到新实验。

## 离线验证

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_forklift.sh \
  --run /mnt/data/usr/yuanyh/Fast-JEPA/outputs/forklift/某次训练 \
  --output /mnt/data/usr/yuanyh/Fast-JEPA/outputs/forklift/某次独立评估 \
  --batches 4 --batch-size 32 --workers 0
```

`metrics.json` 保存归一化 MSE 和物理量逐维 MAE；
`first_batch_predictions.npz` 保存两个输出及对应真值。这是离线标签拟合评估，未闭环执行。

## DLC 提交

参考 4080 的 `/disk1/train_scr/scripts/opendm/opendm_train.sh`，
本项目入口为 `tools/dlc/fast_jepa_train.sh`；详细注册和三阶段用法见同目录 README。

默认仅打印预览，无快照和付费任务副作用。`--prepare` 才切已提交代码的快照，
`--submit` 才调用创建任务；变更选项、脏工作区、重复提交会报错。
单 Worker Pod 内申请双 GPU，通过相同 torchrun 入口训练。
DLC 镜像使用 `plane-gs-registry-vpc.cn-shanghai.cr.aliyuncs.com/eic01/vla:fast-jepa-v1`；
训练仍调用 CPFS 上的 `.venv` 与 `.libs`。
`FAST_JEPA_RUNTIME_ROOT` 必须指向主环境目录，输出、缓存与临时文件都在只读代码快照外。
安装脚本把小型运行依赖也强制安装在 `.venv` 内，避免只依赖 DSW 系统 site-packages。

## 验证记录

2026-11-30 的六帧真实时序测试与旧权重属于旧适配口径，不作为本次复制当前图协议的验证依据。
本次定向数据与推理测试、双 rank 缓存测试及真实 GPU 验证结果保存于项目 `logs/`。

2026-12-01 实测：37 项定向测试通过；双 GPU NCCL 配合 spawn（每卡两个 worker）
完成 6 个 epoch / 6 优化步，两个 rank 参数 SHA-256 一致；从第 4 步完整 checkpoint
恢复至累计第 6 步成功。独立留出集输出为 `[2,16,4]`、`[2,16,3]` 且数值有限。
验证目录为 `outputs/forklift/ddp_spawn_20261201_r2`、`ddp_resume_20261201_r2`
及 `ddp_smoke_20261201_r1_holdout`。DLC 当前只验证命令预览，尚未创建真实任务。
