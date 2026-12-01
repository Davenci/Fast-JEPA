# Fast-JEPA 叉车实验

开发机：`root@139.224.9.204:1011`。远程工作目录：`/mnt/data/usr/yuanyh/Fast-JEPA`。
源数据只读：`/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/merged_261126`。

## 输入输出约定

叉车字段与归一化约定位于 `forklift_data/`、训练编排位于 `forklift_training/`；
所有滚动缓存对接实现均收纳在根目录 `rolling_cache/`。
原始 `training/{jepa,hybrid_jepa,fast_world_model,module}.py` 与原训练损失保持不变。

- 单路 `undistorted_image`，128×128 解码缓存；训练随机裁剪、验证中心裁剪到112×112。
  一段六帧序列共用裁剪位置；图像在GPU上从uint8归一化到[-1,1]。
- 当前时刻为 `t` 时，训练窗口为 `t-1,t,t+1,t+2,t+3,t+4`，不跨回合。
  前两帧对应参考脚本的观察历史，末帧对应参考脚本的未来观察目标。
- 每帧目标为16×7：`robot_pose_in_current` 四维
  `x,y,sin_yaw,cos_yaw`，加 `fork_joint_trajectory` 三维
  `mast_tilt,lift,sideshift`。
- 两组轨迹的槽位0均对应当前帧；货叉序列不额外重复当前动作。
  原生16航点不等于16个0.1秒视频步，不能据此解释为1.6秒轨迹；时间语义沿用源数据定义。
- 用整份源数据的车辆原生航点及 `meta/stats.json` 中货叉统计逐维MinMax到[-1,1]；
  统计随实验保存，验证和推理复用，不裁剪输出。
- 按轨迹点优先将16×7展平为112维；每帧 `previous_action` 使用同回合上一帧计划。
  回合起点使用物理零计划归一化后的值。
- 按完整回合划分，保留5%回合作为验证集；原生 `mask` 不用于筛除回合，
  该行为遵循参考入口的 `all_episode_labels` 约定。训练/验证回合不重叠。
- 完整16点计划作为每个观测时刻的高层动作标签。Fast-JEPA仍按原算法学习相邻视觉状态、
  直接前缀预测和目标驱动Actor；它不是将112维当作112个依次执行的动作。

配置只修改输入尺寸、动作宽度、六帧序列及训练参数。保留原ViT、FastWorldModel、
Actor、SIGReg、前缀监督和Math SDPA策略。输入没有增加车辆状态分支。

## 滚动缓存

`rolling_cache/` 中的 `ForkliftSampleSource` 将完整对齐样本写入磁盘分片，
再通过工具自身的有限双缓冲池进行滚动预取；项目侧不另建缓存实现。
训练时不需要在GPU等待路径上逐次解码视频。

默认配置：分片512样本、滚动窗口256样本、4个滚动加载器、8 GiB池内存预算、
4个DataLoader worker、batch64。预算检查按两个缓冲池的实际字段字节数计算，
超预算直接报错。调整batch或窗口时须满足工具的整除约束，不能随意组合。

所有缓存位于项目 `cache/forklift/`，包括 `shm/` 下的共享mmap文件。
严格遵守工作目录限制，因此这些文件使用数据盘的文件映射，**不是/dev/shm的tmpfs**。
首次构建、网络盘延迟和换窗仍可能影响吞吐；不能仅凭部署缓存宣称GPU利用率提升。
训练结束或异常时先停止DataLoader消费者，再关闭滚动池。

CPFS不支持创建Unix socket文件。`rolling_cache/ipc.py` 在训练与离线评估进程中，
将Python multiprocessing的自动AF_UNIX地址固定为Linux抽象命名空间地址。
通信仍为本机Unix socket并使用标准认证，不使用TCP，也不在项目外创建socket文件；
不会改写Python标准库或系统网络配置。此配置严格要求Linux CPython 3.10，
不满足要求会立即报错。

训练回调同时检查每轮优化步数：空轮次或最终零步训练会立即报错并记录失败，
避免数据加载错误被当作正常训练反复执行。


## 启动训练

在上述开发机和远程工作目录执行下面这一条命令。输出必须是新目录：

```bash
bash scripts/train_forklift.sh --output /mnt/data/usr/yuanyh/Fast-JEPA/outputs/forklift/experiment_01 --steps 10000 --batch-size 256 --rolling-window-size 512
```

默认数据集就是本文的源数据路径；`--episode-indices` 可指定JSON回合ID列表进行小规模实验。
`--save-every`、`--eval-every` 默认1000步；`--eval-batches` 默认每次验证4个batch。
`--workers` 控制DataLoader消费者，`--cache-build-workers` 控制初次解码构建，
`--rolling-loaders` 和 `--rolling-window-size` 控制滚动读取。

输出包含：

- `train_config.yaml`、`config.json`：完整训练配置与可直接实例化的模型配置。
- `normalization_stats.json`、`episode_split.json`：固定的目标定义、统计与回合划分。
- `run_metadata.json`、`metrics/train.jsonl`：运行状态、参数及训练损失。
- `weights_epoch_N.pt`、`weights_final.pt`：仅模型权重。
- `checkpoints/training_step_N.ckpt`、`checkpoints/training_state.ckpt`：含优化器的完整训练状态。

恢复训练使用 `--resume` 指向旧实验的 `checkpoints/` 中完整状态文件，
同时为 `--output` 选择新的空目录，保持源数据、回合选择和随机种子一致。
新的 `--steps` 表示恢复后累计优化步数上限。

## 离线验证输出

训练完成后，在相同开发机和工作目录运行这一条独立评估命令：

```bash
bash scripts/evaluate_forklift.sh --run /mnt/data/usr/yuanyh/Fast-JEPA/outputs/forklift/experiment_01 --output /mnt/data/usr/yuanyh/Fast-JEPA/outputs/forklift/experiment_01_holdout --batches 4
```

离线验证使用训练时保留的回合，以观察 `t-1,t`、目标图像 `t+4` 和因果上一帧计划，
调用原 `get_action(..., horizon=1)` 得到一条112维高层计划，恢复为16×7并反归一化。
`horizon=1` 是一个完整计划块，不能改为16来表达16个轨迹点。

`metrics.json` 给出归一化MSE和物理量逐维MAE；
`first_batch_predictions.npz` 保存16×4车辆轨迹、16×3货叉序列及对应真值。
该指标是离线标签拟合结果，不代表闭环成功率，未调用Isaac Sim或机器人执行。

## 验证与环境记录

安装记录与实际验证报告写入项目 `logs/`。核心依赖版本以
`.venv/bin/python` 的实际输出和该目录的安装报告为准。
本地入口可使用 `bash scripts/train_forklift.sh --help` 查看全部参数。

镜像缺失的GLX/GLdispatch运行库已解包到项目 `.libs/`；两个叉车入口显式设置
`LD_LIBRARY_PATH` 使用这些用户态库，没有修改系统目录或原 `scripts/common.sh`。
入口同时禁写pyc，以减少网络盘上的大量小文件写入。


## 当前开发机的安装与验证

安装脚本是 `tools/install_forklift_environment.sh`，针对当前镜像的 Python 3.10 与
PyTorch 2.7.1+cu128。项目虚拟环境复用镜像中版本一致的框架和 CUDA 包，
其余依赖安装到 `.venv/`；`logs/dependency-versions.json` 核对全部184个官方锁定版本。
镜像缺少的 libglx0、libglvnd0、libopengl0 解包到 `.libs/`，EGL vendor JSON
也写入该目录。训练/评估脚本设置局部库路径与 EGL vendor 路径。

2026-11-30 实测通过：官方 GPU/EGL 检查、13项单元与进程测试、真实样本对照、
4回合10步训练和跨epoch、保存权重的独立离线预测，以及完整状态恢复到累计12步。
这些是安装与数据适配的功能验证，不是全量数据集的正式质量实验。
成功的短训位于 `outputs/forklift/smoke_20261130_v3/`，独立预测位于
`outputs/forklift/smoke_20261130_v3_holdout/`；早期失败调试产物保留以供排查。

全量源数据609657帧、3687回合，seed=0的默认划分为3502个训练回合与185个评估回合，
对应561694/29528个完整六帧样本。完整解码缓存估算165.35 GiB，首次完整运行会构建；
默认64/256的batch/滚动窗口组合最多约0.573 GiB双缓冲，数值来自
`logs/dataset-summary.json`，包含缓存逐样本索引开销。

CPFS不支持绑定文件Unix socket。`rolling_cache/ipc.py` 为进程内张量共享选择
Linux抽象Unix socket，临时目录和持久缓存仍在授权工作区内；未更改系统标准库文件。
`RequireTrainingProgress` 在没有有效优化步的epoch立即报错，防止静默空转。

恢复训练应保持原计划总步数与输入配置；本工具恢复权重和优化器状态，
不提供滚动数据迭代游标的逐样本断点保证。中途恢复可能重放当前epoch中的部分样本。


在本机另完成 batch 256 / rolling window 512 的6步真实数据验证，使用9个训练回合与1个评估回合，
显存峰值13925 MiB（约13.60 GiB），全部记录指标有限，权重及完整状态保存正常。
推荐本机正式运行显式传入 `--batch-size 256 --rolling-window-size 512`；代码默认64保留。
短跑包含冷启动、缓存和保存开销，不将粗粒度GPU采样解释成稳定利用率或对照加速比。
结果位于 `logs/batch256-result.json` 与 `outputs/forklift/batch256_20261130/`。
