# rolling_cache 跨 epoch 卡住问题分析与修复记录

> 状态：**已修复，并完成本地回归验证**（截至 2026 年 8 月 30 日）。
>
> 真实的 `/mnt/cfs/...` 数据和 `./checkpoints/DM05` 不在本机，因此没有在本地执行完整
> 的 20,000 step 训练；文中的端到端验证使用同样的 4 rank、4 DataLoader worker、25 个
> pool 配置构造的合成磁盘缓存完成。

## 一、问题现场

用户侧完整配置的关键部分如下：

```text
torchrun --nproc_per_node=4 playground/dm05_sft_demo.py \
  --data-config.lerobot-cache-build-workers 16 \
  --data-config.lerobot-frames-per-shard 1024 \
  --data-config.lerobot-rolling-num-loaders 8 \
  --data-config.lerobot-rolling-window-size 1024 \
  --data-config.lerobot-batch-size 1 \
  --trainer-config.per-device-train-batch-size 32 \
  --trainer-config.dataloader-num-workers 4 \
  --trainer-config.dataloader-prefetch-factor 2 \
  --trainer-config.num-train-steps 20000
```

现场表现：

- 4 个 rank 的训练主线程都阻塞在 DataLoader 的 `queue.get`；
- 多个 DataLoader worker 阻塞在 rolling reader 的 `_wait_for_ready`；
- GPU 利用率降为 0%；
- 卡在 global step 1573、`epoch=1.008` 附近；
- 共享内存中出现 `g0` 到 `g99` 的 ack 目录，每个 generation 有
  `4 rank × 4 worker = 16` 个 worker ack；
- 由于现场配置对应 `num_pools=25`，旧实现的 generation 计算为
  `epoch * 25 + pool_id`；slot 中最后可见的 meta 是 epoch 0 的 pool 23/24，说明
  consumer 与 producer 已经不在同一个 epoch 进度上。

这不是单一的“producer stop 没有 clear”问题，而是 DataLoader 预取、epoch 生命周期、
多 worker ack、Accelerate 二次分片和 slot 初始化竞态叠加后的状态失配。

## 二、根因

### 1. 无限 `__iter__` 允许 DataLoader 预取跨过 epoch 边界

旧版 `RollingShardedDataset.__iter__()` 持续从 reader 取数据。HF Trainer / PyTorch
DataLoader 在 epoch 末尾仍可能有预取请求，导致一个 DataLoader iterator 悄悄推进到下一个
rolling epoch。上层认为当前 epoch 已结束，但 rolling producer/consumer 已开始使用新的
generation，最终造成两边等待不同的 meta 或 ack。

### 2. persistent worker 重建 iterator 时 epoch 回退

DataLoader 的 persistent worker 会复用 worker 进程，但每次创建 fetcher 都会再次调用数据集
的 `__iter__()`。旧实现没有可靠保存 worker 自己的 epoch，可能在第二轮重新从 epoch 0
开始消费；旧 generation 的 ack 又可能已经存在，导致 producer 越过实际消费进度，或者
consumer 永远等待一个不会再发布的 generation。

### 3. rolling 数据集被 Accelerate 再次分片

rolling reader 已经按 `local_rank` 生成每个 rank 的样本。仅设置
`dispatch_batches=False` 并不能保证 Accelerate 不套 `IterableDatasetShard`；多进程下仍
可能按 process index 再丢弃一部分样本。对于多相机输入，按样本切 `pixel_values` 还会
破坏图像数量与 image token 的对应关系。

### 4. 最后一个 pool 的 ack 依赖额外一次 `next()`

旧协议在 pool 边界通过后续迭代事件写 ack。若调用方恰好拿到最后一个样本后停止，不再
请求下一项，尾 pool 的 ack 就不会写入。下一 epoch 覆写对应 slot 时会等待一个实际上
不会出现的 done。

### 5. `_producer_stop` 同时承担 epoch 取消和 reader 永久关闭

旧实现用同一个 Event 表示“当前 epoch producer 停止”和“reader 永久关闭”。consumer 的
`finally`、下一轮 producer 的启动以及 Event 的 clear/set 之间存在竞态：旧 producer 可能
还没有退出，新 producer 就开始写同一 slot；或者 producer 被提前截断后留下未发布的 pool。

### 6. non-persistent worker 重建时的共享 memmap 初始化竞态

non-persistent worker 每轮会重新 fork。若 worker 0 在新一轮负责清理共享目录，而其他
worker 已经打开上一轮的 memmap inode，清理操作会让不同 worker 同时使用新旧 slot 文件，
表现为样本重复、遗漏、等待不存在的 meta，或尾部 ack 缺失。

## 三、修复内容

### 1. 固定 epoch 边界和 generation

- 每个 `iter_epoch_batches(epoch)` 只消费一个 epoch，不再无限跨 epoch；
- 数据集通过共享 CPU epoch tensor 接收主进程的 `set_epoch()`；
- persistent worker 维护 `_next_local_epoch`，epoch 只能严格递增，回退立即抛出
  `RollingStateError`；
- generation 使用 reader 构造时根据固定 window 几何计算的 `generation_stride`；本现场
  `generation_stride=25`，连续 4 个 epoch 共覆盖 `25 × 4 = 100` 个 generation：epoch 0
  使用 `g0~g24`，epoch 1 使用 `g25~g49`，依此类推；
- layout 版本升为 2，旧 layout/ack 不会被误识别。

### 2. 正确处理 DataLoader worker

- 在迭代运行时读取 `(worker_id, num_workers)`，不在父进程构造 reader 时猜测 worker 数；
- 同一 rank 内按 `batch_id % num_workers` 做 stride 分片，多个 worker 互不重叠且并集覆盖
  全部有效 batch；
- worker 没有分到某个 pool 的 batch 时产生 `PoolFinished(pool_id)`，不等待该 slot；
- 非空 worker 使用 `PoolBatch.is_last` 标记自己的最后一个 batch。

### 3. ack 改为 per-rank/per-worker，并区分提前释放

ack 路径为：

```text
acks/g{generation}/rank-{local_rank}.w{worker_id}.done
acks/g{generation}/rank-{local_rank}.w{worker_id}.released
```

- 只有最后一个样本已经 `get_item`、完成 processor 后，才在 yield 前写 `done`；
- 空 worker 处理 `PoolFinished` 后写 `done`；
- 迭代器提前关闭时，对尚未完成的 pool 写 `released`，绝不伪造 `done`；
- producer 覆写 slot 前等待所有 `local_rank × worker_id` 都出现 `done` 或 `released`；
- 每个 worker 的临时 ack 文件包含 rank 和 worker id，避免互相覆盖。

### 4. producer 生命周期解耦

- `_producer_stop` 只表示 reader 的永久关闭；
- 每个 epoch 的 producer 使用独立 `_producer_cancel`；
- 启动新 producer 前确认旧线程已经退出，并拒绝并发 producer；
- producer 结束时严格 join；未退出则记录错误并拒绝继续启动新的 producer；
- producer error 不会在下一轮被静默清掉。

### 5. 初始化和 Trainer 接入修复

- 在创建 DataLoader 前由 rank 0 主进程完成 layout 和 memmap 初始化，确保 fork 出来的 worker
  继承一致的共享文件；
- 只有 rank 0 的 worker 0（或 `num_workers=0` 的主线程）负责清理/初始化/生产，其余
  worker 只消费；
- `RollingShardedDataset.is_rank_sharded = True`；OpenDM 对此数据集直接使用 raw
  DataLoader，不再交给 Accelerate 二次包装；
- `__len__()` 返回当前 rank 的实际样本数，避免 Trainer 把一个 epoch 拉长到 world size
  倍；
- DataLoader 参数显式传入 `drop_last` 和 `prefetch_factor`。

## 四、本地验证

### 1. rolling_cache 全量测试

在 `third_party/rolling_cache` 执行：

```bash
../../.venv/bin/python -m py_compile \
  rolling_cache/rolling_cache.py \
  rolling_cache/rolling_dataset.py
../../.venv/bin/pytest tests -q
```

结果：

```text
101 passed, 30 warnings
```

覆盖了真实磁盘 cache、`num_workers=0/2/4`、persistent/non-persistent worker、连续 3 个
epoch、空 worker、尾 pool ack、提前关闭 released、producer cancel/join、固定 generation、
epoch 回退和多 worker 分片等场景。

### 2. OpenDM Trainer 接入测试

在父仓库执行：

```bash
.venv/bin/python -m py_compile opendm/trainer/trainer.py
.venv/bin/pytest tests/test_rank_sharded_dataloader.py -q
```

结果：

```text
2 passed
```

### 3. 4 rank、4 worker、25 pool 合成验证

测试脚本：`tests/torchrun_cross_epoch.py`。它构造 12,800 个确定性样本，并使用：

- 4 个 torchrun rank；
- 每个 rank 4 个 persistent DataLoader worker；
- `frames_per_shard=1024`、`rolling_num_loaders=8`、`rolling_window_size=64`，共 25 个
  pool；
- 连续 3 个 epoch；
- 每轮 all-gather 后校验全局样本集合完整、无重复，并检查所有 rank/worker ack。

执行：

```bash
cd third_party/rolling_cache
PYTHONPATH="$PWD" ../../.venv/bin/torchrun \
  --standalone --nproc_per_node=4 tests/torchrun_cross_epoch.py
```

结果：epoch 0、1、2 均通过，每轮全局 12,800 个样本完整覆盖，25 个 pool 正常推进，未
出现跨 epoch 卡住。

## 五、真实训练命令的结论

用户给出的 4 rank 训练配置与修复后的数据流约束一致：

- `lerobot-batch-size=1` 与 4 rank 的全局 rolling batch 对齐；
- Trainer batch size 32、4 个 DataLoader worker、prefetch factor 2 已在本地合成测试中
  覆盖同样的 worker/producer/ack 组合；
- 不需要再把 `dataloader-num-workers` 临时降为 0，也不需要依赖关闭 persistent worker
  的规避方案。

本机没有 `/mnt/cfs/usr/x1_pro_data/...`、`/mnt/cfs/usr/wugx/...` 和 DM05 checkpoint，
所以不能声称已经完成真实数据的 20,000 step 训练。部署到原机器后，建议首次运行保留
`[rolling][epoch]` 和 `[rolling][stall]` 日志；若仍有等待，超时日志会列出具体的
generation、slot 和缺失的 rank/worker。

## 六、运行注意事项

- rolling cache 只支持单机多卡；`/dev/shm` 不能跨节点共享。
- 默认 `shm_root=None` 时使用 `/dev/shm/rolling_cache/<source>/<schema>`。rank 0 启动时
  会清理当前 schema 目录并重建 layout；必须保证同一 schema 的上一轮训练已经退出，不能
  让两次使用同一默认路径的训练并发运行。
- layout 版本已升为 2；若现场保留旧进程或旧目录，先停止旧训练，再重新启动即可，代码会
  重新初始化当前 run 的 slot/ack。
- `uv.lock` 已随本次修复一并提交（锁定依赖版本）。
