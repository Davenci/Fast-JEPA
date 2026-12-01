# rolling_cache — 可复用的解码缓存 / 滚动数据流后端

一个 **自包含、与具体数据集/训练框架无关**的 Python 包，用于在机器人 VLA 等 视频数据集「解码后总量放不进单机内存」时：

- 消除 **逐 epoch 重复解码视频**的 CPU/磁盘瓶颈（解码一次、落盘复用）；
- 用 **固定大小的共享内存滑动窗口**在运行时消费，内存占用有硬上限；
- 跨多卡安全地复用同一份 `/dev/shm` 数据（跨 rank ack 协议）。

**核心优势：接入其它项目只需实现一个 `SampleSource`（4 个方法），其余零改动。**

> 📖 完整机制与各模块细节见 [`docs/`](docs/)（见下方「文档索引」）。

---

## 安装

```bash
# 方式一：直接拷 rolling_cache/ 目录到你的项目根，或加入 PYTHONPATH
export PYTHONPATH="$PYTHONPATH:/path/to/this/repo"

# 方式二：可编辑安装
pip install -e /path/to/this/repo
```

依赖极简：`numpy`、`psutil`、`tqdm`；多卡滚动才需要 `torch`。

> ⚠️ 标准 src-layout：真正的 Python 包在内层
> `rolling_cache/rolling_cache/`。不要从仓库根目录直接 `import
> rolling_cache`（外层无 `__init__.py`，会被当作 namespace package）。

---

## 快速开始

### 1. 实现 `SampleSource`

```python
from rolling_cache import SampleSource
import numpy as np


class MyDatasetSource(SampleSource):
    @property
    def num_steps(self) -> int: ...  # 有效训练步总数

    def field_specs(self) -> dict[str, dict]: ...  # 字段 → {'frame_shape': [...], 'dtype': ...}

    def decode_step(self, global_step: int) -> dict[str, np.ndarray]: ...  # 解码一个样本

    def episode_of(self, global_step: int) -> tuple[int, int]: ...  # 全局步 → (episode, 偏移)
```

参考 `examples/lerobot_adapter.py`。

### 2. 建缓存 + 滚动池

```python
from rolling_cache import StepSampleCache, RollingDecodedCacheReader

source = MyDatasetSource(...)
cache = StepSampleCache(source, dataset_path="/data/my_dataset",
                        source_config={...}, root="/mnt/cfs/my_caches/")
disk_reader = cache.build()  # 幂等：缺失构建、已存在复用
roll = RollingDecodedCacheReader(disk_reader, batch_size=64, seed=42)
```

### 3. 消费

建议直接用封装好的 `RollingShardedDataset`（`IterableDataset`，含 ack 交付与 epoch 切换）。进阶写法见 [
`docs/机制说明.md`](docs/机制说明.md) 第 9 章。

---

## 字段级复用（field groups）

当只想改 state/action 维度、不想重解码视频时，可为 `StepSampleCache` 声明字段组，
推荐**每路视频独立成组**，新增相机只重建该路：

```python
cache = StepSampleCache(
    source, dataset_path=..., source_config={...}, root=...,
    field_groups={
        "video_head":        {"fields": ["video.head"],        "config_keys": ["action_horizon", "max_episodes"]},
        "video_right_wrist": {"fields": ["video.right_wrist"], "config_keys": ["action_horizon", "max_episodes"]},
        "state":             {"fields": ["state", "future_state"], "config_keys": None},
    },
    global_step_owner="state",  # __global_step__ 归入 state 组
)
reader = cache.build()  # 返回 MergedCacheReader（完整字段视图，消费端无感）
```

`SampleSource.decode_step` 支持可选 `fields` 参数按需解码（state 组不解码视频）；字段组
指纹用 **`field_content_digest(fields)`**（本组字段内容摘要），使增删相机只影响对应组；
构建时每个组会在终端显示「复用缓存」或「构建缓存」。详见
[`docs/机制说明.md`](docs/机制说明.md)，完整使用说明见
[`docs/字段组使用指南.md`](docs/字段组使用指南.md)。

## 多数据集串联（复合消费）

多个已按 rank 分片的数据集可用 `CompositeRollingDataset` 串联 + epoch 换序消费：

```python
from rolling_cache import CompositeRollingDataset

composite = CompositeRollingDataset([ds_a, ds_b], seed=42)
# 样本携带 dataset_id（CompositeSample），__len__ = 各子集样本数之和
```

详见 [`docs/机制说明.md`](docs/机制说明.md)。

---

## 测试

```bash
cd /path/to/this/repo
pytest tests/ -q
```

覆盖：几何/字节规划、磁盘缓存构建往返（build → get_item/read_range）、
`SampleSource` 协议与 `get_dataset_statistics` 兜底、rolling 多 worker/跨 epoch 回归。4 rank 合成验证可单独执行：

```bash
PYTHONPATH="$PWD" .venv/bin/torchrun \
  --standalone --nproc_per_node=4 tests/torchrun_cross_epoch.py
```

---

## 缓存目录管理（反查 / 删除）

缓存目录名是哈希（`<root>/<cache_fingerprint(dataset_path)>/...`），光看目录认不出数据集；
`cache_manifest.json`（组合）里也只有指纹与映射摘要。数据集路径落在组/单组缓存的
`manifest.json` 里，因此组合缓存要顺着 `groups[].digest` 反查——`rolling-cache` 命令替你走这两跳：

```bash
# 列出：哈希目录 → 哪个数据集、步数、映射摘要、字段组、占用（并标出半成品 / 数据已不在本机）
python -m rolling_cache.cache_cli list --root /path/to/rolling_cache --sizes

# 只看某个数据集；输出 JSON 给脚本用
python -m rolling_cache.cache_cli list --root /path/to/rolling_cache --dataset /data/ds --json

# 精确到「数据集层」或「单个缓存目录」（运维用；--path 只在已扫描到的条目里匹配）
python -m rolling_cache.cache_cli list --root /path/to/rolling_cache --fingerprint 23b69b84687f9780
python -m rolling_cache.cache_cli delete --root /path/to/rolling_cache --path <某个缓存目录> --dry-run

# 按数据集删除：先看计划（不加 --yes 不会真删）
python -m rolling_cache.cache_cli delete --root /path/to/rolling_cache --dataset /data/ds --dry-run
python -m rolling_cache.cache_cli delete --root /path/to/rolling_cache --dataset /data/ds --yes
```

`--json` 每条记录含 `mtime`（缓存目录自身的 `st_mtime`，epoch 秒；≈ 构建完成时间，供
「按时间清」的策略判定，注意它不随目录内已有文件的修改而更新）。`--fingerprint` 按
**目录名**匹配（物理定位，连解析不出 `dataset_path` 的半成品也能选中，是 `--dataset` 的超集），
`--dataset` 按 manifest 声明的数据集路径匹配（逻辑归属）。

`pip install -e .` 后同样可用 `rolling-cache list|delete ...`。删除的安全边界：只删 `--root`
之内、且被识别为缓存目录的目录；正在构建（`build_state.json=building` 且无 `READY`）的目录
默认跳过（`--force` 才删）；`--kind combo|single|group` 可只删某一类；删空后
`<数据集指纹>/{combos,groups}` 及其自身一并收掉。**换了映射规则 / 训练步口径后，旧目录就是这里能清掉的垃圾。**

---

## 文档索引

| 文档                                                         | 内容                                                    |
|--------------------------------------------------------------|---------------------------------------------------------|
| [`docs/接入新项目指南.md`](docs/接入新项目指南.md)           | **接入新项目**：实现 SampleSource → 建缓存 → 接入训练 |
| [`docs/机制说明.md`](docs/机制说明.md)                       | 设计动机、数据流、磁盘缓存、滚动池与 ack 协议、接入步骤 |
| [`docs/字段组使用指南.md`](docs/字段组使用指南.md)           | 字段组（每路视频独立成组）配置细节                      |
| [`docs/参数调整指南.md`](docs/参数调整指南.md)               | 参数全景、硬约束、/dev/shm 容量推导、已知环境下调参公式 |
| [`docs/故障排查.md`](docs/故障排查.md)                       | 常见问题、异常类型清单、迁移清单                        |
| [`docs/跨epoch卡住问题分析.md`](docs/跨epoch卡住问题分析.md) | 跨 epoch 卡住问题的现场、修复内容与验证结果             |

---

## 目录结构

```
rolling_cache/
├── pyproject.toml                 # 包元数据
├── README.md                      # 本文件（快速开始）
├── docs/                          # 深入文档（见上表）
├── rolling_cache/            # 包本体（零项目依赖）
│   ├── __init__.py               # 公共 API 出口
│   ├── geometry.py               # 常量 / 异常 / 纯规划与工具
│   ├── disk_cache.py             # L1 磁盘解码缓存（唯一真源）
│   ├── rolling_cache.py          # L1 /dev/shm 双 slot 滚动池 + ack
│   ├── sample_source.py          # L2 SampleSource 协议 + StepSampleCache
│   ├── cache_index.py            # 缓存目录 → 数据集反查（只读）
│   ├── cleanup.py                # 按数据集删除缓存目录（唯一删文件的模块）
│   ├── cache_cli.py              # rolling-cache 命令（list / delete）
│   └── rolling_dataset.py        # L3 训练接入（IterableDataset）
├── tests/                         # pytest
└── examples/
    └── lerobot_adapter.py        # 参考：实现 SampleSource
```

---

## 许可

Apache-2.0（与来源项目一致）。


## Fast-JEPA Forklift adapter

The Fast-JEPA integration lives in this tool tree:

- rolling_cache/forklift_source.py adapts complete forklift clips to SampleSource.
- rolling_cache/forklift_dataset.py applies one shared crop to every frame and wraps deterministic evaluation reads.
- rolling_cache/forklift_adapter.py builds the disk shards, bounded rolling dataset and memory-budget checks.
- rolling_cache/forklift_runtime.py advances rolling epochs and shuts down persistent consumers.
- rolling_cache/ipc.py selects Linux abstract Unix sockets for CPFS-backed multiprocessing.

Fast-JEPA keeps only top-level calls to the adapter API. Its forklift field schema, physical-unit normalization and episode split stay in the separate forklift_data contract package; all decoded-cache and rolling-pool implementation remains in this tool.

From the Fast-JEPA project root, install this local checkout with uv pip install -e rolling_cache. The training launcher also adds the tool root to sys.path before importing the training entry point. Run the integration tests with the project environment and set TMPDIR to a project-local directory on CPFS.
