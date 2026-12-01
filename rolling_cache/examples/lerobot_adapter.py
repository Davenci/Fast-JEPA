"""LeRobot v3.0 ``SampleSource`` 参考适配器（自实现，不依赖 GR00T/lerobot 库）。

**这是实现 ``rolling_cache.SampleSource`` 协议的参考骨架。** 它把
LeRobot v3.0 数据集（``data/`` + ``meta/`` + ``videos/`` 三目录）映射为
解码缓存/滚动池可以消费的自包含样本。

字段协议（与 OpenDM 侧 ``opendm/data/lerobot_source.py`` 一致）：
  - ``video.{cam}`` : 当前帧, shape ``[1, H, W, 3]``, dtype ``uint8``
  - ``state``       : 当前 state, shape ``[state_dim]``, dtype ``float32``
  - ``future_state``: 未来 action_horizon 帧的 state, shape ``[horizon, dim]``

> 完整可运行的实现见 ``opendm/data/lerobot_source.py``（含 PyAV 按时间戳 seek、
> episode 状态缓存等细节）。本文件只抽出骨架 + 关键注释，便于你在**其它项目**
> 里照着实现自己的 ``SampleSource``。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

# 独立模块 rolling_cache（见 third_party/rolling_cache）的 SampleSource 协议。
from rolling_cache.sample_source import SampleSource


class LeRobotSampleSource(SampleSource):
    """把 LeRobot v3.0 数据集映射为 rolling_cache 的 ``SampleSource``。

    每个「训练步」（global_step）对应：当前帧视频 + 当前 state + 未来 horizon 的
    state 序列。实现只需覆盖 4 个协议方法（``num_steps``/``episode_of``/
    ``field_specs``/``decode_step``），其余（分片、磁盘缓存、滚动池、ack）全部复用。
    """

    def __init__(
        self,
        dataset_path: str | Path,
        *,
        cameras: list[str],
        state_indices: list[int],
        action_horizon: int = 1,
        max_episodes: int | None = None,
    ):
        self.dataset_path = Path(dataset_path).resolve()
        self.cameras = list(cameras)
        self.state_indices = [int(i) for i in state_indices]
        self.state_dim = len(self.state_indices)
        self.action_horizon = int(action_horizon)
        self.max_episodes = max_episodes

        self.info = self._load_info()
        # 相机 feature key：'head' -> 'observation.images.head'
        self._cam_feature = {cam: f"observation.images.{cam}" for cam in self.cameras}

        # 读全部 episode 元信息（v3.0 在 meta/episodes/chunk-*/file-*.parquet）
        self.episodes = self._load_episodes()
        if self.max_episodes is not None:
            self.episodes = self.episodes[: self.max_episodes]

        # 全局步 -> (episode_index, in_episode_offset) 的扁平映射
        self._global_to_episode = self._build_flat_map()

        # data 文件首行的「全局行号」缓存（keyed by 文件路径字符串）。
        # meta 的 dataset_from/to_index 是**全局**下标，而按文件读取的列是**单文件内**的
        # 数组，切片前必须减去本文件首行的全局行号（见 _data_file_base_index）。
        self._data_file_base_cache: dict[str, int] = {}

    # ------------------------------------------------------------------ meta

    def _load_info(self) -> dict:
        """读 meta/info.json（含 data_path/video_path 模板、features、fps）。"""
        info_path = self.dataset_path / "meta" / "info.json"
        with open(info_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_episodes(self) -> list[dict]:
        """加载 meta/episodes/ 下所有 episode 元信息，按 episode_index 排序。

        v3.0 的 episodes 每行一个，含 ``data/chunk_index``/``file_index``、
        ``videos/{key}/chunk_index``/``file_index``/``from_timestamp``、
        ``tasks``、``length``、``dataset_from/to_index`` 等。
        """
        episodes_dir = self.dataset_path / "meta" / "episodes"
        if not episodes_dir.exists():
            raise FileNotFoundError(f"meta/episodes not found under {self.dataset_path}")

        rows: list[dict] = []
        for pf in sorted(episodes_dir.glob("chunk-*/file-*.parquet")):
            df = pq.read_table(pf).to_pandas()
            for _, row in df.iterrows():
                rows.append(row.to_dict())
        rows.sort(key=lambda r: int(r["episode_index"]))
        return rows

    def _build_flat_map(self) -> np.ndarray:
        """返回 (episode_list_index, in_episode_offset) 的扁平查找表。

        每个 episode 的有效训练步数 = max(0, length - action_horizon + 1)。
        第一列存「episodes 列表下标」（而非 episode_index），使解码时能直接
        ``self.episodes[ep_idx]`` 取到对应 episode。
        """
        mapping: list[tuple[int, int]] = []
        for ep_idx, ep in enumerate(self.episodes):
            length = int(ep["length"])
            effective = max(0, length - self.action_horizon + 1)
            for in_ep in range(effective):
                mapping.append((ep_idx, in_ep))
        return np.array(mapping, dtype=np.int64).reshape(-1, 2)

    # -------------------------------------------------------- SampleSource 协议

    @property
    def num_steps(self) -> int:
        return int(self._global_to_episode.shape[0])

    def episode_of(self, global_step: int) -> tuple[int, int]:
        ep_idx, in_ep = self._global_to_episode[global_step]
        return int(ep_idx), int(in_ep)

    def field_specs(self) -> dict[str, dict]:
        specs: dict[str, dict] = {}
        for cam in self.cameras:
            feat = self._cam_feature[cam]
            shape = self.info["features"][feat]["shape"]  # [H, W, C]
            specs[f"video.{cam}"] = {"frame_shape": [1] + list(shape), "dtype": "uint8"}
        specs["state"] = {"frame_shape": [self.state_dim], "dtype": "float32"}
        specs["future_state"] = {
            "frame_shape": [self.action_horizon, self.state_dim],
            "dtype": "float32",
        }
        return specs

    def decode_step(self, global_step: int) -> dict[str, np.ndarray]:
        ep_idx, in_ep = self.episode_of(global_step)
        ep = self.episodes[ep_idx]

        sample: dict[str, np.ndarray] = {}
        # 当前帧视频（每一相机各解一帧）；完整实现用 PyAV 按时间戳 seek，见
        # opendm/data/lerobot_source.py 的 _decode_frame。
        for cam in self.cameras:
            sample[f"video.{cam}"] = self._decode_frame(ep, cam, in_ep)

        # 当前 + 未来 state 序列（含当前帧，共 action_horizon 帧；不足时补末帧）
        states = self._load_episode_states(ep_idx)
        start = in_ep
        end = min(start + self.action_horizon, len(states))
        future = states[start:end]
        if future.shape[0] < self.action_horizon:
            pad = np.repeat(future[[-1]], self.action_horizon - future.shape[0], axis=0)
            future = np.concatenate([future, pad], axis=0)
        sample["state"] = future[0].astype(np.float32)
        sample["future_state"] = future.astype(np.float32)
        return sample

    # ------------------------------------------------------------- 辅助方法

    def _data_file_path(self, ep: dict) -> Path:
        """定位某 episode 的 data parquet（data/chunk-{c}/file-{f}.parquet）。"""
        chunk_idx = int(ep["data/chunk_index"])
        file_idx = int(ep["data/file_index"])
        rel = self.info["data_path"].format(chunk_index=chunk_idx, file_index=file_idx)
        return self.dataset_path / rel

    def _video_file_path(self, ep: dict, cam: str) -> Path:
        """定位某 episode 某相机的视频文件（videos/{key}/chunk-{c}/file-{f}.mp4）。"""
        feature = self._cam_feature[cam]
        chunk_idx = int(ep[f"videos/{feature}/chunk_index"])
        file_idx = int(ep[f"videos/{feature}/file_index"])
        rel = self.info["video_path"].format(
            video_key=feature, chunk_index=chunk_idx, file_index=file_idx
        )
        return self.dataset_path / rel

    def _video_from_timestamp(self, ep: dict, cam: str) -> float:
        feature = self._cam_feature[cam]
        return float(ep[f"videos/{feature}/from_timestamp"])

    def _data_file_base_index(self, fpath: Path) -> int:
        """返回该 data 文件首行在数据集中的**全局**行号（由 meta 推算）。

        v3.0 的 ``dataset_from_index``/``dataset_to_index`` 是跨所有 data 文件连续编号的
        **全局**下标，而 ``_episode_timestamps`` / ``_load_episode_states`` 读的是**单个
        data 文件内**的列，切片前必须减去本文件首行的全局行号；一个 data 文件含多个
        episode 时，取指向该文件的全部 episode 中最小的 ``dataset_from_index``。
        """
        key = str(fpath)
        base = self._data_file_base_cache.get(key)
        if base is None:
            bases = [
                int(ep["dataset_from_index"])
                for ep in self.episodes
                if self._data_file_path(ep) == fpath
            ]
            if not bases:
                raise KeyError(f"没有 episode 指向 data 文件 {fpath}")
            base = min(bases)
            self._data_file_base_cache[key] = base
        return base

    def _slice_file_rows(self, arr: np.ndarray, fpath: Path, ep: dict) -> np.ndarray:
        """把 episode 的全局帧范围 ``[dataset_from_index, dataset_to_index)`` 换算成
        ``arr``（该 data 文件内的数组）的切片；越界显式报错，而不是静默切出空数组。"""
        base = self._data_file_base_index(fpath)
        start = int(ep["dataset_from_index"]) - base
        stop = int(ep["dataset_to_index"]) - base
        if not 0 <= start < stop <= len(arr):
            raise ValueError(
                f"episode {ep.get('episode_index')} 的帧范围 [{start}, {stop}) 超出 data 文件 "
                f"{fpath} 的行数 {len(arr)}（meta 的全局 from/to_index 与文件行数不一致）"
            )
        return arr[start:stop]

    def _episode_timestamps(self, ep: dict) -> np.ndarray:
        """返回某 episode 全部帧的 timestamp 数组（局内，秒）。"""
        fpath = self._data_file_path(ep)
        ts = np.asarray(
            pq.read_table(fpath, columns=["timestamp"])
            .column("timestamp")
            .to_numpy(zero_copy_only=False),
            dtype=float,
        )
        return self._slice_file_rows(ts, fpath, ep)

    def _load_episode_states(self, ep_idx: int) -> np.ndarray:
        """加载某 episode 的 state 序列（已按 state_indices 裁剪），shape [length, dim]。

        用 pyarrow 直接读该 episode 所在 data parquet 的 observation.state 列，按
        「全局 dataset_from/to_index − 该文件首行的全局行号」切片取 observation.state
        （一个 data 文件可以只含一个 episode，见 ``_slice_file_rows``）。
        """
        ep = self.episodes[ep_idx]
        fpath = self._data_file_path(ep)
        col = (
            pq.read_table(fpath, columns=["observation.state"])
            .column("observation.state")
            .to_numpy(zero_copy_only=False)
        )
        states = np.stack([np.asarray(v, dtype=np.float32) for v in col])
        states = self._slice_file_rows(states, fpath, ep)
        return states[:, self.state_indices]

    def _decode_frame(self, ep: dict, cam: str, in_ep: int) -> np.ndarray:
        """解码某 episode 第 in_ep 帧，返回 [1, H, W, 3] uint8。

        算法：``from_timestamp + 帧timestamp`` 得绝对时间，seek 到最近前向关键帧后
        顺序解码，取最接近 query ts 的帧。用 PyAV（torchcodec 有 libav 版本依赖问题）。
        """
        import av

        video_path = self._video_file_path(ep, cam)
        from_ts = self._video_from_timestamp(ep, cam)
        timestamps = np.asarray(
            self._episode_timestamps(ep)[in_ep : in_ep + 1], dtype=float
        )
        abs_ts = (from_ts + timestamps).tolist()
        first_ts = min(abs_ts)
        last_ts = max(abs_ts)

        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            container.seek(
                round(first_ts / stream.time_base) - 1,
                backward=True,
                any_frame=False,
                stream=stream,
            )
            loaded_frames: list[np.ndarray] = []
            loaded_ts: list[float] = []
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                current_ts = float(frame.pts * stream.time_base)
                loaded_frames.append(frame.to_ndarray(format="rgb24"))  # (H, W, 3)
                loaded_ts.append(current_ts)
                if current_ts >= last_ts:
                    break

        if not loaded_frames:
            raise RuntimeError(f"No frames decoded from {video_path} in [{first_ts}, {last_ts}]")

        query = np.array(abs_ts)
        loaded = np.array(loaded_ts)
        idx = np.abs(query[:, None] - loaded[None, :]).argmin(1)
        frame = loaded_frames[0] if idx[0] < len(loaded_frames) else loaded_frames[-1]
        return frame[None, ...]  # [1, H, W, 3]


def build_lerobot_sample_source(
    dataset_path: str | Path,
    *,
    cameras: list[str],
    state_indices: list[int],
    action_horizon: int = 1,
    max_episodes: int | None = None,
) -> LeRobotSampleSource:
    """便捷入口：从 LeRobot v3.0 数据集路径构造一个 ``LeRobotSampleSource``。"""
    return LeRobotSampleSource(
        dataset_path=dataset_path,
        cameras=cameras,
        state_indices=state_indices,
        action_horizon=action_horizon,
        max_episodes=max_episodes,
    )
