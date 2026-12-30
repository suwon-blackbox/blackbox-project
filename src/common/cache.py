"""공통 전처리 캐시 읽기·쓰기 (docs/interfaces.md 1절).

폴더: <cache_dir>/<source>/<video_id>/{meta.json, tracks.csv, frames.npz}
형식을 바꾸면 CACHE_VERSION 을 올리고 docs/interfaces.md 를 같이 고친다.
읽을 때 버전이나 형식이 다르면 바로 에러를 내서, 서로 다른 형식이 조용히 섞이지 않게 한다.
"""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.common.paths import PROJECT_ROOT, load_paths
from src.common.video import Video

CACHE_VERSION = 2  # v2: 광류(flow.npz, motion.npz)를 빼고 줄인 사진(frames.npz)을 저장
SOURCES = ("aihub", "comma2k19", "recapture")
TRACK_COLUMNS = ["frame", "t", "track_id", "cls", "x", "y", "w", "h", "score"]
TRACK_CLASSES = {"vehicle", "two_wheeler", "bicycle", "pedestrian"}
BIN_SEC = 0.1                 # Stage 3 답 간격
FRAME_KEYS = {"t", "jpg", "offset"}
FRAME_SIZE = (160, 96)        # 캐시 사진 크기 (가로, 세로)
JPEG_QUALITY = 90
DEFAULT_FOE = (0.5, 0.45)     # 소실점 고정값 (x/width, y/height)


class CacheFormatError(ValueError):
    pass


def cache_path(source: str, video_id: str, root: Path | None = None) -> Path:
    if source not in SOURCES:
        raise ValueError(f"source는 {SOURCES} 중 하나: {source}")
    if "|" in video_id or "/" in video_id:
        raise ValueError(f"video_id에 | 나 / 를 쓸 수 없음: {video_id}")
    return (root or load_paths()["cache_dir"]) / source / video_id


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------- meta.json ----------

def write_meta(folder: Path, video: Video, video_id: str, source: str, split_ours: str, created_by: str) -> dict:
    meta = {
        "cache_version": CACHE_VERSION,
        "video_id": video_id,
        "source": source,
        "split_ours": split_ours,
        "fps": round(video.fps, 4),
        "n_frames": video.n_frames,
        "duration_sec": round(video.duration_sec, 4),
        "width": video.width,
        "height": video.height,
        "created_by": f"{created_by}@{_git_commit()}",
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def read_meta(folder: Path) -> dict:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if meta.get("cache_version") != CACHE_VERSION:
        raise CacheFormatError(f"{folder}: 캐시 버전 {meta.get('cache_version')} ≠ 코드 버전 {CACHE_VERSION} → 다시 생성")
    return meta


# ---------- tracks.csv ----------

def write_tracks(folder: Path, tracks: pd.DataFrame) -> None:
    validate_tracks(tracks)
    tracks[TRACK_COLUMNS].to_csv(folder / "tracks.csv", index=False)


def read_tracks(folder: Path) -> pd.DataFrame:
    read_meta(folder)
    tracks = pd.read_csv(folder / "tracks.csv")
    validate_tracks(tracks)
    return tracks


def validate_tracks(tracks: pd.DataFrame) -> None:
    missing = [c for c in TRACK_COLUMNS if c not in tracks.columns]
    if missing:
        raise CacheFormatError(f"tracks에 없는 열: {missing}")
    bad = set(tracks["cls"].unique()) - TRACK_CLASSES
    if bad:
        raise CacheFormatError(f"알 수 없는 cls: {bad} (허용: {sorted(TRACK_CLASSES)})")
    if (tracks[["w", "h"]] <= 0).any().any():
        raise CacheFormatError("bbox 너비·높이는 양수여야 함 ([x, y, w, h] 좌상단 기준)")


# ---------- frames.npz (작게 줄인 사진, 원본 fps 그대로) ----------

def shrink_frame(frame: np.ndarray) -> np.ndarray:
    """가운데를 5:3 비율로 잘라 FRAME_SIZE로 줄인다 (BGR). 비율이 다른 카메라도 찌그러지지 않게."""
    h, w = frame.shape[:2]
    tw, th = FRAME_SIZE
    cw, ch = min(w, round(h * tw / th)), min(h, round(w * th / tw))
    x, y = (w - cw) // 2, (h - ch) // 2
    return cv2.resize(frame[y:y + ch, x:x + cw], FRAME_SIZE, interpolation=cv2.INTER_AREA)


def write_frames(folder: Path, video: Video) -> None:
    """영상의 모든 프레임을 줄여 JPEG로 저장한다. jpg는 이어 붙인 바이트, i번째 사진은 jpg[offset[i]:offset[i+1]]."""
    chunks = []
    for i in range(video.n_frames):
        ok, buf = cv2.imencode(".jpg", shrink_frame(video.read(i)), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise IOError(f"{video.path}: frame {i} JPEG 변환 실패")
        chunks.append(buf.ravel())
    arrays = {"t": np.asarray(video.times, float),
              "jpg": np.concatenate(chunks) if chunks else np.zeros(0, np.uint8),
              "offset": np.cumsum([0] + [len(b) for b in chunks], dtype=np.int64)}
    validate_frames(arrays)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "frames.npz", **arrays)


def read_frames(folder: Path) -> dict[str, np.ndarray]:
    meta = read_meta(folder)
    with np.load(folder / "frames.npz") as f:
        arrays = {k: f[k] for k in f.files}
    validate_frames(arrays)
    if len(arrays["t"]) != meta["n_frames"]:
        raise CacheFormatError(f"{folder}: 사진 {len(arrays['t'])}장 ≠ meta의 n_frames {meta['n_frames']}")
    return arrays


def validate_frames(arrays: dict[str, np.ndarray]) -> None:
    missing = FRAME_KEYS - set(arrays)
    if missing:
        raise CacheFormatError(f"frames에 없는 키: {sorted(missing)}")
    n, offset = len(arrays["t"]), arrays["offset"]
    if arrays["jpg"].dtype != np.uint8 or arrays["jpg"].ndim != 1:
        raise CacheFormatError("frames['jpg']는 1차원 uint8이어야 함")
    if offset.shape != (n + 1,) or offset[0] != 0 or offset[-1] != len(arrays["jpg"]) or (np.diff(offset) <= 0).any():
        raise CacheFormatError("frames['offset']이 사진 수·jpg 길이와 맞지 않음")
    if (np.diff(arrays["t"]) <= 0).any():
        raise CacheFormatError("frames['t']는 계속 커져야 함")


def decode_frames(frames: dict[str, np.ndarray], idx: np.ndarray) -> np.ndarray:
    """프레임 번호 배열 → 사진 (len(idx), 세로, 가로, 3) uint8 BGR."""
    jpg, offset = frames["jpg"], frames["offset"]
    return np.stack([cv2.imdecode(jpg[offset[i]:offset[i + 1]], cv2.IMREAD_COLOR) for i in idx])


def window_indices(times: np.ndarray, center_t: float, n: int = 9, step_sec: float = 0.2) -> np.ndarray:
    """center_t를 가운데 둔 사진 n장(홀수)의 프레임 번호. 영상 밖은 첫·마지막 프레임을 반복한다.

    0.2초 = 15fps 3장 = 20fps 4장이라 두 데이터의 간격이 똑같다. 0.1초는 15fps에서 1.5장이라 간격이 흔들린다.
    Stage 3 구간 k의 center_t는 0.1k + 0.05 (정답을 잰 시각).
    """
    if n % 2 == 0:
        raise ValueError(f"n은 홀수여야 함: {n}")
    fps = 1.0 / np.median(np.diff(times))
    step = max(1, round(step_sec * fps))
    center = int(np.argmin(np.abs(np.asarray(times) - center_t)))
    return np.clip(center + np.arange(-(n // 2), n // 2 + 1) * step, 0, len(times) - 1)


def time_bins(duration_sec: float, bin_sec: float = BIN_SEC) -> np.ndarray:
    """0.1초 구간 시작 시각 0.0, 0.1, … (마지막 구간이 영상 끝을 넘지 않게)."""
    k = int(np.floor(duration_sec / bin_sec + 1e-9))
    return np.round(np.arange(k) * bin_sec, 6)


# ---------- 내 차 진행 영역 ----------

def ego_corridor(foe: tuple[float, float] = DEFAULT_FOE, bottom_width: float = 0.6, top_width: float = 0.04,
                 ) -> np.ndarray:
    """내 차 진행 영역 사다리꼴 (화면 비율 좌표, 시계 방향 4점: 좌하, 좌상, 우상, 우하).

    화면 아래 끝 가운데에서 소실점으로 좁아진다. 폭 비율은 AI Hub train으로 정해 configs/에 적는다 (담당 미정).
    """
    fx, fy = foe
    return np.array([[0.5 - bottom_width / 2, 1.0], [fx - top_width / 2, fy],
                     [fx + top_width / 2, fy], [0.5 + bottom_width / 2, 1.0]])
