"""차량 검출·추적 결과(tracks.csv)를 만들고 점검할 때 함께 쓰는 함수. GPU·PyTorch 없이도 불러올 수 있다.

상자는 모두 원본 픽셀의 [x, y, w, h] (좌상단 기준, docs/interfaces.md 1-2절).
"""
import numpy as np
import pandas as pd

from src.common.cache import TRACK_COLUMNS

# YOLO(COCO) 클래스 번호 → tracks.csv의 cls. 여기에 없는 클래스는 검출하지 않는다
COCO_TO_CLS = {0: "pedestrian", 1: "bicycle", 2: "vehicle", 3: "two_wheeler", 5: "vehicle", 7: "vehicle"}


def tracks_frame(rows: list[tuple]) -> pd.DataFrame:
    """(frame, t, track_id, cls, x, y, w, h, score) 목록 → tracks.csv 형식. 한 대도 없으면 빈 표."""
    df = pd.DataFrame(rows, columns=TRACK_COLUMNS)
    df[["t", "score"]] = df[["t", "score"]].astype(float).round(4)
    df[["x", "y", "w", "h"]] = df[["x", "y", "w", "h"]].astype(float).round(1)
    return df[(df["w"] > 0) & (df["h"] > 0)].reset_index(drop=True)


def iou(boxes: np.ndarray, box: np.ndarray) -> np.ndarray:
    """boxes (N, 4)와 상자 하나의 겹침 비율 (0~1)."""
    boxes, box = np.asarray(boxes, float).reshape(-1, 4), np.asarray(box, float)
    left_top = np.maximum(boxes[:, :2], box[:2])
    right_bottom = np.minimum(boxes[:, :2] + boxes[:, 2:], box[:2] + box[2:])
    inter = np.prod(np.clip(right_bottom - left_top, 0, None), axis=1)
    return inter / (boxes[:, 2] * boxes[:, 3] + box[2] * box[3] - inter)


def match_opponent(tracks: pd.DataFrame, boxes: dict[int, np.ndarray], first: int, last: int,
                   min_iou: float = 0.5) -> dict:
    """AI Hub가 표시한 상대 차(isObjectA)를 검출이 찾았는지, 같은 번호로 이어졌는지 잰다 (채점용, 모델에 넣지 않는다).

    boxes: 프레임 번호(0부터) → 상대 차 상자. first~last 프레임만 본다.
    found: 상대 차 상자가 있는 프레임 중 찾은 비율. same_id: 그중 가장 오래 이어진 번호 하나가 차지한 비율
    """
    by_frame = {f: g for f, g in tracks.groupby("frame")}
    frames = [f for f in sorted(boxes) if first <= f <= last]
    ids = []
    for f in frames:
        g = by_frame.get(f)
        if g is None:
            continue
        overlap = iou(g[["x", "y", "w", "h"]].to_numpy(), boxes[f])
        if overlap.max() >= min_iou:
            ids.append(int(g["track_id"].iloc[int(overlap.argmax())]))
    main_id, main_n = (None, 0) if not ids else max(pd.Series(ids).value_counts().items(), key=lambda kv: kv[1])
    n = len(frames)
    return {"n_frames": n, "found": len(ids) / n if n else np.nan, "same_id": main_n / n if n else np.nan,
            "n_ids": len(set(ids)), "main_id": main_id}
