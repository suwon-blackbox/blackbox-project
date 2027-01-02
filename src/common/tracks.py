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


def merge_riders(tracks: pd.DataFrame, min_inside: float = 0.3) -> pd.DataFrame:
    """이륜차·자전거와 거기 탄 사람을 상자 하나로 합친다 (번호와 cls는 탈것을 따른다).

    YOLO는 사람과 탈것을 따로 잡지만 AI Hub 상자는 함께 감싼다. 사람 상자의 min_inside 이상이 탈것과 겹치면 탄 것으로 본다.
    """
    bikes = tracks[tracks["cls"].isin(["two_wheeler", "bicycle"])]
    people = {f: g for f, g in tracks[tracks["cls"] == "pedestrian"].groupby("frame")}
    out, riders = tracks.copy(), []
    for i, b in bikes.iterrows():
        g = people.get(b["frame"])
        if g is None:
            continue
        p, bike = g[["x", "y", "w", "h"]].to_numpy(float), b[["x", "y", "w", "h"]].to_numpy(float)
        lt, rb = np.maximum(p[:, :2], bike[:2]), np.minimum(p[:, :2] + p[:, 2:], bike[:2] + bike[2:])
        inside = np.prod(np.clip(rb - lt, 0, None), axis=1) / (p[:, 2] * p[:, 3])
        j = int(inside.argmax())
        if inside[j] < min_inside or g.index[j] in riders:
            continue
        riders.append(g.index[j])
        x1, y1 = np.minimum(p[j, :2], bike[:2])
        x2, y2 = np.maximum(p[j, :2] + p[j, 2:], bike[:2] + bike[2:])
        out.loc[i, ["x", "y", "w", "h"]] = [x1, y1, x2 - x1, y2 - y1]
    return out.drop(index=riders).reset_index(drop=True)


def opponent_boxes(items: dict[int, list], n_frames: int) -> tuple[str | None, dict[int, np.ndarray]]:
    """AI Hub 상자 {프레임: [(상자, 'A'|'B')]} → (상대가 A인지 B인지, {프레임: 상자}).

    내 차는 화면에 안 나오므로 상자가 있는 쪽이 상대다. 1인칭이어도 상대가 B인 영상이 절반 가까이 된다.
    A와 B가 다 있으면 누가 상대인지 알 수 없어 (None, {}). 영상 길이를 넘는 잘못된 프레임 번호는 버린다.
    """
    valid = {f: bs for f, bs in items.items() if 0 <= f < n_frames}
    who = {w for bs in valid.values() for _, w in bs}
    if len(who) != 1:
        return None, {}
    return who.pop(), {f: np.array(bs[0][0], float) for f, bs in valid.items()}


def match_opponent(tracks: pd.DataFrame, boxes: dict[int, np.ndarray], first: int, last: int,
                   min_iou: float = 0.5) -> dict:
    """AI Hub가 표시한 상대를 검출이 찾았는지, 같은 번호로 이어졌는지 잰다 (채점용, 모델에 넣지 않는다).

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
