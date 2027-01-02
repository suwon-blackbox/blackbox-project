"""차량 검출·추적 공통 함수 시험. YOLO 없이 돈다."""
import numpy as np
import pytest

from src.common import cache
from src.common.tracks import COCO_TO_CLS, iou, match_opponent, merge_riders, opponent_boxes, tracks_frame


def rows(frames, tid, box):
    return [(f, f / 15, tid, "vehicle", *box, 0.9) for f in frames]


def test_classes_match_cache_format():
    assert set(COCO_TO_CLS.values()) == cache.TRACK_CLASSES


def test_tracks_frame_format_and_empty():
    df = tracks_frame(rows([0], 1, (10, 20, 30, 40)) + rows([1], 2, (0, 0, 0, 5)))   # 너비 0은 버린다
    cache.validate_tracks(df)
    assert list(df.columns) == cache.TRACK_COLUMNS and len(df) == 1
    cache.validate_tracks(tracks_frame([]))


def test_iou():
    got = iou(np.array([[0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5]]), np.array([0, 0, 10, 10]))
    assert got == pytest.approx([1.0, 50 / 150, 0.0])


def test_match_opponent_counts_missing_and_switched_ids():
    box = (100, 100, 50, 40)
    tracks = tracks_frame(rows(range(0, 6), 1, box) + rows(range(6, 8), 2, box) + rows(range(10), 9, (500, 0, 50, 40)))
    r = match_opponent(tracks, {f: np.array(box) for f in range(10)}, 0, 9)
    assert r["found"] == pytest.approx(0.8)      # 8, 9번 장면은 놓침
    assert r["same_id"] == pytest.approx(0.6)    # 1번이 6장, 2번이 2장 → 중간에 번호가 바뀜
    assert (r["n_ids"], r["main_id"]) == (2, 1)
    assert match_opponent(tracks, {}, 0, 9)["n_frames"] == 0


def test_merge_riders():
    df = tracks_frame([(0, 0, 1, "two_wheeler", 100, 200, 80, 60, .9), (0, 0, 2, "pedestrian", 110, 140, 50, 100, .9),
                       (0, 0, 3, "pedestrian", 400, 140, 50, 100, .9), (1, .1, 2, "pedestrian", 110, 140, 50, 100, .9)])
    got = merge_riders(df)
    assert got["track_id"].tolist() == [1, 3, 2]                                   # 탄 사람만 빠진다
    assert got.loc[0, ["x", "y", "w", "h"]].tolist() == [100, 140, 80, 120]        # 사람과 이륜차를 함께 감싼다
    assert merge_riders(tracks_frame([])).empty


def test_opponent_is_whoever_has_a_box():
    box = [1, 2, 3, 4]
    who, boxes = opponent_boxes({10: [(box, "B")], 160427: [(box, "B")]}, n_frames=150)
    assert who == "B" and list(boxes) == [10]                                      # 잘못된 프레임 번호는 버린다
    assert opponent_boxes({1: [(box, "A")], 2: [(box, "B")]}, 150) == (None, {})   # 둘 다 있으면 알 수 없다
    assert opponent_boxes({}, 150) == (None, {})
