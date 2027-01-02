"""차량 검출·추적 공통 함수 시험. YOLO 없이 돈다."""
import numpy as np
import pytest

from src.common import cache
from src.common.tracks import COCO_TO_CLS, iou, match_opponent, tracks_frame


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
