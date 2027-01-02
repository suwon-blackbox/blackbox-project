"""영상마다 차량을 찾아(YOLO) 같은 차끼리 번호를 이어(ByteTrack) tracks.csv로 저장한다.

  python scripts/build_tracks.py --limit 3        # 먼저 3개만 시험
  python scripts/build_tracks.py                  # 전체. 중간에 꺼도 다시 실행하면 이어서 한다
  python scripts/build_tracks.py --overwrite      # 설정을 바꿔 처음부터 다시

입력: data/raw/stage2_labeling/*.mp4
출력: data/cache/aihub/<video_id>/{meta.json, tracks.csv} (형식: docs/interfaces.md 1-2절)
처음 실행할 때 모델 파일을 인터넷에서 한 번 내려받는다. 영상은 PC 밖으로 나가지 않는다.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.cache import CacheFormatError, cache_path, read_tracks, write_meta, write_tracks  # noqa: E402
from src.common.paths import load_paths  # noqa: E402
from src.common.tracks import COCO_TO_CLS, tracks_frame  # noqa: E402
from src.common.video import open_video  # noqa: E402


def load_model(weights: str):
    try:
        import torch
        from ultralytics import YOLO, settings
    except ImportError as e:
        sys.exit(f"{e.name} 없음 → README의 설치(학습 PC) 명령을 먼저 실행")
    settings.update({"sync": False})  # 사용 통계를 외부로 보내지 않는다
    return YOLO(weights), torch.cuda.is_available()


def track_video(model, path: Path, args: argparse.Namespace, device) -> tuple[pd.DataFrame, object]:
    for tracker in getattr(model.predictor, "trackers", []):
        tracker.reset()  # 앞 영상의 차 번호가 이어지지 않게
    rows = []
    with open_video(path) as video:
        for i, t, frame in video.iter_frames():
            boxes = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=list(COCO_TO_CLS),
                                imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)[0].boxes
            if boxes is None or boxes.id is None:
                continue
            for (x1, y1, x2, y2), tid, c, s in zip(boxes.xyxy.tolist(), boxes.id.int().tolist(),
                                                   boxes.cls.int().tolist(), boxes.conf.tolist()):
                rows.append((i, t, tid, COCO_TO_CLS[c], x1, y1, x2 - x1, y2 - y1, s))
    return tracks_frame(rows), video


def is_done(folder: Path) -> bool:
    try:
        read_tracks(folder)
        return True
    except (OSError, ValueError, CacheFormatError):
        return False


def main() -> None:
    paths = load_paths()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=paths["raw_dir"] / "stage2_labeling")
    ap.add_argument("--cache-dir", type=Path, default=paths["cache_dir"], help="다른 설정과 비교할 때 따로 저장할 곳")
    ap.add_argument("--model", default="yolo26m.pt", help="작고 빠름 n < s < m < l < x 크고 정확함")
    ap.add_argument("--imgsz", type=int, default=1280, help="검출할 때 사진 크기. 크면 멀리 있는 차를 더 잘 찾는다")
    ap.add_argument("--conf", type=float, default=0.1, help="ByteTrack이 흐릿한 차도 이어 주므로 낮게 둔다")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    videos = sorted(args.input.glob("*.mp4"))
    if not videos:
        sys.exit(f"영상 없음: {args.input}  → python scripts/make_splits.py ... --extract")
    split_csv = paths["splits_dir"] / "video_split.csv"
    split = pd.read_csv(split_csv, encoding="utf-8-sig").set_index("video_name")["split_ours"]
    folder_of = lambda p: cache_path("aihub", p.stem, args.cache_dir)  # noqa: E731
    todo = [p for p in videos[:args.limit] if args.overwrite or not is_done(folder_of(p))]
    print(f"영상 {len(videos)}건 중 이번에 할 것 {len(todo)}건 → {args.cache_dir / 'aihub'}")
    if not todo:
        return

    model, has_gpu = load_model(args.model)
    device = 0 if has_gpu else "cpu"
    print(f"모델 {args.model}, 사진 크기 {args.imgsz}, {'GPU' if has_gpu else 'CPU (아주 느림 → PyTorch cu128 설치 확인)'}")
    failed, n_frames, empty, start = [], 0, [], time.time()
    for path in tqdm(todo, desc="차량 검출"):
        try:
            tracks, video = track_video(model, path, args, device)
        except (OSError, ValueError) as e:  # 영상 하나가 깨져도 나머지는 계속한다
            failed.append((path.name, str(e)))
            continue
        folder = folder_of(path)
        write_meta(folder, video, path.stem, "aihub", str(split.get(path.stem, "unknown")),
                   f"build_tracks.py {Path(args.model).stem} {args.imgsz}")
        write_tracks(folder, tracks)
        n_frames += video.n_frames
        if tracks.empty:
            empty.append(path.name)
    sec = time.time() - start
    print(f"\n완료 {len(todo) - len(failed)}건, {sec / 60:.1f}분 (1초에 {n_frames / max(sec, 1e-9):.0f}장)")
    if empty:
        print(f"차를 한 대도 못 찾은 영상 {len(empty)}건")
    for name, err in failed:
        print(f"  [실패] {name}: {err}", file=sys.stderr)


if __name__ == "__main__":
    main()
