"""차량 검출·추적이 사고 상대를 잘 찾았는지 점검한다. 정답은 AI Hub의 사고 차량 상자이고 채점에만 쓴다.

  python scripts/eval_tracks.py                # train 영상으로 점검 (설정을 고르는 동안에는 test를 보지 않는다)
  python scripts/eval_tracks.py --preview 5    # 가장 못한 5건을 상자를 그린 영상으로 저장 (내 PC에서만 본다)

통과 기준 (docs/plan_c.md 8단계): 상대 차가 충돌까지 같은 번호로 이어짐
  → 충돌 직전 1초 동안, 상대 차 상자가 있는 장면의 80% 이상에서 같은 번호로 찾으면 통과
AI Hub 상자는 영상에 따라 상대가 A(isObjectA)이기도 B(isObjectB)이기도 하다. 내 차는 화면에 안 나오므로 상자가 있는 쪽을 상대로 본다.
출력에는 숫자만 나오고, 영상별 결과는 outputs/tracks_eval/ 에 저장한다 (git 제외).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.label_stage2 import build_box_index  # noqa: E402
from src.common.cache import cache_path, read_meta, read_tracks  # noqa: E402
from src.common.paths import PROJECT_ROOT, load_paths  # noqa: E402
from src.common.tracks import match_opponent, merge_riders, opponent_boxes  # noqa: E402
from src.common.video import open_video  # noqa: E402

COLLISION_T = 5.0      # AI Hub 영상은 사고 시점 앞뒤 5초로 잘려 있다
PASS_RATIO = 0.8


def save_preview(video_path: Path, tracks: pd.DataFrame, opponent: dict[int, np.ndarray], out: Path,
                 who: str = "A") -> None:
    """초록 = 검출한 차와 번호, 빨강 = AI Hub 상대 (A 또는 B)."""
    by_frame = {f: g for f, g in tracks.groupby("frame")}
    with open_video(video_path) as v:
        scale = 960 / v.width
        size = (960, int(v.height * scale) // 2 * 2)
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), v.fps, size)
        for i, t, frame in v.iter_frames():
            img = cv2.resize(frame, size)
            drawn = [(r.x, r.y, r.w, r.h, (0, 200, 0), f"{r.track_id}") for r in by_frame[i].itertuples()] \
                if i in by_frame else []
            if i in opponent:
                drawn.append((*opponent[i], (0, 0, 255), who))
            for x, y, w, h, color, text in drawn:
                p = (int(x * scale), int(y * scale))
                cv2.rectangle(img, p, (int((x + w) * scale), int((y + h) * scale)), color, 2)
                cv2.putText(img, text, (p[0], max(15, p[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(img, f"{t:.2f}s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(img)
        writer.release()


def main() -> None:
    paths = load_paths()
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "test", "all"])
    ap.add_argument("--cache-dir", type=Path, default=paths["cache_dir"])
    ap.add_argument("--preview", type=int, default=0, help="가장 못한 N건을 영상으로 저장")
    args = ap.parse_args()

    lab = pd.read_csv(paths["splits_dir"] / "stage2_labeling.csv", encoding="utf-8-sig")
    if args.split != "all":
        lab = lab[lab["split_ours"] == args.split]
    folder_of = lambda name: cache_path("aihub", name, args.cache_dir)  # noqa: E731
    lab = lab[[(folder_of(n) / "tracks.csv").exists() for n in lab["video_name"]]].reset_index(drop=True)
    if lab.empty:
        sys.exit("점검할 tracks.csv 없음 → python scripts/build_tracks.py")
    boxes = build_box_index(lab, paths["aihub_root"],
                            paths["splits_dir"].parent / "labels" / "stage2" / "aihub_boxes.json")

    rows, opponents = [], {}
    for r in lab.itertuples(index=False):
        meta = read_meta(folder_of(r.video_name))
        fps = meta["fps"]
        tracks = merge_riders(read_tracks(folder_of(r.video_name)))
        who, opp = opponent_boxes(boxes.get(r.video_name, {}), meta["n_frames"])
        opponents[r.video_name] = (who, opp)
        hit = round(COLLISION_T * fps)
        before = match_opponent(tracks, opp, 0, hit)
        last = match_opponent(tracks, opp, hit - round(fps), hit)
        loose = match_opponent(tracks, opp, hit - round(fps), hit, min_iou=0.3)
        rows.append({"video_name": r.video_name, "group": r.label_group, "opponent": who, "n_boxes": last["n_frames"],
                     "found_before": before["found"], "found_1s_loose": loose["found"], "found_1s": last["found"], "same_id_1s": last["same_id"],
                     "n_ids_1s": last["n_ids"], "cars_per_frame": len(tracks) / max(1, tracks["frame"].nunique())})
    res = pd.DataFrame(rows)
    res["pass"] = res["same_id_1s"] >= PASS_RATIO
    out_dir = PROJECT_ROOT / "outputs" / "tracks_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / f"{args.split}.csv", index=False, encoding="utf-8-sig")

    ok = res[res["n_boxes"] > 0]
    print(f"split={args.split}  점검한 영상 {len(ok)}건 (뺀 영상 {len(res) - len(ok)}건: A·B 상자가 섞이거나 없음 "
          f"{int(res['opponent'].isna().sum())}, 충돌 직전에 상자 없음 {int((res['opponent'].notna() & (res['n_boxes'] == 0)).sum())})")
    print(f"  상대가 A인 영상 {int((ok['opponent'] == 'A').sum())}건, B인 영상 {int((ok['opponent'] == 'B').sum())}건")
    if ok.empty:
        return
    print(f"  상대 차를 찾은 비율: 충돌 전 전체 {ok['found_before'].mean():.1%}, 충돌 직전 1초 {ok['found_1s'].mean():.1%}")
    print(f"    느슨하게 비교하면 (상자가 30% 이상 겹침): 충돌 직전 1초 {ok['found_1s_loose'].mean():.1%}")
    print(f"  영상별로: 80% 이상 찾음 {int((ok['found_1s'] >= 0.8).sum())}건, 일부만 {int(ok['found_1s'].between(0.2, 0.8, inclusive='left').sum())}건, "
          f"거의 못 찾음(20% 미만) {int((ok['found_1s'] < 0.2).sum())}건")
    print(f"  충돌 직전 1초를 같은 번호로 이어간 비율: {ok['same_id_1s'].mean():.1%}")
    print(f"  통과 {int(ok['pass'].sum())}/{len(ok)}건 ({ok['pass'].mean():.1%})")
    for group, g in ok.groupby("group"):
        print(f"    {group}: 통과 {int(g['pass'].sum())}/{len(g)}, 찾은 비율 {g['found_1s'].mean():.0%}, "
              f"같은 번호 {g['same_id_1s'].mean():.0%}")
    print(f"  영상별 결과 → {out_dir / (args.split + '.csv')}")

    if args.preview:
        names = ok.sort_values(["same_id_1s", "found_1s"])["video_name"].head(args.preview)
        prev_dir = PROJECT_ROOT / "outputs" / "tracks_preview"
        prev_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            who, opp = opponents[name]
            save_preview(paths["raw_dir"] / "stage2_labeling" / f"{name}.mp4", merge_riders(read_tracks(folder_of(name))),
                         opp, prev_dir / f"{name}.mp4", who)
        print(f"  가장 못한 {len(names)}건 영상 → {prev_dir}  (초록 = 찾은 차, 빨강 = AI Hub 상대. 외부에 올리지 않는다)")


if __name__ == "__main__":
    main()
