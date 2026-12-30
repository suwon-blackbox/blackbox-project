"""Stage 2 평가.

  python scripts/eval_stage2.py --pred-dir outputs/baseline/aihub            # 예측 vs 사람 라벨

정답: data/labels/stage2/*.csv (scripts/label_stage2.py 결과). 기본은 test 분할만.
라벨이 아직 적을 때는 --split all 로 전체를 본다 (그때 숫자는 참고용).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.output import read_outputs  # noqa: E402
from src.common.paths import load_paths  # noqa: E402
from src.stage2_timing.evaluate import evaluate, load_ground_truth  # noqa: E402


def show_event(name: str, r: dict) -> None:
    if not r.get("n_both"):
        print(f"  {name}: 정답 {r['n']}건, 비교 가능 0건")
        return
    print(f"  {name}: 정답 {r['n']}건 | 0.2초 이내 {r['within_0.2s']:.1%} | 0.5초 이내 {r['within_0.5s']:.1%} | "
          f"평균 오차 {r['mae_sec']:.2f}초 | 놓침 {r['missed']} | 헛예측 {r['false_alarm']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["test", "train", "all"])
    args = ap.parse_args()

    paths = load_paths()
    files = sorted((paths["splits_dir"].parent / "labels" / "stage2").glob("*.csv"))
    if not files:
        sys.exit("라벨 파일 없음 → python scripts/label_stage2.py --annotator <이름>")
    lab_list = pd.read_csv(paths["splits_dir"] / "stage2_labeling.csv", encoding="utf-8-sig")

    gt = load_ground_truth(files, lab_list)
    if args.split != "all":
        gt = gt[gt["split_ours"] == args.split]
    preds = {vid: doc["stage2"] for vid, doc in read_outputs(args.pred_dir).items()}
    r = evaluate(preds, gt)
    print(f"[{args.pred_dir}] split={args.split}  정답 {r['n_gt']}건 중 예측 있음 {r['n_predicted']}건")
    if r["n_predicted"] == 0:
        return
    show_event("충돌", r["collision"])
    show_event("진입", r["entry"])
    print(f"  진입 방향 정확도 {r['entry_side_acc']:.1%}")
    if "avoidable_acc" in r:
        print(f"  피할 공간 정확도 {r['avoidable_acc']:.1%} (yes/no {r['avoidable_n']}건)")
    if r["n_gt"] < 30:
        print("  ※ 정답이 30건 미만이라 숫자가 크게 흔들린다 (참고용)")


if __name__ == "__main__":
    main()
