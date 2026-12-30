# 공유 시트 양식

CSV를 Google Sheets로 가져와(파일 → 가져오기) 세 사람이 같이 쓴다. 첫 줄 예시 행은 지우고 사용한다.

## gpu_schedule.csv — GPU 예약·사용 기록

두 대(5060, 4060)를 누가 언제 쓰는지와 (**4060은 B와 C가 나눠 쓰므로 꼭 예약한다**) RunPod 비용을 한 표에서 관리한다. 계획서 8장의 "사용 기록표" 역할.

| 열 | 값 |
|---|---|
| `gpu` | `RTX5060` / `RTX4060` / `RunPod-L40S` / `Colab` |
| `person` | `A` / `B` / `C` (docs/interfaces.md 역할) |
| `stage` | `common` / `stage2` / `stage3` / `integration` |
| `wandb_run` | W&B 실험 이름. 규칙: `stage<N>-<모델>-<입력>-v<번호>-<사람>` |
| `planned_hours` / `actual_hours` | 예약 시간 / 실제 사용 시간 (주간 회의에서 확인) |
| `runpod_cost_usd` | RunPod 사용 시에만 |

## recapture_log.csv — Stage 1 재촬영 기록 (지금은 쓰지 않음)

**Stage 1을 이번 범위에서 제외해 재촬영은 하지 않는다.** 나중에 추가할 때를 위해 양식만 남겨 둔다.

재녹화 영상 1개당 1행. **목표: 원본 100개 × 조건 3가지 = 재녹화 300개** (계획서의 600개에서 줄임, 3명이면 1인당 100개).
원본 100개는 `split_ours`가 train 80 / test 20이 되게 고른다. **촬영 조건을 남겨야 "어떤 조건에서 틀리는지"를 분석할 수 있다.**

| 열 | 값 |
|---|---|
| `clip_id` | `R0001`부터. 파일 이름과 같게 |
| `source_video` | 화면에 띄운 원본 영상 이름 |
| `source_split` | 원본의 `split_ours`. **재녹화본은 원본과 같은 분할을 따른다** (같은 원본이 train/test에 섞이면 점수가 부풀려짐) |
| `display_type` | `monitor` / `laptop` / `tv` / `tablet` / `phone` |
| `refresh_hz` | 60, 120, 144 … (모아레·깜빡임 패턴에 영향) |
| `distance_cm`, `angle_deg` | 화면까지 거리, 정면 기준 기울기 (0 = 정면) |
| `room_light` | `dark` / `normal` / `bright` |
| `screen_brightness` | `low` / `mid` / `high` |
| `holding` | `handheld` / `tripod` |
| `orientation` | `landscape` / `portrait` |

조건은 골고루 바꾼다. 같은 조건만 반복하면 모델이 그 조건만 외운다.
