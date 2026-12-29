# Stage 간 연결 규격 (v1 — 코드 반영됨, B 확인 전)

Stage별로 따로 개발하더라도 **이 문서의 형식만 지키면 8주차 통합 때 그대로 붙는다.**
형식을 바꿔야 하면 PR로 이 문서를 먼저 고치고, 두 사람이 모두 확인한 뒤 코드를 바꾼다.

## v0 → v1 변경 (2026-12-06 코드 반영, B 확인 필요)

| # | 바꾸는 것 | 이유 | 영향 |
|---|---|---|---|
| 1 | 공통 캐시에 **`motion.npz`**(프레임 단위 화면 움직임·충격 신호·소실점) 추가 → 1-4절 | 충돌 순간 화면 전체가 튄다 = Stage 2 충돌 시점의 가장 강한 단서. `flow.npz`는 0.1초 평균이라 순간 신호가 흐려진다 | B: 전처리에 추가. `cache_version` 0 → 1 |
| 2 | **실행 순서를 Stage 3 → Stage 2로**, Stage 2가 Stage 3 출력도 받음 → 0-1절 | 충돌 직전 내 차가 급감속·조향했는지가 "피할 공간"·고의 판단의 근거 | `pipeline.py` 순서와 Stage 2 `predict()` 인자 |
| 3 | **`lanes.csv` 보류**, 소실점 기준 "내 차 진행 영역"으로 대신 → 1-5절 | 차선 모델은 야간·비·교차로에서 자주 실패하고 형식도 미정. 진입 판단에 필요한 건 "내 앞 공간에 들어왔나" | Stage 2 베이스라인이 차선 모델 없이 동작 |
| 4 | ~~Stage 2·3 평가에 재촬영 영상 견고성 점검 추가~~ → **5번과 함께 보류** | 재촬영 영상을 모으지 않음 | 없음 |
| 5 | **Stage 1(재촬영 판별)을 이번 범위에서 제외** (2026-12-29) → 1-6절, 2절 | 교내 프로젝트 범위에 맞춰 Stage 2·3에 집중. 다른 Stage가 Stage 1 결과를 쓰지 않아 영향 없음. 시간이 남으면 추가 | 출력 JSON의 `stage1`은 `null`. 재촬영 수집 안 함 |

Stage 2 모델 방식도 함께 제안한다 (형식이 아니라 방법이라 강제하지 않음): 라벨이 200건뿐이므로 **규칙으로 후보 시점을 뽑고(충격 신호 최고점, 상대 bbox 급확대, 진행 영역 첫 겹침) 작은 분류기가 후보 중 하나를 고르는** 2단계 구조. "항상 75프레임" 베이스라인과의 비교는 그대로 유지한다.

영상 하나로 모든 출력을 한 번에 내는 end-to-end 모델은 검토했으나 채택하지 않는다. Stage마다 정답 출처(Stage 2는 AI Hub 직접 라벨, Stage 3은 comma2k19)가 달라 함께 학습할 데이터가 없고, 8GB GPU·60분 제한에서 무겁다.

## 역할 (2명 기준)

GPU가 있는 곳과 하는 일을 맞췄다. 아래 표의 "담당" 열은 이 역할 이름을 쓴다.

| 역할 | 사람 | 장비 | 맡는 것 |
|---|---|---|---|
| **A** | 박정식 | 데이터 PC + RTX 5060 8GB | 일정·데이터 관리, 최종 통합·60분 최적화, **Stage 3** |
| **B** | 팀원 | RTX 4060 16GB | **공통 전처리 캐시**(검출·추적·광류), **Stage 2** |

- Stage 2가 가장 어렵고 메모리를 많이 쓰므로 16GB 쪽에 둔다. 공통 캐시도 B PC에서 만들어 A에게 넘긴다
- Stage 1은 이번 범위에서 제외했다 (위 변경표 5번)

```
영상 ──▶ 공통 전처리 (B) ──▶ data/cache/<source>/<video_id>/
                              meta.json · tracks.csv · flow.npz · motion.npz (v1)
                                          │
                                          ▼
                              Stage 3 (A, flow, motion)
                                          │ 거동 결과
                                          ▼
                              Stage 2 (B, tracks, motion, Stage 3 결과)
                                          │
                                          ▼
                              최종 출력 JSON (1영상 = 1파일)
```

## 0. 공통 약속

| 항목 | 규칙 | 이유 |
|---|---|---|
| **시간 기준** | 모든 시점은 **초 단위 `t`** (영상 시작 = 0.0). `t = frame / fps` | AI Hub 15fps, comma2k19 20fps, 실제 블랙박스는 제각각 → 프레임 번호로는 비교 불가 |
| 프레임 번호 | 0부터. 원본 영상 기준 (추출 간격과 무관) | **AI Hub `sequence_frame_number`는 1부터라 1을 뺀다** |
| 좌표 | 원본 해상도 픽셀, bbox는 **`[x, y, w, h]` (좌상단 기준)** | AI Hub 라벨과 같은 형식 |
| 좌우 | **내 차(블랙박스 차량) 기준**. 화면 왼쪽 = left | 1인칭 영상 기준 |
| 거동 구간 | 0.1초. 구간 `k`는 `[0.1k, 0.1k+0.1)` 이고 대표 시각은 시작값 `t = 0.1k` | Stage 3 정답 간격 |
| 결측 | 값이 없으면 `null` (JSON) / 빈칸 (CSV). 0이나 -1로 채우지 않는다 | 0이 실제 값일 수 있음 |
| video_id | 확장자 뺀 파일 이름. comma2k19는 `route|segment` → `route_segment` | 폴더 이름에 `|` 사용 불가 |

## 0-1. Stage 실행 순서와 의존 관계 (v1 제안)

| 순서 | 단계 | 입력 | 비고 |
|---|---|---|---|
| 1 | 공통 전처리 | 원본 영상 | 캐시가 있으면 건너뜀 |
| 2 | Stage 3 | `flow.npz`, `motion.npz` | `motion.jolt`가 큰 구간(충돌 직후)은 광류를 믿기 어려우므로 참고 가능 |
| 3 | Stage 2 | `tracks.csv`, `motion.npz`, **Stage 3 출력** | Stage 3 출력은 최종 JSON의 `stage3` 형식 그대로 (`long`, `lat`, `p_long`, `p_lat`) |

- 순환 의존을 만들지 않는다: **Stage 3은 Stage 2 결과를 받지 않는다.** 충돌 시점이 필요하면 `motion.jolt`를 직접 쓴다
- Stage 2를 학습할 때도 Stage 3 출력을 입력으로 쓰려면, Stage 3 모델로 학습 영상 전체를 한 번 추론해 저장해 둔다 (정답이 아니라 **예측값**을 써야 추론 때와 조건이 같다)
- 인터페이스: `Stage2Predictor.predict(video, cache_dir, stage3: dict)` — `src/pipeline.py`의 `run_video()`가 이 순서로 부른다

## 코드로 구현된 부분

이 문서의 규칙은 `src/common/`에 코드로 들어 있다. **직접 구현하지 말고 이 모듈을 쓴다.**

- `src/common/video.py` — `open_video()`, `open_comma_segment()`: 프레임별 시각(`times`), `frame_at(t)`, `iter_frames(start_t, end_t)`.
  comma의 날 HEVC는 OpenCV가 fps를 25로 잘못 읽으므로 반드시 `frame_times`로 연다 (안 주면 에러)
- `src/common/cache.py` — `write_meta/read_meta`, `write_tracks/read_tracks`, `write_flow/read_flow`, `write_motion/read_motion`, `time_bins()`, `vanishing_point()`, `ego_corridor()`.
  쓰고 읽을 때 형식·버전을 검사해서 틀리면 바로 에러를 낸다
- `src/common/output.py` — `validate_output()`: 최종 출력 JSON 검사 (`write_output()`이 쓰기 전에 자동으로 부른다)
- `src/pipeline.py` — 영상 1개 → Stage 3 → Stage 2 → 출력 JSON. Stage별 예측기를 `PREDICTORS`에 등록하고 `configs/pipeline.yaml`에서 고른다
- `tests/` — 위 규칙의 테스트. 고친 뒤에는 `python -m pytest`

## 1. 공통 전처리 캐시

폴더: `data/cache/<source>/<video_id>/` (`source` = `aihub`, `comma2k19`. `recapture`는 Stage 1과 함께 보류)
B의 4060 PC에서 한 번 만들고 A는 이 폴더만 받는다. 원본 영상은 주고받지 않는다.

### 1-1. `meta.json` — 필수

```json
{
  "cache_version": 1,
  "video_id": "sample_001",
  "source": "aihub",
  "split_ours": "train",
  "fps": 15.0,
  "n_frames": 150,
  "duration_sec": 10.0,
  "width": 1920,
  "height": 1080,
  "created_by": "preprocess.py@<git commit>"
}
```

- `split_ours`: AI Hub는 `data/splits/video_split.csv`, comma2k19는 라벨 CSV의 `split` 값을 그대로 쓴다
- 형식을 바꾸면 `cache_version`을 올린다. 읽는 쪽은 버전이 다르면 에러를 낸다

### 1-2. `tracks.csv` — 차량 검출·추적 (Stage 2가 사용)

원본 fps 그대로 모든 프레임에서 검출한다 (ByteTrack은 프레임을 건너뛰면 ID가 잘 끊긴다).

| 컬럼 | 형식 | 설명 |
|---|---|---|
| `frame` | int | 원본 프레임 번호 |
| `t` | float | 초 |
| `track_id` | int | ByteTrack ID. 영상 안에서만 고유 |
| `cls` | str | `vehicle` / `two_wheeler` / `bicycle` / `pedestrian` (AI Hub 클래스명에 맞춤) |
| `x`, `y`, `w`, `h` | float | bbox (원본 픽셀) |
| `score` | float | 검출 신뢰도 0~1 |

### 1-3. `flow.npz` — 화면 움직임 (Stage 3가 사용, 0.1초 구간)

광류는 연속 두 프레임 사이에서 계산한 뒤 **초당 값으로 나누고 0.1초 구간으로 다시 모은다.**
그래야 15fps와 20fps 영상이 같은 입력이 된다.

| 키 | shape | 설명 |
|---|---|---|
| `t` | `(K,)` | 구간 시작 시각 0.0, 0.1, … |
| `grid` | `(K, 4, 4, 2)` | 화면을 4×4 칸으로 나눈 칸별 평균 이동 (dx, dy). **단위: 화면 너비 / 초** (해상도와 무관) |
| `divergence` | `(K,)` | 화면 확장량 (+ 앞으로 다가감) → 가속·감속 단서 |
| `curl` | `(K,)` | 화면 회전량 |
| `mean_dx` | `(K,)` | 전체 평균 가로 이동 → 좌·우 회전 단서 |
| `valid` | `(K,)` bool | 계산 실패·장면 전환 구간은 False |

- 계산 해상도는 가로 480px로 줄여서 한다 (속도). 단위가 화면 너비 기준이라 결과는 같다
- 차량 bbox 영역은 광류 통계에서 뺀다 (다른 차의 움직임이 내 차 움직임으로 보이지 않게)

### 1-4. `motion.npz` — 프레임 단위 움직임·충격 신호 (v1 제안, Stage 2·3이 사용)

`flow.npz`와 같은 광류 계산에서 나오지만 **0.1초로 모으지 않고 프레임마다** 저장한다. 충돌 순간의 흔들림처럼 1~2프레임짜리 신호를 살리기 위해서다.
값 `i`는 프레임 `i-1` → `i` 사이의 움직임이다 (프레임 0은 `valid=False`).

| 키 | shape | 설명 |
|---|---|---|
| `frame` | `(N,)` int | 원본 프레임 번호 0 … N-1 |
| `t` | `(N,)` | 초 (`meta`의 프레임 시각과 같음) |
| `dx`, `dy` | `(N,)` | 화면 전체 평균 이동. 단위: 화면 너비 / 초 (`flow.npz`와 같음). 차량 bbox 영역 제외 |
| `mag` | `(N,)` | 평균 이동 크기 `sqrt(dx² + dy²)` |
| `jolt` | `(N,)` | **충격 신호** = `‖(dx, dy)[i] − (dx, dy)[i-1]‖` × fps. 화면이 갑자기 튀면 커진다 |
| `foe` | `(N, 2)` | 소실점(Focus of Expansion) `(x/width, y/height)`, 0~1. 전진 움직임이 작아 못 구하면 `NaN` |
| `valid` | `(N,)` bool | 계산 실패·장면 전환은 False |

- `jolt`는 계산식이 단순한 v1 정의다. Stage 2 베이스라인에서 써 보고 부족하면 고주파 성분 등으로 바꾸되, 바꾸면 `cache_version`을 올린다
- `cache_version`은 1이다 (v0 캐시는 읽을 때 에러 → 다시 생성). 코드: `src/common/cache.py`의 `motion_from_global()`(dx·dy에서 mag·jolt 계산), `write_motion/read_motion`

### 1-5. 차선 대신 "내 차 진행 영역" (v1 제안, Stage 2가 사용)

v0의 `lanes.csv`(차선 모델, 형식 미정)는 **보류**한다. 대신 Stage 2가 `motion.npz`의 소실점으로 진행 영역을 직접 만든다. 캐시 파일은 따로 두지 않는다.

- 소실점: 영상 전체 `foe`의 중앙값 (`NaN` 제외). 구할 수 없으면 `(0.5, 0.45)` — `cache.vanishing_point()`
- 진행 영역: 화면 아래 끝 가운데에서 소실점으로 좁아지는 사다리꼴 — `cache.ego_corridor()`. 아래 폭·위 폭 비율(기본 0.6 / 0.04)은 B가 AI Hub train 영상으로 정하고 `configs/`에 적는다
- "진입" = 상대 차 bbox 아래 변이 진행 영역에 처음 겹친 순간 (베이스라인 **예측** 정의)
- **정답 라벨의 정의는 바뀌지 않는다.** `entry_frame` 정답은 [labeling_guide.md](labeling_guide.md) 기준(사람이 보고 차선을 넘는 프레임)이고, 진행 영역은 모델이 그 순간을 추정하는 방법일 뿐이다. 이미 한 라벨링은 그대로 쓴다
- 이 방식으로 진입 시점·방향 성능이 부족하다는 결과가 나오면 그때 차선 모델을 다시 검토하고 `lanes.csv` 형식을 정한다

### 1-6. Stage 1 (이번 범위에서 제외)

나중에 추가할 때를 위해 남겨 둔 규칙이다. **Stage 1은 캐시를 쓰지 않는다.**

**재녹화 흔적(모아레)은 고주파 무늬라 해상도를 줄이거나 JPEG로 저장하면 사라진다.**
Stage 1은 원본 영상에서 직접 프레임을 읽고, 저장이 필요하면 원본 해상도 PNG로만 저장한다.

## 2. 최종 출력 JSON

1영상 = 1파일, 파일 이름은 `<video_id>.json`. 전체 예시: [examples/output_example.json](examples/output_example.json)

| 필드 | 형식 | 담당 | 설명 |
|---|---|---|---|
| `schema_version` | int | A | 이 문서 버전 |
| `video_id`, `fps`, `duration_sec` | | A | `meta.json`과 같음 |
| `stage1` | `null` | A | **미구현 (이번 범위에서 제외).** "원본"이라는 뜻이 아니다. 나중에 추가하면 `{label: original/rebroadcast, prob_rebroadcast: 0~1}` |
| `stage2.collision` | `{t, frame, confidence}` 또는 `null` | B | 첫 접촉 순간. 충돌 없으면 `null` |
| `stage2.entry` | `{t, frame, confidence}` 또는 `null` | B | 상대가 내 차로에 들어오기 시작한 순간 |
| `stage2.entry_side` | `left` / `right` / `front` / `rear` / `none` | B | |
| `stage2.avoidable_space` | `yes` / `no` / `unknown` | B | 진입 순간 피할 빈 공간 |
| `stage2.opponent` | `{track_id, bbox_at_collision}` 또는 `null` | B | `tracks.csv`의 ID |
| `stage3.bin_sec` | `0.1` | A | |
| `stage3.classes_long`, `stage3.classes_lat` | 고정 | A | `["가속", "감속", "정속"]`, `["좌", "직진", "우"]` — `p_long`, `p_lat`의 열 순서 |
| `stage3.long` | str 배열 (길이 K) | A | `가속` / `감속` / `정속` |
| `stage3.lat` | str 배열 (길이 K) | A | `좌` / `직진` / `우` |
| `stage3.p_long`, `stage3.p_lat` | `(K, 3)` 배열 | A | 행마다 합 1. 기준값 재조정용 |
| `runtime_sec` | `{preprocess, stage2, stage3}` | A | 60분 제한 관리용 |

- Stage 3은 행 목록 대신 **배열**로 낸다 (10초 영상이면 길이 100). 파일이 작고 읽기 쉽다
- 대회 제출 양식이 확인되면 이 JSON → 제출 양식 변환기를 따로 만든다. 이 형식은 바꾸지 않는다

## 3. 평가 규칙

- 모든 Stage는 `split_ours == "test"`인 영상만으로 평가하고, test 영상은 학습·검증·기준값 조정에 쓰지 않는다
- 하이퍼파라미터·기준값은 train 안에서 다시 떼어낸 검증 세트로 조정한다
- 베이스라인과 함께 보고한다
  - Stage 2: **항상 75프레임(5초)** — AI Hub 클립이 사고 시점 앞뒤 5초로 잘려 있어서 강한 베이스라인이다
  - Stage 3: 항상 `정속·직진`
- **재촬영 영상 견고성 점검 (보류 — Stage 1을 추가할 때 함께)**: Stage 2·3은 재녹화 영상이 들어와도 답을 내야 한다. 원본 test 영상 일부를 재촬영한 `source=recapture` 영상에서 Stage 2·3을 돌려 **원본 결과와 따로** 보고한다
  - Stage 2: 같은 영상의 원본·재촬영 정답이 같으므로 시점 오차를 그대로 비교
  - Stage 3: 정답이 없으므로 원본 영상 예측과의 일치율로 본다
  - 차이가 크면 학습 때 재녹화 흉내 증강(테두리, 원근 왜곡, 모아레, 흔들림)을 넣는다

## 결정할 것 (1주차 회의)

- [ ] 검출 모델 (YOLO 크기)과 `cls` 목록 확정
- [x] ~~차선 모델과 `lanes.csv` 형식 (Stage 2)~~ → v1에서 보류, 1-5절 진행 영역으로 대신 (B 확인 필요)
- [ ] **v1 제안 확인 (B)**: `motion.npz` 추가와 `cache_version` 1, Stage 3 → Stage 2 실행 순서, Stage 1 제외
- [ ] 진행 영역 사다리꼴 비율 (B, AI Hub train으로 결정)
- [ ] 광류 방식: OpenCV Farneback vs RAFT-small (속도 측정 후)
- [ ] Stage 2 평가 허용 오차 (±3프레임 = 0.2초 제안)
