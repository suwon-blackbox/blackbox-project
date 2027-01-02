# 블랙박스 영상 기반 고의교통사고 분석 AI

블랙박스 영상을 넣으면 **고의사고인지 판단할 근거**(언제 부딪혔나, 상대가 언제 어디서 들어왔나, 피할 공간이 있었나, 내 차는 어떻게 움직였나)를 자동으로 뽑는다.

- 계획서: `블랙박스_고의사고분석AI_프로젝트계획서_박정식.pdf`
- 이 문서: 지금 `main`의 코드에 2026-12-30 회의 내용을 합친 것. **"제안"이라고 적힌 부분은 팀 확인 전이다**

## 한눈에 보기

| 항목 | 지금 |
|---|---|
| 끝난 것 | 데이터 목록, 학습용·시험용 분할, 라벨링 도구, 채점 코드, 실행 뼈대, 캐시 형식 |
| 하는 중 | AI Hub 영상 받기 |
| 다음 | 300건 라벨링, 차량 검출, 모델 학습과 비교 |
| 아직 없는 것 | 줄인 사진(`frames.npz`)을 만드는 실행 코드, 학습한 모델 |

### 브랜치 안내

| 브랜치 | 내용 | 상태 |
|---|---|---|
| `main` | 3명·300건 코드, 사진 캐시 형식, 모든 문서 | **코드·문서 모두 여기가 최신** |
| `pjs_blackbox` | A의 작업 브랜치 | 내용이 모두 `main`에 들어 있음 |
| `bjg_blackbox` | C의 작업 브랜치 | 내용이 모두 `main`에 들어 있음 |
| `structure-v1`, `claude/fervent-dirac-cc56hh` | 예전 작업 | 내용이 모두 `main`에 들어 있음. 더 쓰지 않는다 |

작업을 시작하기 전에 `main`을 자기 브랜치에 먼저 합친다.

## 무엇을 맞히나

| Stage | 질문 | 폴더 |
|---|---|---|
| ~~1~~ | ~~원본인가, 모니터를 다시 찍은 영상인가~~ → **이번 범위에서 제외** | `src/stage1_rebroadcast/` (빈 폴더) |
| 2 | 충돌·진입 시점은 언제이고 어떤 상황인가 | `src/stage2_timing/` |
| 3 | 내 차는 0.1초마다 가속/감속/정속 × 좌/우/직진 중 무엇인가 | `src/stage3_egomotion/` |

**Stage 1 제외 (2026-12-29 결정)**: 교내 프로젝트 범위에 맞춰 Stage 2·3에 집중한다. 시간이 남으면 추가한다.
계획서에는 Stage 1이 들어 있으므로 발표·보고서에는 "미구현"으로 적는다. Stage 2·3의 번호는 그대로 쓴다.

**과실비율이나 "고의다/아니다"는 답하지 않는다.** 고의 여부는 영상만으로 정답을 만들 수 없어서, AI는 근거를 뽑고 최종 판단은 사람이 한다.

| 근거 | 어디서 나오나 | 고의 판단에 쓰이는 이유 |
|---|---|---|
| 충돌 순간, 진입 순간 | Stage 2 | 둘 사이가 길면 피할 시간이 있었다 |
| 진입 방향 | Stage 2 | 상대가 어디서 들어왔는지 |
| 피할 공간 | Stage 2 | 피할 수 있었는지 |
| 내 차의 감속·조향 | Stage 3 | 피하려고 했는지 |

**의심 신호 요약 (제안)**: 근거를 규칙으로 모아 보여 준다. 새 라벨이 필요 없고, 고의라고 단정하지 않는다.
예: `피할 시간 1.8초, 피할 공간 있음, 감속 없음, 조향 없음 → 의심 신호 4개 중 4개`

## 팀 (3명)

| 사람 | 장비 | 회의 전 역할 | 회의 후 역할 (제안) |
|---|---|---|---|
| A (박정식) | 데이터 PC + RTX 5060 8GB | 데이터 관리, 통합·60분 최적화, Stage 3 | 데이터 관리, 통합, Stage 2의 ② 시간 흐름 |
| B (팀원) | RTX 4060 16GB | 공통 전처리 캐시, Stage 2 | comma2k19, Stage 2의 ③ 영상 직접 |
| C (팀원) | RTX 5080 16GB | – | 차량 검출·추적, Stage 2의 ① 표, 시간이 남으면 ④ |

라벨링은 셋이 나눠서 한다. Stage 3 담당은 [정해야 할 것](#정해야-할-것) 참고.

Stage 사이에 주고받는 파일 형식과 최종 출력은 [docs/interfaces.md](docs/interfaces.md), 공유 시트 양식은 [docs/templates/](docs/templates/README.md).

## 전체 순서

```mermaid
flowchart LR
    A[AI Hub 영상 받기] --> B[300건 뽑기]
    B --> C[라벨링<br/>정답]
    B --> D[차량 검출<br/>표의 특성]
    E[comma2k19 받기] --> F[센서로 정답<br/>자동 생성] --> G[Stage 3<br/>3D CNN 학습]
    C --> H[Stage 2<br/>모델 비교]
    D --> H
    G --> H
    G --> I[통합]
    H --> I
    I --> J[시험용으로<br/>최종 채점 1회]
```

| 순서 | 할 일 | 비고 |
|---|---|---|
| 1 | AI Hub 영상·라벨 받기, 프로젝트 설치 | 각자 |
| 2 | 300건 뽑기 | `main`을 받은 뒤 [1단계](#1단계-데이터-인벤토리)로 영상 목록을 만들고, [3단계](#3단계-평가용-분할과-라벨링-대상) 명령을 **그대로** 실행한다. 셋의 목록이 같아야 한다. 2단계 결과는 저장소에 있어 건너뛴다 |
| 3 | 라벨링, 차량 검출 | 서로 기다리지 않고 동시에 |
| 4 | Stage 3 학습 (comma2k19) | 라벨링이 끝나기 전에도 시작할 수 있다 |
| 5 | Stage 2 모델 비교 | 라벨과 차량 검출이 끝난 뒤 |
| 6 | 통합, 시험용으로 최종 채점, 보고서 | 전체 추론 60분 안에 |

## 데이터 받기

AI Hub는 [교통사고 영상 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=597)를 **각자 가입하고 승인받아 각자 받는다.** 받은 파일은 팀원끼리도 주고받지 않는다.

| 받을 것 | 파일 이름 | 개수 | 용량 |
|---|---|---|---|
| 영상 | `TS_*_영상_*.zip` 전부 (24개), `VS_*_영상_*.zip` 중 아래 6개를 뺀 나머지 (15개) | 39개 | 약 134GB |
| 라벨 | `TL_*.zip`, `VL_*.zip` 전부 | 93개 | 약 4.3GB |

- 빼는 6개: `VS_차대보행자_영상_횡단보도(신호등없음).zip`, `VS_차대보행자_영상_횡단보도(신호등없음)부근.zip`, `VS_차대보행자_영상_횡단보도(신호등있음).zip`, `VS_차대보행자_영상_횡단보도(신호등있음)부근.zip`, `VS_차대자전거_영상_직선도로.zip`, `VS_차대차_영상_차도와차도가아닌장소.zip`
- **`원천데이터` 폴더를 통째로 고르지 않는다.** `TS_*_이미지_*`, `VS_*_이미지_*`(사진 원본)는 쓰지 않는다
- **프로젝트를 먼저 받고(clone) 그 폴더 안에 저장한다.** 폴더가 비어 있지 않으면 프로젝트를 받을 수 없다
- 압축은 풀지 않는다. 폴더 이름도 그대로 둔다: `AI_HUB_data/095.교통사고 영상 데이터/01.데이터/{1.Training, 2.Validation}/`
- comma2k19는 B만 받는다. 지금은 `Chunk_1.zip` 하나만 → [4단계](#4단계-comma2k19-stage-3-정답)

## 라벨링 (Stage 2 정답)

- 300건을 3명이 나눈다 (1인당 100건, 겹치는 영상 없음)
- 항목은 충돌 순간, 진입 순간, 진입 방향, 피할 공간, 영상 상태 5가지. 기준과 키는 [docs/labeling_guide.md](docs/labeling_guide.md)
- 도구의 빨간 박스는 AI Hub가 미리 표시한 상대 차다. 라벨링할 때 참고만 한다
- 각자의 `data/labels/stage2/<이름>.csv`를 한 폴더에 모으면 채점 코드가 합친다. 라벨 파일은 저장소에 올리지 않는다 (git 제외)

## Stage 2: 모델 비교 계획 (제안)

컴퓨터 3대에서 서로 다른 계열을 학습하고 같은 조건에서 비교한다. 아래는 **충돌 시점 찾기** 기준이다.

| 계열 | 후보 모델 | 모델에 보여 주는 것 | 특성을 고르는 쪽 | 필요한 것 |
|---|---|---|---|---|
| ① 표 | 로지스틱 회귀, 랜덤 포레스트, 그래디언트 부스팅, MLP | 표 한 줄 (한 순간) | 사람 | 라벨, 차량 검출 |
| ② 시간 흐름 | 1D-CNN, GRU, 작은 트랜스포머 | 같은 표 여러 줄을 순서대로 | 사람 | ①의 표 |
| ③ 영상 직접 | 3D CNN (Stage 3에서 먼저 학습한 것) | 이어진 사진 여러 장 | 모델 | 라벨, Stage 3 모델 |
| ④ 공개 모델 | 3D ResNet(R3D-18), 시간이 남으면 VideoMAE | 이어진 사진 여러 장 | 미리 학습된 모델 | 라벨 |

**넘어야 할 기준점**: "항상 영상 가운데"와, 학습 없이 규칙으로 찾는 방법(상대 차가 갑자기 커진 순간, 앞뒤 사진 차이가 가장 큰 순간). 시간이 부족하면 ④를 뺀다.

**공통 시작**
1. 시험용은 기존 `video_split.csv`의 `test`(약 20%, 60건 안팎)를 그대로 쓴다. 나머지에서 약 60건을 검증용으로 떼고, 이 목록을 셋이 똑같이 쓴다
2. 기준점의 점수를 잰다

**① 표**
1. YOLO + ByteTrack으로 차를 찾아 이어 주고, 규칙으로 상대 차를 고른다. 맞게 골랐는지는 AI Hub의 `isObjectA` 박스와 비교해 잰다
2. 상대 차 크기, 커지는 속도, 화면 속 위치, 앞뒤 사진 차이(화면 흔들림)를 표로 만든다
3. 충돌 순간 앞뒤 3장면은 1, 나머지는 0 (1이 약 5%인 불균형 문제)
4. 데이터 진단: 차를 놓친 장면, 이상한 값, 충돌이 없거나 가려진 영상
5. `표준화 → 변수 선택 → 모델`을 파이프라인으로 묶어 기본 설정으로 비교한다
6. 가장 좋은 모델을 튜닝하고 `class_weight`를 적용한다

**② 시간 흐름**
1. ①의 4번까지 끝난 표를 받는다
2. 앞뒤 1초의 줄을 순서대로 한 묶음으로 만든다
3. 1D-CNN을 먼저 학습하고 GRU, 작은 트랜스포머와 비교한다
4. 묶음 길이와 층 수를 튜닝한다

**③ 영상 직접**
1. 영상을 160×96 사진으로 줄여 저장한다 (`frames.npz`)
2. Stage 3에서 학습한 3D CNN의 앞부분을 가져온다
3. 마지막 부분을 "충돌인가?"로 바꿔 우리 라벨로 마무리 학습한다. 충돌은 짧으므로 사진 간격을 더 촘촘하게 실험한다

**④ 공개 모델**
1. 미리 학습된 모델 파일을 받고, 영상을 모델의 입력 크기에 맞춘다
2. 마지막 부분만 우리 라벨로 학습한다
3. 점수가 낮으면 뒤쪽 몇 층을 더 학습한다

**공통 끝**
1. 영상마다 확률이 가장 높은 장면을 충돌 시점으로 정한다
2. 계열별 1등을 검증용 점수로 비교해 최종 모델을 고른다
3. 시험용은 **마지막에 한 번만** 쓴다

진입 순간, 진입 방향, 피할 공간은 충돌 시점을 먼저 끝낸 뒤 같은 방식으로 넓힌다.

## Stage 3: 3D CNN 계획

광류(화면 움직임 계산) 없이 **사진을 바로 본다.** 단계별 통과 기준과 막혔을 때 할 일은 [docs/plan_c.md](docs/plan_c.md).

| | 모델 1: 3D CNN | 모델 2: 3D CNN + 작은 트랜스포머 (최종 목표) |
|---|---|---|
| 입력 | 0.2초 간격 사진 9장 (160×96) | 같음 |
| 구조 | 3D CNN 4층 | 모델 1의 앞부분 + 트랜스포머 1~2층 |
| 출력 | 가속/감속/정속 + 좌/직진/우 | 같음 |

1. 영상 몇 개를 통째로 외울 수 있는지 확인한다 (못 외우면 코드 오류)
2. comma `Chunk_1`로 작게 학습하고 **학습 시간도 잰다**
3. 한국 영상에서 통하는지 AI Hub 약한 정답(`train`)으로 일찍 확인한다
4. 데이터를 전체 10개로 늘려 다시 학습한다
5. 모델 2를 같은 데이터로 학습해 비교하고, 더 좋을 때만 바꾼다

## 비교 규칙

- 셋이 같은 영상 목록과 같은 채점 코드를 쓴다. Stage 2의 대표 점수는 **충돌 시점 0.2초 이내 비율**, Stage 3은 **균형 정답률**
- 데이터는 **영상 단위**로 나눈다. 같은 영상의 장면이 학습용과 시험용에 섞이면 점수가 부풀려진다. k-fold를 쓸 때도 같다
- **"몇 번째 장면인지"는 특성에 넣지 않는다.** AI Hub 영상은 사고가 대체로 가운데라 모델이 그것만 외운다
- **AI Hub의 상대 차 표시(`isObjectA`)는 모델에 넣지 않는다.** 새 영상에는 없는 정보다. 학습용과 시험용 모두 차량 검출 결과를 쓴다
- 표준화 값, 중앙값 같은 통계는 학습용에서만 계산한다
- Stage 2 시험용은 60건 안팎이라 5~10%포인트 차이는 우연일 수 있다. 작은 차이로 순위를 단정하지 않는다

### 결과표 (학습할 때마다 채운다)

**Stage 2 충돌 시점**

| 모델 | 0.2초 이내 비율 (검증) | 평균 오차 (초) | 학습 시간 | 설명 가능성 |
|---|---|---|---|---|
| 항상 영상 가운데 | | | 없음 | |
| 규칙 | | | 없음 | |
| ① 1등: | | | | |
| ② 1등: | | | | |
| ③ 1등: | | | | |
| ④ 1등: | | | | |

**Stage 3 내 차 움직임** (균형 정답률)

| 모델 | comma 종방향 | comma 좌우 | 한국 좌우 (약한 정답) | 학습 시간 |
|---|---|---|---|---|
| 항상 정속·직진 | 33.3% | 33.3% | 33.3% | 없음 |
| 모델 1: 3D CNN | | | | |
| 모델 2: + 작은 트랜스포머 | | | | |

학습 시간은 컴퓨터마다 달라 참고로만 적는다.

## 정해야 할 것

- [ ] 역할을 위 제안대로 나눌지. 차량 검출은 원래 B의 일이다
- [ ] Stage 3 담당. 회의 전에는 A였지만 comma2k19는 B가 받는다. Stage 2의 ③이 Stage 3 모델을 이어 쓰므로 한 사람이 맡는 편이 자연스럽다
- [ ] 줄인 사진(`frames.npz`)을 만드는 코드 담당. Stage 3과 Stage 2의 ③이 기다리므로 가장 먼저 정한다
- [ ] 캐시 형식 변경 확인 (B·C): `flow.npz`·`motion.npz` 삭제, `frames.npz` 추가
- [ ] 의심 신호 요약을 넣을지
- [ ] 직접 만든 라벨과 특성 표를 어떻게 주고받을지. ②는 ①의 표를 받아야 시작할 수 있다
- [ ] Stage 2 검증용 약 60건의 목록을 만들 담당. 아직 만드는 코드가 없고, `eval_stage2.py`도 `test`/`train`/`all`만 고를 수 있다
- [ ] 라벨링 마감일과 최종 마감일

---

아래는 설치와 데이터 준비에 대한 자세한 설명이다.

## 장비 역할

| 장비 | 역할 |
|---|---|
| 데이터 PC (GPU 없음, AI Hub 원본 130GB) | zip 인벤토리, 블랙박스 영상 선별, 라벨링 |
| RTX 5080 16GB, RTX 4060 16GB, RTX 5060 8GB | 라벨링, 전처리, 모델 학습 ([역할](#팀-3명)) |
| 코랩 | comma2k19 캐시로만 실험 (AI Hub 캐시에는 화면이 들어 있어 올리지 않음) |
| RunPod L40S | 마지막 60분 오프라인 추론 검증만 |

AI Hub 영상은 각자 받고, 화면이 들어 있는 캐시(`frames.npz`)도 주고받지 않는다. 같은 코드로 각자 만든다.

## 새 PC에서 처음 할 일

```bash
pip install -r requirements.txt
python scripts/check_env.py        # GPU·CUDA·PyTorch·영상 디코딩·경로 점검. FAIL이 0개여야 함
python -m pytest                   # 공통 코드 테스트
```

## 설치

```bash
pip install -r requirements.txt
```

학습 PC는 PyTorch를 CUDA 12.8 빌드로 먼저 설치한다 (5060·5080은 Blackwell이라 cu128 이상 필수).

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt -r requirements-train.txt
```

PC마다 다른 경로는 `configs/paths.local.yaml`에 적는다 (git 제외). 키는 `configs/paths.yaml`과 같다.

## 1단계: 데이터 인벤토리

zip을 풀지 않고 라벨 JSON만 읽어 영상 목록을 만든다.

```bash
python scripts/build_inventory.py
```

- `data/inventory/videos.csv` — 영상 1건당 1행. 촬영 방식(`filming_way`: bb=블랙박스), 사고 분류·장소, 과실비율, 사고 유형 코드, 어느 zip의 어느 파일인지, 프레임 라벨 수
- `data/inventory/zips.csv` — zip 1개당 1행. 어떤 zip을 풀지 정할 때 사용

Windows 콘솔에서 한글이 깨지면 `python -X utf8 ...`로 실행한다.

### AI Hub 라벨 구조 (확인한 내용)

- **영상 라벨** (`*_영상_*.zip`): 영상 1건당 JSON 1개. 영상 단위 메타데이터만 있고 **충돌·진입 시점은 없다** → Stage 2용 300건은 직접 라벨링.
- **이미지 라벨** (`*_이미지_*.zip`): 영상별 폴더 안에 프레임별 JSON. `objects[]`에 bbox(x, y, w, h)와 `isObjectA`/`isObjectB`(사고 당사자 차량 표시)가 있다 → 상대 차량 검출·추적 학습과 검증에 바로 쓸 수 있다.
- **주의 — AI Hub의 train/val은 영상 단위가 아니다.** 영상 라벨은 train 17,645건 / val 2,207건으로 나뉘지만, 이미지(프레임) 라벨은 같은 영상의 프레임을 약 8:1로 TL/VL에 나눠 넣었다. 따라서 VL 이미지 라벨로 검증하면 학습에 본 영상이 섞인다. **우리 평가용 20%는 `videos.csv`에서 영상 단위로 직접 떼어낸다** (계획서 4장).
- `video_point_of_view`: 1이 17,071건, 3이 2,781건. `filming_way`: bb(블랙박스) 19,720건, cc(CCTV) 132건 → cc는 제외.
- 영상은 전부 **15fps, 10초(150프레임)이고 사고 시점 앞뒤 5초로 잘려 있다** → 충돌이 대체로 75프레임 근처. Stage 2 모델은 "항상 75프레임" 베이스라인과 꼭 비교한다.

## 2단계: 사고유형 코드표

라벨의 `traffic_accident_type`(0~433) 하나가 사고객체·장소·장소특징·A/B 진행방향·과실비율 조합 하나다.
데이터설명서 PDF의 [별첨 ②] 표를 파싱해 `configs/accident_types.csv`로 만들었다 (434/434, 인벤토리의 zip 분류와 전부 일치).

```bash
pip install pdfplumber
python scripts/parse_accident_types.py "docs/aihub/1-56 교통사고 영상 데이터_데이터설명서(수정)_250328.pdf"
```

코드에서는 `src.common.inventory.load_videos()`로 인벤토리와 코드표를 합쳐 읽는다.
**약 1,670건은 사고유형 코드가 비어 있거나(1,648건) 표에 없는 값(434~446, 19건)**이라 `type_known=False`다.

## 3단계: 평가용 분할과 라벨링 대상

**3명·300건 기준이다.** [1단계](#1단계-데이터-인벤토리)에서 만든 `videos.csv`가 있어야 실행된다. 이름과 순서를 바꾸면 담당 영상이 달라지므로 셋 모두 아래 명령을 그대로 쓴다 (`정식` = A, `팀원` = B, `팀원2` = C).

```bash
python scripts/make_splits.py --annotators 정식 팀원 팀원2 --extract
```

- `data/splits/video_split.csv` — 영상 이름 해시로 20%를 평가용(test)으로 고정 (15,841 / 4,011). 같은 스크립트를 돌리면 누구나 같은 분할이 나온다
- `data/splits/stage2_labeling.csv` — Stage 2 시점 라벨링 대상 300건. 블랙박스·1인칭·코드 확인된 영상 중, 차대차 끼어들기류 120 / 차대차 기타 60 / 이륜차 45 / 자전거 37 / 보행자 38. 겹치는 영상 없이 1인당 100건
- `--extract` — 대상 영상 300개를 `data/raw/stage2_labeling/`에 푼다 (약 1분)
- 다 풀면 `data/raw/stage2_labeling/`의 파일이 **300개인지 확인한다.** 받지 않은 영상 zip이 있으면 오류 없이 그 영상만 빠진다

라벨링은 `python scripts/label_stage2.py --annotator 정식` (B는 `팀원`, C는 `팀원2`. 설치 필요 없는 자체 도구). 기준과 키 조작은 [docs/labeling_guide.md](docs/labeling_guide.md).

## 4단계: comma2k19 (Stage 3 정답)

comma.ai 공식 Hugging Face 미러(`commaai/comma2k19`, MIT)에서 Chunk 단위(각 약 9~10GB, 총 10개)로 받는다.
Chunk 1~2는 RAV4, 3~10은 Civic이다.

```bash
cd data/comma2k19/zips
curl -L -C - -o Chunk_1.zip https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_1.zip
sha256sum -c SHA256SUMS --ignore-missing
cd ../../..
python scripts/build_comma_labels.py --chunks Chunk_1
```

- `data/comma2k19/labels/Chunk_N.csv.gz` — 0.1초 구간 1개당 1행. 속도·가속도·요레이트·조향각과 `long_label`(가속/감속/정속), `lat_label`(좌/우/직진), 영상 프레임 위치 `frame_start`
- 기준값은 [configs/stage3.yaml](configs/stage3.yaml) (가속도 ±0.3 m/s², 요레이트 ±2 deg/s). 대회 정의와 다를 수 있으니 클래스 비율을 보고 조정한다
- 평가용 분할은 route(주행 1회) 단위 해시 20%. 같은 주행의 1분 조각이 train/test에 섞이지 않는다
- 확인한 사실: 영상 20fps·1분 조각(1200프레임), `steering_angle`은 +가 좌회전, IMU gyro z(+)는 우회전
- **AI Hub 영상은 15fps, comma2k19는 20fps**다. Stage 3 모델 입력은 시간(0.1초) 기준으로 맞춰야 두 데이터에 모두 쓸 수 있다

### Stage 3 한국 영상 확인: AI Hub 약한 정답

AI Hub에는 내 차 센서값이 없어 0.1초 정답을 만들 수 없다. 대신 사고유형의 B(=1인칭에서 내 차) 진행정보 글로
"충돌 직전 대체로 좌회전/우회전/직진/정지"라는 영상 단위 기대값을 자동으로 만들어 평가에 쓴다 (사람 라벨링 없음).
틀린 것이 섞여 있어서 50건만 사람이 확인해 오류율을 잰다. 자세한 내용은 [docs/stage3_weak_eval.md](docs/stage3_weak_eval.md).

```bash
python scripts/make_weak_labels.py --extract     # 약한 정답 8,335건 + 점검 목록 50건
python scripts/eval_stage3_weak.py --baseline straight
```

## 5단계: 차량 검출·추적

영상마다 차를 찾고(YOLO) 같은 차끼리 번호를 이어(ByteTrack) `data/cache/aihub/<video_id>/tracks.csv`로 저장한다. GPU와 학습 PC용 설치(`requirements-train.txt`)가 필요하다.

```bash
python scripts/build_tracks.py --limit 3      # 먼저 3개만 시험
python scripts/build_tracks.py                # 전체 300건. 중간에 꺼도 이어서 한다
python scripts/eval_tracks.py --preview 5     # 상대 차를 잘 찾았는지 점검하고, 가장 못한 5건을 영상으로 저장
```

- 점검의 정답은 AI Hub의 사고 차량 상자다. 상대가 `isObjectA`인 영상도 `isObjectB`인 영상도 있어서 상자가 있는 쪽을 상대로 본다. **채점에만 쓰고 모델에는 넣지 않는다**
- 통과 기준: 충돌 직전 1초 동안, 상대 차 상자가 있는 장면의 80% 이상에서 같은 번호로 찾음
- 모델(`--model`)이나 사진 크기(`--imgsz`)를 고를 때는 `train` 영상만 본다 (기본값)
- 이륜차·자전거에 탄 사람은 `tracks.csv`에 `pedestrian`으로 따로 들어 있다. `src.common.tracks.merge_riders()`로 탈것과 합쳐 쓴다
- `outputs/tracks_preview/`에는 AI Hub 화면이 들어 있다. 내 PC에서만 보고 외부에 올리지 않는다

## 실행 뼈대와 평가

영상 → Stage 3 → Stage 2 → 출력 JSON까지 처음부터 끝까지 도는 뼈대가 있다. 지금은 두 Stage 모두 베이스라인이 들어 있고 (Stage 1은 제외라 출력이 `null`),
모델이 준비되면 `src/pipeline.py`의 `PREDICTORS`에 등록한 뒤 `configs/pipeline.yaml`에서 이름만 바꾼다.

```bash
python scripts/run_inference.py --input data/raw/stage2_labeling --out outputs/<실험>/aihub
python scripts/run_inference.py --comma Chunk_1 --split test --out outputs/<실험>/comma

python scripts/eval_stage2.py --pred-dir outputs/<실험>/aihub      # 사람 라벨과 비교 (0.2초·0.5초 이내 비율)
python scripts/eval_stage3.py --pred-dir outputs/<실험>/comma       # comma 센서 정답 (0.1초 구간)
python scripts/eval_stage3_weak.py --pred-dir outputs/<실험>/aihub  # AI Hub 약한 정답 (한국 영상 확인)
```

**넘어야 할 베이스라인** (2026-10-28 기준)

| | 베이스라인 | 점수 |
|---|---|---|
| Stage 2 충돌 시점 | 항상 영상 가운데(75프레임) | 사람 라벨이 모이면 측정 |
| Stage 3 comma test (153조각, 2.5시간) | 항상 정속·직진 | 균형 정답률 종방향 33.3%, 좌우 33.3%, 9조합 11.1% (단순 정답률은 67.8% / 84.7%로 높아 보이니 주의) |
| Stage 3 AI Hub 약한 정답 | 항상 직진 | 좌우 균형 정답률 33.3% |

## 데이터 다룰 때 규칙

AI Hub 약관상 승인 없는 배포·제3자 제공이 금지되어 있고, 해외 서비스(클라우드, AI 도구)로 보내도 되는지는 확인 중이다.
확인 전까지 원본 영상·화면 캡처·프레임·라벨 원문은 **GitHub, 구글 드라이브, 코랩, 유튜브, AI 도구에 올리지 않고**, 공유는 집계 결과와 코드로만 한다.
이 저장소는 전체 공개라 올리면 누구나 볼 수 있다.

## 폴더

```
configs/        경로·학습 설정 (yaml)
src/common/     영상 읽기(video.py), 캐시 형식(cache.py), 경로, 인벤토리
tests/          공통 코드 테스트 (python -m pytest)
src/stage1_rebroadcast/  (이번 범위에서 제외)
src/stage2_timing/
src/stage3_egomotion/
scripts/        한 번 실행하는 작업 (인벤토리, 선별, 캐시 생성)
notebooks/      탐색·실험
data/inventory/ 인벤토리 CSV (git 제외)
data/raw/       선별해 풀어 둔 영상 (git 제외)
data/cache/     전처리 캐시 (git 제외)
data/comma2k19/ comma2k19 zip과 Stage 3 라벨 (git 제외)
docs/           연결 규격, 라벨링 기준표, 시트 양식, 회의록
```
