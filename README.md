# SuperSimpleNet 재현과 경량화 실험

사물인터넷 Project 2 — 오후반 6팀 GS24

제품 사진에서 **불량 여부와 결함 의심 위치를 찾는 모델을 줄이고, 검사 성능·속도·메모리의 변화를 비교**한 프로젝트이다. SimpleNet은 선행 방법으로 분석하고, SuperSimpleNet은 공개 구현으로 재현한 뒤 Head 및 백본 경량화 실험을 수행했다. 이 저장소는 수업 보고서의 구동·확장 포트폴리오이다.

## 먼저 볼 문서

- [보고서와 코드 대응표](docs/report-map.md): 보고서의 설명이 어느 코드와 결과에 해당하는지
- [실행 방법](docs/reproduce.md): 환경, 데이터 준비, 단계별 명령어
- [보고서와 동일한 결과표](docs/report-results.md): 범위와 숫자를 보고서에 맞춘 표
- [수행 내역과 한계](docs/experiments.md): 직접 변경한 부분, 비교 기준, 실패한 시도
- [데이터셋 범위](docs/data.md): 전체 재현과 재질 5종 실험의 구분

## 선정 논문과 원본 구현

| 구분 | 논문 | 역할 |
| --- | --- | --- |
| 선행 방법 분석 | [SimpleNet, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_SimpleNet_A_Simple_Network_for_Image_Anomaly_Detection_and_Localization_CVPR_2023_paper.html) | 정상 특징과 합성 이상을 구분하는 출발점. 별도 재현 결과는 제시하지 않음 |
| 재현·확장 대상 | [SuperSimpleNet, ICPR 2024](https://arxiv.org/abs/2408.03143) | 원본 재현, Head 축소, 백본 가지치기 및 증류 |

원본 저장소: **https://github.com/blaz-r/SuperSimpleNet**  
고정 커밋: `61e41b96fb7b80166fd58bb394bbf4d80eedff01`

원본 코드는 `tools/setup_project.py`가 고정 커밋으로 준비한다. 직접 만든 실험 코드는 `scripts/`와 `research/`에 있으며, 원본 코드와 구분했다. 원본의 MIT 라이선스는 [LICENSE.upstream](LICENSE.upstream)에 보존했다.

## 모델이 하는 일

```mermaid
flowchart LR
 A[제품 이미지] --> B[백본: 특징 추출]
 B --> C[특징 가공]
 C --> D[분할 Head]
 D --> E[결함 의심 위치: 이상 맵]
 C --> F[분류 Head]
 D --> F
 F --> G[제품 전체의 이상 점수]
```

위 흐름은 원본 SuperSimpleNet이다. 백본 경량화 비교의 교사와 학생은 동일한 512채널 분할 Head와 후처리된 맵의 최댓값을 사용한다. 따라서 원본 대비 전체 변화와 교사 대비 백본만의 변화를 구분한다. 이상 점수는 보정된 불량 확률이 아니다.

## 실험 범위 — 보고서와 동일

| 실험 | 범위 | 조건 |
| --- | --- | --- |
| 원본 및 초기 Head 축소 | MVTec AD 15범주, VisA 12범주 | 정상 전용 학습, seed 42, batch 32, 300 epoch |
| Head 후속 탐색 | 비교 모델이 공동 완료한 8범주 | 부분 결과이며 전체 데이터셋 평균이 아님 |
| 백본 75% 유지와 복원 항 비교 | MVTec AD 재질 5종 | carpet, grid, leather, tile, wood |
| 네 가지 채널 선택 | MVTec 재질 5종, VisA 12범주 | 동일 채널 유지율과 일반 증류 학습량 |

GPU는 **RTX A6000**이다. 후속 GPU 작업은 2번 장치를 공유하며 학습 배치 32를 유지했다. 데이터셋 전체를 수행했다고 주장하는 실험과 일부 재질을 집중 분석한 실험을 구분한다.

## 대표 결과

복원 항 비교는 MVTec 재질 5종 평균이다. 불량 판별과 위치 추정은 높을수록, FPR95는 낮을수록 좋다.

| 모델 | I-AUROC | AP-loc | FPR95 (%) |
| --- | ---: | ---: | ---: |
| 원본 | 99.48 | 38.62 | 10.89 |
| 백본 축소 전 교사 | 99.50 | 39.75 | 10.12 |
| 일반 증류 계속 학습 | 99.12 | 41.59 | 10.18 |
| 반응 차이 증류 계속 학습 | 99.02 | 41.06 | 10.05 |
| 정상 기준 고정 + 강한 반응 보존 | 99.07 | 41.08 | 9.81 |

| 모델 | 파라미터 (M) | GMAC/이미지 | 처리 시간 (ms/32장) | 최대 할당 메모리 (GiB) |
| --- | ---: | ---: | ---: | ---: |
| 원본 | 33.72 | 48.25 | 149.36 | 4.744 |
| 백본 축소 전 교사 | 25.65 | 15.22 | 83.64 | 1.723 |
| 백본 75% + 복원 학습 | 16.43 | 10.87 | 74.46 | 1.689 |

계산 비용은 RTX A6000, FP32, TF32 비활성화, batch 32의 **모델 forward** 측정이다. 파일 읽기·전송·공유를 위한 대기 시간은 제외한다. 실제 엣지 장치의 지연 시간이나 생산 라인 처리량을 검증한 결과는 아니다.

**해석:** 계산 비용은 줄었지만 모든 성능이 향상된 것은 아니다. 두 복원 항은 반응 차이 증류 계속 학습 대비 평균 FPR95를 낮췄지만, 일반 증류의 AP-loc을 넘지는 못했다. wood의 불량 판별 저하도 남았다. 채널 선택에서 제안한 결함 보존 기준은 가중치·Taylor 기준보다 우수하지 않았다. 전체 결과와 제한은 [보고서 결과표](docs/report-results.md)와 [수행 내역](docs/experiments.md)을 함께 본다.

## 설치와 실행

Linux, Python 3.10과 NVIDIA GPU 환경을 기준으로 한다. 데이터셋과 가중치는 이 저장소에 포함하지 않는다.

```bash
git clone https://github.com/xorhks1/IoT_KCI.git
cd IoT_KCI
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/setup_project.py
python run.py --check
```

데이터를 준비한 다음 범주 하나의 원본 재현을 실행하는 예시:

```bash
python run.py scripts/run_one.py --dataset mvtec --category carpet --seed 42
```

기본 GPU는 2번이다. 1개 GPU 환경은 `IOT_GPU_INDEX=0`을 지정한다. 이 명령은 실제 학습을 시작하므로, 단계와 선행 산출물은 [실행 방법](docs/reproduce.md)을 먼저 확인한다.

## 결과와 변경 이력

- `results/`: 기존 실험 기록에서 가져온 결과 JSON. 재실행 결과와 혼동하지 않도록 읽기용으로 분리했다.
- `reports/`, `runs/`: 직접 재실행할 때 생성되는 로그와 체크포인트. Git 추적 제외.
- `provenance/source_manifest.json`: 서버 실험 코드와 공개용 코드의 SHA-256 및 변경 사유.
- 공개용 정리는 절대 경로와 GPU 관찰 번호를 환경변수로 연결하고 실행 진입점을 추가한 것이다. 모델·손실·학습 조건은 바꾸지 않았으며, 이미 보고한 성능을 새 학습 결과인 것처럼 바꾸지 않았다.
- [공개용 코드 검증 범위](docs/validation.md): 문법·표 대응 검사와 전체 재학습을 구분했다.

산업용 IoT 연결은 향후 적용 방향이다. 카메라·통신·공정 제어를 연결한 현장 실증, 양자화, 실제 엣지 전력 측정은 수행하지 않았다.
