# SuperSimpleNet 재현과 경량화 실험

사물인터넷 Project 2 — 오후반 6팀 GS24

제품 사진에서 **불량 여부와 결함 위치를 찾는 모델을 경량화하고, 검사 성능·속도·메모리 사용량을 비교**한 프로젝트이다. SimpleNet의 접근 방식을 분석한 후 SuperSimpleNet의 공개 구현을 재현하고, Head 축소와 백본 가지치기·지식 증류를 실험했다.

## 먼저 볼 문서

- [실험별 코드 안내](docs/report-map.md): 주요 실험의 구현 파일과 결과 위치
- [실행 방법](docs/reproduce.md): 환경, 데이터 준비, 단계별 명령어
- [실험 결과](docs/report-results.md): 원본 재현과 경량화 모델의 성능·계산 비용
- [수행 내역과 한계](docs/experiments.md): 직접 변경한 부분, 비교 기준, 실패한 시도
- [데이터셋 안내](docs/data.md): 데이터 구성, 다운로드 경로, 실험에 사용한 범주

## 선정 논문과 원본 구현

| 용도 | 논문 | 역할 |
| --- | --- | --- |
| 선행 방법 분석 | [SimpleNet, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_SimpleNet_A_Simple_Network_for_Image_Anomaly_Detection_and_Localization_CVPR_2023_paper.html) | 정상 특징과 합성 이상을 이용한 학습 원리 분석 |
| 재현·확장 대상 | [SuperSimpleNet, ICPR 2024](https://arxiv.org/abs/2408.03143) | 원본 재현, Head 축소, 백본 가지치기 및 증류 |

원본 저장소: **https://github.com/blaz-r/SuperSimpleNet**  
고정 커밋: `61e41b96fb7b80166fd58bb394bbf4d80eedff01`

`tools/setup_project.py`로 원본 코드를 준비할 수 있다. 추가 실험 코드는 `scripts/`와 `research/`에 있으며, 원본의 MIT 라이선스는 [LICENSE.upstream](LICENSE.upstream)에서 확인할 수 있다.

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

위 그림은 원본 SuperSimpleNet의 흐름이다. 백본 경량화 실험에서는 교사와 학생에 동일한 512채널 분할 Head를 사용하고, 후처리된 이상 맵의 최댓값으로 이미지 전체의 이상 점수를 계산한다. 교사와 학생을 비교하면 백본 축소의 영향을 확인할 수 있다. 이상 점수는 결함 의심 정도를 나타내며, 보정된 불량 확률은 아니다.

## 실험 구성

| 실험 | 범위 | 조건 |
| --- | --- | --- |
| 원본 및 초기 Head 축소 | MVTec AD 15범주, VisA 12범주 | 정상 전용 학습, seed 42, batch 32, 300 epoch |
| Head 후속 탐색 | 비교 모델이 공동 완료한 8범주 | 해당 8범주의 평균 성능 비교 |
| 백본 75% 유지와 복원 항 비교 | MVTec AD 재질 5종 | carpet, grid, leather, tile, wood |
| 네 가지 채널 선택 | MVTec 재질 5종, VisA 12범주 | 동일 채널 유지율과 일반 증류 학습량 |

## 실험 환경

| 항목 | 설정 |
| --- | --- |
| 운영체제 / 언어 | Linux / Python 3.10 |
| GPU | RTX A6000 |
| 프레임워크 | PyTorch 2.1.0, CUDA 11.8 |
| 입력 크기 | 256 × 256 |
| 배치 크기 | 32 |
| 계산 비용 측정 | FP32, TF32 비활성화 |

처리 시간은 32장의 이미지를 대상으로 한 **모델 forward** 시간이다. 이미지 읽기·전송·프로세스 대기 시간은 제외했다. 측정값은 시스템 부하에 따라 달라질 수 있으며, 엣지 장치에서의 지연 시간은 측정하지 않았다. 재실행에 필요한 설정은 [실행 방법](docs/reproduce.md#1-환경)을 참고한다.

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

**결과 해석:** 경량화 모델은 계산 비용을 줄이면서 원본보다 높은 평균 AP-loc을 보였다. 다만 I-AUROC는 낮아졌고, wood의 불량 판별 성능 저하도 남았다. 두 복원 항을 함께 적용하면 반응 차이 증류 계속 학습보다 FPR95가 낮아졌지만, 일반 증류의 AP-loc을 넘지는 못했다. 별도로 수행한 채널 선택 실험에서는 제안한 결함 보존 기준이 가중치·Taylor 기준보다 낮은 성능을 보였다. 자세한 비교는 [실험 결과](docs/report-results.md)와 [수행 내역](docs/experiments.md)에서 확인할 수 있다.

## 설치와 실행

환경 설정 후 아래 순서로 설치한다. 데이터셋과 가중치는 별도로 준비한다.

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

전체 실험의 실행 순서와 필요한 선행 파일은 [실행 방법](docs/reproduce.md)에 정리했다.

## 저장소 구성

- `results/`: 완료한 실험의 결과 JSON.
- `reports/`, `runs/`: 직접 재실행할 때 생성되는 로그와 체크포인트. Git 추적 제외.
- `provenance/source_manifest.json`: 실험 코드의 해시와 공개용 경로 수정 내역.
- [검증 기록](docs/validation.md): 공개 코드의 검사 항목과 확인 결과.

향후 카메라 입력과 결과 전송을 연결해 불량 의심 제품 알림과 검사 이력 관리에 활용할 수 있다. 현재 수행 범위는 영상 분석 모델의 재현과 경량화 실험이다.
