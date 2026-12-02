# 실행 방법

이 문서는 보고서의 기존 실험을 다시 실행하기 위한 순서이다. 공개용 코드의 CPU 검증과 전체 재학습은 구분한다. 저장소를 준비하는 작업만으로 학습이 시작되지는 않는다.

## 1. 환경

Linux, Python 3.10, CUDA를 지원하는 NVIDIA GPU를 기준으로 한다. 기존 실험 장치는 RTX A6000이었다. 설치·데이터·ImageNet 초기 가중치 준비에는 인터넷이 필요하다. 실제 사용한 패키지 목록은 `provenance/environment.lock.txt`, 재설치용 의존성은 `requirements.txt`에 있다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/setup_project.py
python run.py --check
```

`setup_project.py`는 원본 저장소를 고정 커밋으로 받고 빈 결과 폴더를 만든다. 기존 원본 체크아웃에 수정이 있으면 덮어쓰지 않는다. 데이터는 [data.md](data.md)의 공식 경로와 분할을 따른다.

기본 GPU는 물리 장치 2번이며, GPU가 하나라면 `export IOT_GPU_INDEX=0`을 먼저 지정한다. 명령은 한 번에 하나씩 실행한다. GPU 여유 메모리가 부족하면 중단하며 배치를 자동으로 줄이지 않는다. 메모리 할당 제한과 반복 사이 대기는 다른 연구와 공유하기 위한 장치이며, GPU 사용률을 하드웨어적으로 고정하는 기능은 아니다.

아래 단계는 처음 받은 **새 저장소**에서 수행한다. 이전 서버의 `reports/` 매니페스트를 복사하지 않는다. 경로와 소스 해시가 달라져 검증에 실패할 수 있다. `results/`는 과거 결과의 읽기용 기록이고, 새 실행 결과는 `runs/`와 `reports/`에 따로 생긴다. 과거 자동 큐 파일은 수행 이력으로 보존했으며 공개 재실행은 아래 명령을 사용한다.

## 2. 원본 SuperSimpleNet 재현

범주 하나를 실행하는 명령이다. 정상 전용 학습, seed 42, batch 32, 300 epoch 설정을 사용한다.

```bash
python run.py scripts/run_one.py --dataset mvtec --category carpet --seed 42
```

MVTec 15종 전체는 다음 목록을 순서대로 실행한다.

```bash
MVT="bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper"
for c in $MVT; do
  python run.py scripts/run_one.py --dataset mvtec --category "$c" --seed 42 || exit 1
done
```

VisA는 데이터 준비 후 다음 12종을 실행한다.

```bash
VISA="candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum"
for c in $VISA; do
  python run.py scripts/run_one.py --dataset visa --category "$c" --seed 42 || exit 1
done
```

범주별 산출물은 `runs/icpr2024_seed42/<dataset>/<category>/`의 `config.json`, `complete.json`, `checkpoint/weights.pt`이다. 다음 실험은 이 원본 체크포인트가 있어야 진행된다. SimpleNet의 별도 재현 명령은 제공하지 않는다. 보고서에서는 선행 논문 분석에만 사용했다.

## 3. 분류 Head 축소 및 증류

원본 범주가 완료된 다음 아래 변형을 각각 실행한다. 동일한 원본 손실·배치·학습 횟수를 유지한다.

```bash
python run.py scripts/run_head_ablation.py --dataset mvtec --category carpet --variant head_dw128_v1
python run.py scripts/run_head_ablation.py --dataset mvtec --category carpet --variant head_bottleneck512_v1
python run.py scripts/run_head_ablation.py --dataset mvtec --category carpet --variant head_dw128_kd_v1
```

`head_dw128_v1`은 128채널 depthwise 구조, `head_bottleneck512_v1`은 덜 줄인 512 bottleneck 구조, `head_dw128_kd_v1`은 축소 Head에 분류 지식 증류를 적용한 모델이다. 데이터셋과 범주 인자를 바꿔 반복한다. 보고서에서 후속 두 모델의 비교는 공동 완료 8범주이며 전체 평균으로 해석하지 않는다. 가중치는 `runs/<variant>_seed42/<dataset>/<category>/`에 생성된다.

## 4. 백본 실험에 필요한 512채널 교사 준비

아래 단계는 재질 5종의 원본 재현이 완료된 후 진행한다. 먼저 정상 128장으로 분할 Head를 보정하고, 이어서 정상 192장 조건의 교사를 준비한다. 추론 단계의 메타데이터는 후속 평가에서 재사용한다.

```bash
TEXTURES="carpet grid leather tile wood"
for c in $TEXTURES; do
  python run.py --cpu research/channel_pruning_full_v1/benchmark.py calibrate --category "$c" || exit 1
  python run.py research/channel_pruning_full_v1/benchmark.py infer --category "$c" || exit 1
  python run.py --cpu research/texture_focus_v4/benchmark.py prepare --category "$c" || exit 1
  python run.py --cpu research/texture_focus_v4/benchmark.py calibrate --category "$c" || exit 1
done
```

이 512채널 **분할 Head**는 3절의 512 bottleneck **분류 Head**와 다르다. 경량화 교사는 원본 백본과 보정된 분할 Head를 결합하고, 이미지 점수는 후처리 이상 맵의 최댓값이다.

## 5. 백본 내부 채널 75% 및 두 증류 방법

```bash
for c in $TEXTURES; do
  python run.py research/backbone_kd75_v1/benchmark.py prepare --category "$c" || exit 1
  python run.py research/backbone_kd75_v1/benchmark.py train_ordinary --category "$c" || exit 1
  python run.py research/backbone_kd75_v1/benchmark.py train_response --category "$c" || exit 1
done
for c in $TEXTURES; do
  python run.py research/backbone_kd75_v1/benchmark.py infer --category "$c" || exit 1
  python run.py --cpu research/backbone_kd75_v1/benchmark.py metrics --category "$c" || exit 1
done
python run.py research/backbone_kd75_v1/benchmark.py profile --category carpet
python run.py --cpu research/backbone_kd75_v1/benchmark.py summarize
```

두 방법 모두 100 epoch, epoch당 6회 갱신이다. 정상 32장과 대응 합성 32장의 순서를 공유하며 각 forward의 배치는 32이다. 모든 범주의 두 모델이 완료되어야 시험 추론이 허용된다.

## 6. 복원 항의 2×2 비교

각 방법은 5절의 동일한 반응 차이 모델에서 시작해 40 epoch 추가 학습한다. `ordinary_continue`도 같은 출발점을 사용한다.

```bash
for c in $TEXTURES; do
  for m in ordinary_continue response_continue detach_reference peak_anchor detach_peak; do
    python run.py research/backbone_stable75_v2/benchmark.py "train_$m" --category "$c" || exit 1
  done
done
for c in $TEXTURES; do
  python run.py research/backbone_stable75_v2/benchmark.py infer --category "$c" || exit 1
  python run.py --cpu research/backbone_stable75_v2/benchmark.py metrics --category "$c" || exit 1
done
python run.py research/backbone_stable75_v2/benchmark.py profile --category carpet
python run.py --cpu research/backbone_stable75_v2/benchmark.py summarize
```

`detach_reference`는 반응 차이 항의 학생 정상 기준만 고정한다. `peak_anchor`는 강한 이상 반응을 맞추고, `detach_peak`는 둘을 함께 쓴다. 학습 후 추론에는 교사나 추가 손실이 필요하지 않다.

## 7. 네 가지 채널 선택 비교

MVTec은 4·5절의 교사와 준비 파일이 필요하다. 네 모델의 복원 학습은 모두 일반 증류로 통일한다.

```bash
for c in $TEXTURES; do
  python run.py research/channel_selection75_v3/benchmark.py prepare --category "$c" || exit 1
  for m in magnitude taylor defect defect_nuisance; do
    python run.py research/channel_selection75_v3/benchmark.py "train_$m" --category "$c" || exit 1
  done
done
for c in $TEXTURES; do
  python run.py research/channel_selection75_v3/benchmark.py infer --category "$c" || exit 1
  python run.py --cpu research/channel_selection75_v3/benchmark.py metrics --category "$c" || exit 1
done
python run.py research/channel_selection75_v3/benchmark.py profile --category carpet
python run.py --cpu research/channel_selection75_v3/benchmark.py summarize
```

VisA는 원본 12범주의 체크포인트와 정상 128장으로 보정한 Head를 사용한다. 준비와 학습을 모두 마친 다음 평가한다.

```bash
for c in $VISA; do
  python run.py --cpu research/channel_pruning_full_v1/benchmark.py calibrate --dataset visa --category "$c" || exit 1
  python run.py research/channel_pruning_full_v1/benchmark.py infer --dataset visa --category "$c" || exit 1
  python run.py research/channel_selection75_visa_v1/benchmark.py calibrate --category "$c" || exit 1
  python run.py research/channel_selection75_visa_v1/benchmark.py prepare --category "$c" || exit 1
  for m in magnitude taylor defect defect_nuisance; do
    python run.py research/channel_selection75_visa_v1/benchmark.py "train_$m" --category "$c" || exit 1
  done
done
for c in $VISA; do
  python run.py research/channel_selection75_visa_v1/benchmark.py infer --category "$c" || exit 1
  python run.py --cpu research/channel_selection75_visa_v1/benchmark.py metrics --category "$c" || exit 1
done
python run.py research/channel_selection75_visa_v1/benchmark.py profile --category pcb1
python run.py --cpu research/channel_selection75_visa_v1/benchmark.py summarize
```

단계별 `complete.json`은 완료 증거이고 `last.pt`는 학습 재개용이다. 부분 수집 파일이나 소스 해시 충돌이 발생하면 원인을 확인한 뒤 별도 새 폴더에서 실행한다. 완료 여부를 수동으로 위조하거나 시험 결과를 보고 체크포인트를 골라서는 같은 비교가 되지 않는다.

## 8. 검증과 결과 해석

다음 검증은 GPU 학습 없이 물리적 가지치기의 형태, 동일 배치에서 분리 계산한 기울기, 보고서 표 대응을 확인한다.

```bash
python run.py --cpu research/backbone_kd75_v1/tests.py
python run.py --cpu research/backbone_stable75_v2/tests.py
python tools/check_report_alignment.py
```

AP-loc·I-AUROC는 높을수록, 배경 픽셀 FPR95는 낮을수록 좋다. FPR95는 제품 단위 오탐률이 아니다. 속도는 같은 GPU·정밀도·입력·배치에서 비교하며 공유 GPU의 다른 작업에 따라 달라진다. 파라미터·MAC·할당 메모리와 함께 해석한다. 원래 보고된 수치는 [report-results.md](report-results.md)에 그대로 보존했다.
