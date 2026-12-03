# 채널 선택 실험 기록

Head·백본 축소 및 복원 학습 외에 수행했던 별도 탐색 기록이다. 현재 주요 결과 문서는 복원 학습까지의 실험을 설명한다.

## 저장된 결과

MVTec AD 재질 5종과 VisA 12범주에서 채널 선택 기준을 비교했다. 네 모델의 복원 학습은 일반 증류로 통일했다. 결함 반응을 사용한 선택 방법은 기존 기준보다 평균 성능이 낮았다.

| 채널 선택 기준 | MVTec 판별 ↑ | MVTec 위치 ↑ | MVTec 오탐 ↓ | VisA 판별 ↑ | VisA 위치 ↑ | VisA 오탐 ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| 가중치 크기 | 99.16 | 39.24 | 10.83 | 91.83 | 32.03 | 8.80 |
| 기울기(Taylor) | 99.22 | 38.87 | 10.71 | 92.32 | 33.58 | 8.54 |
| 결함 반응 | 98.82 | 37.73 | 17.18 | 89.51 | 29.24 | 10.87 |
| 결함 + 밝기 반응 | 98.62 | 38.15 | 17.17 | 89.74 | 29.18 | 11.05 |

원본 기록: [MVTec](../../results/channel_selection_mvtec.json), [VisA](../../results/channel_selection_visa.json).

## 실행 명령

MVTec은 [실행 방법](../reproduce.md)의 4·5절에 있는 교사와 준비 파일이 필요하다. 네 모델의 복원 학습은 모두 일반 증류로 통일한다.

```bash
TEXTURES="carpet grid leather tile wood"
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
VISA="candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum"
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

`complete.json`은 완료 기록이며 `last.pt`는 학습 재개용이다. 기존 결과를 덮어쓰지 않도록 새 실행 폴더에서 진행한다.
