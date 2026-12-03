# 실험별 코드 안내

보고서의 흐름에 따라 설명 문서, 구현 파일, 결과 기록을 연결했다.

| 보고서 내용 | 코드·기록 | 설명 |
| --- | --- | --- |
| 01 프로젝트 개요 | [README](../README.md) | 경량화 목표와 산업 검사 활용 가능성 |
| 02–04 SimpleNet의 한계와 SuperSimpleNet의 개선 | [연구 흐름](experiments.md), [원본 구현](https://github.com/blaz-r/SuperSimpleNet) | 선행 방법 분석과 재현 대상의 구조 |
| 05 원본 재현 | [run_one.py](../scripts/run_one.py), [재현 결과](../results/reproduction.json) | MVTec AD 15범주, VisA 12범주 |
| 05 분류 Head 축소 | [head_variants.py](../scripts/head_variants.py), [head_distillation.py](../scripts/head_distillation.py), [실행 코드](../scripts/run_head_ablation.py) | Head 구조 변경과 분류 증류 |
| 06 백본 축소 전 교사 준비 | [Head 복원](../research/channel_pruning_full_v1/), [재질 실험 준비](../research/texture_focus_v4/) | 정상 출력 복원으로 512채널 분할 Head 준비 |
| 06 백본 축소와 증류 | [model_kd.py](../research/backbone_kd75_v1/model_kd.py), [학습·평가](../research/backbone_kd75_v1/benchmark.py) | 내부 채널 75% 유지, 일반 증류와 반응 차이 증류 |
| 07 학습 방법과 성능 복원 | [loss_v2.py](../research/backbone_stable75_v2/loss_v2.py), [복원 결과](../results/backbone_recovery.json) | 정상 반응 기준 고정과 강한 이상 반응 보존 |
| 08 계산 비용 비교 | [비용 분석](../scripts/audit_model_cost.py), [측정 결과](../results/backbone_recovery.json) | 파라미터·연산량·처리 시간·메모리 |
| 09 경량화 후 성능 손실 사례 | [wood 결과](report-results.md#경량화-후-성능-손실-사례) | 나무 표면에서 남은 성능 손실 |
| 10–11 벤치마크와 평가지표 | [데이터셋 안내](data.md), [평가지표](report-results.md#평가지표) | 정상 학습 사진, 불량 시험 사진과 위치 마스크 |
| 12 결과와 한계 | [결과](report-results.md), [남은 한계](experiments.md#6-결과와-남은-한계) | 계산 비용 감소와 성능 변화 |

설치와 단계별 명령어는 [실행 방법](reproduce.md)에 정리했다.

