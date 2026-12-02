# 보고서와 코드 대응표

기준 문서: 2026-12-02 작성한 13쪽 축약본. README의 벤치마크·숫자·해석은 이 보고서를 따른다.

| 보고서 내용 | 공개 코드·기록 | 구분 |
| --- | --- | --- |
| 1. 프로젝트 개요 / IoT 연결 / 1.2 확장 가능성 | README, docs/experiments.md | 모델 실험과 향후 현장 연결을 구분 |
| 2. SimpleNet의 문제·방법·손실·한계 | 원논문 링크 | 논문 분석. 별도 구현 결과 없음 |
| 3. SuperSimpleNet의 문제·방법·손실·학습 | upstream/SuperSimpleNet (setup 후 생성) | 저자 원본 구현 |
| 4. 경량화 문제 정의 | scripts/audit_model_cost.py, results/architecture.json | 직접 비용 분석 |
| 5. 원본 재현 | scripts/run_one.py, scripts/resource_sharing.py | 원본을 수정하지 않는 실행 래퍼 |
| 분류 Head 축소와 후속 탐색 | scripts/head_variants.py, scripts/head_distillation.py, scripts/run_head_ablation.py | 직접 구현 |
| 정상 출력 복원 기준 | research/channel_pruning_full_v1/, research/texture_focus_v4/ | 512채널 교사 준비 |
| 백본 내부 채널 75% 유지 | research/backbone_kd75_v1/model_kd.py | 구조적 가지치기 |
| 일반 증류 / 반응 차이 증류 | research/backbone_kd75_v1/ | 동일 구조와 학습량 비교 |
| 정상 기준 고정 / 강한 반응 보존 | research/backbone_stable75_v2/loss_v2.py | 두 항의 2×2 ablation |
| 네 가지 채널 선택 | research/channel_selection75_v3/, research/channel_selection75_visa_v1/ | 별도 실험, 복원 항 비교와 혼합 금지 |
| 6. 결과 | results/, docs/report-results.md | 보고서 표와 같은 값 |
| 7. 한계 | docs/experiments.md | 단일 시드, 탐색적 평가, 미회복 성능 명시 |

본문 보고서, 학번과 비공개 서버 정보는 공개 저장소에 넣지 않는다. 팀원별 역할은 제출 보고서의 기재 내용으로 확인한다.
