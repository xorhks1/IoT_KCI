# 데이터셋과 학습·평가 구성

## 정상 사진으로 학습하는 이유

산업 검사에서는 실제 불량 사진을 충분히 모으기 어렵다. 이 프로젝트는 정상 사진으로 학습하는 설정을 사용했다. 학습 중에는 정상 특징이나 사진을 변형해 합성 이상을 만든다.

**불량 사진은 시험 데이터에 포함된다.** 학습에 사용하지 않은 정상·불량 사진을 넣어 모델이 불량을 찾아내는지 확인한다. 결함 위치 마스크는 시험 사진에서 실제 결함이 있는 곳을 표시한 정답이며, 예측한 이상 맵을 평가하는 데 사용한다.

```mermaid
flowchart LR
 A[정상 학습 사진] --> B[정상과 합성 이상으로 학습]
 B --> C[학습된 모델]
 D[정상·불량 시험 사진] --> C
 C --> E[이상 점수와 이상 맵]
 E --> F[정답 라벨·위치 마스크로 평가]
```

## MVTec AD

[공식 데이터셋 안내](https://www.mvtec.com/company/research/datasets/mvtec-ad)

총 5,354장의 사진과 15범주로 구성된다. bottle·screw 등 물체 10종과 carpet·grid·leather·tile·wood 등 재질 5종이 포함된다. 학습 집합은 정상 사진이며 시험 집합에는 정상과 여러 형태의 결함 사진이 있다.

원본 재현과 초기 Head 비교에는 15범주 전체를 사용했다. Head 후속 탐색은 공통 평가한 8범주, 백본과 복원 학습은 재질 5종을 대상으로 했다. wood는 나무 표면의 정상 무늬와 결함을 분석하는 범주이다.

공식 페이지에서 이용 조건을 확인하고 다운로드한 뒤 다음 구조로 배치한다.

```text
datasets/mvtec/
  carpet/
    train/good/*.png
    test/good/*.png
    test/<defect>/*.png
    ground_truth/<defect>/*_mask.png
  grid/
  leather/
  tile/
  wood/
  ...  # 전체 재현 시 나머지 10범주
```

원본 재현에는 범주별 정상 학습 집합을 사용한다. 백본 학생의 복원 학습에는 범주별 정상 192장과 이를 변형한 합성 입력을 사용한다. 데이터 원본은 이 저장소에 포함하지 않는다.

## VisA

[저자 데이터셋 안내](https://github.com/amazon-science/spot-diff)

PCB·capsules·cashew 등 12범주, 총 10,821장의 사진으로 구성된다. 정상 9,621장과 불량 1,200장이 포함된다. 부품이 여러 개 배치되거나 배경이 복잡한 장면에서 이상 여부와 결함 위치를 평가할 수 있다.

원본 재현과 초기 Head 비교에는 12범주 전체를 사용했다. 공식 1cls 분할을 적용해 정상 학습 사진과 시험 사진을 준비한다.

원본 파일을 `datasets/visa`에 두고 저자 코드의 준비 스크립트를 실행하면 `datasets/visa/visa_pytorch/<category>` 구조가 생성된다.

```bash
python upstream/SuperSimpleNet/datamodules/setup/prepare_visa.py datasets/visa
```

다운로드가 제공처 변경으로 실패하면 공식 안내에서 파일을 받아 같은 분할을 적용한다. 데이터와 마스크를 임의로 다시 나누지 않는다.
