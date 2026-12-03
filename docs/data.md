# 데이터 준비와 실험 범위

## MVTec AD

공식 안내: https://www.mvtec.com/company/research/datasets/mvtec-ad

원본 재현과 초기 Head 비교에는 15범주 전체를 사용했다. 백본 복원 실험은 carpet·grid·leather·tile·wood 5개 재질을 대상으로, 표면 무늬에서 결함 위치와 배경 오탐이 어떻게 달라지는지 분석했다.

공식 페이지에서 이용 조건을 확인하고 다운로드한 뒤 다음 구조로 배치한다. 이 저장소는 데이터 원본을 재배포하지 않는다.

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

원본 범주별 정상 학습 데이터를 사용한다. 테스트는 정상·불량 사진과 위치 마스크를 포함한다. 백본 학생 복원에는 범주별 정상 192장, 운영 임계값 확인에는 별도 정상 32장을 사용한다.

## VisA

저자 데이터 안내: https://github.com/amazon-science/spot-diff

12범주의 공식 1cls 분할을 사용한다. 원본 파일을 `datasets/visa`에 두고 저자 저장소의 `datamodules/setup/prepare_visa.py`로 준비하면 `datasets/visa/visa_pytorch/<category>` 구조가 생성된다. 임의로 정상·불량 파일을 다시 나누지 않는다.

```bash
python upstream/SuperSimpleNet/datamodules/setup/prepare_visa.py datasets/visa
```

다운로드가 제공처 변경으로 실패하면 공식 안내의 현재 파일을 받아 같은 공식 분할을 적용한다. 전체 이미지가 저장소에 포함되어 있지 않다.

