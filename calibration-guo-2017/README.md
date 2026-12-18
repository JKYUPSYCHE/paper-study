# 분류 모델의 예측 확률 보정

분류 모델의 miscalibration을 확인해보고, Temperature Scaling을 CNN과 XGBoost에 적용하여 보정해보았다.

- [논문 원문 — On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)
- [실험 Notebook](./notebook.ipynb)

## 실험 방법

- Dataset: Fashion-MNIST (Train 48,000 / Validation 12,000 / Test 10,000)
- CNN: PyTorch로 분류 모델을 학습하고 Temperature Scaling 직접 구현
- XGBoost: `CalibratedClassifierCV(method='temperature')`를 이용한 확률 보정
- Validation Set의 NLL을 최소화하여 Temperature를 결정하고, Test Set에서 Accuracy, NLL, ECE, MCE 비교 (10 Bins)

## 실험 결과

| Model | Calibration | Accuracy | NLL | ECE | MCE |
| --- | --- | ---: | ---: | ---: | ---: |
| CNN | Before | 91.98% | 0.3000 | 0.0398 | 0.2974 |
| CNN | After | 91.98% | 0.2345 | 0.0036 | 0.2752 |
| XGBoost | Before | 86.88% | 0.3600 | 0.0222 | 0.0561 |
| XGBoost | After | 86.88% | 0.3533 | 0.0130 | 0.0650 |

| Model | Before Temperature Scaling | After Temperature Scaling |
| --- | --- | --- |
| CNN | ![CNN Before](./figures/before.png) | ![CNN After](./figures/after.png) |
| XGBoost | ![XGBoost Before](./figures/before_xgb.png) | ![XGBoost After](./figures/after_xgb.png) |

## 결론

- CNN의 학습 Epoch를 10에서 20으로 늘렸을 때 Validation Accuracy는 증가했지만 NLL과 ECE는 악화되었다.
- Temperature Scaling을 적용한 결과 두 모델의 Accuracy는 유지되었으며, ECE는 CNN에서 91.00%, XGBoost에서 41.70% 감소하였다.
- XGBoost의 MCE는 증가하였다. 단일 Temperature로 모든 Calibration 지표를 개선할 수 있는 것은 아니다.

본 실험은 Fashion-MNIST를 활용한 방법론 실습이다. 단일 데이터셋과 모델 설정을 사용했으며, 탐색 과정에서 Test Set의 결과를 확인한 이력이 있다.

## 실행 환경

```bash
pip install -r requirements.txt
```

notebook을 위에서부터 실행하면 Fashion-MNIST 데이터가 자동으로 다운로드된다. 부록의 추가 라이브러리 실습에는 `torch-uncertainty`, `torchmetrics`가 필요하다.
