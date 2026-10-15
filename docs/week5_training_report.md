# GROUND 오픈랩 5주차: LSTM 보완 학습

## 1. 실험 목적

4주차 전체 센서 LSTM의 구조와 수학적 의미를 명확히 정리하고, 동일한 가상 원본 데이터와 시나리오 분할을 유지한 상태에서 모델 크기와 학습 설정을 보완 학습하였다.

이 실험은 기업 제공 센서 범위와 측정 주기를 참고해 만든 **가상 생성 규칙**에서의 `lightning_state` 전환 예측이다. 실제 낙뢰 예측 성능으로 해석할 수 없다.

## 2. 수학적 모델

시점 `t`의 입력은 최근 60초 동안 계산한 80개 특징이다.

```text
X_t = [x_(t-59), ..., x_t] ∈ R^(60×80)
```

정답은 현재 상태가 L일 때 다음 10초 안에 처음으로 H 전환이 발생하는지로 정의한다.

```text
y_t = 1  if an L→H transition occurs within the next 10 seconds
y_t = 0  otherwise
```

LSTM의 각 시점 계산은 다음과 같다.

```text
f_t = sigmoid(W_f [x_t, h_(t-1)] + b_f)
i_t = sigmoid(W_i [x_t, h_(t-1)] + b_i)
g_t = tanh(W_g [x_t, h_(t-1)] + b_g)
c_t = f_t ⊙ c_(t-1) + i_t ⊙ g_t
o_t = sigmoid(W_o [x_t, h_(t-1)] + b_o)
h_t = o_t ⊙ tanh(c_t)
```

마지막 은닉 상태에서 다음 10초 내 전환 점수를 계산한다.

```text
z_t = w^T h_t + b
p_t = sigmoid(z_t)
alarm_t = 1[p_t ≥ threshold]
```

양성 Window가 약 5.4%로 적기 때문에 학습에는 양성 가중치를 적용한 Binary Cross Entropy를 사용한다.

```text
L = -w_pos·y·log(p) - (1-y)·log(1-p)
w_pos = number_of_negative_train_windows / number_of_positive_train_windows
```

## 3. 실험 설계

- 원본 데이터: 4주차 `synthetic_all_sensors_raw.csv` 고정
- 입력: 과거 60초 × 80개 특징
- 후보 비교: 은닉 크기 16/24/32, 1층/2층 LSTM, 2층 모델의 dropout 0.2
- 임계값 후보: 0.05부터 0.95까지 0.05 간격
- 조기 종료: Validation 가중 BCE 기준
- 모델 선택: Validation PR-AUC, F1, Recall 순서
- Test 및 Hard test 결과는 모델 선택에 사용하지 않고 선택 후 보고에만 사용

Validation 기준으로 선택된 후보는 다음과 같다.

```text
hidden_size     16
num_layers       1
learning_rate    0.0005
batch_size      64
max_epochs      50
patience         8
threshold        0.65
```

## 4. 일반 Test 결과

| 지표 | 4주차 전체 센서 LSTM | 5주차 선택 모델 | 변화 |
|---|---:|---:|---:|
| Precision | 0.724 | 0.628 | -0.096 |
| Recall | 0.525 | 0.675 | +0.150 |
| F1 | 0.609 | 0.651 | +0.042 |
| PR-AUC | 0.613 | 0.551 | -0.062 |
| TN | 694 | 686 | -8 |
| FP | 8 | 16 | +8 |
| FN | 19 | 13 | -6 |
| TP | 21 | 27 | +6 |

5주차 선택 모델은 실제 양성 Window 40개 중 27개를 탐지했다. 기존보다 6개를 더 탐지하여 Recall과 F1은 상승했지만, 오경보 Window가 8개 증가했고 Precision과 PR-AUC는 하락했다. 따라서 모든 관점에서 우수한 모델이 아니라 **미탐 감소를 우선한 운용점**으로 해석한다.

## 5. 시나리오별 해석

| Test 시나리오 | 4주차 TP/FN | 5주차 TP/FN | 5주차 FP |
|---|---:|---:|---:|
| 대지전위 상승 후 H | 6/4 | 10/0 | 5 |
| 누설전류 상승 후 H | 10/0 | 10/0 | 4 |
| 여러 센서 변화 후 H | 5/5 | 7/3 | 7 |
| 전조 없이 갑자기 H | 0/10 | 0/10 | 0 |

5주차 모델의 FP 16개는 H가 전혀 발생하지 않는 Test 시나리오가 아니라, 실제 H가 발생하는 세 시나리오의 10초 정답 구간 밖에서 발생했다. 일부는 사건보다 일찍 반응한 Window일 수 있으므로 향후에는 Window 단위 FP와 사건 단위 오경보를 분리해 측정해야 한다.

전조가 없는 H 전환은 입력 센서에 구분 가능한 선행 정보가 없으므로 두 모델 모두 탐지하지 못했다. 이 유형을 개선하려면 모델 크기만 변경하기보다 추가 센서, 다른 정답 정의 또는 사건 자체에 대한 별도 처리 정책이 필요하다.

## 6. 결론 및 다음 실험

5주차 보완 학습으로 Recall은 52.5%에서 67.5%, F1은 0.609에서 0.651로 상승했다. 다만 Precision과 PR-AUC가 하락했으므로 기존 모델을 무조건 대체하기보다 운영 목적에 따라 선택해야 한다.

- 미탐 비용이 큰 경우: 5주차 모델과 threshold 0.65 검토
- 오경보 비용이 큰 경우: 4주차 모델 또는 더 높은 threshold 검토
- 다음 단계: 사건 단위 평가, 임계값별 경보 건수 비교, 여러 seed 또는 교차검증을 통한 모델 선택 안정성 확인

## 7. 산출물

- 재현 스크립트: `experiments/run_week5_sweep.py`
- 전체 요약: `artifacts_week5/week5_training_summary.json`
- 선택 모델: `artifacts_week5/best_all_sensor_lstm.pt`
- 선택 모델 스케일러: `artifacts_week5/best_all_sensor_scaler.joblib`
- 선택 설정: `artifacts_week5/best_resolved_config.json`
- 선택 모델 손실 그래프: `artifacts_week5/best_all_sensor_loss_curve.png`
