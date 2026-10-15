# GROUND-LSTM 가상 시계열 프로토타입

대지전위 a·b의 **최근 완료된 60초**를 보고 **다음 10초 안에 실험 기준값을 하나라도 초과하는지** 분류하는 오프라인 LSTM 프로토타입이다. 실제 낙뢰 발생을 예측하는 시스템이 아니며 장치 제어와 연결하지 않는다. 출력 점수와 가상 데이터 평가 정확도는 실제 낙뢰 확률 또는 현장 성능으로 해석할 수 없다.

## 제공 정보와 실험 가정

제공값은 [`configs/default.json`](configs/default.json)의 `company_provided`, 이번 프로토타입의 임시 가정은 `experimental_assumptions`에 분리했다.

- 대지전위 a·b: 0~50 V AC, 100 ms, Threshold 1 = 2. 단, 기준값 2의 단위와 연산자는 미확정이다.
- 누설전류: 0.001~1 A, 1초, Threshold 2 = 1 mA.
- 제한소자 온도 a·b·c: 25~150℃, 60초, Threshold 5 = 25℃.
- 상대습도: 20~90%, Threshold 4 = 60%.
- 외기온도: -20~80℃, 비교값.
- 입력전압: 0~1500, 1초, 사용전압 비교.
- 번개센서: H/L, 100 ms, H=1/L=0 정보.

이번 실험에서만 대지전위 기준 2.0 V, 연산자 `>=`, 원시 간격 100 ms, 모델 간격 1초, 입력 이력 60초, 미래 정답 구간 10초를 가정한다. 모두 설정에서 변경 가능하다.

확인이 필요한 항목은 상대습도·외기온도의 측정 주기(60초/60분), 대지전위 기준 단위·연산자, 제한소자 25℃의 의미, 입력전압 단위·정격전압, 번개센서 H/L의 사건 의미다. 누설전류·제한소자 기준 아래 값을 만들기 위해 범위를 바꾸지 않으며, 상대습도 60%를 정답으로 사용하지 않는다. 미확정 센서는 메타데이터에만 있고 모델 입력에 넣지 않았다.

## 데이터와 정답

7가지 독립 시나리오(안정, 점진 상승 후 초과, 접근 후 하락, 순간 초과, 지속 초과, 기준 근처 변동, 갑작스러운 초과)를 만든다. 사건 위치·지속시간·기울기·진폭·잡음과 a/b의 반응 여부 및 시차가 달라진다. 값은 0~50 V 안으로 제한되고 seed로 재현할 수 있다. `scenario_id`, 패턴명, seed는 감사용 열이며 모델 특징에서 제외된다. 갑작스러운 초과는 과거만으로 예측하기 어려울 수 있다.

100 ms 값은 `[초 시작, 초 끝)` 구간별 평균·최대·최소·표준편차·변동폭으로 집계하고 구간 종료 시각을 붙인다. 변화량, 과거 5초 이동평균, 기준까지의 거리도 만든다. 미래 보간, backward fill, 중앙 이동평균은 사용하지 않는다. 기본값은 raw 샘플 100%가 있는 완료 구간만 허용하고 forward fill을 하지 않는다. 결측 허용률과 긴 결측 제외 기준은 설정에서 관리한다.

1초 raw 최댓값이 a 또는 b에서 2.0 V 이상이면 `현재 기준 초과`다. 윈도우 끝 다음 1초부터 정확히 10초까지 하나라도 초과하면 `y=1`, 아니면 `y=0`이다. 현재 이미 초과 중인 윈도우는 신규 초과 예측에서 제외하고 현재 감지로 별도 처리한다. 미래 10초가 모두 없는 끝부분도 제외한다.

먼저 `scenario_id` 기준 train/validation/test=70/15/15로 분리한 뒤 각 집합에서 윈도우를 만든다. 작은 표본에서는 정수 반올림 때문에 비율이 근사값이다. `hard_test`는 학습 범위 밖의 변화율·잡음으로 별도 생성된다. scaler는 train에만 fit한다.

## 설치와 실행

Python 3.10 이상을 권장한다. Windows에서는 `python` 대신 `py -3`를 써도 된다.

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

데이터 생성, 소규모 전체 실행, 일반 크기 실행:

```powershell
python -m ground_lstm generate --profile small --output data/generated/synthetic_raw.csv
python -m ground_lstm run --profile small --raw data/generated/synthetic_raw.csv
python -m ground_lstm run --profile standard
```

평가 결과 확인, 마지막 완료 60초 예측, 테스트:

```powershell
python src/evaluate.py --metrics artifacts/metrics.json
python -m ground_lstm predict --raw artifacts/synthetic_raw.csv --artifacts artifacts --scenario-id normal-stable_below-000
python -m pytest -q
```

`predict`는 마지막 시점이 현재 초과라면 점수 대신 `current_threshold_exceedance`를 반환한다. 출력값은 가상 자료의 **미래 기준 초과 점수**이며 낙뢰 확률이 아니다.

## 결과 파일

`artifacts/`에 다음을 저장한다.

- `synthetic_raw.csv`, `aggregated_1s.csv`: 원시 가상 자료와 완료 1초 집계
- `scenario_splits.json`, `data_summary.json`: 분할 ID와 패턴/양성·음성 분포
- `model.pt`, `scaler.joblib`, `feature_names.json`, `resolved_config.json`: 추론 묶음
- `training_history.json`, `loss_curve.png`: train/validation 손실
- `metrics.json`: LSTM과 선형 외삽 기준 모델의 전체·패턴별 Precision, Recall, F1, 혼동행렬, PR-AUC
- `predictions_*.csv`, `example_prediction.png`: 분할별 점수와 센서값·기준선·점수·정답 예시

분류 임계값 기본값은 0.5다. 테스트 결과를 이용한 조정은 하지 않는다. 선형 기준 모델은 최근 5초 기울기를 다음 10초로 외삽해 같은 정답에 평가하며 LSTM 우위를 가정하지 않는다.

## 실제 데이터 확보 후 교체할 부분

1. 생성기 대신 실제 raw 로더를 연결하고 `scenario_id`, UTC `timestamp`, 두 대지전위 열과 단위를 명확히 한다.
2. 서로 독립적인 장비·운영 구간을 `scenario_id`로 정해 분할 누출을 막는다.
3. 확정된 기준 단위·연산자·센서 주기, 시간 동기 및 결측 정책을 반영한다.
4. 실제 라벨과 예측 지평을 현장 담당자가 확정한 뒤 재학습한다. 낙뢰 사건 라벨은 현재의 기준 초과 과제와 별도 버전으로 관리한다.
5. 시간적으로 분리된 현장 데이터에서 calibration, 오탐/미탐 비용, 계절·장소 변화를 재평가한 후 운영 가능성을 판단한다.

---

## 전체 센서 lightning 상태 전환 실험

기존 대지전위 기준 초과 실험은 위 명령과 `artifacts/`로 그대로 유지된다. 새 실험은 별도 [`configs/all_sensors.json`](configs/all_sensors.json), `run-all-sensors` 명령, `artifacts_all_sensors/`를 사용한다. 두 실험의 정답은 서로 다르다. 새 실험은 최근 전체 센서 흐름에서 미래 `lightning_state`의 L→H 전환을 예측하며, 이 상태의 정확한 물리적 사건 의미도 아직 확인 대상이다.

### 기업 제공 정보와 실험 가정의 구분

설정의 `company_provided`에는 다음 원문 정보만 기록했다.

- 대지전위 a·b: 0~50 V AC, 100 ms, Threshold 1=2
- 누설전류: 0.001~1 A, 1초, Threshold 2=1 mA
- 제한소자 온도 a·b·c: 25~150℃, 60초, Threshold 5=25℃
- 상대습도: 20~90%, Threshold 4=60%
- 외기온도: -20~80℃, 별도 비교값이며 위험 threshold 없음
- 입력전압: 0~1500, 1초, 사용전압 비교. 단위·사용전압·허용 편차 미확정
- 번개센서: 100 ms H/L 상태. 코드에서는 습도 `H`와 혼동하지 않도록 `lightning_state`를 사용

`experimental_assumptions`와 `generation`은 우리가 추가한 가정이다. 대지전위 2를 실험상 2.0 V 이상으로 판정하고, 입력전압 가상 파형 중심값 600은 생성 편의를 위한 값이지 기업의 정격전압이 아니다. 센서 변화와 H 발생 사이 관계도 `synthetic_generation_rule_not_field_validated`로 메타데이터에 기록하며 현장 검증 관계가 아니다.

누설전류 1 mA와 제한소자 온도 25℃는 각각 측정 범위 최솟값과 같다. 범위를 위반해 기준 미만 값을 만들지 않으므로 거의 모든 유효값이 기준 도달이 된다. 파이프라인은 이처럼 항상 같은 기준 특징을 train 데이터에서 자동 탐지하고 기본적으로 모델 입력에서 제거하며 `feature_audit.json`에 경고한다. 상대습도 60%도 H 또는 낙뢰의 절대 기준이 아니다. 가상 자료에는 습도 60%를 넘지만 H가 없는 사례와, 여러 센서 변화 뒤 H가 있는 사례가 함께 있다.

### 가상 패턴과 주기 프로필

전체 센서 원시 열은 `ground_potential_a`, `ground_potential_b`, `leakage_current`, `limiting_temperature_a/b/c`, `relative_humidity`, `ambient_temperature`, `input_voltage`, `lightning_state`다. 정상, 대지전위 선행 H, 누설전류 선행 H, 습도 초과 무-H, 온도 상승 무-H, 입력전압 변동 무-H, 복합 변화 후 H, 접근 후 회복 무-H, 무전조 H, 순간 급변 무-H의 10개 패턴을 생성한다. 사건 시점·변화율·지속시간·센서 시차·잡음·회복 여부를 seed에 따라 바꾼다.

주기 해석은 설정 프로필로 분리했다.

- `demo_profile`: 가상 변화가 짧은 실행에서도 관찰되도록 제한소자 온도·습도·외기온도를 5초마다 측정한다. 기업 확정 주기가 아니다.
- `company_literal_profile`: 제한소자 온도는 60초, 불명확한 습도·외기온도 표기는 60분으로 옮겼다. 60분 해석은 확정값이 아니며 원본 표 재확인이 필요하다. 짧은 시나리오에서는 이 센서들이 사실상 상수가 되어 제거될 수 있고 정보량과 성능이 달라진다.

100 ms 센서는 완료 1초의 평균·최대·최소·표준편차·변동폭을 계산한다. 1초 및 느린 센서는 실제 측정 시점에만 raw 값을 기록하고 다음 측정까지 과거값만 유지한다. 모든 연속형 센서에 현재값, 통계, 변화량, 과거 이동평균·기울기와 가능한 경우 기준 거리·도달 여부를 만든다. 제한소자 온도에는 외기온도 차이를 추가한다. 입력전압 정격값은 `null`이므로 정격 차이 특징을 만들지 않는다.

`lightning_state`는 1초 안에 H가 한 번이라도 있으면 H로 집계하지만 모델 특징에는 절대 포함하지 않는다. 미래 10초 안의 L→H 전환은 정답 생성에만 쓰며 현재 H 구간과 미래가 부족한 끝부분은 제외한다. 패턴명, ID, seed와 미래 특징도 입력에서 제외한다.

### 전체 센서 실행

소규모 생성 또는 생성부터 네 모델 비교까지 실행한다.

```powershell
python -m ground_lstm generate-all-sensors --size-profile small --sampling-profile demo_profile --output data/generated/synthetic_all_sensors_raw.csv
python -m ground_lstm run-all-sensors --size-profile small --sampling-profile demo_profile
```

저장 모델로 마지막 완료 입력 구간을 예측한다.

```powershell
python -m ground_lstm predict-all-sensors --raw artifacts_all_sensors/synthetic_all_sensors_raw.csv --artifacts artifacts_all_sensors --sampling-profile demo_profile --scenario-id normal-all_stable-000
```

동일한 시나리오 분할과 L→H 정답으로 대지전위 전용 LSTM, 전체 센서 LSTM, 단순 전체 센서 규칙, Logistic Regression을 비교한다. 각 모델의 분류 임계값은 validation F1로만 선택하고 test와 hard_test에는 고정한다. 모든 후보 임계값의 분할별 지표도 저장하지만 test/hard_test는 선택에 사용하지 않는다.

주요 전체 센서 결과 파일:

- `comparison_metrics.json`: 네 모델의 Precision, Recall, F1, PR-AUC, 혼동행렬, 패턴별 및 임계값별 결과
- `feature_audit.json`: 후보·선택·상수 제거 특징과 최소값 기준 경고
- `split_coverage.json`: 각 분할의 패턴과 H 발생/미발생 시나리오 수
- `permutation_importance.json`: validation permutation 결과. 가상 데이터 내 의존도일 뿐 센서 인과성이나 현장 중요도가 아님
- `all_sensor_lstm.pt`, `ground_only_lstm.pt`, 두 scaler와 Logistic Regression 모델
- raw/1초 집계 CSV, 예측 CSV, 학습 손실 그래프

실제 데이터로 교체할 때는 동일 원시 열과 실제 측정 시각을 로더에 공급하고, 장비·기간 단위 `scenario_id`를 지정한다. 그 전에 각 주기, 대지전위 기준 단위·방향, H/L의 물리적 의미, 입력전압 정격과 허용 편차를 확정해야 한다. 실제 사건 라벨이 확보되면 가상 규칙과 생성 패턴을 제거하고 시간·장비가 분리된 외부 테스트로 다시 평가해야 한다. 현재 결과는 실제 센서 데이터나 실제 낙뢰 예측 성능으로 해석할 수 없다.
