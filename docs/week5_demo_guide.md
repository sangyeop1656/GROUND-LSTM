# 5주차 시연 가이드

## 시연 목적

학습에 사용하지 않은 새 seed의 가상 센서 시계열을 생성하고, 센서 주기 통일, 80개 특징 생성, 최근 60초 입력 구성, LSTM 전환 점수 계산, 임계값 0.65 기반 경보 판단까지 한 번에 재현한다.

이 시연은 가상 생성 규칙에서의 기능 검증이며 실제 낙뢰 예측 시연이 아니다.

## 실행 명령

GROUND-LSTM 프로젝트 폴더에서 다음 명령을 실행한다.

```powershell
py -3 experiments/week5_live_demo.py --delay 0.08
```

빠르게 결과 파일만 다시 만들려면 지연 시간을 생략한다.

```powershell
py -3 experiments/week5_live_demo.py
```

## 기본 시나리오

1. `all_stable`: 모든 센서가 안정적인 정상 상황
2. `ground_rise_then_h`: 대지전위 상승 후 H 전환
3. `transient_sensor_spike_no_h`: 센서가 일시 급변하지만 H 미발생

## 발표 순서

1. 콘솔 상단에서 모델 입력이 `60초 × 80개 특징`, 임계값이 0.65임을 설명한다.
2. 시나리오별로 5초 간격의 예측 점수와 `normal`/`ALARM` 상태가 출력되는 과정을 보여준다.
3. `artifacts_week5_demo/week5_demo_replay.png`를 열어 시간별 점수, 임계값, 경보 Window, 실제 L→H 전환 시점을 비교한다.
4. `demo_summary.json`에서 사건 탐지 여부, 선행시간, TP·FP·FN을 확인한다.

## 생성 파일

- `demo_raw.csv`: 새 seed로 생성한 세 시나리오의 원시 센서 데이터
- `demo_aggregated_1s.csv`: 1초 단위 집계 및 특징 데이터
- `*_replay.csv`: 시점별 예측 점수와 경보 결과
- `week5_demo_replay.png`: 발표용 결과 그래프
- `demo_summary.json`: 시나리오별 요약 결과

## 발표 시 주의사항

- 점수는 가상 `lightning_state`의 L→H 전환 점수이며 실제 낙뢰 확률이 아니다.
- 경보는 점수가 0.65 이상인 Window를 의미한다.
- Window 단위 FP와 실제 사건 단위 오경보는 구분하여 설명한다.
