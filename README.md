# Skin Diagnosis AI

한국인 피부상태 측정 데이터로 얼굴 광학 이미지 기반 피부 진단 모델을 학습하고, Streamlit 웹 앱으로 수분/유분/모공/red spot/black spot/주름/종합 점수/피부 나이를 보여주는 프로젝트입니다.

## 폴더 구조

```text
code/
  app.py                         # 웹 앱
  scripts/prepare_dataset.py      # 데이터셋 manifest/statistics 생성
  scripts/train.py                # 이미지 기반 멀티타깃 회귀 모델 학습
  scripts/evaluate.py             # validation 성능 확인
  src/skin_ai/
    config.py
    dataset.py
    image_analysis.py             # 모공/red spot/black spot/주름 오버레이
    inference.py
    model.py
    scoring.py
  models/                         # 학습된 모델 저장 위치
  outputs/                        # manifest, statistics, 학습 로그 저장 위치
```

## 설치

Python 3.10 이상을 권장합니다.

```bash
cd "/Users/preferpark99/Desktop/Skin_Analysis/028.한국인 피부상태 측정 데이터/code"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 데이터 준비

상위 폴더의 `3.개방데이터/1.데이터`를 자동으로 읽습니다.

```bash
python scripts/prepare_dataset.py --dataset-root ..
```

생성물:

- `outputs/manifest.csv`: 이미지 경로, 나이/성별, 부위별 장비값과 라벨
- `outputs/statistics.json`: 평균 비교와 점수 계산에 쓰는 통계

## 학습

첫 실험은 스마트폰/정면 이미지만 빠르게 돌려보는 것을 추천합니다.

```bash
python scripts/train.py --manifest outputs/manifest.csv --epochs 20 --batch-size 16 --device auto
```

인터넷 사용이 가능하고 더 좋은 초기 성능이 필요하면 `--pretrained`를 추가하세요.

학습 결과:

- `models/skin_multitask.pt`
- `outputs/train_history.csv`

## 평가

```bash
python scripts/evaluate.py --manifest outputs/manifest.csv --checkpoint models/skin_multitask.pt
```

## 웹 앱 실행

```bash
streamlit run app.py
```

웹 앱은 다음 흐름으로 동작합니다.

1. 나이, 성별, 피부 타입/민감도/생활 습관 설문 입력
2. 얼굴 이미지 업로드
3. 모델 예측 또는 예비 이미지 분석 수행
4. 모공, red spot, black spot, 주름 오버레이와 개수 표시
5. 종합 점수, 피부 나이, 같은 나이/성별 평균 비교 표시

## 중요한 한계

이 데이터에는 수분, 모공 수, 스팟 수, 주름 장비값은 있지만 명시적인 유분도 장비 라벨은 확인되지 않았습니다. 그래서 현재 코드는 유분도를 이미지의 반사광/광택 특징과 설문 응답으로 추정합니다. 실제 제품 수준의 유분도 모델을 만들려면 sebumeter 같은 장비 측정 라벨을 추가하는 것이 좋습니다.
