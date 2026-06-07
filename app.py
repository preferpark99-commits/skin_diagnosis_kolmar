from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from skin_ai.inference import SkinPredictor
from skin_ai.scoring import estimate_skin_age, skin_score


st.set_page_config(page_title="피부 진단 AI", layout="wide")


@st.cache_resource
def load_predictor() -> SkinPredictor:
    return SkinPredictor()


def metric(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


st.title("피부 진단 AI")

with st.sidebar:
    st.header("기본 정보")
    age = st.number_input("나이", min_value=10, max_value=100, value=35, step=1)
    gender = st.selectbox("성별", ["여성", "남성"])
    skin_type = st.selectbox("피부 타입", ["중성", "건성", "지성", "복합건성", "복합지성", "잘 모르겠음"])
    sensitive = st.selectbox("민감성", ["아니오", "예", "잘 모르겠음"])

    st.header("설문")
    sleep_hours = st.slider("하루 평균 수면 시간", 3.0, 10.0, 7.0, 0.5)
    water_cups = st.slider("하루 물 섭취 컵 수", 0, 12, 6)
    sunscreen = st.slider("자외선 차단제 사용 빈도", 0, 5, 3)
    makeup_days = st.slider("주당 메이크업/선케어 잔여 가능 일수", 0, 7, 2)
    stress = st.slider("최근 스트레스", 0, 5, 3)

answers = {
    "skin_type": skin_type,
    "sensitive": sensitive,
    "sleep_hours": sleep_hours,
    "water_cups": water_cups,
    "sunscreen": sunscreen,
    "makeup_days": makeup_days,
    "stress": stress,
}

uploaded = st.file_uploader("정면 얼굴 이미지를 업로드하세요", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.info("이미지를 업로드하면 분석 결과가 표시됩니다.")
    st.stop()

image = Image.open(uploaded).convert("RGB")
predictor = load_predictor()
result = predictor.predict(image, float(age), gender, answers)
pred = result["predictions"]
analysis = result["analysis"]
scores = skin_score(pred, predictor.stats)
skin_age = estimate_skin_age(float(age), scores["total_score"], scores["wrinkle_score"], scores["spot_score"])

if not predictor.has_model:
    st.warning("학습된 모델 체크포인트가 없어 이미지 처리 기반 예비 분석으로 표시합니다. `scripts/train.py` 실행 후 더 정확한 예측을 사용할 수 있습니다.")

top = st.columns(5)
with top[0]:
    metric("종합 점수", f"{scores['total_score']}/100")
with top[1]:
    metric("피부 나이", f"{skin_age}세")
with top[2]:
    metric("수분도", f"{pred['moisture_mean']:.1f}")
with top[3]:
    metric("유분도", f"{pred['oiliness']:.1f}")
with top[4]:
    metric("주름 지표", f"{pred['wrinkle_mean']:.1f}")

st.divider()

left, right = st.columns([1.1, 1.0])
with left:
    st.subheader("업로드 이미지")
    st.image(image, use_container_width=True)

with right:
    st.subheader("평균 비교")
    global_stats = predictor.stats.get("global", {})
    rows = [
        ("수분도", pred["moisture_mean"], global_stats.get("moisture_mean", {}).get("mean")),
        ("모공 수", pred["pore_count"], global_stats.get("pore_count", {}).get("mean")),
        ("스팟 수", pred["pigmentation_count"], global_stats.get("pigmentation_count", {}).get("mean")),
        ("주름", pred["wrinkle_mean"], global_stats.get("wrinkle_mean", {}).get("mean")),
    ]
    for name, mine, avg in rows:
        avg_text = "데이터 준비 전" if avg is None else f"{avg:.1f}"
        st.write(f"**{name}**  나: `{mine:.1f}` / 평균: `{avg_text}`")
        if avg is not None:
            max_value = max(float(mine), float(avg), 1.0)
            st.progress(min(float(mine) / max_value, 1.0))

st.divider()

st.subheader("이미지 오버레이")
tabs = st.tabs(["모공", "Red spot", "Black spot", "주름"])
with tabs[0]:
    st.image(analysis["pores"].image, caption=f"감지 개수: {analysis['pores'].count}", use_container_width=True)
with tabs[1]:
    st.image(analysis["red_spots"].image, caption=f"감지 개수: {analysis['red_spots'].count}", use_container_width=True)
with tabs[2]:
    st.image(analysis["black_spots"].image, caption=f"감지 개수: {analysis['black_spots'].count}", use_container_width=True)
with tabs[3]:
    st.image(analysis["wrinkles"].image, caption=f"감지 영역 수: {analysis['wrinkles'].count}", use_container_width=True)

st.divider()
st.subheader("세부 점수")
cols = st.columns(5)
for col, (label, key) in zip(
    cols,
    [
        ("수분", "moisture_score"),
        ("유분 밸런스", "oil_score"),
        ("모공", "pore_score"),
        ("스팟", "spot_score"),
        ("주름", "wrinkle_score"),
    ],
):
    with col:
        metric(label, f"{scores[key]}/100")
