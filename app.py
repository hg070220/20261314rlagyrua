import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from datetime import datetime

# -----------------------------------------------------------------------------
# 1. 페이지 기본 설정
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="겨울철 도로 열선 자동 가동 최적화 AI 관제 시스템",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 관제 이력(로그) 저장을 위한 세션 상태 초기화
if 'control_logs' not in st.session_state:
    st.session_state['control_logs'] = []

# -----------------------------------------------------------------------------
# 2. AI 모델 로드 함수
# -----------------------------------------------------------------------------
@st.cache_resource
def load_ai_model():
    try:
        model = joblib.load('road_heating_model.pkll')
        return model
    except Exception:
        return None

ai_model = load_ai_model()

# -----------------------------------------------------------------------------
# 3. 사이드바 - [시나리오 프리셋 & 입력 제어]
# -----------------------------------------------------------------------------
st.sidebar.title("🎛️ 관제 데이터 제어")

# 데이터 수집 방식 선택
input_mode = st.sidebar.radio(
    "📥 데이터 수집 방식 선택",
    ["🌐 AI 자동 감지 모드 (시나리오 기반)", "✏️ 관제사 직접 수동 입력"],
    index=0
)

st.sidebar.divider()

selected_road = st.sidebar.selectbox(
    "🏢 대상 도로 구간 (GIS)", 
    ["남산소월로 1구간 (급경사지)", "북악산로 3구간 (커브/음지)", "성산대교 북단 램프", "테헤란로 교차로"]
)

# 도로별 기본 공간정보(경사도, 음지, 열선 길이) 매핑
road_gis_info = {
    "남산소월로 1구간 (급경사지)": {"slope": 12.5, "shadow": 1, "length_m": 450},
    "북악산로 3구간 (커브/음지)": {"slope": 9.8, "shadow": 1, "length_m": 600},
    "성산대교 북단 램프": {"slope": 6.2, "shadow": 0, "length_m": 320},
    "테헤란로 교차로": {"slope": 2.0, "shadow": 0, "length_m": 200}
}

gis = road_gis_info[selected_road]

if input_mode == "🌐 AI 자동 감지 모드 (시나리오 기반)":
    st.sidebar.subheader("🌦️ 기상 시나리오 선택 (시연용)")
    scenario = st.sidebar.selectbox(
        "현재 기상 상황을 선택하세요",
        [
            "❄️ 한파 및 대설 경보 (고위험)",
            "🌫️ 새벽 기온 급강하·블랙아이스 (주의)",
            "☀️ 맑은 겨울철 낮 (안전)"
        ]
    )
    
    if "한파" in scenario:
        road_temp, air_temp, humidity, snow_depth, wind_speed = -4.2, -5.5, 92, 3.5, 5.4
    elif "블랙아이스" in scenario:
        road_temp, air_temp, humidity, snow_depth, wind_speed = -0.8, 0.5, 86, 0.0, 2.1
    else:
        road_temp, air_temp, humidity, snow_depth, wind_speed = 3.5, 4.2, 45, 0.0, 1.5

    slope_deg = gis["slope"]
    is_shadow_val = gis["shadow"]

    st.sidebar.info(f"선택된 구간 길이: **{gis['length_m']}m** / 경사도: **{slope_deg}°**")

else:
    st.sidebar.subheader("✏️ 기상 및 공간 변수 수동 설정")
    slope_deg = st.sidebar.slider("도로 경사도 (°)", 0.0, 20.0, gis["slope"], 0.5)
    is_shadow = st.sidebar.radio("음지 여부", ["양지 (일조 있음)", "음지 (그늘지역)"], index=gis["shadow"])
    is_shadow_val = 1 if is_shadow == "음지 (그늘지역)" else 0
    
    road_temp = st.sidebar.slider("현재 노면 온도 (℃)", -15.0, 10.0, -2.5, 0.1)
    air_temp = st.sidebar.slider("현재 기온 (℃)", -15.0, 10.0, -3.0, 0.1)
    humidity = st.sidebar.slider("상대 습도 (%)", 0, 100, 85)
    snow_depth = st.sidebar.number_input("적설량 (cm)", 0.0, 30.0, 1.2, 0.1)
    wind_speed = st.sidebar.slider("풍속 (m/s)", 0.0, 20.0, 3.5, 0.5)

# -----------------------------------------------------------------------------
# 4. [AI 추론 ENGINE] Input -> AI 연산 -> Output
# -----------------------------------------------------------------------------
def run_ai_inference(temp, hum, wind, snow, r_temp, slope, shadow):
    if ai_model is not None:
        features = np.array([[temp, hum, wind, snow, r_temp, slope, shadow]])
        try:
            risk_prob = ai_model.predict_proba(features)[0][1] * 100
            return int(risk_prob)
        except Exception:
            return int(ai_model.predict(features)[0])
    else:
        score = 0
        if r_temp <= 0: score += 35
        if r_temp <= -3: score += 15
        if hum >= 80: score += 20
        if snow > 0: score += 15
        if shadow == 1: score += 10
        if slope >= 8.0: score += 5
        return min(score, 100)

risk_score = run_ai_inference(air_temp, humidity, wind_speed, snow_depth, road_temp, slope_deg, is_shadow_val)

# 가동 단계 및 예상 비용 계산 (도로 길이 비례)
power_ratio = 0.0
if risk_score >= 70:
    heating_status = "🔥 강가동 (100% 출력)"
    status_color = "red"
    power_ratio = 1.0
    action_msg = "결빙 위험 극심! 열선 100% 가동 및 관할 제설팀 비상 대기 알림 발송."
elif risk_score >= 40:
    heating_status = "⚠️ 예열 단계 (30% 출력)"
    status_color = "orange"
    power_ratio = 0.3
    action_msg = "블랙아이스 및 결빙 전조 감지. 최소 전력으로 노면 예열을 유지합니다."
else:
    heating_status = "⚪ 대기 (OFF)"
    status_color = "green"
    power_ratio = 0.0
    action_msg = "결빙 위험 없음. 불필요한 전력 낭비를 막기 위해 열선을 차단합니다."

# 시간당 예상 전력량(kWh) 및 전기요금(원) 산출 (1m당 약 0.3kW, kWh당 130원 기준)
hourly_kwh = round(gis["length_m"] * 0.3 * power_ratio, 1)
hourly_cost = int(hourly_kwh * 130)

# -----------------------------------------------------------------------------
# 5. 메인 화면 - [OUTPUT 및 시각화]
# -----------------------------------------------------------------------------
st.title("🛣️ 도로 열선 자동 가동 최적화 AI 관제 시스템")
st.caption("기상 관측 변수와 지자체 공간정보(경사도·음지·구간연장)를 분석하여 최적의 열선 출력을 제어합니다.")

st.markdown("---")

# 상단 핵심 KPI 지표 4개
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("대상 도로 구간", selected_road.split(" ")[0])
kpi2.metric("AI 예측 결빙 위험도", f"{risk_score} %")
kpi3.metric("추천 열선 제어", heating_status)
kpi4.metric("시간당 예상 전력 / 요금", f"{hourly_kwh} kWh", f"약 {hourly_cost:,} 원/시간", delta_color="off")

st.markdown("---")

out_col1, out_col2 = st.columns([1.1, 1])

with out_col1:
    st.subheader("🤖 AI 관제 판단 및 대응 지침")
    
    if status_color == "red":
        st.error(f"**[긴급 가동]** {action_msg}")
    elif status_color == "orange":
        st.warning(f"**[예열 운전]** {action_msg}")
    else:
        st.success(f"**[안전 대기]** {action_msg}")
        
    # 게이지 차트
    fig_gauge = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = risk_score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "실시간 결빙 위험 지수 (%)"},
        gauge = {
            'axis': {'range': [0, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 40], 'color': "lightgreen"},
                {'range': [40, 70], 'color': "orange"},
                {'range': [70, 100], 'color': "crimson"}
            ],
        }
    ))
    fig_gauge.update_layout(height=260, margin=dict(t=40, b=10, l=20, r=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

with out_col2:
    st.subheader("📊 입력 변수 상세 및 전력 비교")
    
    input_summary = pd.DataFrame({
        "분석 항목": ["노면 온도 / 기온", "상대 습도 / 풍속", "적설량", "도로 경사도 / 음지", "열선 설치 연장"],
        "현재 데이터": [
            f"{road_temp} ℃ / {air_temp} ℃",
            f"{humidity} % / {wind_speed} m/s",
            f"{snow_depth} cm",
            f"{slope_deg} ° / {'음지' if is_shadow_val == 1 else '양지'}",
            f"{gis['length_m']} m"
        ]
    })
    st.table(input_summary)
    
    # 기존 방식 대비 전력 비교 막대 그래프
    max_kwh = round(gis["length_m"] * 0.3, 1)
    fig_bar = go.Figure(data=[
        go.Bar(name='기존 단순 가동(100%)', x=['시간당 전력량(kWh)'], y=[max_kwh], marker_color='lightgrey'),
        go.Bar(name='AI 최적화 제어', x=['시간당 전력량(kWh)'], y=[hourly_kwh], marker_color='dodgerblue')
    ])
    fig_bar.update_layout(barmode='group', height=210, margin=dict(t=20, b=10, l=20, r=20))
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# -----------------------------------------------------------------------------
# 6. 하단 - [신규 기능] 관제 이력 기록 및 보고서 다운로드
# -----------------------------------------------------------------------------
st.subheader("📝 AI 제어 이력 로그 및 보고서 출력")

log_col1, log_col2 = st.columns([3, 1])

with log_col1:
    if st.button("➕ 현재 AI 판단 결과를 관제 일지에 기록하기"):
        new_log = {
            "기록시각": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "도로구간": selected_road,
            "노면온도(℃)": road_temp,
            "적설량(cm)": snow_depth,
            "위험도(%)": risk_score,
            "AI제어명령": heating_status,
            "예상전력(kWh)": hourly_kwh,
            "예상요금(원)": hourly_cost
        }
        st.session_state['control_logs'].insert(0, new_log)
        st.toast("관제 일지에 기록되었습니다!", icon="✅")

if len(st.session_state['control_logs']) > 0:
    df_logs = pd.DataFrame(st.session_state['control_logs'])
    st.dataframe(df_logs, use_container_width=True, hide_index=True)
    
    # CSV 다운로드 버튼 (한글 깨짐 방지를 위해 utf-8-sig 인코딩)
    csv_data = df_logs.to_csv(index=False).encode('utf-8-sig')
    st.download_button(
        label="📥 관제 일지 엑셀(CSV) 다운로드",
        data=csv_data,
        file_name=f"도로열선_AI관제일지_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv"
    )
else:
    st.info("상단의 **[➕ 현재 AI 판단 결과를 관제 일지에 기록하기]** 버튼을 누르면 이력이 누적되고 엑셀 파일로 다운로드할 수 있습니다.")