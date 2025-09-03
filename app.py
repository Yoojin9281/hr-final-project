# --- PART 2: 'AI 인재 유지 어드바이저' 웹 앱 (최종 완성 버전) ---
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- AI 모델 및 필요 파일 로드 ---
# Colab에서 새로 만든 '뇌' 파일 이름을 정확하게 지정합니다.
try:
    model = joblib.load('retention_model_final.pkl')
    model_columns = joblib.load('model_columns_final.pkl')
except FileNotFoundError:
    st.error("오류: 'retention_model_final.pkl' 또는 'model_columns_final.pkl' 파일을 찾을 수 없습니다. AI의 '뇌' 파일이 app.py와 같은 폴더에 있는지 확인하세요.")
    st.stop()

# --- 맞춤형 솔루션 추천 로직 ---
def get_action_plan(data, prob):
    if prob < 0.4:
        return { "진단": "🟢 안정 그룹", "상태": "이직 확률이 낮으며, 현재 상태에 만족하고 있을 가능성이 높습니다.", "추천 전략": "지속적인 성장 대화를 통해 동기를 부여하고, 현재의 만족 요인을 파악하여 강화해주세요." }
    elif 0.4 <= prob < 0.7:
        return { "진단": "🟡 잠재적 위험 그룹", "상태": "당장 이직할 확률은 높지 않지만, 일부 불만 요인이 잠재되어 있을 수 있습니다. 특히 연봉 외적인 요소를 점검해야 할 시기입니다.", "추천 전략": "1:1 면담을 통해 '직무 만족도'나 '성장 기회'에 대한 의견을 청취하고, 단기적인 목표 달성에 대한 인정을 표현해주세요." }
    else:
        is_recognition_wall = (65000000 <= data['올해_연봉'] <= 75000000) and (data['최근_5년간_승진여부'] == '없음')
        is_growth_wall = (data['올해_연봉'] > 75000000) and (data['직무_만족도'] <= 0.5)
        if is_recognition_wall:
            return { "진단": "🔴 고위험군: '인정의 벽' 직면", "상태": "성과 대비 역할/직책의 성장이 정체되어 좌절감이 매우 높을 것으로 예측됩니다. 연봉 인상만으로는 해결이 어렵습니다.", "추천 전략": "**[긴급 처방]** 새로운 프로젝트의 리더 역할을 부여하거나, 경영진과의 직접 소통 채널(Skip-level meeting)을 마련하여 강력한 '인정'의 메시지를 전달해야 합니다." }
        elif is_growth_wall:
            return { "진단": "🔴 고위험군: '성장의 벽' 직면", "상태": "현재 역할에서 더 이상의 성장 기회를 찾지 못해 무력감이 높을 것으로 보입니다. 새로운 도전 과제에 대한 갈증이 심할 것입니다.", "추천 전략": "**[긴급 처방]** 신사업 아이디어 제안을 장려하고 실행 기회를 부여하거나, 공식적인 사내 멘토 역할을 부여하여 새로운 영향력을 발휘할 기회를 제공해야 합니다." }
        else:
            return { "진단": "🔴 고위험군: 복합 요인", "상태": "연봉, 성장, 인정 등 여러 요인이 복합적으로 작용하여 이직 결심이 매우 임박했을 수 있습니다.", "추천 전략": "**[긴급 처방]** HR과 팀장이 공동으로 즉시 심층 면담을 진행하여, 퇴사 결심의 핵심 원인(Key Factor)을 파악하고 맞춤형 해결책을 제시해야 합니다." }

# --- Streamlit 웹 앱 UI 구성 ---
st.set_page_config(page_title="AI 인재 유지 어드바이저", layout="wide")
st.title("🤖 AI 인재 유지 전략 어드바이저")
st.write("직원의 현재 상태와 **'올해 성과등급'**을 입력하면, 연봉 인상 시나리오에 따른 이직 확률을 예측하고 맞춤형 유지 전략을 추천합니다.")

# --- 입력 폼 (Input Form) ---
with st.form("input_form"):
    st.header("1. 직원 정보 입력")
    col1, col2, col3 = st.columns(3)
    with col1:
        employee_id = st.text_input("직원 ID", "E-1234")
        current_salary = st.number_input("작년 연봉 (만원)", min_value=3000, max_value=20000, value=6500, step=100) * 100000 
        satisfaction = st.slider("직무 만족도 (1~5점 척도)", 1, 5, 3) / 5.0
    with col2:
        projects = st.number_input("진행 프로젝트 수", min_value=1, max_value=15, value=4)
        tenure = st.number_input("근속년수", min_value=1, max_value=30, value=5)
        promotion_last_5yrs_str = st.radio("최근 5년간 승진 경험", ('있음', '없음'), index=1)
        promotion_last_5yrs = 1 if promotion_last_5yrs_str == '있음' else 0
    with col3:
        department = st.selectbox("부서", ['영업팀', '개발팀', '마케팅팀', '인사팀', '재무팀'])
        performance_grade = st.selectbox("올해 성과등급", ['S', 'A', 'B', 'C'])
    submitted = st.form_submit_button("🚀 분석 시작하기")

# --- 분석 결과 출력 ---
if submitted:
    st.header("2. AI 시뮬레이션 결과")

    # [최종 수정 완료!] 연봉 인상률 규칙을 AI가 학습한 '교과서'와 완벽하게 일치시켰습니다.
    grade_to_raise_map = {'S': 0.07, 'A': 0.05, 'B': 0.03, 'C': 0.01}
    raise_rate = grade_to_raise_map[performance_grade]
    new_salary = int(current_salary * (1 + raise_rate))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 연봉 인상 시나리오")
        st.metric(label="작년 연봉", value=f"{current_salary/100000:,.0f} 만원")
        st.metric(label=f"성과등급({performance_grade}) 기반 인상률", value=f"{raise_rate:.1%}")
        st.metric(label="예상 내년 연봉", value=f"{new_salary/100000:,.0f} 만원")

    # AI 예측을 위한 데이터 준비
    input_data = {
        '직무_만족도': satisfaction, '진행_프로젝트_수': projects, '근속년수': tenure,
        '최근_5년간_승진여부': promotion_last_5yrs, '올해_연봉': new_salary, '연봉_인상률': raise_rate * 100,
        '부서_개발팀': 1 if department == '개발팀' else 0, '부서_마케팅팀': 1 if department == '마케팅팀' else 0,
        '부서_인사팀': 1 if department == '인사팀' else 0, '부서_재무팀': 1 if department == '재무팀' else 0,
        '올해_성과등급_B': 1 if performance_grade == 'B' else 0, '올해_성과등급_C': 1 if performance_grade == 'C' else 0,
        '올해_성과등급_S': 1 if performance_grade == 'S' else 0,
    }
    input_df = pd.DataFrame([input_data])
    final_df = pd.DataFrame(columns=model_columns)
    final_df = pd.concat([final_df, input_df], ignore_index=True).fillna(0)
    final_df = final_df[model_columns]
    prediction_proba = model.predict_proba(final_df)[0][1]

    with col2:
        st.subheader("📈 최종 이직 확률 예측")
        if prediction_proba >= 0.7: st.metric(label="예측된 이직 확률", value=f"{prediction_proba:.1%}", delta="위험", delta_color="inverse")
        elif prediction_proba >= 0.4: st.metric(label="예측된 이직 확률", value=f"{prediction_proba:.1%}", delta="주의", delta_color="off")
        else: st.metric(label="예측된 이직 확률", value=f"{prediction_proba:.1%}", delta="안정", delta_color="normal")
        st.progress(prediction_proba)

    st.subheader("💊 맞춤형 인재 유지 전략")
    solution_data = {'올해_연봉': new_salary, '최근_5년간_승진여부': promotion_last_5yrs_str, '직무_만돋도': satisfaction}
    action_plan = get_action_plan(solution_data, prediction_proba)
    st.info(f"**진단: {action_plan['진단']}**")
    st.write(f"**상세 상태:** {action_plan['상태']}")
    st.success(f"**추천 전략:** {action_plan['추천 전략']}")