import streamlit as st
import joblib
import numpy as np
import time

# 1. Page Configuration
st.set_page_config(page_title="SCA Early Diagnosis AI", layout="wide", page_icon="🩸")

# 2. Advanced CSS for High Visibility, Spacing & Sizing
st.markdown("""
    <style>
    /* Background Image with Light Overlay */
    .stApp {
        background:url("https://images.unsplash.com/photo-1551601651-2a8555f1a136?q=80&w=847&auto=format&fit=crop&ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }
    
    /* Screen width control */
    .block-container {
        max-width: 1400px !important;
        padding-top: 2rem !important;
    }

    /* Main Title Styling */
    .main-title {
        font-size: 65px !important; 
        font-weight: 900 !important;
        color: #b71c1c !important; 
        text-align: center;
        text-shadow: 3px 3px 6px rgba(255,255,255,0.7); 
        margin-bottom: 5px;
    }
    
    .sub-text {
        font-size: 26px !important; 
        color: #0d47a1 !important; 
        text-align: center;
        margin-bottom: 40px;
        font-weight: 900;
        background: rgba(255, 255, 255, 0.7);
        border-radius: 10px;
        padding: 5px;
        display: inline-block;
        width: 100%;
    }

    /* Input Labels */
    label, .stRadio label {
        font-size: 24px !important; 
        font-weight: 900 !important;
        color: #000000 !important; 
        background: rgba(255, 255, 255, 0.85); 
        padding: 8px 15px;
        border-radius: 8px;
        margin-bottom: 8px !important;
    }
    
    /* Number Inputs Styling */
    .stNumberInput input {
        font-size: 24px !important; 
        font-weight: 900 !important;
        color: #b71c1c !important;
        border: 3px solid #b71c1c !important; 
        padding: 10px !important;
        border-radius: 8px !important;
        background-color: white !important;
    }

    /* Vertical Spacing between boxes */
    div[data-testid="stNumberInput"], div[data-testid="stRadio"] {
        margin-bottom: 25px !important; 
    }

    /* Analyze Button Styling */
    .stButton>button {
        background-color: #b71c1c !important;
        color: white !important;
        font-size: 28px !important; 
        font-weight: 900 !important;
        border-radius: 12px !important;
        height: 3.5em !important;
        box-shadow: 0px 6px 20px rgba(0,0,0,0.5) !important;
        transition: 0.3s;
        margin-top: 20px;
    }
    .stButton>button:hover {
        background-color: #d32f2f !important;
        transform: scale(1.02);
    }

    /* --- Expander (Why Chhattisgarh Context) ko theek karne ke liye --- */
    [data-testid="stExpander"] {
        background-color: rgba(255, 255, 255, 0.95) !important; 
        border-radius: 10px !important;
        border: 2px solid #b71c1c !important; 
    }
    [data-testid="stExpander"] summary p {
        font-size: 24px !important;
        font-weight: 900 !important;
        color: #b71c1c !important; 
    }
    [data-testid="stExpander"] div[data-testid="stMarkdownContainer"] p {
        font-size: 22px !important;
        font-weight: 800 !important;
        color: #000000 !important; 
        line-height: 1.5;
        padding: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# 3. Titles
st.markdown('<p class="main-title">🩸 SCA Early Diagnosis System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-text">Predictive Intelligent System for Chhattisgarh Context</p>', unsafe_allow_html=True)

# 4. Model & Scaler Loading
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('model.pkl')
        scaler = joblib.load('model_scaler.pkl')
        return model, scaler
    except Exception as e:
        return None, None

model, scaler = load_assets()

if model is not None:
    # 5. Input Layout 
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        gender = st.radio("Patient Gender", ["Female", "Male"], horizontal=True)
        age = st.number_input("Patient Age", min_value=1, max_value=120, value=25)
        hb = st.number_input("Hemoglobin Level (Hb)", min_value=1.0, max_value=25.0, value=10.5, step=0.1)
        rbc = st.number_input("RBC Count", min_value=0.5, max_value=10.0, value=3.5, step=0.1)

    with col2:
        pcv = st.number_input("PCV (Hematocrit %)", min_value=5.0, max_value=75.0, value=30.0, step=0.1)
        mcv = st.number_input("MCV (fL)", min_value=40.0, max_value=150.0, value=84.0, step=0.1)
        mch = st.number_input("MCH (pg)", min_value=10.0, max_value=50.0, value=27.0, step=0.1)
        mchc = st.number_input("MCHC (g/dL)", min_value=15.0, max_value=50.0, value=32.0, step=0.1)

    st.write("<br>", unsafe_allow_html=True)

    # 6. Analyze Button & Logic
    if st.button("🚀 Analyze Parameters & Generate Report", use_container_width=True):
        with st.spinner('AI analyzing hematological patterns...'):
            time.sleep(1.2) 
            
            g_num = 0 if gender == "Female" else 1
            features = np.array([[g_num, age, hb, rbc, pcv, mcv, mch, mchc]])
            
            if scaler:
                features = scaler.transform(features)
            
            prediction = model.predict(features)[0]
            prob = model.predict_proba(features)[0]
            confidence = prob[1] if prediction == 1 else prob[0]

            st.write("---")
            res_col1, res_col2 = st.columns([2, 1], gap="large")
            
            with res_col1:
                # YAHAN HAI MAIN HIGHLIGHT WALA MAGIC (SOLID WHITE BACKGROUND CARD)
                if prediction == 1:
                    st.markdown(f"""
                    <div style="background-color: #ffffff; padding: 25px; border-radius: 12px; border-left: 12px solid #d32f2f; box-shadow: 0px 8px 25px rgba(0,0,0,0.5);">
                        <h2 style="color: #d32f2f; font-weight: 900; margin-top: 0; font-size: 36px;">🚨 RESULT: SICKLE CELL POSITIVE</h2>
                        <h3 style="color: #111111; font-weight: 900; font-size: 28px;">Confidence Level: {confidence*100:.2f}%</h3>
                        <p style="color: #000000; font-size: 22px; font-weight: bold; margin-bottom: 0;"><b>Observation:</b> High-risk morphological changes detected. Immediate clinical review required.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="background-color: #ffffff; padding: 25px; border-radius: 12px; border-left: 12px solid #2e7d32; box-shadow: 0px 8px 25px rgba(0,0,0,0.5);">
                        <h2 style="color: #2e7d32; font-weight: 900; margin-top: 0; font-size: 36px;">✅ RESULT: HEALTHY / NEGATIVE</h2>
                        <h3 style="color: #111111; font-weight: 900; font-size: 28px;">Confidence Level: {confidence*100:.2f}%</h3>
                        <p style="color: #000000; font-size: 22px; font-weight: bold; margin-bottom: 0;"><b>Observation:</b> Parameters are within the expected physiological range.</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            with res_col2:
                # NEXT STEPS KO BHI HIGHLIGHT KIYA HAI
                st.markdown("""
                <div style="background-color: #ffffff; padding: 25px; border-radius: 12px; border-left: 12px solid #1565c0; box-shadow: 0px 8px 25px rgba(0,0,0,0.5); height: 100%;">
                    <h2 style="color: #1565c0; font-weight: 900; margin-top: 0; font-size: 32px;">📋 Next Steps:</h2>
                    <ul style="color: #000000; font-size: 22px; font-weight: bold; line-height: 1.8;">
                        <li>Consult Medical Officer</li>
                        <li>Perform HPLC / Electrophoresis</li>
                        <li>Genetic Counseling</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)

    st.write("<br><br>", unsafe_allow_html=True)
    
    # 7. Context Section
    with st.expander("📍 Why Chhattisgarh Context?"):
        st.write("Chhattisgarh has one of the highest prevalences of Sickle Cell Anemia in India. This AI tool is designed to assist in early screening using basic CBC parameters.")

else:
    st.error("⚠️ Error: 'model.pkl' or 'model_scaler.pkl' not found. Please ensure they are in the same directory.")