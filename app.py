import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Configure page BEFORE any other Streamlit commands
st.set_page_config(page_title="CLV Predictor", page_icon="🪙", layout="centered", initial_sidebar_state="collapsed")

# Use dark matplotlib style in case any plots are ever rendered
plt.style.use('dark_background')

                                            
@st.cache_resource
def load_resources():
    try:
        model = tf.keras.models.load_model('clv_prediction_model.h5')
        scaler = joblib.load('clv_scaler.pkl')
        clv_data = pd.read_csv('clv_dataset_for_app.csv')

                                                                           
        clv_data_features = clv_data[['Recency', 'Frequency', 'Monetary']]
        clv_data_clv = clv_data['CLV']

                                                                    
        X_test_loaded = joblib.load('X_test_for_app.pkl')
        y_test_loaded = joblib.load('y_test_for_app.pkl')
        y_pred_loaded = joblib.load('y_pred_for_app.pkl')

        metrics = None
        try:
            with open('model_metrics.json', 'r') as f:
                metrics = json.load(f)
        except FileNotFoundError:
            st.warning("Could not find 'model_metrics.json'. Run train.py to generate it.")

        return model, scaler, clv_data_features, clv_data_clv, X_test_loaded, y_test_loaded, y_pred_loaded, metrics
    except Exception as e:
        st.error(f"Error loading resources: {e}")
        st.error("Please ensure all required files (model, scaler, datasets) are in the same directory.")
        return None, None, None, None, None, None, None, None

model, scaler, clv_data_features, clv_data_clv, X_test_scaled, y_test_actual, y_test_predicted, metrics = load_resources()

custom_css = """
<style>
  :root {
    /* Palette */
    --bg-0: #000000;            /* Page background */
    --card: #FFFFFF;            /* Foreground card */
    --primary-text: #FFFFFF;    /* Primary text */
    --secondary-text: #999999;  /* Secondary text */
    --action: #000000;          /* Action highlight */
    --white: #FFFFFF;
    --black: #000000;
    --grey: #CCCCCC;
    --grey-200: #E5E7EB;
    --grey-300: #D1D5DB;
    --shadow-sm: 0 1px 2px rgba(0,0,0,0.25);
    --shadow-md: 0 8px 32px rgba(0,0,0,0.35);
  }

  .stApp {
    color: var(--primary-text);
    background: var(--bg-0);
    overflow-x: hidden;
    font-family: ui-sans-serif, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "SF Pro Text", "SF Pro Display", "Inter", "SF Pro", sans-serif;
  }
  .main .block-container { max-width: 720px; padding-top: 6vh; padding-bottom: 8vh; }

  /* Grain overlay removed */

  /* Shell removed */

  /* Title — larger, modern, uppercase */
  .title { margin: 0 0 24px 0; letter-spacing: 0.06em; font-weight: 800; font-size: clamp(28px, 6vw, 56px); text-transform: uppercase; text-align: center; color: var(--primary-text); }
  .title span { display: inline-block; transform: translateY(8px); opacity: 0; animation: rise .7s .05s both; }
  .title span:nth-child(2) { animation-delay: .12s; }
  .title span:nth-child(3) { animation-delay: .18s; }
  @keyframes rise { to { transform: translateY(0); opacity: 1; } }

  /* Cards removed */

  /* Inputs */
  .stNumberInput input { color: #000; background: var(--white); border: 1px solid #000; border-radius: 8px !important; box-shadow: 0 1px 0 #00000010; font-variant-numeric: tabular-nums; transition: box-shadow .2s ease, transform .12s ease, border-color .2s ease, background-color .2s ease; }
  .stNumberInput input:focus { outline: none; border-color: #000; box-shadow: 0 0 0 6px rgba(0,0,0,0.08), 0 2px 0 #00000014 inset; transform: translateY(-1px) scale(1.01); background-color: #F7F7F7; }
  /* Subtle value-change feel on stepper interaction */
  .stNumberInput button { transition: transform .08s ease; }
  .stNumberInput button:active { transform: scale(0.96); }
  /* Labels on dark background */
  label { color: var(--primary-text) !important; font-size: 0.95rem; font-weight: 600; }
  .field-label { color: #FFFFFF; font-weight: 700; margin: 4px 0 6px; }
  .field-label .tech { color: #999999; font-size: 0.8rem; font-weight: 600; margin-left: 8px; text-transform: none; }

  /* Button — black with pop-up animations and glassy shadows */
  .stButton > button {
    position: relative; overflow: hidden;
    border: 1px solid rgba(255,255,255,0.6);
    color: #FFFFFF;
    background: linear-gradient(180deg, #0A0A0A, #000000);
    border-radius: 10px;
    padding: 0.7rem 1.1rem;
    letter-spacing: .02em;
    font-weight: 700;
    box-shadow:
      0 18px 50px rgba(255,255,255,0.06),   /* outer glassy glow */
      0 6px 20px rgba(0,0,0,0.35),          /* depth */
      0 1px 0 rgba(255,255,255,0.15) inset; /* inner highlight */
    transition: transform .08s ease, box-shadow .2s ease, filter .2s ease;
    animation: btnPop .22s cubic-bezier(.2,.8,.2,1) both;
  }
  @keyframes btnPop { 0% { transform: translateY(6px) scale(0.96); opacity: 0; } 100% { transform: translateY(0) scale(1); opacity: 1; } }
  .stButton > button:hover { filter: none; background: #333333; box-shadow: 0 22px 60px rgba(255,255,255,0.08), 0 10px 30px rgba(0,0,0,0.4), 0 1px 0 rgba(255,255,255,0.18) inset; transform: translateY(-1px) scale(1.02); }
  .stButton > button:active { transform: translateY(0) scale(0.98); box-shadow: 0 4px 16px rgba(0,0,0,0.14); }
  .stButton > button:focus { outline: none; box-shadow: 0 0 0 4px rgba(255,255,255,0.2), 0 6px 20px rgba(0,0,0,0.12); }

  /* Result text with glassy glow */
  .result {
    margin-top: 10px;
    font-size: clamp(36px, 7vw, 64px);
    line-height: 1.1;
    font-weight: 900;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    text-shadow:
      0 14px 34px rgba(0,0,0,0.4),          /* depth */
      0 0 28px rgba(255,255,255,0.08);      /* glassy halo */
    filter: drop-shadow(0 22px 60px rgba(255,255,255,0.08));
    text-align: center;
    opacity: 0; transform: translateY(12px) scale(0.98);
    animation: pop .7s cubic-bezier(.2,.8,.2,1) .05s forwards;
  }
  @keyframes pop { to { opacity: 1; transform: translateY(0) scale(1); } }

  /* Tiny caption */
  .cap { color: var(--secondary-text); font-size: 0.9rem; margin-top: 8px; text-align: center; }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Minimal surface
st.markdown('<h1 class="title">CUSTOMER LIFETIME VALUE (CLV) PREDICTOR</h1>', unsafe_allow_html=True)

if model is None or scaler is None or clv_data_features is None:
    st.stop()

with st.container():
    col_r, col_f, col_m = st.columns(3, gap="small")
    with col_r:
        st.markdown('<div class="field-label">Days Since Purchase <span class="tech">Recency</span></div>', unsafe_allow_html=True)
        recency_input = st.number_input(
            label=" ",
            label_visibility="collapsed",
            min_value=0,
            max_value=1000,
            value=30,
            help="Days since last purchase",
        )
    with col_f:
        st.markdown('<div class="field-label">Number of Purchases <span class="tech">Frequency</span></div>', unsafe_allow_html=True)
        frequency_input = st.number_input(
            label=" ",
            label_visibility="collapsed",
            min_value=0,
            max_value=500,
            value=10,
            help="Number of purchases",
        )
    with col_m:
        st.markdown('<div class="field-label">Total Value Spent <span class="tech">Monetary</span></div>', unsafe_allow_html=True)
        monetary_input = st.number_input(
            label=" ",
            label_visibility="collapsed",
            min_value=0.0,
            max_value=100000.0,
            value=500.0,
            help="Total spend",
        )

predicted_clv = None
go = st.button("CALCULATE CLV")
if go:
                                                           
    recency_log = np.log1p(recency_input)
    frequency_log = np.log1p(frequency_input)
    monetary_log = np.log1p(monetary_input)

                                                                  
    customer_input_data = pd.DataFrame([[recency_log, frequency_log, monetary_log]],
                                     columns=['Recency', 'Frequency', 'Monetary'])
    customer_data_scaled = scaler.transform(customer_input_data)
    predicted_clv_raw = model.predict(customer_data_scaled)[0][0]
    predicted_clv = max(0, predicted_clv_raw)

    st.markdown(f"<div class='result'>$ {predicted_clv:,.2f}</div>", unsafe_allow_html=True)
    st.markdown("<div class='cap'>Predicted Customer Lifetime Value</div>", unsafe_allow_html=True)

    

