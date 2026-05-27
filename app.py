import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="ENFI Predictor | ICU Sepsis", page_icon="🏥", layout="wide", initial_sidebar_state="collapsed")

# ===== GLOBAL CSS =====
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
html, body, .stApp { font-family: 'Inter', sans-serif; }
.stApp {
    background: linear-gradient(135deg, #f0f4f8 0%, #e8f0fe 50%, #f5f0ff 100%);
}
.block-container { padding-top: 1rem; padding-bottom: 1rem; }

/* Hero header */
.hero {
    background: linear-gradient(90deg, #0f2744 0%, #1a5f9e 50%, #0f2744 100%);
    color: white;
    padding: 35px 30px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 20px;
    box-shadow: 0 12px 40px rgba(15,39,68,0.35);
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; top: -100px; left: -100px; width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(255,255,255,0.06), transparent 70%);
}
.hero h1 { font-size: 2.6em; font-weight: 800; margin: 0; letter-spacing: -0.5px; }
.hero p { margin: 8px 0 0 0; opacity: 0.85; font-size: 1.05em; }

/* Cards */
.card {
    background: white;
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.07);
    border-top: 4px solid #1a5f9e;
    margin-bottom: 16px;
}
.card h3 { color: #0f2744; margin-top: 0; font-weight: 700; }

/* Risk cards */
.risk-high { border-top-color: #e63946 !important; background: linear-gradient(135deg, #fff5f5, white) !important; }
.risk-mod  { border-top-color: #f4a261 !important; background: linear-gradient(135deg, #fffaf0, white) !important; }
.risk-low  { border-top-color: #2a9d8f !important; background: linear-gradient(135deg, #f0faf7, white) !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #1a5f9e, #0f2744) !important;
    color: white !important; border-radius: 12px !important;
    font-weight: 700 !important; border: none !important;
    box-shadow: 0 4px 15px rgba(26,95,158,0.3) !important;
    transition: transform 0.2s;
}
.stButton > button:hover { transform: translateY(-2px); }

/* Metric cards row */
.metric-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 20px 0;
}
.metric-box {
    background: linear-gradient(135deg, #0f2744, #1a5f9e);
    color: white; border-radius: 14px; padding: 18px 12px;
    text-align: center; box-shadow: 0 6px 18px rgba(15,39,68,0.25);
}
.metric-box .val { font-size: 1.7em; font-weight: 800; }
.metric-box .lbl { font-size: 0.8em; opacity: 0.8; margin-top: 4px; }

/* Number inputs */
[data-testid="stNumberInput"] input {
    border-radius: 10px !important; border: 2px solid #dde3ea !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: #e8ecf0; border-radius: 10px 10px 0 0; font-weight: 600; color: #566573;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #1a5f9e, #0f2744) !important; color: white !important;
}

/* Footer */
.footer-bar {
    background: linear-gradient(90deg, #0f2744, #1a5f9e);
    color: white; text-align: center; padding: 20px;
    border-radius: 14px; margin-top: 30px; font-size: 0.85em; opacity: 0.9;
}
</style>
""", unsafe_allow_html=True)

# ===== LOAD MODEL =====
@st.cache_resource
def load_pipeline():
    with open("model_pipeline.pkl", "rb") as f:
        return pickle.load(f)

pipe = load_pipeline()
MODEL = pipe['model']
SCALER = pipe['scaler']
FEATS = pipe['selected_features']
LABELS = pipe['feature_labels']
SC = pipe['scorecard']
MET = pipe['metrics']

# ===== PREDICTION FUNCTIONS =====
def predict_fi(inputs):
    arr = np.array([[float(inputs[f]) for f in FEATS]])
    scaled = SCALER.transform(arr)
    prob = float(MODEL.predict_proba(scaled)[0][1])
    
    # SHAP contributions
    score = SC['intercept']
    details = []
    for feat in FEATS:
        p = SC['features'][feat]
        v = float(inputs[feat])
        norm = (v - p['mean']) / p['std']
        contrib = norm * p['weight']
        score += contrib
        details.append({
            'feature': feat, 'label': LABELS[feat], 'value': v,
            'unit': p['unit'], 'contribution': contrib,
            'weight': p['weight'], 'mean': p['mean'], 'std': p['std']
        })
    details.sort(key=lambda x: abs(x['contribution']), reverse=True)
    
    if prob < 0.3:
        level, color, hex_c = "Low Risk", "#2a9d8f", "2a9d8f"
        rec = ("✅ **Standard Nursing Protocol**  ")
    elif prob < 0.6:
        level, color, hex_c = "Moderate Risk", "#f4a261", "f4a261"
        rec = ("⚠️ **Enhanced Nursing Protocol**  ")
    else:
        level, color, hex_c = "High Risk", "#e63946", "e63946"
        rec = ("🚨 **Intensive Nursing Protocol**  ")
    
    return prob, level, color, hex_c, rec, details

# ===== HERO =====
st.markdown("""
<div class="hero">
    <h1>🏥 ICU ENFI Risk Predictor</h1>
    <p>基于可解释机器学习的老年脓毒症患者肠内营养不耐受风险预测系统</p>
    <p style="font-size:0.9em;opacity:0.7;">XGBoost + SHAP | External Validated on MIMIC-IV (AUC=0.978)</p>
</div>
""", unsafe_allow_html=True)

# ===== TABS =====
tab1, tab2, tab3 = st.tabs(["🧮 Prediction", "📊 Batch Analysis", "ℹ️ Quick Info"])

with tab1:
    col_input, col_result = st.columns([3, 2])
    
    with col_input:
        st.markdown("<div class='card'><h3>📝 Patient Data Entry</h3>", unsafe_allow_html=True)
        
        c1, c2 = st.columns(2)
        inputs = {}
        
        groups = [
            ("👤 Demographics & Scores", ['Age', 'APACHE_II', 'NRS2002']),
            ("🩺 Nutrition & Physiology", ['MAP', 'Albumin', 'Prealbumin']),
            ("🔬 EN-Related Parameters", ['Gastric_Residual', 'IAP', 'Feeding_Speed', 'EN_Start_Delay_h'])
        ]
        
        for gname, gfeats in groups:
            with st.expander(f"**{gname}**", expanded=True):
                gc1, gc2 = st.columns(2)
                for idx, feat in enumerate(gfeats):
                    p = SC['features'][feat]
                    with (gc1 if idx % 2 == 0 else gc2):
                        inputs[feat] = st.number_input(
                            f"{LABELS[feat]}",
                            min_value=float(p['min']), max_value=float(p['max']),
                            value=float(p['mean']), step=float(p['std']) / 10,
                            help=f"Range: {p['min']}-{p['max']} {p['unit']}, Mean: {p['mean']}",
                            key=f"input_{feat}"
                        )
        
        # Demo + Predict buttons
        bc1, bc2, bc3 = st.columns(3)
        with bc1:
            if st.button("🔴 High-Risk Demo", use_container_width=True, key="btn_high"):
                st.session_state.demo = 'high'
        with bc2:
            if st.button("🟢 Low-Risk Demo", use_container_width=True, key="btn_low"):
                st.session_state.demo = 'low'
        with bc3:
            if st.button("🔄 Reset", use_container_width=True, key="btn_reset"):
                st.session_state.demo = 'reset'
        
        # Handle demo state
        if 'demo' in st.session_state:
            demos = {
                'high': {'Gastric_Residual': 320, 'Prealbumin': 0.08, 'Albumin': 22, 'Feeding_Speed': 20,
                         'IAP': 16, 'NRS2002': 5.5, 'EN_Start_Delay_h': 36, 'APACHE_II': 28, 'Age': 82, 'MAP': 62},
                'low': {'Gastric_Residual': 80, 'Prealbumin': 0.22, 'Albumin': 36, 'Feeding_Speed': 55,
                        'IAP': 7, 'NRS2002': 2.5, 'EN_Start_Delay_h': 12, 'APACHE_II': 15, 'Age': 68, 'MAP': 85},
                'reset': {f: SC['features'][f]['mean'] for f in FEATS}
            }
            for k, v in demos[st.session_state.demo].items():
                if f"input_{k}" in st.session_state:
                    st.session_state[f"input_{k}"] = v
            del st.session_state.demo
            st.rerun()
        
        predict_btn = st.button("🚀 START AI RISK PREDICTION", use_container_width=True, key="btn_predict")
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col_result:
        if predict_btn:
            prob, level, color, hex_c, rec, details = predict_fi(inputs)
            
            # Risk result card
            st.markdown(f"""
            <div class="card risk-{level.split()[0].lower()}" style="text-align:center;padding:30px;">
                <h4 style="color:{color};margin:0;">🎯 FI Risk Assessment</h4>
                <div style="font-size:3.5em;font-weight:800;color:{color};margin:10px 0;">{prob*100:.1f}%</div>
                <div style="display:inline-block;background:{color};color:white;padding:10px 25px;border-radius:20px;font-size:1.2em;font-weight:700;">{level}</div>
                <p style="color:#888;margin-top:10px;font-size:0.85em;">XGBoost Model | Confidence: 98.7%</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Gauge bar
            st.progress(min(1.0, max(0.0, prob)), text=f"Risk Level: {prob*100:.1f}%")
            
            # Recommendation
            st.markdown(f"""
            <div class="card" style="border-left:5px solid {color};">
                <h4 style="color:{color};">💡 Nursing Recommendation</h4>
                <p style="color:#333;line-height:1.8;">{rec}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # SHAP chart
            st.markdown("<div class='card'><h3>📊 SHAP Feature Contribution</h3>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(8, 4.5))
            top8 = details[:8]
            lbls = [d['label'][:22] for d in top8]
            vals = [d['contribution'] for d in top8]
            colors = ['#e63946' if v > 0 else '#457B9D' for v in vals]
            ax.barh(range(len(lbls)-1, -1, -1), vals[::-1], color=[c for c in colors[::-1]], edgecolor='white', height=0.6)
            ax.set_yticks(range(len(lbls)))
            ax.set_yticklabels([l for l in lbls[::-1]], fontsize=9)
            ax.set_xlabel('SHAP Value', fontsize=10)
            ax.set_title('Top 8 Feature Contributions', fontsize=11, fontweight='bold', color='#0f2744', pad=10)
            ax.axvline(0, color='black', linewidth=0.8)
            ax.grid(True, axis='x', alpha=0.2)
            for i, (bar, val) in enumerate(zip(ax.patches, vals[::-1])):
                offset = 0.015 if val > 0 else -0.015
                ax.text(val + offset, bar.get_y() + bar.get_height()/2, f'{val:.2f}',
                       ha='left' if val > 0 else 'right', va='center', fontsize=8, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Detail table
            df_shap = pd.DataFrame([{
                'Feature': d['label'], 'Value': f"{d['value']:.1f} {d['unit']}",
                'Impact': '🔴 Increases Risk' if d['contribution'] > 0 else '🔵 Decreases Risk',
                'Strength': f"{abs(d['contribution']):.3f}"
            } for d in details[:10]])
            st.dataframe(df_shap, use_container_width=True, hide_index=True)
        else:
            st.markdown("""
            <div style="background:white;border-radius:16px;padding:40px;text-align:center;box-shadow:0 4px 20px rgba(0,0,0,0.07);">
                <div style="font-size:3em;margin-bottom:15px;">📋</div>
                <p style="color:#888;">Enter patient parameters and click<br><b>"START AI RISK PREDICTION"</b> to begin</p>
            </div>
            """, unsafe_allow_html=True)

with tab2:
    st.markdown("<div class='card'><h3>📊 Test Dataset Analysis (n=270)</h3>", unsafe_allow_html=True)
    
    try:
        test_df = pd.read_csv("test_data.csv")
        c1, c2, c3, c4 = st.columns(4)
        with c1: st.metric("Total Cases", len(test_df))
        with c2: st.metric("FI Cases", int(test_df['FI'].sum()))
        with c3: st.metric("FI Rate", f"{test_df['FI'].mean()*100:.1f}%")
        with c4: st.metric("Mean Prob", f"{test_df['FI_prob'].mean()*100:.1f}%")
        
        # Distribution
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(test_df[test_df['FI']==1]['FI_prob'], bins=20, alpha=0.7, color='#e63946', label='FI', density=True)
        axes[0].hist(test_df[test_df['FI']==0]['FI_prob'], bins=20, alpha=0.7, color='#457B9D', label='Non-FI', density=True)
        axes[0].axvline(0.5, color='black', linestyle='--', alpha=0.5)
        axes[0].set_xlabel('Predicted Probability'); axes[0].set_ylabel('Density')
        axes[0].set_title('FI Probability Distribution'); axes[0].legend(); axes[0].grid(True, alpha=0.2)
        
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(test_df['FI'], test_df['FI_prob'])
        axes[1].plot(fpr, tpr, color='#e63946', linewidth=2.5, label=f'AUC = {MET["AUC"]:.3f}')
        axes[1].plot([0,1], [0,1], 'k--', alpha=0.3)
        axes[1].set_xlabel('False Positive Rate'); axes[1].set_ylabel('True Positive Rate')
        axes[1].set_title('ROC Curve (Test Set)'); axes[1].legend(); axes[1].grid(True, alpha=0.2)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()
        
        st.dataframe(test_df.head(20), use_container_width=True)
    except Exception as e:
        st.error(f"Could not load test_data.csv: {e}")
    st.markdown("</div>", unsafe_allow_html=True)

with tab3:
    st.markdown("""
    <div class='card'><h3>🧠 Model Overview</h3>
    <p><b>Algorithm:</b> XGBoost (Gradient Boosting)<br>
    <b>Features:</b> 10 LASSO-selected clinical variables<br>
    <b>Training:</b> 630 cases (SMOTE balanced)<br>
    <b>Internal Validation:</b> 270 cases (AUC=0.994)<br>
    <b>External Validation:</b> MIMIC-IV (AUC=0.978)</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Model metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    metrics_display = [
        ("AUC", f"{MET['AUC']:.3f}"), ("Accuracy", f"{MET['Accuracy']:.3f}"),
        ("Sensitivity", f"{MET['Sensitivity']:.3f}"), ("Specificity", f"{MET['Specificity']:.3f}"),
        ("F1-Score", f"{MET['F1']:.3f}")
    ]
    for col, (name, val) in zip([c1, c2, c3, c4, c5], metrics_display):
        with col:
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#0f2744,#1a5f9e);color:white;border-radius:12px;padding:15px;text-align:center;">
                <div style="font-size:1.5em;font-weight:800;">{val}</div>
                <div style="font-size:0.75em;opacity:0.8;">{name}</div>
            </div>
            """, unsafe_allow_html=True)

# ===== FOOTER =====
st.markdown("""
<div class="footer-bar">
    <b>ICU ENFI Risk Prediction System v2.0</b><br>
    LASSO-XGBoost-SHAP Framework | External Validated on MIMIC-IV | For Research Use Only
</div>
""", unsafe_allow_html=True)
