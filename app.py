"""
Iris Flower Species Classifier - Beautiful Streamlit App
"""
import streamlit as st
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris
import joblib
import os

# Page config
st.set_page_config(page_title="Iris Flower Classifier", page_icon="🌸", layout="centered")

# Custom CSS for beautiful UI
st.markdown("""
<style>
    /* Main header styling */
    .main-header {
        text-align: center;
        padding: 30px 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        margin-bottom: 30px;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.4);
    }
    
    .main-header h1 {
        color: white !important;
        font-size: 2.8rem !important;
        margin: 0 !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    /* Section headers */
    .section-header {
        padding: 15px 25px;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    
    .section-header h2 {
        color: white !important;
        margin: 0 !important;
        font-size: 1.5rem !important;
    }
    
    /* Result box styling */
    .result-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin: 20px 0;
        box-shadow: 0 10px 30px rgba(17, 153, 142, 0.4);
    }
    
    .result-box h3 {
        color: white !important;
        font-size: 2rem !important;
        margin: 0 0 10px 0 !important;
    }
    
    .result-box p {
        color: rgba(255,255,255,0.95) !important;
        font-size: 1.2rem !important;
        margin: 5px 0 !important;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        color: white;
    }
    
    .metric-card .label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    
    .metric-card .value {
        font-size: 1.4rem;
        font-weight: bold;
        margin-top: 5px;
    }
</style>
""", unsafe_allow_html=True)

# ===== HEADER =====
st.markdown("""
<div class="main-header">
    <h1>🌸 Iris Flower Classifier</h1>
</div>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    if os.path.exists('svm_model.pkl') and os.path.exists('scaler.pkl'):
        try:
            return joblib.load('svm_model.pkl'), joblib.load('scaler.pkl')
        except:
            pass
    
    iris = load_iris()
    scaler = StandardScaler()
    X = scaler.fit_transform(iris.data)
    model = SVC(kernel='rbf', probability=True)
    model.fit(X, iris.target)
    joblib.dump(model, 'svm_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    return model, scaler

model, scaler = load_model()

# ===== INPUT SECTION =====
st.markdown("""
<div class="section-header" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
    <h2>📥 Enter Measurements</h2>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input("Sepal Length (cm)", 0.0, 10.0, 5.8, 0.1)
    sepal_width = st.number_input("Sepal Width (cm)", 0.0, 10.0, 3.0, 0.1)

with col2:
    petal_length = st.number_input("Petal Length (cm)", 0.0, 10.0, 3.9, 0.1)
    petal_width = st.number_input("Petal Width (cm)", 0.0, 10.0, 1.2, 0.1)

features = [sepal_length, sepal_width, petal_length, petal_width]

# Predict button
predict_btn = st.button("🔮 Predict Flower Species", type="primary")

# ===== OUTPUT SECTION =====
if predict_btn:
    with st.spinner('🔮 Analyzing...'):
        X_scaled = scaler.transform([features])
        prediction = model.predict(X_scaled)[0]
        probabilities = model.predict_proba(X_scaled)[0]
        confidence = max(probabilities) * 100
        
        flower_names = ['🌼 Iris Setosa', '🌺 Iris Versicolor', '🌹 Iris Virginica']
        flower_desc = [
            'Small flower with small sepals and petals',
            'Medium-sized flower with moderate measurements',
            'Larger flower with longer sepals and petals'
        ]
        
        # Result header
        st.markdown("""
        <div class="section-header" style="background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);">
            <h2>📤 Prediction Result</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Result card
        st.markdown(f"""
        <div class="result-box">
            <h3>✅ {flower_names[prediction]}</h3>
            <p>🎯 Confidence: {confidence:.1f}%</p>
            <p>{flower_desc[prediction]}</p>
        </div>
        """, unsafe_allow_html=True)



