import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
import nltk
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Download stopwords quietly
nltk.download('stopwords', quiet=True)

# ================= LOAD MODEL & DATA =================
@st.cache_resource
def load_model_and_vectorizer():
    """Load model and vectorizer with caching for better performance"""
    try:
        model = joblib.load("models/ensemble_model.pkl")
        vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
        return model, vectorizer
    except FileNotFoundError as e:
        st.error(f"Model files not found: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()

model, vectorizer = load_model_and_vectorizer()

# ================= TEXT PROCESSING =================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_stopwords(text):
    stop_words = set(stopwords.words('english'))
    words = text.split()
    return " ".join([w for w in words if w not in stop_words])

def preprocess_input(text):
    return remove_stopwords(clean_text(text))

# ================= PREDICTION =================
def predict_job(text):
    """Predict if a job posting is fake or real"""
    if not text or len(text.strip()) < 50:
        # Too short to be a real job posting
        return "INSUFFICIENT_DATA", 0.0, "", None, [0.0, 0.0]
    
    # Check for obvious scam indicators - comprehensive list
    text_lower = text.lower()
    
    # High-risk scam keywords (instant red flags)
    high_risk_keywords = [
        'pay training deposit', 'training deposit', 'refundable deposit',
        'pay upfront', 'send money', 'registration fee', 'processing fee',
        'guaranteed income', 'guaranteed salary', 'guaranteed earnings',
        'no interview required', 'no interview needed',
        'via telegram', 'via whatsapp', 'register via telegram',
        'daily payment', 'daily payments', 'instant payment',
        'work from home guaranteed', 'easy money', 'quick money',
        'cryptocurrency investment', 'bitcoin investment',
        'mlm', 'pyramid scheme', 'multi level marketing'
    ]
    
    # Medium-risk keywords (suspicious patterns)
    medium_risk_keywords = [
        'data entry', 'copy paste', 'simple typing',
        'no experience required', 'no experience needed',
        'work from home', 'remote work opportunity',
        'unlimited earning', 'high salary', 'earn from home',
        'part time income', 'extra income', 'side income',
        'join now', 'apply now', 'limited slots',
        'urgently required', 'urgent hiring', 'immediate joining'
    ]
    
    # Pattern detection for fake jobs
    high_risk_score = sum(1 for keyword in high_risk_keywords if keyword in text_lower)
    medium_risk_score = sum(1 for keyword in medium_risk_keywords if keyword in text_lower)
    
    # Check for salary patterns that are suspicious
    import re
    suspicious_salary_patterns = [
        r'₹\d+,?\d*\s*/\s*month\s+guaranteed',
        r'\$\d+,?\d*\s*/\s*month\s+guaranteed',
        r'get\s+₹\d+',
        r'earn\s+₹\d+',
        r'\d+\s*lakh.*guaranteed'
    ]
    salary_red_flags = sum(1 for pattern in suspicious_salary_patterns if re.search(pattern, text_lower))
    
    # Check for third-party company mentions (common in scams)
    third_party_indicators = ['via third party', 'third party', '(via ', 'outsourcing company']
    third_party_score = sum(1 for indicator in third_party_indicators if indicator in text_lower)
    
    processed = preprocess_input(text)
    
    # Check if processed text has meaningful content
    if len(processed.split()) < 10:
        return "INSUFFICIENT_DATA", 0.0, processed, None, [0.0, 0.0]
    
    vec = vectorizer.transform([processed])
    proba = model.predict_proba(vec)[0]
    p_real, p_fake = proba[0], proba[1]

    # Calculate total scam score with weighted importance
    total_scam_score = (high_risk_score * 3) + (medium_risk_score * 1.5) + (salary_red_flags * 2) + (third_party_score * 1)
    
    # Adjust prediction based on scam indicators
    if high_risk_score >= 1:
        # Even 1 high-risk keyword is a major red flag
        p_fake = min(p_fake + 0.35, 0.98)
        p_real = 1 - p_fake
        proba = [p_real, p_fake]
    elif total_scam_score >= 3:
        # Multiple medium-risk indicators
        p_fake = min(p_fake + (total_scam_score * 0.08), 0.95)
        p_real = 1 - p_fake
        proba = [p_real, p_fake]
    
    # Adaptive threshold - lower for better fake detection
    if p_fake > 0.30:
        return "FAKE", p_fake, processed, vec, proba
    else:
        return "REAL", p_real, processed, vec, proba

# ================= EXPLAINABILITY =================
def explain_prediction(processed_text, vec):
    """Extract top contributing features from the prediction"""
    try:
        lr = model.named_estimators_["lr"]
        feature_names = vectorizer.get_feature_names_out()
        coefs = lr.coef_[0]
        indices = vec.nonzero()[1]

        if len(indices) == 0:
            return None

        contributions = [
            (feature_names[idx], coefs[idx] * vec[0, idx])
            for idx in indices
        ]
        
        contributions = sorted(contributions, key=lambda x: abs(x[1]), reverse=True)[:10]
        return pd.DataFrame(contributions, columns=["Keyword", "Impact Score"])
    except Exception as e:
        st.warning(f"Could not generate explanation: {e}")
        return None

# ================= LOAD METRICS =================
@st.cache_data
def load_metrics():
    """Load model metrics with caching"""
    try:
        with open("models/metrics.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        st.error("metrics.json is corrupted")
        return None

# ================= PROFESSIONAL UI =================
st.set_page_config(
    page_title="Intelligent Fraud Job Classification System",
    page_icon="🛡",
    layout="wide",
)

# Custom CSS
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
}
.big-title {
    font-size: 42px;
    font-weight: 700;
}
.sub-title {
    font-size: 18px;
    color: #cfd8dc;
}
.metric-box {
    background: rgba(255,255,255,0.05);
    padding: 15px;
    border-radius: 12px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">🛡 Intelligent Fraud Job Classification System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">For Online Recruitment Platforms | NLP + Ensemble ML</div><br>', unsafe_allow_html=True)

mode = st.sidebar.selectbox("Navigation", ["🔍 Detector", "📊 Analytics"])

# ================= DETECTOR MODE =================
if mode == "🔍 Detector":
    col1, col2 = st.columns([2, 1])

    # Session state to store probabilities safely
    if "real_prob" not in st.session_state:
        st.session_state.real_prob = 0.0
        st.session_state.fake_prob = 0.0

    with col1:
        st.markdown("### 📄 Paste Job Description")
        job_text = st.text_area("", height=220, placeholder="Paste the job description here...")

        if st.button("Analyze Job Post", use_container_width=True):
            if job_text.strip() == "":
                st.warning("Please enter a job description.")
            else:
                label, confidence, processed, vec, proba = predict_job(job_text)

                if label == "INSUFFICIENT_DATA":
                    st.warning("⚠️ Insufficient data. Please provide a more detailed job description (at least 50 characters).")
                    st.session_state.real_prob = 0.0
                    st.session_state.fake_prob = 0.0
                else:
                    # Store probabilities
                    st.session_state.real_prob = proba[0] * 100
                    st.session_state.fake_prob = proba[1] * 100

                    if label == "FAKE":
                        st.error(f"🚨 FAKE JOB DETECTED  |  Confidence: {round(confidence*100,2)}%")
                    else:
                        st.success(f"✅ REAL JOB  |  Confidence: {round(confidence*100,2)}%")

                    st.markdown("---")
                    st.markdown("#### 💡 Explainable AI (Top Influencing Words)")
                    exp_df = explain_prediction(processed, vec)

                    if exp_df is not None:
                        st.dataframe(exp_df, use_container_width=True)
                    else:
                        st.info("Not enough data to explain this prediction.")

    with col2:
        st.markdown("### 📈 Prediction Visuals")

        real_prob = st.session_state.real_prob
        fake_prob = st.session_state.fake_prob

        # Animated progress bars
        st.markdown("#### ✅ Real Job Confidence")
        st.progress(real_prob / 100)
        st.write(f"{round(real_prob,2)}%")

        st.markdown("#### 🚨 Fake Job Confidence")
        st.progress(fake_prob / 100)
        st.write(f"{round(fake_prob,2)}%")

        # Gauge Speedometer
        st.markdown("#### 🎯 Risk Speedometer")

        gauge_fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=fake_prob,
                title={'text': "Fake Job Risk Level (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "red"},
                    'steps': [
                        {'range': [0, 30], 'color': "#2ecc71"},
                        {'range': [30, 70], 'color': "#f1c40f"},
                        {'range': [70, 100], 'color': "#e74c3c"}
                    ],
                }
            )
        )
        st.plotly_chart(gauge_fig, use_container_width=True)

# ================= ANALYTICS MODE =================
elif mode == "📊 Analytics":
    metrics = load_metrics()

    if metrics is None:
        st.warning("⚠️ metrics.json not found. Please retrain the model.")
    else:
        try:
            data = metrics["ensemble"]

            st.markdown("## 📊 Model Performance Dashboard")
            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Accuracy", f"{round(data['accuracy']*100,2)}%")
            col2.metric("Precision", f"{round(data['precision']*100,2)}%")
            col3.metric("Recall", f"{round(data['recall']*100,2)}%")
            col4.metric("F1 Score", f"{round(data['f1_score']*100,2)}%")

            st.markdown("### 🔢 Confusion Matrix")
            conf_df = pd.DataFrame(
                data["confusion_matrix"], 
                columns=["Pred Real", "Pred Fake"], 
                index=["Actual Real", "Actual Fake"]
            )
            st.dataframe(conf_df, use_container_width=True)

            st.markdown("### 📜 Classification Report")
            st.json(data["classification_report"])

            # Visual Chart
            st.markdown("### 📊 Metric Visualization")
            chart_df = pd.DataFrame({
                "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
                "Value": [data['accuracy'], data['precision'], data['recall'], data['f1_score']]
            })
            fig = px.bar(
                chart_df, 
                x="Metric", 
                y="Value", 
                text_auto=True,
                color="Value",
                color_continuous_scale="Blues"
            )
            fig.update_layout(yaxis_range=[0, 1])
            st.plotly_chart(fig, use_container_width=True)
        except KeyError as e:
            st.error(f"Missing key in metrics data: {e}")
