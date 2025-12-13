import streamlit as st
import joblib

# ===============================
# Load Model + Vectorizer
# ===============================
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.joblib")
    vectorizer = joblib.load("vectorizer.joblib")
    return model, vectorizer

model, vectorizer = load_artifacts()

# ===============================
# Predict Function
# ===============================
def predict(text):
    text_vec = vectorizer.transform([text])
    return model.predict(text_vec)[0]

# ===============================
# GLOBAL PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Emotion Detection AI",
    page_icon="🎭",
    layout="centered"
)

# ===============================
# ADVANCED CSS (Premium Look)
# ===============================
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.main {
    background: linear-gradient(135deg, #f5f7fa, #c3cfe2);
}

.title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(90deg, #ff512f, #dd2476);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #444;
    margin-bottom: 30px;
}

.card {
    background: #ffffff;
    padding: 30px;
    border-radius: 18px;
    box-shadow: 0 12px 30px rgba(0,0,0,0.12);
}

textarea {
    border-radius: 14px !important;
    font-size: 16px !important;
}

.stButton > button {
    background: linear-gradient(90deg, #ff512f, #dd2476);
    color: white;
    font-size: 18px;
    font-weight: 600;
    border-radius: 14px;
    padding: 12px;
    border: none;
    transition: all 0.3s ease-in-out;
}

.stButton > button:hover {
    transform: scale(1.03);
    box-shadow: 0 8px 20px rgba(221,36,118,0.4);
}

.result-box {
    margin-top: 25px;
    padding: 18px;
    border-radius: 14px;
    background: linear-gradient(135deg, #fdfbfb, #ebedee);
    text-align: center;
}

.result-text {
    font-size: 24px;
    font-weight: 700;
    color: #6f42c1;
}

.footer {
    margin-top: 40px;
    text-align: center;
    font-size: 14px;
    color: #555;
}

</style>
""", unsafe_allow_html=True)

# ===============================
# HEADER
# ===============================
st.markdown('<div class="title">🎭 Emotion Detection AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Leverage Natural Language Processing to identify emotions in text with machine-learning precision.</div>',
    unsafe_allow_html=True
)

# ===============================
# MAIN CARD
# ===============================
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)

    user_input = st.text_area(
        "📝 Enter your text",
        height=160,
        placeholder="Example: I feel incredibly motivated and excited about my future..."
    )

    if st.button("🔍 Analyze Emotion", use_container_width=True):
        if user_input.strip() == "":
            st.warning("Please provide valid text for analysis.")
        else:
            result = predict(user_input)

            st.markdown('<div class="result-box">', unsafe_allow_html=True)
            st.markdown(
                f'<div class="result-text">Detected Emotion: {result}</div>',
                unsafe_allow_html=True
            )
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ===============================
# FOOTER
# ===============================
st.markdown("""
<div class="footer">
    Built with ❤️ using Streamlit & Machine Learning<br>
    Designed for clarity, performance, and real-world demos
</div>
""", unsafe_allow_html=True)

