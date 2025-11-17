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
    prediction = model.predict(text_vec)[0]
    return prediction

# ===============================
# Custom CSS for BEAUTIFUL UI
# ===============================
st.markdown("""
    <style>
        .title {
            font-size: 38px;
            font-weight: 800;
            background: -webkit-linear-gradient(#ff6a00, #ee0979);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .sub {
            font-size: 18px;
            color: #555;
            margin-bottom: 20px;
        }
        .card {
            padding: 20px;
            border-radius: 15px;
            background-color: #ffffff;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            margin-top: 15px;
        }
        .result {
            font-size: 22px;
            font-weight: 700;
            color: #0d6efd;
        }
        textarea {
            border-radius: 12px !important;
        }
    </style>
""", unsafe_allow_html=True)

# ===============================
# Main UI
# ===============================
st.markdown('<h1 class="title">🎭 Emotion Detection App</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub">Enter text and let the model identify the emotion using NLP + Machine Learning.</p>', unsafe_allow_html=True)

# Input Section
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)

    user_input = st.text_area("📝 Your Text", height=150, placeholder="Type something...")

    if st.button("🔍 Analyze Emotion", use_container_width=True):
        if user_input.strip() == "":
            st.warning("⚠️ Please enter some text.")
        else:
            result = predict(user_input)

            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown(f'<p class="result">Predicted Emotion: <span style="color:#d63384;">{result}</span></p>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("""
    <br><center>
    Made with ❤️ using Streamlit & Machine Learning
    </center>
""")
