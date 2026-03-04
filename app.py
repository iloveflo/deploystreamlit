import streamlit as st
import pickle
import numpy as np
from sklearn.datasets import load_iris

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌸 Iris Flower Classifier",
    page_icon="🌺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #1a1a40 40%, #2d2b55 100%);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e1e3f 0%, #2d2b55 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] .stSlider label {
    color: #c4b5fd !important;
    font-weight: 500;
}

/* Cards */
.glass-card {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 20px;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.glass-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(124, 58, 237, 0.15);
}

/* Prediction badge */
.prediction-badge {
    display: inline-block;
    background: linear-gradient(135deg, #7c3aed, #a78bfa);
    color: white;
    font-size: 2rem;
    font-weight: 700;
    padding: 14px 36px;
    border-radius: 50px;
    letter-spacing: 1px;
    box-shadow: 0 4px 24px rgba(124, 58, 237, 0.35);
    animation: fadeIn 0.6s ease;
}

/* Probability bar */
.prob-container {
    margin-bottom: 14px;
}
.prob-label {
    display: flex;
    justify-content: space-between;
    color: #e2e8f0;
    font-size: 0.9rem;
    font-weight: 500;
    margin-bottom: 5px;
}
.prob-bar-bg {
    background: rgba(255,255,255,0.08);
    border-radius: 10px;
    height: 12px;
    overflow: hidden;
}
.prob-bar {
    height: 100%;
    border-radius: 10px;
    transition: width 0.6s ease;
}

/* Section labels */
.section-title {
    color: #c4b5fd;
    font-size: 0.85rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

/* Feature chip */
.feature-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(124, 58, 237, 0.15);
    border: 1px solid rgba(124, 58, 237, 0.3);
    color: #c4b5fd;
    padding: 8px 16px;
    border-radius: 50px;
    font-size: 0.85rem;
    font-weight: 500;
    margin: 4px;
}

/* Animations */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
.animate-in {
    animation: fadeIn 0.5s ease;
}

/* Header */
.app-header {
    text-align: center;
    padding: 10px 0 30px 0;
    animation: fadeIn 0.7s ease;
}
.app-header h1 {
    font-size: 2.5rem;
    font-weight: 700;
    background: linear-gradient(135deg, #c4b5fd, #7c3aed, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 6px;
}
.app-header p {
    color: #94a3b8;
    font-size: 1.05rem;
}

/* Info grid */
.info-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-top: 12px;
}
.info-item {
    background: rgba(124, 58, 237, 0.08);
    border: 1px solid rgba(124, 58, 237, 0.15);
    border-radius: 12px;
    padding: 18px;
    text-align: center;
}
.info-item .value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #a78bfa;
}
.info-item .label {
    color: #94a3b8;
    font-size: 0.8rem;
    margin-top: 4px;
}
</style>
""", unsafe_allow_html=True)

# ── Load data & model ────────────────────────────────────────────────────────
iris = load_iris()
clf = pickle.load(open('iris_model.pkl', 'rb'))

FLOWER_INFO = {
    "setosa": {
        "emoji": "🌼",
        "color": "#f472b6",
        "desc": "Cánh hoa nhỏ, dễ nhận biết – phổ biến nhất trong tự nhiên.",
    },
    "versicolor": {
        "emoji": "🌺",
        "color": "#a78bfa",
        "desc": "Cánh hoa trung bình, sắc tím – vẻ đẹp thanh nhã.",
    },
    "virginica": {
        "emoji": "🌸",
        "color": "#38bdf8",
        "desc": "Cánh hoa lớn, rực rỡ – loài hoa quý hiếm.",
    },
}

BAR_COLORS = ["#f472b6", "#a78bfa", "#38bdf8"]

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Tham số đầu vào")
    st.markdown("Điều chỉnh các thông số bên dưới để dự đoán loài hoa Iris.")
    st.markdown("---")

    sepal_length = st.slider("🌿 Chiều dài đài hoa (cm)", 4.0, 8.0, 5.4, 0.1)
    sepal_width  = st.slider("🌿 Chiều rộng đài hoa (cm)", 2.0, 4.5, 3.4, 0.1)
    petal_length = st.slider("🌸 Chiều dài cánh hoa (cm)", 1.0, 7.0, 1.3, 0.1)
    petal_width  = st.slider("🌸 Chiều rộng cánh hoa (cm)", 0.1, 2.5, 0.2, 0.1)

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#64748b; font-size:0.8rem;'>"
        "Iris Classifier &bull; Logistic Regression</p>",
        unsafe_allow_html=True,
    )

# ── Prediction ───────────────────────────────────────────────────────────────
features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
prediction = clf.predict(features)[0]
probabilities = clf.predict_proba(features)[0]
predicted_name = iris.target_names[prediction]
flower = FLOWER_INFO[predicted_name]

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="app-header">
        <h1>🌺 Iris Flower Classifier</h1>
        <p>Ứng dụng phân loại hoa Iris bằng Machine Learning</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Main Layout ──────────────────────────────────────────────────────────────
col_left, col_right = st.columns([5, 4], gap="large")

with col_left:
    # Prediction card
    st.markdown(
        f"""
        <div class="glass-card animate-in">
            <div class="section-title">Kết quả dự đoán</div>
            <div style="text-align:center; margin:20px 0 12px;">
                <span style="font-size:3.5rem;">{flower['emoji']}</span>
            </div>
            <div style="text-align:center;">
                <span class="prediction-badge">{predicted_name.capitalize()}</span>
            </div>
            <p style="text-align:center; color:#94a3b8; margin-top:16px; font-size:0.95rem;">
                {flower['desc']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Feature summary chips
    st.markdown(
        f"""
        <div class="glass-card animate-in" style="animation-delay:0.1s;">
            <div class="section-title">Thông số đầu vào</div>
            <div style="display:flex; flex-wrap:wrap; justify-content:center; gap:6px; margin-top:8px;">
                <span class="feature-chip">🌿 Đài dài: {sepal_length} cm</span>
                <span class="feature-chip">🌿 Đài rộng: {sepal_width} cm</span>
                <span class="feature-chip">🌸 Cánh dài: {petal_length} cm</span>
                <span class="feature-chip">🌸 Cánh rộng: {petal_width} cm</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_right:
    # Probability bars
    prob_bars_html = ""
    for i, name in enumerate(iris.target_names):
        pct = probabilities[i] * 100
        prob_bars_html += f"""
        <div class="prob-container">
            <div class="prob-label">
                <span>{FLOWER_INFO[name]['emoji']} {name.capitalize()}</span>
                <span>{pct:.1f}%</span>
            </div>
            <div class="prob-bar-bg">
                <div class="prob-bar" style="width:{pct}%; background:{BAR_COLORS[i]};"></div>
            </div>
        </div>
        """

    st.markdown(
        f"""
        <div class="glass-card animate-in" style="animation-delay:0.15s;">
            <div class="section-title">Xác suất dự đoán</div>
            {prob_bars_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Dataset info
    st.markdown(
        """
        <div class="glass-card animate-in" style="animation-delay:0.2s;">
            <div class="section-title">Thông tin Dataset</div>
            <div class="info-grid">
                <div class="info-item">
                    <div class="value">150</div>
                    <div class="label">Mẫu dữ liệu</div>
                </div>
                <div class="info-item">
                    <div class="value">4</div>
                    <div class="label">Đặc trưng</div>
                </div>
                <div class="info-item">
                    <div class="value">3</div>
                    <div class="label">Loài hoa</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )