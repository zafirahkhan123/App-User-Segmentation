import streamlit as st
import numpy as np
import joblib
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans  # Assuming the model is KMeans; adjust if different

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="App User Segmentation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- Enhanced Professional Styling ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(
        180deg,
        #f8fafc 0%,
        #e2e8f0 45%,
        #f8fafc 100%
    );
    font-family: 'Inter', sans-serif;
}

.block-container {
    padding: 3rem 4rem;
    max-width: 1200px;
}

.section-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 32px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    margin-bottom: 24px;
}

.section-title {
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 20px;
    color: #1e293b;
    border-bottom: 2px solid #3b82f6;
    padding-bottom: 8px;
}

.stButton > button {
    background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
    color: white;
    padding: 0.75rem 2.5rem;
    border-radius: 12px;
    border: none;
    font-weight: 600;
    font-size: 16px;
    transition: all 0.3s ease;
    box-shadow: 0 4px 14px 0 rgba(59, 130, 246, 0.39);
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(59, 130, 246, 0.5);
}

.result-card {
    background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
    border: 1px solid #f59e0b;
    border-radius: 16px;
    padding: 24px;
    margin-top: 24px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
}

.result-title {
    font-size: 24px;
    font-weight: 700;
    color: #92400e;
    margin-bottom: 8px;
}

.result-caption {
    font-size: 16px;
    color: #78350f;
}

.input-field {
    margin-bottom: 16px;
}

.footer {
    text-align: center;
    color: #64748b;
    margin-top: 40px;
    font-size: 14px;
}

.sidebar-content {
    padding: 20px;
    background: #ffffff;
    border-radius: 12px;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
}

.chart-container {
    margin-top: 24px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Load Model ----------------
@st.cache_resource
def load_model():
    try:
        return joblib.load("kmeans_model.joblib")
    except FileNotFoundError:
        st.error("Model file 'kmeans_model.joblib' not found. Please ensure the model is available.")
        return None

model = load_model()

# ---------------- Sidebar for Additional Info ----------------
with st.sidebar:
    st.markdown("<div class='sidebar-content'>", unsafe_allow_html=True)
    st.markdown("## About This Tool")
    st.markdown("This app uses machine learning to segment app users based on engagement signals. Enter app details and metrics to predict the user segment.")
    st.markdown("### Model Details")
    st.markdown("- **Algorithm**: K-Means Clustering")
    st.markdown("- **Features**: Rating, Reviews, Size, Installs, Price")
    st.markdown("- **Clusters**: 3 (Low, Moderate, High Engagement)")
    st.markdown("### Tips")
    st.markdown("- Ensure inputs are realistic for accurate predictions.")
    st.markdown("- Clustering works best with multiple data points; single predictions are approximated.")
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- Header ----------------
st.markdown("# 📊 App User Segmentation")
st.markdown("### Machine Learning–Driven Clustering for App Engagement Insights")
st.caption("Analyze your app's user base and uncover engagement patterns with AI-powered segmentation.")

st.divider()

# ---------------- Main Layout ----------------
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>📱 Application Profile</div>", unsafe_allow_html=True)
    
    with st.container():
        App = st.text_input("App Name", "App A", key="app_name", help="Enter the name of your app.")
        Category = st.text_input("Category", "Game", key="category", help="e.g., Game, Productivity")
        Type = st.selectbox("Application Type", ["Free", "Paid"], key="type", help="Select if the app is free or paid.")
        Content_Rating = st.selectbox("Content Rating", ["Everyone", "Teen", "Mature 17+"], key="rating", help="Age-appropriate content rating.")
        Genres = st.text_input("Genres", "Action", key="genres", help="Comma-separated genres, e.g., Action, Adventure.")
    
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>📈 Engagement Signals</div>", unsafe_allow_html=True)
    
    with st.container():
        Rating = st.slider("Rating", 1.0, 5.0, 4.0, step=0.1, key="rating_slider", help="Average user rating (1-5).")
        Reviews = st.number_input("Reviews", min_value=0, value=1000, step=1, key="reviews", help="Number of user reviews.")
        Size = st.number_input("App Size (MB)", min_value=0.0, value=50.0, step=0.1, key="size", help="Size of the app in MB.")
        Installs = st.number_input("Installs", min_value=0, value=100000, step=1000, key="installs", help="Number of installs.")
        Price = st.number_input("Price ($)", min_value=0.0, value=0.0, step=0.01, key="price", help="Price in USD (0 for free).")
    
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# ---------------- Prediction and Visualization ----------------
if st.button("🔍 Analyze User Segment"):
    if model is None:
        st.error("Model not loaded. Cannot perform analysis.")
    else:
        # Prepare input data
        X = np.array([[Rating, Reviews, Size, Installs, Price]])
        
        try:
            # For demonstration, we'll simulate clustering since single-point clustering isn't ideal
            # In a real scenario, you'd have a pre-fitted model or use batch data
            # Assuming the model is pre-fitted, we use predict instead of fit_predict
            cluster = model.predict(X)[0] if hasattr(model, 'predict') else model.fit_predict(X)[0]
            
            # Cluster interpretations
            cluster_info = {
                0: {"title": "Low Engagement Segment", "desc": "Limited retention and user interaction. Focus on improving user experience and marketing.", "color": "#ef4444"},
                1: {"title": "Moderate Engagement Segment", "desc": "Stable engagement with growth potential. Optimize features and user feedback.", "color": "#f59e0b"},
                2: {"title": "High Engagement Segment", "desc": "Strong retention and active user base. Leverage for monetization and expansion.", "color": "#10b981"}
            }
            
            info = cluster_info.get(cluster, {"title": "Unknown Segment", "desc": "Unable to classify.", "color": "#6b7280"})
            
            st.markdown(f"""
            <div class='result-card' style='border-left: 5px solid {info['color']};'>
                <div class='result-title'>{info['title']}</div>
                <div class='result-caption'>{info['desc']}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Visualization: Simple bar chart of input features
            features = ['Rating', 'Reviews', 'Size (MB)', 'Installs', 'Price ($)']
            values = [Rating, Reviews, Size, Installs, Price]
            df = pd.DataFrame({'Feature': features, 'Value': values})
            
            fig = px.bar(df, x='Feature', y='Value', title='Input Feature Overview', color='Feature', color_discrete_sequence=px.colors.qualitative.Set1)
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Value")
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Analysis failed: {str(e)}. Note: Clustering models typically require multiple data points for accurate results. This is a single-point approximation.")

# ---------------- Footer ----------------
st.markdown(
    "<div class='footer'>"
    "© 2023 App Analytics Suite | Built with Streamlit | Production-Grade Insights"
    "@MADE BY-ZAFIRAH KHAN"
    "</div>",
    unsafe_allow_html=True
)