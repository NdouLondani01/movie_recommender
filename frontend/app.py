import streamlit as st
import requests
import os

OMDB_API_KEY = os.getenv("OMDB_API_KEY")
BACKEND_URL = "http://127.0.0.1:8000"


@st.cache_data
def get_movies():
    res = requests.get(f"{BACKEND_URL}/movies")
    return res.json()


@st.cache_data
def get_poster(title):
    try:
        clean_title = title.split(" (")[0]
        url = f"http://www.omdbapi.com/?t={clean_title}&apikey={OMDB_API_KEY}"
        res = requests.get(url, timeout=5)
        data = res.json()

        if data.get("Response") == "True" and data.get("Poster") not in [None, "N/A"]:
            return data["Poster"]
    except:
        return None

    return None


def send_feedback(user_id, title, feedback):
    requests.post(
        f"{BACKEND_URL}/feedback",
        json={
            "user_id": user_id,
            "movie_title": title,
            "feedback": feedback
        }
    )


st.set_page_config(page_title="🎬 Movie Recommender", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for better styling
st.markdown("""
    <style>
        /* Main styling */
        .main-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 30px;
            border-radius: 10px;
            color: white;
            margin-bottom: 30px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        
        .main-header h1 {
            margin: 0;
            font-size: 2.5em;
        }
        
        .main-header p {
            margin: 10px 0 0 0;
            font-size: 1.1em;
            opacity: 0.9;
        }
        
        .movie-card {
            background: white;
            border-radius: 10px;
            padding: 20px;
            margin: 15px 0;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
            border-left: 4px solid #667eea;
            transition: all 0.3s ease;
        }
        
        .movie-card:hover {
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
            transform: translateY(-2px);
        }
        
        .movie-title {
            font-size: 1.3em;
            font-weight: bold;
            color: #333;
            margin: 0 0 10px 0;
        }
        
        .controls {
            display: flex;
            gap: 10px;
            margin-top: 10px;
        }
        
        /* Input styling */
        .stNumberInput, .stSelectbox {
            margin-bottom: 20px;
        }
        
        .input-section {
            background: #f8f9fa;
            padding: 25px;
            border-radius: 10px;
            margin-bottom: 30px;
            border: 1px solid #e0e0e0;
        }
        
        .recommendation-header {
            color: #667eea;
            font-size: 1.8em;
            margin-top: 30px;
            margin-bottom: 20px;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
        }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
    <div class="main-header">
        <h1>🎬 Movie Recommendation </h1>
        <p>✨ Hybrid recommender using Collaborative Filtering , Embeddings & Persistent Feedback</p>
    </div>
""", unsafe_allow_html=True)

movies = get_movies()

# Input Section
st.markdown('<div class="input-section">', unsafe_allow_html=True)

col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("### 👤 Select User")
    user_id = st.number_input("User ID", min_value=1, max_value=943, value=196, help="Choose a user ID (1-943)")

with col2:
    st.markdown("### 🎥 Pick a Movie You Like")
    liked_movie = st.selectbox("Select from catalog", movies, label_visibility="collapsed")

st.markdown('</div>', unsafe_allow_html=True)

# Recommendation Button
col1, col2, col3 = st.columns([1, 1, 2])
with col1:
    get_recs = st.button("🚀 Get Recommendations", use_container_width=True)

if get_recs:
    with st.spinner("🔍 Finding your perfect movies..."):
        res = requests.post(
            f"{BACKEND_URL}/recommend",
            json={
                "user_id": user_id,
                "liked_movie": liked_movie,
                "top_n": 10
            }
        )

        recs = res.json()["recommendations"]

        st.markdown('<div class="recommendation-header">⭐ Your Personalized Recommendations</div>', unsafe_allow_html=True)

        for idx, title in enumerate(recs, 1):
            with st.container():
                st.markdown(f'<div class="movie-card">', unsafe_allow_html=True)
                
                cols = st.columns([1, 3, 1.5])

                poster = get_poster(title)
                if poster:
                    cols[0].image(poster, width=100)
                else:
                    cols[0].markdown("🎬\n\n*No Poster*")

                cols[1].markdown(f'<div class="movie-title">#{idx} · {title}</div>', unsafe_allow_html=True)

                like_key = f"like_{user_id}_{title}"
                dislike_key = f"dislike_{user_id}_{title}"

                with cols[2]:
                    button_col1, button_col2 = st.columns(2)
                    
                    with button_col1:
                        if st.button("👍 Like", key=like_key, use_container_width=True):
                            send_feedback(user_id, title, 1)
                            st.success(f"✅ Saved Like: {title}")
                            st.rerun()

                    with button_col2:
                        if st.button("👎 Dislike", key=dislike_key, use_container_width=True):
                            send_feedback(user_id, title, -1)
                            st.warning(f"❌ Saved Dislike: {title}")
                            st.rerun()
                
                st.markdown('</div>', unsafe_allow_html=True)
