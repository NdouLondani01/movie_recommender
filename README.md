# Movie Recommendation System (Hybrid + Embeddings + FastAPI)

A Netflix-style hybrid movie recommender built using:

- MovieLens 100k dataset
- Collaborative Filtering (User-based cosine similarity)
- Pretrained Embeddings (Sentence Transformers MiniLM)
- Hybrid scoring strategy
- Persistent feedback learning (SQLite)
- FastAPI backend API
- Streamlit frontend UI
- OMDb poster integration
- Docker deployment support

---

## Features

- Recommend movies based on user ID + liked movie
- Uses hybrid CF + semantic embeddings similarity
- Like/Dislike feedback is saved in SQLite database
- Disliked movies are removed permanently from future recommendations
- Liked movies are boosted strongly in ranking
- Poster fetching using OMDb API

---

## Run Locally (Windows)

### Create and activate virtual environment

```powershell
python -m venv venv
venv\Scripts\activate
