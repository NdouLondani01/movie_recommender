from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

from database import init_db, save_feedback, get_user_feedback
from recommender import load_movies, load_ratings, build_embeddings, hybrid_recommend

app = FastAPI(title="Movie Recommender API")

ratings = load_ratings()
movies = load_movies()
embeddings = build_embeddings(movies)

init_db()


class RecommendRequest(BaseModel):
    user_id: int
    liked_movie: str
    top_n: int = 10


class FeedbackRequest(BaseModel):
    user_id: int
    movie_title: str
    feedback: int  # 1=like, -1=dislike


@app.get("/movies")
def get_movies():
    return sorted(movies["title"].unique().tolist())


@app.post("/recommend")
def recommend(req: RecommendRequest):
    feedback = get_user_feedback(req.user_id)

    recs = hybrid_recommend(
        user_id=req.user_id,
        liked_title=req.liked_movie,
        ratings_df=ratings,
        movies_df=movies,
        embeddings=embeddings,
        feedback_dict=feedback,
        top_n=req.top_n
    )

    return {"recommendations": recs}


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    save_feedback(req.user_id, req.movie_title, req.feedback)
    return {"status": "saved"}

