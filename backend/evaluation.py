import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from recommender import load_movies, load_ratings, build_embeddings, hybrid_recommend
from database import get_user_feedback, init_db


def precision_recall_at_k(recommended, relevant, k=10):
    recommended_k = recommended[:k]
    hits = len(set(recommended_k).intersection(set(relevant)))

    precision = hits / k
    recall = hits / len(relevant) if len(relevant) > 0 else 0

    return precision, recall


def run_evaluation():
    print("\n--- Loading dataset ---")
    ratings = load_ratings()
    movies = load_movies()
    embeddings = build_embeddings(movies)

    init_db()

    print("\n--- Splitting train/test ---")
    train, test = train_test_split(ratings, test_size=0.2, random_state=42)

    users = test["user_id"].unique()
    precisions = []
    recalls = []

    print("\n--- Evaluating (Precision@10 / Recall@10) ---")

    for user_id in users[:200]:  # evaluate only first 200 users for speed
        user_test = test[test["user_id"] == user_id]
        relevant_movies = user_test[user_test["rating"] >= 4]["movie_id"].tolist()

        if len(relevant_movies) == 0:
            continue

        # pick one movie user liked as seed
        seed_movie_id = relevant_movies[0]
        seed_title_row = movies[movies["movie_id"] == seed_movie_id]

        if seed_title_row.empty:
            continue

        seed_title = seed_title_row["title"].values[0]

        feedback = get_user_feedback(user_id)

        recommended_titles = hybrid_recommend(
            user_id=user_id,
            liked_title=seed_title,
            ratings_df=train,
            movies_df=movies,
            embeddings=embeddings,
            feedback_dict=feedback,
            top_n=10
        )

        recommended_ids = movies[movies["title"].isin(recommended_titles)]["movie_id"].tolist()

        p, r = precision_recall_at_k(recommended_ids, relevant_movies, k=10)

        precisions.append(p)
        recalls.append(r)

    print("\n--- RESULTS ---")
    print(f"Users evaluated: {len(precisions)}")
    print(f"Average Precision@10: {np.mean(precisions):.4f}")
    print(f"Average Recall@10:    {np.mean(recalls):.4f}")


if __name__ == "__main__":
    run_evaluation()
