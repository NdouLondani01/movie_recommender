import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# ------------------------------
# PATHS (data folder is outside backend)
# ------------------------------
RATINGS_PATH = "../data/u.data"
MOVIES_PATH = "../data/u.item"

# Load embedding model once
model = SentenceTransformer("all-MiniLM-L6-v2")


def load_ratings():
    ratings = pd.read_csv(
        RATINGS_PATH,
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"]
    )
    return ratings


def load_movies():
    with open(MOVIES_PATH, "r", encoding="latin-1") as f:
        lines = f.readlines()

    rows = [line.strip().split("|") for line in lines]

    df = pd.DataFrame(rows).iloc[:, :24]

    df.columns = [
        "movie_id", "title", "release_date", "video_release_date", "imdb_url",
        "unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
        "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
        "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
    ]

    df["movie_id"] = pd.to_numeric(df["movie_id"], errors="coerce")

    genre_cols = df.columns[5:]
    for col in genre_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    df["genres_text"] = df[genre_cols].apply(
        lambda row: " ".join([col for col in genre_cols if row[col] == 1]),
        axis=1
    )

    # Extract year from title e.g. "Toy Story (1995)"
    df["year"] = df["title"].str.extract(r"\((\d{4})\)", expand=False).fillna("")

    # Create text that embeddings will learn from
    df["embedding_text"] = df["title"] + " " + df["genres_text"] + " " + df["year"]

    return df


def build_user_item_matrix(ratings_df):
    return ratings_df.pivot_table(
        index="user_id",
        columns="movie_id",
        values="rating"
    ).fillna(0)


def cf_recommend(user_id, user_item_matrix, top_n=30):
    if user_id not in user_item_matrix.index:
        return []

    sim_matrix = cosine_similarity(user_item_matrix)
    sim_df = pd.DataFrame(sim_matrix, index=user_item_matrix.index, columns=user_item_matrix.index)

    sim_scores = sim_df[user_id].sort_values(ascending=False).drop(user_id)
    top_users = sim_scores.head(25)

    weighted_scores = np.zeros(user_item_matrix.shape[1])
    sim_sum = 0

    for other_user, sim in top_users.items():
        weighted_scores += sim * user_item_matrix.loc[other_user].values
        sim_sum += sim

    if sim_sum > 0:
        weighted_scores /= sim_sum

    predictions = pd.Series(weighted_scores, index=user_item_matrix.columns)

    already_rated = user_item_matrix.loc[user_id]
    predictions = predictions[already_rated == 0]

    return predictions.sort_values(ascending=False).head(top_n).index.tolist()


def build_embeddings(movies_df):
    embeddings = model.encode(movies_df["embedding_text"].tolist(), show_progress_bar=True)
    return embeddings


def embedding_recommend(liked_title, movies_df, embeddings, top_n=30):
    if liked_title not in movies_df["title"].values:
        return []

    idx = movies_df[movies_df["title"] == liked_title].index[0]
    target_vec = embeddings[idx].reshape(1, -1)

    sims = cosine_similarity(target_vec, embeddings)[0]
    sim_scores = list(enumerate(sims))

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n + 1]

    movie_indices = [i[0] for i in sim_scores]
    return movies_df["movie_id"].iloc[movie_indices].tolist()


def hybrid_recommend(user_id, liked_title, ratings_df, movies_df, embeddings, feedback_dict, top_n=10):
    user_item_matrix = build_user_item_matrix(ratings_df)

    cf_list = cf_recommend(user_id, user_item_matrix, top_n=50)
    emb_list = embedding_recommend(liked_title, movies_df, embeddings, top_n=50)

    combined = list(set(cf_list + emb_list))

    results = []

    for mid in combined:
        row = movies_df[movies_df["movie_id"] == mid]
        if row.empty:
            continue

        title = row["title"].values[0]

        # Remove disliked movies permanently
        if title in feedback_dict and feedback_dict[title] == -1:
            continue

        score = 1

        # Scoring logic
        if mid in cf_list:
            score += 2
        if mid in emb_list:
            score += 2
        if mid in cf_list and mid in emb_list:
            score += 3

        # Boost liked movies strongly
        if title in feedback_dict and feedback_dict[title] == 1:
            score += 10

        results.append((title, score))

    results.sort(key=lambda x: x[1], reverse=True)

    return [title for title, score in results[:top_n]]

