# recommender.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ContentRecommender:
    def __init__(self, movies_path="ml-latest-small/movies.csv"):
        self.movies = pd.read_csv(movies_path)
        self.movies["genres"] = self.movies["genres"].fillna("")
        self.movies["text"] = self.movies["title"] + " " + self.movies["genres"]

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf = self.vectorizer.fit_transform(self.movies["text"])

    def recommend(self, genres, topn=10):
        if not genres:
            genres = ["Drama"]

        query = " ".join(genres)
        q_vec = self.vectorizer.transform([query])

        scores = cosine_similarity(q_vec, self.tfidf).flatten()

        indices = scores.argsort()[::-1][:topn]
        return self.movies.iloc[indices][["title", "genres"]]
