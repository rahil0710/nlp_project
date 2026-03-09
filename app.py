import streamlit as st
import json
import pandas as pd
from mood_detector import extract_moods
from recommender import ContentRecommender

# Load genre mapping
genre_map = json.load(open("genre_map.json"))

# Load content recommender
recommender = ContentRecommender("movies.csv")

st.set_page_config(page_title="Mood-Based Movie Recommender", layout="centered")
st.title("🎬 Mood-Based Movie Recommender")
st.write("Describe your mood and get personalized movie recommendations!")

user_text = st.text_area("How are you feeling today?", height=120)

if st.button("Recommend Movies"):
    if not user_text.strip():
        st.warning("Please type something about your mood!")
    else:
        moods = extract_moods(user_text)

        genres = []
        for m in moods:
            genres += genre_map.get(m, [])

        genres = list(set(genres))

        st.write(f"### 🎭 Detected Mood(s): **{', '.join(moods)}**")
        st.write(f"### 🎬 Selected Genres: **{', '.join(genres)}**")

        results = recommender.recommend(genres, topn=10)

        st.write("## 🍿 Recommended Movies")
        for _, row in results.iterrows():
            st.markdown(f"**{row['title']}** — *{row['genres']}*")
