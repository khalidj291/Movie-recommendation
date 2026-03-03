import pandas as pd
import streamlit as st
from ast import literal_eval
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import time


movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

credits.rename(columns={"movie_id": "id"}, inplace=True)
df = movies.merge(credits, on="id")


df = df[['title_x', 'overview', 'genres', 'keywords', 'cast', 'crew']]
df.rename(columns={'title_x': 'title'}, inplace=True)
df.fillna("", inplace=True)


def parse(text):
    try:
        items = literal_eval(text)
        return [item['name'] for item in items]
    except:
        return []

df['genres'] = df['genres'].apply(parse)
df['keywords'] = df['keywords'].apply(parse)
df['cast'] = df['cast'].apply(lambda x: parse(x)[:5])

def get_director(crew_text):
    try:
        crew_list = literal_eval(crew_text)
        for person in crew_list:
            if person['job'] == 'Director':
                return person['name']
        return ""
    except:
        return ""

df['director'] = df['crew'].apply(get_director)
df.drop(columns=['crew'], inplace=True)


df['combined_text'] = (
    df['overview'] + " " +
    df['director'] + " " +
    df['cast'].apply(lambda x: " ".join(x)) + " " +
    df['genres'].apply(lambda x: " ".join(x)) + " " +
    df['keywords'].apply(lambda x: " ".join(x))
)

tfidf = TfidfVectorizer(stop_words='english')
vectors = tfidf.fit_transform(df['combined_text'])
similarity = cosine_similarity(vectors)


def recommend(movie_name):
    movie_name = movie_name.lower()

    if movie_name not in df['title'].str.lower().values:
        return ['Movie not found. Check spelling']

    index = df[df['title'].str.lower() == movie_name].index[0]
    distances = similarity[index]

    top_movies = sorted(
        list(enumerate(distances)),
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    return [df.iloc[i[0]].title for i in top_movies]


TMDB_API_KEY = "a4d75cb6e4f9b870f7487a12714be2f8"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept-Encoding": "identity"
}

def safe_request(url, retries=3):
    for _ in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=5)
            if r.status_code == 200:
                return r.json()
        except:
            time.sleep(0.5)
            continue
    return None

def get_tmdb_poster(movie_title):
    url = (
        f"https://api.themoviedb.org/3/search/movie"
        f"?api_key={TMDB_API_KEY}&query={movie_title}"
    )

    response = safe_request(url)

    if response and response.get("results"):
        poster_path = response["results"][0].get("poster_path")
        if poster_path:
            return TMDB_IMAGE_BASE + poster_path
    return None

st.set_page_config(page_title="Movie Recommender", layout="wide")

st.markdown("""
<style>
.movie-card {
    background: #111;
    padding: 12px;
    border-radius: 12px;
    text-align: center;
    transition: 0.2s;
}
.movie-card:hover { transform: scale(1.05); }
.poster {
    width: 100%;
    height: 360px;
    object-fit: cover;
    border-radius: 10px;
    background: #222;
}
.movie-title {
    margin-top: 10px;
    color: white;
    font-size: 17px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<h1 style='text-align:center; color:white;'>🎬 Movie Catalogue Recommender</h1>",
    unsafe_allow_html=True,
)

movie_name = st.text_input("Enter a movie:", placeholder="Interstellar, Avatar, Titanic...")

if st.button("Show Recommendations"):
    results = recommend(movie_name)

    if results == ["Movie not found. Check spelling"]:
        st.error("❌ Movie not found. Check spelling.")
    else:
        st.subheader("🎥 Recommended Movies")
        cols = st.columns(3)

        for i, movie in enumerate(results):
            poster = get_tmdb_poster(movie)

            with cols[i % 3]:
                st.markdown("<div class='movie-card'>", unsafe_allow_html=True)

                if poster:
                    st.markdown(f"<img class='poster' src='{poster}'>", unsafe_allow_html=True)
                else:
                    st.markdown("<div class='poster'></div>", unsafe_allow_html=True)

                st.markdown(f"<div class='movie-title'>{movie}</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
