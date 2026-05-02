"""
MovieShow - Movie Recommendation Web App
Backend: FastAPI + Content-based filtering
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Optional

app = FastAPI(title="MovieShow API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MOVIES = [
    {"id": 1,  "title": "Inception",              "genre": "Sci-Fi",   "year": 2010, "rating": 8.8, "duration": "2h 28m", "overview": "A thief who steals corporate secrets through dream-sharing technology is given the inverse task of planting an idea.", "poster": "1", "cast": "Leonardo DiCaprio, Joseph Gordon-Levitt, Ellen Page"},
    {"id": 2,  "title": "Titanic",                "genre": "Romance",  "year": 1997, "rating": 7.9, "duration": "3h 14m", "overview": "A love story unfolds on the ill-fated Titanic ship between a poor artist and a rich socialite.", "poster": "2", "cast": "Leonardo DiCaprio, Kate Winslet, Billy Zane"},
    {"id": 3,  "title": "Avengers: Endgame",      "genre": "Action",   "year": 2019, "rating": 8.4, "duration": "3h 1m",  "overview": "Earth mightiest heroes must come together to undo Thanos actions and restore order to the universe.", "poster": "3", "cast": "Robert Downey Jr., Chris Evans, Mark Ruffalo"},
    {"id": 4,  "title": "Interstellar",            "genre": "Sci-Fi",   "year": 2014, "rating": 8.6, "duration": "2h 49m", "overview": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity survival.", "poster": "4", "cast": "Matthew McConaughey, Anne Hathaway, Jessica Chastain"},
    {"id": 5,  "title": "The Notebook",            "genre": "Romance",  "year": 2004, "rating": 7.8, "duration": "2h 3m",  "overview": "A romantic drama about a man who reads a story of enduring love to an older woman suffering from dementia.", "poster": "5", "cast": "Ryan Gosling, Rachel McAdams, James Garner"},
    {"id": 6,  "title": "John Wick",               "genre": "Action",   "year": 2014, "rating": 7.4, "duration": "1h 41m", "overview": "A retired hitman seeks vengeance for the killing of his dog a gift from his recently deceased wife.", "poster": "6", "cast": "Keanu Reeves, Michael Nyqvist, Alfie Allen"},
    {"id": 7,  "title": "The Dark Knight",         "genre": "Action",   "year": 2008, "rating": 9.0, "duration": "2h 32m", "overview": "When the Joker wreaks havoc on Gotham City Batman must face his greatest psychological challenge.", "poster": "7", "cast": "Christian Bale, Heath Ledger, Aaron Eckhart"},
    {"id": 8,  "title": "Avatar",                  "genre": "Sci-Fi",   "year": 2009, "rating": 7.9, "duration": "2h 42m", "overview": "A paraplegic Marine dispatched to the moon Pandora on a unique mission becomes torn between following orders.", "poster": "8", "cast": "Sam Worthington, Zoe Saldana, Sigourney Weaver"},
    {"id": 9,  "title": "Pride and Prejudice",     "genre": "Romance",  "year": 2005, "rating": 7.8, "duration": "2h 9m",  "overview": "Sparks fly when spirited Elizabeth Bennet meets the proud Mr Darcy in Regency era England.", "poster": "9", "cast": "Keira Knightley, Matthew Macfadyen, Rosamund Pike"},
    {"id": 10, "title": "Mad Max Fury Road",       "genre": "Action",   "year": 2015, "rating": 8.1, "duration": "2h",     "overview": "In a post-apocalyptic wasteland Max teams with a mysterious woman to flee a tyrannical ruler.", "poster": "10", "cast": "Tom Hardy, Charlize Theron, Nicholas Hoult"},
    {"id": 11, "title": "The Matrix",              "genre": "Sci-Fi",   "year": 1999, "rating": 8.7, "duration": "2h 16m", "overview": "A computer hacker learns from mysterious rebels about the true nature of his reality and the war against controllers.", "poster": "11", "cast": "Keanu Reeves, Laurence Fishburne, Carrie-Anne Moss"},
    {"id": 12, "title": "La La Land",              "genre": "Romance",  "year": 2016, "rating": 8.0, "duration": "2h 8m",  "overview": "While navigating careers in Los Angeles a pianist and an actress fall in love while attempting to reconcile dreams.", "poster": "12", "cast": "Ryan Gosling, Emma Stone, John Legend"},
    {"id": 13, "title": "Spider-Man No Way Home",  "genre": "Action",   "year": 2021, "rating": 8.3, "duration": "2h 28m", "overview": "With identity revealed Peter asks Doctor Strange for help. When the spell goes wrong dangerous foes arrive.", "poster": "13", "cast": "Tom Holland, Zendaya, Benedict Cumberbatch"},
    {"id": 14, "title": "Dune",                    "genre": "Sci-Fi",   "year": 2021, "rating": 8.0, "duration": "2h 35m", "overview": "Paul Atreides a brilliant young man born into great destiny must travel to Arrakis to ensure his family future.", "poster": "14", "cast": "Timothee Chalamet, Zendaya, Oscar Isaac"},
    {"id": 15, "title": "Crazy Rich Asians",       "genre": "Romance",  "year": 2018, "rating": 6.9, "duration": "2h",     "overview": "A professor accompanies her boyfriend to Singapore for a wedding only to find that he is from an extremely wealthy family.", "poster": "15", "cast": "Constance Wu, Henry Golding, Michelle Yeoh"},
    {"id": 16, "title": "Top Gun Maverick",        "genre": "Action",   "year": 2022, "rating": 8.3, "duration": "2h 10m", "overview": "After more than 30 years of service as a top naval aviator Maverick is where he belongs pushing the envelope.", "poster": "16", "cast": "Tom Cruise, Jennifer Connelly, Miles Teller"},
    {"id": 17, "title": "Tenet",                   "genre": "Sci-Fi",   "year": 2020, "rating": 7.3, "duration": "2h 30m", "overview": "Armed with only one word Tenet the Protagonist journeys through a twilight world of international espionage.", "poster": "17", "cast": "John David Washington, Robert Pattinson, Elizabeth Debicki"},
    {"id": 18, "title": "Bridgerton",              "genre": "Romance",  "year": 2020, "rating": 7.3, "duration": "1h",     "overview": "Wealth lust and betrayal set against the backdrop of Regency era England seen through the eyes of the powerful Bridgerton family.", "poster": "18", "cast": "Phoebe Dynevor, Jonathan Bailey, Nicola Coughlan"},
]

df = pd.DataFrame(MOVIES)
df["content"] = df["genre"] + " " + df["overview"]
cv = CountVectorizer(stop_words="english")
matrix = cv.fit_transform(df["content"])
similarity = cosine_similarity(matrix)


def get_recommendations(movie_id: int, n: int = 6):
    matches = df[df["id"] == movie_id]
    if matches.empty:
        return []
    idx = matches.index[0]
    scores = sorted(list(enumerate(similarity[idx])), key=lambda x: x[1], reverse=True)[1:n+1]
    return [df.iloc[i[0]].to_dict() for i in scores]


@app.get("/")
def root():
    return {"status": "running", "app": "MovieShow"}

@app.get("/api/movies")
def get_movies(genre: Optional[str] = None, search: Optional[str] = None):
    result = df.copy()
    if genre and genre != "All":
        result = result[result["genre"] == genre]
    if search:
        result = result[result["title"].str.contains(search, case=False, na=False)]
    return result.to_dict(orient="records")

@app.get("/api/movies/{movie_id}")
def get_movie(movie_id: int):
    movie = df[df["id"] == movie_id]
    if movie.empty:
        raise HTTPException(status_code=404, detail="Movie not found")
    return movie.iloc[0].to_dict()

@app.get("/api/movies/{movie_id}/recommend")
def recommend(movie_id: int):
    recs = get_recommendations(movie_id)
    if not recs:
        raise HTTPException(status_code=404, detail="Movie not found")
    return recs

@app.get("/api/genres")
def get_genres():
    return ["All"] + sorted(df["genre"].unique().tolist())

@app.get("/api/featured")
def get_featured():
    return df.nlargest(5, "rating").to_dict(orient="records")

@app.get("/api/trending")
def get_trending():
    return df.nlargest(8, "year").to_dict(orient="records")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=True)
