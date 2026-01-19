from fastapi import FastAPI
import pandas as pd
from pydantic import BaseModel
import pickle
import numpy as np

# Load your trained model
data_df = pd.read_csv('./dataset.csv')

with open('matrix_factorization_model.pkl', 'rb') as f:
    loaded_data = pickle.load(f)
    P = loaded_data['P']
    Q = loaded_data['Q']
    user_old2new_id_dict = loaded_data['user_old2new_id_dict']
    movie_old2new_id_dict = loaded_data['movie_old2new_id_dict']
    test_mat = loaded_data['test_mat']
    test_predictions = loaded_data['test_predictions']
    data_df['UserID'] = data_df['UserID'].map(user_old2new_id_dict)
    data_df['MovieID'] = data_df['MovieID'].map(movie_old2new_id_dict)

# Create FastAPI app
app = FastAPI()

class RecommendationRequest(BaseModel):
    user_id: int  # User ID for which to get recommendations
    num_recommendations: int = 5  # Number of recommendations to return

class UserRequest(BaseModel):
    user_id: int  # User ID for which to get recommendations

def get_user_genre(user_id):
    user_id-=1
    users_info = data_df[['UserID', 'Genre']].drop_duplicates('Genre')
    
    user_row = users_info[users_info['UserID'] == user_id]
    print(user_row)
    if user_row.empty:
        return []  # or raise HTTPExceptioxsn(status_code=404, detail="User not found")

    # Split genres like "Action|Drama|Crime" into lists
    user_row = user_row.copy()
    user_row['Genre'] = user_row['Genre'].str.split('|')

    # Flatten all genre lists and get unique values
    all_genres = user_row.explode('Genre')['Genre'].unique().tolist()
    return all_genres

def get_movie_recommendations(user_id, num_recommendations=5):
     user_id-=1
     # Predict the ratings for a given user
     user_ratings = test_predictions[user_id, :]
    
     # Get the movie indices sorted by predicted rating in descending order
     recommended_movie_indices = np.argsort(user_ratings)[::-1]
    
     # Exclude movies that the user has already rated
     rated_movie_indices = test_mat[user_id, :].nonzero()[0]

   # Remove duplicates (ensure that the user doesn't rate the same movie in both sets)
     rated_movie_indices = np.unique(rated_movie_indices)
     recommended_movie_indices = [m for m in recommended_movie_indices if m not in rated_movie_indices]
    
     # Get the top N recommended movie indices
     recommended_movie_indices = recommended_movie_indices[:num_recommendations]
     
     reccommendations = list()
     movies_info = data_df[['MovieID', 'MovieName', 'Genre']].drop_duplicates(subset='MovieID')
     for movie_idx in recommended_movie_indices:
        # movie_id = list(movie_old2new_id_dict.keys())[list(movie_old2new_id_dict.values()).index(movie_idx)]
        reversed_movie_dict = {v: k for k, v in movie_old2new_id_dict.items()}
        movie_id = reversed_movie_dict[movie_idx]

        movie_row = movies_info[movies_info['MovieID'] == movie_id]
        reccommendations.append({"movie_id": int(movie_id), "movie_name": movie_row.iloc[0]['MovieName'], "movie_genre": movie_row.iloc[0]['Genre']})
     return {"user_id": int(user_id), "recommended_movies": reccommendations}

# Define endpoint for recommendations
@app.post("/recommend")
async def recommend(request: RecommendationRequest):
    user_id = request.user_id
    num_recommendations = request.num_recommendations
    recommendations = get_movie_recommendations(user_id, num_recommendations)
    return recommendations

@app.get("/users/{user_id}")
async def getUserInfo(user_id : int):
    user_genre_list = get_user_genre(user_id)
    return {"user_id": user_id, "preferred_genres": user_genre_list}

