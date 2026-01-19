import pickle
import pandas as pd
import numpy as np
# import sagemaker
# from sagemaker import get_execution_role
# from sagemaker.s3 import S3Uploader
# from sagemaker.estimator import Estimator
from scipy.sparse import coo_matrix

# Step 1: Load the Updated Data
data_df = pd.read_csv('./dataset.csv')

# Display the first few rows of the updated dataset
print("First few rows of the updated dataset:")
print(data_df.head())

# Step 2: Data Preprocessing
# Reindex UserID and MovieID
unique_MovieID = data_df['MovieID'].unique()
unique_UserID = data_df['UserID'].unique()

user_old2new_id_dict = {u: i for i, u in enumerate(unique_UserID)}
movie_old2new_id_dict = {m: i for i, m in enumerate(unique_MovieID)}

# Reindexing UserID and MovieID
data_df['UserID'] = data_df['UserID'].map(user_old2new_id_dict)
data_df['MovieID'] = data_df['MovieID'].map(movie_old2new_id_dict)

# Step 3: Split the Data into Training and Testing Sets
np.random.seed(42)  # For reproducibility
mask = np.random.rand(len(data_df)) < 0.7
train_df = data_df[mask]
test_df = data_df[~mask]

print(f"Number of training samples: {len(train_df)}")
print(f"Number of testing samples: {len(test_df)}")

# Step 4: Convert Data to Matrices
num_user = len(data_df['UserID'].unique())
num_movie = len(data_df['MovieID'].unique())

train_mat = coo_matrix((train_df['Rating'].values, 
                        (train_df['UserID'].values, train_df['MovieID'].values)),
                       shape=(num_user, num_movie)).toarray().astype(float)
test_mat = coo_matrix((test_df['Rating'].values, 
                       (test_df['UserID'].values, test_df['MovieID'].values)),
                      shape=(num_user, num_movie)).toarray().astype(float)

# Step 5: Implement the Matrix Factorization Model
class MF:
    def __init__(self, train_mat, test_mat, latent=5, lr=0.01, reg=0.01):
        self.train_mat = train_mat
        self.test_mat = test_mat
        self.latent = latent
        self.lr = lr
        self.reg = reg

        self.num_user, self.num_movie = train_mat.shape
        self.sample_user, self.sample_movie = self.train_mat.nonzero()
        self.num_sample = len(self.sample_user)

        self.train_indicator_mat = 1.0 * (train_mat > 0)
        self.test_indicator_mat = 1.0 * (test_mat > 0)

        self.P = np.random.random((self.num_user, self.latent))
        self.Q = np.random.random((self.num_movie, self.latent))

    def train(self, epoch=20, verbose=True):
        epoch_loss_list = []
        epoch_test_RMSE_list = []

        for ep in range(epoch):
            epoch_loss = 0.0

            # Shuffle the training samples
            idx = np.random.permutation(self.num_sample)
            self.sample_user = self.sample_user[idx]
            self.sample_movie = self.sample_movie[idx]

            #rating of movie by user retrieved
            
            for u, i in zip(self.sample_user, self.sample_movie):
                r_ui = self.train_mat[u, i]
                if r_ui > 0:
                    error = r_ui - np.dot(self.P[u], self.Q[i].T)
                    self.P[u] += self.lr * (error * self.Q[i] - self.reg * self.P[u])
                    self.Q[i] += self.lr * (error * self.P[u] - self.reg * self.Q[i])
                    epoch_loss += error ** 2

            # Add regularization term to the loss
            epoch_loss += self.reg * (np.sum(self.P ** 2) + np.sum(self.Q ** 2))
            epoch_loss_list.append(epoch_loss / self.num_sample)

            # Calculate RMSE on the test set to monitor training progress
            test_predictions = np.dot(self.P, self.Q.T)
            test_rmse = np.sqrt(np.mean((test_predictions[self.test_indicator_mat > 0] - 
                                         self.test_mat[self.test_indicator_mat > 0]) ** 2))
            epoch_test_RMSE_list.append(test_rmse)

            if verbose:
                print(f"Epoch {ep + 1}/{epoch}, Loss: {epoch_loss_list[-1]}, Test RMSE: {test_rmse}")

        return epoch_loss_list, epoch_test_RMSE_list

    def predict(self):
        return np.dot(self.P, self.Q.T)

# mf = MF(train_mat, test_mat, latent=5, lr=0.01, reg=0.001)
# epoch_loss_list, epoch_test_RMSE_list = mf.train(epoch=20)

# Step 6: Train the Model
mf = MF(train_mat, test_mat, latent=10, lr=0.005, reg=0.005)
epoch_loss_list, epoch_test_RMSE_list = mf.train(epoch=30)


# Step 7: Post-training model evaluation
test_predictions = mf.predict()
test_rmse = np.sqrt(np.mean((test_predictions[test_mat > 0] - test_mat[test_mat > 0]) ** 2))
print(f"Final Test RMSE: {test_rmse}")

#-----------------------
#Sagemaker Steps

# train_file = 'train_data.pkl'
# test_file = 'test_data.pkl'
# with open(train_file, 'wb') as file:
#     pickle.dump(train_mat, file)
# with open(test_file, 'wb') as file:
#     pickle.dump(test_mat, file)

# # Upload to S3
# s3_train_path = S3Uploader.upload(train_file, 's3://movie3input/train_data')
# s3_test_path = S3Uploader.upload(test_file, 's3://movie3output/test_data')

# role = get_execution_role()  # Get the execution role
# script_path = 'train_mf.py' 


# Save model components
model_data = {
    'P': mf.P,
    'Q': mf.Q,
    'user_old2new_id_dict': user_old2new_id_dict,
    'movie_old2new_id_dict': movie_old2new_id_dict,
    'test_mat': test_mat,
    'test_predictions': test_predictions
}

with open('matrix_factorization_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("Model saved locally as 'matrix_factorization_model.pkl'")

# Load the saved model from the .pkl file
with open('matrix_factorization_model.pkl', 'rb') as f:
    loaded_data = pickle.load(f)

# Extract model components from loaded data
P = loaded_data['P']
Q = loaded_data['Q']
user_old2new_id_dict = loaded_data['user_old2new_id_dict']
movie_old2new_id_dict = loaded_data['movie_old2new_id_dict']
test_mat = loaded_data['test_mat']
test_predictions = loaded_data['test_predictions']

# Display message
print("Model loaded successfully!")

 # Step 8: Making Recommendations for a User
def get_movie_recommendations(user_id, num_recommendations=5):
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
    
     return recommended_movie_indices


# Example usage: Get movie recommendations for UserID = 1
user_id = 5
recommended_movie_indices = get_movie_recommendations(user_id)
recommended_movie_ids = [movie_old2new_id_dict.get(idx) for idx in recommended_movie_indices]

# Step 9: Print Recommended Movie Names and Genres
movies_info = data_df[['MovieID', 'MovieName', 'Genre']].drop_duplicates(subset='MovieID')
recommended_movies = movies_info[movies_info['MovieID'].isin(recommended_movie_ids)]
print("Recommended Movies for User ID:", user_id)
print(recommended_movies[['MovieName', 'Genre']])
