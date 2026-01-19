import numpy as np
import os
import pandas as pd
import sagemaker
from sagemaker import get_execution_role
from scipy.sparse import coo_matrix

def train_mf(train_mat, test_mat, latent=5, lr=0.01, reg=0.01, epoch=20):
    """Trains a matrix factorization model using SGD."""
    num_user, num_movie = train_mat.shape
    sample_user, sample_movie = train_mat.nonzero()
    num_sample = len(sample_user)

    train_indicator_mat = 1.0 * (train_mat > 0)
    test_indicator_mat = 1.0 * (test_mat > 0)

    P = np.random.random((num_user, latent))
    Q = np.random.random((num_movie, latent))

    epoch_loss_list = []
    epoch_test_RMSE_list = []

    for ep in range(epoch):
        epoch_loss = 0.0

        # Shuffle training samples
        idx = np.random.permutation(num_sample)
        sample_user = sample_user[idx]
        sample_movie = sample_movie[idx]

        for u, i in zip(sample_user, sample_movie):
            r_ui = train_mat[u, i]
            if r_ui > 0:
                error = r_ui - np.dot(P[u], Q[i].T)
                P[u] += lr * (error * Q[i] - reg * P[u])
                Q[i] += lr * (error * P[u] - reg * Q[i])
                epoch_loss += error ** 2

        # Add regularization term to the loss
        epoch_loss += reg * (np.sum(P ** 2) + np.sum(Q ** 2))
        epoch_loss_list.append(epoch_loss / num_sample)

        # Compute RMSE on test set
        test_predictions = np.dot(P, Q.T)
        test_rmse = np.sqrt(np.mean((test_predictions[test_indicator_mat > 0] - 
                                     test_mat[test_indicator_mat > 0]) ** 2))
        epoch_test_RMSE_list.append(test_rmse)

        print(f"Epoch {ep + 1}/{epoch}, Loss: {epoch_loss_list[-1]}, Test RMSE: {test_rmse}")

    return P, Q


def save_model(P, Q, output_dir):
    """Saves the trained model matrices to CSV files."""
    np.savetxt(os.path.join(output_dir, 'P.csv'), P, delimiter=",")
    np.savetxt(os.path.join(output_dir, 'Q.csv'), Q, delimiter=",")


if __name__ == "__main__":
    # Load training and testing data from CSV instead of Pickle
    train_path = os.path.join('/opt/ml/input/data/train', 'train.csv')
    test_path = os.path.join('/opt/ml/input/data/test', 'test.csv')

    train_df = pd.read_csv(train_path, header=None)
    test_df = pd.read_csv(test_path, header=None)

    # Convert DataFrame to NumPy arrays
    train_mat = train_df.values
    test_mat = test_df.values

    # Train the matrix factorization model
    P, Q = train_mf(train_mat, test_mat, latent=5, lr=0.01, reg=0.001, epoch=20)

    # Save the model to the output directory as CSV
    save_model(P, Q, '/opt/ml/output')
