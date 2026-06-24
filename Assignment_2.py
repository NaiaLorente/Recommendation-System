import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tqdm import tqdm
import matplotlib.pyplot as plt
import zipfile
import urllib.request

# We check if GPU is available if not we use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

####################################
# 1. Data Loading and Preprocessing
####################################

data_zip = 'ml-latest-small.zip'
data_url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
if not os.path.exists(data_zip):
    urllib.request.urlretrieve(data_url, data_zip)
    print("Dataset zip file downloaded.")

# If the folder doesnt exist we unzip the dataset 
if not os.path.exists("ml-latest-small"):
    with zipfile.ZipFile(data_zip, 'r') as zip_ref:
        zip_ref.extractall(".")
    print("Dataset extracted.")

# We load the ratings and movies data
ratings_path = os.path.join("ml-latest-small", "ratings.csv")
movies_path = os.path.join("ml-latest-small", "movies.csv")

ratings = pd.read_csv(ratings_path)
movies = pd.read_csv(movies_path)

print(f"Ratings shape: {ratings.shape}")
print(f"Movies shape: {movies.shape}")

# We merge both datasets to get the movie titles
data = pd.merge(ratings, movies, on='movieId')
print(f"Merged data shape: {data.shape}")

# We create user and movie dictionaries for encoding
user_ids = data['userId'].unique()
movie_ids = data['movieId'].unique()

user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
movie_to_idx = {movie_id: idx for idx, movie_id in enumerate(movie_ids)}

# We are going to store the reverse mappings so that we can use it later 
idx_to_user = {idx: user_id for user_id, idx in user_to_idx.items()}
idx_to_movie = {idx: movie_id for movie_id, idx in movie_to_idx.items()}

# We create the feature and target tensors
num_users = len(user_ids)
num_movies = len(movie_ids)

# For normalization we calculate the mean rating 
mean_rating = data['rating'].mean()
std_rating = data['rating'].std()
print(f"Mean rating: {mean_rating:.4f}, Std: {std_rating:.4f}")

####################################
# 2. Create Custom Dataset with Normalization
####################################

class MovieLensDataset(Dataset):
    """
    This is a custom PyTorch dataset for MovieLens data with normalization.
    """
    def __init__(self, ratings_df, normalize=True):
        self.user_indices = [user_to_idx[user_id] for user_id in ratings_df['userId']]
        self.movie_indices = [movie_to_idx[movie_id] for movie_id in ratings_df['movieId']]
        
        if normalize:
            self.ratings = ((ratings_df['rating'].values - mean_rating) / std_rating).astype(np.float32)
        else:
            self.ratings = ratings_df['rating'].values.astype(np.float32)
        
        self.normalize = normalize
        
    def __len__(self):
        return len(self.ratings)
    
    def __getitem__(self, idx):
        user_idx = self.user_indices[idx]
        movie_idx = self.movie_indices[idx]
        rating = self.ratings[idx]
        
        return user_idx, movie_idx, rating

# We create the normalized dataset
dataset = MovieLensDataset(data, normalize=True)

# We split the dataset into training (70%), validation (15%), and test (15%) sets
train_size = int(0.7 * len(dataset))
val_size = int(0.15 * len(dataset))
test_size = len(dataset) - train_size - val_size

torch.manual_seed(42)
train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

print(f"Dataset split: Train {train_size}, Validation {val_size}, Test {test_size}")

# We create data loaders
batch_size = 256  # we increased the batch size to get a better generalization
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

####################################
# 3. Define Modified Neural Network Model
####################################

class ImprovedMovieRecommendationModel(nn.Module):
    """
    Neural collaborative filtering model with reduced complexity and stronger regularization so that the model
    doesn't overfit
    """
    def __init__(self, num_users, num_movies, embed_dim=16, hidden_dim=32):  # we reduced the embedding and hidden dimensions
        super(ImprovedMovieRecommendationModel, self).__init__()
        
        # Embedding layers 
        self.user_embedding = nn.Embedding(num_users, embed_dim)
        self.movie_embedding = nn.Embedding(num_movies, embed_dim)
        
        # Neural network layers
        self.fc1 = nn.Linear(embed_dim * 2, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.dropout1 = nn.Dropout(0.5)  
        self.activation1 = nn.ReLU()  
        
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
        self.dropout2 = nn.Dropout(0.5)  
        self.activation2 = nn.ReLU()  
        
        self.fc3 = nn.Linear(hidden_dim // 2, 1)
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)  
                if module.bias is not None:
                    module.bias.data.zero_()

    def forward(self, user_indices, movie_indices):
        # We get embeddings
        user_embedded = self.user_embedding(user_indices)
        movie_embedded = self.movie_embedding(movie_indices)
        
        # Now, we concatenate embeddings
        concatenated = torch.cat([user_embedded, movie_embedded], dim=1)
        
        # Forward pass through neural network
        x = self.fc1(concatenated)
        x = self.bn1(x)
        x = self.activation1(x)  
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.activation2(x)  
        x = self.dropout2(x)
        
        x = self.fc3(x)
        
        return x.squeeze()

# We initialize model
model = ImprovedMovieRecommendationModel(num_users, num_movies).to(device)
print(model)
total_params = sum(p.numel() for p in model.parameters())
print(f"Number of parameters: {total_params}")

####################################
# 4. Training Setup with Stronger Regularization
####################################

# We define the loss function and optimizer 
criterion = nn.MSELoss()
weight_decay = 5e-3  
optimizer = optim.AdamW(model.parameters(), lr=0.0008, weight_decay=weight_decay)  

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

####################################
# 5. Model Training with Early Stopping and Learning Rate Scheduling
####################################

num_epochs = 50
patience = 5  
best_val_loss = float('inf')
early_stop_counter = 0

# These are the lists to store the losses
train_losses = []
val_losses = []

for epoch in range(num_epochs):
    # Training phase
    model.train()
    running_loss = 0.0
    
    for user_indices, movie_indices, ratings in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        user_indices = user_indices.to(device)
        movie_indices = movie_indices.to(device)
        ratings = ratings.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        predictions = model(user_indices, movie_indices)
        loss = criterion(predictions, ratings)
        
        # Backward pass and optimization
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        running_loss += loss.item()
    
    avg_train_loss = running_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    
    # Validation phase
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for user_indices, movie_indices, ratings in val_loader:
            user_indices = user_indices.to(device)
            movie_indices = movie_indices.to(device)
            ratings = ratings.to(device)
            
            predictions = model(user_indices, movie_indices)
            loss = criterion(predictions, ratings)
            val_loss += loss.item()
    
    avg_val_loss = val_loss / len(val_loader)
    val_losses.append(avg_val_loss)
    
    # We update learning rate
    scheduler.step(avg_val_loss)
    
    print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {avg_train_loss:.4f} - Val Loss: {avg_val_loss:.4f}")
    
    # Early stopping check
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        early_stop_counter = 0
        torch.save(model.state_dict(), "best_model.pth")
        print(f"Improved model saved (loss: {best_val_loss:.4f})")
    else:
        early_stop_counter += 1
        if early_stop_counter >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs!")
            break

print("Training complete. Best model loaded.")

# We can load the best model
model.load_state_dict(torch.load("best_model.pth"))

####################################
# 6. Model Evaluation
####################################

# This is the test set evaluation
model.eval()
test_loss = 0.0
true_ratings = []
pred_ratings = []

with torch.no_grad():
    for user_indices, movie_indices, ratings in test_loader:
        user_indices = user_indices.to(device)
        movie_indices = movie_indices.to(device)
        ratings = ratings.to(device)
        
        predictions = model(user_indices, movie_indices)
        loss = criterion(predictions, ratings)
        test_loss += loss.item()
        
        true_ratings.extend(ratings.cpu().numpy() * std_rating + mean_rating)
        pred_ratings.extend(predictions.cpu().numpy() * std_rating + mean_rating)

avg_test_loss = test_loss / len(test_loader)
print(f"Test Loss: {avg_test_loss:.4f}")

# We calculate metrics
mse = mean_squared_error(true_ratings, pred_ratings)
rmse = np.sqrt(mse)
mae = mean_absolute_error(true_ratings, pred_ratings)

print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")

tolerance = 1 

correct_predictions = np.sum(np.abs(np.array(pred_ratings) - np.array(true_ratings)) <= tolerance)
accuracy = (correct_predictions / len(true_ratings)) * 100

print(f"Accuracy (within {tolerance} rating): {accuracy:.2f}%")

# Plot the loss curves and predictions vs actual ratings
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid(True)
plt.savefig('loss_curves.png')
plt.show()

plt.figure(figsize=(10, 6))
plt.scatter(true_ratings, pred_ratings, alpha=0.5)
plt.plot([0.5, 5], [0.5, 5], 'r--')
plt.xlabel('True Ratings')
plt.ylabel('Predicted Ratings')
plt.title('True vs Predicted Ratings')
plt.grid(True)
plt.savefig('predictions.png')
plt.show()

# We calculate difference between predictions and true ratings
plt.figure(figsize=(10, 6))
differences = np.array(pred_ratings) - np.array(true_ratings)
plt.hist(differences, bins=20, alpha=0.7)
plt.axvline(x=0, color='r', linestyle='--')
plt.xlabel('Prediction Error')
plt.ylabel('Frequency')
plt.title('Distribution of Prediction Errors')
plt.grid(True)
plt.savefig('error_distribution.png')
plt.show()

####################################
# 7. Recommendation Function with Rating Denormalization
####################################

def get_recommendations(user_id, top_n=10):
    """
    We create this function to get the top N movie recommendations for a given user.
    """
    if user_id not in user_to_idx:
        return "User not found in the dataset."
    
    user_idx = user_to_idx[user_id]
    user_tensor = torch.tensor([user_idx]).to(device)
    
    # Get all movies the user hasn't rated
    rated_movies = set(data[data['userId'] == user_id]['movieId'])
    all_movies = set(movie_to_idx.keys())
    unrated_movies = list(all_movies - rated_movies)
    
    if not unrated_movies:
        return "User has rated all available movies."
    
    # We get the movie indices for unrated movies
    movie_indices = [movie_to_idx[movie_id] for movie_id in unrated_movies]
    movie_tensors = torch.tensor(movie_indices).to(device)
    
    # we make predictions
    model.eval()
    with torch.no_grad():
        user_tensors = user_tensor.repeat(len(movie_indices))
        predictions = model(user_tensors, movie_tensors)
        
        # Denormalize predictions back to 0.5-5.0 scale
        predictions = predictions * std_rating + mean_rating
        
        # Clip predictions to a valid range
        predictions = torch.clamp(predictions, 0.5, 5.0)
    
    # And we create dataframe with predictions
    pred_df = pd.DataFrame({
        'movieId': unrated_movies,
        'predicted_rating': predictions.cpu().numpy()
    })
    
    # Finally we get the top N recommendations and the movie titles
    top_recommendations = pred_df.sort_values('predicted_rating', ascending=False).head(top_n)
    
    top_recommendations = top_recommendations.merge(movies, on='movieId')
    
    return top_recommendations[['title', 'genres', 'predicted_rating']]

# This is the example usage with the user one, we are going to get their top 10 recommended movies.
print("\nTop 10 recommendations for user 1:")
recommendations = get_recommendations(1, top_n=10)
print(recommendations)



print("Improved model: STEP 5") 
# For this step I copied most of my previous code and added improvements to the model.

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error


ratings = pd.read_csv("ml-latest-small/ratings.csv")
movies = pd.read_csv("ml-latest-small/movies.csv")
data = pd.merge(ratings, movies, on='movieId')

user_ids = data['userId'].unique()
movie_ids = data['movieId'].unique()
user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
movie_to_idx = {movie_id: idx for idx, movie_id in enumerate(movie_ids)}
idx_to_movie = {idx: movie_id for movie_id, idx in movie_to_idx.items()}

mean_rating = data['rating'].mean()
std_rating = data['rating'].std()


movies['genres'] = movies['genres'].str.replace('|', ' ')
tfidf = TfidfVectorizer(max_features=20)  # Limit to top 20 features for simplicity
genre_matrix = tfidf.fit_transform(movies['genres']).toarray()


movie_genre_features = {}
for i, movie_id in enumerate(movies['movieId']):
    if movie_id in movie_to_idx:
        movie_genre_features[movie_to_idx[movie_id]] = genre_matrix[i]


genre_features = torch.zeros((len(movie_to_idx), genre_matrix.shape[1]), dtype=torch.float32)
for movie_idx, movie_id in idx_to_movie.items():
    movie_row = movies[movies['movieId'] == movie_id].index
    if len(movie_row) > 0:
        genre_idx = movie_row[0]
        if genre_idx < len(genre_matrix):
            genre_features[movie_idx] = torch.tensor(genre_matrix[genre_idx], dtype=torch.float32)


class HybridMovieLensDataset(Dataset):
    def __init__(self, ratings_df, genre_features, normalize=True):
        self.user_indices = [user_to_idx[user_id] for user_id in ratings_df['userId']]
        self.movie_indices = [movie_to_idx[movie_id] for movie_id in ratings_df['movieId']]
        
        if normalize:
            self.ratings = ((ratings_df['rating'].values - mean_rating) / std_rating).astype(np.float32)
        else:
            self.ratings = ratings_df['rating'].values.astype(np.float32)
        
        self.genre_features = genre_features
        
    def __len__(self):
        return len(self.ratings)
    
    def __getitem__(self, idx):
        user_idx = self.user_indices[idx]
        movie_idx = self.movie_indices[idx]
        rating = self.ratings[idx]
        genre_feat = self.genre_features[movie_idx]
        
        return user_idx, movie_idx, genre_feat, rating

class HybridRecommendationModel(nn.Module):
    def __init__(self, num_users, num_movies, genre_dim, embed_dim=16):
        super(HybridRecommendationModel, self).__init__()
        
        
        self.user_embedding = nn.Embedding(num_users, embed_dim)
        self.movie_embedding = nn.Embedding(num_movies, embed_dim)
        
       
        self.genre_transform = nn.Linear(genre_dim, embed_dim)
        
        
        self.fc1 = nn.Linear(embed_dim * 3, 32)  
        self.dropout1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(32, 16)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(16, 1)
        
        
        self._init_weights()
        
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.7)
                if module.bias is not None:
                    module.bias.data.zero_()
                    
    def forward(self, user_indices, movie_indices, genre_features):
       
        user_embed = self.user_embedding(user_indices)
        movie_embed = self.movie_embedding(movie_indices)
        
        
        genre_embed = self.genre_transform(genre_features)
        
        
        combined = torch.cat([user_embed, movie_embed, genre_embed], dim=1)
        
        
        x = torch.relu(self.fc1(combined))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        
        return x.squeeze()


full_dataset = HybridMovieLensDataset(data, genre_features)


train_size = int(0.7 * len(full_dataset))
val_size = int(0.15 * len(full_dataset))
test_size = len(full_dataset) - train_size - val_size

torch.manual_seed(42)
train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
    full_dataset, [train_size, val_size, test_size]
)


batch_size = 256
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HybridRecommendationModel(
    num_users=len(user_ids), 
    num_movies=len(movie_ids),
    genre_dim=genre_features.shape[1]
).to(device)

criterion = nn.SmoothL1Loss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)


num_epochs = 30
patience = 5
best_val_loss = float('inf')
early_stop_counter = 0
train_losses = []
val_losses = []

for epoch in range(num_epochs):
    
    model.train()
    train_loss = 0.0
    
    for user_indices, movie_indices, genre_feats, ratings in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        user_indices = user_indices.to(device)
        movie_indices = movie_indices.to(device)
        genre_feats = genre_feats.to(device)
        ratings = ratings.to(device)
        
        optimizer.zero_grad()
        predictions = model(user_indices, movie_indices, genre_feats)
        loss = criterion(predictions, ratings)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        train_loss += loss.item()
    
    avg_train_loss = train_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    
    
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for user_indices, movie_indices, genre_feats, ratings in val_loader:
            user_indices = user_indices.to(device)
            movie_indices = movie_indices.to(device)
            genre_feats = genre_feats.to(device)
            ratings = ratings.to(device)
            
            predictions = model(user_indices, movie_indices, genre_feats)
            loss = criterion(predictions, ratings)
            val_loss += loss.item()
    
    avg_val_loss = val_loss / len(val_loader)
    val_losses.append(avg_val_loss)
    
    
    scheduler.step(avg_val_loss)
    
    print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {avg_train_loss:.4f} - Val Loss: {avg_val_loss:.4f}")
    
    
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        early_stop_counter = 0
        torch.save(model.state_dict(), "hybrid_model.pth")
    else:
        early_stop_counter += 1
        if early_stop_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break


model.load_state_dict(torch.load("hybrid_model.pth"))


model.eval()
test_loss = 0.0
true_ratings = []
pred_ratings = []

with torch.no_grad():
    for user_indices, movie_indices, genre_feats, ratings in test_loader:
        user_indices = user_indices.to(device)
        movie_indices = movie_indices.to(device)
        genre_feats = genre_feats.to(device)
        ratings = ratings.to(device)
        
        predictions = model(user_indices, movie_indices, genre_feats)
        loss = criterion(predictions, ratings)
        test_loss += loss.item()
        
        
        true_ratings.extend(ratings.cpu().numpy() * std_rating + mean_rating)
        pred_ratings.extend(predictions.cpu().numpy() * std_rating + mean_rating)

avg_test_loss = test_loss / len(test_loader)
rmse = np.sqrt(mean_squared_error(true_ratings, pred_ratings))
mae = mean_absolute_error(true_ratings, pred_ratings)


print(f"Test Loss: {avg_test_loss:.4f}")
print(f"Test RMSE: {rmse:.4f}")
print(f"Test MAE: {mae:.4f}")
tolerance = 1 

correct_predictions = np.sum(np.abs(np.array(pred_ratings) - np.array(true_ratings)) <= tolerance)
accuracy = (correct_predictions / len(true_ratings)) * 100

print(f"Accuracy (within {tolerance} rating): {accuracy:.2f}%")


plt.figure(figsize=(10, 6))
plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')
plt.legend()
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.savefig('hybrid_model_loss.png')


def get_hybrid_recommendations(user_id, top_n=10):
    if user_id not in user_to_idx:
        return "User not found"
    
    user_idx = user_to_idx[user_id]
    user_tensor = torch.tensor([user_idx]).to(device)
    
    
    rated_movies = set(data[data['userId'] == user_id]['movieId'])
    all_movies = set(movie_to_idx.keys())
    unrated_movies = list(all_movies - rated_movies)
    
    
    if not unrated_movies:
        return "User has rated all movies"
    
    movie_indices = [movie_to_idx[movie_id] for movie_id in unrated_movies]
    movie_tensors = torch.tensor(movie_indices).to(device)
    
    
    user_tensors = user_tensor.repeat(len(movie_indices))
    genre_tensors = genre_features[movie_tensors].to(device)
    
    
    model.eval()
    with torch.no_grad():
        predictions = model(user_tensors, movie_tensors, genre_tensors)
        predictions = predictions * std_rating + mean_rating
        predictions = torch.clamp(predictions, 0.5, 5.0)
    
    
    pred_df = pd.DataFrame({
        'movieId': unrated_movies,
        'predicted_rating': predictions.cpu().numpy()
    })
    
    
    top_recs = pred_df.sort_values('predicted_rating', ascending=False).head(top_n)
    result = top_recs.merge(movies, on='movieId')
    
    return result[['title', 'genres', 'predicted_rating']]


print("\nTop 5 recommendations for user 1:")
print(get_hybrid_recommendations(1, top_n=5))