# PyTorch Movie Recommendation System

This repository contains a robust movie recommendation system built with PyTorch. It utilizes neural collaborative filtering and a hybrid approach to predict user ratings for movies and generate personalized top-$N$ recommendations. 

## Features
* **Automated Data Pipeline:** The script automatically downloads and extracts the MovieLens `ml-latest-small` dataset from GroupLens.
* **Data Preprocessing:** Performs z-score normalization on movie ratings and encodes user and movie IDs into continuous indices.
* **Neural Collaborative Filtering (NCF):** Features the `ImprovedMovieRecommendationModel`, which utilizes user and movie embeddings passed through linear layers with Batch Normalization and Dropout to prevent overfitting.
* **Hybrid Recommendation Engine:** Features the `HybridRecommendationModel`, which enhances the standard NCF model by integrating content-based features. It uses a TF-IDF vectorizer to process movie genres and passes these alongside user and movie embeddings.
* **Advanced Training Setup:** Implements modern deep learning training techniques, including gradient clipping, early stopping, weight decay regularization, and dynamic learning rate adjustment via `ReduceLROnPlateau`.
* **Evaluation Metrics & Visualizations:** Evaluates models using Mean Squared Error (MSE), Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), and custom threshold accuracy. It also automatically generates and saves plots for loss curves, prediction scatter plots, and error distributions.
* **Inference Functions:** Includes `get_recommendations()` and `get_hybrid_recommendations()` to predict and rank the top unrated movies for specific users in a denormalized, readable format.

## Dataset
This project uses the **MovieLens Latest Small** dataset.
* Includes `ratings.csv` and `movies.csv`.
* If not found locally, the code will automatically download `ml-latest-small.zip` via `urllib` and extract it.

## Requirements
To run this code, ensure you have the following libraries installed:
* `torch` (PyTorch)
* `pandas`
* `numpy`
* `scikit-learn`
* `matplotlib`
* `tqdm`

You can install these dependencies using pip:
```bash
pip install torch pandas numpy scikit-learn matplotlib tqdm