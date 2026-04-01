"""
Collaborative Filtering Recommendation System
Uses Matrix Factorization (SVD via SGD) on user-item review ratings.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import warnings
warnings.filterwarnings('ignore')


def build_ratings_matrix(orders_path: str):
    """Build user-item ratings from order reviews."""
    df = pd.read_csv(orders_path)
    ratings = df.groupby(['customer_id', 'product_id'])['review_score'].mean().reset_index()
    ratings.columns = ['user', 'item', 'rating']

    user_counts = ratings['user'].value_counts()
    item_counts = ratings['item'].value_counts()
    ratings = ratings[
        ratings['user'].isin(user_counts[user_counts >= 2].index) &
        ratings['item'].isin(item_counts[item_counts >= 5].index)
    ].reset_index(drop=True)

    user2idx = {u: i for i, u in enumerate(ratings['user'].unique())}
    item2idx = {it: i for i, it in enumerate(ratings['item'].unique())}
    ratings['user_idx'] = ratings['user'].map(user2idx)
    ratings['item_idx'] = ratings['item'].map(item2idx)

    return ratings, user2idx, item2idx


def _sgd_mf(train_data, n_users, n_items, n_factors=20, n_epochs=20, lr=0.005, reg=0.02):
    """Stochastic Gradient Descent Matrix Factorization."""
    U = np.random.normal(0, 0.1, (n_users, n_factors))
    V = np.random.normal(0, 0.1, (n_items, n_factors))
    bu = np.zeros(n_users)
    bv = np.zeros(n_items)
    global_mean = train_data['rating'].mean()

    for _ in range(n_epochs):
        for _, row in train_data.iterrows():
            u, i, r = int(row['user_idx']), int(row['item_idx']), row['rating']
            pred = global_mean + bu[u] + bv[i] + U[u] @ V[i]
            err = r - pred
            bu[u] += lr * (err - reg * bu[u])
            bv[i] += lr * (err - reg * bv[i])
            U[u] += lr * (err * V[i] - reg * U[u])
            V[i] += lr * (err * U[u] - reg * V[i])

    return U, V, bu, bv, global_mean


def train_recommender(orders_path: str, meta_save_path: str, n_factors: int = 20) -> dict:
    """Train recommender with 5-fold CV and return metrics."""
    ratings, user2idx, item2idx = build_ratings_matrix(orders_path)
    n_users, n_items = len(user2idx), len(item2idx)

    print(f"Ratings matrix: {len(ratings)} interactions, {n_users} users, {n_items} items")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rmse_scores, mae_scores = [], []

    for fold, (train_idx, test_idx) in enumerate(kf.split(ratings)):
        train = ratings.iloc[train_idx]
        test = ratings.iloc[test_idx]

        U, V, bu, bv, gm = _sgd_mf(train, n_users, n_items, n_factors=n_factors, n_epochs=15)

        preds, actuals = [], []
        for _, row in test.iterrows():
            u, i, r = int(row['user_idx']), int(row['item_idx']), row['rating']
            pred = np.clip(gm + bu[u] + bv[i] + U[u] @ V[i], 1, 5)
            preds.append(pred)
            actuals.append(r)

        rmse = np.sqrt(mean_squared_error(actuals, preds))
        mae = mean_absolute_error(actuals, preds)
        rmse_scores.append(rmse)
        mae_scores.append(mae)

    metrics = {
        'rmse_cv_mean': round(np.mean(rmse_scores), 4),
        'rmse_cv_std': round(np.std(rmse_scores), 4),
        'mae_cv_mean': round(np.mean(mae_scores), 4),
        'n_users': n_users,
        'n_items': n_items,
        'n_interactions': len(ratings)
    }

    meta = {'user2idx': user2idx, 'item2idx': item2idx,
            'n_factors': n_factors, **metrics}
    joblib.dump(meta, meta_save_path)
    return metrics


if __name__ == '__main__':
    metrics = train_recommender('data/orders.csv', 'models/rec_meta.pkl')
    print("Recommender Results:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
