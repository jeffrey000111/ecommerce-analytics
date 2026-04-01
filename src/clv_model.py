"""
Customer Lifetime Value (CLV) Prediction
Uses RFM features + Gradient Boosting to predict 90-day future spend.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')


def compute_rfm(df: pd.DataFrame, snapshot_date: pd.Timestamp) -> pd.DataFrame:
    """Compute RFM features from order history."""
    rfm = df.groupby('customer_id').agg(
        recency=('order_purchase_timestamp', lambda x: (snapshot_date - x.max()).days),
        frequency=('order_id', 'count'),
        monetary=('payment_value', 'sum'),
        avg_order_value=('payment_value', 'mean'),
        review_avg=('review_score', 'mean')
    ).reset_index()
    return rfm


def train_clv_model(orders_path: str, model_save_path: str) -> dict:
    """Train CLV prediction model and return evaluation metrics."""
    df = pd.read_csv(orders_path)
    df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])

    train_end = pd.Timestamp('2018-01-01')
    label_end = pd.Timestamp('2018-04-01')

    train_df = df[df['order_purchase_timestamp'] < train_end]
    label_df = df[
        (df['order_purchase_timestamp'] >= train_end) &
        (df['order_purchase_timestamp'] < label_end)
    ]

    rfm = compute_rfm(train_df, train_end)
    future = label_df.groupby('customer_id')['payment_value'].sum().reset_index()
    future.columns = ['customer_id', 'future_value']

    data = rfm.merge(future, on='customer_id', how='left')
    data['future_value'] = data['future_value'].fillna(0)

    feature_cols = ['recency', 'frequency', 'monetary', 'avg_order_value', 'review_avg']
    X = data[feature_cols]
    y = data['future_value']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Baseline
    baseline_rmse = np.sqrt(mean_squared_error(y_test, np.full(len(y_test), y_train.mean())))

    # Gradient Boosting
    model = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = {
        'baseline_rmse': round(baseline_rmse, 2),
        'rmse': round(np.sqrt(mean_squared_error(y_test, preds)), 2),
        'mae': round(mean_absolute_error(y_test, preds), 2),
        'r2': round(r2_score(y_test, preds), 4),
        'rmse_improvement_pct': round((baseline_rmse - np.sqrt(mean_squared_error(y_test, preds))) / baseline_rmse * 100, 1)
    }

    joblib.dump(model, model_save_path)
    return metrics


def predict_clv(model_path: str, recency: int, frequency: int,
                monetary: float, avg_order_value: float, review_avg: float) -> float:
    model = joblib.load(model_path)
    X = np.array([[recency, frequency, monetary, avg_order_value, review_avg]])
    return round(float(model.predict(X)[0]), 2)


if __name__ == '__main__':
    metrics = train_clv_model(
        'data/orders.csv',
        'models/clv_model.pkl'
    )
    print("CLV Model Results:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
