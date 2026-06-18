import pandas as pd
import numpy as np
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def main():
    print("Loading datasets...")
    # Load Data
    orders = pd.read_csv('data/olist_orders_dataset.csv')
    customers = pd.read_csv('data/olist_customers_dataset.csv')
    items = pd.read_csv('data/olist_order_items_dataset.csv')
    sellers = pd.read_csv('data/olist_sellers_dataset.csv')
    products = pd.read_csv('data/olist_products_dataset.csv')
    translation = pd.read_csv('data/product_category_name_translation.csv')

    print("Merging datasets...")
    # Merge Data
    orders = orders[(orders['order_status'] == 'delivered') & (orders['order_delivered_customer_date'].notnull())]

    df = pd.merge(orders, customers, on='customer_id', how='inner')
    df = pd.merge(df, items, on='order_id', how='inner')
    df = pd.merge(df, sellers, on='seller_id', how='inner')

    products = pd.merge(products, translation, on='product_category_name', how='left')
    products['product_category_name_english'] = products['product_category_name_english'].fillna('others')

    df = pd.merge(df, products, on='product_id', how='inner')

    print("Data Guardrails & Feature Engineering...")
    df['order_delivered_customer_date'] = pd.to_datetime(df['order_delivered_customer_date'])
    df['order_estimated_delivery_date'] = pd.to_datetime(df['order_estimated_delivery_date'])
    df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])

    # Target Label: 1: Terlambat, 0: Tepat Waktu
    df['is_late'] = (df['order_delivered_customer_date'] > df['order_estimated_delivery_date']).astype(int)

    # Guardrail: Maximum weight 30Kg
    df = df[df['product_weight_g'] <= 30000].copy()

    # Peak Season Feature (November & December)
    df['is_peak_season'] = df['order_purchase_timestamp'].dt.month.isin([11, 12]).astype(int)

    df['rute_distribusi'] = df['seller_state'] + "_" + df['customer_state']
    df['volume_cm3'] = df['product_length_cm'] * df['product_width_cm'] * df['product_height_cm']
    df['densitas_kargo'] = df['product_weight_g'] / (df['volume_cm3'] + 1)
    df['ongkir_per_gram'] = df['freight_value'] / (df['product_weight_g'] + 1)

    print("Exporting vitals.json manifest...")
    unique_rute = sorted(df['rute_distribusi'].unique().tolist())
    unique_category = sorted(df['product_category_name_english'].unique().tolist())
    
    with open('vitals.json', 'w') as f:
        json.dump({
            "rute_distribusi": unique_rute,
            "product_category_name_english": unique_category
        }, f)
    
    print("Preparing training data...")
    # Added is_peak_season to features
    features = ['rute_distribusi', 'product_category_name_english', 'product_weight_g', 'volume_cm3', 'densitas_kargo', 'price', 'freight_value', 'ongkir_per_gram', 'is_peak_season']
    target = 'is_late'

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Building Pipeline...")
    # Column Transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), ['rute_distribusi', 'product_category_name_english']),
            ('num', StandardScaler(), ['product_weight_g', 'volume_cm3', 'densitas_kargo', 'price', 'freight_value', 'ongkir_per_gram', 'is_peak_season'])
        ]
    )

    # Model
    scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=42, eval_metric='logloss'))
    ])

    print("Training Model (this might take a minute)...")
    model.fit(X_train, y_train)

    print("Evaluating Model and Tuning Threshold...")
    y_proba = model.predict_proba(X_test)[:, 1]
    
    best_threshold = 0.5
    print(f"Menggunakan threshold standar: {best_threshold:.2f} (Mengutamakan Recall Keterlambatan)")

    # Generate metrics based on best threshold
    y_pred_best = (y_proba >= best_threshold).astype(int)
    report = classification_report(y_test, y_pred_best, output_dict=True)
    cm = confusion_matrix(y_test, y_pred_best).tolist()
    
    metrics = {
        "precision_0": report['0']['precision'],
        "recall_0": report['0']['recall'],
        "f1_0": report['0']['f1-score'],
        "precision_1": report['1']['precision'],
        "recall_1": report['1']['recall'],
        "f1_1": report['1']['f1-score'],
        "accuracy": report['accuracy'],
        "macro_f1": report['macro avg']['f1-score'],
        "confusion_matrix": cm,
        "optimal_threshold": float(best_threshold)
    }
    
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f)

    print("Exporting Pipeline...")
    joblib.dump(model, 'logitrack_production_pipeline.pkl', compress=3)
    print("Finished! logitrack_production_pipeline.pkl has been created.")

if __name__ == "__main__":
    main()
