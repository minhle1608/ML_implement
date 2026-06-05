import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import torch
from pytorch_tabnet.pretraining import TabNetPretrainer
from pytorch_tabnet.tab_model import TabNetRegressor
import warnings

warnings.filterwarnings("ignore")

print("Loading data...")
df = pd.read_csv("archive/Car details v3.csv")

df = df.dropna()
df = df.drop_duplicates()

df['brand'] = df['name'].apply(lambda x: x.split()[0])
df = df.drop(columns=['name', 'torque'])  # Drop original name and torque

# Clean mileage, engine, max_power (remove units)
df['mileage'] = df['mileage'].str.replace(' kmpl', '').str.replace(' km/kg', '').astype(float)
df['engine'] = df['engine'].str.replace(' CC', '').astype(float)
df['max_power'] = df['max_power'].str.replace(' bhp', '')
df['max_power'] = pd.to_numeric(df['max_power'], errors='coerce')
df = df.dropna()

# ============================================
# 2. Encode Categorical Features
# ============================================
categorical_columns = ['brand', 'fuel', 'seller_type', 'transmission', 'owner']
label_encoders = {}

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Get cat_idxs and cat_dims for TabNet
feature_columns = ['year', 'km_driven', 'fuel', 'seller_type', 'transmission', 
                   'owner', 'mileage', 'engine', 'max_power', 'seats', 'brand']
target_column = 'selling_price'

cat_idxs = [feature_columns.index(col) for col in categorical_columns]
cat_dims = [df[col].nunique() for col in categorical_columns]

X = df[feature_columns].values
y = df[target_column].values.reshape(-1, 1)

# Log-transform target for better convergence
y = np.log1p(y)

# ============================================
# 3. Train/Validation/Test Split
# ============================================
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_valid, X_test, y_valid, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print(f"Train: {X_train.shape[0]}, Valid: {X_valid.shape[0]}, Test: {X_test.shape[0]}")

# ============================================
# 4. Self-Supervised Pre-training
# ============================================
print("\n=== Self-Supervised Pre-training ===")
unsupervised_model = TabNetPretrainer(
    cat_idxs=cat_idxs,
    cat_dims=cat_dims,
    cat_emb_dim=1,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=2e-2),
    mask_type='entmax',
    n_steps=3,
    gamma=1.3,
    n_shared=2,
    n_independent=2,
    verbose=1
)

unsupervised_model.fit(
    X_train=X_train,
    eval_set=[X_valid],
    max_epochs=100,
    patience=15,
    batch_size=256,
    virtual_batch_size=128,
    pretraining_ratio=0.5
)

# ============================================
# 5. Supervised Fine-tuning (Transfer Learning)
# ============================================
print("\n=== Supervised Fine-tuning ===")
clf = TabNetRegressor(
    cat_idxs=cat_idxs,
    cat_dims=cat_dims,
    cat_emb_dim=1,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=2e-2),
    scheduler_fn=torch.optim.lr_scheduler.StepLR,
    scheduler_params=dict(step_size=10, gamma=0.9),
    mask_type='entmax',
    n_steps=3,
    gamma=1.3,
    n_shared=2,
    n_independent=2,
    verbose=1
)

clf.fit(
    X_train, y_train,
    eval_set=[(X_valid, y_valid)],
    eval_metric=['rmse'],
    max_epochs=200,
    patience=20,
    batch_size=256,
    virtual_batch_size=128,
    from_unsupervised=unsupervised_model  # <-- Transfer learning!
)

# ============================================
# 6. Evaluation
# ============================================
print("\n=== Evaluation ===")
preds = clf.predict(X_test)

# Inverse log-transform
y_test_original = np.expm1(y_test)
preds_original = np.expm1(preds)

rmse = np.sqrt(mean_squared_error(y_test_original, preds_original))
r2 = r2_score(y_test_original, preds_original)

print(f"Test RMSE: {rmse:,.2f}")
print(f"Test R²:   {r2:.4f}")

# ============================================
# 7. Random Forest Baseline
# ============================================
print("\n=== Random Forest Baseline ===")
rf_clf = RandomForestRegressor(n_estimators=100, random_state=42)
rf_clf.fit(X_train, y_train.ravel())
rf_preds = rf_clf.predict(X_test)

# Inverse log-transform for RF
rf_preds_original = np.expm1(rf_preds)

# RF Metrics
rf_rmse = np.sqrt(mean_squared_error(y_test_original, rf_preds_original))
rf_r2 = r2_score(y_test_original, rf_preds_original)

print(f"Random Forest Test RMSE: {rf_rmse:,.2f}")
print(f"Random Forest Test R²:   {rf_r2:.4f}")

# ============================================
# 8. Comparison
# ============================================
print("\n=== Final Comparison ===")
print(f"{'Model':<20} {'RMSE':<15} {'R²':<10}")
print("-" * 45)
print(f"{'TabNet':<20} {rmse:,.2f}          {r2:.4f}")
print(f"{'Random Forest':<20} {rf_rmse:,.2f}          {rf_r2:.4f}")

if rf_r2 > r2:
    print("\nConclusion: Random Forest outperforms TabNet on this dataset.")
else:
    print("\nConclusion: TabNet outperforms Random Forest on this dataset.")

# ============================================
# 9. Save Model
# ============================================
clf.save_model("models/tabnet_pretrained_regressor")
print("\nModel saved to models/tabnet_pretrained_regressor.zip")
