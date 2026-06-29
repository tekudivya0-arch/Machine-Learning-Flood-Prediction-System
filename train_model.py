import pandas as pd
import numpy as np
import joblib  # Using joblib as specified in your Application Layer diagram
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# 1. DATA LAYER: Dataset Simulation 
# (Replace this with pd.read_csv('your_dataset.csv') if you have a physical file)
np.random.seed(42)
data_size = 2500
data = {
    'Annual_Rainfall': np.random.uniform(1000, 5000, data_size),
    'Cloud_Visibility': np.random.uniform(2, 10, data_size),
    'Seasonal_Rainfall': np.random.uniform(400, 2500, data_size),
}
df = pd.DataFrame(data)
# Ground truth simulation rule
df['Flood'] = np.where((df['Seasonal_Rainfall'] > 1500) & (df['Cloud_Visibility'] < 4.5), 1, 0)

X = df[['Annual_Rainfall', 'Cloud_Visibility', 'Seasonal_Rainfall']]
y = df['Flood']

# 2. DATA LAYER: Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. DATA LAYER: Data Preprocessing & Feature Engineering (Scaling)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. ML LAYER: Model Training (XGBoost)
print("--- Training XGBoost Model ---")
model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
model.fit(X_train_scaled, y_train)

# Validation Assessment
predictions = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, predictions)
print(f"XGBoost Test Accuracy: {accuracy * 100:.2f}%")

# 5. DATA LAYER: Model & Scaler Saved
joblib.dump(model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Successfully saved 'model.pkl' and 'scaler.pkl' to root directory.")