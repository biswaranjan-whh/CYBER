import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# ===============================
# 1. Load Train & Test Data (for fitting preprocessors)
# ===============================
columns = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes',
       'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
       'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
       'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
       'num_access_files', 'num_outbound_cmds', 'is_host_login',
       'is_guest_login', 'count', 'srv_count', 'serror_rate',
       'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
       'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
       'dst_host_srv_count', 'dst_host_same_srv_rate',
       'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
       'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
       'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
       'dst_host_srv_rerror_rate', 'class']

dtype_dict = {col: 'float64' for col in columns if col not in ['protocol_type', 'service', 'flag', 'class']}

train_df = pd.read_csv("KDDTrain+.csv", sep=",", header=None, names=columns, dtype=dtype_dict, skiprows=1)
test_df = pd.read_csv("KDDTest.csv", sep=",", header=None, names=columns + ['difficulty_level'], dtype=dtype_dict, skiprows=1)
test_df.drop("difficulty_level", axis=1, inplace=True, errors='ignore')

# ===============================
# 2. Preprocessing
# ===============================
target_col = "class"
X_train = train_df.drop(columns=[target_col])
y_train = train_df[target_col]
X_test = test_df.drop(columns=[target_col])
y_test = test_df[target_col]

cat_cols = ['protocol_type', 'service', 'flag']
numeric_cols = [c for c in X_train.columns if c not in cat_cols]

# Encode categorical features
for col in cat_cols:
    le = LabelEncoder()
    all_vals = pd.concat([X_train[col], X_test[col]], axis=0).astype(str)
    le.fit(all_vals)
    X_train[col] = le.transform(X_train[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))

# Impute missing values
imputer_num = SimpleImputer(strategy="mean")
X_train[numeric_cols] = imputer_num.fit_transform(X_train[numeric_cols])
X_test[numeric_cols]  = imputer_num.transform(X_test[numeric_cols])

# Encode target labels
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(y_train)
y_test  = label_encoder.transform(y_test)

# Standardize numeric features
scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols]  = scaler.transform(X_test[numeric_cols])

# ===============================
# 3. Load Saved Model and Evaluate
# ===============================
print("Loading saved model...")
best_model = joblib.load('best_model.pkl')
print(f"Model loaded: {type(best_model).__name__}")

# Check if model supports GPU and enable it
try:
    if hasattr(best_model, 'set_params'):
        # For XGBoost
        if 'XGB' in type(best_model).__name__:
            best_model.set_params(tree_method='gpu_hist', gpu_id=0)
        # For LightGBM
        elif 'LGBM' in type(best_model).__name__:
            best_model.set_params(device='gpu')
        # For CatBoost
        elif 'CatBoost' in type(best_model).__name__:
            best_model.set_params(task_type="GPU", devices='0')
    print("GPU support enabled for the model")
except Exception as e:
    print(f"Could not enable GPU support: {e}")

print("\nEvaluating model on test data...")
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))