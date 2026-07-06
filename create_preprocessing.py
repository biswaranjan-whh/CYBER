import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib

# Load the training data to create preprocessing components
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

# Define dtypes to avoid warnings
dtype_dict = {col: 'float64' for col in columns if col not in ['protocol_type', 'service', 'flag', 'class']}

# Load CSVs
train_df = pd.read_csv("KDDTrain+.csv", sep=",", header=None, names=columns, dtype=dtype_dict, skiprows=1)

# Split features and labels
target_col = "class"
X_train = train_df.drop(columns=[target_col])

# Define categorical and numeric columns
cat_cols = ['protocol_type', 'service', 'flag']
numeric_cols = [c for c in X_train.columns if c not in cat_cols]

# Create and fit label encoders
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    # Fit on unique values from training data
    unique_vals = X_train[col].astype(str).unique()
    le.fit(unique_vals)
    label_encoders[col] = le
    print(f"Label encoder for {col} created with {len(unique_vals)} classes")

# Create and fit scaler
scaler = StandardScaler()
# Fit on numeric columns (using sample to avoid memory issues)
sample_data = X_train[numeric_cols].sample(n=min(10000, len(X_train)), random_state=42)
scaler.fit(sample_data)

# Create preprocessing components dictionary
preprocessing_components = {
    'label_encoders': label_encoders,
    'scaler': scaler,
    'cat_cols': cat_cols,
    'numeric_cols': numeric_cols
}

# Save preprocessing components
joblib.dump(preprocessing_components, 'preprocessing_components.pkl')
print("Preprocessing components saved to preprocessing_components.pkl")

# Test loading
loaded_preprocessing = joblib.load('preprocessing_components.pkl')
print("Preprocessing components loaded successfully")
print(f"Label encoders: {list(loaded_preprocessing['label_encoders'].keys())}")
print(f"Numeric columns: {len(loaded_preprocessing['numeric_cols'])}")