import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
import lightgbm as lgb
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import joblib
import matplotlib.pyplot as plt

# ===============================
# 1. Load Train & Test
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

# Define dtypes to avoid warnings
dtype_dict = {col: 'float64' for col in columns if col not in ['protocol_type', 'service', 'flag', 'class']}

# Load CSVs
train_df = pd.read_csv("KDDTrain+.csv", sep=",", header=None, names=columns, dtype=dtype_dict, skiprows=1)
test_df = pd.read_csv("KDDTest.csv", sep=",", header=None, names=columns + ['difficulty_level'], dtype=dtype_dict, skiprows=1)

# Drop "difficulty_level" from test
test_df.drop("difficulty_level", axis=1, inplace=True, errors='ignore')

print("Train shape:", train_df.shape)
print("Test shape: ", test_df.shape)

# ===============================
# 2. Split Features and Labels
# ===============================
target_col = "class"
X_train_orig = train_df.drop(columns=[target_col])  # Save original for label encoder
y_train_orig = train_df[target_col]
X_test_orig = test_df.drop(columns=[target_col])    # Save original for label encoder

X_train = X_train_orig.copy()
y_train = y_train_orig.copy()
X_test = X_test_orig.copy()
y_test = test_df[target_col]

print("Train shape:", X_train.shape)
print("Test shape: ", X_test.shape)

# ===============================
# 3. Preprocessing
# ===============================
cat_cols = ['protocol_type', 'service', 'flag']
numeric_cols = [c for c in X_train.columns if c not in cat_cols]

# Store label encoders for later use
label_encoders = {}

# Encode categorical features
for col in cat_cols:
    le = LabelEncoder()
    all_vals = pd.concat([X_train_orig[col], X_test_orig[col]], axis=0).astype(str)
    le.fit(all_vals)
    X_train[col] = le.transform(X_train[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))
    label_encoders[col] = le  # Save the label encoder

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
# 4. Apply SMOTE
# ===============================
print("Before SMOTE:", np.bincount(y_train))
class_counts = np.bincount(y_train)
min_class_count = np.min(class_counts[np.nonzero(class_counts)])

k_neighbors = min(5, min_class_count - 1)

if k_neighbors > 0:
    smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    print("After SMOTE:", np.bincount(y_train))
else:
    print("Skipping SMOTE: minority class has 1 or fewer samples.")

# ===============================
# 5. Model Training and Hyperparameter Tuning with GPU Support
# ===============================
# Check if GPU is available
try:
    from xgboost import XGBClassifier
    xgb_gpu_params = {'tree_method': 'gpu_hist', 'gpu_id': 0}
    # Test if GPU is available
    xgb_test = XGBClassifier(**xgb_gpu_params, n_estimators=10)
    xgb_test.fit(X_train[:100], y_train[:100])
    use_gpu = True
    print("GPU support enabled for XGBoost")
except:
    xgb_gpu_params = {}
    use_gpu = False
    print("GPU not available, using CPU for XGBoost")

# Define models with GPU support where available
models = {
    "RandomForest": RandomForestClassifier(random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(
        use_label_encoder=False, 
        eval_metric="logloss", 
        random_state=42,
        **xgb_gpu_params  # Add GPU parameters if available
    ),
    "LightGBM": lgb.LGBMClassifier(random_state=42, device='gpu' if use_gpu else 'cpu'),
    "CatBoost": CatBoostClassifier(
        random_state=42, 
        verbose=0,
        task_type="GPU" if use_gpu else "CPU",
        devices='0' if use_gpu else None
    ),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "MLP": MLPClassifier(max_iter=500, random_state=42)
}

param_grids = {
    "RandomForest": {
        'n_estimators': [200, 300],
        'max_depth': [30, 40],
        'min_samples_leaf': [1, 2]
    },
    "XGBoost": {
        'n_estimators': [200, 300],
        'max_depth': [10, 15],
        'learning_rate': [0.05, 0.1]
    },
    "LightGBM": {
        'n_estimators': [200, 300],
        'max_depth': [20, 30],
        'learning_rate': [0.05, 0.1]
    },
    "CatBoost": {
        'iterations': [200, 300],
        'depth': [10, 12],
        'learning_rate': [0.05, 0.1]
    },
    "DecisionTree": {
        'max_depth': [20, 30],
        'min_samples_leaf': [1, 2]
    },
    "MLP": {
        'hidden_layer_sizes': [(128, 64), (64, 32, 16)],
        'alpha': [0.001, 0.01]
    }
}

results = {}
best_estimators = {}

for name in models:
    print(f"\nTraining and tuning {name}...")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    grid_search = GridSearchCV(models[name], param_grids[name], cv=cv, n_jobs=-1, verbose=2, scoring='accuracy')
    grid_search.fit(X_train, y_train)
    best_estimators[name] = grid_search.best_estimator_
    print(f"Best parameters for {name}: {grid_search.best_params_}")
    
    y_pred = best_estimators[name].predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ===============================
# 6. Voting Ensemble
# ===============================
print("\nTraining Voting Ensemble...")
voting_clf = VotingClassifier(
    estimators=[(name, est) for name, est in best_estimators.items()],
    voting="soft" # Use soft voting for better performance
)
voting_clf.fit(X_train, y_train)
y_pred_voting = voting_clf.predict(X_test)
acc_voting = accuracy_score(y_test, y_pred_voting)
results["VotingEnsemble"] = acc_voting
print(f"Voting Ensemble Accuracy: {acc_voting:.4f}")
print(classification_report(y_test, y_pred_voting, digits=4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_voting))

# ===============================
# 7. Final Results and Saving Best Model
# ===============================
best_model_name = max(results, key=results.get)
best_model = best_estimators[best_model_name] if best_model_name != "VotingEnsemble" else voting_clf
best_accuracy = results[best_model_name]

joblib.dump(best_model, 'best_model.pkl')

# Save preprocessing components
preprocessing_components = {
    'label_encoders': label_encoders,
    'scaler': scaler,
    'cat_cols': cat_cols,
    'numeric_cols': numeric_cols
}

joblib.dump(preprocessing_components, 'preprocessing_components.pkl')
print(f"\nBest model ({best_model_name}) saved to best_model.pkl with accuracy: {best_accuracy:.4f}")
print("Preprocessing components saved to preprocessing_components.pkl")

# ===============================
# 8. Final Results and Plots
# ===============================
print("\n=== Final Results ===")
for model, acc in results.items():
    print(f"{model}: {acc:.4f}")

# Bar chart of model accuracies
plt.figure(figsize=(12, 7))
plt.bar(results.keys(), results.values())
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("model_accuracies_bar_chart.png")
print("\nBar chart of model accuracies saved to model_accuracies_bar_chart.png")

# Histogram of model accuracies
plt.figure(figsize=(10, 6))
plt.hist(list(results.values()), bins=5)
plt.xlabel("Accuracy")
plt.ylabel("Frequency")
plt.title("Histogram of Model Accuracies")
plt.tight_layout()
plt.savefig("model_accuracies_histogram.png")
print("Histogram of model accuracies saved to model_accuracies_histogram.png")