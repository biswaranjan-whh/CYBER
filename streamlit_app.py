import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import io


st.set_page_config(page_title="Cyber KDD Demo", layout="wide")
st.title("Cyber — KDD Intrusion Detection ")

st.markdown("This app loads `KDDTest.csv` by default and uses `best_model.pkl` to run predictions. It also displays the saved model accuracy plots in the repository.")


@st.cache_data
def load_columns():
    columns_train = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes',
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
    columns_test = columns_train + ['difficulty_level']
    return columns_train, columns_test


@st.cache_data
def load_train(train_path='KDDTrain+.csv'):
    columns_train, _ = load_columns()
    df = pd.read_csv(train_path, header=None, names=columns_train)
    X_train = df.drop(columns=['class'])
    return X_train


@st.cache_data
def load_test(test_path='KDDTest.csv'):
    _, columns_test = load_columns()
    df = pd.read_csv(test_path, header=None, names=columns_test)
    # drop difficulty_level if present
    if 'difficulty_level' in df.columns:
        df = df.drop(columns=['difficulty_level'])
    return df


@st.cache_data
def build_preprocessors(X_train, X_sample):
    # Use known categorical columns (explicit list keeps consistency)
    cat_cols = ['protocol_type', 'service', 'flag']
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        # combine values from train and sample to avoid unseen labels
        all_vals = pd.concat([X_train[col].astype(str), X_sample.get(col, pd.Series(dtype='object')).astype(str)], axis=0)
        le.fit(all_vals)
        label_encoders[col] = le

    numeric_cols = [c for c in X_train.columns if c not in cat_cols]
    # ensure numeric columns are numeric in training set
    for col in numeric_cols:
        X_train[col] = pd.to_numeric(X_train[col], errors='coerce')

    imputer_num = SimpleImputer(strategy='mean')
    imputer_num.fit(X_train[numeric_cols])

    scaler = StandardScaler()
    scaler.fit(X_train[numeric_cols])

    return cat_cols, label_encoders, numeric_cols, imputer_num, scaler


def preprocess(df, cat_cols, label_encoders, numeric_cols, imputer_num, scaler):
    df_proc = df.copy()
    # Ensure numeric columns exist and coerce
    for col in numeric_cols:
        if col in df_proc.columns:
            df_proc[col] = pd.to_numeric(df_proc[col], errors='coerce')
        else:
            # if missing numeric column, create with NaNs so imputer can fill
            df_proc[col] = np.nan

    # Encode categorical columns
    for col in cat_cols:
        if col in df_proc.columns:
            # convert to string to avoid issues
            df_proc[col] = label_encoders[col].transform(df_proc[col].astype(str))
        else:
            # missing categorical -> fill with empty string then transform
            df_proc[col] = label_encoders[col].transform(pd.Series([''] * len(df_proc)).astype(str))

    # Impute and scale numeric columns
    df_proc[numeric_cols] = imputer_num.transform(df_proc[numeric_cols])
    df_proc[numeric_cols] = scaler.transform(df_proc[numeric_cols])
    return df_proc


def safe_load_model(path='best_model.pkl'):
    try:
        m = joblib.load(path)
        return m, None
    except Exception as e:
        return None, str(e)


st.sidebar.header('Inputs & options')
use_default = st.sidebar.checkbox('Use repository KDDTest.csv (default)', value=True)
uploaded = st.sidebar.file_uploader('Or upload a KDDTest-like CSV', type=['csv'])
show_plots = st.sidebar.checkbox('Show model accuracy plots', value=True)
max_rows = st.sidebar.number_input('Max rows to predict (0 = all)', min_value=0, max_value=10000, value=200)

col1, col2 = st.columns([2, 1])

with col2:
    if show_plots:
        try:
            st.image('model_accuracies_bar_chart.png', caption='Model accuracies (bar)')
        except Exception:
            st.info('Missing model_accuracies_bar_chart.png')
        try:
            st.image('model_accuracies_histogram.png', caption='Model accuracies (histogram)')
        except Exception:
            st.info('Missing model_accuracies_histogram.png')

with col1:
    st.header('Dataset & Predictions')
    if use_default and uploaded is None:
        try:
            test_df = load_test()
            st.success('Loaded KDDTest.csv from repo')
        except Exception as e:
            st.error(f'Failed to load KDDTest.csv: {e}')
            test_df = pd.DataFrame()
    elif uploaded is not None:
        try:
            # read without names first; we will align columns below
            raw = pd.read_csv(uploaded, header=None)
            # assign expected names up to the number of columns provided
            _, columns_test = load_columns()
            raw.columns = columns_test[:raw.shape[1]]
            if 'difficulty_level' in raw.columns:
                raw = raw.drop(columns=['difficulty_level'])
            test_df = raw
            st.success('Loaded uploaded file')
        except Exception as e:
            st.error(f'Failed to read uploaded CSV: {e}')
            test_df = pd.DataFrame()
    else:
        st.info('Select a data source from the sidebar')
        test_df = pd.DataFrame()

    if not test_df.empty:
        st.subheader('Test data preview')
        st.dataframe(test_df.head(10))

        # prepare preprocessors
        X_train = load_train()
        cat_cols, label_encoders, numeric_cols, imputer_num, scaler = build_preprocessors(X_train, test_df)

        # prepare data for prediction
        if 'class' in test_df.columns:
            X_input = test_df.drop(columns=['class'])
            y_true = test_df['class']
        else:
            X_input = test_df.copy()
            y_true = None

        X_proc = preprocess(X_input, cat_cols, label_encoders, numeric_cols, imputer_num, scaler)

        model, load_err = safe_load_model()
        if load_err:
            st.error(f'Failed to load model: {load_err}')
        elif model is None:
            st.warning('No model available')
        else:
            # limit rows
            if max_rows > 0:
                X_proc_small = X_proc.iloc[:max_rows]
                if y_true is not None:
                    y_true_small = y_true.iloc[:max_rows]
                else:
                    y_true_small = None
            else:
                X_proc_small = X_proc
                y_true_small = y_true

            preds = model.predict(X_proc_small)
            st.subheader('Predictions')
            df_out = X_input.iloc[:len(preds)].copy()
            df_out['predicted'] = preds
            if y_true_small is not None:
                # encode true labels with LabelEncoder consistent with training labels if possible
                try:
                    st.write('Accuracy on selected rows:', accuracy_score(y_true_small, preds))
                    st.text(classification_report(y_true_small, preds, zero_division=0))
                    st.write('Confusion matrix:')
                    st.write(confusion_matrix(y_true_small, preds))
                except Exception:
                    st.info('Could not compute metrics due to label format mismatch')

            st.dataframe(df_out.head(20))

            # allow download
            csv_buf = io.StringIO()
            df_out.to_csv(csv_buf, index=False)
            st.download_button('Download predictions CSV', csv_buf.getvalue(), file_name='predictions.csv')

st.markdown('---')
st.markdown('If you want the app to run without `KDDTrain+.csv`, I can update training to persist preprocessors (recommended).')
