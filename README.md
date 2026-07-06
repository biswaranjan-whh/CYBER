git config --global --list# Cybersecurity Threat Detection System

This application uses machine learning to detect potential cyber threats based on network traffic data.

## Features

- Real-time threat detection using ensemble machine learning models
- Analysis of 41 network traffic features
- Both manual input and batch processing capabilities
- Interactive web interface built with Streamlit
- Visualizations of prediction confidence

## Prerequisites

Make sure you have Python installed along with the required packages:

```bash
pip install streamlit pandas numpy scikit-learn joblib matplotlib
```

## Files in this Repository

- `cybersecurity.py` - Main script for training the machine learning model
- `app.py` - Streamlit web application for threat detection
- `best_model.pkl` - Pre-trained machine learning model
- `preprocessing_components.pkl` - Preprocessing components (scalers, encoders)
- `KDDTrain+.csv` - Training dataset
- `KDDTest.csv` - Test dataset
- `sample_data.csv` - Sample data for batch processing
- `model_accuracies_bar_chart.png` - Model performance visualization
- `model_accuracies_histogram.png` - Model performance visualization

## How to Run the Application

1. Make sure all required files are in the same directory
2. Run the Streamlit application:

```bash
python -m streamlit run app.py
```

3. Open your web browser and go to the URL provided (typically http://localhost:8501)

## How to Use the Application

### Manual Input
1. Navigate to the "Basic Connection", "Traffic Metrics", and "Host-based Features" tabs
2. Enter the network traffic features
3. Click "Analyze Network Traffic"
4. View the threat detection results and confidence scores

### Batch Processing
1. Go to the "File Upload" tab
2. Upload a CSV file with network traffic data (use `sample_data.csv` as a reference)
3. Click "Analyze Uploaded Data"
4. View the batch analysis results and download them if needed

## Data Format for Batch Processing

The CSV file should contain the following columns:
```
duration,protocol_type,service,flag,src_bytes,dst_bytes,land,wrong_fragment,urgent,hot,num_failed_logins,logged_in,num_compromised,root_shell,su_attempted,num_root,num_file_creations,num_shells,num_access_files,num_outbound_cmds,is_host_login,is_guest_login,count,srv_count,serror_rate,srv_serror_rate,rerror_rate,srv_rerror_rate,same_srv_rate,diff_srv_rate,srv_diff_host_rate,dst_host_count,dst_host_srv_count,dst_host_same_srv_rate,dst_host_diff_srv_rate,dst_host_same_src_port_rate,dst_host_srv_diff_host_rate,dst_host_serror_rate,dst_host_srv_serror_rate,dst_host_rerror_rate,dst_host_srv_rerror_rate
```

## Model Information

The model was trained on the KDD Cup 1999 dataset, a standard benchmark for network intrusion detection systems. It uses an ensemble of machine learning algorithms to classify network traffic as either normal or potentially threatening.

## Disclaimer

This tool is for demonstration purposes and should be used alongside professional cybersecurity tools. It is not a replacement for comprehensive security measures.