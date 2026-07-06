import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import io

# Set page configuration
st.set_page_config(
    page_title="Cybersecurity Threat Detection",
    page_icon="🔒",
    layout="wide"
)

# Title and description
st.title("🔒 Cybersecurity Threat Detection System")
st.markdown("""
This application uses machine learning to detect potential cyber threats based on network traffic data.
Enter the network traffic features below to get a threat prediction.
""")

# Load the trained model and preprocessing components
@st.cache_resource
def load_model_and_preprocessing():
    try:
        model = joblib.load('best_model.pkl')
        preprocessing = joblib.load('preprocessing_components.pkl')
        return model, preprocessing
    except FileNotFoundError as e:
        st.error(f"Required files not found: {str(e)}")
        st.info("Make sure 'best_model.pkl' and 'preprocessing_components.pkl' are in the current directory.")
        return None, None
    except Exception as e:
        st.error(f"Error loading model or preprocessing components: {str(e)}")
        return None, None

# Define feature columns (41 features without the target 'class')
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
           'dst_host_srv_rerror_rate']

# Categorical feature options
protocol_options = ['tcp', 'udp', 'icmp']
service_options = ['aol', 'auth', 'bgp', 'courier', 'csnet_ns', 'ctf', 'daytime', 
                   'discard', 'domain', 'domain_u', 'echo', 'eco_i', 'ecr_i', 'efs',
                   'exec', 'finger', 'ftp', 'ftp_data', 'gopher', 'harvest', 'hostnames',
                   'http', 'http_2784', 'http_443', 'http_8001', 'imap4', 'IRC', 'iso_tsap',
                   'klogin', 'kshell', 'ldap', 'link', 'login', 'mtp', 'name', 'netbios_dgm',
                   'netbios_ns', 'netbios_ssn', 'netstat', 'nnsp', 'nntp', 'ntp', 'other',
                   'pm_dump', 'pop_2', 'pop_3', 'printer', 'private', 'red_i', 'remote_job',
                   'rje', 'shell', 'smtp', 'sql_net', 'ssh', 'sunrpc', 'supdup', 'systat',
                   'telnet', 'tftp_u', 'tim_i', 'urh_i', 'urp_i', 'vmnet', 'whois', 'X11',
                   'Z39_50']
flag_options = ['OTH', 'REJ', 'RSTO', 'RSTOS0', 'RSTR', 'S0', 'S1', 'S2', 'S3', 'SF', 'SH']

# Create tabs for better organization
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Basic Connection", "Traffic Metrics", "Host-based Features", "File Upload", "Preset Values"])

# Tab 1: Basic Connection Info (with preset values)
with tab1:
    st.subheader("Basic Connection Information")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        duration = st.number_input("Duration (seconds)", min_value=0, value=st.session_state.get('duration', 0), help="Length of time connection was open")
        protocol_type = st.selectbox("Protocol Type", protocol_options, index=protocol_options.index(st.session_state.get('protocol_type', 'tcp')) if st.session_state.get('protocol_type', 'tcp') in protocol_options else 0, help="Type of network protocol")
        
    with col2:
        service = st.selectbox("Service", service_options, index=service_options.index(st.session_state.get('service', 'http')) if st.session_state.get('service', 'http') in service_options else 0, help="Network service used")
        flag = st.selectbox("Flag", flag_options, index=flag_options.index(st.session_state.get('flag', 'SF')) if st.session_state.get('flag', 'SF') in flag_options else 0, help="Connection status flag")
        
    with col3:
        src_bytes = st.number_input("Source Bytes", min_value=0, value=st.session_state.get('src_bytes', 0), help="Number of data bytes from source to destination")
        dst_bytes = st.number_input("Destination Bytes", min_value=0, value=st.session_state.get('dst_bytes', 0), help="Number of data bytes from destination to source")

# Tab 2: Traffic Metrics (with preset values)
with tab2:
    st.subheader("Connection Statistics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        land = st.checkbox("Land", value=st.session_state.get('land', False), help="If source and destination IP addresses are equal")
        logged_in = st.checkbox("Logged In", value=st.session_state.get('logged_in', False), help="If user is logged in")
        is_host_login = st.checkbox("Host Login", value=st.session_state.get('is_host_login', False), help="If user is logged in as super user or root")
        is_guest_login = st.checkbox("Guest Login", value=st.session_state.get('is_guest_login', False), help="If user is logged in as guest")
        
    with col2:
        wrong_fragment = st.number_input("Wrong Fragments", min_value=0, value=st.session_state.get('wrong_fragment', 0), help="Number of wrong fragments")
        urgent = st.number_input("Urgent Packets", min_value=0, value=st.session_state.get('urgent', 0), help="Number of urgent packets")
        hot = st.number_input("Hot Indicators", min_value=0, value=st.session_state.get('hot', 0), help="Number of hot indicators")
        num_failed_logins = st.number_input("Failed Logins", min_value=0, value=st.session_state.get('num_failed_logins', 0), help="Number of failed login attempts")
        
    with col3:
        num_compromised = st.number_input("Compromised Conditions", min_value=0, value=st.session_state.get('num_compromised', 0), help="Number of compromised conditions")
        root_shell = st.number_input("Root Shell Access", min_value=0, value=st.session_state.get('root_shell', 0), help="Number of root shell accesses")
        su_attempted = st.number_input("SU Attempts", min_value=0, value=st.session_state.get('su_attempted', 0), help="Number of super user attempts")
        num_root = st.number_input("Root Accesses", min_value=0, value=st.session_state.get('num_root', 0), help="Number of root accesses")
        
    with col4:
        num_file_creations = st.number_input("File Creations", min_value=0, value=st.session_state.get('num_file_creations', 0), help="Number of file creation operations")
        num_shells = st.number_input("Shell Prompts", min_value=0, value=st.session_state.get('num_shells', 0), help="Number of shell prompts")
        num_access_files = st.number_input("Accessed Files", min_value=0, value=st.session_state.get('num_access_files', 0), help="Number of accessed files")
        num_outbound_cmds = st.number_input("Outbound Commands", min_value=0, value=st.session_state.get('num_outbound_cmds', 0), help="Number of outbound commands")

# Tab 3: Host-based Features (with preset values)
with tab3:
    st.subheader("Host-based Features")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        count = st.number_input("Count", min_value=0, value=st.session_state.get('count', 0), help="Number of connections to same host in past 2 seconds")
        srv_count = st.number_input("Service Count", min_value=0, value=st.session_state.get('srv_count', 0), help="Number of connections to same service in past 2 seconds")
        serror_rate = st.slider("SYN Error Rate", 0.0, 1.0, value=float(st.session_state.get('serror_rate', 0.0)), help="Percentage of connections with SYN errors")
        srv_serror_rate = st.slider("Service SYN Error Rate", 0.0, 1.0, value=float(st.session_state.get('srv_serror_rate', 0.0)), help="Percentage of connections with SYN errors for same service")
        
    with col2:
        rerror_rate = st.slider("REJ Error Rate", 0.0, 1.0, value=float(st.session_state.get('rerror_rate', 0.0)), help="Percentage of connections with REJ errors")
        srv_rerror_rate = st.slider("Service REJ Error Rate", 0.0, 1.0, value=float(st.session_state.get('srv_rerror_rate', 0.0)), help="Percentage of connections with REJ errors for same service")
        same_srv_rate = st.slider("Same Service Rate", 0.0, 1.0, value=float(st.session_state.get('same_srv_rate', 0.0)), help="Percentage of connections to same service")
        diff_srv_rate = st.slider("Different Service Rate", 0.0, 1.0, value=float(st.session_state.get('diff_srv_rate', 0.0)), help="Percentage of connections to different services")
        
    with col3:
        srv_diff_host_rate = st.slider("Service Different Host Rate", 0.0, 1.0, value=float(st.session_state.get('srv_diff_host_rate', 0.0)), help="Percentage of connections to same service but different hosts")
        dst_host_count = st.number_input("Destination Host Count", min_value=0, value=st.session_state.get('dst_host_count', 0), help="Number of connections to same destination host")
        dst_host_srv_count = st.number_input("Destination Host Service Count", min_value=0, value=st.session_state.get('dst_host_srv_count', 0), help="Number of connections to same destination host and service")
        dst_host_same_srv_rate = st.slider("Destination Host Same Service Rate", 0.0, 1.0, value=float(st.session_state.get('dst_host_same_srv_rate', 0.0)), help="Percentage of connections to same service for destination host")
        
    st.subheader("Additional Host-based Features")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        dst_host_diff_srv_rate = st.slider("Destination Host Different Service Rate", 0.0, 1.0, value=float(st.session_state.get('dst_host_diff_srv_rate', 0.0)), help="Percentage of connections to different services for destination host")
        dst_host_same_src_port_rate = st.slider("Destination Host Same Source Port Rate", 0.0, 1.0, value=float(st.session_state.get('dst_host_same_src_port_rate', 0.0)), help="Percentage of connections to same source port for destination host")
        
    with col2:
        dst_host_srv_diff_host_rate = st.slider("Destination Host Service Different Host Rate", 0.0, 1.0, value=float(st.session_state.get('dst_host_srv_diff_host_rate', 0.0)), help="Percentage of connections to same service but different hosts for destination host")
        dst_host_serror_rate = st.slider("Destination Host SYN Error Rate", 0.0, 1.0, value=float(st.session_state.get('dst_host_serror_rate', 0.0)), help="Percentage of connections with SYN errors for destination host")
        
    with col3:
        dst_host_srv_serror_rate = st.slider("Destination Host Service SYN Error Rate", 0.0, 1.0, value=float(st.session_state.get('dst_host_srv_serror_rate', 0.0)), help="Percentage of connections with SYN errors for same service and destination host")
        dst_host_rerror_rate = st.slider("Destination Host REJ Error Rate", 0.0, 1.0, value=float(st.session_state.get('dst_host_rerror_rate', 0.0)), help="Percentage of connections with REJ errors for destination host")
        dst_host_srv_rerror_rate = st.slider("Destination Host Service REJ Error Rate", 0.0, 1.0, value=float(st.session_state.get('dst_host_srv_rerror_rate', 0.0)), help="Percentage of connections with REJ errors for same service and destination host")

# Tab 4: File Upload
with tab4:
    st.subheader("Upload CSV Data")
    st.markdown("""
    Upload a CSV file with network traffic data for batch prediction.
    The file should contain the following columns:
    """)
    
    # Display column names
    st.code(", ".join(columns))  # All 41 columns
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            # Read the uploaded CSV file
            df = pd.read_csv(uploaded_file)
            st.write("Data Preview:")
            st.dataframe(df.head())
            
            # Check if required columns are present
            missing_cols = set(columns) - set(df.columns)
            if missing_cols:
                st.error(f"Missing columns in uploaded file: {', '.join(missing_cols)}")
            else:
                st.success("File uploaded successfully! Click 'Analyze Uploaded Data' below to process.")
                st.session_state['uploaded_data'] = df
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")

# Tab 5: Preset Values
with tab5:
    st.subheader("Preset Values")
    st.markdown("""
    Use these preset values to quickly test the model with known patterns:
    """)
    
    preset_option = st.radio(
        "Select a preset configuration:",
        ("Normal Traffic (High Confidence)", "Threat Traffic (High Confidence)", "Random Values")
    )
    
    # Store values in session state
    if 'preset_applied' not in st.session_state:
        st.session_state.preset_applied = False
    
    if st.button("Apply Preset Values"):
        st.session_state.preset_applied = True
        
        if preset_option == "Normal Traffic (High Confidence)":
            # Set session state values for normal traffic based on actual data patterns
            st.session_state.duration = 2
            st.session_state.protocol_type = 'tcp'
            st.session_state.service = 'ftp_data'
            st.session_state.flag = 'SF'
            st.session_state.src_bytes = 12983
            st.session_state.dst_bytes = 0
            st.session_state.land = False
            st.session_state.wrong_fragment = 0
            st.session_state.urgent = 0
            st.session_state.hot = 0
            st.session_state.num_failed_logins = 0
            st.session_state.logged_in = True  # Key indicator of normal traffic
            st.session_state.num_compromised = 0
            st.session_state.root_shell = 0
            st.session_state.su_attempted = 0
            st.session_state.num_root = 0
            st.session_state.num_file_creations = 0
            st.session_state.num_shells = 0
            st.session_state.num_access_files = 0
            st.session_state.num_outbound_cmds = 0
            st.session_state.is_host_login = False
            st.session_state.is_guest_login = False
            st.session_state.count = 1
            st.session_state.srv_count = 1
            st.session_state.serror_rate = 0.0  # No SYN errors
            st.session_state.srv_serror_rate = 0.0  # No service SYN errors
            st.session_state.rerror_rate = 0.0  # No REJ errors
            st.session_state.srv_rerror_rate = 0.0  # No service REJ errors
            st.session_state.same_srv_rate = 1.0  # All connections to same service
            st.session_state.diff_srv_rate = 0.0  # No different services
            st.session_state.srv_diff_host_rate = 0.0  # Same hosts
            st.session_state.dst_host_count = 134
            st.session_state.dst_host_srv_count = 86
            st.session_state.dst_host_same_srv_rate = 0.61
            st.session_state.dst_host_diff_srv_rate = 0.04
            st.session_state.dst_host_same_src_port_rate = 0.02
            st.session_state.dst_host_srv_diff_host_rate = 0.0
            st.session_state.dst_host_serror_rate = 0.0  # No destination host SYN errors
            st.session_state.dst_host_srv_serror_rate = 0.0  # No destination host service SYN errors
            st.session_state.dst_host_rerror_rate = 0.0  # No destination host REJ errors
            st.session_state.dst_host_srv_rerror_rate = 0.0  # No destination host service REJ errors
            st.success("Normal traffic preset values applied! Switch to other tabs to see the values.")
            
        elif preset_option == "Threat Traffic (High Confidence)":
            # Set session state values for threat traffic based on actual data patterns
            st.session_state.duration = 0
            st.session_state.protocol_type = 'tcp'
            st.session_state.service = 'private'
            st.session_state.flag = 'REJ'  # Key indicator of threat traffic
            st.session_state.src_bytes = 0
            st.session_state.dst_bytes = 0
            st.session_state.land = False
            st.session_state.wrong_fragment = 0
            st.session_state.urgent = 0
            st.session_state.hot = 0
            st.session_state.num_failed_logins = 0
            st.session_state.logged_in = False  # Key indicator of threat traffic
            st.session_state.num_compromised = 0
            st.session_state.root_shell = 0
            st.session_state.su_attempted = 0
            st.session_state.num_root = 0
            st.session_state.num_file_creations = 0
            st.session_state.num_shells = 0
            st.session_state.num_access_files = 0
            st.session_state.num_outbound_cmds = 0
            st.session_state.is_host_login = False
            st.session_state.is_guest_login = False
            st.session_state.count = 229
            st.session_state.srv_count = 10
            st.session_state.serror_rate = 0.0
            st.session_state.srv_serror_rate = 0.0
            st.session_state.rerror_rate = 1.0  # High REJ errors indicate threat
            st.session_state.srv_rerror_rate = 1.0  # High service REJ errors indicate threat
            st.session_state.same_srv_rate = 0.04  # Low same service rate indicates threat
            st.session_state.diff_srv_rate = 0.06  # Some different services
            st.session_state.srv_diff_host_rate = 0.0
            st.session_state.dst_host_count = 255
            st.session_state.dst_host_srv_count = 10
            st.session_state.dst_host_same_srv_rate = 0.04  # Low same service rate indicates threat
            st.session_state.dst_host_diff_srv_rate = 0.06
            st.session_state.dst_host_same_src_port_rate = 0.0
            st.session_state.dst_host_srv_diff_host_rate = 0.0
            st.session_state.dst_host_serror_rate = 0.0
            st.session_state.dst_host_srv_serror_rate = 0.0
            st.session_state.dst_host_rerror_rate = 1.0  # High REJ errors indicate threat
            st.session_state.dst_host_srv_rerror_rate = 1.0  # High service REJ errors indicate threat
            st.success("Threat traffic preset values applied! Switch to other tabs to see the values.")
            
        else:  # Random Values
            # Set session state values for random traffic
            import random
            st.session_state.duration = random.randint(0, 100)
            st.session_state.protocol_type = random.choice(['tcp', 'udp', 'icmp'])
            st.session_state.service = random.choice(['http', 'ftp_data', 'private', 'other'])
            st.session_state.flag = random.choice(['SF', 'S0', 'REJ', 'RSTO'])
            st.session_state.src_bytes = random.randint(0, 10000)
            st.session_state.dst_bytes = random.randint(0, 10000)
            st.session_state.land = random.choice([True, False])
            st.session_state.wrong_fragment = random.randint(0, 5)
            st.session_state.urgent = random.randint(0, 5)
            st.session_state.hot = random.randint(0, 10)
            st.session_state.num_failed_logins = random.randint(0, 5)
            st.session_state.logged_in = random.choice([True, False])
            st.session_state.num_compromised = random.randint(0, 5)
            st.session_state.root_shell = random.randint(0, 2)
            st.session_state.su_attempted = random.randint(0, 2)
            st.session_state.num_root = random.randint(0, 5)
            st.session_state.num_file_creations = random.randint(0, 5)
            st.session_state.num_shells = random.randint(0, 5)
            st.session_state.num_access_files = random.randint(0, 5)
            st.session_state.num_outbound_cmds = random.randint(0, 2)
            st.session_state.is_host_login = random.choice([True, False])
            st.session_state.is_guest_login = random.choice([True, False])
            st.session_state.count = random.randint(1, 255)
            st.session_state.srv_count = random.randint(1, 100)
            st.session_state.serror_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.srv_serror_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.rerror_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.srv_rerror_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.same_srv_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.diff_srv_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.srv_diff_host_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.dst_host_count = random.randint(1, 255)
            st.session_state.dst_host_srv_count = random.randint(1, 255)
            st.session_state.dst_host_same_srv_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.dst_host_diff_srv_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.dst_host_same_src_port_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.dst_host_srv_diff_host_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.dst_host_serror_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.dst_host_srv_serror_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.dst_host_rerror_rate = round(random.uniform(0.0, 1.0), 2)
            st.session_state.dst_host_srv_rerror_rate = round(random.uniform(0.0, 1.0), 2)
            st.success("Random values applied! Switch to other tabs to see the values.")

# Submit buttons
col1, col2 = st.columns(2)
with col1:
    submitted = st.button("🔍 Analyze Network Traffic", type="primary", use_container_width=True)

with col2:
    batch_analysis = st.button("📊 Analyze Uploaded Data", type="secondary", use_container_width=True, 
                              disabled='uploaded_data' not in st.session_state)

# Prediction section
if submitted or batch_analysis:
    with st.spinner("Analyzing network traffic..."):
        # Load model and preprocessing components
        model, preprocessing = load_model_and_preprocessing()
        if model is None or preprocessing is None:
            st.stop()
        
        # Prepare data based on input method
        if batch_analysis and 'uploaded_data' in st.session_state:
            # Use uploaded data
            input_data = st.session_state['uploaded_data'].copy()
            st.subheader("Batch Analysis Results")
        else:
            # Use form data - FIXED: Now correctly using all 41 columns
            input_data = pd.DataFrame([[
                duration, protocol_type, service, flag, src_bytes,
                dst_bytes, int(land), wrong_fragment, urgent, hot,
                num_failed_logins, int(logged_in), num_compromised, root_shell,
                su_attempted, num_root, num_file_creations, num_shells,
                num_access_files, num_outbound_cmds, int(is_host_login),
                int(is_guest_login), count, srv_count, serror_rate,
                srv_serror_rate, rerror_rate, srv_rerror_rate, same_srv_rate,
                diff_srv_rate, srv_diff_host_rate, dst_host_count,
                dst_host_srv_count, dst_host_same_srv_rate,
                dst_host_diff_srv_rate, dst_host_same_src_port_rate,
                dst_host_srv_diff_host_rate, dst_host_serror_rate,
                dst_host_srv_serror_rate, dst_host_rerror_rate,
                dst_host_srv_rerror_rate
            ]], columns=columns)  # Correctly using all 41 columns
        
        # Display input data for verification
        with st.expander("Input Data Summary", expanded=True):
            st.dataframe(input_data.head())
        
        # Preprocess the input data
        try:
            # Process each row in the input data
            processed_data = input_data.copy()
            
            # Apply label encoding to categorical columns
            for col in preprocessing['cat_cols']:
                if col in processed_data.columns:
                    # Use the saved label encoder for this column
                    le = preprocessing['label_encoders'][col]
                    # Handle unseen labels by using the first class as default
                    def encode_with_default(x):
                        try:
                            return le.transform([str(x)])[0]
                        except ValueError:
                            # Return the first class if label not seen during training
                            return 0
                    
                    processed_data[col] = processed_data[col].apply(encode_with_default)
            
            # Apply scaling to numeric columns
            processed_data[preprocessing['numeric_cols']] = preprocessing['scaler'].transform(
                processed_data[preprocessing['numeric_cols']]
            )
            
            # Make predictions
            predictions = model.predict(processed_data)
            prediction_probas = model.predict_proba(processed_data)
            
            # Display results
            st.subheader("Threat Detection Results")
            
            if batch_analysis and 'uploaded_data' in st.session_state:
                # Batch analysis results
                results_df = input_data.copy()
                results_df['Prediction'] = ['Normal Traffic 🟢' if p == 0 else 'Potential Threat 🔴' for p in predictions]
                results_df['Threat Confidence'] = [f"{prob[1]*100:.2f}%" for prob in prediction_probas]
                
                st.write("Batch Analysis Results:")
                st.dataframe(results_df)
                
                # Summary statistics
                threat_count = sum(predictions)
                normal_count = len(predictions) - threat_count
                st.metric("Total Records Analyzed", len(predictions))
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Normal Traffic", normal_count, f"{normal_count/len(predictions)*100:.1f}%")
                with col2:
                    st.metric("Potential Threats", threat_count, f"{threat_count/len(predictions)*100:.1f}%")
                
                # Download results
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="Download Results as CSV",
                    data=csv,
                    file_name="threat_detection_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            else:
                # Single prediction results
                prediction = predictions[0]
                prediction_proba = prediction_probas[0]
                
                # Map prediction to readable labels
                result_labels = {0: "Normal Traffic 🟢", 1: "Potential Threat 🔴"}
                result = result_labels.get(prediction, f"Unknown ({prediction})")
                
                # Display result with appropriate styling
                if prediction == 0:  # Normal
                    st.success(result)
                    st.markdown("This network traffic appears to be normal. No immediate threat detected.")
                else:  # Anomaly/Threat
                    st.error(result)
                    st.markdown("⚠️ **Potential threat detected!** This network traffic shows suspicious patterns that may indicate a cyber attack.")
                
                # Display confidence scores
                st.subheader("Confidence Scores")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Normal Traffic Confidence", f"{prediction_proba[0]*100:.2f}%")
                    
                with col2:
                    st.metric("Threat Confidence", f"{prediction_proba[1]*100:.2f}%")
                
                # Visualization of confidence
                st.subheader("Prediction Confidence Visualization")
                fig, ax = plt.subplots(figsize=(8, 2))
                classes = ['Normal', 'Threat']
                probabilities = [prediction_proba[0], prediction_proba[1]]
                colors = ['green', 'red']
                bars = ax.bar(classes, probabilities, color=colors)
                ax.set_ylim(0, 1)
                ax.set_ylabel('Confidence')
                ax.set_title('Prediction Confidence Levels')
                
                # Add value labels on bars
                for bar, prob in zip(bars, probabilities):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                            f'{prob*100:.1f}%', ha='center', va='bottom')
                
                st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Error processing data or making prediction: {str(e)}")
            st.info("Please check that all input values are valid and try again.")

# Model information section
st.sidebar.header("ℹ️ About This Model")
st.sidebar.markdown("""
This cybersecurity threat detection system uses ensemble machine learning techniques 
to analyze network traffic and identify potential threats.

**Features:**
- Real-time threat detection
- Analysis of 41 network traffic features
- High accuracy classification

**Data Source:**
KDD Cup 1999 dataset, a standard benchmark for network intrusion detection systems.
""")

# Performance metrics (if available)
st.sidebar.header("📊 Model Performance")
try:
    # Check if performance images exist
    import os
    if os.path.exists("model_accuracies_bar_chart.png") and os.path.exists("model_accuracies_histogram.png"):
        st.sidebar.markdown("**Model Accuracy Comparison:**")
        st.sidebar.image("model_accuracies_bar_chart.png", caption="Model Accuracy Comparison", width='stretch')
    else:
        st.sidebar.info("Performance charts not available.")
except:
    st.sidebar.info("Performance information not available.")

# How to use guide
st.sidebar.header("📖 How to Use")
st.sidebar.markdown("""
1. **Manual Input**: Enter network traffic features in the form tabs
2. **File Upload**: Upload a CSV file with multiple records for batch analysis
3. Click the appropriate "Analyze" button
4. View the threat detection results and confidence scores

**Note:** This tool is for demonstration purposes and should be used alongside professional cybersecurity tools.
""")

# Sample test data
st.sidebar.header("🧪 Sample Test Data")
st.sidebar.markdown("""
Here are some sample records from the test dataset:
""")
sample_data = pd.DataFrame([
    [0, 'tcp', 'ftp_data', 'SF', 491, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0.00, 0.00, 0.00, 0.00, 1.00, 0.00, 0.00, 150, 25, 0.17, 0.03, 0.17, 0.00, 0.00, 0.00, 0.05, 0.00],
    [0, 'udp', 'other', 'SF', 146, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 13, 1, 0.00, 0.00, 0.00, 0.00, 0.08, 0.15, 0.00, 255, 1, 0.00, 0.60, 0.88, 0.00, 0.00, 0.00, 0.00, 0.00],
    [0, 'tcp', 'private', 'S0', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 123, 6, 1.00, 1.00, 0.00, 0.00, 0.05, 0.07, 0.00, 255, 26, 0.10, 0.05, 0.00, 0.00, 1.00, 1.00, 0.00, 0.00]
], columns=columns)

st.sidebar.dataframe(sample_data.head(3))

# Footer
st.markdown("---")
st.caption("Cybersecurity Threat Detection System | Machine Learning Based Intrusion Detection")