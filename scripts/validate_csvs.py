import pandas as pd
import numpy as np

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

train = pd.read_csv('../KDDTrain+.csv', header=None, names=columns_train)
test = pd.read_csv('../KDDTest.csv', header=None, names=columns_test)

print('train shape', train.shape)
print('test shape', test.shape)
print('train first row contains header text?', any(str(v).strip().lower() in [c.lower() for c in columns_train] for v in train.iloc[0].values))
print('test first row contains header text?', any(str(v).strip().lower() in [c.lower() for c in columns_test] for v in test.iloc[0].values))
print('\ntrain first row sample:\n', train.iloc[0])
print('\ntest first row sample:\n', test.iloc[0])
