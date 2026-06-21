import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    
    print("\n[OUTPUT REQUIRED: DATASET PREVIEW]")
    print(df.head())
    
    print("\n[OUTPUT REQUIRED: CLASS DISTRIBUTION DATA]")
    print(df['isFraud'].value_counts())
    
    df = df[df['type'].isin(['TRANSFER', 'CASH_OUT'])].copy()
    
    le = LabelEncoder()
    df['type_encoded'] = le.fit_transform(df['type'])
    
    features = ['type_encoded', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
    X = df[features].values
    y = df['isFraud'].values
    
    scaler = StandardScaler()
    X[:, 1:] = scaler.fit_transform(X[:, 1:])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    return X_train, X_test, y_train, y_test, df

def create_sequences(X_data, y_data, time_steps=5):
    X_seq, y_seq = [], []
    for i in range(len(X_data) - time_steps + 1):
        X_seq.append(X_data[i : i + time_steps])
        y_seq.append(y_data[i + time_steps - 1])
    return np.array(X_seq), np.array(y_seq)