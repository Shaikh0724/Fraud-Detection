import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

from src.preprocessing import load_and_preprocess_data, create_sequences
from src.models import FraudSenseLSTM, get_random_forest
from src.evaluate import calculate_metrics, generate_and_save_outputs

def main():
    data_path = "data/data.csv"
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("saved_models", exist_ok=True)
    
    X_train, X_test, y_train, y_test, raw_df = load_and_preprocess_data(data_path)
    
    X_train_seq, y_train_seq = create_sequences(X_train[:40000], y_train[:40000], time_steps=5)
    X_val_seq, y_val_seq = create_sequences(X_train[40000:50000], y_train[40000:50000], time_steps=5)
    X_test_seq, y_test_seq = create_sequences(X_test[:10000], y_test[:10000], time_steps=5)
    
    train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train_seq), torch.FloatTensor(y_train_seq)), batch_size=256, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val_seq), torch.FloatTensor(y_val_seq)), batch_size=256, shuffle=False)
    
    model_lstm = FraudSenseLSTM(input_dim=X_train_seq.shape[2], hidden_dim=32)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model_lstm.parameters(), lr=0.005)
    
    train_losses, val_losses = [], []
    for epoch in range(5):
        model_lstm.train()
        epoch_train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            preds = model_lstm(batch_X)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
        train_losses.append(epoch_train_loss / len(train_loader))
        
        model_lstm.eval()
        epoch_val_loss = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                preds = model_lstm(batch_X)
                loss = criterion(preds, batch_y)
                epoch_val_loss += loss.item()
        val_losses.append(epoch_val_loss / len(val_loader))
        
    lstm_probs = []
    with torch.no_grad():
        test_loader = DataLoader(TensorDataset(torch.FloatTensor(X_test_seq), torch.FloatTensor(y_test_seq)), batch_size=256, shuffle=False)
        for batch_X, _ in test_loader:
            preds = model_lstm(batch_X)
            lstm_probs.extend(preds.numpy())
    lstm_probs = np.array(lstm_probs)
    lstm_preds = (lstm_probs >= 0.5).astype(int)
    
    rf_model = get_random_forest()
    rf_model.fit(X_train[:50000], y_train[:50000])
    rf_preds = rf_model.predict(X_test[:10000])
    rf_probs = rf_model.predict_proba(X_test[:10000])[:, 1]
    
    lstm_results = calculate_metrics(y_test_seq, lstm_preds, lstm_probs)
    rf_results = calculate_metrics(y_test[:10000], rf_preds, rf_probs)
    
    print("\n PERFORMANCE EVALUATION METRICS REPORT ")
    print(f"LSTM Accuracy: {lstm_results['report']['accuracy']:.4f} | Precision: {lstm_results['report']['1']['precision']:.4f} | Recall: {lstm_results['report']['1']['recall']:.4f} | F1: {lstm_results['report']['1']['f1-score']:.4f}")
    print(f"RF Accuracy:   {rf_results['report']['accuracy']:.4f} | Precision: {rf_results['report']['1']['precision']:.4f} | Recall: {rf_results['report']['1']['recall']:.4f} | F1: {rf_results['report']['1']['f1-score']:.4f}")
    
    generate_and_save_outputs(raw_df, y_test_seq, lstm_preds, lstm_probs, y_test[:10000], rf_probs, train_losses, val_losses)
    
    torch.save(model_lstm.state_dict(), "saved_models/lstm_model.pth")
    import joblib
    joblib.dump(rf_model, "saved_models/random_forest.pkl")

if __name__ == "__main__":
    main()