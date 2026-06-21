import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, roc_auc_score

def assign_risk_tier(prob):
    if prob < 0.3:
        return "Low Risk"
    elif prob < 0.7:
        return "Medium Risk"
    else:
        return "High Risk"

def calculate_metrics(y_true, y_pred, y_prob):
    return {
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "report": classification_report(y_true, y_pred, output_dict=True),
        "roc_auc": roc_auc_score(y_true, y_prob)
    }

def generate_and_save_outputs(df, y_true_seq, lstm_preds, lstm_probs, y_true_rf, rf_probs, train_losses, val_losses, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(6, 4))
    sns.countplot(x='isFraud', data=df, hue='isFraud', palette=['#0A192F', '#00F0FF'], legend=False)
    plt.title('Class Distribution (Imbalance Visualization)')
    plt.xlabel('Is Fraud (0 = No, 1 = Yes)')
    plt.ylabel('Count')
    plt.savefig(f"{output_dir}/class_distribution.png")
    plt.close()
    
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label='Training Loss', color='#00F0FF', marker='o')
    plt.plot(val_losses, label='Validation Loss', color='#0A192F', marker='x')
    plt.title('LSTM Model: Training vs Validation Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(f"{output_dir}/loss_curve.png")
    plt.close()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cm_lstm = confusion_matrix(y_true_seq, lstm_preds)
    sns.heatmap(cm_lstm, annot=True, fmt='d', ax=axes[0], cmap='Blues')
    axes[0].set_title('LSTM Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    
    cm_rf = confusion_matrix(y_true_rf, (rf_probs >= 0.5).astype(int))
    sns.heatmap(cm_rf, annot=True, fmt='d', ax=axes[1], cmap='Blues')
    axes[1].set_title('Random Forest Confusion Matrix')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    plt.savefig(f"{output_dir}/confusion_matrices.png")
    plt.close()
    
    fpr_lstm, tpr_lstm, _ = roc_curve(y_true_seq, lstm_probs)
    fpr_rf, tpr_rf, _ = roc_curve(y_true_rf, rf_probs)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr_lstm, tpr_lstm, label=f'LSTM (AUC = {roc_auc_score(y_true_seq, lstm_probs):.4f})', color='cyan')
    plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {roc_auc_score(y_true_rf, rf_probs):.4f})', color='navy', linestyle='--')
    plt.plot([0, 1], [0, 1], linestyle=':', color='gray')
    plt.title('ROC-AUC Curve Performance Comparison')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.savefig(f"{output_dir}/roc_auc_curve.png")
    plt.close()
    
    dashboard = pd.DataFrame({
        'Index': np.arange(len(lstm_probs[:15])),
        'Raw_Probability_Score': lstm_probs[:15],
        'Assigned_Risk_Level': [assign_risk_tier(p) for p in lstm_probs[:15]],
        'Actual_Ground_Truth': y_true_seq[:15]
    })
    print("\n[OUTPUT REQUIRED: SAMPLE FRAUD PREDICTIONS DASHBOARD]")
    print(dashboard.to_string(index=False))