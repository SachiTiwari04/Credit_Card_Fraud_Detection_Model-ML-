# Credit Card Fraud Detection using Random Forest (SMOTE & Model Saving)
# FIXED VERSION - Proper scaling with single scaler for Time and Amount

import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, f1_score
import joblib
import sys
import os

# --- Configuration and Constants ---
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# File paths
DATA_PATH = 'creditcard.csv'
MODEL_PATH = 'rf_model.joblib'
SCALER_PATH = 'scaler.joblib'

FEATURE_NAMES = [
    'Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
    'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
    'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount'
]

# --- Utility Functions ---

def load_data(path):
    """Loads the dataset and performs initial status check."""
    print("="*70)
    print("STEP 1: LOADING DATA")
    print("="*70)
    try:
        df = pd.read_csv(path)
        print(f"✓ Data loaded successfully. Total rows: {len(df)}")

        # Check for fraud distribution
        fraud_count = df['Class'].sum()
        genuine_count = len(df) - fraud_count
        imbalance_ratio = fraud_count / len(df)
        
        print(f"\nDataset Overview:")
        print(f"  Genuine Transactions (0): {genuine_count:,}")
        print(f"  Fraudulent Transactions (1): {fraud_count:,}")
        print(f"  Imbalance Ratio: {imbalance_ratio:.4f} ({imbalance_ratio*100:.2f}%)")
        
        return df
    except FileNotFoundError:
        print(f"✗ Error: Data file not found at '{path}'")
        print("  Please ensure 'creditcard.csv' is in the same folder.")
        sys.exit(1)

def preprocess_and_split(df):
    """
    Splits data first, then scales Time and Amount using a single scaler.
    This prevents data leakage and ensures consistent scaling.
    """
    print("\n" + "="*70)
    print("STEP 2: PREPROCESSING AND SPLITTING DATA")
    print("="*70)
    
    # Separate features and target
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Split data FIRST (before any scaling to prevent data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    
    print(f"✓ Data split complete:")
    print(f"  Training set: {len(X_train):,} samples")
    print(f"  Test set: {len(X_test):,} samples")
    
    # Initialize a SINGLE scaler for both Time and Amount
    scaler = StandardScaler()
    
    # Fit scaler on training data and transform both train and test
    X_train[['Time', 'Amount']] = scaler.fit_transform(X_train[['Time', 'Amount']])
    X_test[['Time', 'Amount']] = scaler.transform(X_test[['Time', 'Amount']])
    
    print(f"\n✓ Feature scaling complete:")
    print(f"  Scaled features: Time, Amount")
    print(f"  Time - Mean: {scaler.mean_[0]:.2f}, Std: {scaler.scale_[0]:.2f}")
    print(f"  Amount - Mean: {scaler.mean_[1]:.2f}, Std: {scaler.scale_[1]:.2f}")
    
    return X_train, X_test, y_train, y_test, scaler

def handle_imbalance_smote(X_train, y_train):
    """
    Applies SMOTE to balance the training dataset.
    """
    print("\n" + "="*70)
    print("STEP 3: APPLYING SMOTE (BALANCING TRAINING DATA)")
    print("="*70)
    
    start_time = time.time()
    
    # Apply SMOTE to generate synthetic fraud samples
    smote = SMOTE(random_state=RANDOM_SEED)
    X_smote, y_smote = smote.fit_resample(X_train, y_train)
    
    elapsed = time.time() - start_time
    
    print(f"✓ SMOTE complete in {elapsed:.2f} seconds")
    print(f"\nClass distribution after SMOTE:")
    print(f"  Genuine (0): {(y_smote == 0).sum():,}")
    print(f"  Fraud (1): {(y_smote == 1).sum():,}")
    print(f"  Total training samples: {len(X_smote):,}")
    
    return X_smote, y_smote

def train_model(X_smote, y_smote):
    """Trains the Random Forest Classifier on balanced data."""
    print("\n" + "="*70)
    print("STEP 4: TRAINING RANDOM FOREST MODEL")
    print("="*70)
    
    start_time = time.time()
    
    # Configure Random Forest with optimized parameters
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,           # Increased depth for better pattern learning
        min_samples_split=10,   # Prevents overfitting
        min_samples_leaf=5,     # Ensures leaves have enough samples
        random_state=RANDOM_SEED,
        class_weight='balanced',
        n_jobs=-1               # Use all CPU cores
    )
    
    model.fit(X_smote, y_smote)
    
    elapsed = time.time() - start_time
    print(f"✓ Training complete in {elapsed:.2f} seconds")
    
    return model

def evaluate_model(model, X_test, y_test, threshold=0.8):
    """Evaluates the model with detailed metrics."""
    print("\n" + "="*70)
    print(f"STEP 5: MODEL EVALUATION (Threshold: {threshold})")
    print("="*70)
    
    # Predict probabilities
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Apply threshold
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives (Correct Genuine):  {tn:>6,}")
    print(f"  False Positives (False Alarms):    {fp:>6,} ← Minimize this")
    print(f"  False Negatives (Missed Fraud):    {fn:>6,} ← Minimize this")
    print(f"  True Positives (Caught Fraud):     {tp:>6,}")
    
    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = f1_score(y_test, y_pred)
    
    print(f"\nFraud Detection Metrics:")
    print(f"  Precision: {precision:.4f} ({precision*100:.2f}% of flagged transactions are actual fraud)")
    print(f"  Recall:    {recall:.4f} ({recall*100:.2f}% of all fraud is detected)")
    print(f"  F1-Score:  {f1:.4f}")
    
    # ROC AUC Score (threshold-independent metric)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"\nROC AUC Score: {roc_auc:.4f} (Overall model quality, 1.0 = perfect)")
    
    # Show comparison with other thresholds
    print(f"\n{'-'*70}")
    print("Threshold Comparison:")
    print(f"{'-'*70}")
    print(f"{'Threshold':<12} {'Precision':<12} {'Recall':<12} {'FP':<8} {'FN':<8}")
    print(f"{'-'*70}")
    
    for thresh in [0.5, 0.7, 0.8, 0.9]:
        y_pred_temp = (y_pred_proba >= thresh).astype(int)
        cm_temp = confusion_matrix(y_test, y_pred_temp)
        tn_t, fp_t, fn_t, tp_t = cm_temp.ravel()
        prec = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0
        rec = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0
        marker = " ← Current" if thresh == threshold else ""
        print(f"{thresh:<12.1f} {prec:<12.3f} {rec:<12.3f} {fp_t:<8} {fn_t:<8}{marker}")
    
    return roc_auc

def save_artifacts(model, scaler):
    """Saves the trained model and scaler for deployment."""
    print("\n" + "="*70)
    print("STEP 6: SAVING MODEL AND SCALER")
    print("="*70)
    
    try:
        joblib.dump(model, MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)
        
        print(f"✓ Files saved successfully:")
        print(f"  • {MODEL_PATH}")
        print(f"  • {SCALER_PATH}")
        print(f"\n✓ You can now run 'live_demo.py' to test predictions!")
        
    except Exception as e:
        print(f"✗ Error saving files: {e}")
        sys.exit(1)

# --- Main Execution ---

def main():
    print("\n" + "="*70)
    print("CREDIT CARD FRAUD DETECTION - MODEL TRAINING PIPELINE")
    print("="*70)
    
    # Step 1: Load data
    df = load_data(DATA_PATH)
    
    # Step 2: Preprocess and split
    X_train, X_test, y_train, y_test, scaler = preprocess_and_split(df)
    
    # Step 3: Apply SMOTE
    X_smote, y_smote = handle_imbalance_smote(X_train, y_train)
    
    # Step 4: Train model
    model = train_model(X_smote, y_smote)
    
    # Step 5: Evaluate model
    final_threshold = 0.8
    roc_auc = evaluate_model(model, X_test, y_test, threshold=final_threshold)
    
    # Step 6: Save model and scaler
    save_artifacts(model, scaler)
    
    print("\n" + "="*70)
    print("✓ TRAINING COMPLETE!")
    print("="*70)
    print(f"Final ROC AUC: {roc_auc:.4f}")
    print("Next step: Run 'python live_demo.py' to test the model")
    print("="*70 + "\n")

if __name__ == "__main__":
    # Check dependencies
    try:
        import joblib
    except ImportError:
        print("✗ Error: joblib is not installed")
        print("  Please run: pip install joblib")
        sys.exit(1)
    
    main()