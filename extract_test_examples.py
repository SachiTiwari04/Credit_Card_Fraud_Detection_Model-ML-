# Extract Real Test Examples from the Credit Card Dataset
# This script extracts actual fraud and genuine transactions that the model hasn't seen

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42
DATA_PATH = 'creditcard.csv'
MODEL_PATH = 'rf_model.joblib'
SCALER_PATH = 'scaler.joblib'

def extract_examples():
    """Extract real examples from the test set."""
    print("\n" + "="*70)
    print("EXTRACTING REAL TEST EXAMPLES FROM DATASET")
    print("="*70)
    
    # Load data
    print("\n1. Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    
    # Split exactly as we did in training
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    
    print(f"   Test set size: {len(X_test)} transactions")
    print(f"   Fraud in test set: {y_test.sum()} transactions")
    
    # Load model and scaler
    print("\n2. Loading trained model and scaler...")
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    
    # Scale test data
    X_test_scaled = X_test.copy()
    X_test_scaled[['Time', 'Amount']] = scaler.transform(X_test[['Time', 'Amount']])
    
    # Get predictions
    print("\n3. Getting model predictions on test set...")
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Add probabilities to the dataframe
    test_df = X_test.copy()
    test_df['Class'] = y_test
    test_df['Fraud_Probability'] = y_proba
    
    # Extract examples
    print("\n4. Extracting high-confidence examples...")
    
    # Get genuine transactions with LOW fraud probability
    genuine = test_df[test_df['Class'] == 0].copy()
    genuine = genuine.sort_values('Fraud_Probability')
    
    # Get fraud transactions with HIGH fraud probability
    fraud = test_df[test_df['Class'] == 1].copy()
    fraud = fraud.sort_values('Fraud_Probability', ascending=False)
    
    print(f"\n   Found {len(genuine)} genuine transactions")
    print(f"   Found {len(fraud)} fraudulent transactions")
    
    # Select best examples
    examples = []
    
    # 3 Genuine transactions (lowest fraud probability)
    if len(genuine) >= 3:
        for i in range(3):
            row = genuine.iloc[i]
            examples.append({
                'type': 'GENUINE',
                'label': f'Genuine Transaction #{i+1}',
                'features': row.drop(['Class', 'Fraud_Probability']).tolist(),
                'true_class': 0,
                'probability': row['Fraud_Probability']
            })
    
    # 2 Fraud transactions (highest fraud probability)
    if len(fraud) >= 2:
        for i in range(2):
            row = fraud.iloc[i]
            examples.append({
                'type': 'FRAUD',
                'label': f'Fraudulent Transaction #{i+1}',
                'features': row.drop(['Class', 'Fraud_Probability']).tolist(),
                'true_class': 1,
                'probability': row['Fraud_Probability']
            })
    
    # Display summary
    print("\n" + "="*70)
    print("EXTRACTED EXAMPLES SUMMARY")
    print("="*70)
    
    for i, ex in enumerate(examples, 1):
        emoji = "🟢" if ex['type'] == 'GENUINE' else "🔴"
        print(f"\n[{i}] {emoji} {ex['label']}")
        print(f"    True Class: {ex['true_class']}")
        print(f"    Model Prediction: {ex['probability']*100:.2f}%")
    
    # Save to Python file
    print("\n" + "="*70)
    print("GENERATING UPDATED live_demo.py")
    print("="*70)
    
    # Create the new demo file content
    demo_code = '''# Live Demo Script with REAL Test Examples
# Generated from actual transactions in the test set

import joblib
import pandas as pd
import sys

MODEL_PATH = 'rf_model.joblib'
SCALER_PATH = 'scaler.joblib'
THRESHOLD = 0.8

FEATURE_NAMES = [
    'Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
    'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
    'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount'
]

def load_model_and_scaler():
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("✓ Model and scaler loaded successfully.")
        return model, scaler
    except FileNotFoundError:
        print("\\n✗ Error: Model files not found.")
        print("Please run 'fraud_detection_model.py' first.")
        sys.exit(1)

def predict_transaction(model, scaler, features):
    try:
        if len(features) != 30:
            print(f"\\n✗ Error: Expected 30 features, got {len(features)}.")
            return
        
        df = pd.DataFrame([features], columns=FEATURE_NAMES)
        df[['Time', 'Amount']] = scaler.transform(df[['Time', 'Amount']])
        
        fraud_probability = model.predict_proba(df)[0][1]
        is_fraud = fraud_probability >= THRESHOLD
        
        print("\\n" + "="*60)
        print("PREDICTION RESULTS")
        print("="*60)
        print(f"Fraud Probability: {fraud_probability*100:.2f}%")
        print(f"Decision Threshold: {THRESHOLD*100:.0f}%")
        print("-"*60)
        
        if is_fraud:
            print("⚠️  ALERT: FRAUDULENT TRANSACTION DETECTED!")
            print("   Action: BLOCK this transaction and notify security")
        else:
            print("✓  APPROVED: Transaction appears genuine")
            print("   Action: Allow transaction to proceed")
        
        print("="*60 + "\\n")
        
    except Exception as e:
        print(f"\\n✗ Error during prediction: {e}")

def get_test_examples():
    """Real examples extracted from the test dataset."""
    return {
'''
    
    # Add each example
    for i, ex in enumerate(examples, 1):
        emoji = "🟢" if ex['type'] == 'GENUINE' else "🔴"
        demo_code += f"        '{i}': {{\n"
        demo_code += f"            'label': '{emoji} {ex['label']} (Expected: {ex['probability']*100:.1f}%)',\n"
        demo_code += f"            'features': {ex['features']}\n"
        demo_code += f"        }},\n"
    
    demo_code += '''    }

def main():
    print("\\n" + "="*60)
    print("CREDIT CARD FRAUD DETECTION - LIVE DEMO")
    print("="*60)
    
    model, scaler = load_model_and_scaler()
    print(f"Decision Threshold: {THRESHOLD*100:.0f}%")
    print("(Using REAL transactions from test dataset)\\n")
    
    examples = get_test_examples()
    
    print("Available Test Examples:")
    print("-"*60)
    for key, value in examples.items():
        print(f"  [{key}] {value['label']}")
    print("-"*60)
    
    choice = input("\\nEnter your choice [1-5]: ").strip()
    
    if choice in examples:
        example = examples[choice]
        print(f"\\n📝 Testing: {example['label']}")
        predict_transaction(model, scaler, example['features'])
    else:
        print("\\n✗ Invalid choice. Please select 1-5.")

if __name__ == "__main__":
    main()
'''
    
    # Save the file (with UTF-8 encoding to support emojis)
    with open('live_demo.py', 'w', encoding='utf-8') as f:
        f.write(demo_code)
    
    print("✓ Updated live_demo.py created successfully!")
    print("\nNow run: python live_demo.py")
    print("="*70 + "\n")

if __name__ == "__main__":
    extract_examples()