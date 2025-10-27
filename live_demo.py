# Live Demo Script with REAL Test Examples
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
        print("\n✗ Error: Model files not found.")
        print("Please run 'fraud_detection_model.py' first.")
        sys.exit(1)

def predict_transaction(model, scaler, features):
    try:
        if len(features) != 30:
            print(f"\n✗ Error: Expected 30 features, got {len(features)}.")
            return
        
        df = pd.DataFrame([features], columns=FEATURE_NAMES)
        df[['Time', 'Amount']] = scaler.transform(df[['Time', 'Amount']])
        
        fraud_probability = model.predict_proba(df)[0][1]
        is_fraud = fraud_probability >= THRESHOLD
        
        print("\n" + "="*60)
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
        
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n✗ Error during prediction: {e}")

def get_test_examples():
    """Real examples extracted from the test dataset."""
    return {
        '1': {
            'label': '🟢 Genuine Transaction #1 (Expected: 0.0%)',
            'features': [70044.0, -5.53629149250268, -0.601281987179494, -2.46208416727238, -2.42493970621838, -3.90297974613563, 0.883574393049664, -1.43536533533486, 2.97729495105422, -0.39926215875946, -2.16939590596184, -0.630986058467692, 1.38364934292995, -0.133666190221099, 1.98608484614675, 1.33036792082558, -2.14828269639392, 2.40234149059881, -0.471300017404099, -2.4389916858015, -1.61808818863451, 0.0746145925876896, -0.0422718180730895, -0.610077844840212, -0.532050633593535, -0.689205492118135, -0.204786546526256, -1.00150954600235, -0.613349903083999, 222.53]
        },
        '2': {
            'label': '🟢 Genuine Transaction #2 (Expected: 0.1%)',
            'features': [78854.0, -13.177862572384, 10.4032677694186, -6.5175837606919, -1.55591300907425, -5.71823429574769, -2.25161773767683, -3.5214728742946, 5.17247760834948, 5.12070666827826, 9.10713362360846, -0.885316679393168, 1.9913792601635, 0.428564979273548, 0.870797992589813, 1.05449423885384, 0.583169178769441, 1.18419940167545, -0.642615170599194, -1.24811005995836, 3.58387234666397, -1.07983872414765, -1.31588142486854, 0.853365807817566, 0.533839393819047, 1.73710815980679, -0.0114773693728006, 0.49372149859022, -0.557593195138451, 8.94]
        },
        '3': {
            'label': '🟢 Genuine Transaction #3 (Expected: 0.2%)',
            'features': [149041.0, -5.31735039161491, 1.9606887594675, -3.90826978505492, -0.0888088566402254, -2.67274236094832, -1.09739873322024, -3.21290329328981, 3.61066168277556, -0.33385632785927, -1.33421383664276, -0.828029134985264, 2.71163216515418, 1.36912701339717, 2.68329707092679, -0.647424491995254, 1.76024896026426, 0.199610871404994, 0.816339158523096, -0.108159122357978, -1.75157423086015, 0.544030427339907, 0.274242230740895, 0.0445145054493025, -0.28945389898678, -2.40306558137585, -1.13982534966123, -2.13543012519482, -0.74079507127786, 1.0]
        },
        '4': {
            'label': '🔴 Fraudulent Transaction #1 (Expected: 100.0%)',
            'features': [41237.0, -10.2817840384715, 6.30238478416897, -13.271718028752, 8.92511547634157, -9.97557831146449, -2.83251346361162, -12.7032526593299, 6.70684583868978, -7.07842395823848, -12.8056831898117, 6.78605830197451, -13.0642398936784, 1.1795245105938, -13.694873039573, 0.951479176238826, -10.9542857275047, -20.5835927904158, -7.51726213169106, 2.87235363605874, -0.247647527731929, 2.47941350799644, 0.366932842343897, 0.0428046480276363, 0.478278891799746, 0.157770817898023, 0.329900959238367, 0.163504340964582, -0.485552212695879, 118.3]
        },
        '5': {
            'label': '🔴 Fraudulent Transaction #2 (Expected: 100.0%)',
            'features': [41233.0, -10.6457996485752, 5.9183066586857, -11.6710425949575, 8.80736917876038, -7.97550136587277, -3.58680634405361, -13.6167970541448, 6.42816934590602, -7.36845129274034, -12.8881582878915, 6.85495311388866, -13.2116950297251, 1.03561234332246, -13.7789556397675, 1.04044835530024, -11.2903278082585, -20.5780220491922, -7.54782411219534, 3.11847976563045, -0.0461701790327979, 2.57196959291347, 0.206809359357246, -1.66780140024191, 0.558418754024331, -0.0278978765982558, 0.354253781525514, 0.273328726801416, -0.152908080809092, 0.0]
        },
    }

def main():
    print("\n" + "="*60)
    print("CREDIT CARD FRAUD DETECTION - LIVE DEMO")
    print("="*60)
    
    model, scaler = load_model_and_scaler()
    print(f"Decision Threshold: {THRESHOLD*100:.0f}%")
    print("(Using REAL transactions from test dataset)\n")
    
    examples = get_test_examples()
    
    print("Available Test Examples:")
    print("-"*60)
    for key, value in examples.items():
        print(f"  [{key}] {value['label']}")
    print("-"*60)
    
    choice = input("\nEnter your choice [1-5]: ").strip()
    
    if choice in examples:
        example = examples[choice]
        print(f"\n📝 Testing: {example['label']}")
        predict_transaction(model, scaler, example['features'])
    else:
        print("\n✗ Invalid choice. Please select 1-5.")

if __name__ == "__main__":
    main()
