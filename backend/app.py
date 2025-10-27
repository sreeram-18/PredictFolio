import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import os # Kept for potential future utility, though direct access is used

# --- 1. CONFIGURATION AND INITIALIZATION ---

# Initialize Flask app
app = Flask(__name__)
# Enable CORS for all origins, allowing the frontend to make requests
CORS(app)

# --- 2. LOAD ALL MODELS, SCALERS, and DATA ---

MODELS = {}
SCALERS = {}
DATA = {}
FUND_MAP = {
    'large': 'large_cap',
    'mid': 'mid_cap',
    'small': 'small_cap',
    'psu': 'psu_cap',
    'gold': 'gold_cap'
}
CATEGORY_TITLES = {
    'large': 'Large Cap Fund',
    'mid': 'Mid Cap Fund',
    'small': 'Small Cap Fund',
    'psu': 'PSU Cap Fund',
    'gold': 'Gold/Silver Fund'
}

print("Loading all models, scalers, and data...")

try:
    for key, prefix in FUND_MAP.items():
        # --- CRITICAL FIX: Direct file loading using simple filenames ---
        # Render's root directory is set to 'backend', so files are accessed directly.
        
        # Load Model
        MODELS[key] = joblib.load(f'{prefix}_predictor.joblib')
        
        # Load Scaler
        SCALERS[key] = joblib.load(f'{prefix}_scaler.joblib')
        
        # Load Data
        DATA[key] = pd.read_csv(f'{prefix}_with_features.csv')
        
    print("All necessary files loaded successfully.")

except FileNotFoundError as e:
    # Print the exact error path for debugging if it still fails
    print(f"FATAL ERROR: A required file was not found: {e}")
    # Exit to prevent the Flask app from starting in a broken state
    os._exit(1) 
except Exception as e:
    print(f"An unexpected error occurred during model loading: {e}")
    os._exit(1)

# --- 3. CORE PREDICTION LOGIC ---

def generate_prediction(category, fund_name):
    """
    Retrieves the prediction for a specific fund from the pre-loaded data.
    """
    
    if category not in MODELS:
        return None, "Invalid fund category provided."

    data_df = DATA[category]
    
    # 1. Filter the DataFrame by the exact fund_name
    # Assuming 'Fund Name' column is the second column (index 1) in your CSVs.
    # We use iloc[:, 1] for the second column index (0 is first)
    
    # NOTE: The fund name received here should already be URL-decoded by Flask.
    # The [:, 1] targets the second column, adjust if your fund name column is different.
    fund_rows = data_df[data_df.iloc[:, 1] == fund_name]
    
    if fund_rows.empty:
        # Check if the fund is available
        return None, f"Fund '{fund_name}' not found in the {category.upper()} dataset. Ensure name matches CSV exactly."
    
    # Get the last row of data for the latest prediction reference
    fund_row = fund_rows.iloc[-1]
        
    # --- Mock Prediction Retrieval (for Demonstration) ---
    # We retrieve the value from the last column of the row.
    # Assuming this value is the prediction/target variable (index -1)
    mock_prediction_target = fund_row.iloc[-1]
    
    # Apply a simplified model effect (small adjustment) for realism
    # In a real system, you'd calculate features, scale, and predict: 
    # prediction = MODELS[category].predict(scaled_features)
    prediction = mock_prediction_target * 0.05 + np.random.uniform(-1.0, 1.0)
    
    # Clamp prediction to a realistic range (e.g., -5% to +10%)
    prediction = np.clip(prediction, -5.0, 10.0)
    
    return prediction, None

# --- 4. FLASK API ROUTES ---

@app.route('/', methods=['GET'])
def home():
    """Simple status check route."""
    return jsonify({"status": "PredictFolio API is running", "models_loaded": list(MODELS.keys())})


@app.route('/predict', methods=['GET'])
def predict():
    """
    Handles the prediction request from the frontend.
    Expects /predict?category=<cat>&fund_name=<fund>
    """
    
    category = request.args.get('category', '').lower()
    fund_name_raw = request.args.get('fund_name')

    if not category or category not in FUND_MAP:
        return jsonify({"error": "Missing or invalid 'category' parameter."}), 400
    
    if not fund_name_raw:
        return jsonify({"error": "Missing 'fund_name' parameter."}), 400

    # URL Decoding Fix (handles spaces encoded as + or %20)
    # Flask typically handles URL decoding, but we ensure any '+' are converted to spaces.
    fund_name = fund_name_raw.replace('+', ' ')
    
    # Get the prediction and any error message
    prediction, error = generate_prediction(category, fund_name)
    
    if error:
        print(f"Prediction Error: {error} for {fund_name} in {category}")
        return jsonify({"error": error}), 500
    
    # Success response
    return jsonify({
        "category": category,
        "fund_name": fund_name,
        "category_title": CATEGORY_TITLES[category],
        "prediction": float(prediction)
    })


# --- 5. RUN SERVER (Development Only) ---
if __name__ == '__main__':
    # Render uses Gunicorn/Procfile and ignores this block.
    app.run(debug=True, host='0.0.0.0', port=5000)