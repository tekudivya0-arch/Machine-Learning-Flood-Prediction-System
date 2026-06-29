from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Initialize global history list to track predictions (Matches "Prediction History" in diagram)
prediction_history = []

# Load ML Model & Preprocessing Object using joblib as specified in diagram
try:
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
except FileNotFoundError:
    print("Error: model.pkl or scaler.pkl missing! Run train_model.py first.")

# Route Handling (URL Mapping)
@app.route('/', methods=['GET'])
def home():
    return render_template('index.html', history=prediction_history)

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Form Validation & Parsing
            annual = request.form.get('annual_rainfall')
            visibility = request.form.get('cloud_visibility')
            seasonal = request.form.get('seasonal_rainfall')
            
            if not annual or not visibility or not seasonal:
                return render_template('index.html', error="All fields are required.", history=prediction_history)
            
            raw_features = np.array([[float(annual), float(visibility), float(seasonal)]])
            
            # Data Preprocessing (Scaling) using loaded scaler.pkl
            scaled_features = scaler.transform(raw_features)
            
            # Generate Prediction & Probabilities
            prediction = model.predict(scaled_features)[0]
            probability_pct = round(model.predict_proba(scaled_features)[0][1] * 100, 2)
            
            result_text = "HIGH RISK (Flood Predicted)" if prediction == 1 else "LOW RISK (No Flood)"
            alert_style = "danger" if prediction == 1 else "success"
            
            # Save to Prediction History
            history_item = {
                'annual': annual,
                'visibility': visibility,
                'seasonal': seasonal,
                'result': result_text,
                'prob': f"{probability_pct}%",
                'style': alert_style
            }
            prediction_history.insert(0, history_item) # Keep latest at top

            # Return Result to UI Presentation Layer
            return render_template('index.html', 
                                   prediction_text=result_text, 
                                   probability=f"Probability: {probability_pct}%", 
                                   alert_class=alert_style,
                                   history=prediction_history)
        except Exception as e:
            return render_template('index.html', error=f"Processing Error: {str(e)}", history=prediction_history)

if __name__ == "__main__":
    app.run(debug=True)