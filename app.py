from flask import Flask, render_template, request, jsonify
import pandas as pd
from predictor import predict_label

app = Flask(__name__)

def load_training_data():
    """Load the training data from CSV file"""
    try:
        data = pd.read_csv("dataset/weather_feel_dataset_350_samples.csv")
        return dict(zip(data["temperature"], data["label"]))
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return {}

# Load training data at startup
temp_data = load_training_data()

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get temperature from form data
        temperature = float(request.form.get('temperature'))
        
        # Validate temperature range
        if temperature < -50 or temperature > 60:
            return jsonify({
                'error': 'Temperature must be between -50°C and 60°C'
            }), 400
        
        # Make prediction
        feel = predict_label(temperature, temp_data)
        
        # Get advice based on feeling
        advice_map = {
            "very cold": "🧥 Bundle up! Stay warm and cozy.",
            "cold": "🧣 A jacket would be perfect today.",
            "pleasant": "😊 Great weather! Enjoy your day!",
            "comfortable": "👕 Perfect conditions for any activity.",
            "warm": "😎 Light clothing recommended.",
            "hot": "🌞 Stay hydrated and seek shade.",
            "very hot": "🔥 Extreme heat! Stay indoors if possible."
        }
        
        advice = advice_map.get(feel.lower(), "🌤️ Have a great day!")
        
        return jsonify({
            'temperature': temperature,
            'feels_like': feel,
            'advice': advice,
            'success': True
        })
        
    except ValueError:
        return jsonify({
            'error': 'Please enter a valid temperature number'
        }), 400
    except Exception as e:
        return jsonify({
            'error': f'An error occurred: {str(e)}'
        }), 500

@app.route('/api/data')
def get_training_data():
    """Return training data for visualization"""
    return jsonify({
        'data': [{'temperature': k, 'label': v} for k, v in temp_data.items()]
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
