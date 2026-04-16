from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import json
import numpy as np
import os
from datetime import datetime

app = Flask(__name__, static_folder='.')
CORS(app)

HISTORY_FILE = 'history.json'

# Load model metadata
with open('model_meta.json') as f:
    meta = json.load(f)

FEATURE_NAMES = meta['feature_names']
DROPPED_COLS  = meta['dropped_cols']
LABEL_MAP     = meta['label_map']
MODEL_FILES   = meta['model_files']
ACCURACIES    = meta['accuracies']

scaler = joblib.load('models/scaler.pkl')

_model_cache = {}

def get_model(name):
    if name not in _model_cache:
        _model_cache[name] = joblib.load(f'models/{MODEL_FILES[name]}')
    return _model_cache[name]

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            return json.load(f)
    return []

def save_history(records):
    with open(HISTORY_FILE, 'w') as f:
        json.dump(records, f, indent=2)

ALL_FIELDS = [
    'Age', 'Gender', 'Air Pollution', 'Alcohol use', 'Dust Allergy',
    'OccuPational Hazards', 'Genetic Risk', 'chronic Lung Disease',
    'Balanced Diet', 'Obesity', 'Smoking', 'Smoking.1', 'Passive Smoker',
    'Chest Pain', 'Coughing of Blood', 'Fatigue', 'Weight Loss',
    'Shortness of Breath', 'Wheezing', 'Swallowing Difficulty',
    'Swallowing Difficulty.1', 'Clubbing of Finger Nails',
    'Frequent Cold', 'Dry Cough', 'Snoring'
]

@app.route('/')
def root():
    return send_from_directory('.', 'index.html')

@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory('.', filename)

@app.route('/models', methods=['GET'])
def list_models():
    return jsonify({
        'models': [
            {'name': name, 'accuracy': ACCURACIES.get(name, 0)}
            for name in MODEL_FILES
        ]
    })

@app.route('/predict', methods=['POST'])
def predict():
    data       = request.get_json()
    model_name = data.get('model', 'Random Forest')
    patient    = data.get('patientName', 'Unknown').strip() or 'Unknown'

    if model_name not in MODEL_FILES:
        return jsonify({'error': f'Unknown model: {model_name}'}), 400

    row = {field: float(data.get(field, 1)) for field in ALL_FIELDS}
    for col in DROPPED_COLS:
        row.pop(col, None)

    input_vec    = np.array([[row.get(f, 1.0) for f in FEATURE_NAMES]])
    input_scaled = scaler.transform(input_vec)

    model         = get_model(model_name)
    prediction    = int(model.predict(input_scaled)[0])
    probabilities = model.predict_proba(input_scaled)[0]

    level      = LABEL_MAP[str(prediction)]
    confidence = round(float(probabilities[prediction]) * 100, 2)
    class_probs = {
        'Low':    round(float(probabilities[0]) * 100, 2),
        'Medium': round(float(probabilities[1]) * 100, 2),
        'High':   round(float(probabilities[2]) * 100, 2),
    }

    record = {
        'id':          datetime.now().strftime('%Y%m%d%H%M%S%f'),
        'name':        patient,
        'timestamp':   datetime.now().strftime('%d %b %Y, %I:%M %p'),
        'model':       model_name,
        'level':       level,
        'confidence':  confidence,
        'class_probs': class_probs,
        'inputs': {k: data.get(k) for k in [
            'Age', 'Gender', 'Smoking', 'Genetic Risk',
            'Air Pollution', 'Chest Pain', 'Coughing of Blood'
        ]}
    }
    history = load_history()
    history.insert(0, record)
    save_history(history)

    return jsonify({
        'level':       level,
        'confidence':  confidence,
        'class_probs': class_probs,
        'model_used':  model_name,
        'accuracy':    ACCURACIES.get(model_name, 0)
    })

@app.route('/history', methods=['GET'])
def get_history():
    return jsonify(load_history())

@app.route('/history', methods=['DELETE'])
def clear_history():
    save_history([])
    return jsonify({'status': 'cleared'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
