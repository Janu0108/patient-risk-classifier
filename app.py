"""
Patient Chronic Disease Risk Classifier
Flask web application with ML-based risk prediction
"""

from flask import Flask, render_template, request, jsonify
import json
import os
from model import RiskClassifier, generate_sample_dataset

app = Flask(__name__)
classifier = RiskClassifier()
classifier.train()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    result = classifier.predict(data)
    return jsonify(result)

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    data = request.get_json()
    patients = data.get('patients', [])
    results = [classifier.predict(p) for p in patients]
    return jsonify({'results': results})

@app.route('/sample_data')
def sample_data():
    dataset = generate_sample_dataset(20)
    results = []
    for p in dataset:
        pred = classifier.predict(p)
        p.update(pred)
        results.append(p)
    return jsonify({'patients': results})

@app.route('/model_info')
def model_info():
    return jsonify(classifier.get_model_info())

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
