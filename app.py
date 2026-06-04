from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load all models and scalers
models = {}
scalers = {}

diseases = ['diabetes', 'ckd', 'cld', 'heart']

for d in diseases:
    models[d]  = joblib.load(f'models/{d}_model.pkl')
    scalers[d] = joblib.load(f'models/{d}_scaler.pkl')

print("All models loaded successfully ✅")

# ── Predict function ──────────────────────────────────────────────
def predict(disease, features):
    feature_names = {
        'diabetes': ['hbA1c_level', 'blood_glucose_level', 'age'],
        'ckd':      ['age', 'hemo', 'pcv', 'rbcc', 'sc'],
        'cld':      ['alkphos', 'sgot', 'sgpt', 'total_bilirubin', 'total_proteins', 'albumin'],
        'heart':    ['age', 'chol', 'trestbps', 'cp', 'thalachh']
    }
    arr = pd.DataFrame([features], columns=feature_names[disease])
    arr = scalers[disease].transform(arr)
    pred = models[disease].predict(arr)[0]
    prob = models[disease].predict_proba(arr)[0][1]
    result = 'Positive' if pred == 1 else 'Negative'
    return result, round(float(prob) * 100, 1)

# ── Home ─────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

# ── Diabetes ──────────────────────────────────────────────────────
@app.route('/diabetes', methods=['GET', 'POST'])
def diabetes():
    if request.method == 'POST':
        features = [
            float(request.form['hba1c']),
            float(request.form['glucose']),
            float(request.form['age'])
        ]
        result, probability = predict('diabetes', features)
        return render_template('result.html',
            disease='Diabetes',
            result=result,
            probability=probability)
    return render_template('diabetes.html')

# ── CKD ───────────────────────────────────────────────────────────
@app.route('/ckd', methods=['GET', 'POST'])
def ckd():
    if request.method == 'POST':
        features = [
            float(request.form['age']),
            float(request.form['hemo']),
            float(request.form['pcv']),
            float(request.form['rbcc']),
            float(request.form['sc'])
        ]
        result, probability = predict('ckd', features)
        return render_template('result.html',
            disease='Chronic Kidney Disease',
            result=result,
            probability=probability)
    return render_template('ckd.html')

# ── CLD ───────────────────────────────────────────────────────────
@app.route('/cld', methods=['GET', 'POST'])
def cld():
    if request.method == 'POST':
        features = [
            float(request.form['alkphos']),
            float(request.form['sgot']),
            float(request.form['sgpt']),
            float(request.form['total_bilirubin']),
            float(request.form['total_proteins']),
            float(request.form['albumin'])
        ]
        result, probability = predict('cld', features)
        return render_template('result.html',
            disease='Chronic Liver Disease',
            result=result,
            probability=probability)
    return render_template('cld.html')

# ── Heart ─────────────────────────────────────────────────────────
@app.route('/heart', methods=['GET', 'POST'])
def heart():
    if request.method == 'POST':
        features = [
            float(request.form['age']),
            float(request.form['chol']),
            float(request.form['trestbps']),
            float(request.form['cp']),
            float(request.form['thalachh'])
        ]
        result, probability = predict('heart', features)
        return render_template('result.html',
            disease='Heart Disease',
            result=result,
            probability=probability)
    return render_template('heart.html')

if __name__ == '__main__':
    app.run(debug=True)