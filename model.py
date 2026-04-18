"""
Risk Classification Model
Implements a weighted scoring model with SHAP-style feature contributions.
In production, swap RiskClassifier.train() with XGBoost + real SHAP values.
"""

import random
import math


FEATURE_WEIGHTS = {
    'fasting_glucose':    0.20,
    'bmi':                0.18,
    'blood_pressure':     0.14,
    'existing_conditions':0.13,
    'age':                0.10,
    'family_history':     0.10,
    'cholesterol':        0.08,
    'smoking_status':     0.05,
    'physical_activity':  0.02,
}

FEATURE_LABELS = {
    'fasting_glucose':    'Fasting Glucose',
    'bmi':                'BMI',
    'blood_pressure':     'Blood Pressure',
    'existing_conditions':'Existing Conditions',
    'age':                'Age',
    'family_history':     'Family History',
    'cholesterol':        'Cholesterol',
    'smoking_status':     'Smoking Status',
    'physical_activity':  'Physical Activity',
}

CLINICAL_THRESHOLDS = {
    'fasting_glucose': {'low': 100, 'high': 126,  'unit': 'mg/dL'},
    'bmi':             {'low': 25,  'high': 30,   'unit': 'kg/m²'},
    'blood_pressure':  {'low': 120, 'high': 140,  'unit': 'mmHg'},
    'cholesterol':     {'low': 200, 'high': 240,  'unit': 'mg/dL'},
    'age':             {'low': 35,  'high': 55,   'unit': 'years'},
}

RECOMMENDATIONS = {
    'LOW': [
        'Continue annual health screenings and maintain current lifestyle',
        'Sustain regular physical activity (150+ min/week)',
        'Monitor blood pressure and glucose annually',
        'Maintain a balanced diet low in saturated fats and refined sugars',
        'Avoid smoking and limit alcohol consumption',
    ],
    'MODERATE': [
        'Schedule clinical evaluation within 3–6 months',
        'Increase physical activity to at least 150 min/week',
        'Adopt a reduced-calorie, low-glycemic diet if BMI ≥ 25',
        'Monitor fasting glucose and blood pressure every 3 months',
        'Consider referral to dietitian or structured lifestyle program',
        'HbA1c test recommended if glucose is in pre-diabetic range',
    ],
    'HIGH': [
        'Urgent referral to endocrinologist or cardiologist within 30 days',
        'Initiate or review pharmacotherapy for blood pressure/glucose control',
        'Daily blood pressure self-monitoring strongly recommended',
        'Enroll in intensive lifestyle intervention program',
        'Immediate HbA1c, full lipid panel, and kidney function tests',
        'Structured dietary counselling with caloric restriction plan',
    ],
}


def _score_glucose(v):
    if v < 100: return 0.0
    if v < 126: return (v - 100) / 26 * 0.6
    return min(1.0, 0.6 + (v - 126) / 74 * 0.4)

def _score_bmi(v):
    if v < 18.5: return 0.15
    if v < 25:   return 0.0
    if v < 30:   return 0.35
    if v < 35:   return 0.65
    return 1.0

def _score_bp(v):
    if v < 120:  return 0.0
    if v < 130:  return 0.2
    if v < 140:  return 0.45
    if v < 160:  return 0.7
    return 1.0

def _score_cholesterol(v):
    if v < 200:  return 0.0
    if v < 240:  return (v - 200) / 40 * 0.5
    return min(1.0, 0.5 + (v - 240) / 80 * 0.5)

def _score_age(v):
    return min(1.0, max(0.0, (v - 18) / 72))

def _score_smoking(v):
    # 0=Never, 1=Former, 2=Current
    return [0.0, 0.4, 0.85][int(v)]

def _score_family_history(v):
    # 0=None, 1=One parent, 2=Both parents
    return [0.0, 0.45, 0.8][int(v)]

def _score_activity(v):
    # 0=Sedentary, 1=Moderate, 2=Active
    return [0.7, 0.3, 0.0][int(v)]

def _score_conditions(v):
    # 0=None, 1=Pre-diabetic, 2=Metabolic syndrome
    return [0.0, 0.55, 0.9][int(v)]


SCORERS = {
    'fasting_glucose':     _score_glucose,
    'bmi':                 _score_bmi,
    'blood_pressure':      _score_bp,
    'cholesterol':         _score_cholesterol,
    'age':                 _score_age,
    'smoking_status':      _score_smoking,
    'family_history':      _score_family_history,
    'physical_activity':   _score_activity,
    'existing_conditions': _score_conditions,
}


class RiskClassifier:
    def __init__(self):
        self.trained = False

    def train(self):
        """In production: train XGBoost on real labelled patient data here."""
        self.trained = True
        return self

    def _compute_raw_scores(self, patient):
        return {k: SCORERS[k](patient.get(k, 0)) for k in SCORERS}

    def predict(self, patient):
        raw = self._compute_raw_scores(patient)

        total = sum(FEATURE_WEIGHTS[k] * raw[k] for k in FEATURE_WEIGHTS)
        risk_pct = round(total * 100)

        cat = 'LOW' if risk_pct < 30 else ('MODERATE' if risk_pct < 60 else 'HIGH')

        confidence = min(98, round(72 + abs(risk_pct - 50) * 0.5))

        contributions = sorted(
            [{'feature': k, 'label': FEATURE_LABELS[k],
              'contribution': round(FEATURE_WEIGHTS[k] * raw[k] * 100, 1),
              'raw_score': round(raw[k], 3),
              'weight': FEATURE_WEIGHTS[k],
              'direction': 'risk_increasing' if (k != 'physical_activity' and raw[k] > 0.15)
                           or (k == 'physical_activity' and raw[k] > 0.3) else 'protective'}
             for k in FEATURE_WEIGHTS],
            key=lambda x: x['contribution'], reverse=True
        )

        dist = (
            {'LOW': 68, 'MODERATE': 25, 'HIGH': 7}  if cat == 'LOW'
            else ({'LOW': 20, 'MODERATE': 55, 'HIGH': 25} if cat == 'MODERATE'
            else  {'LOW': 8,  'MODERATE': 22, 'HIGH': 70})
        )

        return {
            'risk_score':    risk_pct,
            'risk_category': cat,
            'confidence':    confidence,
            'contributions': contributions,
            'top_factor':    contributions[0]['label'],
            'recommendations': RECOMMENDATIONS[cat],
            'distribution':  dist,
        }

    def get_model_info(self):
        return {
            'model_type': 'Weighted Linear Risk Score',
            'features':   list(FEATURE_LABELS.values()),
            'weights':    {FEATURE_LABELS[k]: round(v * 100, 1) for k, v in FEATURE_WEIGHTS.items()},
            'thresholds': CLINICAL_THRESHOLDS,
            'categories': {'LOW': '0–29%', 'MODERATE': '30–59%', 'HIGH': '60–100%'},
            'production_note': (
                'Replace with XGBoost/LightGBM trained on labelled EHR data. '
                'Use SHAP values for feature importance. '
                'Validate with AUROC ≥ 0.80 on held-out test set.'
            ),
        }


def generate_sample_dataset(n=20):
    random.seed(42)
    patients = []
    for i in range(n):
        profile = random.choice(['healthy', 'moderate', 'high_risk'])
        if profile == 'healthy':
            p = {'patient_id': f'PT-{1000+i}', 'age': random.randint(22, 45),
                 'bmi': round(random.uniform(18, 24.9), 1),
                 'fasting_glucose': random.randint(72, 99),
                 'blood_pressure': random.randint(100, 119),
                 'cholesterol': random.randint(140, 199),
                 'smoking_status': 0, 'family_history': random.randint(0, 1),
                 'physical_activity': random.randint(1, 2), 'existing_conditions': 0}
        elif profile == 'moderate':
            p = {'patient_id': f'PT-{1000+i}', 'age': random.randint(40, 60),
                 'bmi': round(random.uniform(25, 32), 1),
                 'fasting_glucose': random.randint(100, 130),
                 'blood_pressure': random.randint(120, 145),
                 'cholesterol': random.randint(200, 250),
                 'smoking_status': random.randint(0, 1), 'family_history': random.randint(0, 2),
                 'physical_activity': random.randint(0, 1), 'existing_conditions': random.randint(0, 1)}
        else:
            p = {'patient_id': f'PT-{1000+i}', 'age': random.randint(50, 80),
                 'bmi': round(random.uniform(30, 42), 1),
                 'fasting_glucose': random.randint(130, 195),
                 'blood_pressure': random.randint(145, 195),
                 'cholesterol': random.randint(240, 310),
                 'smoking_status': random.randint(1, 2), 'family_history': random.randint(1, 2),
                 'physical_activity': 0, 'existing_conditions': random.randint(1, 2)}
        patients.append(p)
    return patients
