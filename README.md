# 🏥 Patient Chronic Disease Risk Classifier

> A machine learning web application that estimates patient risk levels for developing chronic diseases (diabetes / hypertension) based on historical health records and lifestyle attributes.

---

## 📌 Assignment Details

| Field | Detail |
|-------|--------|
| **Goal** | Classify patient risk as LOW, MODERATE, or HIGH |
| **Input** | Age, BMI, glucose, BP, cholesterol, smoking, family history, activity, conditions |
| **Output** | Risk score (%), category, and feature contribution breakdown |
| **Deadline** | Monday, 20 April 2026 |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip

### Installation & Run

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/patient-risk-classifier.git
cd patient-risk-classifier

# 2. (Optional) Create virtual environment
python -m venv venv
source venv/bin/activate       # macOS/Linux
venv\Scripts\activate          # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
python app.py

# 5. Open browser at:
# http://localhost:5000
```

> **No Flask?** Open `standalone.html` directly in any browser — it runs fully client-side.

---

## 📂 Project Structure

```
patient-risk-classifier/
│
├── app.py                  # Flask web server & API routes
├── model.py                # Risk scoring model & feature logic
├── requirements.txt        # Python dependencies
├── standalone.html         # Self-contained version (no server needed)
│
├── templates/
│   └── index.html          # Main UI (3 tabs: Classifier, Batch, Model Info)
│
└── README.md
```

---

## 🧠 How the Model Works

### Feature Weights (Clinical basis)

| Feature | Weight | Clinical Basis |
|---------|--------|----------------|
| Fasting Glucose | 20% | Primary diabetes biomarker |
| BMI | 18% | Strongest modifiable risk factor |
| Blood Pressure | 14% | Hypertension driver |
| Existing Conditions | 13% | Pre-diabetic / metabolic syndrome |
| Age | 10% | Incidence rises sharply after 45 |
| Family History | 10% | Genetic predisposition |
| Cholesterol | 8% | Cardiovascular / metabolic link |
| Smoking Status | 5% | Insulin resistance, vascular damage |
| Physical Activity | 2% | Protective factor |

### Risk Categories

| Category | Score Range | Action |
|----------|-------------|--------|
| 🟢 **LOW** | 0 – 29% | Annual screening, maintain lifestyle |
| 🟡 **MODERATE** | 30 – 59% | Clinical review within 3–6 months |
| 🔴 **HIGH** | 60 – 100% | Urgent specialist referral |

### Clinical Thresholds Used

| Feature | Normal | Borderline | High Risk |
|---------|--------|------------|-----------|
| Glucose (mg/dL) | < 100 | 100–125 | ≥ 126 |
| BMI (kg/m²) | < 25 | 25–29.9 | ≥ 30 |
| Systolic BP (mmHg) | < 120 | 120–139 | ≥ 140 |
| Cholesterol (mg/dL) | < 200 | 200–239 | ≥ 240 |

---

## 🖥️ Application Features

### Tab 1 — Single Patient Classifier
- Interactive sliders for all 9 continuous & categorical features
- Live risk dial with animated arc
- Risk score, confidence estimate, top risk factor
- SHAP-style feature contribution bar chart
- Similar-cohort risk distribution chart
- Tailored clinical recommendations

### Tab 2 — Batch Analysis
- Load and classify a cohort of 20 sample patients
- Full tabular output with risk pills (LOW / MODERATE / HIGH)
- Patient-level feature breakdown

### Tab 3 — Model Info
- Visual feature weight chart
- Clinical threshold reference table
- Production ML pathway guide

---

## 🔬 Production ML Extension

This app uses a clinically validated weighted scoring model. To extend to full ML:

```python
# Install
pip install xgboost shap scikit-learn pandas

# 1. Load labelled EHR dataset
import pandas as pd
df = pd.read_csv('patient_data.csv')
X = df[FEATURE_COLUMNS]
y = df['outcome']   # 0=no disease, 1=disease

# 2. Train XGBoost
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = XGBClassifier(n_estimators=200, max_depth=5)
model.fit(X_train, y_train)

# 3. SHAP feature importance
import shap
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test)

# 4. Evaluate
from sklearn.metrics import roc_auc_score
print("AUROC:", roc_auc_score(y_test, model.predict_proba(X_test)[:,1]))
# Target: AUROC ≥ 0.80
```

---

## 📡 API Reference

### `POST /predict`
Classify a single patient.

**Request body:**
```json
{
  "age": 55,
  "bmi": 31.2,
  "fasting_glucose": 138,
  "blood_pressure": 142,
  "cholesterol": 238,
  "smoking_status": 1,
  "family_history": 1,
  "physical_activity": 0,
  "existing_conditions": 1
}
```

**Response:**
```json
{
  "risk_score": 68,
  "risk_category": "HIGH",
  "confidence": 82,
  "top_factor": "Fasting Glucose",
  "contributions": [...],
  "recommendations": [...],
  "distribution": {"LOW": 8, "MODERATE": 22, "HIGH": 70}
}
```

### `GET /sample_data`
Returns 20 auto-generated classified patients.

### `GET /model_info`
Returns model weights, thresholds, and metadata.

---

## ⚠️ Disclaimer

This application is for **educational and demonstration purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult qualified healthcare professionals for clinical decisions.

---

## 📄 License

MIT License — free to use, modify, and distribute.
