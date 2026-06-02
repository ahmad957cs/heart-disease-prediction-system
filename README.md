# Heart Disease Intelligence Platform

## ML Lab Examination — 6th Semester
**Date:** 02-06-2026 | **CLO-3**

---

## Project Structure

```
hdp/
├── dataset/
│   └── heart.csv              ← Kaggle Heart Disease Dataset
├── ml/
│   ├── preprocessing.py       ← Task 1: Data loading, EDA, scaling
│   ├── pca_analysis.py        ← Task 2: PCA (95% variance)
│   ├── train_models.py        ← Task 3: LR, RF, KNN + GridSearchCV
│   ├── evaluate.py            ← Task 4: Metrics, ROC, Confusion Matrix
│   └── predict.py             ← Task 5: Patient prediction
├── models/                    ← Saved .pkl model files
├── outputs/                   ← JSON reports (auto-generated)
├── static/
│   ├── css/style.css
│   ├── css/dashboard.css
│   └── js/charts.js / dashboard.js / prediction.js
├── templates/
│   ├── index.html             ← Landing page
│   ├── dashboard.html         ← Task 1 overview
│   ├── pca.html               ← Task 2: PCA Analysis
│   ├── models.html            ← Tasks 3 & 4
│   ├── prediction.html        ← Task 5
│   └── report.html            ← Task 6
├── app.py                     ← Flask backend
└── requirements.txt
```

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run Flask
python app.py

# 3. Open browser
http://127.0.0.1:5000

# 4. Click "Initialise & Train Models" on the home page
```

## Tasks Covered

| Task | Description | Marks |
|------|-------------|-------|
| 1 | Data Exploration & Preprocessing | 10 |
| 2 | PCA — 95% variance retention | 10 |
| 3 | LR + RF + KNN (k=5) | 30 |
| 4 | Accuracy, Precision, Recall, F1, ROC-AUC, CM | 30 |
| 5 | Patient Prediction Form | 10 |
| 6 | Model Interpretation Dashboard | 10 |

## Sample Patient (Task 5)

| Feature | Value |
|---------|-------|
| Age | 55 |
| Sex | 1 |
| Chest Pain Type | 2 |
| Resting BP | 140 |
| Cholesterol | 250 |
| Fasting BS | 0 |
| Rest ECG | 1 |
| Max HR | 150 |
| Exercise Angina | 0 |
| Oldpeak | 1.5 |