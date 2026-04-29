# Heart Disease Prediction Web App

A compact Flask + Machine Learning project for predicting whether a patient has heart disease based on a small set of meaningful medical parameters.

## Features

- Simple, clean medical input form
- Binary output: `No Heart Disease` / `Heart Disease Present`
- Automatic comparison of multiple classification models
- Best model saved to disk with `joblib`
- Modern dark UI with glassmorphism and subtle animations
- Easy to run in PyCharm

## Input features used

1. Age
2. Sex
3. Chest pain type
4. Resting blood pressure
5. Serum cholesterol
6. Fasting blood sugar > 120 mg/dl
7. Resting ECG
8. Max heart rate achieved
9. Exercise induced angina
10. ST depression (oldpeak)
11. Slope of peak exercise ST segment

## Folder structure

```text
heart_disease_flask_app/
├── app.py
├── train_model.py
├── model_utils.py
├── requirements.txt
├── README.md
├── data/
│   └── heart.csv
├── artifacts/
│   ├── heart_model.joblib
│   └── training_report.json
├── templates/
│   ├── index.html
│   └── result.html
├── static/
│   ├── css/style.css
│   └── js/script.js
└── utils/
    └── feature_config.py
```

## Dataset requirement

Place a heart disease CSV file at:

```text
data/heart.csv
```

The CSV must contain these columns:

- `age`
- `sex`
- `cp`
- `trestbps`
- `chol`
- `fbs`
- `restecg`
- `thalach`
- `exang`
- `oldpeak`
- `slope`
- `target` (or `num` / `output`)

The target should be:
- `0` = No heart disease
- `1` = Heart disease

## How to run in PyCharm

### 1) Create a virtual environment

Install packages:

```bash
pip install -r requirements.txt
```

### 2) Add dataset

Put your CSV into `data/heart.csv`.

### 3) Train the model

```bash
python train_model.py
```

This will:
- compare Logistic Regression, Random Forest, and Gradient Boosting
- evaluate them
- save the best one in `artifacts/heart_model.joblib`

### 4) Run the Flask app

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Notes

- This project is for academic use.
- It is not a medical diagnosis tool.
- For real-world use, a clinically validated dataset and medical review are necessary.
