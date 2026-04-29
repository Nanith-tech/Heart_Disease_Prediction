MODEL_FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
]


QUESTIONNAIRE = [
    {
        "name": "age",
        "label": "What is your age?",
        "helper": "Age is one of the strongest heart risk indicators.",
        "ui": "range",
        "min": 1,
        "max": 90,
        "step": 1,
        "default": 30,
        "unit": "years",
    },
    {
        "name": "sex",
        "label": "What is your biological sex?",
        "helper": "This is used only because the training data includes this factor.",
        "ui": "radio",
        "options": [("0", "Female"), ("1", "Male")],
    },
    {
        "name": "cp",
        "label": "How would you describe your chest discomfort?",
        "helper": "Choose the option that best matches your usual symptom pattern.",
        "ui": "select",
        "options": [
            ("0", "Sharp pain during physical activity"),
            ("1", "Mild occasional discomfort"),
            ("2", "Pain unrelated to exercise"),
            ("3", "No chest pain"),
        ],
    },
    {
        "name": "bp_level",
        "label": "What is your usual blood pressure status?",
        "helper": "If unsure, choose the closest category from your recent checkups.",
        "ui": "select",
        "options": [
            ("110", "Usually normal"),
            ("130", "Slightly high"),
            ("150", "High"),
            ("170", "Very high"),
        ],
    },
    {
        "name": "chol_level",
        "label": "What best describes your cholesterol status?",
        "helper": "Pick based on lab reports or what your doctor has told you.",
        "ui": "select",
        "options": [
            ("180", "Normal"),
            ("220", "Borderline high"),
            ("270", "High"),
            ("320", "Very high"),
        ],
    },
    {
        "name": "fbs",
        "label": "Have you been told you have high blood sugar or diabetes?",
        "helper": "Diabetes and high sugar levels increase cardiovascular risk.",
        "ui": "radio",
        "options": [("0", "No"), ("1", "Yes")],
    },
    {
        "name": "activity_level",
        "label": "During brisk walking or climbing stairs, how do you usually feel?",
        "helper": "This helps estimate heart response to physical activity.",
        "ui": "select",
        "options": [
            ("175", "Comfortable, no unusual breathlessness"),
            ("155", "A little tired but manageable"),
            ("135", "Short of breath fairly quickly"),
            ("115", "Need to stop often due to discomfort"),
        ],
    },
    {
        "name": "exang",
        "label": "Do you get chest discomfort while exercising or walking fast?",
        "helper": "Choose yes if exercise clearly triggers chest pain/discomfort.",
        "ui": "radio",
        "options": [("0", "No"), ("1", "Yes")],
    },
    {
        "name": "ecg_symptom",
        "label": "Have you ever been told your heart test was abnormal?",
        "helper": "If unknown, choose 'Never told / normal'.",
        "ui": "select",
        "options": [
            ("0", "Never told / normal"),
            ("1", "Minor abnormality mentioned"),
            ("2", "Major abnormality mentioned"),
        ],
    },
]


TARGET_MAP = {
    0: "No Significant Risk Detected",
    1: "Heart Disease Risk Detected",
}


RISK_HINTS = [
    "This tool is an educational screening aid, not a medical diagnosis.",
    "If you have active chest pain, breathing difficulty, or fainting, seek urgent care immediately.",
]
