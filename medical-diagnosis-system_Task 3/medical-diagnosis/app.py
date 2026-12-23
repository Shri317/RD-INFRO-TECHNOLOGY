import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from common import BASE_DIR, DIABETES_FEATURES, HEART_FEATURES, MODEL_DIR

st.set_page_config(
    page_title="Disease Prediction",
    page_icon=":material/monitor_heart:",
    layout="wide",
)

MODEL_NAMES = ["Decision Tree", "SVM", "Neural Network"]

# labels for the coded columns of the heart dataset
SEX = {1: "Male", 0: "Female"}
CHEST_PAIN = {3: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 0: "Asymptomatic"}
FBS = {0: "No (120 mg/dl or lower)", 1: "Yes (above 120 mg/dl)"}
RESTECG = {1: "Normal", 2: "ST-T wave abnormality", 0: "Left ventricular hypertrophy"}
EXANG = {0: "No", 1: "Yes"}
SLOPE = {2: "Upsloping", 1: "Flat", 0: "Downsloping"}
THAL = {2: "Normal", 1: "Fixed defect", 3: "Reversible defect"}

# readable names for the column names used in the data files
FEATURE_NAMES = {
    "age": "Age", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure",
    "chol": "Cholesterol", "fbs": "Fasting blood sugar", "restecg": "Resting ECG",
    "thalach": "Maximum heart rate", "exang": "Exercise angina", "oldpeak": "ST depression",
    "slope": "ST slope", "ca": "Major vessels", "thal": "Thalassemia",
    "Pregnancies": "Pregnancies", "Glucose": "Glucose", "BloodPressure": "Blood pressure",
    "SkinThickness": "Skin fold thickness", "Insulin": "Insulin", "BMI": "BMI",
    "DiabetesPedigreeFunction": "Pedigree function",
}


# ---------- helpers ----------

def load_css():
    css = (BASE_DIR / "style.css").read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_model(dataset, model_name):
    path = MODEL_DIR / f"{dataset}_{model_name.lower().replace(' ', '_')}.joblib"
    return joblib.load(path)


@st.cache_data
def load_metrics():
    with open(MODEL_DIR / "metrics.json") as f:
        return json.load(f)


def pct(x):
    return f"{x * 100:.0f}%"


def predict(dataset, model_name, values, columns):
    """Return the estimated probability of the disease for one patient."""
    row = pd.DataFrame(
        [[np.nan if values[c] is None else values[c] for c in columns]], columns=columns
    ).astype(float)
    return float(load_model(dataset, model_name).predict_proba(row)[0, 1])


def page_header(title, subtitle):
    st.markdown(
        f'<p class="page-title">{title}</p><p class="page-sub">{subtitle}</p>',
        unsafe_allow_html=True,
    )


def card_text(tag, title, text):
    st.markdown(
        f'<span class="card-tag">{tag}</span>'
        f'<p class="card-title">{title}</p><p class="card-text">{text}</p>',
        unsafe_allow_html=True,
    )


def model_picker(key, dataset):
    default = load_metrics()[dataset]["default_model"]
    return st.selectbox(
        "Model",
        MODEL_NAMES,
        index=MODEL_NAMES.index(default),
        format_func=lambda n: n + ("  (default)" if n == default else ""),
        key=f"{key}_model",
        help="The default model had the best cross-validation score on the training data.",
    )


def result_panel(key, dataset, disease, model_name, values, columns):
    """Predict button plus the result card. The result stays until the next click."""
    if st.button("Predict", type="primary", width="stretch", key=f"{key}_predict"):
        st.session_state[key] = {
            "values": dict(values),
            "model": model_name,
            "prob": predict(dataset, model_name, values, columns),
        }

    with st.container(key=f"card-{key}-result"):
        st.markdown("### Result")
        saved = st.session_state.get(key)
        if saved is None:
            st.markdown(
                '<p class="placeholder">Fill in the values and press <b>Predict</b> '
                "to see the estimated risk.</p>",
                unsafe_allow_html=True,
            )
            return

        stale = saved["values"] != values or saved["model"] != model_name
        prob = saved["prob"]
        high = prob >= 0.5
        stats = load_metrics()[dataset]["models"][saved["model"]]
        st.markdown(
            f'<div class="result-card {"high" if high else "low"} {"stale" if stale else ""}">'
            f'<div class="result-label">{saved["model"]} model</div>'
            f'<div class="result-main">{"Higher risk" if high else "Lower risk"}</div>'
            f'<div class="result-prob">Estimated probability of {disease}: <b>{pct(prob)}</b></div>'
            f'<div class="bar"><div class="bar-fill" style="width:{prob * 100:.0f}%"></div></div>'
            f'<p class="result-note">On the held-out test data this model reached '
            f'{pct(stats["accuracy"])} accuracy and found {pct(stats["recall"])} of the real '
            f"cases, so it does miss some. This is not a diagnosis.</p></div>",
            unsafe_allow_html=True,
        )
        if stale:
            st.caption("The inputs changed since the last prediction. Press Predict to update.")


# ---------- pages ----------

def home_page():
    metrics = load_metrics()
    st.markdown(
        '<div class="hero"><p class="hero-title">Disease Risk Prediction</p>'
        '<p class="hero-text">Enter a few clinical values and get an estimated risk of heart '
        "disease or diabetes. The models are trained on public medical datasets and compared "
        "on held-out test data.</p></div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1, st.container(key="card-home-heart"):
        card_text(f"{metrics['heart']['rows']} patients", "Heart disease",
                  "13 clinical inputs such as age, cholesterol, chest pain type and "
                  "exercise test results.")
        st.page_link(heart_page_obj, label="Open predictor", icon=":material/arrow_forward:")
    with c2, st.container(key="card-home-diabetes"):
        card_text(f"{metrics['diabetes']['rows']} patients", "Diabetes",
                  "8 inputs such as glucose, BMI, age and family history score.")
        st.page_link(diabetes_page_obj, label="Open predictor", icon=":material/arrow_forward:")
    with c3, st.container(key="card-home-results"):
        card_text("3 models", "Model results",
                  "Decision Tree, SVM and Neural Network compared with accuracy, recall, "
                  "ROC-AUC and confusion matrices.")
        st.page_link(results_page_obj, label="See results", icon=":material/arrow_forward:")

    st.markdown("## How it works")
    steps = [
        ("1", "Enter values", "Fill in the patient details on the heart disease or diabetes page."),
        ("2", "Model estimates", "The chosen model turns the values into a probability between 0 and 100%."),
        ("3", "Read the result", "The result is shown next to the model's measured accuracy and recall."),
    ]
    for col, (num, title, text) in zip(st.columns(3), steps):
        with col, st.container(key=f"card-step-{num}"):
            st.markdown(
                f'<div class="step-num">{num}</div><p class="card-title">{title}</p>'
                f'<p class="card-text">{text}</p>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="note"><b>Please note:</b> this is a student project made for learning. '
        "It is not a medical device and the output is not a diagnosis.</div>",
        unsafe_allow_html=True,
    )


def heart_page():
    page_header("Heart disease", "Estimate the risk from clinical measurements and test results.")
    left, right = st.columns([3, 2], gap="large")

    with left, st.container(key="card-heart-form"):
        st.markdown("### Patient details")
        model_name = model_picker("heart", "heart")
        a, b = st.columns(2)
        v = {}
        v["age"] = a.number_input("Age (years)", 25, 80, 54)
        v["sex"] = b.selectbox("Sex", list(SEX), format_func=SEX.get)
        v["cp"] = a.selectbox("Chest pain type", list(CHEST_PAIN), format_func=CHEST_PAIN.get)
        v["trestbps"] = b.number_input("Resting blood pressure (mm Hg)", 90, 200, 130)
        v["chol"] = a.number_input("Cholesterol (mg/dl)", 120, 570, 245)
        v["fbs"] = b.selectbox("Fasting blood sugar over 120", list(FBS), format_func=FBS.get)
        v["restecg"] = a.selectbox("Resting ECG", list(RESTECG), format_func=RESTECG.get)
        v["thalach"] = b.number_input("Maximum heart rate (bpm)", 70, 205, 150)
        v["exang"] = a.selectbox("Exercise induced angina", list(EXANG), format_func=EXANG.get)
        v["oldpeak"] = b.number_input("ST depression (oldpeak)", 0.0, 6.5, 1.0, step=0.1, format="%.1f")
        v["slope"] = a.selectbox("ST slope", list(SLOPE), format_func=SLOPE.get)
        v["ca"] = b.selectbox("Major vessels coloured (0 to 3)", [0, 1, 2, 3])
        v["thal"] = a.selectbox("Thalassemia", list(THAL), format_func=THAL.get)

    with right:
        result_panel("heart", "heart", "heart disease", model_name, v, HEART_FEATURES)


def diabetes_page():
    page_header("Diabetes", "Estimate the risk from basic measurements and blood test values.")
    left, right = st.columns([3, 2], gap="large")

    with left, st.container(key="card-diabetes-form"):
        st.markdown("### Patient details")
        model_name = model_picker("diabetes", "diabetes")
        a, b = st.columns(2)
        v = {}
        v["Pregnancies"] = a.number_input("Pregnancies", 0, 17, 2)
        v["Glucose"] = b.number_input("Glucose (mg/dl)", 40, 200, 117)
        v["BloodPressure"] = a.number_input("Diastolic blood pressure (mm Hg)", 20, 125, 72)
        v["BMI"] = b.number_input("BMI", 15.0, 68.0, 32.0, step=0.1, format="%.1f")
        v["DiabetesPedigreeFunction"] = a.number_input(
            "Diabetes pedigree function", 0.05, 2.5, 0.37, step=0.01, format="%.2f",
            help="A score for family history of diabetes.")
        v["Age"] = b.number_input("Age (years)", 21, 81, 29)
        v["SkinThickness"] = a.number_input(
            "Skin fold thickness (mm)", 5, 100, value=None, placeholder="Optional",
            help="Leave empty if unknown. The typical value from the training data is used.")
        v["Insulin"] = b.number_input(
            "Insulin (mu U/ml)", 10, 850, value=None, placeholder="Optional",
            help="Leave empty if unknown. The typical value from the training data is used.")
        st.caption("The training data only has women aged 21 or older.")

    with right:
        result_panel("diabetes", "diabetes", "diabetes", model_name, v, DIABETES_FEATURES)


def results_section(dataset, info, disease):
    models = info["models"]
    default = info["default_model"]

    c = st.columns(4)
    c[0].metric("Patients", info["rows"])
    c[1].metric("Train / test split", f"{info['train_rows']} / {info['test_rows']}")
    c[2].metric(f"With {disease}", pct(info["positive_rate"]))
    c[3].metric("Baseline accuracy", pct(info["baseline_accuracy"]),
                help="Accuracy of a model that always predicts 'healthy' (the majority class). "
                     "A useful model has to beat this.")

    rows = []
    for name in MODEL_NAMES:
        m = models[name]
        low, high = m["accuracy_95ci"]
        rows.append({
            "Model": name + ("  (default)" if name == default else ""),
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1": m["f1"],
            "ROC-AUC": m["roc_auc"],
            "CV ROC-AUC": m["cv_roc_auc"],
            "Accuracy 95% range": f"{pct(low)} to {pct(high)}",
        })
    table = pd.DataFrame(rows).set_index("Model")

    with st.container(key=f"card-results-{dataset}-table"):
        st.markdown("### Model comparison (test data)")
        st.dataframe(
            table.style.format({k: "{:.2f}" for k in table.columns if k != "Accuracy 95% range"}),
            width="stretch",
        )
        plot = table[["Accuracy", "F1", "ROC-AUC"]].reset_index().melt(
            id_vars="Model", var_name="Metric", value_name="Score")
        chart = alt.Chart(plot).mark_bar().encode(
            x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=220), sort=None),
            xOffset=alt.XOffset("Metric:N"),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title=None),
            color=alt.Color("Metric:N", title=None, scale=alt.Scale(
                domain=["Accuracy", "F1", "ROC-AUC"], range=["#0F766E", "#64748B", "#D97706"])),
            tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".2f")],
        ).properties(height=260)
        st.altair_chart(chart, width="stretch")
        st.caption("The test set is small, so the accuracy range is wide. CV ROC-AUC comes from "
                   "5-fold cross validation on the training data.")

    left, right = st.columns(2, gap="large")
    with left, st.container(key=f"card-results-{dataset}-cm"):
        st.markdown("### Confusion matrix")
        pick = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(default),
                            key=f"cm_{dataset}")
        (tn, fp), (fn, tp) = models[pick]["confusion_matrix"]
        biggest = max(tn, fp, fn, tp)

        def cell(n):
            shade = 0.12 + 0.88 * n / biggest
            color = "#FFFFFF" if shade > 0.55 else "#1E293B"
            return (f'<td style="background:rgba(15,118,110,{shade:.2f});color:{color}">'
                    f"{n}</td>")

        st.markdown(
            '<table class="cm"><tr><th></th><th>Predicted healthy</th><th>Predicted sick</th></tr>'
            f"<tr><th>Actually healthy</th>{cell(tn)}{cell(fp)}</tr>"
            f"<tr><th>Actually sick</th>{cell(fn)}{cell(tp)}</tr></table>",
            unsafe_allow_html=True,
        )
        st.caption(f"Rows are the true label, columns are the model's prediction. "
                   f"\"Sick\" means {disease}.")
    with right, st.container(key=f"card-results-{dataset}-imp"):
        st.markdown("### What the model relies on")
        imp = pd.DataFrame({
            "Feature": [FEATURE_NAMES.get(k, k) for k in info["importance"]],
            "Importance": [max(v, 0) for v in info["importance"].values()],
        })
        chart = alt.Chart(imp).mark_bar(color="#0F766E").encode(
            x=alt.X("Importance:Q", title=None),
            y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")],
        ).properties(height=max(220, 26 * len(imp)))
        st.altair_chart(chart, width="stretch")
        st.caption(f"Drop in ROC-AUC when a column is shuffled ({default} model, test data).")


def results_page():
    page_header("Model results", "How the three models did on data they had not seen during training.")
    metrics = load_metrics()
    tab_heart, tab_diabetes = st.tabs(["Heart disease", "Diabetes"])
    with tab_heart:
        results_section("heart", metrics["heart"], "heart disease")
    with tab_diabetes:
        results_section("diabetes", metrics["diabetes"], "diabetes")


def about_page():
    page_header("About", "Where the data comes from and what the models can and cannot do.")
    blocks = [
        ("Data", "Heart disease: the Cleveland part of the UCI Heart Disease dataset, 303 patients. "
                 "Diabetes: the Pima Indians Diabetes dataset, 768 women aged 21 or older. "
                 "Both are public datasets."),
        ("Preparation", "Zeros that really mean a missing value (glucose, blood pressure, skin "
                        "fold, insulin and BMI in the diabetes data) were treated as missing and "
                        "filled with the median. Numbers are scaled and coded columns are "
                        "one-hot encoded inside the model pipeline, so nothing from the test "
                        "data leaks into training."),
        ("Models", "A Decision Tree, an SVM and a small Neural Network (scikit-learn MLP) are "
                   "tuned with grid search and 5-fold cross validation on 80% of the data. "
                   "The other 20% is only used once, to report the final scores."),
        ("Limitations", "The datasets are small and old, and each comes from one group of "
                        "people, so results may not carry over to others. The inputs are "
                        "clinical measurements, not free-text symptoms. The diabetes models "
                        "only beat the majority-class baseline by a small margin and miss about "
                        "half of the diabetic patients. This is a learning project, not a "
                        "medical tool."),
    ]
    for i, (title, text) in enumerate(blocks):
        with st.container(key=f"card-about-{i}"):
            st.markdown(f"### {title}")
            st.write(text)
        st.write("")


load_css()

home = st.Page(home_page, title="Home", icon=":material/home:", default=True)
heart_page_obj = st.Page(heart_page, title="Heart Disease", icon=":material/cardiology:", url_path="heart")
diabetes_page_obj = st.Page(diabetes_page, title="Diabetes", icon=":material/glucose:", url_path="diabetes")
results_page_obj = st.Page(results_page, title="Model Results", icon=":material/monitoring:", url_path="results")
about = st.Page(about_page, title="About", icon=":material/info:", url_path="about")

navigation = st.navigation(
    [home, heart_page_obj, diabetes_page_obj, results_page_obj, about], position="top"
)
navigation.run()

st.markdown('<p class="footer">Made by Shriyansh</p>', unsafe_allow_html=True)
