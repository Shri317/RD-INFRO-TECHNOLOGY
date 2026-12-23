## About

A machine learning project that estimates the risk of heart disease and diabetes from patient
data. Three kinds of models (Decision Tree, SVM and Neural Network) are trained and compared on
two public medical datasets, and the results are shown in a Streamlit web app with a prediction
page for each disease and a page comparing the models.

## Technologies

Python, scikit-learn, pandas, NumPy, Streamlit, Altair, joblib and pytest.

## How it works

1. **Data.** Heart disease uses the Cleveland part of the UCI Heart Disease dataset
   (303 patients, 13 inputs). Diabetes uses the Pima Indians Diabetes dataset
   (768 women, 8 inputs).
2. **Preparation.** Values that stand for "missing" are marked as missing (zeros in glucose,
   blood pressure, skin fold, insulin and BMI; invalid codes in the heart data). Missing values
   are filled with the median or most common value, numbers are scaled and coded columns are
   one-hot encoded. All of this sits inside the model pipeline, so the test data never
   influences training.
3. **Training.** The data is split 80/20 with the class balance kept. Each model is tuned with
   grid search and 5-fold cross validation on the 80% training part only. The default model for
   each disease is the one with the best cross validation ROC-AUC. The 20% test part is used once
   to report the scores below.
4. **App.** The user enters values, the chosen model returns a probability, and the page shows it
   next to that model's measured accuracy and recall. The results page shows the metric table,
   confusion matrices and which inputs the default model relies on most.

## Results

Scores on the held-out test set. Heart disease: 61 patients, always predicting
"healthy" would be 54% accurate. Diabetes: 154 patients,
always predicting "healthy" would be 65% accurate.

**Heart disease**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Accuracy 95% range |
|---|---|---|---|---|---|---|
| Decision Tree | 0.72 | 0.87 | 0.46 | 0.60 | 0.81 | 61% to 84% |
| SVM (default) | 0.85 | 0.88 | 0.79 | 0.83 | 0.92 | 75% to 93% |
| Neural Network | 0.84 | 0.88 | 0.75 | 0.81 | 0.91 | 74% to 92% |

**Diabetes**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Accuracy 95% range |
|---|---|---|---|---|---|---|
| Decision Tree | 0.72 | 0.62 | 0.54 | 0.57 | 0.82 | 65% to 79% |
| SVM | 0.71 | 0.60 | 0.50 | 0.55 | 0.81 | 64% to 78% |
| Neural Network (default) | 0.71 | 0.61 | 0.50 | 0.55 | 0.82 | 64% to 78% |

The heart disease models clearly beat the baseline, with the SVM and Neural Network finding about
75% to 79% of the real cases. The diabetes models only beat the baseline by a small margin and
find about half of the diabetic patients. The test sets are small, so the accuracy ranges are wide
and the models should not be ranked too strictly against each other.

## Files

- `app.py`: Streamlit app (home, heart disease, diabetes, model results, about)
- `style.css`: styling for the app
- `common.py`: data loading and preprocessing shared by the other files
- `train.py`: trains and evaluates the models, writes `models/`
- `data/`: `heart.csv` and `diabetes.csv`
- `models/`: the six trained models and `metrics.json` with all the results
- `tests/test_project.py`: tests for the data cleaning, saved models and reported results
- `.streamlit/config.toml`: app theme
- `requirements.txt`: package versions

## Limitations

- The datasets are small and old, and each comes from one group of people (patients in Cleveland,
  Pima Indian women aged 21 or older). The models may not work as well for other people.
- The inputs are clinical measurements and test results, not free-text symptoms.
- The diabetes models have low recall (about 50%), so they miss many diabetic patients.
- The heart disease csv has its target flipped compared with the original data (1 means no
  disease), and the codes of some columns (chest pain, resting ECG, ST slope, thalassemia) are
  ordered differently from the usual description. The meaning of each code was matched to the
  original dataset by comparing how often each value occurs and how it relates to the disease
  rate, but this could not be checked against the original source files.
- One duplicate row in the heart data was kept, and `ca = 4` and `thal = 0` were treated as
  missing.
- The probabilities of the SVM are calibrated on the training data and are only rough estimates.
- This is a learning project. It is not a medical device and does not give a diagnosis.
