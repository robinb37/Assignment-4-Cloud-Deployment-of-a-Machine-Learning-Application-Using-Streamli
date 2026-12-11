# Breast Cancer Prediction App (ARTI 405 – Assignment 4)

A Streamlit web app that predicts whether a breast tumor sample is **Benign** or **Malignant** from nine cell features (each scored 1–10), using the Random Forest model from Assignment 3.

**Live app:** _paste your Streamlit URL here_

> Educational use only. Not intended for clinical diagnosis.

## Model
- **Dataset:** Wisconsin Breast Cancer (original), 699 samples, 9 features
- **Model:** Random Forest (`random_state=42`)
- **Preprocessing:** dropped `Sample code number`, median imputation for `Bare Nuclei` (fitted on training data only), SMOTE on the training set only
- **Test results:** accuracy 0.962, precision 0.944, recall 0.944, ROC-AUC 0.988

## Files
| File | Description |
|---|---|
| `app.py` | Streamlit web application |
| `model.pkl` | Trained Random Forest model |
| `imputer.pkl` | Median imputer used during training |
| `requirements.txt` | Python libraries needed to run the app |
| `train_model.py` | Script that trains and saves the model |
| `breast_cancer_bd.csv` | Dataset used for training |

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501.

## Input features
Clump Thickness, Uniformity of Cell Size, Uniformity of Cell Shape, Marginal Adhesion, Single Epithelial Cell Size, Bare Nuclei, Bland Chromatin, Normal Nucleoli, Mitoses (all 1–10).
