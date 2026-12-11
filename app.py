import joblib
import pandas as pd
import streamlit as st

# Page setup
st.set_page_config(page_title="Breast Cancer Prediction", page_icon="🩺", layout="centered")

# The nine input features, in the same order used to train the model
FEATURES = [
    "Clump Thickness",
    "Uniformity of Cell Size",
    "Uniformity of Cell Shape",
    "Marginal Adhesion",
    "Single Epithelial Cell Size",
    "Bare Nuclei",
    "Bland Chromatin",
    "Normal Nucleoli",
    "Mitoses",
]


# Load the saved model and imputer once
@st.cache_resource
def load_files():
    model = joblib.load("model.pkl")
    imputer = joblib.load("imputer.pkl")
    return model, imputer


model, imputer = load_files()

# Title and description
st.title("🩺 Breast Cancer Prediction App")
st.write(
    "This app uses a **Random Forest** model trained on the Wisconsin Breast Cancer dataset "
    "to classify a tumor sample as **Benign** or **Malignant**. Set each of the nine cell "
    "features below (each is scored from 1 to 10), then click **Predict**."
)

# Input sliders (two columns so all nine fit on one screen)
st.subheader("Input Features")
values = {}
left, right = st.columns(2)
for i, feature in enumerate(FEATURES):
    column = left if i % 2 == 0 else right
    with column:
        values[feature] = st.slider(feature, min_value=1, max_value=10, value=1, step=1)

# Predict button
if st.button("Predict", type="primary", use_container_width=True):
    # Put the inputs in a one-row table with the same column order as training
    input_df = pd.DataFrame([values], columns=FEATURES)
    input_df = pd.DataFrame(imputer.transform(input_df), columns=FEATURES)

    prediction = model.predict(input_df)[0]
    malignant_prob = model.predict_proba(input_df)[0][1]

    # Output section
    st.subheader("Prediction Result")
    if prediction == 1:
        st.error(f"**Malignant** (probability of malignancy: {malignant_prob:.0%})")
    else:
        st.success(f"**Benign** (probability of malignancy: {malignant_prob:.0%})")

# Disclaimer
st.divider()
st.caption(
    "⚠️ **Disclaimer:** This application was developed for educational purposes only "
    "(ARTI 405, Ferris State University). It is not intended for clinical diagnosis and "
    "should not be used to make medical decisions."
)
