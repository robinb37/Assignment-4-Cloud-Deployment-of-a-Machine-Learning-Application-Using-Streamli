# train_model.py
# Re-creates the Random Forest model from Assignment 3 and saves it as model.pkl.
# Same steps as before: drop the ID column, 70/15/15 stratified split,
# median imputation fitted on the training set only, SMOTE on the training set only.

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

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

# 1. Load the data and clean it
df = pd.read_csv("breast_cancer_bd.csv")
df = df.drop(columns=["Sample code number"])
df = df.replace("?", np.nan)
df["Bare Nuclei"] = pd.to_numeric(df["Bare Nuclei"])
df["Class"] = df["Class"].map({2: 0, 4: 1})  # 0 = Benign, 1 = Malignant

X = df[FEATURES]
y = df["Class"]

# 2. Split 70% train, 15% validation, 15% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

# 3. Fill missing Bare Nuclei values with the training-set median
imputer = SimpleImputer(strategy="median")
X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=FEATURES)
X_val = pd.DataFrame(imputer.transform(X_val), columns=FEATURES)
X_test = pd.DataFrame(imputer.transform(X_test), columns=FEATURES)

# 4. Balance the training set with SMOTE
X_train_bal, y_train_bal = SMOTE(random_state=42).fit_resample(X_train, y_train)

# 5. Train the Random Forest (best model from Assignment 3)
model = RandomForestClassifier(random_state=42)
model.fit(X_train_bal, y_train_bal)

# 6. Check it on the test set
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]
print("Test accuracy :", round(accuracy_score(y_test, pred), 3))
print("Test precision:", round(precision_score(y_test, pred), 3))
print("Test recall   :", round(recall_score(y_test, pred), 3))
print("Test ROC-AUC  :", round(roc_auc_score(y_test, prob), 3))

# 7. Save the model and the imputer
joblib.dump(model, "model.pkl")
joblib.dump(imputer, "imputer.pkl")
print("Saved model.pkl and imputer.pkl")
