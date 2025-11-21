import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
import joblib

st.set_page_config(page_title="Naive Bayes Titanic App", layout="centered")
st.title("🚢 Naive Bayes Titanic Survival Prediction")

# --------------------------
# Load CSV function
# --------------------------
def load_csv(path):
    try:
        return pd.read_csv(r"C:\Users\athis\Desktop\naive bayes\titanic (3).csv")
    except Exception:
        return None

# --------------------------
# Sidebar inputs
# --------------------------
st.sidebar.header("📂 Load Dataset")

uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
path_input = st.sidebar.text_input("Or enter CSV full path")

use_sample = st.sidebar.button("Use Sample Dataset")

df = None

# --------------------------
# Priority 1: Uploaded file
# --------------------------
if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.sidebar.success("CSV uploaded successfully.")

# --------------------------
# Priority 2: Manual path
# --------------------------
elif path_input.strip() != "":
    p = Path(path_input.strip())
    if p.exists():
        df = load_csv(p)
        if df is not None:
            st.sidebar.success("CSV loaded from path.")
        else:
            st.sidebar.error("File exists but cannot read CSV.")
    else:
        st.sidebar.error("File path does not exist.")

# --------------------------
# Priority 3: Sample dataset
# --------------------------
elif use_sample:
    df = pd.DataFrame({
        "Pclass": [3, 1, 3, 1, 2],
        "Sex": ["male", "female", "female", "male", "female"],
        "Age": [22, 38, 26, 35, 28],
        "Fare": [7.25, 71.283, 7.92, 8.05, 13.0],
        "Survived": [0, 1, 1, 0, 1]
    })
    st.sidebar.success("Loaded sample Titanic dataset.")

# --------------------------
# If STILL no dataset
# --------------------------
if df is None:
    st.warning(
        "No dataset found yet.\n\n"
        "➡ Upload a CSV\n"
        "➡ Or enter a valid path\n"
        "➡ Or click 'Use Sample Dataset'"
    )
    st.stop()

# --------------------------
# Dataset preview
# --------------------------
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# --------------------------
# Ensure 'Survived' exists
# --------------------------
if "Survived" not in df.columns:
    st.error("Dataset must contain a column named 'Survived'.")
    st.stop()

# --------------------------
# Prepare data
# --------------------------
X = df.drop("Survived", axis=1)
y = df["Survived"]

X = pd.get_dummies(X)

imputer = SimpleImputer(strategy="mean")
X = imputer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------
# Train Naive Bayes model
# --------------------------
model = GaussianNB()
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

st.success(f"Model trained successfully! Accuracy: {acc:.2f}")

# --------------------------
# Save model
# --------------------------
if st.button("💾 Save Model"):
    joblib.dump(model, "naive_bayes_model.joblib")
    st.success("Saved as naive_bayes_model.joblib")
