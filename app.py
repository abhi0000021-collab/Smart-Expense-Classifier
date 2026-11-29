
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

st.set_page_config(page_title="Smart Expense Classifier", page_icon="💰", layout="wide")
st.title("💰 Smart Expense Classifier (Streamlit)")

st.markdown("This demo trains a fresh ML model from your CSV and predicts expense **Category** from the **Description**.")
st.markdown("- Required CSV columns: **Description**, **Category**")
st.markdown("- Use the sample dataset to get started instantly.")

st.sidebar.header("1) Training Data")
uploaded = st.sidebar.file_uploader("Upload CSV (must include: Description, Category)", type=["csv"])
use_sample = st.sidebar.checkbox("Use built-in sample dataset", value=True if not uploaded else False)

@st.cache_data
def load_sample():
    return pd.read_csv("sample_expenses.csv")

if use_sample and not uploaded:
    df = load_sample()
else:
    df = pd.read_csv(uploaded) if uploaded is not None else None

if df is None:
    st.warning("Upload a CSV or tick 'Use built-in sample dataset' to continue.")
    st.stop()

if not {"Description","Category"}.issubset(df.columns):
    st.error("CSV must contain both 'Description' and 'Category' columns.")
    st.stop()

df = df.dropna(subset=["Description","Category"]).astype({"Description": "string", "Category": "string"})
st.subheader("📄 Training Data Preview")
st.dataframe(df.head(20), use_container_width=True)

try:
    X_train, X_test, y_train, y_test = train_test_split(
        df["Description"], df["Category"], test_size=0.25, random_state=42, stratify=df["Category"]
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        df["Description"], df["Category"], test_size=0.25, random_state=42
    )

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1)),
    ("clf", MultinomialNB())
])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
st.success(f"✅ Model trained! Holdout accuracy: **{acc*100:.2f}%**")

with st.expander("🔎 Classification Report"):
    st.text(classification_report(y_test, y_pred))

with st.expander("🧮 Confusion Matrix"):
    cm = pd.DataFrame(confusion_matrix(y_test, y_pred),
                      index=sorted(y_test.unique()), columns=sorted(y_test.unique()))
    st.dataframe(cm)

st.sidebar.header("2) Optional: Save / Load Model")
col1, col2 = st.sidebar.columns(2)
if col1.button("Save model"):
    joblib.dump(model, "expense_model.pkl")
    st.sidebar.success("Saved as expense_model.pkl")
if col2.button("Load model"):
    try:
        model = joblib.load("expense_model.pkl")
        st.sidebar.success("Loaded expense_model.pkl")
    except Exception as e:
        st.sidebar.error(f"Load failed: {e}")

st.divider()

st.header("🔹 Classify a single expense")
single = st.text_input("Enter description (e.g., 'Uber to campus', 'Lunch at mess')")
if st.button("Predict Category", disabled=model is None):
    if single.strip():
        pred = model.predict([single])[0]
        st.success(f"Predicted Category: **{pred}**")
    else:
        st.error("Please type a description.")

st.divider()

st.header("🔹 Batch classify a CSV")
batch = st.file_uploader("Upload CSV with a 'Description' column", type=["csv"], key="batch")
if st.button("Run Batch Prediction", disabled=model is None):
    if batch is None:
        st.error("Please upload a CSV for batch classification.")
    else:
        bdf = pd.read_csv(batch)
        if "Description" not in bdf.columns:
            st.error("CSV must have a 'Description' column.")
        else:
            bdf["Predicted Category"] = model.predict(bdf["Description"].astype("string"))
            st.dataframe(bdf, use_container_width=True)
            st.download_button("Download predictions.csv",
                               bdf.to_csv(index=False),
                               file_name="predictions.csv",
                               mime="text/csv")
