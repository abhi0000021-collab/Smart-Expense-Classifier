# Smart Expense Classifier (Streamlit)

This project trains a fresh text classification model (TF‑IDF + Naive Bayes) to predict expense **Category** from **Description**.

## 1) Setup
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## 2) Run
```bash
streamlit run app.py
```
Streamlit will open at http://localhost:8501

## 3) Data Format
Training CSV must contain:
```
Description,Category
Pizza at canteen,Food
Bus to campus,Transport
...
```

## 4) Demo Options
- Use the built-in **sample_expenses.csv** (180 rows) from the sidebar.
- Or upload your own labeled CSV.
- Try **single prediction** or **batch prediction** and download results.
