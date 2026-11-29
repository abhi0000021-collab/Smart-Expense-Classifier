# Smart Expense Classifier

A machine learning-based web application that predicts expense categories from transaction descriptions using Natural Language Processing (NLP) and Multinomial Naive Bayes.

The application is built with **Python, Streamlit, Scikit-learn, and TF-IDF Vectorization**. Users can classify individual expenses or upload a CSV file to predict multiple expense categories at once.

## Features

- **Single Expense Prediction:** Predict the category of an expense using its description.
- **Batch Prediction:** Upload a CSV file to classify multiple expenses.
- **Model Training:** Train a machine learning model using your own labeled dataset.
- **Model Evaluation:** View accuracy, classification report, and confusion matrix.
- **Sample Dataset:** Try the application using the included sample expense dataset.
- **Download Results:** Download batch prediction results as a CSV file.
- **Model Saving and Loading:** Save and reuse the trained model.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes
- Joblib

## Project Structure

```text
Smart-Expense-Classifier/
│
├── app.py
├── sample_expenses.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/abhi0000021-collab/Smart-Expense-Classifier.git
```

### 2. Navigate to the Project Directory

```bash
cd Smart-Expense-Classifier
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application using:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal. By default:

```text
http://localhost:8501
```

## Dataset Format

The training dataset must be a CSV file containing two columns:

- `Description` – Description of the expense.
- `Category` – Actual expense category (label).

**Example:**

```csv
Description,Category
Pizza at canteen,Food
Bus to campus,Transport
Movie ticket,Entertainment
Electricity bill,Utilities
Textbook purchase,Education
```

The repository includes a sample dataset named `sample_expenses.csv` containing approximately 180 expense records.

## Machine Learning Workflow

1. Load the expense dataset.
2. Preprocess expense descriptions using TF-IDF Vectorization.
3. Split the dataset into training and testing sets.
4. Train a Multinomial Naive Bayes classifier.
5. Evaluate model performance using accuracy, classification report, and confusion matrix.
6. Predict categories for individual or multiple expense descriptions.

## Supported Expense Categories

- Food
- Entertainment
- Shopping
- Utilities
- Transport
- Education
- Stationery
- Health
- Other

## Future Improvements

- Integrate additional machine learning classification algorithms.
- Improve prediction accuracy using a larger and more diverse dataset.
- Add expense amount tracking and spending analytics.
- Develop visual dashboards for expense insights.

## Author

**Abhijith**

GitHub: [abhi0000021-collab](https://github.com/abhi0000021-collab)

LinkedIn: [Abhijith](https://www.linkedin.com/in/abhijith21/)

---

*This project was developed as a machine learning mini-project to explore text classification and practical NLP applications.*