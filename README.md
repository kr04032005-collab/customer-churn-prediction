# Customer Churn Prediction & Retention Analytics
🚀 **Live Project Demo:** [View Live Dashboard](https://nitish-customer-churn.streamlit.app/)

💻 **GitHub Repository:** [View Source Code](https://github.com/kr04032005-collab/customer-churn-prediction)

An end-to-end machine-learning portfolio project that estimates telecom customer churn risk using the public IBM Telco Customer Churn sample dataset.

## Project features
- Data loading and cleaning with Pandas
- Exploratory analysis of churn patterns
- Preprocessing with imputation, scaling and one-hot encoding
- Logistic Regression classification pipeline
- Evaluation with precision, recall, F1-score and ROC-AUC
- Interactive Streamlit dashboard with customer-level churn probability estimates
- SQL examples for retention analysis

## Tech stack
Python, Pandas, Scikit-learn, Streamlit, SQL

## Dataset
The project downloads the IBM Telco Customer Churn sample CSV when first run:
[IBM sample dataset](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)

The data describes a fictional telecom provider and is intended for learning and demonstration. The raw CSV and trained model are excluded from Git using `.gitignore`; they are downloaded/generated locally.

## Run locally (Windows PowerShell)
1. Install Python 3.10 or newer.
2. Open this project folder in VS Code or PowerShell.
3. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
pip install -r requirements.txt
```

5. Train and evaluate the model:

```powershell
python download_data.py
python train_model.py
```

6. Launch the dashboard:

```powershell
streamlit run app.py
```

The first run downloads the dataset. The training script prints test-set metrics and saves them in `models/evaluation_metrics.csv`.

## Model evaluation
The model is evaluated on a stratified held-out test set using:
- Precision
- Recall
- F1-score
- ROC-AUC

Run `python train_model.py` to generate the actual metric values for your environment and dataset. Do not add unverified metric values to your resume.

## SQL
See [`sql/churn_analysis.sql`](sql/churn_analysis.sql) for sample SQL queries. Load the dataset into a table named `telco_churn` before running them. The SQL uses broadly supported syntax; minor changes may be needed for your database.

## Repository structure
```text
customer-churn-prediction/
├── app.py
├── train_model.py
├── download_data.py
├── requirements.txt
├── README.md
├── data/                 # downloaded CSV is ignored by Git
├── models/               # trained model and metrics are ignored by Git
├── screenshots/          # add your own dashboard screenshots here
└── sql/
    └── churn_analysis.sql
```

## Important note
This is an educational demonstration using a public sample dataset. Predictions are estimates and should not be used as the sole basis for real customer decisions.
