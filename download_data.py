from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
DEST = DATA_DIR / "Telco-Customer-Churn.csv"
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

if not DEST.exists():
    print("Downloading the public IBM Telco Customer Churn sample dataset...")
    urlretrieve(URL, DEST)
print(f"Dataset ready: {DEST}")
