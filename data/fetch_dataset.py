import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "data", "spam_ham_dataset.csv")

def load_dataset():
    if not os.path.exists(CSV_PATH):
        print("Dataset not found!")
        return None

    print("Loading dataset from local CSV...")
    df = pd.read_csv(CSV_PATH)
    print("Dataset loaded successfully!")

    return df


if __name__ == "__main__":
    df = load_dataset()
    print(df.head())