import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
from sklearn.model_selection import train_test_split
import re


# ---------------------------------------------------------
# Email Cleaning
# ---------------------------------------------------------
def clean_email_text(text: str):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    
    # remove html tags
    text = re.sub(r'<.*?>', ' ', text)

    # replace urls
    text = re.sub(r'http\S+|www\S+', ' <URL> ', text)

    # replace emails
    text = re.sub(r'\S+@\S+', ' <EMAIL> ', text)

    # replace numbers
    text = re.sub(r'\d+', ' <NUM> ', text)

    # normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# ---------------------------------------------------------
# Load dataset with automatic column detection
# ---------------------------------------------------------
def load_dataset(path, label_value=None):

    print("Reading:", path)

    try:
        df = pd.read_csv(path, encoding="latin1", on_bad_lines="skip")
    except:
        df = pd.read_csv(path, on_bad_lines="skip")

    text_col = None
    label_col = None

    for col in df.columns:
        col_lower = col.lower()

        if text_col is None and (
            "text" in col_lower or
            "email" in col_lower or
            "body" in col_lower or
            "message" in col_lower
        ):
            text_col = col

        if label_col is None and (
            "label" in col_lower or
            "type" in col_lower or
            "class" in col_lower
        ):
            label_col = col

    if text_col is None:
        print("Skipping file (no text column):", path)
        return None

    df = df.rename(columns={text_col: "text"})

    if label_value is not None:
        df["label"] = label_value

    elif label_col is not None:
        df = df.rename(columns={label_col: "label"})

        if df["label"].dtype == object:
            df["label"] = df["label"].apply(
                lambda x: 1 if str(x).lower() in
                ["phishing", "spam", "phishing email", "1"]
                else 0
            )
        else:
            df["label"] = df["label"].astype(int)

    else:
        print("No label column found, skipping:", path)
        return None

    df = df[["text", "label"]].dropna()

    print(
        f"Loaded {os.path.basename(path)} | "
        f"Total={len(df)} | "
        f"Phishing={df['label'].sum()} | "
        f"Legit={(df['label']==0).sum()}"
    )

    return df


# ---------------------------------------------------------
# Remove duplicates
# ---------------------------------------------------------
def remove_duplicates(df):

    before = len(df)

    df = df.drop_duplicates(subset=["text"])

    after = len(df)

    print(f"Removed {before-after} duplicates. Remaining: {after}")

    return df


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():

    os.makedirs("data/processed", exist_ok=True)

    dfs = []

    # -------------------------
    # Phishing datasets
    # -------------------------
    phishing_files = [
        "data/raw/CEAS_08.csv",
        "data/raw/Ling.csv",
        "data/raw/Nazario.csv",
        "data/raw/Nigerian_Fraud.csv"
    ]

    # -------------------------
    # Legitimate datasets
    # -------------------------
    legit_files = [
        "data/raw/Enron.csv",
        "data/raw/SpamAssasin.csv"
    ]

    # Load phishing datasets
    for path in phishing_files:
        if os.path.exists(path):
            df = load_dataset(path, label_value=1)
            if df is not None:
                dfs.append(df)
        else:
            print("File not found:", path)

    # Load legitimate datasets
    for path in legit_files:
        if os.path.exists(path):
            df = load_dataset(path, label_value=0)
            if df is not None:
                dfs.append(df)
        else:
            print("File not found:", path)

    # Safety check
    if len(dfs) == 0:
        raise ValueError("No datasets were loaded. Check your file paths.")

    # Combine
    combined = pd.concat(dfs, ignore_index=True)

    print("\nTotal combined dataset:", len(combined))
    print("Phishing:", combined["label"].sum(),
          "| Legitimate:", (combined["label"] == 0).sum())

    # Clean text
    print("\nCleaning email text...")
    combined["text"] = combined["text"].apply(clean_email_text)

    # Remove very short emails
    combined = combined[combined["text"].str.len() > 50]

    # Remove duplicates
    combined = remove_duplicates(combined)

    # -------------------------
    # Balance dataset
    # -------------------------
    phishing_df = combined[combined["label"] == 1]
    legit_df = combined[combined["label"] == 0]

    min_size = min(len(phishing_df), len(legit_df))

    phishing_df = phishing_df.sample(min_size, random_state=42)
    legit_df = legit_df.sample(min_size, random_state=42)

    combined = pd.concat([phishing_df, legit_df]).sample(frac=1, random_state=42)

    print("\nBalanced dataset size:", len(combined))
    print(combined["label"].value_counts())

    # -------------------------
    # Train / Val / Test split
    # -------------------------
    train_df, temp_df = train_test_split(
        combined,
        test_size=0.30,
        random_state=42,
        stratify=combined["label"]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df["label"]
    )

    # Save datasets
    train_df.to_csv("data/processed/train.csv", index=False)
    val_df.to_csv("data/processed/val.csv", index=False)
    test_df.to_csv("data/processed/test.csv", index=False)
    combined.to_csv("data/processed/all.csv", index=False)

    print("\nDataset saved successfully!")

    print("\nTrain size:", len(train_df))
    print("Validation size:", len(val_df))
    print("Test size:", len(test_df))


# ---------------------------------------------------------
# Run
# ---------------------------------------------------------
if __name__ == "__main__":
    main()