"""
Prepare dataset: load from Hugging Face, clean, dedupe, stratified 70/15/15 split.
Saves: data/raw.csv, data/cleaned.csv, data/train.csv, data/val.csv, data/test.csv, data/split_stats.json
"""
import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import load_dataset
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import DATA_DIR, SEED, clean_text


def load_raw():
    ds = load_dataset("zefang-liu/phishing-email-dataset")
    df = ds["train"].to_pandas()
    out = os.path.join(DATA_DIR, "raw.csv")
    df.to_csv(out, index=False)
    return df


def prepare(df):
    # keep only needed columns
    df = df[["Email Text", "Email Type"]].copy()
    df.columns = ["text", "label"]

    before = len(df)
    # drop missing / empty
    df["text"] = df["text"].astype(str).str.strip()
    df = df[~df["text"].isin(["", "nan", "None", "NaN", "null"])]
    df = df.dropna(subset=["text", "label"])

    # normalize labels
    label_map = {"Phishing Email": 1, "Safe Email": 0}
    df = df[df["label"].isin(label_map.keys())].copy()
    df["label"] = df["label"].map(label_map).astype(int)

    # clean text
    df["clean_text"] = df["text"].apply(clean_text)
    # drop empties after cleaning / very short
    df = df[df["clean_text"].str.len() > 10]

    # dedupe on cleaned text
    dupes = int(df.duplicated(subset=["clean_text"]).sum())
    df = df.drop_duplicates(subset=["clean_text"]).copy()

    stats = {
        "raw_rows": before,
        "after_cleaning": len(df),
        "duplicates_removed": dupes,
        "label_distribution": df["label"].value_counts().to_dict(),
        "label_names": {"0": "Safe Email", "1": "Phishing Email"},
    }
    return df, stats


def split_and_save(df, stats):
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=SEED, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"]
    )

    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        part.to_csv(os.path.join(DATA_DIR, f"{name}.csv"), index=False)

    stats["split"] = {
        "train": len(train_df),
        "val": len(val_df),
        "test": len(test_df),
        "train_label_dist": train_df["label"].value_counts().to_dict(),
        "val_label_dist": val_df["label"].value_counts().to_dict(),
        "test_label_dist": test_df["label"].value_counts().to_dict(),
    }

    with open(os.path.join(DATA_DIR, "split_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return train_df, val_df, test_df, stats


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    print("Loading dataset from Hugging Face...")
    df = load_raw()
    print(f"Raw rows: {len(df)}  columns: {list(df.columns)}")
    print(df["Email Type"].value_counts(dropna=False).to_string())

    df, stats = prepare(df)
    train_df, val_df, test_df, stats = split_and_save(df, stats)

    print("\n=== Data prep summary ===")
    print(json.dumps(stats, indent=2))
    print(f"\nSaved splits to {DATA_DIR}")
    return stats


if __name__ == "__main__":
    main()

