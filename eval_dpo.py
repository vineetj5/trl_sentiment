import argparse
import os
import re
import html

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm


# -----------------------------------------------------
# 0. SEED & DEVICE (CPU ONLY)
# -----------------------------------------------------

torch.manual_seed(42)

device = torch.device("cpu")
print("Using device:", device)

label2id = {"negative": 0, "neutral": 1, "positive": 2}
id2label = {v: k for k, v in label2id.items()}


# -----------------------------------------------------
# 1. CLEANING FUNCTION (similar to notebook Cell 1)
# -----------------------------------------------------

def clean_tweet(text: str) -> str:
    text = str(text)
    text = text.lower()
    # remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    # remove mentions
    text = re.sub(r"@\w+", "", text)
    # remove hashtag symbol but keep word
    text = re.sub(r"#", "", text)
    # unescape HTML entities
    text = html.unescape(text)
    # keep letters, digits, basic punctuation
    text = re.sub(r"[^a-z0-9\s\.,!?']", " ", text)
    # collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -----------------------------------------------------
# 2. DATA LOADING + 30% SUBSET + 80/10/10 SPLIT
# -----------------------------------------------------



def prepare_test_df(csv_path: str) -> pd.DataFrame:
    print(f"\nLoading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Expecting Kaggle "Tweets.csv" format
    if "text" not in df.columns or "airline_sentiment" not in df.columns:
        raise ValueError(
            "CSV must contain 'text' and 'airline_sentiment' columns."
        )

    df = df[["text", "airline_sentiment"]].dropna()
    df["airline_sentiment"] = df["airline_sentiment"].str.lower()

    # Keep only the three main labels
    df = df[df["airline_sentiment"].isin(["negative", "neutral", "positive"])]
    print(f"Total raw samples: {len(df)}")

    # Clean text
    print("Cleaning text...")
    df["clean_text"] = df["text"].apply(clean_tweet)

    # 30% subset (stratified) – use train_test_split, not DataFrame.sample
    print("\nCreating 30% stratified subset...")
    df_subset, _ = train_test_split(
        df,
        test_size=0.7,  # keep 30% (drop 70%)
        stratify=df["airline_sentiment"],
        random_state=42,
    )
    df_small = df_subset.reset_index(drop=True)

    print("30% subset size:", len(df_small))
    print("30% subset distribution:")
    print(df_small["airline_sentiment"].value_counts(normalize=True))

    # 80/20 stratified split, then 10/10 from the 20%
    train_df, temp_df = train_test_split(
        df_small,
        test_size=0.2,
        stratify=df_small["airline_sentiment"],
        random_state=42,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["airline_sentiment"],
        random_state=42,
    )

    print("\nSplit sizes (from 30% subset):")
    print("Train:", len(train_df))
    print("Val  :", len(val_df))
    print("Test :", len(test_df))

    print("\nTest distribution:")
    print(test_df["airline_sentiment"].value_counts(normalize=True))

    return test_df.reset_index(drop=True)



# -----------------------------------------------------
# 3. PROMPT + LABEL EXTRACTION
# -----------------------------------------------------

def build_prompt(text: str) -> str:
    return f'Tweet: "{text}"\nSentiment:'


def extract_label(gen_text: str):
    """
    Extract first word, strip punctuation, and map to {negative, neutral, positive}.
    """
    txt = gen_text.strip().lower()
    if not txt:
        return None

    first = re.split(r"\s+", txt)[0]
    first = re.sub(r"[^a-z]", "", first)

    if first in {"negative", "neutral", "positive"}:
        return first
    return None


# -----------------------------------------------------
# 4. PREDICTION FUNCTION
# -----------------------------------------------------

def predict(text: str, tokenizer, model) -> str:
    prompt = build_prompt(text)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=64,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = outputs[0, prompt_len:]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    lab = extract_label(gen_text)
    if lab is None:
        lab = "neutral"
    return lab


# -----------------------------------------------------
# 5. MAIN EVAL LOGIC
# -----------------------------------------------------

def main(model_dir: str, data_path: str):
    print(f"\nLoading DPO model from: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    tokenizer.padding_side = "right"

    model.to(device)
    model.eval()

    test_df = prepare_test_df(data_path)

    true_labels = []
    pred_labels = []
    failures = []

    print("\n=== Running TEST evaluation for DPO model ===")
    for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
        text = row["clean_text"]
        true_lab = row["airline_sentiment"].lower()

        pred_lab = predict(text, tokenizer, model)

        true_labels.append(true_lab)
        pred_labels.append(pred_lab)

        if pred_lab != true_lab and len(failures) < 5:
            failures.append(
                f"Tweet: '{text}' | Truth: '{true_lab}' | Pred: '{pred_lab}'"
            )

    y_true = [label2id[l] for l in true_labels]
    y_pred = [label2id[l] for l in pred_labels]

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print("\n=== TEST SET RESULTS (DPO GPT-2) ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")

    results_df = pd.DataFrame({"true": true_labels, "pred": pred_labels})

    print("\nPrediction distribution:")
    print(results_df["pred"].value_counts(normalize=True).rename("proportion"))

    print("\nConfusion matrix:")
    print(pd.crosstab(results_df["true"], results_df["pred"]))

    print("\n⚠️ Sample misclassifications:")
    for f in failures:
        print("  -", f)

    # Sample predictions
    print("\n=== SAMPLE PREDICTIONS (5 examples) ===")
    sample = test_df.sample(5, random_state=7)
    for i, row in sample.iterrows():
        txt = row["clean_text"]
        true_lab = row["airline_sentiment"].lower()
        pred_lab = predict(txt, tokenizer, model)

        print(f"\n--- Example {i} ---")
        print("Tweet      :", txt)
        print("True label :", true_lab)
        print("Pred label :", pred_lab)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DPO GPT-2 sentiment model on Tweets dataset.")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="gpt2-sentiment-dpo",
        help="Path to the saved DPO model directory.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="Tweets.csv",
        help="Path to Tweets.csv (or equivalent) file.",
    )
    args = parser.parse_args()

    main(args.model_dir, args.data_path)
