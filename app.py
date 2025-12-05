import re
import html

import pandas as pd
import torch
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForCausalLM


# -----------------------------------------------------
# 0. GLOBALS: LABEL MAPS & DEVICE (CPU)
# -----------------------------------------------------

torch.manual_seed(42)

device = torch.device("cpu")
label2id = {"negative": 0, "neutral": 1, "positive": 2}
id2label = {v: k for k, v in label2id.items()}

MODEL_DIR = "gpt2-sentiment-dpo"
DATA_PATH = "Tweets.csv"


# -----------------------------------------------------
# 1. CLEANING FUNCTION (same as training style)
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
# 2. LOAD MODEL & DATA (CACHED)
# -----------------------------------------------------

@st.cache_resource
def load_model_and_tokenizer(model_dir: str):
    st.write(f"🔄 Loading model from `{model_dir}`...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    tokenizer.padding_side = "right"

    model.to(device)
    model.eval()
    st.write("✅ Model loaded.")
    return tokenizer, model


@st.cache_data
def prepare_test_df(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    if "text" not in df.columns or "airline_sentiment" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'airline_sentiment' columns.")

    df = df[["text", "airline_sentiment"]].dropna()
    df["airline_sentiment"] = df["airline_sentiment"].str.lower()
    df = df[df["airline_sentiment"].isin(["negative", "neutral", "positive"])]

    st.write(f"📊 Total raw samples: {len(df)}")

    # Clean
    df["clean_text"] = df["text"].apply(clean_tweet)

    # 30% subset (stratified)
    df_subset, _ = train_test_split(
        df,
        test_size=0.7,  # keep 30%
        stratify=df["airline_sentiment"],
        random_state=42,
    )
    df_small = df_subset.reset_index(drop=True)

    st.write(f"📊 30% subset size: {len(df_small)}")
    st.write("30% subset distribution:")
    st.write(df_small["airline_sentiment"].value_counts(normalize=True))

    # 80/10/10 split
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

    st.write("Split sizes (from 30% subset):")
    st.write(f"- Train: {len(train_df)}")
    st.write(f"- Val  : {len(val_df)}")
    st.write(f"- Test : {len(test_df)}")

    st.write("Test distribution:")
    st.write(test_df["airline_sentiment"].value_counts(normalize=True))

    return test_df.reset_index(drop=True)


# -----------------------------------------------------
# 3. PROMPT + LABEL EXTRACTION + PREDICT
# -----------------------------------------------------

def build_prompt(text: str) -> str:
    return f'Tweet: "{text}"\nSentiment:'


def extract_label(gen_text: str):
    txt = gen_text.strip().lower()
    if not txt:
        return None
    first = re.split(r"\s+", txt)[0]
    first = re.sub(r"[^a-z]", "", first)
    if first in {"negative", "neutral", "positive"}:
        return first
    return None


def predict_sentiment(text: str, tokenizer, model) -> str:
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
# 4. EVALUATION FUNCTION (WITH PROGRESS BAR)
# -----------------------------------------------------

def run_test_evaluation(test_df: pd.DataFrame, tokenizer, model):
    n = len(test_df)
    progress_bar = st.progress(0)
    status = st.empty()

    true_labels = []
    pred_labels = []
    failures = []

    for idx, (_, row) in enumerate(test_df.iterrows(), start=1):
        text = row["clean_text"]
        true_lab = row["airline_sentiment"].lower()

        pred_lab = predict_sentiment(text, tokenizer, model)

        true_labels.append(true_lab)
        pred_labels.append(pred_lab)

        if pred_lab != true_lab and len(failures) < 5:
            failures.append(
                f"Tweet: '{text}' | Truth: '{true_lab}' | Pred: '{pred_lab}'"
            )

        progress_bar.progress(idx / n)
        if idx % 20 == 0 or idx == n:
            status.text(f"Processed {idx}/{n} tweets")

    progress_bar.empty()
    status.empty()

    y_true = [label2id[l] for l in true_labels]
    y_pred = [label2id[l] for l in pred_labels]

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    results_df = pd.DataFrame({"true": true_labels, "pred": pred_labels})
    confusion = pd.crosstab(results_df["true"], results_df["pred"])

    return acc, macro_f1, results_df, confusion, failures


# -----------------------------------------------------
# 5. STREAMLIT UI
# -----------------------------------------------------

def init_chat_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []


def main():
    st.set_page_config(page_title="DPO GPT-2 Sentiment App", layout="wide")
    st.title("✈️ Airline Tweet Sentiment – DPO GPT-2")

    tokenizer, model = load_model_and_tokenizer(MODEL_DIR)

    tab1, tab2 = st.tabs(["📊 Evaluate on Test Set", "💬 Tweet Sentiment Chat"])

    # -------------------------------------------------
    # TAB 1: EVALUATION
    # -------------------------------------------------
    with tab1:
        st.header("📊 Test Set Evaluation")

        st.write(
            "Click the button below to run evaluation on a stratified 30% subset "
            "of the Tweets dataset (using the test split from 80/10/10)."
        )

        if st.button("Run Test Evaluation"):
            with st.spinner("Preparing test data..."):
                test_df = prepare_test_df(DATA_PATH)

            st.write(f"✅ Test set ready with {len(test_df)} samples.")
            st.write("🔁 Starting evaluation...")

            acc, macro_f1, results_df, confusion, failures = run_test_evaluation(
                test_df, tokenizer, model
            )

            st.subheader("Results")
            st.metric("Accuracy", f"{acc:.4f}")
            st.metric("Macro F1", f"{macro_f1:.4f}")

            st.subheader("Confusion Matrix")
            st.dataframe(confusion)

            st.subheader("Prediction Distribution")
            st.write(
                results_df["pred"]
                .value_counts(normalize=True)
                .rename("proportion")
            )

            st.subheader("Sample Misclassifications")
            if failures:
                for f in failures:
                    st.write("- ", f)
            else:
                st.write("No misclassifications captured in the first 5 errors.")

    # -------------------------------------------------
    # TAB 2: CHAT (input fixed at top, messages below)
    # -------------------------------------------------
    with tab2:
        st.header("💬 Tweet Sentiment Chat")
        init_chat_state()

        # --- Input area stays fixed under header ---
        user_input = st.text_input("Type a tweet to analyze…", key="tweet_input")
        send = st.button("Analyze sentiment")

        if send and user_input.strip():
            cleaned = clean_tweet(user_input)
            sentiment = predict_sentiment(cleaned, tokenizer, model)

            st.session_state.messages.append(
                {"user": user_input, "sentiment": sentiment}
            )

        st.markdown("---")

        # --- Conversation history rendered below input ---
        for msg in st.session_state.messages:
            with st.chat_message("user"):
                st.markdown(msg["user"])
            with st.chat_message("assistant"):
                st.markdown(f"**Sentiment:** `{msg['sentiment']}`")


if __name__ == "__main__":
    main()
