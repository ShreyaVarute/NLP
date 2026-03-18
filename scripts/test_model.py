"""
Test the trained phishing detection model on custom emails
AND full test dataset evaluation.

Run:
python scripts/test_model.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import pandas as pd
import re

from transformers import DistilBertTokenizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

from src.detection.model import PhishingDetector


# ---------------------------------------------------------
# SAME CLEANING AS TRAINING (VERY IMPORTANT)
# ---------------------------------------------------------
def clean_email_text(text):
    if not isinstance(text, str):
        return ""

    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' urltoken ', text)
    text = re.sub(r'\S+@\S+', ' emailtoken ', text)
    text = re.sub(r'\d+', ' numtoken ', text)
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# ---------------------------------------------------------
# SINGLE EMAIL PREDICTION
# ---------------------------------------------------------
def predict_email(model, tokenizer, text: str, device: str):

    model.eval()

    text = clean_email_text(text)

    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=256,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(logits, dim=1).item()

    label = "PHISHING" if pred == 1 else "LEGITIMATE"

    phish_prob = probs[0][1].item()
    legit_prob = probs[0][0].item()
    confidence = max(phish_prob, legit_prob)

    return label, phish_prob, legit_prob, confidence


# ---------------------------------------------------------
# FULL DATASET EVALUATION (FOR PAPER)
# ---------------------------------------------------------
def evaluate_full_dataset(model, tokenizer, device):

    print("\n" + "=" * 70)
    print("FULL TEST DATASET EVALUATION")
    print("=" * 70)

    df = pd.read_csv("data/processed/test.csv")

    preds = []
    labels = []

    model.eval()

    for text, label in zip(df["text"], df["label"]):

        text = clean_email_text(text)

        encoding = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=256,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        with torch.no_grad():
            logits = model(input_ids, attention_mask)
            pred = torch.argmax(logits, dim=1).item()

        preds.append(pred)
        labels.append(label)

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    precision = precision_score(labels, preds)
    recall = recall_score(labels, preds)

    print(f"Accuracy  : {acc:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(labels, preds))


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = "models/distilbert_baseline/best_model.pt"

    if not os.path.exists(model_path):
        print("Model not found. Train first using scripts/run_baseline.py")
        return

    print("Using device:", device)

    # Load model
    model = PhishingDetector(num_labels=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

    # ---------------------------------------------------------
    # CUSTOM TEST EMAILS
    # ---------------------------------------------------------
    test_emails = [
        {"text": "URGENT: Your PayPal account has been suspended. Verify immediately.", "expected": "PHISHING"},
        {"text": "Security Alert: Confirm your bank credentials within 24 hours.", "expected": "PHISHING"},
        {"text": "Congratulations! You won the international lottery. Send bank details.", "expected": "PHISHING"},
        {"text": "Your Netflix payment failed. Update billing information now.", "expected": "PHISHING"},
        {"text": "Your Apple ID has been locked. Click here to restore access.", "expected": "PHISHING"},

        {"text": "Reminder: Our weekly project meeting will be tomorrow at 10 AM.", "expected": "LEGITIMATE"},
        {"text": "Hi John, please review the financial report before Friday.", "expected": "LEGITIMATE"},
        {"text": "We are planning a team lunch this Friday at 1 PM.", "expected": "LEGITIMATE"},
        {"text": "Thanks for sending the updated presentation slides.", "expected": "LEGITIMATE"},
        {"text": "Your Amazon order has shipped and will arrive tomorrow.", "expected": "LEGITIMATE"},
    ]

    print("\n" + "=" * 70)
    print("CUSTOM EMAIL TEST")
    print("=" * 70)

    correct = 0

    for i, email in enumerate(test_emails):

        label, phish_prob, legit_prob, confidence = predict_email(
            model, tokenizer, email["text"], device
        )

        is_correct = label == email["expected"]
        correct += int(is_correct)

        status = "✓" if is_correct else "✗"

        print(f"\n[{i+1}] {status}")
        print("Expected:", email["expected"])
        print("Predicted:", label)
        print(f"Phishing prob: {phish_prob:.4f}")
        print(f"Legit prob   : {legit_prob:.4f}")
        print(f"Confidence   : {confidence:.4f}")
        print("Email:", email["text"])

    print("\n" + "=" * 70)
    print(f"Accuracy (custom): {correct}/{len(test_emails)} ({100*correct/len(test_emails):.1f}%)")
    print("=" * 70)

    # ---------------------------------------------------------
    # FULL DATASET EVALUATION
    # ---------------------------------------------------------
    evaluate_full_dataset(model, tokenizer, device)


if __name__ == "__main__":
    main()