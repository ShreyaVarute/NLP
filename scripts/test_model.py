"""
Test the trained phishing detection model on custom emails.
Run: python scripts/test_model.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from transformers import DistilBertTokenizer
from src.detection.model import PhishingDetector


def predict_email(model, tokenizer, text: str, device: str):
    """Predict whether a single email is phishing or legitimate."""

    model.eval()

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

    return label, phish_prob, legit_prob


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

    print("=" * 70)
    print("PHISHING EMAIL DETECTION TEST")
    print("=" * 70)

    correct = 0

    for i, email in enumerate(test_emails):

        label, phish_prob, legit_prob = predict_email(
            model, tokenizer, email["text"], device
        )

        is_correct = label == email["expected"]

        if is_correct:
            correct += 1

        status = "✓" if is_correct else "✗"

        print(f"\n[{i+1}] {status}")
        print("Expected:", email["expected"])
        print("Predicted:", label)
        print(f"Phishing probability: {phish_prob:.4f}")
        print(f"Legitimate probability: {legit_prob:.4f}")
        print("Email:", email["text"])

    print("\n" + "=" * 70)
    print(f"Accuracy on test samples: {correct}/{len(test_emails)} ({100*correct/len(test_emails):.1f}%)")
    print("=" * 70)


if __name__ == "__main__":
    main()