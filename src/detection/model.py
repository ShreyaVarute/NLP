import torch
import torch.nn as nn
from transformers import DistilBertModel


class PhishingDetector(nn.Module):
    def __init__(self, num_labels: int = 2, dropout_prob: float = 0.3):
        super(PhishingDetector, self).__init__()

        # Load pretrained DistilBERT
        self.distilbert = DistilBertModel.from_pretrained(
            "distilbert-base-uncased"
        )

        hidden_size = self.distilbert.config.hidden_size  # 768

        # Improved classifier head
        self.fc1 = nn.Linear(hidden_size, 512)
        self.norm1 = nn.LayerNorm(512)

        self.fc2 = nn.Linear(512, 128)

        self.classifier = nn.Linear(128, num_labels)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_prob)

        self._init_weights()

    def _init_weights(self):
        """Initialize classifier weights."""
        for module in [self.fc1, self.fc2, self.classifier]:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids, attention_mask):

        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # CLS token representation
        hidden_state = outputs.last_hidden_state[:, 0, :]

        x = self.fc1(hidden_state)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)

        logits = self.classifier(x)

        return logits

    def get_attention_weights(self, input_ids, attention_mask):
        """Extract attention weights for explainability."""

        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True
        )

        return outputs.attentions