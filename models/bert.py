"""
BERT setup for playing with and inspecting layers (mirrors models/resnet.py style).

Layer hierarchy (DistilBERT):
  embeddings     -> word + position embeddings
  encoder.layer[0..5] -> each Transformer block (attention + FFN)
  (no pooler in DistilBERT; use last_hidden_state[:, 0] for [CLS])
"""
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class SimpleBERT(nn.Module):
    """
    BERT/DistilBERT with explicit layer references so you can hook and inspect.

    Usage:
      model = SimpleBERT(num_classes=10)
      # Inspect structure:
      model.print_layer_structure()
      # Access layers by name:
      out = model.embeddings(input_ids)
      for layer in model.encoder_layers:
          out = layer(out, ...)
    """

    def __init__(self, num_classes=10, pretrained_name="distilbert-base-uncased", dropout=0.1):
        super().__init__()
        self.pretrained_name = pretrained_name
        config = AutoConfig.from_pretrained(pretrained_name)

        # Load backbone and keep its internal structure visible
        self.backbone = AutoModel.from_pretrained(pretrained_name, config=config)

        # Explicit references so you can do model.encoder_layers[i](...)
        self.embeddings = self.backbone.embeddings
        if hasattr(self.backbone, "transformer"):
            # DistilBERT
            self.encoder = self.backbone.transformer
            self.encoder_layers = self.encoder.layer
        else:
            # BERT
            self.encoder = self.backbone.encoder
            self.encoder_layers = self.encoder.layer

        hidden_size = getattr(config, "dim", getattr(config, "hidden_size", 768))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask=None):
        # You can step through here: embeddings -> encoder_layers[0..5] -> classifier
        x = self.embeddings(input_ids)
        x = self.encoder(x, attention_mask=attention_mask)
        # DistilBERT: use last hidden state [CLS] (first token)
        cls_repr = x.last_hidden_state[:, 0, :]
        cls_repr = self.dropout(cls_repr)
        logits = self.classifier(cls_repr)
        return logits

    def print_layer_structure(self):
        """Print layer names and shapes for exploration."""
        print("SimpleBERT layer structure (pretrained_name=%s):" % self.pretrained_name)
        print("  embeddings:", self.embeddings)
        print("  encoder (transformer):", self.encoder)
        for i, layer in enumerate(self.encoder_layers):
            print("    encoder.layer[%d]: %s" % (i, type(layer).__name__))
        print("  classifier:", self.classifier)
