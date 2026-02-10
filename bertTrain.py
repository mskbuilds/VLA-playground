"""
Train SimpleBERT on a small text classification task (mirrors resnetTrain.py).
Run this to play with BERT and inspect layers; call model.print_layer_structure() to see the stack.
"""
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
from transformers import AutoTokenizer

from models import SimpleBERT

# Small text dataset (AG News has 4 classes; use a subset to keep it fast)
from datasets import load_dataset

dataset = load_dataset("ag_news", split="train[:5000]")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )

tokenized = dataset.map(
    tokenize,
    batched=True,
    remove_columns=["text"],
)
tokenized.set_format("torch")
trainloader = DataLoader(tokenized, batch_size=32, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 4  # AG News

model = SimpleBERT(num_classes=num_classes, pretrained_name="distilbert-base-uncased").to(device)
model.print_layer_structure()

optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
criterion = nn.CrossEntropyLoss()

epochs = 3

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch in trainloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        logits = model(input_ids, attention_mask=attention_mask)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(trainloader):.4f}")
