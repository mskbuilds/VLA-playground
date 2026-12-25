"""
Train SimpleVLA to match images with captions (CLIP-style) on a Flickr8k subset.
Runs unchanged on a desktop GPU, a Jetson, or CPU.
"""
from datasets import load_dataset
from torch.utils.data import DataLoader
import torch
from torchvision import transforms
from transformers import AutoTokenizer

from models import SimpleVLA

# One of the two train files (~400 MB) is enough for a demo
dataset = load_dataset(
    "jxie/flickr8k", data_files="data/train-00000-*.parquet", split="train[:1000]"
)

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    # ImageNet stats, which the pretrained ResNet18 expects
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

def collate_fn(batch):
    images = [transform(b["image"].convert("RGB")) for b in batch]
    texts = [b["caption_0"] for b in batch]
    enc = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    return torch.stack(images), enc.input_ids, enc.attention_mask

# Each image is contrasted with the others in its batch; lower batch_size if memory runs out
loader = DataLoader(dataset, batch_size=32, shuffle=True, drop_last=True, collate_fn=collate_fn)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model = SimpleVLA().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

epochs = 3

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for images, input_ids, attention_mask in loader:
        images = images.to(device)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        img_embeds, text_embeds = model(images, input_ids, attention_mask)
        loss = model.compute_loss(img_embeds, text_embeds)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader):.4f}")
