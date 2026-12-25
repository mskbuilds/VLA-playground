"""
Train SimpleVLA to predict robot actions from a camera image and an instruction
(behavior cloning) on part of LIBERO-Goal: 10 instructions, all in the same scene.
Runs unchanged on a desktop GPU, a Jetson, or CPU.

An action is 7 numbers: move xyz, rotate xyz, gripper.
"""
from functools import partial

from datasets import load_dataset
from torch.utils.data import DataLoader
import torch
from torchvision import transforms
from transformers import AutoTokenizer

from models import SimpleVLA

# Each file is ~100 MB and holds whole episodes, so the held-out file shares none with training
repo = "lerobot/libero_goal_image"
files = [f"data/chunk-000/file-{i:03d}.parquet" for i in range(16)]
data = load_dataset(repo, data_files={"train": files[:-1], "test": files[-1:]})
# Neighbouring frames (10 per second) are nearly identical, so use every second one
trainset, testset = [data[s].select(range(0, len(data[s]), 2)) for s in ("train", "test")]

tasks = load_dataset(repo, data_files="meta/tasks.parquet", split="train")
instructions = {t["task_index"]: t["task"] for t in tasks}

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
resize = transforms.Resize((224, 224))
# Shift training images a little at random. This makes scenes harder to memorize, so the
# model has to rely more on the instruction.
random_shift = transforms.RandomCrop(224, padding=16, padding_mode="edge")
to_input = transforms.Compose([
    transforms.ToTensor(),
    # ImageNet stats, which the pretrained ResNet18 expects
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
train_transform = transforms.Compose([resize, random_shift, to_input])
test_transform = transforms.Compose([resize, to_input])

def collate_fn(batch, transform=test_transform, instruction_offset=0):
    # instruction_offset > 0 deliberately pairs every frame with a wrong instruction
    images = [transform(b["observation.images.image"].convert("RGB")) for b in batch]
    texts = [instructions[(b["task_index"] + instruction_offset) % len(instructions)] for b in batch]
    enc = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    actions = torch.tensor([b["action"] for b in batch])
    return torch.stack(images), enc.input_ids, enc.attention_mask, actions

# Lower batch_size if memory runs out
trainloader = DataLoader(trainset, batch_size=32, shuffle=True, drop_last=True,
                         collate_fn=partial(collate_fn, transform=train_transform))

# The instruction matters most early in an episode, before the arm's position gives the task
# away. So also score the first 3 seconds with the right and with a wrong instruction: the
# bigger the difference, the more the model listens.
early = testset.select([i for i, f in enumerate(testset["frame_index"][:]) if f < 30])
testloaders = {
    "Held-out": DataLoader(testset, batch_size=32, collate_fn=collate_fn),
    "Early": DataLoader(early, batch_size=32, collate_fn=collate_fn),
    "Early, wrong instruction": DataLoader(early, batch_size=32,
                                           collate_fn=partial(collate_fn, instruction_offset=5)),
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | Train frames: {len(trainset)} | Held-out frames: {len(testset)}")

model = SimpleVLA(action_dim=7).to(device)
train_actions = torch.tensor(trainset["action"][:])
model.action_mean.copy_(train_actions.mean(0))
model.action_std.copy_(train_actions.std(0))

def evaluate(loader):
    model.eval()
    total = 0
    with torch.no_grad():
        for batch in loader:
            total += model.compute_action_loss(*[x.to(device) for x in batch]).item() * len(batch[0])
    return total / len(loader.dataset)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

epochs = 3

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for batch in trainloader:
        loss = model.compute_action_loss(*[x.to(device) for x in batch])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    scores = " | ".join(f"{name}: {evaluate(loader):.4f}" for name, loader in testloaders.items())
    print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(trainloader):.4f} | {scores}")
