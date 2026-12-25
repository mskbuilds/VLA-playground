"""
Train ArmVLA on SO-101 demonstrations recorded with LeRobot, using one static camera.

To use your own recordings, change repo (a Hugging Face name or a local folder) and camera.
"""
from collections import defaultdict
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import AutoTokenizer

from lerobotData import load_lerobot
from models import ArmVLA

repo = "youliangtan/so101-table-cleanup"
camera = "front"
image_every = 6   # use every 6th image: 5 per second at 30 fps
epochs = 4

fps, episodes = load_lerobot(repo, camera, image_every)
chunk_size = fps  # predict one second of actions
episodes = [e for e in episodes if len(e["actions"]) >= chunk_size]  # drop false starts

# Hold out every 5th episode of each task
by_task = defaultdict(list)
for e in episodes:
    by_task[e["task"]].append(e)
tasks = sorted(by_task)
train_episodes = [e for es in by_task.values() for i, e in enumerate(es) if i % 5 != 4]
test_episodes = [e for es in by_task.values() for i, e in enumerate(es) if i % 5 == 4]

def make_samples(episodes):
    samples = []
    for e in episodes:
        last = len(e["actions"]) - 1
        for i in range(len(e["images"])):
            frame = i * image_every
            steps = np.minimum(np.arange(frame, frame + chunk_size), last)  # at the end, hold the last action
            samples.append((e["images"], i, e["task"], e["states"][frame], e["actions"][steps]))
    return samples

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
# Small random shifts make scenes harder to memorize
random_shift = transforms.RandomCrop(224, padding=16, padding_mode="edge")

def collate_fn(batch, augment=False, wrong_instruction=False):
    images = [torch.from_numpy(np.array(b[0][b[1]])) for b in batch]
    if augment:
        images = [random_shift(im.permute(2, 0, 1)).permute(1, 2, 0) for im in images]
    texts = [b[2] for b in batch]
    if wrong_instruction:
        texts = [tasks[(tasks.index(t) + 1) % len(tasks)] for t in texts]
    enc = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    states = torch.from_numpy(np.stack([b[3] for b in batch]))
    actions = torch.from_numpy(np.stack([b[4] for b in batch]))
    return torch.stack(images), enc.input_ids, enc.attention_mask, states, actions

trainset, testset = make_samples(train_episodes), make_samples(test_episodes)
trainloader = DataLoader(trainset, batch_size=32, shuffle=True, drop_last=True,
                         collate_fn=partial(collate_fn, augment=True))
testloader = DataLoader(testset, batch_size=32, collate_fn=collate_fn)
wrongloader = DataLoader(testset, batch_size=32, collate_fn=partial(collate_fn, wrong_instruction=True))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | Tasks: {len(tasks)} | Episodes: {len(train_episodes)} train, "
      f"{len(test_episodes)} held-out | Images: {len(trainset)} train, {len(testset)} held-out")

train_states = torch.from_numpy(np.stack([s[3] for s in trainset]))
train_actions = torch.from_numpy(np.stack([s[4] for s in trainset]))
scale = train_actions.std((0, 1)).clamp(min=1e-3)

model = ArmVLA(joints=train_states.shape[1], chunk_size=chunk_size).to(device)
model.set_normalization(train_states, train_actions)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

def error(predicted, actions):
    # Scaled by how much each joint moves overall, so every joint counts equally
    return (((predicted - actions) / scale) ** 2).mean((1, 2)).sum().item()

def evaluate(loader):
    model.eval()
    total = 0
    with torch.no_grad():
        for *inputs, actions in loader:
            total += error(model.predict_actions(*[x.to(device) for x in inputs]).cpu(), actions)
    return total / len(loader.dataset)

# The score to beat: an arm that just stays where it is
hold_still = sum(error(states[:, None], actions) for *_, states, actions in testloader) / len(testset)
print(f"Held-out error if the arm holds still: {hold_still:.4f}")

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for batch in trainloader:
        loss = model.compute_loss(*[x.to(device) for x in batch])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    line = f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(trainloader):.4f} | Held-out error: {evaluate(testloader):.4f}"
    if len(tasks) > 1:  # a model that listens does worse here
        line += f" | With a wrong instruction: {evaluate(wrongloader):.4f}"
    print(line)

torch.save(dict(config=model.config, model=model.state_dict(), tasks=tasks, camera=camera, fps=fps), "so101_vla.pt")
print("Saved so101_vla.pt")
