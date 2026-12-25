import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from transformers import AutoModel

class ArmVLA(nn.Module):
    """
    VLA for a real arm: camera image + instruction + joint positions -> the next chunk of actions.

    Differences from SimpleVLA:
      - It knows the joint positions, and predicts movement relative to them.
      - It predicts a chunk of actions instead of one, for smoother motion.
      - It keeps the 7x7 grid of image features, and uses the instruction and joint
        positions to choose where to look (attention) instead of averaging it away.
    """
    def __init__(self, joints=6, chunk_size=30, dim=256):
        super().__init__()
        self.config = dict(joints=joints, chunk_size=chunk_size, dim=dim)

        # Vision: pretrained ResNet18 up to its last feature grid
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.vision_encoder = nn.Sequential(*list(resnet.children())[:-2])
        self.vision_projection = nn.Linear(512, dim)
        self.position = nn.Parameter(torch.randn(1, 49, dim) * 0.02)

        # Language
        self.text_encoder = AutoModel.from_pretrained("distilbert-base-uncased")
        self.text_projection = nn.Linear(self.text_encoder.config.dim, dim)

        # Joint positions
        self.state_projection = nn.Linear(joints, dim)

        self.query = nn.Linear(2 * dim, dim)
        self.attention = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
        self.action_head = nn.Sequential(
            nn.LayerNorm(3 * dim),
            nn.Linear(3 * dim, 256),
            nn.ReLU(),
            nn.Linear(256, chunk_size * joints),
        )

        # Buffers are saved with the weights, so a loaded model needs no extra setup
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]))  # ImageNet
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]))
        self.register_buffer("state_mean", torch.zeros(joints))
        self.register_buffer("state_std", torch.ones(joints))
        self.register_buffer("move_mean", torch.zeros(joints))
        self.register_buffer("move_std", torch.ones(joints))

    def set_normalization(self, states, actions):
        """states: (n, joints), actions: (n, chunk_size, joints), both from the training data."""
        moves = actions - states[:, None]
        self.state_mean.copy_(states.mean(0))
        self.state_std.copy_(states.std(0).clamp(min=1e-3))  # a joint that never moves has std 0
        self.move_mean.copy_(moves.mean((0, 1)))
        self.move_std.copy_(moves.std((0, 1)).clamp(min=1e-3))

    def forward(self, images, input_ids, attention_mask, states):
        """images: uint8 RGB (batch, 224, 224, 3). Returns normalized moves (batch, chunk_size, joints)."""
        x = (images.float() / 255 - self.image_mean) / self.image_std
        grid = self.vision_encoder(x.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)
        grid = self.vision_projection(grid) + self.position

        text = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text = self.text_projection(text.last_hidden_state[:, 0])
        state = self.state_projection((states - self.state_mean) / self.state_std)

        query = self.query(torch.cat([text, state], dim=-1))[:, None]
        seen = self.attention(query, grid, grid, need_weights=False)[0][:, 0]

        moves = self.action_head(torch.cat([seen, text, state], dim=-1))
        return moves.view(-1, self.config["chunk_size"], self.config["joints"])

    def compute_loss(self, images, input_ids, attention_mask, states, actions):
        target = (actions - states[:, None] - self.move_mean) / self.move_std
        return F.mse_loss(self(images, input_ids, attention_mask, states), target)

    def predict_actions(self, images, input_ids, attention_mask, states):
        """Target joint positions (batch, chunk_size, joints), in the dataset's units. Call eval() first."""
        moves = self(images, input_ids, attention_mask, states)
        return states[:, None] + moves * self.move_std + self.move_mean
