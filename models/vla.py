import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from transformers import AutoModel

class SimpleVLA(nn.Module):
    def __init__(self, embed_dim=256, action_dim=7):
        super().__init__()
        
        # Vision Encoder (Pretrained ResNet18)
        vision_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        vision_model.fc = nn.Linear(vision_model.fc.in_features, embed_dim)
        self.vision_encoder = vision_model
        
        # Text Encoder (Tiny DistilBERT)
        self.text_encoder = AutoModel.from_pretrained("distilbert-base-uncased")
        self.text_projection = nn.Linear(self.text_encoder.config.dim, embed_dim)

        # Learnable temperature (CLIP init). Without it, logits are stuck in [-1, 1]
        # and the contrastive loss can barely go down.
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

        # Action head: image + instruction embeddings -> one robot action
        self.action_head = nn.Sequential(
            nn.LayerNorm(2 * embed_dim),
            nn.Linear(2 * embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
        )
        # Set these from the training data. As buffers they are saved with the weights,
        # so predict_action returns real units wherever the model is loaded.
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))
        
    def forward(self, images, input_ids, attention_mask):
        # Encode image
        img_embeds = self.vision_encoder(images)
        img_embeds = F.normalize(img_embeds, dim=-1)
        
        # Encode text
        text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_embeds = self.text_projection(text_out.last_hidden_state[:, 0, :])  # CLS token
        text_embeds = F.normalize(text_embeds, dim=-1)
        
        return img_embeds, text_embeds

    def compute_loss(self, img_embeds, text_embeds):
        # Contrastive loss (CLIP-style)
        scale = self.logit_scale.exp().clamp(max=100)
        logits = scale * img_embeds @ text_embeds.T
        labels = torch.arange(len(logits), device=logits.device)
        loss_i = F.cross_entropy(logits, labels)
        loss_t = F.cross_entropy(logits.T, labels)
        return (loss_i + loss_t) / 2

    def _normalized_action(self, images, input_ids, attention_mask):
        embeds = self(images, input_ids, attention_mask)
        return self.action_head(torch.cat(embeds, dim=-1))

    def compute_action_loss(self, images, input_ids, attention_mask, actions):
        # Behavior cloning: match the demonstrated action. Normalizing makes every
        # dimension count equally; always predicting the mean scores about 1.0.
        target = (actions - self.action_mean) / self.action_std
        return F.mse_loss(self._normalized_action(images, input_ids, attention_mask), target)

    def predict_action(self, images, input_ids, attention_mask):
        """Action in the dataset's units. Call model.eval() first."""
        pred = self._normalized_action(images, input_ids, attention_mask)
        return pred * self.action_std + self.action_mean
