"""
BERT setup for playing with and inspecting layers (mirrors models/resnet.py style).

Layer hierarchy (DistilBERT):
  embeddings     -> word + position embeddings
  encoder.layer[0..5] -> each Transformer block (attention + FFN)
  (no pooler in DistilBERT; use last_hidden_state[:, 0] for [CLS])
"""
import os
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

# Disable SDPA globally to avoid attention_mask shape issues
os.environ["PT_SDPA_USE_FLASH_ATTENTION"] = "0"
os.environ["PT_SDPA_USE_MATH_BACKEND"] = "0"

# Disable SDPA via PyTorch backend if available
try:
    # This disables the efficient SDPA kernels, forcing fallback to standard attention
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)  # Use math backend only
except AttributeError:
    pass  # Older PyTorch versions may not have these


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

        # Load backbone - try to disable SDPA if possible
        try:
            self.backbone = AutoModel.from_pretrained(
                pretrained_name, 
                config=config,
                attn_implementation="eager"  # Use standard attention, not SDPA
            )
        except TypeError:
            # If attn_implementation not supported, load normally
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
        
        # Force disable SDPA by patching attention layers if they exist
        # This is a workaround for transformers versions that use SDPA by default
        for layer in self.encoder_layers:
            if hasattr(layer, 'attention') and hasattr(layer.attention, '_attn_implementation'):
                try:
                    layer.attention._attn_implementation = "eager"
                except:
                    pass
        
        # Patch the eager_attention_forward to properly handle attention_mask shape
        self._patch_eager_attention_forward()

        hidden_size = getattr(config, "dim", getattr(config, "hidden_size", 768))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
    
    def _patch_eager_attention_forward(self):
        """Monkey-patch eager_attention_forward to properly handle attention_mask shape."""
        from transformers.models.distilbert.modeling_distilbert import eager_attention_forward
        import transformers.models.distilbert.modeling_distilbert as distilbert_module
        
        original_eager_forward = eager_attention_forward
        
        def patched_eager_attention_forward(
            module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kwargs
        ):
            if scaling is None:
                scaling = query.size(-1) ** -0.5
            
            # Compute attention weights
            attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
            
            # Handle attention_mask - expand if needed
            if attention_mask is not None:
                # If mask is 2D [batch, seq_len], expand to [batch, 1, 1, seq_len]
                if attention_mask.dim() == 2:
                    # Convert to float and expand dimensions
                    attention_mask = attention_mask.float()
                    # Invert: 1.0 (attend) -> 0.0, 0.0 (mask) -> -10000.0
                    attention_mask = (1.0 - attention_mask) * -10000.0
                    attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                # Now add to attention weights (broadcasting will work)
                attn_weights = attn_weights + attention_mask
            
            attn_weights = nn.functional.softmax(attn_weights, dim=-1)
            attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
            
            attn_output = torch.matmul(attn_weights, value)
            return attn_output, attn_weights
        
        # Replace the function in the module
        distilbert_module.eager_attention_forward = patched_eager_attention_forward

    def forward(self, input_ids, attention_mask=None):
        # You can step through here: embeddings -> encoder_layers[0..5] -> classifier
        # Handle attention_mask - ensure it matches input_ids shape and dtype
        if attention_mask is None:
            # Create attention mask from input_ids (1 where not padding)
            attention_mask = (input_ids != 0).long()
        else:
            # Ensure mask is on the same device
            if attention_mask.device != input_ids.device:
                attention_mask = attention_mask.to(input_ids.device)
            # Ensure mask matches input_ids shape
            if attention_mask.shape != input_ids.shape:
                # If shape mismatch, create from input_ids
                attention_mask = (input_ids != 0).long()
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
