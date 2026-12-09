"""Self-supervised speech encoder + pooling + classifier head.

One class covers every legacy experiment and the Phase 1 variants:

  layer_agg     "last"          last transformer layer (legacy baseline)
                "concat_last4"  mean of each of the last 4 layers, concatenated
                                (legacy *_multilayer)
                "weighted"      learnable softmax-weighted sum of all layers
  pooling       "mean" | "attention" (learned attention over time frames)
  trainable_layers  0 = frozen encoder; N = fine-tune the top N transformer
                    layers; -1 = fine-tune the whole transformer stack
  extra_dim     size of extra per-clip features (ASR fusion), concatenated
                to the pooled embedding before the head

Frozen parts of the encoder are kept in eval mode even when model.train() is
called: no dropout, layerdrop or SpecAugment masking in layers that do not
learn. (The legacy scripts ran the frozen encoder in train mode.)
"""

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoFeatureExtractor, AutoModel

from config import attn_implementation


class AttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x):  # x: [B, T, D]
        weights = torch.softmax(self.score(x).squeeze(-1), dim=1)
        return torch.einsum("bt,btd->bd", weights, x)


def load_encoder(name=None, config=None, spec_augment=None):
    """Load a pretrained encoder by name, or build a random one from a config
    (used by the offline unit tests)."""
    overrides = {"layerdrop": 0.0, "output_hidden_states": True}
    overrides.update(spec_augment or {"mask_time_prob": 0.0, "mask_feature_prob": 0.0})
    if config is not None:
        for key, value in overrides.items():
            setattr(config, key, value)
        return AutoModel.from_config(config)
    try:
        return AutoModel.from_pretrained(
            name, attn_implementation=attn_implementation(), **overrides
        )
    except (ValueError, TypeError):
        # Some encoders (e.g. WavLM) implement their own attention only.
        return AutoModel.from_pretrained(name, **overrides)


def encoder_normalizes_input(name):
    """Whether the encoder was pretrained on per-utterance normalised audio."""
    try:
        return bool(AutoFeatureExtractor.from_pretrained(name).do_normalize)
    except Exception:
        return False


class SSLClassifier(nn.Module):
    def __init__(
        self,
        encoder_name=None,
        num_classes=6,
        layer_agg="last",
        pooling="mean",
        trainable_layers=0,
        extra_dim=0,
        head_hidden=256,
        dropout=0.3,
        normalize_input=None,
        spec_augment=None,
        encoder_config=None,
    ):
        super().__init__()
        if layer_agg not in {"last", "concat_last4", "weighted"}:
            raise ValueError(f"unknown layer_agg {layer_agg}")
        if pooling not in {"mean", "attention"}:
            raise ValueError(f"unknown pooling {pooling}")
        if layer_agg == "concat_last4" and pooling != "mean":
            raise ValueError("concat_last4 is defined with mean pooling only")

        self.encoder = load_encoder(encoder_name, encoder_config, spec_augment)
        if normalize_input is None:
            normalize_input = encoder_name is not None and encoder_normalizes_input(encoder_name)
        self.normalize_input = normalize_input
        self.layer_agg = layer_agg
        self.pooling_type = pooling

        hidden = self.encoder.config.hidden_size
        num_states = self.encoder.config.num_hidden_layers + 1  # + CNN/projection output

        if layer_agg == "weighted":
            self.layer_weights = nn.Parameter(torch.zeros(num_states))
        self.pool = AttentionPooling(hidden) if pooling == "attention" else None

        embed = hidden * 4 if layer_agg == "concat_last4" else hidden
        self.head = nn.Sequential(
            nn.Linear(embed + extra_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )
        self._set_trainable(trainable_layers)

    # ----------------------------------------------------------- freezing
    def _set_trainable(self, trainable_layers):
        for p in self.encoder.parameters():
            p.requires_grad = False
        layers = self.encoder.encoder.layers
        if trainable_layers < 0:
            trainable_layers = len(layers)
        self.trainable_layers = min(trainable_layers, len(layers))
        self.trainable_modules = list(layers[len(layers) - self.trainable_layers:])
        for module in self.trainable_modules:
            for p in module.parameters():
                p.requires_grad = True

    @property
    def encoder_frozen(self):
        return self.trainable_layers == 0

    def train(self, mode=True):
        super().train(mode)
        if mode:
            # The encoder object stays in train mode when any layer learns, so
            # HF applies SpecAugment masking (configured via spec_augment);
            # its frozen submodules are switched back to eval.
            if self.encoder_frozen:
                self.encoder.eval()
            else:
                trainable = {id(m) for m in self.trainable_modules}
                for module in self.encoder.modules():
                    if module is self.encoder or id(module) in trainable:
                        continue
                    if not any(p.requires_grad for p in module.parameters()):
                        module.eval()
                for module in self.trainable_modules:
                    module.train()
        return self

    # ----------------------------------------------------------- forward
    def embed(self, audio):
        if self.normalize_input:
            mean = audio.mean(dim=1, keepdim=True)
            std = audio.std(dim=1, keepdim=True)
            audio = (audio - mean) / (std + 1e-7)

        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.encoder_frozen):
            states = self.encoder(audio).hidden_states  # tuple of [B, T, D]

        if self.layer_agg == "last":
            x = states[-1]
        elif self.layer_agg == "concat_last4":
            return torch.cat([h.mean(dim=1) for h in states[-4:]], dim=1)
        else:
            weights = torch.softmax(self.layer_weights, dim=0)
            x = torch.einsum("l,lbtd->btd", weights, torch.stack(states))

        return self.pool(x) if self.pool is not None else x.mean(dim=1)

    def forward(self, audio, extra=None):
        z = self.embed(audio)
        if extra is not None and extra.numel() > 0:
            z = torch.cat([z, extra.to(z.dtype)], dim=1)
        return self.head(z)

    # ----------------------------------------------------------- params
    def encoder_layer_groups(self):
        """Trainable encoder layers, top layer first (for layer-wise LR decay)."""
        return list(reversed(self.trainable_modules))

    def head_parameters(self):
        params = list(self.head.parameters())
        if self.pool is not None:
            params += list(self.pool.parameters())
        if self.layer_agg == "weighted":
            params.append(self.layer_weights)
        return params

    def trainable_state_dict(self):
        """Only the learned weights; the frozen encoder is reloaded from the hub."""
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in names}


def encoder_revision(model):
    return getattr(model.encoder.config, "_commit_hash", None)


def tiny_encoder_config(model_type="hubert"):
    """A 2-layer random encoder config for fast offline tests."""
    return AutoConfig.for_model(
        model_type,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        conv_dim=(32, 32),
        conv_stride=(5, 4),
        conv_kernel=(10, 8),
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=4,
    )
