"""Forward-pass and freezing tests on a tiny random encoder (offline, CPU)."""

import pytest
import torch

from stutter.augment import Augmenter
from stutter.common import DEFAULTS, build_model, deep_merge
from stutter.data import CLIP_SAMPLES, fit_to_length
from stutter.models import SSLClassifier, tiny_encoder_config
from stutter.train import build_optimizer


def make(model_type="hubert", **kw):
    torch.manual_seed(0)
    return SSLClassifier(encoder_config=tiny_encoder_config(model_type), normalize_input=True, **kw)


@pytest.mark.parametrize("model_type", ["hubert", "wav2vec2", "wavlm"])
@pytest.mark.parametrize("layer_agg,pooling", [("last", "mean"), ("weighted", "attention"),
                                               ("concat_last4", "mean")])
def test_forward_on_dummy_clip(model_type, layer_agg, pooling):
    if layer_agg == "concat_last4":  # tiny encoder has 2 layers + input = 3 states
        pytest.skip("needs >= 4 hidden states")
    model = make(model_type, layer_agg=layer_agg, pooling=pooling).eval()
    logits = model(torch.randn(2, CLIP_SAMPLES))
    assert logits.shape == (2, 6)
    assert torch.isfinite(logits).all()


def test_fusion_features_are_used():
    model = make(extra_dim=9).eval()
    audio = torch.randn(1, CLIP_SAMPLES)
    a = model(audio, torch.zeros(1, 9))
    b = model(audio, torch.ones(1, 9))
    assert a.shape == (1, 6) and not torch.allclose(a, b)


def test_frozen_encoder_stays_in_eval_mode_and_is_deterministic():
    model = make(trainable_layers=0).train()
    assert not any(m.training for m in model.encoder.modules())
    assert model.head.training
    assert not any(p.requires_grad for p in model.encoder.parameters())
    x = torch.randn(2, CLIP_SAMPLES)
    torch.manual_seed(1)
    e1 = model.embed(x)
    torch.manual_seed(2)
    e2 = model.embed(x)
    assert torch.equal(e1, e2)  # no dropout / masking inside the frozen encoder


def test_top_n_unfreezing_trains_only_top_layers():
    model = make(trainable_layers=1, layer_agg="weighted", pooling="attention").train()
    layers = model.encoder.encoder.layers
    assert all(p.requires_grad for p in layers[-1].parameters())
    assert not any(p.requires_grad for p in layers[0].parameters())
    assert not any(p.requires_grad for p in model.encoder.feature_extractor.parameters())
    assert layers[-1].training and not layers[0].training
    assert not model.encoder.feature_extractor.training

    logits = model(torch.randn(2, CLIP_SAMPLES))
    logits.sum().backward()
    assert layers[-1].attention.k_proj.weight.grad is not None
    assert model.layer_weights.grad is not None
    # trainable_state_dict holds exactly the learned tensors
    learned = {n for n, p in model.named_parameters() if p.requires_grad}
    assert set(model.trainable_state_dict()) == learned


def test_layerwise_lr_decay():
    model = make(trainable_layers=2)
    t = deep_merge(DEFAULTS["train"], {"head_lr": 1e-3, "encoder_lr": 1e-4, "layer_decay": 0.5})
    opt = build_optimizer(model, t)
    lrs = sorted({g["lr"] for g in opt.param_groups}, reverse=True)
    assert lrs == pytest.approx([1e-3, 1e-4, 5e-5])


def test_build_model_from_config_dict():
    cfg = deep_merge(DEFAULTS, {"model": {"layer_agg": "weighted", "pooling": "attention",
                                          "trainable_layers": 1}})
    model = build_model(cfg, encoder_config=tiny_encoder_config())
    assert model(torch.randn(1, CLIP_SAMPLES)).shape == (1, 6)


def test_augmenter_output_can_be_fit_back_to_clip_length():
    aug = Augmenter(p_noise=1, p_speed=1, p_pitch=1, seed=0)
    for _ in range(5):
        out = fit_to_length(aug(torch.randn(CLIP_SAMPLES) * 0.1))
        assert out.shape == (CLIP_SAMPLES,) and torch.isfinite(out).all()


def test_spec_augment_masks_only_in_train_mode():
    cfg = tiny_encoder_config()
    for key in ("attention_dropout", "hidden_dropout", "activation_dropout",
                "feat_proj_dropout", "final_dropout", "layerdrop"):
        setattr(cfg, key, 0.0)  # leave masking as the only source of randomness
    x = torch.randn(2, 48000)
    for prob, should_differ in ((0.0, False), (0.5, True)):
        torch.manual_seed(0)
        m = SSLClassifier(encoder_config=cfg, trainable_layers=1, dropout=0.0,
                          spec_augment={"mask_time_prob": prob, "mask_feature_prob": 0.0})
        m.train()
        assert (not torch.allclose(m.embed(x), m.embed(x))) == should_differ
        m.eval()
        assert torch.allclose(m.embed(x), m.embed(x))
