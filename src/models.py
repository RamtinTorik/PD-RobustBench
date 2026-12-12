"""Model builders: four ImageNet-pretrained CNN backbones with a light,
uniformly-structured classification head.

Feature dims after global average pooling:
    resnet50 -> 2048, vgg16 -> 512, efficientnet_b0 -> 1280,
    mobilenet_v3_large -> 960

Training protocol (identical for every backbone):
    stage 1  head on cached frozen-backbone features (100 epochs, patience 15)
    stage 2  <=10 epochs of light fine-tuning of the last backbone block
             (backbone BN statistics stay frozen)
    threshold selected on a *subject-grouped* validation split.

The Grad-CAM target is the last convolutional stage of each backbone; the
spatial resolution of that map (7x7 at 224 px input) is the resolution at which
explanation stability is measured.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from config import MODELS

FEAT_DIMS = {"resnet50": 2048, "vgg16": 512, "efficientnet_b0": 1280,
             "mobilenet_v3_large": 960}

# Grad-CAM target module: (attribute name, index path into that attribute)
GRADCAM_LAYER = {
    "resnet50": ("backbone", 7),                  # layer4
    "vgg16": ("backbone", (0, 30)),               # pool after conv5_3
    "efficientnet_b0": ("backbone", (0, 8)),      # last MBConv stage
    "mobilenet_v3_large": ("backbone", (0, -1)),  # last conv stage (960 ch)
}

_WEIGHTS = {
    "resnet50": ("resnet50", "ResNet50_Weights", "IMAGENET1K_V2"),
    "vgg16": ("vgg16", "VGG16_Weights", "IMAGENET1K_V1"),
    "efficientnet_b0": ("efficientnet_b0", "EfficientNet_B0_Weights", "IMAGENET1K_V1"),
    "mobilenet_v3_large": ("mobilenet_v3_large", "MobileNet_V3_Large_Weights",
                           "IMAGENET1K_V2"),
}


def build_feature_extractor(name: str, pretrained: bool = True) -> tuple:
    """Return (backbone producing (B, feat_dim, 1, 1), feat_dim)."""
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}; choose from {MODELS}")
    ctor, enum_name, tag = _WEIGHTS[name]
    weights = getattr(getattr(models, enum_name), tag) if pretrained else None
    base = getattr(models, ctor)(weights=weights)
    if name == "resnet50":
        backbone = nn.Sequential(*list(base.children())[:-2], nn.AdaptiveAvgPool2d(1))
    elif name == "vgg16":
        backbone = nn.Sequential(base.features, nn.AdaptiveAvgPool2d(1))
    else:
        backbone = nn.Sequential(base.features, nn.AdaptiveAvgPool2d(1))
    for p in backbone.parameters():
        p.requires_grad_(False)
    return backbone, FEAT_DIMS[name]


def build_head(feat_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Dropout(0.3),
        nn.Linear(feat_dim, 64),
        nn.ReLU(inplace=True),
        nn.Linear(64, 1),
    )


class PDClassifier(nn.Module):
    """Frozen backbone + trainable head (the backbone stays in eval mode)."""

    def __init__(self, name: str, head_state: dict = None, pretrained: bool = True):
        super().__init__()
        self.name = name
        self.backbone, feat_dim = build_feature_extractor(name, pretrained=pretrained)
        self.backbone.eval()
        self.head = build_head(feat_dim)
        if head_state is not None:
            self.head.load_state_dict(head_state)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()   # frozen BN / dropout of the backbone
        return self

    def forward(self, x):
        return self.head(self.backbone(x).flatten(1))


def gradcam_target_module(model: PDClassifier) -> nn.Module:
    attr, rest = GRADCAM_LAYER[model.name]
    mod = getattr(model, attr)
    if isinstance(rest, int):
        return mod[rest]
    a, b = rest
    return mod[a][b]


def last_stage_module(model: PDClassifier) -> nn.Module:
    """The final backbone block that is unfrozen in stage 2."""
    if model.name == "resnet50":
        return model.backbone[7]
    if model.name == "vgg16":
        return model.backbone[0][24:]
    if model.name == "efficientnet_b0":
        return model.backbone[0][6:]
    if model.name == "mobilenet_v3_large":
        return model.backbone[0][-3:]
    raise ValueError(model.name)


def ckpt_name(dtype: str, model: str, seed: int = 42, fold: int | None = None,
              arm: str = "base") -> str:
    """Checkpoint file name, e.g. ``pdraw_spiral__resnet50__f2__s42.pt``."""
    parts = [dtype, model]
    if fold is not None:
        parts.append(f"f{fold}")
    parts.append(f"s{seed}")
    if arm != "base":
        parts.append(arm)
    return "__".join(parts) + ".pt"


def load_model(name: str, ckpt_path, device: str = "cpu") -> PDClassifier:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PDClassifier(name, head_state=state["head"])
    if state.get("last_stage"):
        last_stage_module(model).load_state_dict(state["last_stage"])
    model.to(device).eval()
    return model


def load_threshold(ckpt_path) -> float:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return float(state.get("threshold", 0.5))


def count_params(model: PDClassifier) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = (sum(p.numel() for p in last_stage_module(model).parameters())
                 + sum(p.numel() for p in model.head.parameters()))
    return {"params_total_m": round(total / 1e6, 1),
            "params_trainable_m": round(trainable / 1e6, 2)}
