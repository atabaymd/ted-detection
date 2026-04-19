"""
TED Detection Network (TDN) — Extended for Severity Grading.

Supports:
  - Binary mode (2 classes): TED vs Healthy
  - Multi-class mode (3 classes): Healthy / Mild GO / Moderate-Severe GO

Architecture (Sui et al.):
  Two ResNet-50 backbones (shared weights) → Feature averaging → BN → MLP → Output
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Tuple, Optional


class FeatureExtractor(nn.Module):
    """ResNet-50 backbone, outputs 2048-d features."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        resnet = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT if pretrained else None
        )
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.feature_dim = 2048

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).flatten(start_dim=1)


class TEDClassifier(nn.Module):
    """MLP classifier for binary or multi-class output."""

    def __init__(self, input_dim: int = 2048, hidden_dims: list = None,
                 dropout_rate: float = 0.3, num_classes: int = 3):
        super().__init__()
        hidden_dims = hidden_dims or [512, 128]
        layers = [nn.BatchNorm1d(input_dim)]
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class TEDDetectionNetwork(nn.Module):
    """
    TED Detection + Severity Grading Network.

    Outputs:
      - Binary mode (num_classes=1): sigmoid probability
      - Multi-class mode (num_classes≥2): softmax over classes
    """

    FUSION_METHODS = ("average", "concatenate", "maxpool")

    def __init__(self, pretrained: bool = True, fusion_method: str = "average",
                 hidden_dims: list = None, dropout_rate: float = 0.3,
                 num_classes: int = 3, threshold: float = 0.50):
        super().__init__()
        assert fusion_method in self.FUSION_METHODS
        self.fusion_method = fusion_method
        self.threshold = threshold
        self.num_classes = num_classes

        self.feature_extractor = FeatureExtractor(pretrained=pretrained)
        feat_dim = self.feature_extractor.feature_dim
        classifier_dim = feat_dim * 2 if fusion_method == "concatenate" else feat_dim

        self.classifier = TEDClassifier(
            input_dim=classifier_dim,
            hidden_dims=hidden_dims or [512, 128],
            dropout_rate=dropout_rate,
            num_classes=num_classes,
        )
        self._activation_maps = {}
        self._hooks = []

    def forward(self, left_eye: torch.Tensor,
                pseudo_right_eye: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat_left = self.feature_extractor(left_eye)
        feat_right = self.feature_extractor(pseudo_right_eye)

        if self.fusion_method == "average":
            fused = (feat_left + feat_right) / 2
        elif self.fusion_method == "concatenate":
            fused = torch.cat([feat_left, feat_right], dim=1)
        elif self.fusion_method == "maxpool":
            fused = torch.max(feat_left, feat_right)

        logits = self.classifier(fused)

        if self.num_classes == 1:
            probs = torch.sigmoid(logits.squeeze(-1))
        else:
            probs = torch.softmax(logits, dim=-1)

        return probs, logits

    def predict(self, left_eye: torch.Tensor,
                pseudo_right_eye: torch.Tensor) -> dict:
        """Run inference with structured output."""
        self.eval()
        with torch.no_grad():
            probs, logits = self.forward(left_eye, pseudo_right_eye)

        if self.num_classes == 1:
            prob = probs.item()
            return {"probability": prob,
                    "label": "TED" if prob > self.threshold else "Healthy",
                    "probs": [1 - prob, prob]}

        probs_np = probs.cpu().numpy().flatten()
        pred_class = int(probs_np.argmax())

        if self.num_classes == 2:
            names = ["Healthy", "TED"]
        else:
            names = ["Healthy", "Mild GO", "Moderate-Severe GO"]

        return {
            "predicted_class": pred_class,
            "label": names[pred_class] if pred_class < len(names) else f"Class {pred_class}",
            "confidence": float(probs_np[pred_class]),
            "probs": {names[i]: float(probs_np[i])
                      for i in range(min(self.num_classes, len(names)))},
        }

    # ─── Heatmap hooks ───

    def register_heatmap_hooks(self, layer_name: str = "layer4"):
        self.remove_heatmap_hooks()
        target_layer = None
        for name, module in self.feature_extractor.backbone.named_children():
            if name == layer_name:
                target_layer = module
                break
        if target_layer is None:
            target_layer = list(self.feature_extractor.backbone.children())[-2]

        def hook_fn(module, input, output):
            self._activation_maps['features'] = output.detach()

        self._hooks.append(target_layer.register_forward_hook(hook_fn))

    def remove_heatmap_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._activation_maps.clear()

    def get_activation_maps(self) -> Optional[torch.Tensor]:
        return self._activation_maps.get('features', None)


def build_tdn(pretrained: bool = True, fusion_method: str = "average",
              hidden_dims: list = None, dropout_rate: float = 0.3,
              num_classes: int = 3, device: str = "auto") -> TEDDetectionNetwork:
    """Factory function with MPS/CUDA/CPU auto-detection."""
    from utils.device import get_device
    device = get_device(device)
    model = TEDDetectionNetwork(
        pretrained=pretrained, fusion_method=fusion_method,
        hidden_dims=hidden_dims, dropout_rate=dropout_rate,
        num_classes=num_classes,
    )
    return model.to(device)
