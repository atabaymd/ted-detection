"""
Heatmap Generation for XDL Explainability.

1. Extract feature maps from a convolutional layer
2. Average across channels → 2D heatmap
3. Normalize → resize → COLORMAP_JET → overlay
"""

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from typing import Optional, List, Tuple


class HeatmapGenerator:

    def __init__(self, alpha: float = 0.5, colormap: int = cv2.COLORMAP_JET):
        self.alpha = alpha
        self.colormap = colormap

    def generate(
        self, feature_maps: torch.Tensor, original_image: np.ndarray,
    ) -> np.ndarray:
        """Generate activation heatmap overlay on original image."""
        if feature_maps.dim() == 4:
            feature_maps = feature_maps.squeeze(0)

        heatmap = feature_maps.mean(dim=0).cpu().numpy()
        hm_max = np.max(heatmap)
        if hm_max > 0:
            heatmap = heatmap / hm_max
        heatmap = np.clip(heatmap, 0, 1)

        h, w = original_image.shape[:2]
        hm_resized = cv2.resize(heatmap, (w, h))
        hm_colored = cv2.applyColorMap((hm_resized * 255).astype(np.uint8), self.colormap)
        return cv2.addWeighted(original_image, self.alpha, hm_colored, 1 - self.alpha, 0)

    def generate_gradcam(
        self, model, left_eye, pseudo_right_eye, target_layer="layer4",
        original_image=None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Grad-CAM for more targeted explainability."""
        model.eval()
        gradients, activations = {}, {}

        def save_gradient(name):
            def hook(m, inp, out):
                activations[name] = out
                out.register_hook(lambda g: gradients.__setitem__(name, g))
            return hook

        target = None
        for name, module in model.feature_extractor.backbone.named_children():
            if name == target_layer:
                target = module
                break
        if target is None:
            target = list(model.feature_extractor.backbone.children())[-2]

        handle = target.register_forward_hook(save_gradient('t'))
        probs, logits = model(left_eye, pseudo_right_eye)

        if model.num_classes <= 2:
            target_score = logits.squeeze()
        else:
            target_score = logits[0, probs.argmax(dim=1)[0]]

        model.zero_grad()
        target_score.backward()
        handle.remove()

        grads = gradients['t']
        acts = activations['t']
        weights = grads.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = cam.squeeze().cpu().detach().numpy()
        cam_max = np.max(cam)
        if cam_max > 0:
            cam = cam / cam_max

        if original_image is not None:
            h, w = original_image.shape[:2]
            cam_r = cv2.resize(cam, (w, h))
            cam_c = cv2.applyColorMap((cam_r * 255).astype(np.uint8), self.colormap)
            overlay = cv2.addWeighted(original_image, self.alpha, cam_c, 1 - self.alpha, 0)
            return cam_r, overlay

        return cam, cam

    def generate_average_heatmap(self, heatmaps: List[np.ndarray]) -> np.ndarray:
        if not heatmaps:
            return np.zeros((60, 80), dtype=np.float32)
        target_h, target_w = heatmaps[0].shape[:2]
        resized = []
        for hm in heatmaps:
            if hm.shape[:2] != (target_h, target_w):
                hm = cv2.resize(hm, (target_w, target_h))
            if hm.ndim == 3:
                hm = cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY)
            resized.append(hm.astype(np.float32))
        avg = np.mean(resized, axis=0)
        mx = np.max(avg)
        return avg / mx if mx > 0 else avg
