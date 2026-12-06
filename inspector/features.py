"""Dense image features from a pretrained DINOv2 model.

A CAD render and a phone photo of the same bolt look very different in raw
pixels (colour, shading, texture, reflections).  DINOv2 is a self-supervised
vision transformer whose patch features describe *what* is in a patch (a hex
head, a flat painted plate, a hole) far more than *how it is rendered*.  That
makes it a good bridge between the CAD domain and the photo domain without
training anything ourselves.

Model: facebook/dinov2-small (22 M parameters, ~88 MB), runs on CPU.
"""
from __future__ import annotations

import cv2
import numpy as np

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class DinoFeatures:
    def __init__(self, model_name: str = "facebook/dinov2-small", input_size: int = 448):
        self.model_name = model_name
        self.input_size = input_size          # must be a multiple of the 14-px patch size
        self.grid = input_size // 14          # 32 x 32 patches
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModel
            torch.set_grad_enabled(False)
            self._model = AutoModel.from_pretrained(self.model_name).eval()
        return self._model

    def __call__(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """Return L2-normalised patch features, shape (N, grid, grid, C)."""
        import torch
        model = self._load()
        batch = []
        for crop in crops_bgr:
            x = cv2.resize(crop, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
            x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            batch.append(((x - _MEAN) / _STD).transpose(2, 0, 1))
        out = model(pixel_values=torch.from_numpy(np.stack(batch))).last_hidden_state[:, 1:]
        out = torch.nn.functional.normalize(out, dim=-1)
        return out.reshape(len(crops_bgr), self.grid, self.grid, -1).numpy()
