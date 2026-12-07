"""Image quality score: cosine similarity of ResNet50 features between the
cropped photo of a print and the cropped photo of a reference ("standard") print.

Feature extraction methods (from quality_score.ipynb):
  resize : crop -> resize to 224x224 -> one feature vector (used in the campaigns)
  patch  : crop -> overlapping 224 px patches (zero-padded at edges) -> mean feature
  center : crop -> 224 px center patch only
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_crop(image_path: str | Path, crop, enhance: bool = False) -> np.ndarray:
    """Return the RGB crop [y:y+h, x:x+w]."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    x, y, w, h = (int(v) for v in crop)
    roi = image[y:y + h, x:x + w]
    if roi.size == 0 or roi.shape[0] < h or roi.shape[1] < w:
        raise ValueError(f"crop {crop} is outside image {image.shape[1]}x{image.shape[0]}: {image_path}")
    if enhance:
        roi = _enhance(roi)
    return cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)


def _enhance(bgr: np.ndarray) -> np.ndarray:
    bgr = cv2.fastNlMeansDenoisingColored(bgr, None, 10, 10, 7, 21)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    bgr = cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(bgr, -1, kernel)


def _patches(rgb: np.ndarray, method: str, size: int, stride: int) -> list[np.ndarray]:
    if method == "resize":
        return [cv2.resize(rgb, (size, size))]
    h, w = rgb.shape[:2]
    if method == "center":
        cy, cx = max(h // 2 - size // 2, 0), max(w // 2 - size // 2, 0)
        return [_pad(rgb[cy:cy + size, cx:cx + size], size)]
    out = []
    for i in range(0, h, stride):
        for j in range(0, w, stride):
            out.append(_pad(rgb[i:i + size, j:j + size], size))
    return out


def _pad(patch: np.ndarray, size: int) -> np.ndarray:
    ph, pw = size - patch.shape[0], size - patch.shape[1]
    if ph > 0 or pw > 0:
        patch = cv2.copyMakeBorder(patch, 0, max(ph, 0), 0, max(pw, 0), cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return patch


class _KerasResNet:
    def __init__(self):
        from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
        self._model = ResNet50(weights="imagenet", include_top=False, pooling="avg")
        self._pre = preprocess_input

    def __call__(self, batch_rgb: np.ndarray) -> np.ndarray:
        return self._model.predict(self._pre(batch_rgb.astype("float32")), verbose=0)


class _TorchResNet:
    def __init__(self):
        import torch
        from torchvision.models import ResNet50_Weights, resnet50
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = torch.nn.Identity()
        self._model = model.float().eval()
        self._torch = torch
        self._mean = np.array([0.485, 0.456, 0.406], dtype="float32")
        self._std = np.array([0.229, 0.224, 0.225], dtype="float32")

    def __call__(self, batch_rgb: np.ndarray) -> np.ndarray:
        x = (batch_rgb.astype("float32") / 255.0 - self._mean) / self._std
        x = self._torch.from_numpy(x).permute(0, 3, 1, 2).float()
        with self._torch.no_grad():
            return self._model(x).numpy()


class ImageScorer:
    def __init__(self, reference_image, crop, backend="keras", method="resize",
                 patch_size=224, patch_stride=112, enhance=False):
        self.crop = list(crop)
        self.method = method
        self.patch_size = int(patch_size)
        self.patch_stride = int(patch_stride)
        self.enhance = bool(enhance)
        self._net = _KerasResNet() if backend == "keras" else _TorchResNet()
        self.reference_image = str(reference_image)
        self._ref = self.features(self.reference_image)

    def features(self, image_path) -> np.ndarray:
        rgb = load_crop(image_path, self.crop, self.enhance)
        batch = np.stack(_patches(rgb, self.method, self.patch_size, self.patch_stride))
        return self._net(batch).mean(axis=0)

    def score(self, image_path) -> float:
        f = self.features(image_path)
        return float(np.dot(self._ref, f) / (np.linalg.norm(self._ref) * np.linalg.norm(f)))


def save_crop_preview(image_path, crop, out_path) -> Path:
    """Write the crop as a PNG so crop boxes can be checked by eye."""
    rgb = load_crop(image_path, crop)
    out_path = Path(out_path)
    cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return out_path
