import os
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# Русский алфавит + цифры + знаки препинания
ALPHABET = " !\"#%'()*+,-./:;=?[]0123456789«»№абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"

# blank символ для CTC (индекс 0)
BLANK = 0
CHAR_TO_IDX = {ch: idx + 1 for idx, ch in enumerate(ALPHABET)}
IDX_TO_CHAR = {idx + 1: ch for idx, ch in enumerate(ALPHABET)}
NUM_CLASSES = len(ALPHABET) + 1  # +1 для blank


def encode(text: str) -> list[int]:
    return [CHAR_TO_IDX[ch] for ch in text if ch in CHAR_TO_IDX]


def decode(indices: list[int]) -> str:
    result = []
    prev = None
    for idx in indices:
        if idx != BLANK and idx != prev:
            result.append(IDX_TO_CHAR.get(idx, ""))
        prev = idx
    return "".join(result)


class HWRDataset(Dataset):
    """
    Датасет рукописных слов.
    Ожидаемая структура:
        data_dir/
            images/
                word_001.png
                word_002.png
                ...
            labels.txt   # формат: word_001.png\tпривет
    """

    def __init__(self, data_dir: str, img_height: int = 64, img_width: int = 256, augment: bool = False, max_label_len: int = 32):
        self.img_height = img_height
        self.img_width = img_width
        self.augment = augment
        self.samples: list[Tuple[str, str]] = []

        labels_path = Path(data_dir) / "labels.txt"
        images_dir = Path(data_dir) / "images"

        with open(labels_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue
                filename, label = parts
                encoded = encode(label)
                if not encoded or len(encoded) > max_label_len:
                    continue
                img_path = str(images_dir / filename)
                if os.path.exists(img_path):
                    self.samples.append((img_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Не удалось загрузить: {img_path}")

        img = self._preprocess(img)

        if self.augment:
            img = self._augment(img)

        # Нормализация [0, 1] -> [-1, 1]
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5

        tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0)  # [1, H, W]
        encoded = encode(label)

        return tensor, encoded, label

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        # Бинаризация
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Ресайз с сохранением пропорций
        h, w = img.shape
        ratio = self.img_height / h
        new_w = min(int(w * ratio), self.img_width)
        img = cv2.resize(img, (new_w, self.img_height), interpolation=cv2.INTER_AREA)

        # Паддинг до img_width
        if new_w < self.img_width:
            pad = np.full((self.img_height, self.img_width - new_w), 255, dtype=np.uint8)
            img = np.concatenate([img, pad], axis=1)

        return img

    def _augment(self, img: np.ndarray) -> np.ndarray:
        # Случайный поворот ±5 градусов
        if np.random.random() < 0.5:
            angle = np.random.uniform(-5, 5)
            h, w = img.shape
            M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderValue=255)

        # Случайный шум
        if np.random.random() < 0.3:
            noise = np.random.normal(0, 10, img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Случайное размытие
        if np.random.random() < 0.2:
            img = cv2.GaussianBlur(img, (3, 3), 0)

        return img


def collate_fn(batch):
    """Собирает батч с разными длинами меток для CTC."""
    images, encoded_labels, raw_labels = zip(*batch)

    images = torch.stack(images)                             # [B, 1, H, W]
    target_lengths = torch.tensor([len(e) for e in encoded_labels], dtype=torch.long)
    targets = torch.tensor([idx for e in encoded_labels for idx in e], dtype=torch.long)

    return images, targets, target_lengths, raw_labels
