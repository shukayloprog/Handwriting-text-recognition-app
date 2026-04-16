"""
Скрипт инференса. Вызывается из C# как дочерний процесс:
    python predict.py <путь_к_изображению>
Выводит распознанный текст в stdout.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dataset import NUM_CLASSES, decode
from model import CRNN
from postprocess import correct_text

MODEL_PATH = Path(__file__).parent / "models" / "best_model.pth"

IMG_HEIGHT = 64
IMG_WIDTH = 256


def load_model(path: Path) -> CRNN:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = CRNN(
        num_classes=checkpoint.get("num_classes", NUM_CLASSES),
        img_height=checkpoint.get("img_height", IMG_HEIGHT),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def preprocess_word(img_gray: np.ndarray, img_height: int, img_width: int) -> torch.Tensor:
    _, img = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    h, w = img.shape
    ratio = img_height / h
    new_w = min(int(w * ratio), img_width)
    img = cv2.resize(img, (new_w, img_height), interpolation=cv2.INTER_AREA)

    if new_w < img_width:
        pad = np.full((img_height, img_width - new_w), 255, dtype=np.uint8)
        img = np.concatenate([img, pad], axis=1)

    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5

    return torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]


def segment_words_from_array(img: np.ndarray) -> list[list[np.ndarray]]:
    """Дилатация с адаптивным ядром + группировка контуров по Y-центру."""
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Проход 1: оцениваем размер букв по CC без дилатации
    contours_raw, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cc_sizes = [(cv2.boundingRect(c)[2], cv2.boundingRect(c)[3])
                for c in contours_raw if cv2.boundingRect(c)[2] > 3 and cv2.boundingRect(c)[3] > 3]
    if cc_sizes:
        cc_widths = sorted(w for w, h in cc_sizes)
        cc_heights = sorted(h for w, h in cc_sizes)
        median_w = cc_widths[len(cc_widths) // 2]
        median_h = cc_heights[len(cc_heights) // 2]
    else:
        median_w = 20
        median_h = 20

    # Ядро: 1.8× по ширине (соединяет буквы внутри слова с запасом),
    # 0.4× по высоте (не сливает строки)
    kw = max(20, int(median_w * 1.8))
    kh = max(3, int(median_h * 0.4))

    # Проход 2: дилатация адаптивным ядром
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    if not boxes:
        return []

    areas = [b[2] * b[3] for b in boxes]
    avg_area = sum(areas) / len(areas)

    # Фильтр шума: минимальная ширина = 1.5 буквы (убирает запятые, точки, одиночные штрихи)
    min_w = max(10, int(median_w * 1.5))
    min_h = max(8, int(median_h * 0.5))
    boxes = [b for b in boxes if b[2] * b[3] >= avg_area * 0.1 and b[2] >= min_w and b[3] >= min_h]
    if not boxes:
        return []

    # Группируем в строки по Y-центру бокса
    avg_h = sum(b[3] for b in boxes) / len(boxes)
    row_threshold = avg_h * 0.5

    boxes = sorted(boxes, key=lambda b: b[1] + b[3] / 2)
    rows: list[list] = []
    for box in boxes:
        cy = box[1] + box[3] / 2
        placed = False
        for row in rows:
            row_cy = sum(b[1] + b[3] / 2 for b in row) / len(row)
            if abs(cy - row_cy) < row_threshold:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    result: list[list[np.ndarray]] = []
    for row in rows:
        word_images = []
        for (x, y, w, h) in sorted(row, key=lambda b: b[0]):
            pad = 4
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(img.shape[1], x + w + pad)
            y2 = min(img.shape[0], y + h + pad)
            word_images.append(img[y1:y2, x1:x2])
        if word_images:
            result.append(word_images)
    return result


def segment_words(image_path: str) -> list[list[np.ndarray]]:
    """Разбивает изображение на строки, каждая строка — список слов."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Не удалось открыть файл: {image_path}")
    return segment_words_from_array(img)


@torch.no_grad()
def recognize(model: CRNN, word_img: np.ndarray) -> tuple[str, float]:
    """Возвращает (текст, уверенность), где уверенность — среднее max-вероятностей по шагам."""
    tensor = preprocess_word(word_img, IMG_HEIGHT, IMG_WIDTH)
    output = model(tensor)                              # [T, 1, num_classes]
    log_probs = F.log_softmax(output, dim=2)
    probs = log_probs.squeeze(1).exp()                  # [T, num_classes], вероятности
    max_probs = probs.max(dim=1).values                 # [T]
    confidence = float(max_probs.mean().item())
    indices = probs.argmax(dim=1).tolist()
    return decode(indices), confidence


def main():
    if len(sys.argv) < 2:
        print("Использование: python predict.py <путь_к_изображению>", file=sys.stderr)
        sys.exit(1)

    image_path = sys.argv[1]

    if not Path(image_path).exists():
        print(f"Файл не найден: {image_path}", file=sys.stderr)
        sys.exit(1)

    if not MODEL_PATH.exists():
        print(f"Модель не найдена: {MODEL_PATH}", file=sys.stderr)
        sys.exit(1)

    model = load_model(MODEL_PATH)
    lines = segment_words(image_path)

    if not lines:
        print("", end="")
        sys.exit(0)

    line_texts = []
    for line_words in lines:
        word_confidences = [recognize(model, w) for w in line_words]
        word_confidences = [(w, c) for w, c in word_confidences if w.strip()]
        if word_confidences:
            line_texts.append(correct_text(word_confidences))

    result = "\n".join(line_texts)
    print(result, end="")  # end="" чтобы C# читал без лишнего \n


if __name__ == "__main__":
    main()
