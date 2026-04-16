"""
Нарезка слов из сканов рукописных конспектов.

Подогнано под сканы 1755×1276 BMP (альбомная ориентация):
  - Автоматически определяет разворот тетради и делит на два листа
    (переплёт — вертикальная тёмная полоса ≥10px в центральной трети)
  - Удаляет синие линованные линии (если есть)
  - CLAHE для выравнивания контраста
  - EasyOCR читает страницу целиком; фразы с пробелами делятся на слова
    пропорционально числу символов

Использование:
    python scan_to_dataset.py --scans ./another_handwriting --out ./my_handwriting
    python scan_to_dataset.py --scans ./another_handwriting --out ./my_handwriting --min-conf 0.3
"""

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ALPHABET = set(
    " !\"#%'()*+,-./:;=?[]0123456789«»№"
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
)


# ──────────────────────────────────────────────────────────────────────────────
# Вспомогательные функции
# ──────────────────────────────────────────────────────────────────────────────

def natural_key(path: Path) -> list:
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", path.stem)]


def is_valid_label(text: str) -> bool:
    text = text.strip()
    if not text or len(text) < 2:
        return False
    return all(ch in ALPHABET for ch in text)


# ──────────────────────────────────────────────────────────────────────────────
# Детект разворота тетради
# ──────────────────────────────────────────────────────────────────────────────

def find_split_column(img_gray: np.ndarray) -> int:
    """
    Находит точку разделения двух страниц разворота тетради.

    Алгоритм:
    1. Ищет непрерывные тёмные вертикальные полосы (≥8px) в зоне 20–80%
       ширины — это тень переплёта.
    2. Если переплёт обнаружен — делим там (центр полосы).
    3. Иначе — делим посередине (w // 2). Для изображений без видимого
       переплёта (тетрадь прижата плотно) разбивка пополам всё равно
       помогает EasyOCR: он получает два узких столбца вместо одного
       широкого разворота.

    Всегда возвращает int (разделение всегда есть).
    """
    h, w = img_gray.shape
    cx0, cx1 = int(w * 0.20), int(w * 0.80)

    col_mean = img_gray[:, cx0:cx1].mean(axis=0)
    avg = float(col_mean.mean())

    # Порог: на 30 единиц темнее среднего по зоне
    dark_mask = col_mean < avg - 30

    # Находим непрерывные тёмные полосы
    strips: list[tuple[int, int]] = []   # (start_rel, width)
    in_strip = False
    start = 0
    for x, d in enumerate(dark_mask):
        if not in_strip and d:
            in_strip = True
            start = x
        elif in_strip and not d:
            strips.append((start, x - start))
            in_strip = False
    if in_strip:
        strips.append((start, len(dark_mask) - start))

    # Фильтруем: ширина ≥ 15px И полоса в центральных 25–75% ширины изображения
    # (настоящий переплёт — шире буквы, и всегда ближе к центру)
    center_min = int(w * 0.25) - cx0
    center_max = int(w * 0.75) - cx0
    wide = [
        (s, n) for s, n in strips
        if n >= 15 and (s + n // 2) >= center_min and (s + n // 2) <= center_max
    ]

    if wide:
        # Берём самую широкую полосу
        best_start, best_w = max(wide, key=lambda x: x[1])
        return best_start + best_w // 2 + cx0

    # Нет видимого переплёта — делим ровно пополам
    return w // 2


# ──────────────────────────────────────────────────────────────────────────────
# Предобработка страницы
# ──────────────────────────────────────────────────────────────────────────────

def remove_blue_ruling_lines(img_bgr: np.ndarray) -> np.ndarray:
    """
    Удаляет ТОЛЬКО синие линованные линии (если страница на синей разлиновке).
    Серые/карандашные линии не трогаем — слишком велик риск удалить текст.
    """
    b, g, r = cv2.split(img_bgr)

    # Синие пиксели: B значительно больше R и G, и B достаточно насыщен
    blue_mask = (
        (b.astype(np.int16) - r.astype(np.int16) > 25) &
        (b.astype(np.int16) - g.astype(np.int16) > 10) &
        (b > 120)
    ).astype(np.uint8)

    # Меньше 500 синих пикселей — нет синей разлиновки, ничего не делаем
    if blue_mask.sum() < 500:
        return img_bgr

    # Расширяем маску на 2px вертикально, чтобы закрыть всю линию
    blue_mask = cv2.dilate(blue_mask, np.ones((5, 1), np.uint8))
    result = img_bgr.copy()
    result[blue_mask.astype(bool)] = [255, 255, 255]
    return result


def preprocess_page(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Предобрабатывает страницу:
      1. Удаляет синие линованные линии
      2. CLAHE для равномерного контраста

    Возвращает (img_bgr_для_easyocr, img_gray_для_crop'ов).
    """
    clean = remove_blue_ruling_lines(img_bgr)
    gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    clean_for_ocr = cv2.cvtColor(gray_eq, cv2.COLOR_GRAY2BGR)
    return clean_for_ocr, gray


def pad_to_height(img: np.ndarray, target_h: int = 64) -> np.ndarray | None:
    """Масштабирует до высоты target_h с сохранением пропорций."""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return None
    ratio = target_h / h
    new_w = max(1, int(w * ratio))
    return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)


# ──────────────────────────────────────────────────────────────────────────────
# Работа с EasyOCR bbox
# ──────────────────────────────────────────────────────────────────────────────

def split_detection_into_words(bbox: list, text: str) -> list[tuple[list, str]]:
    """
    EasyOCR возвращает bbox для целой фразы.
    Если в фразе несколько слов — делим bbox горизонтально пропорционально
    числу символов каждого слова.
    """
    words = text.strip().split()
    if len(words) <= 1:
        return [(bbox, text.strip())]

    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    x1, x2 = int(min(xs)), int(max(xs))
    y1, y2 = int(min(ys)), int(max(ys))
    total_w = x2 - x1
    total_chars = sum(len(w) for w in words)

    result = []
    cur_x = x1
    for i, word in enumerate(words):
        word_x2 = x2 if i == len(words) - 1 else cur_x + int(total_w * len(word) / total_chars)
        word_bbox = [[cur_x, y1], [word_x2, y1], [word_x2, y2], [cur_x, y2]]
        result.append((word_bbox, word))
        cur_x = word_x2

    return result


def crop_word(img_gray: np.ndarray, bbox: list, padding: int = 6) -> np.ndarray | None:
    """Вырезает слово по bbox с небольшим отступом."""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    h, w = img_gray.shape

    x1 = max(0, int(min(xs)) - padding)
    x2 = min(w, int(max(xs)) + padding)
    y1 = max(0, int(min(ys)) - padding)
    y2 = min(h, int(max(ys)) + padding)

    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return img_gray[y1:y2, x1:x2]


# ──────────────────────────────────────────────────────────────────────────────
# Обработка одной страницы
# ──────────────────────────────────────────────────────────────────────────────

def process_page(
    reader,
    img_bgr: np.ndarray,
    img_gray_orig: np.ndarray,
    page_label: str,
    min_conf: float,
    images_dir: Path,
    labels_file,
    done: set,
    word_counter: list,
) -> tuple[int, int, int]:
    """
    Предобрабатывает и передаёт в EasyOCR, нарезает слова, сохраняет.
    Возвращает (saved, skipped_conf, skipped_alpha).
    """
    saved = skipped_conf = skipped_alpha = 0

    clean_bgr, _clean_gray = preprocess_page(img_bgr)

    print(f"    EasyOCR читает {page_label}…", flush=True)
    results = reader.readtext(clean_bgr)
    print(f"    Найдено детекций: {len(results)}")

    for bbox, text, conf in results:
        if conf < min_conf:
            skipped_conf += 1
            continue

        for word_bbox, word in split_detection_into_words(bbox, text):
            word = word.strip()
            if not is_valid_label(word):
                skipped_alpha += 1
                continue

            # Вырезаем из оригинального серого изображения (до CLAHE)
            crop = crop_word(img_gray_orig, word_bbox)
            if crop is None:
                skipped_alpha += 1
                continue

            resized = pad_to_height(crop)
            if resized is None:
                continue

            word_counter[0] += 1
            filename = f"scan_word_{word_counter[0]:05d}.png"
            if filename in done:
                continue

            cv2.imwrite(str(images_dir / filename), resized)
            labels_file.write(f"{filename}\t{word}\n")
            labels_file.flush()
            done.add(filename)
            saved += 1

    return saved, skipped_conf, skipped_alpha


# ──────────────────────────────────────────────────────────────────────────────
# main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Нарезка слов из сканов тетрадей")
    parser.add_argument("--scans", required=True, help="Папка со сканами (.bmp/.jpg/.png)")
    parser.add_argument("--out", required=True, help="Папка для датасета")
    parser.add_argument("--lang", default="ru", help="Язык(и) EasyOCR, например ru или ru,en")
    parser.add_argument("--min-conf", type=float, default=0.3,
                        help="Минимальная уверенность EasyOCR (0.0–1.0), по умолчанию 0.3")
    args = parser.parse_args()

    try:
        import easyocr
    except ImportError:
        print("EasyOCR не установлен. Запусти: pip install easyocr", file=sys.stderr)
        sys.exit(1)

    scans_dir = Path(args.scans)
    out_dir = Path(args.out)
    images_dir = out_dir / "images"
    labels_path = out_dir / "labels.txt"
    images_dir.mkdir(parents=True, exist_ok=True)

    done: set[str] = set()
    if labels_path.exists():
        with open(labels_path, encoding="utf-8") as f:
            for line in f:
                if "\t" in line:
                    done.add(line.split("\t")[0].strip())
        print(f"Уже в датасете: {len(done)} слов, новые будут добавлены.")

    scan_files = sorted(
        [p for p in scans_dir.iterdir()
         if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")],
        key=natural_key,
    )
    if not scan_files:
        print(f"Сканы не найдены в {scans_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Найдено сканов: {len(scan_files)}")
    print(f"Инициализация EasyOCR (языки: {args.lang})…")
    langs = [l.strip() for l in args.lang.split(",")]
    reader = easyocr.Reader(langs, gpu=False)

    word_counter = [len(done)]
    total_saved = total_skipped_conf = total_skipped_alpha = 0

    with open(labels_path, "a", encoding="utf-8") as labels_file:
        for scan_path in scan_files:
            print(f"\nОбрабатываю: {scan_path.name}")
            img_bgr = cv2.imread(str(scan_path))
            if img_bgr is None:
                print("  Не удалось открыть, пропускаю.")
                continue

            img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

            split_x = find_split_column(img_gray)

            print(f"  Делю на два листа (x≈{split_x})")
            pages = [
                (img_bgr[:, :split_x], img_gray[:, :split_x], "левый лист"),
                (img_bgr[:, split_x:], img_gray[:, split_x:], "правый лист"),
            ]

            for page_bgr, page_gray, label in pages:
                s, sc, sa = process_page(
                    reader=reader,
                    img_bgr=page_bgr,
                    img_gray_orig=page_gray,
                    page_label=label,
                    min_conf=args.min_conf,
                    images_dir=images_dir,
                    labels_file=labels_file,
                    done=done,
                    word_counter=word_counter,
                )
                total_saved += s
                total_skipped_conf += sc
                total_skipped_alpha += sa

            print(f"  Итого сохранено: {total_saved} слов")

    print(f"\n=== Готово ===")
    print(f"Сохранено слов:          {total_saved}")
    print(f"Пропущено (confidence):  {total_skipped_conf}")
    print(f"Пропущено (алфавит):     {total_skipped_alpha}")
    print(f"Датасет: {out_dir}")
    print(f"\nДля ручной проверки меток:")
    print(f"  python label_tool.py --photos {images_dir} --out {out_dir}")


if __name__ == "__main__":
    main()
