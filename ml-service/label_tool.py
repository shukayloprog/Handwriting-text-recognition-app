"""
Инструмент разметки рукописных слов.

КАК ПОЛЬЗОВАТЬСЯ:
1. Положи нарезанные изображения слов в папку (jpg/png)
2. Запусти скрипт:
       python label_tool.py --photos my-dataset --out my_handwriting
3. Для каждого слова:
       - Введи что там написано и нажми Enter
       - Пустая строка (просто Enter) — пропустить
       - 'q' — остановиться и сохранить прогресс
4. После завершения в папке --out появятся:
       images/    — копии изображений
       labels.txt — разметка для обучения

ПРОДОЛЖЕНИЕ: Если прервался, запусти снова — уже размеченные слова будут пропущены.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import cv2

# Алфавит модели — символы вне него будут отброшены при обучении
ALPHABET = set(
    " !\"#%'()*+,-./:;=?[]0123456789«»№"
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
)


def natural_key(path: Path) -> list:
    """Сортировка по числам в имени файла: word1 < word2 < word10."""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', path.stem)]


def validate_label(label: str) -> list[str]:
    """Возвращает список символов, которых нет в алфавите модели."""
    return [ch for ch in label if ch not in ALPHABET]


def main():
    parser = argparse.ArgumentParser(description="Инструмент разметки рукописных слов")
    parser.add_argument("--photos", required=True, help="Папка с изображениями слов")
    parser.add_argument("--out", required=True, help="Папка для сохранения датасета")
    args = parser.parse_args()

    photos_dir = Path(args.photos)
    out_dir = Path(args.out)
    images_dir = out_dir / "images"
    labels_path = out_dir / "labels.txt"

    images_dir.mkdir(parents=True, exist_ok=True)

    # Загружаем уже размеченные файлы
    done: set[str] = set()
    if labels_path.exists():
        with open(labels_path, encoding="utf-8") as f:
            for line in f:
                if "\t" in line:
                    done.add(line.split("\t")[0])
        print(f"Уже размечено: {len(done)} слов, продолжаем...")

    photo_files = sorted(
        (p for p in photos_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")),
        key=natural_key
    )

    if not photo_files:
        print(f"Изображения не найдены в {photos_dir}")
        sys.exit(1)

    # Фильтруем уже размеченные — считаем реальный остаток
    remaining = [p for p in photo_files if p.stem + ".png" not in done]
    total_remaining = len(remaining)

    print(f"Найдено изображений: {len(photo_files)}, осталось разметить: {total_remaining}")
    print("Управление: текст + Enter = принять, пустая строка = пропустить, q = выйти\n")

    labeled = 0
    skipped = 0

    with open(labels_path, "a", encoding="utf-8") as labels_file:
        for idx, photo_path in enumerate(remaining):
            filename = photo_path.stem + ".png"

            img = cv2.imread(str(photo_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"Не удалось открыть: {photo_path.name}")
                continue

            # Открываем изображение в системном просмотрщике
            subprocess.Popen(["xdg-open", str(photo_path)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            while True:
                try:
                    label = input(f"  [{idx+1}/{total_remaining}] {photo_path.name}: ").strip()
                except (EOFError, KeyboardInterrupt):
                    label = "q"

                if label.lower() == "q":
                    print("\nСохранено, выходим.")
                    print(f"Итого: размечено {labeled}, пропущено {skipped}")
                    return

                if not label:
                    skipped += 1
                    break

                # Проверяем символы на принадлежность алфавиту модели
                bad_chars = validate_label(label)
                if bad_chars:
                    print(f"  ⚠  Символы вне алфавита модели: {bad_chars!r} — введи заново или Enter чтобы пропустить")
                    continue

                cv2.imwrite(str(images_dir / filename), img)
                labels_file.write(f"{filename}\t{label}\n")
                labels_file.flush()
                labeled += 1
                break

    print(f"\nГотово! Размечено: {labeled}, пропущено: {skipped}")
    print(f"Датасет сохранён в: {out_dir}")


if __name__ == "__main__":
    main()
