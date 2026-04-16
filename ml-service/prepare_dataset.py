"""
Конвертирует датасет russian-cursive-handwriting в формат HWRDataset:
    data/
        images/   <- все PNG
        labels.txt  <- "Image 1.png\tРоссия"

Использование:
    python prepare_dataset.py --src /path/to/Train --dst /path/to/data
"""

import argparse
import shutil
from pathlib import Path


def convert(src: Path, dst: Path):
    images_dst = dst / "images"
    images_dst.mkdir(parents=True, exist_ok=True)

    labels_path = dst / "labels.txt"
    copied = 0
    skipped = 0

    with open(labels_path, "w", encoding="utf-8") as f:
        for csv_file in ["Train.csv", "Test.csv"]:
            csv_path = src / csv_file
            if not csv_path.exists():
                print(f"Не найден: {csv_path}, пропускаем")
                continue

            # Папка с изображениями рядом с CSV
            # Структура: Train/Train/Train/*.png или Train/Test/Test/*.png
            folder_name = csv_file.replace(".csv", "")
            images_src = src / folder_name / folder_name

            with open(csv_path, encoding="utf-8") as cf:
                next(cf)  # пропускаем заголовок
                for line in cf:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(",", 1)
                    if len(parts) != 2:
                        continue
                    filename, label = parts[0].strip(), parts[1].strip()
                    label = label.strip('"')

                    src_img = images_src / filename
                    if not src_img.exists():
                        skipped += 1
                        continue

                    dst_img = images_dst / filename
                    # Если файл с таким именем уже есть (из другого CSV) — переименовываем
                    if dst_img.exists():
                        stem = src_img.stem
                        suffix = src_img.suffix
                        dst_img = images_dst / f"{folder_name}_{stem}{suffix}"
                        filename = dst_img.name

                    shutil.copy2(src_img, dst_img)
                    f.write(f"{filename}\t{label}\n")
                    copied += 1

    print(f"Готово: {copied} изображений, {skipped} пропущено")
    print(f"Датасет сохранён в: {dst}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, required=True, help="Путь к папке Train (с CSV файлами)")
    parser.add_argument("--dst", type=str, required=True, help="Путь куда сохранить датасет")
    args = parser.parse_args()

    convert(Path(args.src), Path(args.dst))


if __name__ == "__main__":
    main()
