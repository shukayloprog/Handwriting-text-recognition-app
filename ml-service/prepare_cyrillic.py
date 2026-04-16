"""
Конвертирует cyrillic-handwriting-dataset в формат HWRDataset:
    data/
        images/
        labels.txt

Использование:
    python prepare_cyrillic.py --src /path/to/cyrillic-dataset --dst /path/to/data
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

    with open(labels_path, "w", encoding="utf-8") as out:
        for tsv_name, folder_name in [("train.tsv", "train"), ("test.tsv", "test")]:
            tsv_path = src / tsv_name
            images_src = src / folder_name

            if not tsv_path.exists():
                continue

            with open(tsv_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split("\t", 1)
                    if len(parts) != 2:
                        continue
                    filename, label = parts
                    label = label.strip()

                    src_img = images_src / filename
                    if not src_img.exists():
                        skipped += 1
                        continue

                    dst_img = images_dst / f"{folder_name}_{filename}"
                    shutil.copy2(src_img, dst_img)
                    out.write(f"{dst_img.name}\t{label}\n")
                    copied += 1

    print(f"Готово: {copied} изображений, {skipped} пропущено")
    print(f"Датасет сохранён в: {dst}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Путь к cyrillic-dataset")
    parser.add_argument("--dst", required=True, help="Куда сохранить")
    args = parser.parse_args()

    convert(Path(args.src), Path(args.dst))


if __name__ == "__main__":
    main()
