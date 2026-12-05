"""Подготовить локальные изображения легенд из двух исходных PDF."""

import argparse
from pathlib import Path

import pymupdf

from ..legend import SOURCES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annex_10', type=Path)
    parser.add_argument('annex_66', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'legend_images')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for (key, source), path in zip(SOURCES.items(), (args.annex_10, args.annex_66)):
        with pymupdf.open(path) as document:
            page = document[source['page'] - 1]
            width, height = page.rect.width, page.rect.height
            if width != height or page.rect.x0 != 0 or page.rect.y0 != 0:
                raise ValueError(f'{key}: ожидалась исходная квадратная страница')
            clip = pymupdf.Rect(*(value * width / 1400 for value in source['crop']))
            # Два пикселя изображения на единицу системы координат каталога.
            scale = 2800 / width
            image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False)
            image.save(args.output / f'{key}.png')


if __name__ == '__main__':
    main()
