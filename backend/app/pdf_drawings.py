"""Locate separately placed illustrations in a PDF page."""

import pymupdf

from .models import Drawing


def page_drawings(sheet: pymupdf.Page) -> list[Drawing]:
    page = sheet.number + 1
    full_page = [Drawing(source_page=page)]
    bounds = sheet.rect
    images = set()
    for image in sheet.get_image_info():
        rect = (pymupdf.Rect(image['bbox']) * sheet.rotation_matrix) & bounds
        if (rect.width >= .12 * bounds.width and rect.height >= .12 * bounds.height
                and rect.get_area() >= .035 * bounds.get_area()):
            images.add(tuple(round(value, 4) for value in rect))
    if not 2 <= len(images) <= 32:
        return full_page

    rects = sorted(map(pymupdf.Rect, images), key=lambda rect: (rect.y0, rect.x0))
    # Touching tiles and overlays cannot reliably be treated as separate drawings.
    for index, first in enumerate(rects):
        for second in rects[index + 1:]:
            gap_x = max(first.x0 - second.x1, second.x0 - first.x1)
            gap_y = max(first.y0 - second.y1, second.y0 - first.y1)
            if gap_x < .005 * bounds.width and gap_y < .005 * bounds.height:
                return full_page

    return [Drawing(source_page=page, area=(rect.x0 / bounds.width, rect.y0 / bounds.height,
                                          rect.x1 / bounds.width, rect.y1 / bounds.height)) for rect in rects]
