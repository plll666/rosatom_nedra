"""Конфигурация приложения: пути и режим конвейера обработки."""
from __future__ import annotations

import os
from pathlib import Path

# Каталог собранного фронтенда (в Docker — /srv/static)
STATIC_DIR = Path(os.environ.get("STATIC_DIR", Path(__file__).resolve().parents[2] / "frontend" / "dist"))

# Каталог данных: загруженные изображения, проекты, экспорт
DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[2] / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
PROJECTS_DIR = DATA_DIR / "projects"

# Разрешённые расширения загружаемых файлов
ALLOWED_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
ALLOWED_PDF_EXT = {".pdf"}

# DPI растеризации первой страницы PDF
PDF_RASTER_DPI = 150
