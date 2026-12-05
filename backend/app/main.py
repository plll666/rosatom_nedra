"""ГеоРазрез — веб-приложение извлечения данных из геологических разрезов.

Кейс Росатома «Извлечение данных из геологических разрезов»
(Горно-рудный дивизион). Локальная работа без доступа в Интернет.
"""
from __future__ import annotations

import re
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from threading import Lock
from urllib.parse import quote

import pymupdf
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import (
    ALLOWED_IMAGE_EXT,
    ALLOWED_PDF_EXT,
    PDF_RASTER_DPI,
    PROJECTS_DIR,
    STATIC_DIR,
    UPLOAD_DIR,
)
from .legend import LITHOLOGIES, SOURCES, SYMBOLS, UNRESOLVED_DEMO_NAMES
from .evaluation.annotation import AnnotatedWell, Annotation, TableLayerPoint
from .evaluation.geometry import check_geometry, summarize_geometry
from .evaluation.metrics import evaluate
from .geometry import PageGeometry, annotation_from_ocr, calibrate
from .export_xlsx import export_to_bytes, read_workbook
from .models import Borehole, ProcessResult, ProjectInfo, TableData
from .pipeline import run_with_evidence
from . import store

app = FastAPI(title="ГеоРазрез", version="0.1.0")
PDF_LOCK = Lock()
TABLE_LOCK = Lock()
ANNOTATION_LOCK = Lock()
SAMPLE_DIR = Path(__file__).with_name("sample")
MAX_UPLOAD = 320 * 1024 * 1024
IMAGE_FORMATS = {"PNG", "JPEG", "TIFF", "BMP"}

# Каталоги данных должны существовать до монтирования статики
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/lithologies")
def lithologies() -> dict:
    """Справочник легенд для ручного ввода."""
    return {"lithologies": LITHOLOGIES}


@app.get('/api/legend')
def legend() -> dict:
    return {'schema_version': 1, 'coordinate_size': 1400,
            'sources': {key: {**source, 'image_url': f'/api/legend/{key}.png'} for key, source in SOURCES.items()},
            'symbols': SYMBOLS, 'unresolved_demo_names': UNRESOLVED_DEMO_NAMES}


@app.get('/api/legend/{source}.png')
def legend_image(source: str) -> FileResponse:
    if source not in SOURCES:
        raise HTTPException(404, 'Легенда не найдена')
    return FileResponse(Path(__file__).with_name('legend_images') / f'{source}.png', media_type='image/png')


def render_pdf(source: Path, preview: Path, page: int) -> int:
    with PDF_LOCK, pymupdf.open(source) as doc:
        if doc.needs_pass or not 1 <= page <= doc.page_count:
            raise ValueError("Недоступная страница PDF")
        sheet = doc[page - 1]
        scale = min(PDF_RASTER_DPI / 72, 5200 / max(sheet.rect.width, sheet.rect.height))
        sheet.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).save(preview)
        return doc.page_count


@app.post("/api/projects", response_model=ProjectInfo)
def create_project(file: UploadFile = File(...)) -> ProjectInfo:
    """Загрузка изображения (или PDF) разреза — кнопка «Добавить изображение»."""
    original_name = file.filename or "разрез.png"
    suffix = "." + original_name.rsplit(".", 1)[-1].lower() if "." in original_name else ""

    is_image = suffix in ALLOWED_IMAGE_EXT
    is_pdf = suffix in ALLOWED_PDF_EXT
    if not is_image and not is_pdf:
        raise HTTPException(
            status_code=400,
            detail="Поддерживаются изображения PNG, JPG, TIFF, BMP и документы PDF",
        )

    if file.size is not None and file.size > MAX_UPLOAD:
        raise HTTPException(413, "Максимальный размер файла — 320 МБ")
    project_id = store.new_id()
    stored_name = f"{project_id}.{'png' if is_pdf else 'webp'}"
    preview = store.upload_path(stored_name)
    source = store.upload_path(f"{project_id}{suffix}")
    page_count = 1
    try:
        if is_pdf:
            with source.open("wb") as target:
                shutil.copyfileobj(file.file, target)
            page_count = render_pdf(source, preview, 1)
        else:
            with Image.open(file.file, formats=list(IMAGE_FORMATS)) as image:
                preview_image = ImageOps.exif_transpose(image)
                preview_image.thumbnail((6500, 6500))
                preview_image.convert("RGB").save(preview, lossless=True)
            file.file.seek(0)
            with source.open("wb") as target:
                shutil.copyfileobj(file.file, target)
    except (pymupdf.FileDataError, UnidentifiedImageError, Image.DecompressionBombError, ValueError, OSError) as error:
        preview.unlink(missing_ok=True)
        source.unlink(missing_ok=True)
        raise HTTPException(400, "Не удалось прочитать файл. Проверьте формат и целостность.") from error
    project = ProjectInfo(
        id=project_id,
        file_name=original_name,
        image_url=f"/api/uploads/{stored_name}",
        page_count=page_count,
    )
    store.save_project(project)
    return project


@app.post("/api/sample", response_model=ProjectInfo)
def open_sample() -> ProjectInfo:
    project = ProjectInfo(id=store.new_id(), file_name="Разрез_1.jpg", image_url="/api/sample/image",
                          table=read_workbook(SAMPLE_DIR / "Разрез_1.xlsx"), demo=True)
    store.save_project(project)
    return project


@app.get("/api/sample/image")
def sample_image() -> FileResponse:
    return FileResponse(SAMPLE_DIR / "Разрез_1.jpg", media_type="image/jpeg")


@app.get("/api/projects/{project_id}/pages/{page}")
def get_page(project_id: str, page: int) -> FileResponse:
    project = get_project(project_id)
    if not 2 <= page <= project.page_count:
        raise HTTPException(404, "Страница не найдена")
    preview = store.upload_path(f"{project.id}-page-{page}.png")
    # Сериализуем работу MuPDF и публикуем только полностью готовое изображение.
    temporary = preview.with_name(f"{store.new_id()}.png")
    if not preview.exists():
        try:
            render_pdf(store.upload_path(f"{project.id}.pdf"), temporary, page)
            temporary.replace(preview)
        finally:
            temporary.unlink(missing_ok=True)
    return FileResponse(preview, media_type="image/png")


@app.get("/api/projects/{project_id}", response_model=ProjectInfo)
def get_project(project_id: str) -> ProjectInfo:
    project = store.load_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Проект не найден")
    return project


def page_image(project: ProjectInfo, page: int) -> Path:
    if not 1 <= page <= project.page_count:
        raise HTTPException(404, "Страница не найдена")
    if page > 1:
        return Path(get_page(project.id, page).path)
    if project.demo:
        return SAMPLE_DIR / "Разрез_1.jpg"
    return UPLOAD_DIR / Path(project.image_url).name


@app.get("/api/projects/{project_id}/annotation", response_model=Annotation | None)
def get_annotation(project_id: str, page: int = 1) -> Annotation | None:
    project = get_project(project_id)
    if not 1 <= page <= project.page_count:
        raise HTTPException(404, "Страница не найдена")
    return project_annotation(project, page)


def project_annotation(project: ProjectInfo, page: int) -> Annotation | None:
    saved = store.load_annotation(project, page)
    if saved is not None:
        return saved
    if project.demo:
        return Annotation.model_validate_json((SAMPLE_DIR / 'geometry-anchors.json').read_text(encoding='utf-8'))
    evidence = store.annotations_path(project, page).with_name(f'ocr-{page}.json')
    if not evidence.is_file():
        return None
    return annotation_from_ocr(json.loads(evidence.read_text(encoding='utf-8')), page)


@app.get('/api/projects/{project_id}/geometry', response_model=PageGeometry | None)
def get_geometry(project_id: str, page: int = 1) -> PageGeometry | None:
    project = get_project(project_id)
    if not 1 <= page <= project.page_count:
        raise HTTPException(404, 'Страница не найдена')
    annotation = project_annotation(project, page)
    if annotation is None:
        return None
    geometry = calibrate(annotation, project.table)
    if not project.demo and not store.annotations_path(project, page).is_file():
        geometry.source = 'ocr'
    path = store.annotations_path(project, page).with_name(f'geometry-{page}.json')
    store.write_json(path, geometry.model_dump_json(indent=2))
    return geometry


@app.get('/api/projects/{project_id}/evaluation')
def get_evaluation(project_id: str, page: int = 1) -> dict:
    project = get_project(project_id)
    if not 1 <= page <= project.page_count:
        raise HTTPException(404, 'Страница не найдена')
    annotation = project_annotation(project, page)
    if annotation is None or annotation.reference is None:
        return {'page': page, 'metrics': None, 'reason': 'Нет сохранённого эталона страницы'}
    path = store.annotations_path(project, page).with_name(f'ocr-{page}.json')
    if not path.is_file():
        return {'page': page, 'metrics': None, 'reason': 'Нет сохранённого результата OCR страницы'}
    evidence = json.loads(path.read_text(encoding='utf-8'))
    prediction = TableData.model_validate(evidence['table'])
    proposal = annotation_from_ocr(evidence, page)
    if (annotation.width, annotation.height) != (evidence['width'], evidence['height']):
        raise HTTPException(409, 'Эталон и OCR относятся к разным версиям растра. Сверьте разметку страницы.')
    reviewed = store.load_annotation(project, page)
    return {'page': page, 'extractor': 'ocr-baseline', 'metrics': evaluate([(annotation.reference, prediction, {})]),
            'geometry': summarize_geometry(check_geometry(annotation.reference, proposal, reviewed))}


@app.put("/api/projects/{project_id}/annotation", response_model=Annotation)
def save_annotation(project_id: str, annotation: Annotation) -> Annotation:
    project = get_project(project_id)
    with Image.open(page_image(project, annotation.page)) as image:
        if image.size != (annotation.width, annotation.height):
            raise HTTPException(422, "Разметка не соответствует размеру изображения")
    with ANNOTATION_LOCK:
        # The general annotation editor never edits points linked to table rows.
        current = project_annotation(project, annotation.page)
        for well in current.wells if current else []:
            existing = next((item for item in annotation.wells if item.number == well.number), None)
            if existing is not None:
                existing.table_layers = well.table_layers
            elif well.table_layers:
                annotation.wells.append(AnnotatedWell(number=well.number, table_layers=well.table_layers))
        annotation = Annotation.model_validate(annotation.model_dump())
        store.write_json(store.annotations_path(project, annotation.page), annotation.model_dump_json(indent=2))
    return annotation


class LayerPlacement(TableLayerPoint):
    number: str = Field(min_length=1, max_length=64)
    index: int = Field(ge=0, lt=18)


@app.put('/api/projects/{project_id}/layer-point')
def save_layer_point(project_id: str, payload: LayerPlacement, page: int = 1) -> dict:
    project = get_project(project_id)
    with Image.open(page_image(project, page)) as image:
        width, height = image.size
    if payload.x >= width or payload.y >= height:
        raise HTTPException(422, 'Точка выходит за границы чертежа')
    with TABLE_LOCK, ANNOTATION_LOCK:
        project = get_project(project_id)
        rows = [well for well in project.table.boreholes if well.number == payload.number]
        if (len(rows) != 1 or payload.index >= len(rows[0].layers)
                or rows[0].layers[payload.index].bottom_elevation != payload.elevation):
            raise HTTPException(409, 'Слой изменился. Обновите таблицу и укажите точку заново.')
        annotation = project_annotation(project, page) or Annotation(page=page, width=width, height=height)
        if (annotation.width, annotation.height) != (width, height):
            raise HTTPException(409, 'Размер чертежа изменился. Откройте лист заново.')
        well = next((item for item in annotation.wells if item.number == payload.number), None)
        if well is None:
            if len(annotation.wells) >= 1000:
                raise HTTPException(422, 'Достигнут предел разметки: 1000 скважин на листе.')
            well = AnnotatedWell(number=payload.number)
            annotation.wells.append(well)
        well.table_layers[payload.index] = TableLayerPoint(x=payload.x, y=payload.y, elevation=payload.elevation)
        store.write_json(store.annotations_path(project, page), annotation.model_dump_json(indent=2))
    return {'saved': True}


@app.post("/api/projects/{project_id}/process", response_model=ProcessResult)
def process_project(project_id: str, page: int = 1) -> ProcessResult:
    """Запуск конвейера извлечения данных из загруженного разреза."""
    project = store.load_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Проект не найден")
    if project.demo or project.table.boreholes:
        raise HTTPException(409, "Таблица уже содержит данные")
    image = page_image(project, page)
    try:
        table, logs, evidence = run_with_evidence(image)
    except (subprocess.SubprocessError, ValueError) as error:
        raise HTTPException(503, "Модуль OCR не ответил. Заполните таблицу вручную или повторите попытку.") from error
    with TABLE_LOCK:
        project = get_project(project_id)
        if project.table.boreholes:
            raise HTTPException(409, "Таблица уже содержит данные")
        path = store.annotations_path(project, page).with_name(f'ocr-{page}.json')
        store.write_json(path, json.dumps(evidence, ensure_ascii=False, indent=2))
        project.table = table
        store.save_project(project)
    return ProcessResult(table=table, logs=logs)


class TableUpdate(BaseModel):
    table: TableData


@app.put("/api/projects/{project_id}/table", response_model=ProjectInfo)
def save_table(project_id: str, payload: TableUpdate) -> ProjectInfo:
    """Сохранение отредактированной таблицы (правки оператора)."""
    with TABLE_LOCK:
        project = store.update_table(project_id, payload.table)
    if project is None:
        raise HTTPException(status_code=404, detail="Проект не найден")
    return project


class WellEdit(BaseModel):
    previous: Borehole | None
    well: Borehole | None
    layer_sources: list[int | None] | None = Field(default=None, max_length=18)


@app.put('/api/projects/{project_id}/wells/{index}', response_model=ProjectInfo)
def edit_well(project_id: str, index: int, payload: WellEdit) -> ProjectInfo:
    with TABLE_LOCK, ANNOTATION_LOCK:
        project = get_project(project_id)
        rows = project.table.boreholes.copy()
        if payload.previous is None:
            if index != len(rows) or payload.well is None:
                raise HTTPException(409, 'Таблица изменилась. Обновите её перед добавлением скважины.')
            if len(rows) >= 1000:
                raise HTTPException(422, 'Достигнут предел таблицы: 1000 скважин.')
        elif not 0 <= index < len(rows) or rows[index] != payload.previous:
            raise HTTPException(409, 'Скважина уже изменена. Обновите таблицу перед повторной правкой.')
        well = payload.well
        if well is None:
            del rows[index]
        else:
            if well.mouth_elevation is None:
                raise HTTPException(422, 'Укажите абсолютную отметку устья.')
            if any(i != index and row.number == well.number for i, row in enumerate(rows)):
                raise HTTPException(422, f'Скважина № {well.number} уже есть в таблице.')
            for layer_index, layer in enumerate(well.layers, start=1):
                if layer.bottom_elevation is None or not layer.description.strip():
                    raise HTTPException(422, f'Слой {layer_index}: укажите отметку подошвы и описание породы.')
            for label, interval in (('≥ 0,01%', well.uranium_001), ('< 0,01%', well.uranium_below_001)):
                if interval.top is None and interval.bottom is None:
                    continue
                if interval.top is None or interval.bottom is None:
                    raise HTTPException(422, f'Интервал {label}: укажите обе границы.')
                if not 0 <= interval.top <= interval.bottom:
                    raise HTTPException(422, f'Интервал {label}: верхняя глубина должна быть неотрицательной и не больше нижней.')
            rows[index:index + 1] = [well]
        sources = payload.layer_sources
        previous = payload.previous
        if sources is not None:
            retained = [source for source in sources if source is not None]
            old_count = len(previous.layers) if previous else 0
            if (well is None or len(sources) != len(well.layers) or retained != sorted(set(retained))
                    or any(not 0 <= source < old_count for source in retained)):
                raise HTTPException(422, 'Список слоёв изменился. Проверьте порядок слоёв и сохраните заново.')
        project.table = TableData(boreholes=rows)
        try:
            if (previous and well and sources is not None and previous.number == well.number
                    and sources != list(range(len(previous.layers)))):
                store.save_project_with_layer_remap(project, previous, well, sources)
            else:
                store.save_project(project)
        except OSError as error:
            raise HTTPException(503, 'Не удалось записать изменения. Повторите сохранение.') from error
    return project


@app.post("/api/projects/{project_id}/export")
def export_project(project_id: str) -> StreamingResponse:
    """Экспорт в .XLSX по формату примера «Разрез_1.xlsx»."""
    project = store.load_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Проект не найден")
    if not project.table.boreholes:
        raise HTTPException(status_code=400, detail="Добавьте хотя бы одну скважину")

    buffer = export_to_bytes(project.table)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"Разрез_{project_id}_{stamp}.xlsx"
    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"},
    )


@app.get("/api/uploads/{filename}")
def uploaded_preview(filename: str) -> FileResponse:
    if not re.fullmatch(r"[a-f0-9]{12}\.(?:webp|png|jpe?g|bmp|tiff?)", filename):
        raise HTTPException(404, "Изображение не найдено")
    path = UPLOAD_DIR / filename
    if not path.is_file():
        raise HTTPException(404, "Изображение не найдено")
    formats = {".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff"}
    return FileResponse(path, media_type=formats[path.suffix])

if STATIC_DIR and (STATIC_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="app")
