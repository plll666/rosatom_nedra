"""ГеоРазрез — веб-приложение извлечения данных из геологических разрезов.

Кейс Росатома «Извлечение данных из геологических разрезов»
(Горно-рудный дивизион). Локальная работа без доступа в Интернет.
"""
from __future__ import annotations

import json
import logging
import math
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Event, Lock
from time import monotonic
from typing import Literal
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
from .evaluation.geometry import SheetDatum, check_geometry, summarize_geometry
from .evaluation.metrics import evaluate, lithology_rankings
from .geometry import (
    AutoTrace, HorizontalScale, HorizontalScaleInput, LithologySuggestion, PageGeometry, annotation_from_ocr,
    build_profile_reference, calibrate, merge_annotations,
)
from .export_xlsx import export_to_bytes, read_workbook
from .extraction_preview import ExtractionPreview, append_preview, clear_preview, finish_preview, load_preview
from .models import MAX_LAYERS_PER_WELL, Borehole, Drawing, LogEntry, ProcessResult, ProjectInfo, ProjectState, TableData
from .ore import ore_labels
from .pipeline import ExtractionCancelled, run_with_evidence
from .pdf_drawings import page_drawings
from .review import review_table
from . import store

app = FastAPI(title="ГеоРазрез", version="0.1.0")
PDF_LOCK = Lock()
TABLE_LOCK = Lock()
ANNOTATION_LOCK = Lock()
EXTRACTION_LOCK = Lock()
EXTRACTION_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix='section-ocr')
LOGGER = logging.getLogger(__name__)
SAMPLE_DIR = Path(__file__).with_name("sample")
SAMPLE_IMAGE = "Разрез_1.jpg"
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


def render_pdf_page(sheet: pymupdf.Page, preview: Path, area: tuple[float, float, float, float] | None = None) -> None:
    width, height = sheet.rect.width, sheet.rect.height
    clip = pymupdf.Rect(area[0] * width, area[1] * height, area[2] * width, area[3] * height) if area else sheet.rect
    scale = min(PDF_RASTER_DPI / 72, 5200 / max(clip.width, clip.height))
    sheet.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False).save(preview)


def render_pdf(source: Path, preview: Path, page: int) -> int:
    with PDF_LOCK, pymupdf.open(source) as doc:
        if doc.needs_pass or not 1 <= page <= doc.page_count:
            raise ValueError('Недоступная страница PDF')
        render_pdf_page(doc[page - 1], preview)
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
    drawings = [Drawing(source_page=1)]
    try:
        if is_pdf:
            with source.open("wb") as target:
                shutil.copyfileobj(file.file, target)
            with PDF_LOCK, pymupdf.open(source) as doc:
                if doc.needs_pass or not doc.page_count:
                    raise ValueError('Недоступный PDF')
                page_count = doc.page_count
                drawings = [drawing for sheet in doc for drawing in page_drawings(sheet)]
                render_pdf_page(doc[0], preview)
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
    project = ProjectState(
        id=project_id,
        file_name=original_name,
        image_url=f"/api/uploads/{stored_name}",
        page_count=page_count,
        pdf=is_pdf,
        drawings=drawings,
        drawing_tables={},
    )
    store.save_project(project)
    return project


@app.post("/api/sample", response_model=ProjectInfo)
def open_sample() -> ProjectInfo:
    project = ProjectState(id=store.new_id(), file_name=SAMPLE_IMAGE, image_url="/api/sample/image",
                           table=read_workbook(SAMPLE_DIR / "Разрез_1.xlsx"), demo=True,
                           drawings=[Drawing(source_page=1)], drawing_tables={})
    store.save_project(project)
    return project


@app.get("/api/sample/image")
def sample_image() -> FileResponse:
    return FileResponse(SAMPLE_DIR / SAMPLE_IMAGE, media_type="image/jpeg")


@app.get("/api/projects/{project_id}/pages/{page}")
def get_page(project_id: str, page: int) -> FileResponse:
    return FileResponse(page_image(load_project(project_id), page))


def pdf_preview(project: ProjectInfo, drawing: Drawing, preview_name: str) -> Path:
    if drawing.source_page == 1 and drawing.area is None:
        return store.upload_path(f'{project.id}.png')
    preview = store.upload_path(preview_name)
    with PDF_LOCK:
        if not preview.exists():
            temporary = preview.with_name(f'{store.new_id()}.png')
            try:
                with pymupdf.open(store.upload_path(f'{project.id}.pdf')) as doc:
                    render_pdf_page(doc[drawing.source_page - 1], temporary, drawing.area)
                temporary.replace(preview)
            finally:
                temporary.unlink(missing_ok=True)
    return preview


def check_source_page(project: ProjectInfo, page: int) -> None:
    if not project.pdf or not 1 <= page <= project.page_count:
        raise HTTPException(404, 'Страница PDF не найдена')


@app.get('/api/projects/{project_id}/source-pages/{page}')
def get_source_page(project_id: str, page: int) -> FileResponse:
    project = load_project(project_id)
    check_source_page(project, page)
    return FileResponse(pdf_preview(project, Drawing(source_page=page), f'{project.id}-page-{page}.png'))


@app.post('/api/projects/{project_id}/drawings', status_code=201, response_model=ProjectInfo)
def add_drawing(project_id: str, payload: Drawing) -> ProjectInfo:
    area = payload.area
    if area is None or not all(0 <= value <= 1 for value in area) or area[2] - area[0] < .01 or area[3] - area[1] < .01:
        raise HTTPException(422, 'Выберите прямоугольник внутри страницы шириной и высотой от 1%.')
    with TABLE_LOCK:
        project = load_project(project_id)
        check_source_page(project, payload.source_page)
        if payload not in project.drawings:
            if sum(drawing.source_page == payload.source_page for drawing in project.drawings) >= 64:
                raise HTTPException(422, 'Достигнут предел изображений на странице.')
            project.drawings.append(payload)
            store.save_project(project)
        return project_view(project, project.drawings.index(payload) + 1)


@app.get("/api/projects/{project_id}", response_model=ProjectInfo)
def get_project(project_id: str, page: int = 1) -> ProjectInfo:
    return project_view(load_project(project_id), page)


def load_project(project_id: str) -> ProjectState:
    project = store.load_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Проект не найден")
    return project


def check_drawing(project: ProjectInfo, page: int) -> None:
    if not 1 <= page <= len(project.drawings):
        raise HTTPException(404, 'Изображение не найдено')


def project_view(project: ProjectState, page: int) -> ProjectInfo:
    check_drawing(project, page)
    return project.model_copy(update={'table': project.table_for(page)})


def page_image(project: ProjectInfo, page: int) -> Path:
    check_drawing(project, page)
    if project.pdf:
        drawing = project.drawings[page - 1]
        preview_name = (f'{project.id}-drawing-{page}.png' if drawing.area is not None else
                        f'{project.id}-page-{drawing.source_page}.png')
        return pdf_preview(project, drawing, preview_name)
    if project.demo:
        return SAMPLE_DIR / SAMPLE_IMAGE
    return UPLOAD_DIR / Path(project.image_url).name


def project_annotation(project: ProjectInfo, page: int) -> Annotation | None:
    saved = store.load_annotation(project, page)
    if project.demo:
        automatic = Annotation.model_validate_json((SAMPLE_DIR / 'geometry-anchors.json').read_text(encoding='utf-8'))
        return merge_annotations(automatic, saved)
    evidence = store.annotations_path(project, page).with_name(f'ocr-{page}.json')
    if not evidence.is_file():
        return saved
    return merge_annotations(annotation_from_ocr(json.loads(evidence.read_text(encoding='utf-8')), page), saved)


@app.get('/api/projects/{project_id}/review')
def get_review(project_id: str, page: int = 1) -> dict:
    project = get_project(project_id, page)
    issues = review_table(project.table, project_annotation(project, page), project.ore_legend)
    path = store.annotations_path(project, page).with_name(f'ocr-{page}.json')
    legend = project.ore_legend
    if path.is_file():
        evidence = json.loads(path.read_text(encoding='utf-8'))
        legend = evidence.get('ore_legend') or legend
        proposals = evidence.get('ore_proposals', {})
        for index, row in enumerate(project.table.boreholes):
            for item in proposals.get(row.number, []):
                if item['filled']:
                    continue
                top, bottom = item['top'], item['bottom']
                reason = ('несколько интервалов одного порога' if item['field'] else
                          'порог по подписи и цвету не подтверждён')
                issues.append({'index': index, 'number': row.number, 'field': 'ore_proposal',
                               'message': f'Оруднение {top:g}–{bottom:g} м от устья: {reason}.'})
    return {'issues': issues, 'ore_legend': legend}


def sample_horizontal_scale(project: ProjectInfo, page: int, annotation: Annotation) -> HorizontalScale | None:
    if not project.demo or page != 1 or annotation.page != page:
        return None
    try:
        raster = page_image(project, page)
        manifest = json.loads((SAMPLE_DIR / 'manifest.json').read_text(encoding='utf-8'))
        matches = [sheet for group in manifest['directories'] for sheet in group['sheets']
                   if (SAMPLE_DIR / group['path'] / sheet['image']).resolve() == raster.resolve()
                   and sheet.get('page', 1) == page]
        if len(matches) != 1:
            return None
        datum = SheetDatum.model_validate(matches[0]['datum'])
        size = (datum.width, datum.height)
        if size != (annotation.width, annotation.height):
            return None
        with Image.open(raster) as image:
            if image.format != 'JPEG' or image.size != size or image.getexif().get(274, 1) != 1:
                return None
        # Масштаб вдоль разреза берём по печатной линейке.
        scale = datum.m_per_px
        if not (math.isfinite(scale) and scale > 0 and math.isfinite(scale * datum.width)):
            return None
        return HorizontalScale(start_x_px=datum.scale_start_x, end_x_px=datum.scale_end_x,
                               length_m=datum.scale_length_m, m_per_px=scale)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, Image.DecompressionBombError) as error:
        LOGGER.warning('Не удалось проверить линейку учебного разреза: %s', error)
        return None


def manual_scale_project(project_id: str, page: int) -> ProjectInfo:
    project = get_project(project_id, page)
    if project.demo:
        raise HTTPException(409, 'Масштаб учебного листа берётся из манифеста')
    return project


@app.get('/api/projects/{project_id}/horizontal-scale', response_model=HorizontalScale | None)
def get_horizontal_scale(project_id: str, page: int = 1) -> HorizontalScale | None:
    return store.load_horizontal_scale(manual_scale_project(project_id, page), page)


@app.put('/api/projects/{project_id}/horizontal-scale', response_model=HorizontalScale)
def save_horizontal_scale(project_id: str, payload: HorizontalScaleInput, page: int = 1) -> HorizontalScale:
    project = manual_scale_project(project_id, page)
    x1, x2, length = payload.start_x_px, payload.end_x_px, payload.length_m
    if not all(map(math.isfinite, (x1, x2))) or x1 == x2:
        raise HTTPException(422, 'Укажите две разные координаты X в пикселях листа')
    if not math.isfinite(length) or length <= 0:
        raise HTTPException(422, 'Укажите положительную длину отрезка в метрах')
    start, end = sorted((x1, x2))
    try:
        with Image.open(page_image(project, page)) as image:
            width = image.width
    except OSError as error:
        raise HTTPException(409, 'Не удалось прочитать изображение листа') from error
    if not 0 <= start < end < width:
        raise HTTPException(422, f'Координаты X должны быть от 0 до ширины листа ({width} px), правая граница исключена')
    scale = length / (end - start)
    if not (math.isfinite(scale * width) and scale > 0):
        raise HTTPException(422, 'Не удалось вычислить масштаб по этим значениям')
    result = HorizontalScale(source='manual', start_x_px=start, end_x_px=end, length_m=length, m_per_px=scale)
    store.write_json(store.horizontal_scale_path(project, page), result.model_dump_json(indent=2))
    return result


@app.delete('/api/projects/{project_id}/horizontal-scale')
def delete_horizontal_scale(project_id: str, page: int = 1) -> None:
    store.horizontal_scale_path(manual_scale_project(project_id, page), page).unlink(missing_ok=True)


@app.get('/api/projects/{project_id}/geometry', response_model=PageGeometry | None)
def get_geometry(project_id: str, page: int = 1) -> PageGeometry | None:
    project = get_project(project_id, page)
    annotation = project_annotation(project, page)
    if annotation is None:
        return None
    geometry = calibrate(annotation, project.table)
    if project.demo:
        scale = sample_horizontal_scale(project, page, annotation)
    else:
        scale = store.load_horizontal_scale(project, page)
        if scale and (scale.end_x_px >= annotation.width or not math.isfinite(scale.m_per_px * annotation.width)):
            scale = None
    geometry.profile_reference = build_profile_reference(annotation, project.table, geometry, scale)
    if not project.demo and not store.annotations_path(project, page).is_file():
        geometry.source = 'ocr'
    path = store.annotations_path(project, page).with_name(f'geometry-{page}.json')
    evidence_path = path.with_name(f'ocr-{page}.json')
    if evidence_path.is_file():
        evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
        if (evidence.get('width'), evidence.get('height')) == (annotation.width, annotation.height):
            traces = evidence.get('auto_traces')
            if traces is not None:
                geometry.auto_traces = [AutoTrace.model_validate(trace) for trace in traces]
        for row in project.table.boreholes:
            proposals = evidence.get('layer_proposals', {}).get(row.number, [])
            rankings = {(item.get('top_elevation'), item['elevation']): item
                        for item in proposals}
            upper = row.mouth_elevation
            suggestions = []
            for index, layer in enumerate(row.layers):
                proposal = rankings.get((upper, layer.bottom_elevation))
                if proposal and (proposal.get('lithology_candidates') or proposal.get('description')):
                    automatic = bool(layer.description) and layer.description == proposal.get('description')
                    if not layer.description or automatic:
                        suggestions.append(LithologySuggestion(index=index, automatically_filled=automatic,
                                           names=[item['name'] for item in proposal.get('lithology_candidates', [])]))
                upper = layer.bottom_elevation
            if suggestions:
                geometry.lithology_suggestions[row.number] = suggestions
    store.write_json(path, geometry.model_dump_json(indent=2))
    return geometry


@app.get('/api/projects/{project_id}/evaluation')
def get_evaluation(project_id: str, page: int = 1) -> dict:
    project = get_project(project_id, page)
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
    extractor = 'ocr-and-layer-proposals' if 'layer_proposals' in evidence else 'ocr-baseline'
    return {'page': page, 'extractor': extractor,
             'metrics': evaluate([(annotation.reference, prediction, lithology_rankings(evidence))]),
            'geometry': summarize_geometry(check_geometry(annotation.reference, proposal, reviewed))}


class LayerPlacement(TableLayerPoint):
    number: str = Field(min_length=1, max_length=64)
    index: int = Field(ge=0, lt=MAX_LAYERS_PER_WELL)


@app.put('/api/projects/{project_id}/layer-point')
def save_layer_point(project_id: str, payload: LayerPlacement, page: int = 1) -> dict:
    project = get_project(project_id, page)
    with Image.open(page_image(project, page)) as image:
        width, height = image.size
    if payload.x >= width or payload.y >= height:
        raise HTTPException(422, 'Точка выходит за границы чертежа')
    with TABLE_LOCK, ANNOTATION_LOCK:
        project = get_project(project_id, page)
        rows = [well for well in project.table.boreholes if well.number == payload.number]
        if (len(rows) != 1 or payload.index >= len(rows[0].layers)
                or rows[0].layers[payload.index].bottom_elevation != payload.elevation):
            raise HTTPException(409, 'Слой изменился. Обновите таблицу и укажите точку заново.')
        annotation = store.load_annotation(project, page) or Annotation(page=page, width=width, height=height)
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


LithologyLegend = Literal['appendix-10', 'appendix-23', 'appendix-66']


class ExtractionStatus(BaseModel):
    id: str
    page: int
    state: Literal['queued', 'running', 'done', 'cancelled', 'failed'] = 'queued'
    stage: str = 'queued'
    auto_lithology: bool
    lithology_legend: LithologyLegend | None = None
    logs: list[LogEntry] = Field(default_factory=list)
    error: str | None = None
    error_status: int | None = None
    completed_wells: int = 0


ACTIVE_EXTRACTIONS: dict[str, tuple[ExtractionStatus, Event]] = {}
EXTRACTION_RESULTS: dict[tuple[str, str], tuple[float, ExtractionStatus]] = {}


def expire_extraction_results() -> None:
    now = monotonic()
    for key, (expires, _) in list(EXTRACTION_RESULTS.items()):
        if expires <= now:
            del EXTRACTION_RESULTS[key]


def finish_extraction(project: ProjectInfo, status: ExtractionStatus) -> None:
    ACTIVE_EXTRACTIONS.pop(project.id, None)
    # Даём клиенту получить итог запроса прогресса после выхода рабочего процесса.
    expire_extraction_results()
    if len(EXTRACTION_RESULTS) >= 64:
        del EXTRACTION_RESULTS[next(iter(EXTRACTION_RESULTS))]
    EXTRACTION_RESULTS[project.id, status.id] = (monotonic() + 120, status)


def run_extraction(project: ProjectState, status: ExtractionStatus, cancelled: Event) -> ProcessResult | None:
    def update(stage: str) -> None:
        with EXTRACTION_LOCK:
            if cancelled.is_set():
                raise ExtractionCancelled
            status.state = 'running'
            status.stage = stage

    def well_ready(evidence: dict) -> None:
        with EXTRACTION_LOCK, TABLE_LOCK:
            if cancelled.is_set():
                raise ExtractionCancelled
            latest = load_project(project.id)
            current = latest.table_for(status.page)
            if current != project.table_for(status.page):
                raise HTTPException(409, 'Таблица изменилась во время распознавания. Ручные правки сохранены.')
            incoming = TableData.model_validate(evidence['table'])
            if any(well.number in {row.number for row in current.boreholes} for well in incoming.boreholes):
                raise HTTPException(409, 'Номер распознанной скважины уже есть в таблице. Существующие строки сохранены.')
            if len(current.boreholes) + status.completed_wells + len(incoming.boreholes) > 1000:
                raise HTTPException(422, 'Достигнут предел таблицы: 1000 скважин.')
            preview = append_preview(latest, status.page, status.id, evidence)
            status.completed_wells = len(preview.table.boreholes)

    try:
        update('raster')
        image = page_image(project, status.page)
        table, logs, evidence = run_with_evidence(image, auto_lithology=status.auto_lithology,
                                                  cancelled=cancelled, progress=update,
                                                  lithology_legend=status.lithology_legend,
                                                  well_ready=well_ready)
        with EXTRACTION_LOCK, TABLE_LOCK:
            if cancelled.is_set():
                raise ExtractionCancelled
            latest = load_project(project.id)
            current = latest.table_for(status.page)
            if current != project.table_for(status.page):
                raise HTTPException(409, 'Таблица изменилась во время распознавания. Ручные правки сохранены.')
            rows = current.boreholes + table.boreholes
            if len({well.number for well in rows}) != len(rows):
                raise HTTPException(409, 'На изображении есть номера скважин, уже внесённые в его таблицу. Существующие строки сохранены.')
            if len(rows) > 1000:
                raise HTTPException(422, 'Достигнут предел таблицы: 1000 скважин.')
            path = store.annotations_path(latest, status.page).with_name(f'ocr-{status.page}.json')
            payload = json.dumps(evidence, ensure_ascii=False, indent=2)
            previous = path.read_text(encoding='utf-8') if path.is_file() else None
            store.write_json(path, payload)
            result = TableData(boreholes=rows)
            latest.set_table(status.page, result)
            if table.boreholes:
                latest.extracted_pages.append(status.page)
            try:
                store.save_project(latest)
            except OSError:
                if previous is None:
                    path.unlink(missing_ok=True)
                else:
                    store.write_json(path, previous)
                raise
            status.state = 'done'
            status.stage = 'done'
            status.logs = logs
            status.completed_wells = len(table.boreholes)
            try:
                finish_preview(latest, status.page, status.id, 'done')
            except OSError:
                LOGGER.exception('Could not remove completed preview for extraction %s', status.id)
            finish_extraction(project, status)
        return ProcessResult(table=result, logs=logs)
    except Exception as error:
        with EXTRACTION_LOCK:
            if status.state == 'cancelled':
                return None
            if isinstance(error, ExtractionCancelled) or cancelled.is_set():
                status.state = 'cancelled'
            elif status.state != 'done':
                status.state = 'failed'
                status.error_status = error.status_code if isinstance(error, HTTPException) else 503
                status.error = str(error.detail) if isinstance(error, HTTPException) else (
                    'Не удалось обработать страницу. Заполните таблицу вручную или повторите попытку.')
                if not isinstance(error, HTTPException):
                    LOGGER.exception('Extraction %s failed', status.id)
            try:
                finish_preview(project, status.page, status.id, status.state)
            except OSError:
                LOGGER.exception('Could not update preview for extraction %s', status.id)
            finish_extraction(project, status)
        return None


def queue_extraction(project_id: str, page: int, auto_lithology: bool, lithology_legend: LithologyLegend | None):
    with EXTRACTION_LOCK, TABLE_LOCK:
        project = load_project(project_id)
        check_drawing(project, page)
        if project.demo or page in project.extracted_pages:
            raise HTTPException(409, 'Изображение уже распознано')
        if project_id in ACTIVE_EXTRACTIONS:
            raise HTTPException(409, 'Этот проект уже обрабатывается')
        if len(ACTIVE_EXTRACTIONS) >= 16:
            raise HTTPException(503, 'Очередь распознавания заполнена. Повторите попытку позже.')
        status = ExtractionStatus(id=store.new_id(), page=page, auto_lithology=auto_lithology,
                                  lithology_legend=lithology_legend)
        try:
            clear_preview(project, page)
        except OSError as error:
            raise HTTPException(503, 'Не удалось подготовить сохранение готовых скважин. Повторите попытку.') from error
        cancelled = Event()
        ACTIVE_EXTRACTIONS[project_id] = (status, cancelled)
        return status, EXTRACTION_WORKER.submit(run_extraction, project, status, cancelled)


def extraction_status(project: ProjectInfo, job_id: str) -> ExtractionStatus:
    if not re.fullmatch(r'[a-f0-9]{12}', job_id):
        raise HTTPException(404, 'Попытка распознавания не найдена')
    active = ACTIVE_EXTRACTIONS.get(project.id)
    if active and active[0].id == job_id:
        return active[0].model_copy(deep=True)
    expire_extraction_results()
    result = EXTRACTION_RESULTS.get((project.id, job_id))
    if result:
        return result[1].model_copy(deep=True)
    raise HTTPException(404, 'Попытка распознавания не найдена')


@app.post('/api/projects/{project_id}/extract', status_code=202, response_model=ExtractionStatus)
def extract_project(project_id: str, page: int = 1, auto_lithology: bool = True,
                    lithology_legend: LithologyLegend | None = None) -> ExtractionStatus:
    status, _ = queue_extraction(project_id, page, auto_lithology, lithology_legend)
    with EXTRACTION_LOCK:
        return status.model_copy(deep=True)


@app.get('/api/projects/{project_id}/extract/{job_id}', response_model=ExtractionStatus)
def get_extraction(project_id: str, job_id: str) -> ExtractionStatus:
    project = get_project(project_id)
    with EXTRACTION_LOCK:
        return extraction_status(project, job_id)


@app.get('/api/projects/{project_id}/active-extraction', response_model=ExtractionStatus | None)
def get_active_extraction(project_id: str, page: int = 1) -> ExtractionStatus | None:
    get_project(project_id, page)
    with EXTRACTION_LOCK:
        active = ACTIVE_EXTRACTIONS.get(project_id)
        return active[0].model_copy(deep=True) if active and active[0].page == page else None


@app.get('/api/projects/{project_id}/extraction-preview', response_model=ExtractionPreview | None)
def get_extraction_preview(project_id: str, page: int = 1) -> ExtractionPreview | None:
    with EXTRACTION_LOCK:
        project = get_project(project_id, page)
        if page in project.extracted_pages:
            return None
        preview = load_preview(project, page)
        active = ACTIVE_EXTRACTIONS.get(project_id)
        if preview is not None and active and active[0].page == page and active[0].id != preview.id:
            return None
        if preview is not None and preview.state == 'running' and (not active or active[0].id != preview.id):
            preview.state = 'interrupted'
        return preview


@app.delete('/api/projects/{project_id}/extract/{job_id}', response_model=ExtractionStatus)
def cancel_extraction(project_id: str, job_id: str) -> ExtractionStatus:
    project = get_project(project_id)
    with EXTRACTION_LOCK:
        status = extraction_status(project, job_id)
        active = ACTIVE_EXTRACTIONS.get(project_id)
        if active and active[0].id == job_id:
            active[1].set()
            active[0].stage = 'cancelling'
            if active[0].state == 'queued':
                active[0].state = 'cancelled'
                finish_extraction(project, active[0])
            return active[0].model_copy(deep=True)
        return status


@app.post('/api/projects/{project_id}/process', response_model=ProcessResult)
def process_project(project_id: str, page: int = 1, auto_lithology: bool = True,
                    lithology_legend: LithologyLegend | None = None) -> ProcessResult:
    status, future = queue_extraction(project_id, page, auto_lithology, lithology_legend)
    result = future.result()
    if result is None:
        raise HTTPException(status.error_status or 409, status.error or 'Распознавание отменено.')
    return result


class TableUpdate(BaseModel):
    table: TableData


@app.put("/api/projects/{project_id}/table", response_model=ProjectInfo)
def save_table(project_id: str, payload: TableUpdate, page: int = 1) -> ProjectInfo:
    """Сохранение отредактированной таблицы (правки оператора)."""
    with TABLE_LOCK:
        project = load_project(project_id)
        check_drawing(project, page)
        project.set_table(page, payload.table)
        store.save_project(project)
        return project_view(project, page)


class WellEdit(BaseModel):
    previous: Borehole | None
    well: Borehole | None
    layer_sources: list[int | None] | None = Field(default=None, max_length=MAX_LAYERS_PER_WELL)


@app.put('/api/projects/{project_id}/wells/{index}', response_model=ProjectInfo)
def edit_well(project_id: str, index: int, payload: WellEdit, page: int = 1) -> ProjectInfo:
    with TABLE_LOCK, ANNOTATION_LOCK:
        project = load_project(project_id)
        check_drawing(project, page)
        rows = project.table_for(page).boreholes.copy()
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
            for label, interval in zip(ore_labels(well.ore_legend or project.ore_legend), (well.uranium_001, well.uranium_below_001)):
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
        project.set_table(page, TableData(boreholes=rows))
        try:
            if (previous and well and sources is not None and previous.number == well.number
                    and sources != list(range(len(previous.layers)))):
                store.save_project_with_layer_remap(project, previous, well, sources, drawing=page,
                                                     annotation=project_annotation(project, page))
            else:
                store.save_project(project)
        except OSError as error:
            raise HTTPException(503, 'Не удалось записать изменения. Повторите сохранение.') from error
    return project_view(project, page)


@app.post("/api/projects/{project_id}/export")
def export_project(project_id: str, page: int = 1) -> StreamingResponse:
    """Экспорт в .XLSX по формату примера «Разрез_1.xlsx»."""
    project = get_project(project_id, page)
    if not project.table.boreholes:
        raise HTTPException(status_code=400, detail="Добавьте хотя бы одну скважину")

    buffer = export_to_bytes(project.table, ore_legend=project.ore_legend)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"Разрез_{project_id}_{page}_{stamp}.xlsx"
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
