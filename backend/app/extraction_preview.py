"""Persist completed automatic wells separately from the editable project table."""
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from . import store
from .evaluation.annotation import Annotation
from .geometry import LithologySuggestion, PageGeometry, annotation_from_ocr, build_profile_reference, calibrate
from .models import ProjectInfo, TableData


class ExtractionPreview(BaseModel):
    id: str
    page: int = Field(ge=1)
    state: Literal['running', 'cancelled', 'failed', 'interrupted'] = 'running'
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    table: TableData
    geometry: PageGeometry | None = None
    pending_fields: list[Literal['ore']] = Field(default_factory=lambda: ['ore'])


def preview_path(project: ProjectInfo, page: int) -> Path:
    return store.annotations_path(project, page).with_name(f'extraction-preview-{page}.json')


def load_preview(project: ProjectInfo, page: int) -> ExtractionPreview | None:
    try:
        contents = preview_path(project, page).read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    return ExtractionPreview.model_validate_json(contents)


def clear_preview(project: ProjectInfo, page: int) -> None:
    preview_path(project, page).unlink(missing_ok=True)


def append_preview(project: ProjectInfo, page: int, job_id: str, evidence: dict) -> ExtractionPreview:
    incoming = TableData.model_validate(evidence['table'])
    if len(incoming.boreholes) != 1:
        raise ValueError('A well-ready event must contain exactly one completed well.')
    annotation = annotation_from_ocr(evidence, page)
    geometry = calibrate(annotation, incoming) if annotation is not None else None
    if geometry is not None:
        geometry.source = 'ocr'
        for row in incoming.boreholes:
            geometry.lithology_suggestions[row.number] = [
                LithologySuggestion(index=index, names=[], automatically_filled=True)
                for index, layer in enumerate(row.layers) if layer.description.strip()
            ]
    preview = load_preview(project, page)
    if preview is None or preview.id != job_id:
        preview = ExtractionPreview(id=job_id, page=page, width=evidence['width'], height=evidence['height'],
                                    table=incoming, geometry=geometry)
    else:
        if (preview.width, preview.height) != (evidence['width'], evidence['height']):
            raise ValueError('The raster dimensions changed during recognition.')
        numbers = {well.number for well in preview.table.boreholes}
        if incoming.boreholes[0].number in numbers:
            raise ValueError('A completed well was published twice.')
        preview.table = TableData(boreholes=preview.table.boreholes + incoming.boreholes)
        if geometry is not None:
            if preview.geometry is None:
                preview.geometry = geometry
            else:
                preview.geometry.wells.extend(geometry.wells)
                preview.geometry.manual_layers.update(geometry.manual_layers)
                preview.geometry.lithology_suggestions.update(geometry.lithology_suggestions)
    if preview.geometry is not None:
        scale = store.load_horizontal_scale(project, page)
        if scale and (scale.end_x_px >= preview.width or not math.isfinite(scale.m_per_px * preview.width)):
            scale = None
        observed = Annotation.model_validate(dict(page=page, width=preview.width, height=preview.height,
            wells=[dict(number=well.number, mouth=well.mouth.model_dump()) for well in preview.geometry.wells]))
        preview.geometry.profile_reference = build_profile_reference(observed, preview.table, preview.geometry, scale)
    store.write_json(preview_path(project, page), preview.model_dump_json(indent=2))
    return preview


def finish_preview(project: ProjectInfo, page: int, job_id: str, state: str) -> None:
    preview = load_preview(project, page)
    if preview is None or preview.id != job_id:
        return
    if state == 'done':
        clear_preview(project, page)
    else:
        preview.state = state
        store.write_json(preview_path(project, page), preview.model_dump_json(indent=2))
