"""Хранилище проектов: файлы изображений и JSON-состояния в локальной папке."""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from .config import PROJECTS_DIR, UPLOAD_DIR
from .models import ProjectInfo, TableData
from .evaluation.annotation import Annotation


def _ensure_dirs() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def upload_path(name: str) -> Path:
    _ensure_dirs()
    return UPLOAD_DIR / name


def save_project(project: ProjectInfo) -> None:
    _ensure_dirs()
    path = PROJECTS_DIR / f"{project.id}.json"
    write_json(path, project.model_dump_json(indent=2))


def write_json(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(contents, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def annotations_path(project: ProjectInfo, page: int) -> Path:
    return PROJECTS_DIR / project.id / f"annotation-{page}.json"


def load_annotation(project: ProjectInfo, page: int) -> Annotation | None:
    path = annotations_path(project, page)
    return Annotation.model_validate_json(path.read_text(encoding='utf-8')) if path.exists() else None


def load_project(project_id: str) -> ProjectInfo | None:
    if not re.fullmatch(r"[a-f0-9]{12}", project_id):
        return None
    path = PROJECTS_DIR / f"{project_id}.json"
    if not path.exists():
        return None
    return ProjectInfo.model_validate_json(path.read_text(encoding="utf-8"))


def update_table(project_id: str, table: TableData) -> ProjectInfo | None:
    project = load_project(project_id)
    if project is None:
        return None
    project.table = table
    save_project(project)
    return project
