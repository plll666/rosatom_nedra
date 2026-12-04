"""Поиск числовых подписей скважин. OCR запускается в отдельном процессе."""

import subprocess
import sys
import json
from datetime import datetime
from pathlib import Path
from threading import Lock

from .models import LogEntry, TableData

OCR_LOCK = Lock()


def run_pipeline(image: Path) -> tuple[TableData, list[LogEntry]]:
    table, logs, _ = run_with_evidence(image)
    return table, logs


def run_with_evidence(image: Path) -> tuple[TableData, list[LogEntry], dict]:
    with OCR_LOCK:
        result = subprocess.run(
            [sys.executable, "-m", f"{__package__}.ocr_worker", str(image), '--evidence'],
            capture_output=True, encoding="utf-8", errors="replace", timeout=180,
        )
    result.check_returncode()
    evidence = json.loads(result.stdout)
    table = TableData.model_validate(evidence['table'])
    text = (f"Найдено подписей скважин: {len(table.boreholes)}. Сверьте значения с разрезом."
            if table.boreholes else "Не удалось связать подписи скважин с чертежом. Добавьте данные вручную.")
    return table, [LogEntry(time=datetime.now().strftime("%H:%M:%S"), text=text)], evidence
