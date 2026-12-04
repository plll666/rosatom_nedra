# Технологический стек

Предлагаемый стек для общего приложения. Конкретные версии и совместимость зависимостей пока не зафиксированы. Наличие технологии в таблице не означает, что соответствующая функция реализована.

| Часть | Технологии | Назначение |
|---|---|---|
| Ядро обработки | Python, OpenCV, NumPy, Pillow | Геометрия, маски, линии, сравнение штриховок |
| PDF | PyMuPDF | Извлечение растров, рендер и преобразования координат |
| OCR | RapidOCR + ONNX Runtime CPU | Готовое локальное распознавание текста без собственного обучения |
| API | FastAPI, Pydantic, Uvicorn | Загрузка файлов, запуск обработки, обмен результатами |
| Интерфейс | React, TypeScript, Vite | Общий интерфейс веб- и Windows-версии |
| 2D | Изображение и SVG-наложение | Скважины, границы и подписи в координатах исходного растра |
| 3D | Plotly.js, предварительный выбор | Отображение скважин, интервалов и воды из общего результата |
| XLSX | openpyxl | Экспорт по формату организаторов |
| Хранение | Локальные файлы и JSON | Исходники, результаты, исправления и экспорт |
| Веб-поставка | Docker | Сервер с Python, собранным интерфейсом и локальными моделями |
| Windows-поставка | pywebview, PyInstaller | Настольное окно с тем же интерфейсом и локальной обработкой |

Python 3.11 рассматривается как базовый вариант. Версии Python, OCR и ONNX Runtime зависят от подтверждённой совместимости на целевой Windows-системе. Версии библиотек фиксируются в зависимостях проекта, а не в этом документе.

## Свойства поставки

- Node.js используется при сборке интерфейса; пользователю готового приложения он не требуется.
- Windows-поставка содержит Python и его зависимости. Отдельные установки Python и Docker пользователю не требуются.
- Модели, словари, шрифты и ресурсы интерфейса доступны локально; runtime не зависит от CDN и загрузки пакетов.
- При EdgeChromium-рендерере pywebview требуется WebView2 Runtime. Полностью автономная поставка учитывает его наличие или включает автономный установщик.
- PyInstaller собирает Windows-приложение в Windows-среде. Linux-образ веб-приложения не является Windows-сборкой.
- Формат Windows-поставки — каталог onedir с EXE и ресурсами; упаковка в установщик возможна поверх него.

## Документация технологий

- [FastAPI](https://fastapi.tiangolo.com/), [статические файлы](https://fastapi.tiangolo.com/tutorial/static-files/).
- [Vite: production build](https://vite.dev/guide/build).
- [RapidOCR: локальные модели](https://github.com/RapidAI/RapidOCRDocs/blob/main/docs/install_usage/rapidocr/how_to_use_offline_model.en.md).
- [ONNX Runtime: Python API](https://onnxruntime.ai/docs/api/python/api_summary.html).
- [PyMuPDF: Page](https://pymupdf.readthedocs.io/en/latest/page.html).
- [pywebview: упаковка](https://pywebview.flowrl.com/guide/freezing).
- [PyInstaller](https://www.pyinstaller.org/en/latest/index.html).
- [Microsoft: распространение WebView2](https://learn.microsoft.com/en-us/microsoft-edge/webview2/concepts/distribution).
