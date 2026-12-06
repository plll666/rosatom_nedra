import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from backend.app import main, store
from backend.app.auto_contours import detect_auto_traces
from backend.app.evaluation.annotation import Anchor, AnnotatedWell, Annotation, TableLayerPoint
from backend.app.models import Borehole, Layer, ProjectInfo, TableData


def axes():
    return [AnnotatedWell(number=number, mouth=Anchor(x=x, y=50), bottom=Anchor(x=x, y=540, text='100'))
            for number, x in [('A', 80), ('B', 720)]]


def lens(image, center, fill=(211, 205, 178), size=(100, 19), stop=360):
    cv2.ellipse(image, center, size, 4, 0, 360, fill, -1)
    cv2.ellipse(image, center, size, 4, 0, stop, (70, 52, 45), 2)


class AutomaticContourTest(unittest.TestCase):
    def test_extracts_supported_roof_and_base_in_original_pixels(self):
        image = np.full((600, 900, 3), 255, dtype=np.uint8)
        lens(image, (351, 260), fill=(204, 204, 204))
        trace, = detect_auto_traces(image, axes())
        self.assertEqual(detect_auto_traces(image, axes()[::-1]), [trace])
        self.assertEqual(trace.status, 'proposed')
        self.assertEqual(trace.name, 'предложено по контуру')
        self.assertEqual(trace.roof[0], trace.base[0])
        self.assertEqual(trace.roof[-1], trace.base[-1])
        self.assertAlmostEqual(trace.roof[0].x, 251, delta=3)
        self.assertAlmostEqual(trace.roof[-1].x, 451, delta=3)
        self.assertAlmostEqual(trace.roof[len(trace.roof) // 2].y, 241, delta=3)
        self.assertAlmostEqual(trace.base[len(trace.base) // 2].y, 279, delta=3)
        self.assertTrue(all(a.x < b.x for a, b in zip(trace.roof, trace.roof[1:])))
        self.assertTrue(all(a.x == b.x and a.y < b.y for a, b in zip(trace.roof[1:-1], trace.base[1:-1])))
        self.assertEqual(detect_auto_traces(image, axes()[:1]), [])

    def test_rejects_sheet_furniture_open_contours_and_colored_lines(self):
        image = np.full((600, 900, 3), 255, dtype=np.uint8)
        lens(image, (310, 120), size=(75, 15), stop=300, fill=(255, 255, 255))
        lens(image, (310, 180), size=(85, 16), fill=(255, 255, 255))
        lens(image, (310, 237), size=(105, 3), fill=(255, 75, 75))
        lens(image, (310, 345), size=(75, 14))
        cv2.putText(image, 'LOG 23', (220, 292), cv2.FONT_HERSHEY_SIMPLEX, 1, (240, 160, 87), 4, cv2.LINE_AA)
        cv2.ellipse(image, (565, 235), (75, 18), 0, 0, 360, (50, 50, 50), 11)
        cv2.rectangle(image, (200, 425), (460, 466), (175, 198, 180), -1)
        cv2.rectangle(image, (200, 425), (460, 466), (60, 60, 60), 2)
        cv2.line(image, (360, 425), (360, 466), (60, 60, 60), 2)
        cv2.polylines(image, [np.array([[600, 115], [606, 140], [580, 150], [622, 155],
                                       [609, 170], [610, 190], [628, 195], [611, 210]])],
                      False, (240, 145, 145), 4)
        cv2.polylines(image, [np.array([[470, 372], [502, 369], [535, 372], [564, 367],
                                       [605, 368], [633, 365], [670, 367]])],
                      False, (240, 145, 145), 5)
        lens(image, (794, 434), size=(65, 16))
        self.assertEqual(detect_auto_traces(image, axes(), [(278, 334, 330, 355)]), [])

    def test_extracts_fill_between_two_backgrounds_across_a_thin_well_axis(self):
        image = np.full((600, 900, 3), 255, dtype=np.uint8)
        image[265:] = (232, 241, 238)
        cv2.ellipse(image, (350, 260), (99, 19), 4, 0, 360, (219, 199, 250), -1)
        cv2.line(image, (346, 180), (346, 360), (50, 50, 50), 3)
        trace, = detect_auto_traces(image, axes())
        self.assertAlmostEqual(trace.roof[0].x, 251, delta=3)
        self.assertAlmostEqual(trace.roof[-1].x, 449, delta=3)
        self.assertEqual(trace.roof[0], trace.base[0])
        self.assertEqual(trace.roof[-1], trace.base[-1])
        self.assertAlmostEqual(trace.roof[len(trace.roof) // 2].y, 241, delta=3)
        self.assertAlmostEqual(trace.base[len(trace.base) // 2].y, 279, delta=3)

    def test_geometry_reads_optional_evidence_and_preserves_manual_review(self):
        with TemporaryDirectory() as folder, patch.object(store, 'PROJECTS_DIR', Path(folder)):
            project = ProjectInfo(id='abcdef123456', file_name='section.jpg', image_url='/api/uploads/test.jpg',
                                  table=TableData(boreholes=[
                                      Borehole(number='A', mouth_elevation=125, layers=[Layer(bottom_elevation=99)]),
                                      Borehole(number='B', mouth_elevation=130),
                                  ]))
            store.save_project(project)
            annotation = Annotation(width=900, height=600, page=1, wells=axes())
            annotation.wells[0].mouth.x = 82
            annotation.wells[0].table_layers[0] = TableLayerPoint(x=81, y=180, elevation=99)
            manual_path = store.annotations_path(project, 1)
            store.write_json(manual_path, annotation.model_dump_json())
            original_annotation = manual_path.read_bytes()
            evidence_path = manual_path.with_name('ocr-1.json')
            evidence = {'width': 900, 'height': 600, 'anchors': [well.model_dump() for well in axes()]}
            store.write_json(evidence_path, json.dumps(evidence))
            self.assertIsNone(main.get_geometry(project.id).auto_traces)

            image = np.full((600, 900, 3), 255, dtype=np.uint8)
            lens(image, (351, 260))
            trace, = detect_auto_traces(image, axes())
            evidence['auto_traces'] = [trace.model_dump()]
            store.write_json(evidence_path, json.dumps(evidence))
            geometry = main.get_geometry(project.id)
            self.assertEqual(geometry.auto_traces, [trace])
            self.assertEqual(geometry.source, 'manual')
            self.assertEqual(geometry.wells[0].mouth.x, 82)
            self.assertEqual(geometry.manual_layers['A'][0].y, 180)
            self.assertEqual(manual_path.read_bytes(), original_annotation)
            self.assertEqual(store.load_project(project.id).table, project.table)

            evidence['auto_traces'] = []
            store.write_json(evidence_path, json.dumps(evidence))
            self.assertEqual(main.get_geometry(project.id).auto_traces, [])
