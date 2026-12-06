import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image

from backend.app import main, store
from backend.app.evaluation.annotation import Annotation
from backend.app.geometry import HorizontalScaleInput
from backend.app.models import Borehole, Drawing, ProjectInfo, ProjectState, TableData


class ProfileReferenceTest(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.root = Path(temp)
        self.enterContext(patch.object(store, 'PROJECTS_DIR', self.root / 'projects'))
        self.enterContext(patch.object(store, 'UPLOAD_DIR', self.root / 'uploads'))
        self.enterContext(patch.object(main, 'UPLOAD_DIR', self.root / 'uploads'))

    def test_manual_scale_before_ocr_is_isolated_and_used_by_geometry(self):
        table = TableData(boreholes=[Borehole(number='A', mouth_elevation=125),
                                    Borehole(number='B', mouth_elevation=130)])
        project = ProjectState(id='abcdef123456', file_name='section.pdf', image_url='/api/uploads/abcdef123456.png',
                               page_count=2, pdf=True, drawings=[Drawing(source_page=1), Drawing(source_page=2)],
                               drawing_tables={2: table})
        store.save_project(project)
        Image.new('RGB', (100, 100)).save(store.upload_path(f'{project.id}.png'))
        Image.new('RGB', (150, 100)).save(store.upload_path(f'{project.id}-page-2.png'))
        self.assertIsNone(main.get_geometry(project.id, 2))
        self.assertIsNone(main.get_horizontal_scale(project.id, 2))
        scale = main.save_horizontal_scale(project.id, HorizontalScaleInput(start_x_px=140, end_x_px=20, length_m=60), 2)
        self.assertEqual((scale.source, scale.start_x_px, scale.end_x_px, scale.m_per_px), ('manual', 20, 140, 0.5))
        self.assertEqual(main.get_horizontal_scale(project.id, 2), scale)
        self.assertIsNone(main.get_geometry(project.id, 2))
        self.assertIsNone(main.get_horizontal_scale(project.id, 1))
        other = project.model_copy(update={'id': '123456abcdef'})
        store.save_project(other)
        self.assertIsNone(main.get_horizontal_scale(other.id, 2))
        first_scale = main.save_horizontal_scale(project.id, HorizontalScaleInput(start_x_px=0, end_x_px=80, length_m=50))

        annotation = Annotation.model_validate({'page': 2, 'width': 150, 'height': 100, 'wells': [
            {'number': 'A', 'mouth': {'x': 20, 'y': 10}, 'bottom': {'x': 20, 'y': 50, 'text': '10'}},
            {'number': 'B', 'mouth': {'x': 60, 'y': 10}},
        ]})
        store.write_json(store.annotations_path(project, 2), annotation.model_dump_json())
        reference = main.get_geometry(project.id, 2).profile_reference
        self.assertEqual(reference.horizontal_scale, scale)
        self.assertEqual(reference.origin_well, 'A')
        self.assertEqual([well.distance_m for well in reference.wells], [0, 20])

        main.delete_horizontal_scale(project.id, 2)
        main.delete_horizontal_scale(project.id, 2)
        self.assertIsNone(main.get_horizontal_scale(project.id, 2))
        reference = main.get_geometry(project.id, 2).profile_reference
        self.assertIsNone(reference.horizontal_scale)
        self.assertIsNone(reference.origin_well)
        self.assertEqual([well.distance_m for well in reference.wells], [None, None])
        self.assertEqual(main.get_horizontal_scale(project.id, 1), first_scale)

    def test_crop_scale_uses_its_own_raster_and_table_beyond_source_page_count(self):
        table = TableData(boreholes=[Borehole(number='A', mouth_elevation=125),
                                    Borehole(number='B', mouth_elevation=130)])
        project = ProjectState(id='abcdef123456', file_name='section.pdf', image_url='/api/uploads/abcdef123456.png',
                               pdf=True, page_count=1, drawings=[Drawing(source_page=1),
                                   Drawing(source_page=1, area=(0.1, 0.1, 0.9, 0.9))], drawing_tables={2: table})
        store.save_project(project)
        Image.new('RGB', (80, 100)).save(store.upload_path(f'{project.id}-drawing-2.png'))
        scale = main.save_horizontal_scale(project.id, HorizontalScaleInput(start_x_px=10, end_x_px=70, length_m=30), 2)
        self.assertEqual(scale.m_per_px, 0.5)
        self.assertIsNone(main.get_horizontal_scale(project.id, 1))
        annotation = Annotation.model_validate({'page': 2, 'width': 80, 'height': 100, 'wells': [
            {'number': 'A', 'mouth': {'x': 20, 'y': 10}, 'bottom': {'x': 20, 'y': 50, 'text': '10'}},
            {'number': 'B', 'mouth': {'x': 60, 'y': 10}},
        ]})
        store.write_json(store.annotations_path(project, 2), annotation.model_dump_json())
        geometry = main.get_geometry(project.id, 2)
        self.assertEqual([well.distance_m for well in geometry.profile_reference.wells], [0, 20])
        self.assertEqual([well.number for well in geometry.wells], ['A'])
        self.assertIsNone(main.get_geometry(project.id, 1))
        with self.assertRaises(HTTPException) as error:
            main.save_horizontal_scale(project.id, HorizontalScaleInput(start_x_px=10, end_x_px=80, length_m=30), 2)
        self.assertEqual(error.exception.status_code, 422)
        main.delete_horizontal_scale(project.id, 2)
        self.assertIsNone(main.get_horizontal_scale(project.id, 2))

    def test_rejects_invalid_manual_scale_and_keeps_saved_value(self):
        project = ProjectInfo(id='abcdef123456', file_name='section.png', image_url='/api/uploads/test.png')
        store.save_project(project)
        Image.new('RGB', (100, 100)).save(store.upload_path('test.png'))
        payload = dict(start_x_px=0, end_x_px=99, length_m=40)
        saved = main.save_horizontal_scale(project.id, HorizontalScaleInput(**payload))
        for update in ({'end_x_px': 0}, {'end_x_px': 100}, {'start_x_px': -0.5}, {'length_m': 0},
                       {'length_m': -1}, {'end_x_px': float('nan')}, {'length_m': float('inf')},
                       {'end_x_px': 0.01, 'length_m': 1e308}):
            with self.subTest(update=update), self.assertRaises(HTTPException) as error:
                main.save_horizontal_scale(project.id, HorizontalScaleInput(**(payload | update)))
            self.assertEqual(error.exception.status_code, 422)
        self.assertEqual(main.get_horizontal_scale(project.id), saved)

        with self.assertRaises(HTTPException) as error:
            main.save_horizontal_scale(project.id, HorizontalScaleInput(**payload), 2)
        self.assertEqual(error.exception.status_code, 404)
        demo = main.open_sample()
        for action in (main.get_horizontal_scale, main.delete_horizontal_scale):
            with self.assertRaises(HTTPException) as error:
                action(demo.id, 1)
            self.assertEqual(error.exception.status_code, 409)
        with self.assertRaises(HTTPException) as error:
            main.save_horizontal_scale(demo.id, HorizontalScaleInput(**payload), 1)
        self.assertEqual(error.exception.status_code, 409)
        self.assertEqual(main.get_geometry(demo.id).profile_reference.horizontal_scale.source, 'sample_manifest')

    def test_demo_ruler_and_vertical_measurements(self):
        project = main.open_sample()
        geometry = main.get_geometry(project.id, 1)
        reference = geometry.profile_reference
        self.assertEqual(reference.relief_status, 'missing')
        self.assertEqual(reference.origin_well, '7320')
        self.assertEqual(len(reference.wells), 6)
        scale = reference.horizontal_scale
        self.assertEqual((scale.source, scale.start_x_px, scale.end_x_px, scale.length_m),
                         ('sample_manifest', 3631, 4025, 50))
        self.assertAlmostEqual(scale.m_per_px, 0.1269035533)
        self.assertEqual(reference.wells[0].distance_m, 0)
        wells = {well.number: well for well in reference.wells}
        self.assertAlmostEqual(wells['7351'].distance_m, 50.2538071)
        self.assertAlmostEqual(wells['7321'].distance_m, 111.0406091)
        self.assertAlmostEqual(wells['7323'].distance_m, 303.0456853)
        self.assertEqual(wells['7321'].mouth_elevation_m, 1154.6)
        self.assertEqual(wells['7321'].bottom_depth_m, 101.1)
        self.assertEqual(wells['7321'].bottom_elevation_m, 1053.5)
        self.assertEqual(json.loads(geometry.model_dump_json())['profile_reference']['origin_well'], '7320')

    def test_order_and_origin_come_from_the_sheet_not_the_table(self):
        project = main.open_sample()
        project.table.boreholes.reverse()
        # A leftmost observation without a calibrated bottom must not change the origin.
        project.table.boreholes.append(Borehole(number='extra', mouth_elevation=1140))
        store.save_project(project)
        annotation = main.project_annotation(project, 1).model_dump()
        annotation['wells'].append({'number': 'extra', 'mouth': {'x': 500, 'y': 550}})
        store.write_json(store.annotations_path(project, 1), Annotation.model_validate(annotation).model_dump_json())
        reference = main.get_geometry(project.id, 1).profile_reference
        self.assertEqual(reference.origin_well, '7320')
        self.assertEqual([well.number for well in reference.wells[:2]], ['extra', '7320'])
        self.assertLess(reference.wells[0].distance_m, 0)
        self.assertIsNone(reference.wells[0].bottom_depth_m)
        self.assertIsNone(reference.wells[0].bottom_elevation_m)

    def test_uploaded_page_uses_no_demo_or_vertical_scale_for_distance(self):
        project = ProjectInfo(id='abcdef123456', file_name=main.SAMPLE_IMAGE, image_url='/api/uploads/test.png',
                              page_count=2, table=TableData(boreholes=[
                                  Borehole(number='A', mouth_elevation=125),
                                  Borehole(number='B', mouth_elevation=130),
                              ]))
        store.save_project(project)
        self.assertIsNone(main.get_geometry(project.id, 1))
        annotation = Annotation.model_validate({'page': 2, 'width': 4859, 'height': 2167, 'wells': [
            {'number': 'A', 'mouth': {'x': 20, 'y': 10}, 'bottom': {'x': 20, 'y': 50, 'text': '10'}},
            {'number': 'B', 'mouth': {'x': 40, 'y': 10}},
        ]})
        store.write_json(store.annotations_path(project, 2), annotation.model_dump_json())
        geometry = main.get_geometry(project.id, 2)
        reference = geometry.profile_reference
        self.assertEqual(geometry.wells[0].m_per_px, 0.25)
        self.assertIsNone(reference.horizontal_scale)
        self.assertIsNone(reference.origin_well)
        self.assertEqual(reference.relief_status, 'missing')
        self.assertEqual([(well.number, well.distance_m) for well in reference.wells], [('A', None), ('B', None)])
        self.assertEqual(reference.wells[0].bottom_elevation_m, 115)
        self.assertEqual(reference.wells[1].mouth_elevation_m, 130)
        self.assertIsNone(reference.wells[1].bottom_elevation_m)

    def test_demo_rejects_mismatched_page_or_dimensions(self):
        project = main.open_sample()
        annotation = main.project_annotation(project, 1)
        self.assertIsNone(main.sample_horizontal_scale(project, 1, annotation.model_copy(update={'page': 2})))
        self.assertIsNone(main.sample_horizontal_scale(project, 2, annotation))
        self.assertIsNone(main.sample_horizontal_scale(project, 1, annotation.model_copy(update={'width': 4860})))

    def test_demo_rejects_invalid_manifest_or_raster(self):
        project = main.open_sample()
        annotation = main.project_annotation(project, 1)
        sample_dir = self.root / 'sample'
        sample_dir.mkdir()
        original_raster = main.SAMPLE_DIR / main.SAMPLE_IMAGE
        raster = sample_dir / main.SAMPLE_IMAGE
        original_manifest = (main.SAMPLE_DIR / 'manifest.json').read_text(encoding='utf-8')
        manifest_path = sample_dir / 'manifest.json'
        with patch.object(main, 'SAMPLE_DIR', sample_dir):
            shutil.copyfile(original_raster, raster)
            for updates in ({'scale_end_x': 3631}, {'scale_end_x': 4859}, {'scale_length_m': -1},
                            {'scale_length_m': float('nan')}, {'y': 2167}, {'elevation_m': float('inf')}):
                with self.subTest(updates=updates):
                    data = json.loads(original_manifest)
                    data['directories'][0]['sheets'][0]['datum'].update(updates)
                    manifest_path.write_text(json.dumps(data), encoding='utf-8')
                    self.assertIsNone(main.sample_horizontal_scale(project, 1, annotation))
            manifest_path.write_text(original_manifest, encoding='utf-8')
            Image.new('RGB', (4800, 2100)).save(raster)
            self.assertIsNone(main.sample_horizontal_scale(project, 1, annotation))
