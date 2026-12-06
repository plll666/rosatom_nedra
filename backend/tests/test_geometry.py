import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from backend.app import store
from backend.app.anchors import Label, detect_anchors, find_inverted_triangle, find_tick, find_triangle, refine_mouth_on_relief
from backend.app.evaluation.annotation import Anchor, Annotation, Point
from backend.app.evaluation.geometry import SheetDatum, VerticalHorizons, check_geometry, check_sheet_datum, summarize_geometry
from backend.app.export_xlsx import read_workbook
from backend.app.geometry import WellAxis, calibrate, merge_annotations
from backend.app.main import WellEdit, edit_well, get_project, project_annotation
from backend.app.models import Borehole, Layer, ProjectState, TableData
from backend.app.ocr_worker import find_wells, water_arrow


class GeometryTest(unittest.TestCase):
    def test_saved_manual_point_does_not_hide_subsequent_ocr_wells(self):
        automatic = Annotation.model_validate(dict(page=1, width=100, height=100, wells=[
            dict(number='B', mouth=dict(x=20, y=10), bottom=dict(x=20, y=90, text='40'))]))
        saved = Annotation.model_validate(dict(page=1, width=100, height=100, wells=[
            dict(number='A', table_layers={0: dict(x=12, y=40, elevation=95)})]))
        project = ProjectState(id='abcdef123456', file_name='test.jpg', image_url='/')
        with TemporaryDirectory() as folder, patch.object(store, 'PROJECTS_DIR', Path(folder)):
            path = store.annotations_path(project, 1)
            store.write_json(path, saved.model_dump_json())
            store.write_json(path.with_name('ocr-1.json'), json.dumps(dict(
                width=100, height=100, anchors=[well.model_dump() for well in automatic.wells])))
            combined = project_annotation(project, 1)
            self.assertEqual({well.number for well in combined.wells}, {'A', 'B'})
            table = TableData(boreholes=[Borehole(number='A', mouth_elevation=100,
                layers=[Layer(bottom_elevation=95)]), Borehole(number='B', mouth_elevation=100)])
            geometry = calibrate(combined, table)
            self.assertEqual([well.number for well in geometry.wells], ['B'])
            self.assertEqual(geometry.manual_layers['A'][0].x, 12)

    def test_manual_anchor_overrides_ocr_without_dropping_other_fields(self):
        automatic = Annotation.model_validate(dict(page=1, width=100, height=100, wells=[
            dict(number='A', mouth=dict(x=20, y=10), bottom=dict(x=20, y=90, text='40'))]))
        saved = Annotation.model_validate(dict(page=1, width=100, height=100, wells=[
            dict(number='A', mouth=dict(x=21, y=11), table_layers={0: dict(x=21, y=40, elevation=95)})]))
        combined = merge_annotations(automatic, saved)
        self.assertEqual(combined.wells[0].mouth.x, 21)
        self.assertEqual(combined.wells[0].bottom.text, '40')
        self.assertEqual(automatic.wells[0].mouth.x, 20)

    def test_automatic_boundary_points_follow_retained_layers_after_deletion(self):
        before = Borehole(number='A', mouth_elevation=100, layers=[Layer(), Layer()])
        after = before.model_copy(update={'layers': [before.layers[1]]})
        annotation = Annotation.model_validate(dict(page=1, width=100, height=100, wells=[dict(
            number='A', mouth=dict(x=20, y=10), bottom=dict(x=20, y=90, text='40'),
            layer_points={0: dict(x=20, y=30), 1: dict(x=20, y=60)})]))
        project = ProjectState(id='abcdef123456', file_name='test.jpg', image_url='/', table=TableData(boreholes=[after]))
        with TemporaryDirectory() as folder, patch.object(store, 'PROJECTS_DIR', Path(folder)), \
                patch.object(store, 'UPLOAD_DIR', Path(folder) / 'uploads'):
            store.save_project_with_layer_remap(project, before, after, [1], drawing=1, annotation=annotation)
            saved = store.load_annotation(project, 1)
            self.assertEqual(list(saved.wells[0].layer_points), [0])
            self.assertEqual(calibrate(saved, project.table).wells[0].layers[0].y, 60)

    def test_neighboring_well_numbers_cannot_share_one_mouth_label(self):
        labels = [Label('101', 10, 10, 30, 30, False, .99),
                  Label('102', 35, 10, 55, 30, False, .99),
                  Label('23.5', 20, 32, 45, 49, False, .99),
                  Label('20.5', 37, 53, 59, 67, False, .99)]
        rows = {match.well.number: match.well.mouth_elevation for match in find_wells(labels)}
        self.assertEqual(rows, {'101': 23.5, '102': 20.5})

    def test_water_arrow_requires_taper_below_the_label(self):
        mask = np.zeros((100, 120), dtype=bool)
        label = Label('8.4', 35, 25, 63, 51, True, .99)
        mask[69, 40:80] = True
        self.assertIsNone(water_arrow(mask, label, 20, 80))
        for y, width in enumerate(range(15, 1, -1), 55):
            left = 60 - width // 2
            mask[y, left:left + width] = True
        self.assertEqual(water_arrow(mask, label, 20, 80), 69)

    def test_deleting_middle_layer_keeps_the_surviving_manual_point(self):
        before = Borehole(number='123', mouth_elevation=100, layers=[
            Layer(bottom_elevation=99, description='A'), Layer(bottom_elevation=95, description='B'),
            Layer(bottom_elevation=95, description='C'),
        ])
        after = before.model_copy(update={'layers': [before.layers[0], before.layers[2]]})
        project = ProjectState(id='abcdef123456', file_name='section.pdf', image_url='/', page_count=2,
                               table=TableData(boreholes=[before]), drawing_tables={2: TableData(boreholes=[before])})
        with TemporaryDirectory() as folder, patch.object(store, 'PROJECTS_DIR', Path(folder)), \
                patch.object(store, 'UPLOAD_DIR', Path(folder) / 'uploads'):
            store.save_project(project)
            for page in (1, 2):
                annotation = Annotation.model_validate({'page': page, 'width': 100, 'height': 100, 'wells': [
                    {'number': '123', 'table_layers': {'1': {'x': 10, 'y': 40, 'elevation': 95},
                                                       '2': {'x': 20, 'y': 50 + page, 'elevation': 95}}}
                ]})
                store.write_json(store.annotations_path(project, page), annotation.model_dump_json())
            saved = edit_well(project.id, 0, WellEdit(previous=before, well=after, layer_sources=[0, 2]))
            self.assertEqual(saved.table.boreholes[0].layers, after.layers)
            points = calibrate(store.load_annotation(project, 1), saved.table).manual_layers['123']
            self.assertEqual([point.model_dump() for point in points], [{'index': 1, 'x': 20, 'y': 51}])
            second = get_project(project.id, 2)
            self.assertEqual(second.table.boreholes, [before])
            points = calibrate(store.load_annotation(project, 2), second.table).manual_layers['123']
            self.assertEqual([point.index for point in points], [1, 2])

    def test_vertical_horizons_project_above_and_below_both_lines(self):
        horizons = VerticalHorizons(width=100, height=100, upper_y=20, lower_y=70,
                                    upper_elevation_m=1200, lower_elevation_m=1100)
        self.assertEqual(horizons.elevation_at(10), 1220)
        self.assertEqual(horizons.elevation_at(70), 1100)
        self.assertEqual(horizons.elevation_at(80), 1080)

    def test_sheet_datum_checks_water_without_mouth_or_bottom(self):
        datum = SheetDatum(width=100, height=100, y=90, elevation_m=100, scale_start_x=10,
                           scale_end_x=60, scale_length_m=25)
        reviewed = Annotation.model_validate({'page': 1, 'width': 100, 'height': 100, 'wells': [
            {'number': '1', 'water': {'x': 12, 'y': 70}}, {'number': '2'}]})
        reference = TableData(boreholes=[Borehole(number='1', water_elevation=109.5), Borehole(number='2')])
        rows = check_sheet_datum(datum, reference, reviewed)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['water_elevation_datum_m'], 110)
        self.assertEqual(rows[0]['datum_minus_reference_m'], .5)

    def test_axis_round_trip_on_inclined_well(self):
        mouth, bottom = Point(x=10, y=20), Point(x=30, y=100)
        axis = WellAxis(mouth, bottom, 100, .5)
        self.assertEqual(axis.point_at(100), mouth)
        self.assertEqual(axis.point_at(60), bottom)
        self.assertEqual(axis.point_at(90), Point(x=15, y=40))
        self.assertEqual(axis.elevation_at(40), 90)
        self.assertIsNone(axis.point_at(59))
        self.assertIsNone(axis.elevation_at(101))

    def test_geometry_audit_keeps_reviewed_anchors_separate_from_ocr_acceptance(self):
        reviewed = Annotation.model_validate({'page': 1, 'width': 100, 'height': 100, 'wells': [
            {'number': '1', 'mouth': {'x': 10, 'y': 10}, 'bottom': {'x': 10, 'y': 90, 'text': '40'},
             'water': {'x': 10, 'y': 30}}]})
        proposal = reviewed.model_copy(deep=True)
        proposal.wells[0].water.y = 32
        reference = TableData(boreholes=[Borehole(number='1', mouth_elevation=100, water_elevation=90),
                                         Borehole(number='2', mouth_elevation=100, water_elevation=90)])
        audit = summarize_geometry(check_geometry(reference, proposal, reviewed))
        self.assertFalse(audit['acceptance_passed'])
        self.assertEqual(audit['checked_wells'], 1)
        self.assertEqual(audit['wells'][0]['anchor_distance_px']['water'], 2)
        self.assertEqual(audit['wells'][0]['reviewed_water_residual_m'], 0)
        self.assertEqual(audit['wells'][0]['water_residual_m'], -1)
        self.assertEqual(audit['wells'][0]['water_reference_point'], {'x': 10, 'y': 30})
        self.assertEqual(audit['wells'][0]['water_vertical_offset_px'], 2)
        self.assertIsNone(audit['wells'][1]['within_tolerance'])

    def test_linked_layer_point_needs_no_well_calibration(self):
        annotation = Annotation.model_validate({
            'page': 1, 'width': 100, 'height': 100,
            'wells': [{'number': '123', 'table_layers': {'1': {'x': 18, 'y': 40, 'elevation': 95},
                                                       '2': {'x': 18, 'y': 50, 'elevation': 90}}}],
        })
        table = TableData(boreholes=[Borehole(number='123', mouth_elevation=100, layers=[
            Layer(bottom_elevation=99, description='Пески'), Layer(bottom_elevation=95, description='Глины'),
        ])])
        geometry = calibrate(annotation, table)
        self.assertEqual(geometry.wells, [])
        self.assertEqual([point.model_dump() for point in geometry.manual_layers['123']], [{'index': 1, 'x': 18, 'y': 40}])
        table.boreholes[0].layers[1].bottom_elevation = 94
        self.assertEqual(calibrate(annotation, table).manual_layers['123'], [])

    def test_triangle_on_continuous_relief(self):
        mask = np.zeros((140, 150), dtype=bool)
        mask[65, 25:128] = True
        mask[65:110, 79:82] = True
        for height in range(1, 21):
            offset = round(6 * (1 - height / 20))
            mask[65 - height, 80 - offset] = True
            mask[65 - height, 80 + offset] = True
        label = Label('100.50', 49, 13, 109, 38, False, .99)
        found = find_triangle(mask, label)
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found.x, 80, delta=2)
        self.assertAlmostEqual(found.y, 65, delta=3)
        mask[:65] = False
        self.assertIsNone(find_triangle(mask, label))

    def test_mouth_base_center_includes_row_joined_to_relief(self):
        mask = np.zeros((110, 100), dtype=bool)
        mask[50:90, 49:52] = True
        mask[50, 43:58] = True
        mask[51, 10:91] = True
        for y in range(42, 50):
            offset = y - 42
            mask[y, [50 - offset, 50 + offset]] = True
        self.assertEqual(find_tick(mask, 50, 48, 60, 25, mouth=True).y, 50.5)

    def test_inverted_mouth_triangle(self):
        mask = np.zeros((140, 150), dtype=bool)
        mask[53, 73:88] = True
        for delta in range(1, 18):
            offset = round(7 * (1 - delta / 17))
            mask[53 + delta, [80 - offset, 80 + offset]] = True
        mask[70, 25:130] = True
        mask[70:105, 80] = True
        label = Label('100.50', 49, 13, 109, 38, False, .99)
        found = find_inverted_triangle(mask, label)
        self.assertIsNotNone(found)
        self.assertEqual(found.x, 80)
        self.assertAlmostEqual(found.y, 70, delta=2)
        self.assertEqual(refine_mouth_on_relief(mask, Anchor(x=80, y=66), label.height).y, 70)
        mask[70, 90:130] = False
        self.assertEqual(refine_mouth_on_relief(mask, Anchor(x=80, y=66), label.height).y, 66)
        mask[70:, 80] = False
        self.assertIsNone(find_inverted_triangle(mask, label))

    def test_find_graphical_anchors_from_labels(self):
        image = np.full((180, 130, 3), 255, dtype=np.uint8)
        image[47:147, 58:61] = 0
        image[146:148, 52:67] = 0
        image[47:49, 52:67] = 0
        for delta in range(8):
            image[39 + delta, [59 - delta, 59 + delta]] = 0
        image[76:79, :, :] = [15, 110, 160]
        elevation = Label('100.50', 35, 10, 84, 35, False, .99)
        depth = Label('50.0', 47, 162, 72, 178, False, .99)
        water = Label('15.0', 68, 55, 100, 73, True, .99)
        matches = [(Borehole(number='123'), elevation, water)]
        wells = detect_anchors(image, matches, [elevation, depth, water])
        self.assertEqual(len(wells), 1)
        self.assertAlmostEqual(wells[0].mouth.y, 47.5, delta=1)
        self.assertAlmostEqual(wells[0].bottom.y, 146.5, delta=1)
        self.assertEqual(wells[0].bottom.text, '50.0')
        self.assertEqual(wells[0].water.y, 77)
        self.assertEqual(detect_anchors(np.full_like(image, 255), matches, [elevation, depth, water]), [])
        self.assertEqual(detect_anchors(image, matches, [elevation, water]), [])
        recovered = detect_anchors(image, matches, [elevation, water], lambda mouth, unit: [depth])
        self.assertEqual(recovered[0].bottom, wells[0].bottom)

        image[76:79, :, :] = 255
        image[76:79, 58:61] = 0
        image[76:79, 35:58] = [213, 243, 240]
        wells = detect_anchors(image, matches, [elevation, depth, water])
        self.assertEqual(wells[0].water.y, 77)
        image[86:89, 35:58] = [213, 243, 240]
        self.assertEqual(detect_anchors(image, matches, [elevation, depth, water])[0].water.y, 77)
        image[76:79, 35:58] = 255
        self.assertIsNone(detect_anchors(image, matches, [elevation, depth, water])[0].water)

    def test_scale_control_and_projection(self):
        annotation = Annotation.model_validate({'page': 1, 'width': 100, 'height': 100, 'wells': [
            {'number': '1', 'mouth': {'x': 10, 'y': 10}, 'bottom': {'x': 20, 'y': 90, 'text': '40,0'},
             'water': {'x': 12, 'y': 30}}, {'number': '2', 'mouth': {'x': 20, 'y': 10}}]})
        table = TableData(boreholes=[Borehole(number='1', mouth_elevation=100, water_elevation=89.8,
                                             layers=[Layer(bottom_elevation=80), Layer(bottom_elevation=40)]),
                                     Borehole(number='2', mouth_elevation=100)])
        geometry = calibrate(annotation, table)
        self.assertEqual(len(geometry.wells), 1)
        well = geometry.wells[0]
        self.assertEqual(well.bottom_depth_m, 40)
        self.assertEqual(well.m_per_px, .5)
        self.assertAlmostEqual(well.rms_m, .2)
        self.assertEqual([(p.index, p.x, p.y) for p in well.layers], [(0, 15, 50)])
        table.boreholes[0].mouth_elevation = 102
        self.assertEqual(calibrate(annotation, table).wells[0].layers[0].y, 54)

    def test_demo_anchors_are_independent_of_water_elevation(self):
        sample = Path(__file__).resolve().parents[1] / 'app' / 'sample'
        annotation = Annotation.model_validate_json((sample / 'geometry-anchors.json').read_text(encoding='utf-8'))
        geometry = calibrate(annotation, read_workbook(sample / 'Разрез_1.xlsx'))
        self.assertEqual(len(geometry.wells), 6)
        for well in geometry.wells:
            self.assertIsNotNone(well.rms_m)
            self.assertGreater(well.m_per_px, 0)
            self.assertTrue(well.layers)
