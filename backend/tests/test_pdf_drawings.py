import unittest

import pymupdf

from backend.app.pdf_drawings import page_drawings


class PdfDrawingsTest(unittest.TestCase):
    def test_separate_images_follow_rotated_page_coordinates(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=400, height=200)
            pixels = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
            pixels.clear_with(200)
            page.insert_image((20, 10, 180, 170), pixmap=pixels)
            page.insert_image((220, 10, 380, 170), pixmap=pixels)
            page.set_rotation(90)

            drawings = page_drawings(page)
            self.assertEqual([drawing.source_page for drawing in drawings], [1, 1])
            self.assertEqual([drawing.area for drawing in drawings],
                             [(.15, .05, .95, .45), (.15, .55, .95, .95)])

    def test_touching_scan_tiles_remain_one_drawing(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=400, height=200)
            pixels = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
            pixels.clear_with(200)
            page.insert_image((0, 0, 200, 200), pixmap=pixels)
            page.insert_image((200, 0, 400, 200), pixmap=pixels)

            drawings = page_drawings(page)
            self.assertEqual(len(drawings), 1)
            self.assertIsNone(drawings[0].area)
