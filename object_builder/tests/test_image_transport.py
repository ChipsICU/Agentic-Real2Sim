"""Image evidence transport retains orientation, aspect and alpha."""
import io
from pathlib import Path
import tempfile
import unittest

from object_builder.image_transport import prepare

try:
    from PIL import Image
except ImportError:
    Image = None


@unittest.skipIf(Image is None, "optional Pillow not installed")
class ImageTransportTests(unittest.TestCase):
    def test_exif_orientation_and_bounded_size_without_changing_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "original.jpg"
            im = Image.new("RGB", (1200, 600), "red")
            exif = im.getexif(); exif[274] = 6
            im.save(path, exif=exif)
            original = path.read_bytes()
            data, mime, record = prepare(path, 512)
            with Image.open(io.BytesIO(data)) as sent:
                self.assertEqual(sent.size, (256, 512))
                self.assertNotIn(274, sent.getexif())
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(record["source_size"], [1200, 600])
            self.assertEqual(mime, "image/jpeg")

    def test_segmentation_alpha_survives_and_small_images_not_enlarged(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "mask.png"
            im = Image.new("RGBA", (64, 32), (0, 255, 0, 0))
            im.putpixel((10, 10), (0, 255, 0, 255)); im.save(path)
            data, mime, _ = prepare(path)
            with Image.open(io.BytesIO(data)) as sent:
                self.assertEqual(sent.size, (64, 32))
                self.assertEqual(sent.getpixel((0, 0))[3], 0)
                self.assertEqual(sent.getpixel((10, 10))[3], 255)
            self.assertEqual(mime, "image/png")
