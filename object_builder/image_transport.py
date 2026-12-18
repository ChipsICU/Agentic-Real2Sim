"""Bounded image transport; originals remain immutable evidence."""
import hashlib
import io


def prepare(path, max_edge=1536):
    original = path.read_bytes()
    record = {"source_sha256": hashlib.sha256(original).hexdigest(),
              "max_edge": max_edge, "operation": "original"}
    try:
        from PIL import Image, ImageOps
    except ImportError:
        record["operation"] = "original_pillow_unavailable"
        return original, "image/" + ("jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else path.suffix[1:]), record
    with Image.open(io.BytesIO(original)) as source:
        record["source_size"] = list(source.size)
        oriented = ImageOps.exif_transpose(source)
        record["oriented_size"] = list(oriented.size)
        oriented.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        alpha = "A" in oriented.getbands() or "transparency" in oriented.info
        oriented = oriented.convert("RGBA" if alpha else "RGB")
        output = io.BytesIO()
        fmt = "PNG" if alpha else "JPEG"
        oriented.save(output, format=fmt, **({} if alpha else {"quality": 92}))
        data = output.getvalue()
        record.update(operation="exif_transpose_and_thumbnail", transmitted_size=list(oriented.size),
                      payload_sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), alpha_preserved=alpha)
        return data, "image/png" if alpha else "image/jpeg", record
