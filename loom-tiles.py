"""Read one inline OMP image on stdin. Produce lossless detail crops, never files."""
import base64
import io
import json
import math
import sys

from PIL import Image


def plan(width, height):
    # The native 14x14 tower merges 3x3 patches and adds a newline per row.
    if math.ceil(height / 42) * (math.ceil(width / 42) + 1) + 2 <= 1024:
        return 1, 1
    # Target near-native tiles. Use nine for a UHD screen, four for QHD.
    # Keep portrait layouts symmetric and avoid splitting short axes of strips.
    long, short = max(width, height), min(width, height)
    cols = min(9, max(2, math.ceil(long / 1280)))
    rows = min(9 // cols, math.ceil(short / 1024))
    if cols == 3 and short >= 2160:
        rows = 3
    return (cols, rows) if width >= height else (rows, cols)


def render(raw):
    with Image.open(io.BytesIO(raw)) as image:
        w, h = image.size
        result = {'pixels': w * h, 'tiles': []}
        cols, rows = plan(w, h)
        if cols * rows == 1 or w * h > 32_000_000 or getattr(image, 'is_animated', False):
            return result
        # Like the serving pipeline: no orientation changes, RGB, no metadata.
        rgb = image.convert('RGB')
        rgb.info.clear()
        size = 0
        for row in range(rows):
            for col in range(cols):
                # Small overlaps keep letters and component outlines intact at seams.
                box = (max(0, col * w // cols - 16), max(0, row * h // rows - 16),
                       min(w, (col + 1) * w // cols + 16), min(h, (row + 1) * h // rows + 16))
                tile = rgb.crop(box)
                data = io.BytesIO()
                tile.save(data, format='PNG', compress_level=3)
                size += data.tell()
                if size > 32 << 20:
                    return {'pixels': w * h, 'tiles': []}
                result['tiles'].append({'box': box, 'png': base64.b64encode(data.getbuffer()).decode('ascii')})
        result.update(cols=cols, rows=rows, width=w, height=h)
        return result


if __name__ == '__main__':
    json.dump(render(sys.stdin.buffer.read()), sys.stdout, separators=(',', ':'))
