"""Makes the AVIF files here with libavif, to test our reader against another
writer. Needs a Pillow with AVIF support.

All show the same picture, see `pixel`. Its size is 100x90.
"""

import struct
from io import BytesIO
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent


def pixel(x, y):
    return (x * 2, y * 2 + 40, 255 - x - y, 255 - y)


def picture(mode, left=0, top=0, size=(100, 90)):
    image = Image.new("RGBA", size)
    # Outside of the picture the last pixel goes on.
    image.putdata(
        [
            pixel(min(x + left, 99), min(y + top, 89))
            for y in range(size[1])
            for x in range(size[0])
        ]
    )
    return image.convert("RGB").convert(mode) if mode != "RGBA" else image


def save(image, **options):
    out = BytesIO()
    image.save(out, "AVIF", **{"quality": 90, "speed": 6, **options})
    return out.getvalue()


def box(kind, *parts):
    content = b"".join(parts)
    return struct.pack(">I", len(content) + 8) + kind + content


def full(kind, *parts):
    return box(kind, bytes(4), *parts)


def content(file, kind):
    start = file.index(kind)
    return file[start + 4 : start - 4 + struct.unpack(">I", file[start - 4 : start])[0]]


def grid():
    tiles = [
        save(picture("RGB", x, y, (64, 64)), subsampling="4:2:0")
        for y in (0, 64)
        for x in (0, 64)
    ]
    data = [content(t, b"mdat") for t in tiles]
    description = struct.pack(">BBBBHH", 0, 0, 1, 1, 100, 90)
    ids = range(2, 6)

    def meta(start):
        places = struct.pack(">HH", 0x4400, 5)
        # The description of the grid is in here, the tiles are not.
        places += struct.pack(">HHHHII", 1, 1, 0, 1, 0, len(description))
        for i, d in zip(ids, data):
            places += struct.pack(">HHHHII", i, 0, 0, 1, start, len(d))
            start += len(d)
        kinds = [b"grid"] + [b"av01"] * 4
        infos = [
            box(b"infe", struct.pack(">IHH", 2 << 24, i + 1, 0), k, b"\0")
            for i, k in enumerate(kinds)
        ]
        properties = [
            full(b"ispe", struct.pack(">II", 100, 90)),
            full(b"ispe", struct.pack(">II", 64, 64)),
            box(b"av1C", content(tiles[0], b"av1C")),
            box(b"colr", content(tiles[0], b"colr")),
        ]
        links = struct.pack(">IHBBB", 5, 1, 2, 1, 4)
        for i in ids:
            links += struct.pack(">HBBBB", i, 3, 2, 0x83, 4)
        return full(
            b"meta",
            full(b"hdlr", bytes(4), b"pict", bytes(13)),
            full(b"pitm", struct.pack(">H", 1)),
            box(b"iloc", bytes([1, 0, 0, 0]), places),
            full(b"iinf", struct.pack(">H", 5), *infos),
            full(b"iref", box(b"dimg", struct.pack(">HH4H", 1, 4, *ids))),
            box(b"iprp", box(b"ipco", *properties), full(b"ipma", links)),
            box(b"idat", description),
        )

    kind = box(b"ftyp", b"avif", bytes(4), b"mif1avifmiaf")
    start = len(kind) + len(meta(0)) + 8
    return kind + meta(start) + box(b"mdat", *data)


def turned(value):
    exif = Image.Exif()
    exif[0x112] = value
    return save(picture("RGB"), exif=exif)


files = {
    "rgb-420": save(picture("RGB"), subsampling="4:2:0"),
    "rgb-422": save(picture("RGB"), subsampling="4:2:2"),
    "rgb-444": save(picture("RGB"), subsampling="4:4:4"),
    "limited": save(picture("RGB"), subsampling="4:4:4", range="limited"),
    "gray": save(picture("RGB"), subsampling="4:0:0"),
    "rgba": save(picture("RGBA")),
    "premultiplied": save(picture("RGBA"), alpha_premultiplied=True),
    "turned-6": turned(6),
    "turned-7": turned(7),
    "grid": grid(),
}
for name, data in files.items():
    (HERE / f"{name}.avif").write_bytes(data)
