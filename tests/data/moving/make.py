"""Makes moving pictures with Pillow, and a PNG of what each frame looks like, one
below the other. Run it in this directory."""
import random
from PIL import Image, ImageDraw

random.seed(4)
SIZE = (41, 27)


def draw(count, transparent):
    out = []
    for i in range(count):
        image = Image.new("RGBA", SIZE, (0, 0, 0, 0) if transparent else (200, 220, 90, 255))
        pen = ImageDraw.Draw(image)
        for _ in range(3):
            x, y = random.randrange(41), random.randrange(27)
            color = tuple(random.randrange(4) * 85 for _ in range(3)) + (255,)
            pen.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color)
        out.append(image)
    return out


def strip(name):
    image = Image.open(name)
    out = Image.new("RGBA", (SIZE[0], SIZE[1] * image.n_frames))
    for i in range(image.n_frames):
        image.seek(i)
        out.paste(image.convert("RGBA"), (0, i * SIZE[1]))
    out.save(name.rsplit(".", 1)[0] + "-frames.png", optimize=True)


def save(name, frames, **options):
    frames[0].save(name, save_all=True, append_images=frames[1:], **options)
    strip(name)


save("keep.gif", draw(5, False), duration=[30, 70, 100, 40, 200], loop=0, disposal=1)
save("clear.gif", draw(5, True), duration=50, loop=3, disposal=2)
save("restore.gif", draw(5, True), duration=50, disposal=3, interlace=1)
save("lossless.webp", draw(5, True), duration=[30, 70, 100, 40, 200], loop=2, lossless=True)
save("opaque.webp", draw(4, False), duration=50, loop=0, lossless=True)
