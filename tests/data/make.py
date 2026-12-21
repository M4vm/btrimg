"""Makes the test files here. Needs Pillow; mozjpeg.jpg was made from its
picture.png with sharp's `mozjpeg` option. The picture is synthetic."""
import math, random, sys
from pathlib import Path
from PIL import Image

out = Path(sys.argv[1])
random.seed(1)
W, H = 161, 119
im = Image.new("RGB", (W, H))
for y in range(H):
    for x in range(W):
        noise = random.randrange(90) if (x // 40 + y // 40) % 2 else random.randrange(6)
        ring = 60 * (math.hypot(x - 80, y - 60) % 24 < 12)
        im.putpixel((x, y), (int(x * 1.1 + noise) % 256, int(y + ring + noise / 2), int(190 - x + ring)))
im.save(out / "picture.png")

def save(name, image=im, **options):
    image.save(out / f"{name}.jpg", progressive=True, **options)

save("progressive-444", subsampling="4:4:4", quality=85)
save("progressive-422", subsampling="4:2:2", quality=70)
save("progressive-420", subsampling="4:2:0", quality=90)
save("progressive-gray", im.convert("L"), quality=80)
save("progressive-restarts", subsampling="4:2:0", quality=85, restart_marker_blocks=5)
save("progressive-restarts-444", subsampling="4:4:4", quality=60, restart_marker_blocks=1)
save("progressive-rough", subsampling="4:2:0", quality=15)
save("progressive-fine", im.crop((0, 0, 70, 50)), subsampling="4:4:4", quality=100)
save("progressive-tiny", im.crop((0, 0, 3, 5)), subsampling="4:2:0", quality=85)
