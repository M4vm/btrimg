// UV_THREADPOOL_SIZE=<jobs> node sharp-parallel.js <jobs> <images> <in> <width> <height> <quality>
// Prints: images per second, peak RSS in MB (Node itself uses about 70).
const sharp = require(process.env.SHARP_PATH || 'sharp');
const fs = require('fs');
const [jobs, images, input, w, h, q] = process.argv.slice(2).map((v, i) => (i === 2 ? v : Number(v)));
sharp.concurrency(1);
sharp.cache(false);
(async () => {
  let next = 0;
  const t = performance.now();
  await Promise.all(Array.from({ length: jobs }, async (_, i) => {
    const out = `${require('os').tmpdir()}/sharp-bench-${i}.jpg`;
    while (next++ < images) await sharp(input).resize(w, h, { fit: 'fill' }).jpeg({ quality: q }).toFile(out);
    fs.rmSync(out);
  }));
  const s = (performance.now() - t) / 1000;
  const mb = Number(/VmHWM:\s+(\d+)/.exec(fs.readFileSync('/proc/self/status', 'utf8'))[1]) / 1024;
  console.log(`${(images / s).toFixed(1)} img/s, ${mb.toFixed(1)} MB`);
})();
