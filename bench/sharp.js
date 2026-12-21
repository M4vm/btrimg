// node sharp.js <threads|0> <runs> <in> <out> <width> <height> <quality>
// Prints: median wall ms, CPU ms per run, peak RSS in MB, RSS before any work.
// With runs = 0 it only reports the idle process.
const sharp = require(process.env.SHARP_PATH || 'sharp');
const [threads, runs, input, output, w, h, q] = process.argv.slice(2).map((v, i) => (i === 2 || i === 3 ? v : Number(v)));
sharp.concurrency(threads);
sharp.cache(false);
const hwm = () => Number(/VmHWM:\s+(\d+)/.exec(require('fs').readFileSync('/proc/self/status', 'utf8'))[1]) / 1024;
(async () => {
  const idle = hwm();
  const times = [];
  const cpu = process.cpuUsage();
  for (let i = 0; i < runs; i++) {
    const t = performance.now();
    const s = sharp(input).resize(w, h, { fit: 'fill' });
    await (output.endsWith('.png') ? s.png() : s.jpeg({ quality: q, chromaSubsampling: q >= 90 ? '4:4:4' : '4:2:0' }))
      .toFile(output);
    times.push(performance.now() - t);
  }
  const used = process.cpuUsage(cpu);
  times.sort((a, b) => a - b);
  console.log(times[runs >> 1].toFixed(1), ((used.user + used.system) / 1000 / runs).toFixed(0), hwm().toFixed(1), idle.toFixed(1));
})();
