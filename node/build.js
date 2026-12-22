'use strict';
// Builds the native half and puts it next to index.js. Arguments go to cargo, such as
// `npm run build -- --features avif`.
const { execFileSync } = require('node:child_process');
const { copyFileSync, renameSync } = require('node:fs');
const path = require('node:path');

const args = ['build', '--release', '--locked', '--message-format=json-render-diagnostics', ...process.argv.slice(2)];
const out = execFileSync('cargo', args, {
  cwd: __dirname,
  stdio: ['ignore', 'pipe', 'inherit'],
  maxBuffer: 1 << 28,
  encoding: 'utf8',
});
const built = out
  .split('\n')
  .filter(Boolean)
  .map((line) => JSON.parse(line))
  .filter((m) => m.reason === 'compiler-artifact' && m.target.kind.includes('cdylib'))
  .at(-1);
const library = built.filenames.find((f) => /\.(so|dylib|dll)$/.test(f));
// Replacing the file in place would crash a process that has it loaded.
const target = path.join(__dirname, 'btrimg.node');
copyFileSync(library, `${target}.new`);
renameSync(`${target}.new`, target);
