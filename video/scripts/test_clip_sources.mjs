// These checks also run on a checkout without generated MP4s.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { build } from 'esbuild';
import { shots } from './clip_manifest.mjs';
import { sequence, timeline } from '../src/timeline.js';

test('README scene IDs and start times follow the film timeline', () => {
  const guide = fs.readFileSync('README.md', 'utf8');
  const rows = [...guide.matchAll(/^\| (\d+):(\d{2}) \| `(\w+)` \|/gm)];
  const listed = rows.map(([, minutes, seconds, name]) => ({
    name,
    start: 60 * Number(minutes) + Number(seconds),
  }));
  assert.deepEqual(
    listed,
    sequence().scenes.map(({ name, start }) => ({ name, start })),
  );
});

test('Every clip in the timeline has a renderer and an archive entry', async () => {
  const used = new Set(timeline.flatMap((scene) => scene.clips.map(({ id }) => id)));
  assert.deepEqual(new Set(Object.keys(shots)), used);
  const archive = new Set(
    fs
      .readFileSync('clips.sha256', 'utf8')
      .trim()
      .split('\n')
      .map((line) => line.split(/\s+/).at(-1)),
  );
  assert.equal(archive.size, used.size);
  const index = fs.readFileSync('SOURCES.md', 'utf8');
  const modules = new Set();
  for (const [id, { section, renderer }] of Object.entries(shots)) {
    assert.match(id, /^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$/);
    assert.ok(index.includes('`' + id + '.mp4`'), id);
    assert.ok(archive.has(`paper_results/${section}/data/video/${id}.mp4`), id);
    const file = `../paper_results/${section}/code/${renderer}`;
    if (renderer.endsWith('.sh')) {
      execFileSync('bash', ['-n', file]);
      assert.ok(fs.readFileSync(file, 'utf8').includes('/data/video/' + id + '.mp4'), id);
    } else modules.add(file);
  }
  // Resolve imports and the setup entry point without launching Chrome.
  await build({
    stdin: {
      contents: [...modules]
        .map((file, i) => `export { setup as render${i} } from '${file}';`)
        .join('\n'),
      resolveDir: process.cwd(),
    },
    format: 'esm',
    bundle: true,
    write: false,
    nodePaths: [path.resolve('node_modules')],
  });
});

test('The CPU bars compare the recorded SoRoSim and SoRoMoX times', () => {
  const { cases } = JSON.parse(
    fs.readFileSync(
      '../paper_results/secIVa_benchmarking_sequential_cpu/data/benchmark_cpu_runtime.json',
    ),
  );
  const { cpu_speedup } = JSON.parse(fs.readFileSync('assets/curves.json'));
  const ratios = ['planar_pcs', 'spatial_pcs', 'complex_gvs', 'tendon_driven_gvs'].map((name) => {
    const row = cases.find((entry) => entry.case === name);
    return Number((row.sorosim_s / row.soromox_s).toFixed(1));
  });
  assert.deepEqual(cpu_speedup, ratios);
});
