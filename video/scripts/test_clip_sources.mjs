// These checks also run on a checkout without generated MP4s.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { build } from 'esbuild';
import { shots } from './clip_manifest.mjs';
import { timeline } from '../src/timeline.js';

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
  const modules = new Set();
  for (const [id, { section, renderer }] of Object.entries(shots)) {
    assert.ok(archive.has(`paper_results/${section}/data/video/${id}.mp4`), id);
    const file = `../paper_results/${section}/code/${renderer}`;
    if (renderer.endsWith('.sh')) execFileSync('bash', ['-n', file]);
    else modules.add(file);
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
