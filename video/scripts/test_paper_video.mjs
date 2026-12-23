import assert from 'node:assert/strict';
import { test } from 'node:test';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import {
  responseFrame,
  revealTime,
} from '../../paper_results/secVd_control_gain_optimization/code/pid_response_timing.js';
import { minutesToReturn } from '../../paper_results/secVg_parallel_rl/code/time_to_target_return.js';
import { project } from '../src/animate_safety_constraints.js';
import { shots } from './clip_manifest.mjs';
import { sequence, urls } from '../src/timeline.js';
import {
  iteration,
  parameterEnd,
  residualEnd,
} from '../../paper_results/secVa_system_identification/code/identification_iteration_timing.js';
import {
  trialTime,
  cut,
  regulation,
  tracking,
} from '../../paper_results/secVc_model_based_control/code/regulation_tracking_timing.js';
import {
  cycle,
  firstPushStep,
  openingStep,
  objectVisibility,
  previewOpacity,
} from '../../paper_results/secVf_sampling_based_mpc/code/replanning_timing.js';

test('The six-minute film uses valid clip ranges and closes on the title', () => {
  const { scenes, duration } = sequence();
  assert.equal(duration, 360);
  assert.equal(scenes[0].name, 'title');
  assert.equal(scenes.at(-1).name, 'credits');
  assert.equal(scenes[0].duration, scenes.at(-1).duration);
  assert.equal(new Set(scenes.map((x) => x.name)).size, scenes.length);
  assert.equal(new Set(urls).size, 3);
  assert.equal(urls[0], 'https://arxiv.org/abs/2608.06650');
  for (const scene of scenes) {
    assert.equal(sequence(scene.name).duration, scene.duration);
    for (const { id, x, y, w, h, start, duration } of scene.clips) {
      assert.ok(start >= 0 && duration > 0 && start + duration <= scene.duration, id);
      assert.ok(x >= 0 && y >= 0 && x + w <= 1920 && y + h <= 1080, id);
      assert.ok(duration <= shots[id].seconds, id);
    }
  }
});
test('Every clip decodes at its declared dimensions and duration', () => {
  for (const [id, { section, seconds, width, height }] of Object.entries(shots)) {
    const file = '../paper_results/' + section + '/data/video/' + id + '.mp4';
    const info = JSON.parse(
      execFileSync('ffprobe', [
        '-v',
        'error',
        '-count_frames',
        '-select_streams',
        'v:0',
        '-show_entries',
        'stream=nb_read_frames,duration,width,height',
        '-of',
        'json',
        file,
      ]),
    );
    const stream = info.streams[0];
    assert.equal(+stream.nb_read_frames, 24 * seconds, id);
    assert.equal(+stream.duration, seconds, id);
    assert.deepEqual([stream.width, stream.height], [width, height], id);
  }
});
test('Replanning accelerates and always stays within the archived trajectory', () => {
  let t = 0,
    i = 0;
  while (t < shots.mpc_replanning_cycle.seconds) {
    assert.ok(firstPushStep + i < 51);
    if (i > 0) assert.ok(cycle(i) <= cycle(i - 1));
    t += cycle(i++);
  }
  assert.ok(i > 5);
});
test('The GVS scene uses the executable example in query order', () => {
  const source = fs.readFileSync('scripts/query_gvs_model.py', 'utf8');
  const lines = source.slice(source.indexOf('robot = GVS.from_segments')).trim().split('\n');
  assert.equal(lines.length, 6);
  const scene = fs
    .readFileSync('src/animate_models_and_benchmarks.js', 'utf8')
    .split('function python(t)')[1];
  let index = 0;
  for (const line of lines) {
    index = scene.indexOf("'" + line + "'", index);
    assert.ok(index >= 0, line);
  }
});

test('Studio responses stop at the four labelled instants and use 3D errors', () => {
  const { gain } = JSON.parse(fs.readFileSync('assets/curves.json'));
  const errors = [0, 1, 2, 3].map((i) => {
    const start = revealTime(i);
    const end = responseFrame(start + 1, i);
    assert.equal(responseFrame(start, i), Math.max(0, i - 1) * 5);
    assert.equal(end * 20, i * 100);
    assert.equal(responseFrame(15, i), end);
    return Math.hypot(...gain.tips[end].map((v, j) => v - gain.target[j])).toFixed(1);
  });
  assert.deepEqual(errors, ['21.9', '15.8', '11.8', '8.7']);
});

test('Sequential projections prioritize the HOCBF when the nominal input violates it', () => {
  const nominal = project([0, 0], [-1, 0], -425);
  assert.deepEqual(nominal, [425, 0]);
  const corrected = project(nominal, [1, 1], 185);
  assert.deepEqual(corrected, [305, -120]);
  assert.equal(corrected[0] + corrected[1], 185);
  assert.ok(corrected[0] < 425);
  assert.deepEqual(project(nominal, [1, 1], 500), nominal);
});

test('The panoramic shot has continuous recorded data through the last frame at 5×', () => {
  const { q, ball } = JSON.parse(
    fs.readFileSync('../paper_results/secVg_parallel_rl/data/traj/video_intermediate.json'),
  );
  assert.equal(shots.parallel_ppo_flythrough_intermediate.options.strip, true);
  assert.equal(shots.parallel_ppo_flythrough_trained.options.strip, false);
  const frames = shots.parallel_ppo_flythrough_intermediate.seconds * 5 * 15 + 1;
  for (const [series, d] of [
    [q, 6],
    [ball, 3],
  ]) {
    assert.equal(series.length, frames);
    for (const batch of series) {
      assert.equal(batch.length, 16);
      assert.ok(batch.every((row) => row.length === d && row.every(Number.isFinite)));
    }
    assert.notDeepEqual(series[0], series.at(-1));
  }
});

test('All training times use the first crossing of the same mean return', () => {
  const { learning } = JSON.parse(fs.readFileSync('assets/curves.json'));
  const times = Object.values(learning).map(minutesToReturn);
  assert.deepEqual(times.map(Math.round), [96, 215, 18]);
  assert.equal(Math.round(times[1] / times[2]), 12);
  assert.equal(
    minutesToReturn([
      [0, 0],
      [10, 80],
      [15, 20],
      [20, 60],
    ]),
    7.5,
  );
});

test('Plots cover the reported ranges and use minutes', () => {
  const d = JSON.parse(fs.readFileSync('assets/curves.json'));
  assert.deepEqual(d.rmse, [49.8, 19.3, 6.9]);
  assert.equal(d.fit_trace.length, 300);
  assert.ok(d.fit_trace.every(Number.isFinite));
  assert.ok(d.fit_trace.at(-1) < d.fit_trace[0]);
  assert.equal(d.fitted.toFixed(1), '6.6');
  assert.equal(d.throughput.at(-1), 679.7);
  assert.equal(d.reverse.pcs.state_jacrev.toFixed(1), '19.0');
  assert.equal(d.reverse.gvs.state_jacrev.toFixed(1), '26.9');
  assert.equal(d.reverse.pcs.rollout_gradient.toFixed(2), '1.84');
  assert.equal(d.reverse.gvs.rollout_gradient.toFixed(2), '1.41');
  assert.deepEqual(d.gain.steps, [0, 1, 4, 15, 99]);
  assert.deepEqual(d.minutes, [0, 3, 6, 10, 20]);
  assert.deepEqual(
    Object.values(d.learning).map((v) => Math.round(v.at(-1)[0])),
    [422, 679, 51],
  );
});

test('Execution speedups use the recorded paired samples for one PCS query', () => {
  const data = JSON.parse(
    fs.readFileSync(
      '../paper_results/secIV_model_evaluation/data/pcs_dynamics_jit_and_cuda_graph_3975wx_rtx3090.json',
    ),
  );
  assert.equal(data.query, 'PCS.dynamics_terms');
  assert.equal(data.segments, 2);
  assert.equal(data.precision, 'float64');
  for (const pair of [data.jit, data.capture]) {
    const medians = [pair.baseline_us, pair.optimized_us].map((samples) => {
      assert.equal(samples.length, 101);
      assert.ok(samples.every((v) => Number.isFinite(v) && v > 0));
      return samples.sort((a, b) => a - b)[50];
    });
    assert.deepEqual(medians, pair.median_us);
    assert.equal(pair.speedup, medians[0] / medians[1]);
    assert.equal(pair.max_abs_error, 0);
  }
  assert.ok(data.capture.max_abs_error_vs_jax < 1e-11);
});

test('Identification windows end on the plotted iteration and never run backward', () => {
  const data = JSON.parse(fs.readFileSync('assets/curves.json'));
  assert.deepEqual([parameterEnd, residualEnd], [70, 100]);
  for (const [k, duration, end, trace] of [
    [0, 9, parameterEnd, data.identify],
    [1, 10, residualEnd, data.fit_trace],
  ]) {
    assert.ok(end < trace.length);
    assert.equal(iteration(k, 0), 0);
    let last = 0;
    for (let frame = 0; frame < duration * 30; frame++) {
      const value = iteration(k, frame / 30);
      assert.ok(last <= value && value <= end);
      last = value;
    }
    assert.equal(last, end);
  }
});

test('Controller comparison plays the two recorded excerpts in real time', () => {
  const { duration, scenes } = sequence('setpoint');
  assert.deepEqual(regulation, [1, 8]);
  assert.deepEqual(tracking, [20, 28]);
  assert.equal(cut, 7);
  assert.equal(duration, 15);
  assert.equal(scenes[0].clips[0].duration, duration);
  for (const fps of [24, 30]) {
    for (let frame = 0; frame < duration * fps; frame++) {
      const t = frame / fps;
      assert.ok(Math.abs(trialTime(t) - (t < 7 ? 1 + t : 20 + (t - 7))) < 1e-10);
    }
  }
  const { ky } = JSON.parse(fs.readFileSync('assets/curves.json'));
  const ref = ky.slice(30, 241).map((row) => row[0]);
  assert.deepEqual(
    ref.filter((v, i) => i > 0 && v !== ref[i - 1]),
    [14, -14],
  );
  assert.equal(ky.length, 901);
});

test('Planning excerpts use the same rollout data and preserve separate executed trials', () => {
  const clips = sequence('teaser').scenes[0].clips;
  const intro = clips[1];
  for (const { y, h } of clips) assert.deepEqual([y, h], [intro.y, intro.h]);
  assert.equal(shots[intro.id].width * intro.h, shots[intro.id].height * intro.w);
  assert.equal(openingStep(0), 4);
  assert.equal(openingStep(intro.duration), 38);
  assert.ok(openingStep(0) < firstPushStep && firstPushStep < openingStep(intro.duration));
  const [cycle, box, cylinder] = sequence('planning').scenes[0].clips;
  assert.equal(cycle.start, 0);
  assert.equal(cycle.duration, box.start);
  assert.equal(previewOpacity.length, 3);
  for (const [i, opacity] of previewOpacity.entries()) {
    assert.ok(opacity > 0 && opacity < (previewOpacity[i - 1] ?? 1));
  }
  assert.equal(intro.id, 'mpc_box_push_preview');
  assert.equal(shots[intro.id].data, shots[cycle.id].data);
  assert.deepEqual(
    [cycle.id, box.id, cylinder.id],
    ['mpc_replanning_cycle', 'mpc_box_push', 'mpc_cylinder_push'],
  );
  const plans = [intro, cycle, box, cylinder].map(({ id }) => shots[id]);
  for (const plan of plans) assert.equal(plan.renderer, 'render_receding_horizon_pushes.js');
  assert.deepEqual(
    plans.map((plan) => plan.options),
    [
      { object: 'box', view: 'preview' },
      { object: 'box', view: 'replanning' },
      { object: 'box', view: 'full' },
      { object: 'cylinder', view: 'full' },
    ],
  );
});

test('Predicted objects fade in only as the silhouettes separate', () => {
  const current = [0, 0, 0];
  const pixel = 0.001;
  for (const shape of ['box', 'cylinder']) {
    const at = (pixels) => objectVisibility(shape, current, [pixels * pixel, 0, 0], pixel);
    assert.equal(at(0), 0);
    assert.equal(at(0.4), 0);
    assert.equal(at(1.25), 0.5);
    assert.equal(at(2), 1);
    assert.ok(at(0.8) < at(1.5));
  }
  // Rotation changes a box's footprint unless it is a multiple of 90 degrees.
  assert.equal(objectVisibility('box', current, [0, 0, Math.PI / 2], pixel), 0);
  assert.equal(objectVisibility('box', current, [0, 0, 0.1], pixel), 1);
  assert.equal(objectVisibility('cylinder', current, [0, 0, 0.1], pixel), 0);
});
