import {
  trialTime,
  regulation,
  tracking as trajectory,
  cut,
} from '../../paper_results/secVc_model_based_control/code/regulation_tracking_timing.js';
import { blue, ink, gray, green, line, paper, sat } from './drawing.js';
import D from '../assets/curves.json';

export function setpoint(g) {
  const { logo, roman, math, path, text, ellipse, arrow, rect, note, layer, chart, legend } = g;
  const colors = ['#854567', blue, '#c8481e'];
  const target = '#00785a';
  const samples = ([a, b]) => D.ky.slice(30 * a, 30 * b + 1);
  const setpoints = samples(regulation);
  const trackingSamples = samples(trajectory);
  // Preserve vertical steps rather than ramping a sample before the change.
  const reference = setpoints.flatMap(([v], i) => {
    const time = regulation[0] + i / 30;
    return i > 0 && setpoints[i - 1][0] !== v
      ? [
          [time, setpoints[i - 1][0]],
          [time, v],
        ]
      : [[time, v]];
  });
  const series = [2, 3, 5, 0].map((i, j) => [
    i === 0 ? reference : setpoints.map((row) => row[i]),
    j === 3 ? target : colors[j],
    j === 3 ? [10, 7] : [],
    j === 3 ? 3 : 5,
  ]);
  // Plot the signed error so a trajectory on top of the reference stays visible.
  const errors = [2, 3, 5].map((i, j) => [
    trackingSamples.map((row) => row[0] - row[i]),
    colors[j],
    [],
    5,
  ]);
  function block(x, y, w, key, size, model) {
    rect(x - w / 2, y - 30, w, 60, model ? blue : '#8495a2', 4);
    rect(x - w / 2 + 2, y - 28, w - 4, 56, model ? '#eff7fb' : paper, 3);
    math(key, x, y, size);
  }
  return (t) => {
    const time = trialTime(t);
    const tracking = t >= cut;
    text('APPLICATION CASE STUDIES     /     MODEL-BASED CONTROL', 76, 30, 25, gray, '600', 'left');
    text(
      tracking
        ? 'Trajectory tracking in configuration space'
        : 'Setpoint regulation in configuration space',
      74,
      83,
      55,
      ink,
      'roman',
      'left',
    );
    logo('soromox', 1770, 61, 164, 98);
    path(
      [
        [74, 122],
        [1846, 122],
      ],
      line,
      2,
    );
    for (const x of [656, 1264])
      path(
        [
          [x, 144],
          [x, 322],
        ],
        line,
        2,
      );
    [352, 960, 1568].forEach((x, j) => {
      const s = time % 3;
      const a = sat((t - 0.2) / 0.6);
      const click = tracking ? (time - 15) % 1 : sat((s - 0.04) / 0.8);
      const column = colors[j];
      roman(['PID feedback', 'Potential compensation', 'Computed torque'][j], x, 157, 40, column);
      const y = 217;
      const end = x + 201;
      const w = j === 2 ? 336 : 208;
      const center = x - 20;
      const left = center - w / 2;
      math('eq', x - 246, y, 34);
      arrow(
        [
          [x - 215, y],
          [left - 4, y],
        ],
        a,
        ink,
      );
      const dynamic = j === 2 && tracking;
      block(
        center,
        y,
        w,
        dynamic ? 'ctTracking' : j === 2 ? 'ctGain' : 'pid',
        dynamic ? 28 : j === 2 ? 36 : 38,
        j === 2,
      );
      const start = center + w / 2;
      if (j === 0) {
        arrow(
          [
            [start + 1, y],
            [end + 3, y],
          ],
          a,
          ink,
        );
        text('Feedback only', x - 15, 293, 32, gray);
      } else {
        arrow(
          [
            [start + 2, y],
            [end - 22, y],
          ],
          a,
          ink,
        );
        const u = sat((t - (j === 1 ? 0.65 : 1.3)) / 0.7);
        const b = j === 1 ? 269 : 364;
        const cx = j === 1 ? x - 18 : x - 9;
        layer(u, 0, 0, () => {
          math(j === 1 ? 'qd' : 'qv', x - 246, 297, 31);
          arrow(
            [
              [x - 211, 297],
              [cx - b / 2 - 4, 297],
            ],
            1,
            j === 1 ? green : blue,
          );
          block(cx, 297, b, j === 1 ? 'pc' : 'ctBias', j === 1 ? 35 : 26, true);
          arrow(
            [
              [cx + b / 2, 297],
              [end, 297],
              [end, y + 23],
            ],
            1,
          );
          const progress = click * (end - cx - b / 2 + 57);
          if (click > 0 && click < 1)
            ellipse(
              Math.min(end, cx + b / 2 + progress),
              297 - Math.max(0, progress - (end - cx - b / 2)),
              6,
              6,
              blue,
            );
        });
        ellipse(end, y, 21, 21, ink);
        ellipse(end, y, 18, 18, paper);
        path(
          [
            [end - 10, y],
            [end + 10, y],
          ],
          ink,
          3,
        );
        path(
          [
            [end, y - 10],
            [end, y + 10],
          ],
          ink,
          3,
        );
        arrow(
          [
            [end + 21, y],
            [end + 57, y],
          ],
          a,
          ink,
        );
      }
      math('u', end + (j ? 80 : 28), y, 35);
      rect(x - 304, 347, 608, 5, column);
    });
    for (const x of [656, 1264]) rect(x - 5, 347, 10, 385, paper);
    // Dip the motion panels to white across the jump between recorded windows.
    layer(1 - sat(Math.abs(t - cut) / 0.14), 0, 0, () => rect(48, 352, 1824, 380, paper));
    chart({
      x: 157,
      y: 822,
      w: 1628,
      h: 94,
      title: tracking ? 'Tracking error' : 'Bending curvature',
      xt: tracking ? [20, 22, 24, 26, 28] : [1, 2, 3, 4, 5, 6, 7, 8],
      yt: tracking ? [-5, 0, 5] : [-16, 0, 16],
      label: '',
      until: time,
      lines: tracking ? errors : series,
      cursor: true,
    });
    math(tracking ? 'trackingError' : 'curvatureY', 544, 776, 32);
    if (!tracking) legend('Reference', 1070, 776, target, [10, 7]);
    else {
      for (const [j, label] of ['PID', 'Potential compensation', 'Computed torque'].entries())
        legend(label, [727, 878, 1306][j], 776, colors[j]);
    }
    text('Time (s)', 1785, 776, 30, gray, '500', 'right');
    note(
      t < 2.2
        ? 'PID feedback responds to the strain error.'
        : t < 4.6
          ? 'Potential compensation adds gravity and elasticity at the desired configuration.'
          : t < cut
            ? 'Computed torque compensates for the dynamics at the measured state.'
            : t < 10.8
              ? 'For a moving reference, computed torque also uses the desired acceleration.'
              : 'Full tracking RMSE is 2.549 rad/m for potential compensation and 0.00531 rad/m for computed torque.',
    );
  };
}
