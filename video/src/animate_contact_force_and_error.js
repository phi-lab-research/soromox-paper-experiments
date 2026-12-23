import { blue, gray, orange, sat } from './drawing.js';
import D from '../assets/curves.json';
import { safety } from './animate_safety_constraints.js';

export function contact(g, t) {
  const { roman, legend, chart, note, header } = g;
  header(
    'Application Case Studies     /     Safety-constrained control',
    t < 10
      ? 'Safety-constrained control by sequential projection'
      : 'Contact force and tip tracking error',
  );
  if (t < 10) return safety(g, t);
  const u = t - 10;
  roman('HOCLF', 324, 216, 44, blue);
  roman('HOCLF + HOCBF', 841, 216, 44, '#c43b16');
  ['force', 'distance'].forEach((key, i) => {
    const lines = [
      [D.contact.without[key], blue],
      [D.contact.with[key], orange],
    ];
    const area = { x: 1238, y: 270 + 370 * i, w: 548, h: 182 };
    const limit = 5;
    const yt = i ? [0, 60, 120] : [0, limit, 20, 35];
    if (i === 0) legend('5 N limit', 1590, 224, gray, [8, 7]);
    chart({
      ...area,
      upperLimit: i === 0 ? limit : undefined,
      title: ['Peak contact force (N)', 'Distance to target (mm)'][i],
      xt: [0, 2, 4, 6, 8],
      yt,
      label: 'Time (s)',
      until: 8 * sat(u / 10),
      lines,
    });
  });
  note(
    u < 5
      ? 'The contact force limit is 5 N.'
      : 'Peak force falls from 33.61 to 4.99 N. The final goal error increases to 30.06 mm.',
  );
}
