import { symbol } from './symbols.js';
export const paper = '#ffffff',
  ink = '#152637',
  gray = '#455D70',
  line = '#CAD5DC',
  blue = '#006BA6',
  orange = '#F1552E',
  green = '#0EAD69',
  gold = '#FFBC42',
  purple = '#7B2CBF';
const tau = 2 * Math.PI,
  sat = (x) => Math.max(0, Math.min(x, 1));
export function drawing(c) {
  function math(key, x, y, size = 48) {
    const img = document.getElementById('tex-' + key);
    if (!img.complete || !img.naturalWidth) return;
    const w = (Number(img.dataset.w) * size) / 9.96264,
      h = (Number(img.dataset.h) * size) / 9.96264;
    c.drawImage(img, x - w / 2, y - h / 2, w, h);
  }
  const text = (s, x, y, size, color = ink, style = '500', align = 'center') => {
    c.fillStyle = color;
    c.textAlign = align;
    c.textBaseline = 'middle';
    c.font =
      style === 'roman'
        ? size + 'px Roman,serif'
        : style === 'mono'
          ? '500 ' + size + 'px Mono,monospace'
          : style + ' ' + size + 'px Plex,Arial';
    c.fillText(s, x, y);
  };
  const path = (points, color, w = 3, dash = []) => {
    c.beginPath();
    for (const [x, y] of points) c.lineTo(x, y);
    c.strokeStyle = color;
    c.lineWidth = w;
    c.setLineDash(dash);
    c.stroke();
    c.setLineDash([]);
  };
  const ellipse = (x, y, r, v, fill) => {
    c.beginPath();
    c.ellipse(x, y, r, v, 0, 0, tau);
    c.fillStyle = fill;
    c.fill();
  };
  const rect = (x, y, w, h, col, r = 0) => {
    c.fillStyle = col;
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    c.fill();
  };
  const layer = (alpha, x, y, draw) => {
    if (alpha <= 0) return;
    c.save();
    c.globalAlpha *= alpha;
    c.translate(x, y);
    draw();
    c.restore();
  };
  const ramp = (a, b, stops) => {
    const g = c.createLinearGradient(a, 0, b, 0);
    stops.forEach((col, i) => g.addColorStop(i / (stops.length - 1), col));
    return g;
  };
  function base(x, y) {
    layer(1, x, y + 16, () => {
      c.scale(1.15, 0.16);
      const shadow = c.createRadialGradient(0, 0, 0, 0, 0, 127);
      shadow.addColorStop(0, '#272a2e66');
      shadow.addColorStop(0.5, '#272a2e1f');
      shadow.addColorStop(1, '#272a2e00');
      ellipse(0, 0, 127, 127, shadow);
    });
    ellipse(x, y + 10, 64, 14, '#1c2836');
    rect(
      x - 64,
      y - 9,
      128,
      19,
      ramp(x - 64, x + 64, ['#202124', '#46474a', '#33363b', '#242628']),
    );
    ellipse(x, y - 9, 64, 14, '#55565a');
    ellipse(x, y - 10, 49, 10, '#343638');
    for (const s of [-1, 1]) ellipse(x + 53 * s, y - 8, 4, 2.6, '#c3cbd0');
  }
  // Planar schematics. Integrate the tangent at equal arc length increments.
  function backbone(k, b) {
    let x = 0,
      y = 0;
    const a = [[x, y]];
    for (let i = 0; i < 96; i++) {
      const s = (i + 0.5) / 96;
      const theta =
        b *
        [
          s < 0.5 ? -0.1 : 1.12,
          s < 0.5 ? 1.84 * s : 0.92 - 0.88 * (s - 0.5),
          0.47 * (1 - Math.cos(Math.PI * s)) - 0.66 * Math.sin(tau * s),
        ][k];
      x += 3.18 * Math.sin(theta);
      y -= 3.18 * Math.cos(theta);
      a.push([x, y]);
    }
    return a;
  }
  function rod(k, b, age = Infinity) {
    const a = backbone(k, b);
    const surface = k === 0 ? 1 : 0.36 * sat((age - 3) / 2) + 0.64 * sat((age - 11) / 2);
    if (age < 13) {
      for (let j = 1; j <= 5; j++) {
        const previous = 0.98 * Math.sin(Math.max(0, age - 1 - 0.22 * j) * 0.62) ** 2;
        layer((6 - j) * 0.065 * sat((13 - age) / 2), 0, 0, () =>
          path(backbone(k, previous), blue, 4),
        );
      }
    }
    base(0, 8);
    layer(surface, 0, 0, () => {
      if (k === 0) {
        for (const i of [0, 48]) {
          const [x, y] = a[i],
            [u, v] = a[i + 48];
          layer(1, x, y, () => {
            c.rotate(Math.atan2(u - x, y - v));
            rect(
              -27,
              -153,
              54,
              154,
              ramp(-27, 27, ['#a83a22', '#d64b2c', '#ed5932', '#f06543', '#cb4d32']),
              9,
            );
          });
          ellipse(x, y, 36, 36, '#243849');
          ellipse(x, y, 28, 28, '#60717f');
          ellipse(x, y, 20, 20, ink);
          ellipse(x, y, 10, 10, '#cdd8de');
        }
      } else {
        // Build a tube from successive offset contours to keep shading normal to the rod.
        const strip = (i, d) => {
          let [x, y] = a[i],
            u = a[Math.min(i + 1, 96)],
            v = a[Math.max(i - 1, 0)];
          const angle = Math.atan2(u[0] - v[0], v[1] - u[1]);
          return [x + d * Math.cos(angle), y + d * Math.sin(angle)];
        };
        for (let j = 0; j < 48; j++) {
          const d = -34 + (j * 68) / 48;
          // Diffuse highlight on the curved surface under the studio key light.
          const angle = Math.asin((j + 0.5) / 24 - 1);
          const shade = Math.max(0, Math.cos(angle - 0.42));
          c.fillStyle =
            'rgb(' +
            [166 + 74 * shade, 57 + 38 * shade, 33 + 27 * shade].map(Math.round).join(',') +
            ')';
          c.beginPath();
          for (let i = 0; i <= 96; i++) c.lineTo(...strip(i, d));
          for (let i = 96; i >= 0; i--) c.lineTo(...strip(i, d + 2.6));
          c.fill();
        }
        if (k === 1) path([strip(48, -34), strip(48, 34)], '#33363b', 8);
        path([strip(96, -33), strip(96, 34)], ink, 8);
      }
    });
    if (k && surface < 1)
      layer(sat((1 - surface) * 2), 0, 0, () => {
        path(a.slice(0, 2 + Math.floor(95 * sat(age / 0.9))), blue, 6);
        if (k === 1 && age > 1)
          for (const i of [0, 48, 96]) {
            const [x, y] = a[i],
              [u, v] = a[Math.min(i + 1, 96)],
              [r, s] = a[Math.max(i - 1, 0)];
            layer(sat(age - 1), x, y, () => {
              c.rotate(Math.atan2(u - r, s - v));
              path(
                [
                  [-32, 0],
                  [32, 0],
                ],
                ink,
                4,
              );
              path(
                [
                  [0, 0],
                  [0, -26],
                ],
                blue,
                4,
              );
              ellipse(0, 0, 6, 6, ink);
            });
          }
      });
  }

  // Stroke a moving signal along the actual path, including feedback corners.
  function arrow(points, p = 1, col = blue, dashed = false) {
    const lengths = points
      .slice(1)
      .map(([x, y], i) => Math.hypot(x - points[i][0], y - points[i][1]));
    let left = sat(p) * lengths.reduce((a, b) => a + b, 0);
    path(points, line, 3);
    for (let i = 0; i < lengths.length; i++) {
      const a = points[i],
        b = points[i + 1],
        f = sat(left / lengths[i]),
        x = a[0] + (b[0] - a[0]) * f,
        y = a[1] + (b[1] - a[1]) * f;
      if (f > 0) path([a, [x, y]], col, 4, dashed ? [12, 8] : []);
      if (f > 0 && (f < 1 || i === lengths.length - 1))
        layer(1, x, y, () => {
          c.rotate(Math.atan2(b[1] - a[1], b[0] - a[0]));
          path(
            [
              [-14, -8],
              [0, 0],
              [-14, 8],
            ],
            col,
            4,
          );
        });
      left -= lengths[i];
    }
  }
  function node(label, x, y, w, active = false, size = 33, col = blue, h = 100) {
    rect(x - w / 2, y - h / 2, w, h, active ? col : line, 4);
    rect(x - w / 2 + 2, y - h / 2 + 2, w - 4, h - 4, active ? '#eff6fa' : paper, 3);
    if (!label) return;
    const lines = label.split('|');
    lines.forEach((s, i) =>
      text(s, x, y + (i - (lines.length - 1) / 2) * (size + 5), size, active ? col : ink),
    );
  }
  function icon(kind, x, y, t, scale = 1) {
    layer(1, x, y, () => {
      c.scale(scale, scale);
      symbol({ path, ellipse, rect, blue, orange, green, ink, gray, gold, purple }, kind, t);
    });
  }
  function flow(
    names,
    t,
    {
      x = 110,
      y = 425,
      width = 1700,
      period = 1,
      loop = '',
      reverse = false,
      size = 34,
      h = 112,
      gap = 98,
      feedbackIndex = 0,
      icons = [],
    } = {},
  ) {
    const n = names.length,
      w = (width - gap * (n - 1)) / n;
    const u = t / period;
    names.forEach((name, i) => {
      const a = x + i * (w + gap);
      const center = a + w / 2,
        active = i === Math.floor(u) % n;
      if (icons.length) {
        const small = h < 160;
        const color = icons[i] === 'constraint' ? purple : blue;
        node('', center, y, w, active, size, color, h);
        const clock = ['shapes', 'plan'].includes(icons[i]) ? u : Math.max(0, u - i);
        icon(icons[i], center, y - (small ? 20 : 32), clock, small ? 0.65 : 1);
        const lines = name.split('|');
        lines.forEach((s, j) =>
          text(
            s,
            center,
            y + (small ? 34 : 50) + (j - (lines.length - 1) / 2) * (size + 3),
            size,
            ink,
          ),
        );
      } else node(name, center, y, w, active, size, blue, h);
      if (i < n - 1)
        arrow(
          [
            [a + w, y],
            [a + w + gap - 5, y],
          ],
          u - i,
        );
    });
    if (loop) {
      const a = x + w / 2 + feedbackIndex * (w + gap),
        b = x + width - w / 2,
        v = y + h / 2;
      arrow(
        [
          [b, v],
          [b, v + 116],
          [a, v + 116],
          [a, v + 4],
        ],
        u - n + 1,
        reverse ? orange : blue,
        reverse,
      );
      text(loop, (a + b) / 2, v + 77, size - 1, reverse ? '#be3914' : blue);
    }
  }
  function chart({
    x,
    y,
    w,
    h,
    title,
    xt,
    yt,
    label,
    lines,
    until = xt.at(-1),
    cursor = false,
    upperLimit,
    format = String,
  }) {
    const px = (v) => x + (w * (v - xt[0])) / (xt.at(-1) - xt[0]),
      py = (v) => y + h - (h * (v - yt[0])) / (yt.at(-1) - yt[0]);
    text(title, x, y - 46, 32, ink, '500', 'left');
    if (upperLimit !== undefined) rect(x, y, w, py(upperLimit) - y, '#fbe0e0');
    for (const v of yt) {
      const ty = py(v);
      path(
        [
          [x, ty],
          [x + w, ty],
        ],
        line,
        1.6,
      );
      text(String(v), x - 18, ty, 26, gray, '500', 'right');
    }
    if (upperLimit !== undefined)
      path(
        [
          [x, py(upperLimit)],
          [x + w, py(upperLimit)],
        ],
        gray,
        3,
        [8, 7],
      );
    for (const v of xt) text(format(v), px(v), y + h + 28, 26, gray);
    text(label, x + w / 2, y + h + 75, 30, gray);
    c.save();
    c.beginPath();
    c.rect(x - 8, y - 9, w + 16, h + 18);
    c.clip();
    for (const [series, col, dash = [], weight = 5] of lines) {
      const pts = [];
      for (let j = 0; j < series.length; j++) {
        const [a, b] = Array.isArray(series[j])
          ? series[j]
          : [xt[0] + (j / (series.length - 1)) * (xt.at(-1) - xt[0]), series[j]];
        if (a > until) {
          // Continue to the clock cursor along the displayed polyline. This
          // also draws sparse series such as the constant force limit.
          const prev = pts.at(-1);
          if (prev && px(until) > prev[0]) {
            const fraction = (px(until) - prev[0]) / (px(a) - prev[0]);
            pts.push([px(until), prev[1] + fraction * (py(b) - prev[1])]);
          }
          break;
        }
        pts.push([px(a), py(b)]);
      }
      if (pts.length > 1) path(pts, col, weight, dash);
      if (pts.length && until < xt.at(-1) && !dash.length) ellipse(...pts.at(-1), 7, 7, col);
    }
    c.restore();
    if (cursor)
      path(
        [
          [px(until), y],
          [px(until), y + h],
        ],
        gray,
        2,
        [6, 6],
      );
  }
  function legend(s, x, y, col, dash = []) {
    path(
      [
        [x, y],
        [x + 62, y],
      ],
      col,
      5,
      dash,
    );
    text(s, x + 78, y, 30, col, '500', 'left');
  }
  function logo(id, x, y, w, h) {
    const image = document.getElementById(id);
    if (!image.naturalWidth) return;
    const r = Math.min(w / image.naturalWidth, h / image.naturalHeight),
      a = image.naturalWidth * r,
      b = image.naturalHeight * r;
    c.drawImage(image, x - a / 2, y - b / 2, a, b);
  }
  const roman = (s, x, y, n = 50, col = ink) => text(s, x, y, n, col, 'roman');
  function header(section, name) {
    text(section.toUpperCase(), 76, 53, 27, gray, '600', 'left');
    text(name, 74, 116, 60, ink, 'roman', 'left');
    logo('soromox', 1770, 82, 185, 126);
    path(
      [
        [74, 161],
        [1846, 161],
      ],
      line,
      2,
    );
  }
  function note(s) {
    path(
      [
        [76, 963],
        [1844, 963],
      ],
      line,
      2,
    );
    text(s, 960, 1017, 36, ink);
  }
  return {
    math,
    icon,
    polygon(points, color) {
      c.beginPath();
      for (const [x, y] of points) c.lineTo(x, y);
      c.closePath();
      c.fillStyle = color;
      c.fill();
    },
    sector(x, y, r, start, end, color) {
      c.beginPath();
      c.moveTo(x, y);
      c.arc(x, y, r, start, end);
      c.closePath();
      c.fillStyle = color;
      c.fill();
    },
    miniature: (x, y, k, bend) =>
      layer(1, x, y, () => {
        c.scale(0.75, 0.75);
        rod(k, bend);
      }),
    text,
    path,
    ellipse,
    rect,
    layer,
    rod,
    arrow,
    node,
    flow,
    chart,
    legend,
    logo,
    roman,
    header,
    note,
  };
}
export { sat };

export const phase = (u, arr) => arr.filter((cut) => u >= cut).length;
