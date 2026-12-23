// Exercise arbitrary seeks through the same GSAP timeline used for frame capture.
import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';
import { sequence } from '../src/timeline.js';
const browser = await chromium.launch({
  channel: process.env.CHROME ? undefined : 'chrome',
  executablePath: process.env.CHROME,
});
try {
  const problems = new Set();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  page.on('pageerror', (e) => problems.add(e.message));
  await page.addInitScript(() => {
    const image = CanvasRenderingContext2D.prototype.drawImage;
    CanvasRenderingContext2D.prototype.drawImage = function (el, x, y, w, h, ...args) {
      if (el.id?.startsWith('tex-') && this.globalAlpha > 0.6) {
        if (!el.complete || !el.naturalWidth) throw Error('Equation missing ' + el.id);
        const { e, f } = this.getTransform();
        window.bounds.push({
          s: el.id,
          left: x + e,
          right: x + e + w,
          top: y + f,
          bottom: y + f + h,
        });
      }
      return image.call(this, el, x, y, w, h, ...args);
    };
    const fill = CanvasRenderingContext2D.prototype.fillText;
    window.bounds = [];
    CanvasRenderingContext2D.prototype.fillText = function (s, x, y, ...opts) {
      const m = this.measureText(s);
      const { e, f } = this.getTransform();
      if (this.globalAlpha > 0.6)
        window.bounds.push({
          s,
          left: e + x - m.actualBoundingBoxLeft,
          right: e + x + m.actualBoundingBoxRight,
          top: f + y - m.actualBoundingBoxAscent,
          bottom: f + y + m.actualBoundingBoxDescent,
        });
      return fill.call(this, s, x, y, ...opts);
    };
  });
  const key = process.argv[2];
  const { scenes, duration } = sequence(key);
  await page.goto(new URL('../build/' + (key || 'project') + '/index.html', import.meta.url).href);
  await page.evaluate(() => document.fonts.ready);
  const length = await page.evaluate(() => window.__timelines.soromoxFilm.duration());
  assert.equal(length, duration);
  for (const s of scenes) {
    const errors = await page.evaluate(({ start, duration }) => {
      const messages = new Set();
      for (let t = 0.5; t < duration; t += 0.5) {
        window.bounds = [];
        window.__timelines.soromoxFilm.seek(start + t, false);
        for (const [i, a] of window.bounds.entries()) {
          if (a.left < 20 || a.right > 1900 || a.top < 0 || a.bottom > 1080)
            messages.add('Text outside frame: ' + a.s);
          for (const b of window.bounds.slice(0, i)) {
            if (
              Math.min(a.right, b.right) > Math.max(a.left, b.left) &&
              Math.min(a.bottom, b.bottom) > Math.max(a.top, b.top)
            )
              messages.add('Overlap: ' + a.s + ' / ' + b.s);
          }
        }
      }
      return [...messages];
    }, s);
    for (const error of errors) problems.add(s.name + ' ' + error);
  }
  assert.deepEqual([...problems], []);
  console.log('Verified ' + duration + ' seconds of animation and text bounds.');
} finally {
  await browser.close();
}
