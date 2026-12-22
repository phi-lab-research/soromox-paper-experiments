// Browser renders geometry only. All on-screen text and plots are in HyperFrames.
import { chromium } from 'playwright-core';
import fs from 'node:fs';
import path from 'node:path';
import { once } from 'node:events';
import { spawn } from 'node:child_process';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { shots } from './shots.mjs';
process.chdir(fileURLToPath(new URL('..', import.meta.url)));
const browser = await chromium.launch({
  channel: process.env.CHROME ? undefined : 'chrome',
  executablePath: process.env.CHROME,
  args: ['--enable-unsafe-swiftshader'],
});
try {
  for (const id of process.argv.length > 2 ? process.argv.slice(2) : Object.keys(shots)) {
    if (!Object.hasOwn(shots, id)) throw Error('Unknown shot ' + id);
    const { section, src, data, width: w, height: h, seconds } = shots[id];
    if (id === 'batching') {
      console.log(
        'Generate batching with paper_results/' +
          section +
          '/code/' +
          src +
          '.py on a Newton RTX host.',
      );
      continue;
    }
    const showFranka = src === 'video_planning';
    const page = await browser.newPage();
    page.on('pageerror', (e) => console.error(e));
    page.on('console', (m) => {
      if (m.type() === 'error') console.log(m.text());
    });
    const bundle = await build({
      stdin: {
        contents: `import {studio} from '../paper_results/rendering/video/studio.js';
          import {setup} from '../paper_results/${section}/code/${src}.js';
          window.run = (data) => {
            const scene = studio(${w},${h}, { stencil: ${showFranka}, orthoHeight: ${shots[id].orthoHeight ?? 0} })
            const frame = setup(scene, data, '${id}')
            window.shot = (time) => {
              frame(time)
              scene.draw()
              return scene.renderer.domElement.toDataURL('image/jpeg',.965).split(',')[1]
            }
          }`,
        resolveDir: process.cwd(),
      },
      bundle: true,
      nodePaths: [path.resolve('node_modules')],
      write: false,
    });
    await page.addScriptTag({ content: bundle.outputFiles[0].text });
    const input = data ? JSON.parse(fs.readFileSync('build/' + data + '.json')) : null;
    if (showFranka) {
      input.franka = JSON.parse(fs.readFileSync('build/franka.json'));
    }
    await page.evaluate((d) => window.run(d), input);
    const folder = '../paper_results/' + section + '/data/video';
    fs.mkdirSync(folder, { recursive: true });
    const fps = 24,
      out = folder + '/' + id + '.mp4';
    const ff = spawn(
      'ffmpeg',
      [
        '-v',
        'error',
        '-y',
        '-f',
        'image2pipe',
        '-r',
        String(fps),
        '-vcodec',
        'mjpeg',
        '-i',
        '-',
        '-an',
        '-c:v',
        'libx264',
        '-pix_fmt',
        'yuv420p',
        '-preset',
        'fast',
        '-crf',
        '17',
        '-movflags',
        '+faststart',
        'build/' + id + '.mp4',
      ],
      { stdio: ['pipe', 'inherit', 'inherit'] },
    );
    const finished = once(ff, 'close');
    for (let i = 0; i < fps * seconds; i++) {
      const jpg = Buffer.from(await page.evaluate((t) => window.shot(t), i / fps), 'base64');
      if (!i) fs.writeFileSync('build/' + id + '.jpg', jpg);
      if (!ff.stdin.write(jpg)) await once(ff.stdin, 'drain');
    }
    ff.stdin.end();
    if ((await finished)[0]) throw Error(id);
    fs.renameSync('build/' + id + '.mp4', out);
    console.log('Rendered', out);
    await page.close();
  }
} finally {
  await browser.close();
}
