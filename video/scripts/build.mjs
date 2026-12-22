import { build } from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { shots } from './shots.mjs';
import { sequence } from '../src/timeline.js';
import { fileURLToPath } from 'node:url';
process.chdir(fileURLToPath(new URL('..', import.meta.url)));
const key = process.argv[2];
const { scenes, duration } = sequence(key);
const folder = path.resolve('build', key || 'project');
fs.mkdirSync(folder, { recursive: true });
const copy = (src, name) => fs.copyFileSync(src, path.join(folder, name));
copy('node_modules/gsap/dist/gsap.min.js', 'gsap.min.js');
let fonts = '';
for (const [family, weight, file] of [
  ['Roman', 400, 'katex/dist/fonts/KaTeX_Main-Regular'],
  ...[500, 600].map((w) => [
    'Plex',
    w,
    '@fontsource/ibm-plex-sans/files/ibm-plex-sans-latin-' + w + '-normal',
  ]),
  ['Mono', 500, '@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-500-normal'],
]) {
  const name = family + weight + '.woff2';
  copy('node_modules/' + file + '.woff2', name);
  fonts +=
    '@font-face{font-family:' + family + ';font-weight:' + weight + ';src:url("' + name + '")}';
}
const logos = ['soromox', 'mit', 'delft', 'khalifa'].map((n) => {
  copy('assets/' + n + '.png', n + '.png');
  return '<img hidden id="' + n + '" src="' + n + '.png">';
});
// Scale the paths using their TeX bounding boxes. Rendering requires no TeX installation.
const formulas = Object.entries(JSON.parse(fs.readFileSync('assets/formulas.json'))).map(
  ([name, svg]) => {
    const [, , w, h] = svg
      .match(/viewBox='([^']+)'/)[1]
      .split(' ')
      .map(Number);
    const color =
      ['motion', 'material', 'control', 'gains', 'barrier', 'analytical', 'terms'].includes(name) ||
      /^gain[0-9]+$/.test(name)
        ? '#006BA6'
        : [
              'gradients',
              'lambdaLeft',
              'lambdaCenter',
              'lambdaRight',
              'lossInput',
              'stateFlow',
              'priorFlow',
              'reverseStep',
              'localLoss',
              'gainSum',
            ].includes(name)
          ? '#b93816'
          : '#152637';
    const filename = 'tex-' + name + '.svg';
    const source = svg
      .replace('<svg ', '<svg fill="' + color + '" ')
      .replace(
        /width='[^']+' height='[^']+'/,
        'width="' + Math.ceil(w * 10) + '" height="' + Math.ceil(h * 10) + '"',
      );
    fs.writeFileSync(path.join(folder, filename), source);
    return (
      '<img hidden id="tex-' +
      name +
      '" data-w="' +
      w +
      '" data-h="' +
      h +
      '" src="' +
      filename +
      '">'
    );
  },
);
let track = 0;
const media = scenes.flatMap((scene) =>
  scene.clips.map(({ id, start, duration, x, y, w, h }) => {
    const filename = id + '.mp4';
    const source = '../paper_results/' + shots[id].section + '/data/video/' + filename;
    if (!fs.existsSync(source) || fs.statSync(source).size < 1024)
      throw Error('Restore or regenerate ' + source + ' as described in video/README.md');
    copy(source, filename);
    return (
      '<video class="clip" muted playsinline preload="auto" id="' +
      scene.name +
      '-' +
      id +
      '" src="' +
      filename +
      '" data-start="' +
      (scene.start + start) +
      '" data-duration="' +
      duration +
      '" data-track-index="' +
      ++track +
      '" style="left:' +
      x +
      'px;top:' +
      y +
      'px;width:' +
      w +
      'px;height:' +
      h +
      'px"></video>'
    );
  }),
);
const result = await build({
  entryPoints: ['src/main.js'],
  define: { SEQUENCE: JSON.stringify({ scenes, duration }) },
  bundle: true,
  minify: true,
  write: false,
});
const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>SoRoMoX</title>
<style>${fonts}
body{margin:0;background:white}video{position:absolute;object-fit:cover}canvas{position:absolute;left:0;top:0;z-index:100}
</style><script src="gsap.min.js"></script></head>
<body>
<div id="film" data-composition-id="soromoxFilm" data-width="1920" data-height="1080" data-duration="${duration}" data-start="0" data-fps="30" style="position:relative;width:1920px;height:1080px">
${logos.join('')}
${formulas.join('\n')}
${media.join('\n')}
<canvas width="1920" height="1080" id="board"></canvas>
</div><script>${result.outputFiles[0].text.replaceAll('</script', '<\\/script')}</script></body></html>`;
fs.writeFileSync(path.join(folder, 'index.html'), html);
