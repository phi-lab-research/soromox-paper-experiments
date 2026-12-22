// The chapter navigator is a review aid, separate from the linear attachment.
import fs from 'node:fs';
import { sequence, evaluationSeconds } from '../src/timeline.js';
const { scenes } = sequence();
const entries = {
  title: ['Opening', 'Paper title and authors'],
  teaser: ['Opening', 'Three applications'],
  provides: ['Models', 'Control-Oriented Soft Robot Models'],
  framework: ['Models', 'Framework overview'],
  interface: ['Python interface', 'A Common Python Interface'],
  performance: ['Capabilities', 'Computational Capabilities and Performance'],
  cases: ['Application Case Studies', 'Application Case Studies'],
  models: ['Models', 'Soft robot models'],
  python: ['Python interface', 'Model queries in Python'],
  compile: ['Capabilities', 'Just-in-time compilation'],
  capture: ['Capabilities', 'CUDA graph capture'],
  sequential: ['Capabilities', 'Sequential simulation on the CPU'],
  autodiff: ['Capabilities', 'Automatic differentiation'],
  parallel: ['Capabilities', 'GPU parallelization'],
  identification: ['Application Case Studies', 'Identification and residual learning'],
  control: ['Application Case Studies', 'Model-based control'],
  setpoint: ['Application Case Studies', 'Setpoint regulation and tracking'],
  impedance: ['Application Case Studies', 'Operational-space impedance control'],
  gains: ['Application Case Studies', 'Control gain optimization'],
  contact: ['Application Case Studies', 'Safety-constrained control'],
  planning: ['Application Case Studies', 'Model predictive control'],
  learning: ['Application Case Studies', 'Parallel reinforcement learning'],
  resources: ['Closing', 'Software and experiments'],
  credits: ['Closing', 'Paper title and authors'],
};
const time = (s) => Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
let prev = '';
const nav = scenes
  .flatMap((scene) =>
    scene.name === 'compile'
      ? [
          scene,
          { name: 'capture', start: scene.start + evaluationSeconds },
          { name: 'sequential', start: scene.start + 2 * evaluationSeconds },
        ]
      : [scene],
  )
  .map(({ name, start }) => {
    const [part, title] = entries[name];
    const heading = prev === part ? '' : '<h2>' + part + '</h2>';
    prev = part;
    return (
      heading +
      '<button data-start="' +
      start +
      '"><time>' +
      time(start) +
      '</time>' +
      title +
      '</button>'
    );
  })
  .join('\n');
const body = `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SoRoMoX · Video storyboard</title>
<style>
*{box-sizing:border-box}
body{font:16px -apple-system,system-ui,sans-serif;color:#152637;background:#f1f4f6;margin:0}
main{max-width:2000px;margin:auto;display:grid;grid-template-columns:minmax(0,1fr) 356px;align-items:start}
article{position:sticky;top:0;min-height:100vh;display:grid;align-content:center;padding:2vw}
header,footer{display:flex;align-items:baseline;justify-content:space-between;gap:16px}
h1{font:normal 32px Georgia,serif;margin:0 0 16px}
video{display:block;width:100%;aspect-ratio:16/9;border:1px solid #ccd7dc;background:white}
footer{font-size:14px;margin-top:14px}
nav{padding:7px 14px 28px;background:white;min-height:100vh}
h2{font-size:13px;letter-spacing:.09em;text-transform:uppercase;margin:23px 12px 6px;color:#455d70}
button{font:inherit;color:inherit;cursor:pointer;border:0;background:transparent;text-align:left}
nav button{display:flex;padding:10px 12px;font-size:15px;width:100%;gap:14px}
button:hover{color:#006ba6;text-decoration:underline}
nav button[aria-current]{background:#e5f1f7;color:#005687;box-shadow:inset 3px 0 #006ba6}
time,small{font-variant-numeric:tabular-nums;color:#455d70}
@media(max-width:1050px){main{display:block}article{background:#f1f4f6;min-height:auto;padding:14px;z-index:2}h1{font-size:23px}nav{min-height:auto}}
</style></head>
<body><main><article>
<header><h1>SoRoMoX</h1><small>Video storyboard &nbsp; / &nbsp; ${time(sequence().duration)}</small></header>
<video controls playsinline preload="metadata" src="SoRoMoX.mp4#t=0.5"></video>
<footer><button id="back">← Previous</button><button id="again">Replay scene</button><button id="next">Next →</button></footer></article>
<nav aria-label="Scenes">${nav}</nav></main>
<script>
const film=document.querySelector('video'),buttons=[...document.querySelectorAll('nav button')]
const current=()=>Math.max(0,buttons.findLastIndex(b=>Number(b.dataset.start)<=film.currentTime))
function show(){buttons.forEach((b,i)=>{if(i===current())b.setAttribute('aria-current','step');else b.removeAttribute('aria-current')})}
buttons.forEach(b=>b.onclick=()=>{film.currentTime=Number(b.dataset.start)+.04;film.play()})
document.querySelector('#back').onclick=()=>buttons[Math.max(0,current()-1)].click()
document.querySelector('#again').onclick=()=>buttons[current()].click()
document.querySelector('#next').onclick=()=>buttons[Math.min(buttons.length-1,current()+1)].click()
film.addEventListener('timeupdate',show);show()
</script></body></html>`;
fs.writeFileSync(new URL('../Storyboard.html', import.meta.url), body + '\n');
