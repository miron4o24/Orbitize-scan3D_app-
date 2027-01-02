/// <reference types="node" />
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { elevation, isUsableAim, viewDir, type Vec3 } from './coverage.ts';
import { OrbitTracker } from './orbit.ts';
import { judge, measure } from './quality.ts';
import { coverage, lightPercent, nextSectors, sharpness, ViewCounter } from './scanHud.ts';
import { screwHint } from './screws.ts';
import { clampZoom, pinch, unproject } from './zoom.ts';

const W = 128;
const H = 96;

function image(fn: (x: number, y: number) => number) {
  const px = new Uint8Array(W * H * 4);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const v = fn(x, y);
      px.set([v, v, v, 255], (y * W + x) * 4);
    }
  return measure(px, W, H);
}

// Детерминирана псевдослучайна шарка, като при реален предмет с шарка.
const noise = (x: number, y: number) => ((Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1 + 1) % 1;

test('sharp texture passes, flat image is rejected as blurry', () => {
  const sharp = image((x, y) => 60 + 140 * noise(x, y));
  assert.equal(judge(sharp).reject, false, `sharpness ${sharp.sharpness}`);
  const flat = image(() => 128);
  assert.equal(judge(flat).reject, true);
});

test('blurring a texture lowers sharpness below the threshold', () => {
  const blurred = image((x, y) => {
    let s = 0;
    for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) s += noise(x + dx, y + dy);
    return 60 + (140 * s) / 81;
  });
  assert.equal(judge(blurred).reject, true, `sharpness ${blurred.sharpness}`);
});

test('dark and overexposed frames warn but are kept', () => {
  const dark = judge(image((x, y) => 10 + 25 * noise(x, y)));
  assert.ok(dark.warnings.some((w) => w.startsWith('Твърде тъмно')));
  const bright = judge(image((x, y) => (noise(x, y) > 0.5 ? 255 : 120)));
  assert.ok(bright.warnings.some((w) => w.startsWith('Твърде светло')));
  assert.equal(bright.reject, false);
});

const close = (a: Vec3, b: Vec3) => a.every((v, i) => Math.abs(v - b[i]) < 1e-9);

test('view direction: flat phone looks down, upright phone looks north', () => {
  assert.ok(close(viewDir({ alpha: 0, beta: 0, gamma: 0 }), [0, 0, -1]));
  assert.ok(close(viewDir({ alpha: 0, beta: Math.PI / 2, gamma: 0 }), [0, 1, 0]));
  // Завъртане наляво на 90° (alpha) насочва изправения телефон на запад.
  assert.ok(close(viewDir({ alpha: Math.PI / 2, beta: Math.PI / 2, gamma: 0 }), [-1, 0, 0]));
});

test('elevation and usable aim', () => {
  const tilt = (deg: number) => (deg * Math.PI) / 180;
  const v = viewDir({ alpha: 0, beta: tilt(60), gamma: 0 }); // 30° под хоризонта
  assert.equal(Math.round(elevation(v)), -30);
  assert.equal(isUsableAim(v), true);
  assert.equal(isUsableAim(viewDir({ alpha: 0, beta: tilt(120), gamma: 0 })), false); // насочен нагоре
  assert.equal(isUsableAim(viewDir({ alpha: 0, beta: 0, gamma: 0 })), false); // право надолу
});

// Обикаля `turnDeg` около предмета със скорост `degPerS`, гледайки `downDeg` под хоризонта; 20 Hz, както в
// приложението.
function walk(o: OrbitTracker, from: number, turnDeg: number, degPerS: number, downDeg: number, t0: number) {
  const rad = (d: number) => (d * Math.PI) / 180;
  const steps = Math.round((turnDeg / degPerS) * 20);
  for (let i = 1; i <= steps; i++)
    o.update(viewDir({ alpha: rad(from + (turnDeg * i) / steps), beta: rad(90 - downDeg), gamma: 0 }), [0, 0, degPerS], t0 + i / 20);
  return t0 + steps / 20;
}

test('orbit: two circles, the second from higher up, complete the scan', () => {
  const o = new OrbitTracker();
  let t = walk(o, 0, 200, 12, 10, 0);
  assert.equal(o.state.loop, 0);
  assert.equal(o.state.pace, 'good');
  assert.ok(o.firstLoopFraction > 0.5 && o.firstLoopFraction < 1);
  t = walk(o, 200, 160, 12, 10, t);
  assert.equal(o.state.loop, 1);
  // Втора обиколка на същата височина не се брои за втория кръг.
  t = walk(o, 360, 120, 12, 10, t);
  assert.equal(o.state.aim, 'higher');
  assert.equal(o.state.covered[1].filter(Boolean).length, 0);
  walk(o, 480, 370, 12, 45, t);
  assert.equal(o.done, true);
});

test('orbit: the first circle only counts near the object’s height', () => {
  const o = new OrbitTracker();
  walk(o, 0, 360, 12, 40, 0); // заснет доста отгоре, като колонка от 6 см от височината на изправен човек
  assert.equal(o.state.aim, 'lower');
  assert.equal(o.state.covered[0].filter(Boolean).length, 0);
});

test('orbit: the second circle must not look down too steeply', () => {
  const o = new OrbitTracker();
  const t = walk(o, 0, 360, 12, 10, 0);
  assert.equal(o.state.loop, 1);
  walk(o, 360, 360, 12, 70, t); // почти право надолу: без припокриване с първия кръг
  assert.equal(o.state.aim, 'lower');
  assert.equal(o.state.covered[1].filter(Boolean).length, 0);
});

test('orbit: turning too fast covers nothing', () => {
  const o = new OrbitTracker();
  walk(o, 0, 360, 45, 10, 0);
  assert.equal(o.state.pace, 'fast');
  // Брои се само първата около 0,5 с, докато заглаждането на скоростта навакса.
  assert.ok(o.state.covered[0].filter(Boolean).length <= 4, `${o.state.covered[0].filter(Boolean).length}`);
  assert.equal(o.state.loop, 0);
});

// Ръката трепери (°) няколко пъти в секунда, докато телефонът обикаля с degPerS, гледайки downDeg надолу.
function shaky(o: OrbitTracker, degPerS: number, downDeg: number, secs: number, gyro: boolean, t0: number, from = 0) {
  const rad = (d: number) => (d * Math.PI) / 180;
  const [w1, w2] = [2 * Math.PI * 3.1, 2 * Math.PI * 5.3];
  let [fast, worst] = [0, 0];
  for (let i = 1; i <= secs * 20; i++) {
    const t = i / 20;
    const pan = 0.7 * (Math.sin(w1 * t) + 0.6 * Math.sin(w2 * t + 1));
    const rate = 0.7 * (w1 * Math.cos(w1 * t) + 0.6 * w2 * Math.cos(w2 * t + 1));
    const view = viewDir({ alpha: rad(from + degPerS * t + pan / Math.cos(rad(downDeg))), beta: rad(90 - downDeg), gamma: 0 });
    o.update(view, gyro ? [0, rate, degPerS] : null, t0 + t);
    if (o.state.pace === 'fast') fast++;
    worst = Math.max(worst, o.orbitSpeed);
  }
  return { fast, worst, t: t0 + secs };
}

test('orbit: a hand that shakes while looking down is not too fast, and the second circle completes', () => {
  for (const gyro of [true, false]) {
    for (const down of [10, 45, 60]) {
      const { fast, worst } = shaky(new OrbitTracker(), 0, down, 20, gyro, 0);
      assert.equal(fast, 0, `gyro ${gyro}, ${down}° down: fast ${fast} times, ${worst}°/s`);
    }
    const o = new OrbitTracker();
    const t = walk(o, 0, 360, 12, 18, 0);
    assert.equal(o.state.loop, 1);
    const { fast } = shaky(o, 12, 60, 31, gyro, t);
    assert.equal(fast, 0);
    assert.equal(o.done, true);
  }
});

test('orbit: a compass that jumps while the phone is still is not too fast', () => {
  const o = new OrbitTracker();
  const rad = (d: number) => (d * Math.PI) / 180;
  for (let i = 0; i < 200; i++) {
    o.update(viewDir({ alpha: rad(40 * Math.floor(i / 10)), beta: rad(80), gamma: 0 }), [0.5, 0.5, 0.5], i / 20);
    assert.notEqual(o.state.pace, 'fast');
  }
});

test('orbit: the height is still judged while moving too fast', () => {
  const o = new OrbitTracker();
  walk(o, 0, 360, 45, 40, 0);
  assert.equal(o.state.pace, 'fast');
  assert.equal(o.state.aim, 'lower');
});

test('scan screen: the numbers come from the sensors', () => {
  // Рязкостта пада с бързото въртене: бавната обиколка е рязка, разклащането не.
  assert.equal(sharpness(5), 100);
  assert.ok(sharpness(30) > 40 && sharpness(30) < 70);
  assert.equal(sharpness(80), 0);
  assert.equal(lightPercent(1000), 100);
  assert.ok(lightPercent(10) < 25); // тъмно
  // Обиколката отбелязва къде е телефонът и покритието расте с нея.
  const o = new OrbitTracker();
  walk(o, 0, 90, 12, 10, 0);
  assert.ok(Math.abs(o.angle - 90) < 1 || Math.abs(o.angle - 270) < 1, `${o.angle}`);
  assert.ok(o.orbitSpeed > 8 && o.orbitSpeed < 16, `${o.orbitSpeed}`);
  assert.ok(coverage(o.state) > 0.08 && coverage(o.state) < 0.15, `${coverage(o.state)}`);
  // Гледните точки се броят само рязки и различни: стоене на място е една, кръг на стъпки по 3° са около 40 (по 9°).
  const v = new ViewCounter();
  const rad = (d: number) => (d * Math.PI) / 180;
  for (let i = 0; i < 20; i++) v.add(viewDir({ alpha: 0, beta: rad(80), gamma: 0 }), 90);
  assert.equal(v.count, 1);
  for (let d = 0; d < 360; d += 3) v.add(viewDir({ alpha: rad(d), beta: rad(80), gamma: 0 }), 90);
  assert.ok(v.count >= 38 && v.count <= 42, `${v.count}`);
  // Следващото за заснемане: най-близките липсващи сектори до телефона (след 90° обиколка: 6-ти и последният).
  const next = nextSectors(o.state);
  assert.equal(next.length, 2);
  assert.ok(next.every((i) => !o.state.covered[0][i]), `${next}`);
  assert.ok(next.every((i) => Math.min(Math.abs(i - o.state.sector), 24 - Math.abs(i - o.state.sector)) <= 2), `${next}`);
  assert.deepEqual(nextSectors(null), []);
  const blurred = new ViewCounter();
  for (let d = 0; d < 360; d += 3) blurred.add(viewDir({ alpha: rad(d), beta: rad(80), gamma: 0 }), 20);
  assert.equal(blurred.count, 0);
});

test('print export: Y-up model becomes Z-up and is scaled to the requested size', async () => {
  const { BoxGeometry, Mesh } = await import('three');
  const { exportForPrint } = await import('./exportModel.ts');
  const tall = new Mesh(new BoxGeometry(1, 4, 2)); // височина по Y, като при модел glTF
  const stl = exportForPrint(tall, 'stl', 80) as Uint8Array;
  const dv = new DataView(stl.buffer, stl.byteOffset, stl.byteLength);
  const tris = dv.getUint32(80, true);
  assert.equal(stl.byteLength, 84 + 50 * tris);
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let t = 0; t < tris; t++)
    for (let v = 0; v < 3; v++)
      for (let a = 0; a < 3; a++) {
        const x = dv.getFloat32(84 + t * 50 + 12 + v * 12 + a * 4, true);
        min[a] = Math.min(min[a], x);
        max[a] = Math.max(max[a], x);
      }
  const ext = max.map((m, a) => m - min[a]);
  assert.ok(Math.abs(ext[2] - 80) < 1e-3, `z extent ${ext[2]}`); // старото Y (височина) сега е Z
  assert.ok(Math.abs(ext[0] - 20) < 1e-3 && Math.abs(ext[1] - 40) < 1e-3, `${ext}`);
  assert.match(exportForPrint(tall, 'obj', 80) as string, /^v /m);
});

test('zoom: a tap maps back to the photo point, pinch keeps the point under the fingers', () => {
  const w = 400;
  const h = 300;
  const none = { s: 1, x: 0, y: 0 };
  assert.deepEqual(unproject(none, w, h, 120, 80), { x: 120, y: 80 });
  // Два пъти около точката (100, 50): тя остава под пръстите, а точка до нея е наполовина по-близо.
  const z = pinch(none, w, h, { x: 100, y: 50 }, { x: 100, y: 50 }, 2);
  const p = unproject(z, w, h, 100, 50);
  assert.ok(Math.abs(p.x - 100) < 1e-9 && Math.abs(p.y - 50) < 1e-9);
  const q = unproject(z, w, h, 140, 50);
  assert.ok(Math.abs(q.x - 120) < 1e-9);
  // Снимката винаги покрива рамката: не може да се избута извън нея, нито да се смали под 1.
  assert.deepEqual(clampZoom({ s: 2, x: 999, y: -999 }, w, h), { s: 2, x: 200, y: -150 });
  assert.equal(clampZoom({ s: 0.3, x: 10, y: 10 }, w, h).s, 1);
});

test('a hole says which screw it is for', () => {
  assert.equal(screwHint(3.4), 'винт M3 минава свободно');
  assert.equal(screwHint(3.3), 'винт M3 минава свободно; подходящ е за нарязване на резба M4');
  assert.equal(screwHint(5), 'подходящ е за нарязване на резба M6');
  assert.equal(screwHint(6.6), 'винт M6 минава свободно');
  for (const mm of [undefined, 1, 7.6, 25]) assert.equal(screwHint(mm), null);
});
