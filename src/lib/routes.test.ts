import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { test } from 'node:test';

// Екран, който не е описан в app/_layout.tsx, е извън защитата за влезли: без профил приложението се отваря на него
// вместо на екрана за вход и човек не може да влезе.

const APP = new URL('../app/', import.meta.url);

function screens(dir = ''): string[] {
  return readdirSync(new URL(dir, APP), { withFileTypes: true }).flatMap((e) => {
    if (e.isDirectory()) {
      const inner = `${dir}${e.name}/`;
      return existsSync(new URL(`${inner}_layout.tsx`, APP)) ? [`${dir}${e.name}`] : screens(inner);
    }
    return e.name.endsWith('.tsx') && e.name !== '_layout.tsx' ? [dir + e.name.slice(0, -4)] : [];
  });
}

test('без профил се отваря само екранът за вход', () => {
  const layout = readFileSync(new URL('_layout.tsx', APP), 'utf8');
  const named = (s: string) => [...s.matchAll(/<Stack\.Screen name="([^"]+)"/g)].map((m) => m[1]);
  const block = (guard: string) => named(layout.split(`<Stack.Protected guard={${guard}}>`)[1].split('</Stack.Protected>')[0]);
  const inside = block('inside');
  assert.deepEqual(block('!inside'), ['sign-in']);
  assert.deepEqual([...inside, 'sign-in'].sort(), screens().sort());
  assert.equal(named(layout).length, inside.length + 1); // нищо извън двете групи
});
