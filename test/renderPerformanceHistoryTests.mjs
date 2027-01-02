import assert from 'node:assert/strict'
import { test } from 'node:test'
import { encodeSettings } from '../settingsState.mjs'
import { findChanges, formatHistory } from './renderPerformanceHistory.mjs'
import { describeCheck } from './renderPerformanceReport.mjs'
import { formatViews, instrumentApp, parsePermalink } from './renderPerformanceView.mjs'
import { closureHashes } from './renderRevisions.mjs'

const revision = (label, ms, extra = {}) => ({
  label, samples: ms ? Array.from({ length: 10 }, (_, i) => ({ wallMs: ms * (1 + (i % 3) / 100), gpuMs: null })) : [], ...extra,
})
const commit = (label, subject) => ({ label, kind: 'commit', head: label.repeat(20), subject })

test('変化点は直前の変化点と比べ、少しずつの悪化も積み重なった時点で拾う', () => {
  const steps = [100, 102, 104, 106, 108].map((ms, i) => revision('r' + i, ms))
  const changes = findChanges(steps)
  assert.deepEqual(changes.map(({ revision: { label }, reasons }) => [label, reasons]), [['r0', []], ['r2', ['slower']], ['r4', ['slower']]])
})

test('出力だけの変化、失敗と復帰を区別し、失敗した版を時間の基準にしない', () => {
  const failure = 'WGSL: broken'
  const changes = findChanges([
    revision('r0', 100), revision('r1', 100, { outputChanged: true }), revision('r2', 0, { failure }),
    revision('r3', 0, { failure }), revision('r4', 50), revision('r5', 100),
  ])
  assert.deepEqual(changes.map(({ revision: { label }, reasons }) => [label, reasons]), [
    ['r0', []], ['r1', ['output changed']], ['r2', ['fails']], ['r4', ['renders again']], ['r5', ['slower']],
  ])
})

test('履歴の報告は、変化したコミットの件名と出力の正しさを示す', () => {
  const settings = { width: 10, height: 10, maxIter: 50 }
  const revisions = [revision('r0', 100), revision('r1', 200, {
    outputChanged: true,
    difference: { pixels: 5, total: 100, channels: { values: { pixels: 5, maxDifference: 1, examples: [{ x: 0, y: 1, before: [3], after: [4] }] } } },
    check: { channel: 'values', checked: 5, matches: { before: 0, after: 5 }, mismatches: [] },
  })]
  const quiet = [revision('r0', 10)]
  const text = formatHistory({
    revisions: [commit('r0', 'first'), commit('r1', 'second')], backend: 'native', chrome: 'Chrome/1', adapter: null, elapsedMs: 1000,
    results: [
      { name: 'case-a', settings, revisions, changes: findChanges(revisions) },
      { name: 'case-b', settings, revisions: quiet, changes: findChanges(quiet) },
      { name: 'case-c', failures: { harness: 'Missing' } },
    ],
  }, { saved: 'local/last.json' })
  assert.match(text, /r1r1r1r1 {2}202\.0 ms \| SLOWER \+100% .*5 of 100 pixels \(5%\).*CPU agrees with before 0\/5, after 5\/5 {2}— second/)
  assert.match(text, /NO CHANGE: case-b 10\.1 ms/)
  assert.match(text, /case-c\n {2}could not be measured: Missing/)
})

test('CPU 照合は、わずかなずれで答えが変わる画素を一致数に含めない', () => {
  const matches = { before: 3, after: 5 }
  assert.equal(describeCheck({ checked: 5, unstable: 0, matches }), 'CPU agrees with before 3/5, after 5/5')
  assert.match(describeCheck({ checked: 5, unstable: 2, matches }), /after 5\/5 \(2 pixels change .* not counted\)$/)
  assert.match(describeCheck({ checked: 7, unstable: 0, matches: { before: 7, after: 0 } }), /^AFTER IS LESS ACCURATE: CPU agrees with before 7\/7, after 0\/7$/)
  assert.match(describeCheck({ checked: 7, unstable: 57, matches: { before: 7, after: 0 } }), /^CPU agrees with before 7\/7, after 0\/7 \(57 pixels/)
  assert.match(describeCheck({ checked: 0, unstable: 7, matches: { before: 0, after: 0 } }), /impossible: all 7 pixels/)
})

test('依存先だけが変わっても、その入口のハッシュは変わる', () => {
  const sources = (leaf) => new Map([['a.mjs', "import './b.mjs'"], ['b.mjs', leaf], ['c.mjs', '']])
  const [before, after] = [closureHashes(sources('1')), closureHashes(sources('2'))]
  assert.notEqual(before['a.mjs'], after['a.mjs'])
  assert.equal(before['c.mjs'], after['c.mjs'])
})

test('共有リンクは URL と params の値のどちらでも読み、不正な値は誤りにする', () => {
  const point = (bigInt) => ({ bigInt, scale: 4 })
  const encoded = encodeSettings({
    center: [point('0'), point('0')], zoom: point('1600'), max_iter: 500, fractalType: 'custom', iterationFunction: 'z*z+c', palette: { id: 'x' },
  })
  const url = 'http://localhost:3030/?params=' + encodeURIComponent(encoded)
  assert.equal(parsePermalink(url).encoded, encoded)
  assert.equal(parsePermalink(encoded).encoded, encoded)
  assert.equal(parsePermalink(encodeURIComponent(encoded)).encoded, encoded)
  assert.match(parsePermalink(url).summary, /custom · z\*z\+c · zoom 1e1\.\d · 500 iterations · palette x/)
  const long = encodeSettings({ center: [point('0'), point('0')], zoom: point('1600'), max_iter: 50_000_000 })
  assert.match(parsePermalink(long).summary, /50000000 requested iterations/)
  assert.throws(() => parsePermalink('http://localhost:3030/'), /no params/)
  assert.throws(() => parsePermalink('abc'), /could not be decoded/)
})

test('実アプリの配信では、計測用スクリプトを外し、描画の状態だけを公開する', () => {
  const html = instrumentApp('/r0/index.html', Buffer.from('<script type="module" src="./site-analytics.mjs"></script><p>'))
  assert.equal(html, '<p>')
  assert.match(instrumentApp('/r1/index.js', Buffer.from('const fractal = 1')), /^const fractal = 1\n;globalThis\.__benchmark/)
  assert.equal(instrumentApp('/r1/other.js', Buffer.from('')), undefined)
})

test('実アプリの報告は、終わらない描画と 1 色だけの画像を示す', () => {
  const text = formatViews({
    revisions: [commit('r0', 'first'), commit('r1', 'second')], chrome: 'Chrome/1', viewport: [800, 600], elapsedMs: 1000,
    views: [{ summary: 'view', versions: [
      { label: 'r0', samples: [], firstMs: [], messages: ['Error: broken'], failure: 'did not finish within 60 s: tiles 0/40 CPU' },
      { label: 'r1', samples: [], firstMs: [120], messages: [], width: 8, height: 6, backend: 'WebGPU', colors: 1 },
    ] }],
  }, { saved: 'local/last.json', output: 'local/view' })
  assert.match(text, /FAILED: did not finish within 60 s: tiles 0\/40 CPU {2}— first\n {12}console: Error: broken/)
  assert.match(text, /first 120\.0 ms \| 8×6 WebGPU \| ONE COLOR ONLY {2}— second/)
})
