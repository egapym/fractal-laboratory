import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'
import { CpuDensityColorMap, mapBuddhabrotFrame } from '../buddhabrotCpuColorMap.mjs'
import { BUDDHA_DEFAULT_GAMMA, BUDDHA_TARGET_BRIGHTNESS, getDensityExposure, mapDensityChannel } from '../buddhabrotExposure.mjs'

// 全画像の参照値で差分更新の露出統計と再配色を検証する。
function reference(r, g, b, brightness, gamma) {
  const pixels = new Uint8ClampedArray(r.length * 4)
  let max = 0
  for (let i = 0; i < r.length; i++) max = Math.max(max, r[i] + g[i] + b[i])
  if (max === 0) {
    for (let i = 3; i < pixels.length; i += 4) pixels[i] = 255
    return pixels
  }
  const scale = getDensityExposure(r, g, b)
  for (let i = 0; i < r.length; i++) {
    for (const [channel, buf] of [r, g, b].entries()) {
      pixels[i * 4 + channel] = (255 * mapDensityChannel(buf[i], scale, brightness, gamma)) | 0
    }
    pixels[i * 4 + 3] = 255
  }
  return pixels
}

const width = 17, height = 13, size = width * height
const r = new Float32Array(size), g = new Float32Array(size), b = new Float32Array(size)
const pixels = new Uint8ClampedArray(size * 4)
const mapper = new CpuDensityColorMap(r, g, b, width, height, pixels)
let checks = 0
function check(brightness, gamma, chunks) {
  const previous = pixels.slice()
  const update = mapper.update(brightness, gamma, chunks)
  assert.deepEqual(pixels, reference(r, g, b, brightness, gamma), 'Incremental RGB differs from full mapping')
  const frame = new Uint8ClampedArray(pixels.length)
  mapBuddhabrotFrame(r, g, b, frame, brightness, gamma)
  assert.deepEqual(frame, pixels, 'Animation frame mapping changed RGBA')
  for (let i = 0; i < size; i++) {
    if (previous.subarray(i * 4, i * 4 + 4).some((value, channel) => value !== pixels[i * 4 + channel])) {
      assert.ok(i % width >= update.x && i % width < update.x + update.width)
      assert.ok(Math.floor(i / width) >= update.y && Math.floor(i / width) < update.y + update.height)
    }
  }
  checks++
  return update
}
check(1.2, 4.8)
r[0] = 20
check(1.2, 4.8, [{ x: 0, y: 0, indices: [0] }])
g[width + 3] = 0.25
const small = check(1.2, 4.8, [{ x: 3, y: 1, indices: [0] }])
assert.equal(small.full, true)
assert.deepEqual([small.x, small.y, small.width, small.height], [0, 0, width, height])

for (let step = 0; step < 200; step++) {
  const i = (step * 37) % size, j = (step * 53 + 11) % size
  r[i] += 0.125
  g[j] += 0.75
  b[i] += 0.5
  // 統合した両方の Worker の更新画素番号が反映されること。
  check(step < 100 ? 1.2 : 2.1, step < 150 ? 4.8 : 0.1, [
    { x: 0, y: 0, indices: [i] }, { x: 0, y: 0, indices: [j, i] },
  ])
}
r[0] = 100
assert.equal(check(2.1, 0.1, [{ x: 0, y: 0, indices: [0] }]).full, true, 'New maximum did not recolor existing pixels')
// 密なチャンク、通知のないバッファリセット、表示変更、描画再開を検証する。
r[5] += 1
check(0.8, 20, [{ x: 0, y: 0, w: width, h: height }])
r.fill(0); g.fill(0); b.fill(0)
check(1.2, 4.8)
b[4] = 0.5
check(1.2, 4.8, [{ x: 0, y: 0, indices: [4] }])
console.log(`PASS: ${checks} exact RGBA comparisons, sparse bounds, normalization, settings, multi-worker chunks and reset`)

// 同一の部分更新で全画像の式と差分実装を比較する。時間は診断用で、合否には使わない。
const benchSize = 640 * 360
const br = new Float32Array(benchSize), bg = new Float32Array(benchSize), bb = new Float32Array(benchSize)
br[0] = 100
const benchMapper = new CpuDensityColorMap(br, bg, bb, 640, 360, new Uint8ClampedArray(benchSize * 4))
benchMapper.update(1.2, 4.8)
const steps = process.env.BUDDHA_TEST_EXHAUSTIVE === '1' ? 100 : 3
const started = performance.now()
for (let step = 1; step <= steps; step++) {
  br[step] = 0.5
  benchMapper.update(1.2, 4.8, [{ x: 0, y: 0, indices: [step] }])
}
const incrementalMs = performance.now() - started
br.fill(0)
br[0] = 100
const fullStarted = performance.now()
for (let step = 1; step <= steps; step++) {
  br[step] = 0.5
  reference(br, bg, bb, 1.2, 4.8)
}
const fullMs = performance.now() - fullStarted
assert.deepEqual(benchMapper.pixels, reference(br, bg, bb, 1.2, 4.8))
console.log(`Color mapping only, 640x360, Batch 1, ${steps} steps: full=${fullMs.toFixed(1)}ms incremental=${incrementalMs.toFixed(1)}ms`)

// 完成画像用の色表は、Float32 の量子化境界に隣接する値でも従来の実数計算と同じ8ビットを返す。
{
  const size = 65_536
  const channels = Array.from({ length: 3 }, () => new Float32Array(size))
  const [red, green, blue] = channels
  const trial = new Float32Array(1), bits = new Uint32Array(trial.buffer)
  const lookup = new Uint8ClampedArray(size * 4)
  const oracle = new Uint8ClampedArray(lookup.length)
  const compare = (brightness, gamma) => {
    const scale = getDensityExposure(...channels)
    mapBuddhabrotFrame(...channels, lookup, brightness, gamma)
    for (let i = 0; i < size; i++) {
      for (let c = 0; c < 3; c++) {
        oracle[i * 4 + c] = (255 * mapDensityChannel(channels[c][i] || 0, scale, brightness, gamma)) | 0
      }
      oracle[i * 4 + 3] = 255
    }
    assert.deepEqual(lookup, oracle, `Whole frame RGB changed at brightness=${brightness}, gamma=${gamma}`)
  }
  for (const [brightness, gamma] of [[0.8, 0.1], [1.2, 1.5], [3, 4.8], [12, 20]]) {
    red.fill(1)
    green.fill(0)
    blue.fill(0)
    const scale = getDensityExposure(...channels)
    let at = 0
    for (let color = 1; color < 255; color++) {
      const target = -Math.log1p(-((color / 255) ** (1 / gamma))) / (scale * (brightness / 1.2))
      for (let d = -3; d <= 3; d++) {
        trial[0] = target
        bits[0] += d
        if (trial[0] <= 1) green[at++] = trial[0]
      }
    }
    compare(brightness, gamma)
  }
  let state = 0x419f2dbe
  for (const c of channels) for (let i = 0; i < size; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    bits[0] = state & 0x7f7fffff
    c[i] = i % 7 ? trial[0] : 0
  }
  red.set([-1, -0, NaN, Infinity, Math.fround(2 ** -149)])
  compare(1.2, 1.5)
  compare(2.5, 0.05)
  compare(0, 1.5)
  compare(Number.MIN_VALUE, 1.5)
  compare(1, 0)
  console.log('PASS: whole-frame color lookup matches direct mapping at Float32 quantization boundaries and across the Float32 range')
}

// 露出・色調、Stop後のUI反映は同じ密度配色の契約として検証する。
{
  function render(values, gamma = 4.8, brightness = 1.2, background = 0) {
    const r = Float32Array.from([...values, ...new Array(background).fill(0)])
    const g = Float32Array.from(r, v => v * 0.5)
    const b = Float32Array.from(r, v => v * 0.1)
    const pixels = new Uint8ClampedArray(r.length * 4)
    new CpuDensityColorMap(r, g, b, r.length, 1, pixels).update(brightness, gamma)
    return pixels
  }
  const distributions = [
    new Array(1000).fill(1),
    Array.from({ length: 1000 }, (_, i) => 2 ** (i / 50 - 10)),
    [...new Array(999).fill(1), 1e12],
  ]
  for (const gamma of [0.1, 0.8, 4.8, 20]) {
    for (const values of distributions) {
      const base = render(values, gamma)
      const mean = base.filter((_, i) => i % 4 === 0).reduce((a, b) => a + b, 0) / values.length / 255
      if (gamma === 4.8) assert.ok(Math.abs(mean - BUDDHA_TARGET_BRIGHTNESS) < 0.006, `Metered brightness drift: ${mean}`)
      for (const factor of [1e-12, 0.01, 100, 1e12]) {
        const scaled = render(values.map(v => v * factor), gamma)
        assert.ok(base.every((v, i) => Math.abs(v - scaled[i]) <= 3), `Density scaling changed brightness: ${factor}, gamma=${gamma}`)
      }
      const padded = render(values, gamma, 1.2, 5000)
      assert.deepEqual(padded.slice(0, base.length), base, 'Black background changed exposure')
      for (let i = base.length; i < padded.length; i += 4) assert.deepEqual([...padded.slice(i, i + 4)], [0, 0, 0, 255])
    }
  }
  const dark = render(distributions[1], 4.8, 0.6)
  const normal = render(distributions[1])
  const bright = render(distributions[1], 4.8, 2.4)
  assert.ok(normal.some((v, i) => i % 4 < 3 && v > dark[i]))
  assert.ok(normal.some((v, i) => i % 4 < 3 && v < bright[i]))
  assert.ok(normal.every((v, i) => i % 4 === 3 || dark[i] <= v && v <= bright[i]))
  assert.deepEqual([...render([0, 0])], [0, 0, 0, 255, 0, 0, 0, 255])
  console.log('PASS: density scale invariance, sparse/dense/outlier metering, gamma range, background, manual brightness and empty frame')

  const defaultGammaPixels = render(distributions[1], BUDDHA_DEFAULT_GAMMA)
  assert.ok(defaultGammaPixels.some((v, i) => i % 4 < 3 && v > normal[i]), 'Lower default Gamma did not brighten the image')
  assert.ok(defaultGammaPixels.every((v, i) => i % 4 === 3 || v >= normal[i]))
  const gammaLow = render(distributions[1], 1)
  const gammaHigh = render(distributions[1], 10)
  assert.ok(gammaLow.some((v, i) => i % 4 < 3 && v > normal[i] && normal[i] > gammaHigh[i]), 'Gamma was canceled by auto exposure')
  assert.ok(gammaLow.every((v, i) => i % 4 === 3 || v >= normal[i] && normal[i] >= gammaHigh[i]))
  const channels = Float32Array.from(distributions[1])
  const mapper = new CpuDensityColorMap(channels, channels, channels, channels.length, 1, new Uint8ClampedArray(channels.length * 4))
  mapper.update(1.2, 0.1)
  const scale = mapper.scale
  mapper.update(1.2, 20)
  assert.equal(mapper.scale, scale, 'Manual gamma changed metering')
  console.log('PASS: dark default midpoint, independent Gamma and smooth Brightness exposure')

  // 停止後の密度を固定し、実際の UI の描画予約とリセットを検証する。
  const source = readFileSync(new URL('../index.js', import.meta.url), 'utf8')
  const toggle = { checked: false }, control = { value: '3' }, output = { textContent: '3' }
  let drawCalls = 0
  const callbacks = []
  const context = {
    document: { getElementById: id => id === 'buddha-toggle' ? toggle : id.endsWith('-value') ? output : control },
    buddhaRedrawScheduled: false, buddhaRunnerGeneration: 1, buddhaDisplaySuppressed: false,
    buddhaPreservedDisplay: true, buddhaRunner: { brightness: 1.2, gamma: 4.8 },
    BuddhabrotState: { active: false, isViewEnabled: () => false },
    requestAnimationFrame: callback => callbacks.push(callback),
    drawBuddhaDensityChannels: () => drawCalls++,
    redraw: () => assert.fail('Stopped density was replaced by ordinary fractal'),
    console,
  }
  const schedulingStart = source.indexOf('function scheduleBuddhaRedraw()')
  runInNewContext(source.slice(schedulingStart, source.indexOf('let redrawTimeout', schedulingStart)), context)
  context.scheduleBuddhaRedraw()
  context.scheduleBuddhaRedraw()
  assert.equal(callbacks.length, 1, 'Slider changes were not coalesced')
  callbacks.shift()()
  assert.equal(drawCalls, 1, 'View OFF prevented updating Stop-preserved density')
  context.buddhaPreservedDisplay = false
  context.scheduleBuddhaRedraw()
  callbacks.shift()()
  assert.equal(drawCalls, 1, 'Hidden Buddhabrot was repainted')
  context.buddhaPreservedDisplay = true
  context.scheduleBuddhaRedraw()
  context.buddhaDisplaySuppressed = true
  callbacks.shift()()
  assert.equal(drawCalls, 1, 'Turning View OFF must prevent a queued draw from restoring the stopped image')
  context.buddhaDisplaySuppressed = false
  context.scheduleBuddhaRedraw()
  context.buddhaRunnerGeneration++
  callbacks.shift()()
  assert.equal(drawCalls, 1, 'A stale scheduled draw repainted a newer run')
  const resetStart = source.indexOf('function resetControlToDefault(')
  runInNewContext(source.slice(resetStart, source.indexOf('// ============================================================================', resetStart)), context)
  context.applyDefaultAndRefresh('buddha-brightness', 1.2)
  callbacks.shift()()
  assert.equal(drawCalls, 2)
  assert.equal(control.value, '1.2')
  assert.equal(output.textContent, '1.2')
  console.log('PASS: stopped-frame controls/reset, hidden-view guard, coalescing, stale draws and displayed values')

  // 全体の測光は、階級を最初に見つけた順序と、既存の Number 計算を変えない。
  {
    const size = 65_539
    const channels = Array.from({ length: 3 }, () => new Float32Array(size))
    const direct = () => getDensityExposure(...channels.map(x => Array.from(x)))
    const exact = () => assert.equal(getDensityExposure(...channels), direct())
    exact()
    const bits = new Uint32Array(1), sample = new Float32Array(bits.buffer)
    let state = 0x27fce984
    for (const c of channels) {
      for (let i = 0; i < size; i++) {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0
        bits[0] = i % 3 === 0 ? state & 0x7f7fffff : state
        c[i] = i % 7 === 0 ? 0 : sample[0]
      }
      c.set([NaN, -Infinity, Infinity, 0, -0, 2 ** -149, 3.4028234663852886e38])
    }
    exact()
    exact()
    channels[0].reverse()
    exact()
    const shifted = channels.map(c => c.subarray(5, c.length - 1))
    assert.equal(getDensityExposure(...shifted), getDensityExposure(...shifted.map(x => Array.from(x))))
    console.log('PASS: Float32 whole-frame exposure agrees exactly with the legacy ordered histogram')
  }
}
