import assert from 'node:assert/strict'
import { CpuDensityColorMap, mapBuddhabrotFrame } from '../buddhabrotCpuColorMap.mjs'
import { getDensityExposure, mapDensityChannel } from '../buddhabrotExposure.mjs'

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
const steps = 100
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
