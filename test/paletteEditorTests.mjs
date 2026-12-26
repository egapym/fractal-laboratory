import test from 'node:test'
import assert from 'node:assert/strict'
import { defaultWaves, editableCopy, PRESETS, parseCondition, getPalette, initPallet, readWaves, renderColorTable, RGB_WAVES, waveColor } from '../palette.js'

test('余弦波の色はチャンネル、位相、周期数を反映する', () => {
  const waves = defaultWaves()
  assert.equal(getPalette('rgb_waves'), RGB_WAVES)
  assert.equal(waveColor(waves, 0)[0], 255)
  assert.equal(waveColor(waves, 0.5)[0], 0)
  waves[1].amplitude = 0
  waves[1].median = 0.2
  assert.equal(waveColor(waves, 0.75)[1], 51)
  waves[2].cycles = 2
  assert.equal(waveColor(waves, 0)[2], waveColor(waves, 0.5)[2])
})

test('共有リンクの復元で値の範囲を検証し、参照を共有しない', () => {
  const waves = defaultWaves()
  const copy = readWaves(waves)
  copy[0].phase = 90
  assert.equal(waves[0].phase, 0)
  for (const invalid of [null, [], {}, [null, null, null], ...[
    { phase: Infinity }, { cycles: -1 }, { median: 1.1 }, { amplitude: '1' },
  ].map((field) => [{ ...waves[0], ...field }, waves[1], waves[2]])]) {
    assert.equal(readWaves(invalid), null)
  }
})

test('条件式は演算の優先順位と括弧を守り、任意コードや不完全な式を拒否する', () => {
  const matches = parseCondition('n % 6 < 3 && s == 1 || !(n >= 10)')
  assert.equal(matches(12, 1), true)
  assert.equal(matches(12, 2), false)
  assert.equal(matches(9, 2), true)
  assert.equal(parseCondition('(n + 2) * 3 == 12')(2, 1), true)
  for (const invalid of ['', 'n >>> 1', 's = 2', 'n +', '(n', 'n.constructor', 'alert(1)', '!'.repeat(160) + 'n']) {
    assert.equal(parseCondition(invalid), null)
  }
})

test('Stripe と Grid の既定条件は反復回数と符号をそれぞれ判定する', () => {
  const pixels = new Uint8ClampedArray(16)
  const yellow = [255, 255, 0, 255]
  const blue = [0, 0, 255, 255]
  const black = [0, 0, 0, 255]
  for (const id of ['stripe', 'grid']) {
    getPalette(id).renderPixels(pixels, null, [2, 4, 5, 6], null, [0, 1, 2, 2])
    assert.deepEqual([...pixels], [black, ...(id === 'stripe' ? [blue, yellow, blue] : [yellow, blue, blue])].flat())
  }
})

test('初期RGB波形はMandelbrotと一致し、各プリセットの編集開始時も元の画素を保つ', () => {
  const presets = PRESETS.filter((item) => item.supportsSmooth)
  assert.equal(presets.length, 11)
  for (const item of presets) {
    const copy = editableCopy(item)
    for (const rotate of [-180, 0, 90]) {
      const expected = initPallet(item, 5, rotate, null, 1000)
      assert.deepEqual(initPallet(copy, 5, rotate, null, 1000), expected, item.name)
      if (item.id === 'mandelbrot') assert.deepEqual(initPallet(RGB_WAVES, 5, rotate, null, 1000), expected)
    }
    copy.waves[1].phase = 360
    assert.ok(copy.getColor(0, -180).every(Number.isFinite))
  }
})

test('the color table is written as RGBA with the next color and smooth alpha in the overlay', () => {
  const table = new Uint8ClampedArray(Array.from({ length: 24 }, (_, i) => i * 10 + 5))
  const values = new Int32Array([0, 2, 3, 5])
  const smooth = new Uint8Array([0, 127, 128, 255])
  const base = new Uint8ClampedArray(16), overlay = new Uint8ClampedArray(16)
  renderColorTable(base, overlay, values, smooth, null, table, true)
  // 表の外側は透明な黒として扱う。
  const color = (i, channel) => table[i * 4 + channel] ?? 0
  assert.deepEqual([...base], [...values].flatMap((i) => [0, 1, 2, 3].map((channel) => color(i, channel))))
  assert.deepEqual([...overlay], [...values].flatMap((i, k) => [color(i + 1, 0), color(i + 1, 1), color(i + 1, 2), smooth[k]]))
  const untouched = overlay.slice()
  renderColorTable(base, overlay, values, smooth, null, table, false)
  assert.deepEqual(overlay, untouched)
})
