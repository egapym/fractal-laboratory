import assert from 'node:assert/strict'
import test from 'node:test'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { deltaProgram, makeDelta } from '../customPerturbation.mjs'
import { FxP } from '../fxp.mjs'
import { CUBIC_STRIDE, usesCubic } from '../rebasedCubic.mjs'
import { FIRST_LEVEL, isLocked, canShareKernel, NEVER, prepareRebase } from '../rebasedPerturbation.mjs'
import { trapMeasure } from '../rebasedTrap.mjs'
import { SERIES_STRIDE } from '../rebasedTrapSeries.mjs'

const BITS = 160
function prepare(iterationFunction, x, y, { trap = null, exponent = 44, ...options } = {}) {
  const unit = 1n << BigInt(BITS), half = unit >> BigInt(exponent)
  const place = (v) => BigInt(Math.round(v * 2 ** 44)) * (unit >> 44n)
  const corner = (sign) => [new FxP(place(x) + sign * half, BITS), new FxP(place(-y) + sign * half, BITS)]
  const deep = new CustomDeepZoom({
    w: 32, h: 32, frameWidth: 32, frameHeight: 32, xOffset: 0, yOffset: 0, maxIter: 400, escapeRadius: 4, smooth: true, supersampling: 0,
    fractalType: 'custom', iterationFunction, z0: [0, 0], frameTopLeft: corner(-1n), frameBottomRight: corner(1n), precision: BITS,
    requiredPrecision: exponent + 8, ...options,
  }, () => false, true, undefined, true)
  const [reference] = deep.references
  return { deep, reference, data: prepareRebase(deep, reference, trap) }
}

// 表のすべての区間について、差分の上限と下限の近くで visit を呼ぶ。
function eachBlock({ deep, reference, data }, visit) {
  const step = makeDelta(deltaProgram(deep.task.iterationFunction))
  const { table, bases, stride, last, exponent } = data
  let tested = 0
  bases.forEach((base, l) => {
    const length = 1 << (l + FIRST_LEVEL)
    for (let k = 0; 1 + (k + 1) * length <= last; k++) {
      const at = (base + stride * k) * 4, radius = table[at + 12 + 22], floor = table[at + 12 + 23]
      if (radius <= NEVER) continue
      for (const [turn, share] of [[0.4, 0.95], [2.1, 0.95], [4.4, 0.95], [1.2, 2 ** -5]]) {
        const size = 2 ** radius * share
        if (floor > NEVER && size < 2 ** floor * 1.5) continue
        const d = [size * Math.cos(turn), size * Math.sin(turn)], dc = [0.9 * 2 ** -exponent, -0.8 * 2 ** -exponent]
        let moved = d
        const points = []
        for (let n = 0; n < length; n++) {
          const m = 1 + k * length + n
          moved = Array.from(step(reference.orbit[m], reference.c, moved, dc, m, reference.orbit))
          points.push(reference.orbit[m + 1].map((v, i) => v + moved[i]))
        }
        visit({ at, d, dc, moved, points, length, exponent })
        tested++
      }
    }
  })
  return tested
}

// WGSL の cubicMap と同じ順に係数を読む。
function evaluate(table, at, [x, y], [u, w], exponent) {
  const out = [0, 0], p = at + 12
  const ka = 2 ** table[at + 8], kb = 2 ** table[at + 9], e = 2 ** exponent, unit = 2 ** table[at + 11]
  for (let r = 0; r < 2; r++) {
    const q = (i) => table[p + 2 * i + r] / (i < 3 ? unit : unit * unit), m = (i) => table[p + 14 + 4 * r + i]
    out[r] = ka * (table[at + 2 * r] * x + table[at + 2 * r + 1] * y + q(0) * x * x + q(1) * x * y + q(2) * y * y +
      q(3) * x ** 3 + q(4) * x * x * y + q(5) * x * y * y + q(6) * y ** 3 +
      e * (u * (m(0) * x + m(1) * y) + w * (m(2) * x + m(3) * y))) +
      kb * (table[at + 4 + 2 * r] * u + table[at + 5 + 2 * r] * w)
  }
  return out
}

const views = [
  ['z^2 + c', -0.7436438870371587, 0.13182590420531197],
  ['z^3 + c', -0.1, 0.8571],
  ['(|Re(z)| - i*|Im(z)|)^2 + c', -1.7561, 0.0281],
  ['tan(z)^2 + c', 0.31, 0.52],
  ['z*z + c/(1+abs2(z))', -0.51, 0.63],
  ['exp(z*c) - 1 + c', 0.21, 0.4],
  ['z*z + 0.1*cosh(z)*sin(c) + c', -0.41, 0.55],
  ['z*z + 0.2*|z| + c', -0.62, 0.41],
  ['z^2.5 + c', 0.33, 0.61],
  ['z*z + 0.1*arg(z) + c', -0.32, 0.61],
  ['rotate(z*z,0.01*n) + c', -0.2, 0.31],
]

test('三次式の区間は、一反復ずつ進めた差分と f32 の丸め程度で一致する', () => {
  for (const [formula, x, y] of views) {
    const scene = prepare(formula, x, y)
    assert.ok(scene.data?.cubic, formula)
    assert.equal(scene.data.stride, 3 + CUBIC_STRIDE)
    const { table } = scene.data
    let wide = 0
    const tested = eachBlock(scene, ({ at, d, dc, moved, exponent }) => {
      const actual = evaluate(table, at, d, dc, exponent), size = Math.hypot(...d)
      const line = 2 ** table[at + 8] * Math.hypot(table[at], table[at + 1], table[at + 2], table[at + 3]) * size
      const error = Math.hypot(actual[0] - moved[0], actual[1] - moved[1]) / Math.max(line, Math.hypot(...moved))
      assert.ok(error < 2 ** -19, `${formula} ${at} 2^${Math.log2(size).toFixed(1)}: 2^${Math.log2(error).toFixed(1)}`)
      // 一次式だけの範囲より大きい差分も受け持つ。
      if (table[at + 12 + 22] > table[at + 10] + 6) wide++
    })
    assert.ok(tested > 8 && wide > tested / 4, `${formula} ${tested} ${wide}`)
  }
})

test('区間の軌道配色は、差分を加えた軌道を一点ずつ集計した値と一致する', () => {
  const modes = ['tia', 'distance_closest', 'distance_farthest', 'distance_average', 'capture_first']
  for (const mode of modes) for (const shape of mode === 'tia' ? ['point'] : ['cross', 'ring', 'point', 'line', 'parabola', 'triangle', 'square']) {
    const trap = { mode, shape, size: 0.6, angle: 0.3, threshold: 0.3, tx: 0.1, ty: 0.15 }
    for (const [formula, x, y] of [views[0], views[3], views[4]]) {
      const scene = prepare(formula, x, y, { trap }), { table } = scene.data
      assert.equal(scene.data.stride, 3 + CUBIC_STRIDE + SERIES_STRIDE)
      const measure = trapMeasure(trap, scene.reference.c)
      const tested = eachBlock(scene, ({ at, d, points, length }) => {
        const [s, gx, gy, count, xx, xy, yy] = table.subarray(at + 36, at + 43), unit = 2 ** table[at + 11]
        const [u, v] = d.map((x) => x / unit)
        const value = s + gx * u + gy * v + xx * u * u + xy * u * v + yy * v * v
        const list = points.map((p) => measure(...p)), seen = list.filter((d) => d !== null)
        const label = `${mode} ${shape} ${formula} ${at}`
        if (mode === 'capture_first') assert.equal(count, list.findIndex((d) => d !== null) + 1, label)
        else if (mode === 'distance_average' || mode === 'tia') assert.equal(count, seen.length, label)
        else assert.equal(count > 0, seen.length > 0, label)
        if (!seen.length) return
        const sums = mode === 'distance_average' || mode === 'tia'
        const expected = sums ? seen.reduce((a, b) => a + b) : mode === 'capture_first' ? seen[0]
          : Math[mode === 'distance_closest' ? 'min' : 'max'](...seen)
        assert.ok(Math.abs(value - expected) < 2 ** -19 * (sums ? length : 1), `${label}: ${value} ${expected}`)
      })
      assert.ok(tested > 4, `${mode} ${shape} ${formula} ${tested}`)
    }
  }
})

test('広い画面、長い参照、画像のトラップでは一次式の区間だけを使う', () => {
  const program = deltaProgram('z^2 + c')
  assert.ok(usesCubic(program, 1000, 40))
  assert.equal(usesCubic(program, 1000, 20), false)
  assert.equal(usesCubic(program, 2 ** 20, 40), false)
  const image = { mode: 'distance_closest', shape: 'bitmap', size: 1, bitmapWidth: 2, bitmapHeight: 2, bitmapData: new Uint8Array(16).fill(255) }
  assert.equal(prepare(...views[0], { trap: image }).data.cubic, false)
})

test('反復番号と定数の遅延を読む式は、参照と同じ番号のまま共通カーネルを使う', () => {
  for (const formula of ['z*z + c + 0.2*zDelay(5)', 'z*z + c + 0.1*zAt(3)', 'rotate(c,-n)*(z+1/z)']) {
    const program = deltaProgram(formula)
    assert.ok(isLocked(program) && canShareKernel(program, formula), formula)
    const { data } = prepare(formula, 0.11, 0.23)
    // 履歴の差分は区間へまとめられない。反復番号だけなら定数として扱える。
    if (program.history) assert.deepEqual([data.bases.length, data.cubic], [0, false], formula)
    else assert.ok(data.cubic, formula)
  }
  for (const formula of ['z*z + c + 0.1*zDelay(n/2)', 'z*z + c + 0.1*zDelay(100)'])
    assert.ok(!canShareKernel(deltaProgram(formula), formula), formula)
})
