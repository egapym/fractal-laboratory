// 作った核が、指定した深さの相似形の核になっていることと、共有リンクが同じ画角を開くことを確かめる。
import assert from 'node:assert/strict'
import test from 'node:test'
import { fixedFormula } from '../customFixedFormula.mjs'
import { fixedPoint } from '../deepReference.mjs'
import { decodeSettings, readLinkParams } from '../settingsState.mjs'
import { formatDecimal, formatZoom, nucleusLink, parseZoom } from './findNucleus.mjs'
import { iterationsFor, randomDepth } from '../miniCopies.mjs'
import {
  findNearestNucleus,
  findNuclei,
  findRandomNucleus,
  logOf,
  nucleusView,
  UnsupportedFormula,
} from '../nucleusSearch.mjs'

const first = (options) => findNuclei(options).next().value
const sizeOf = (z, bits) => Math.max(...z.map((v) => logOf(v, bits)))

// 探索とは別の桁数で、z0 からの距離（log2）を一反復ずつ返す。
function distances(formula, z0, c, from, count) {
  const bits = from + 256,
    { evaluate } = fixedFormula(formula, bits),
    start = z0.map((v) => fixedPoint(v, 0, bits))
  const wide = c.map((v) => v << 256n),
    found = []
  for (let n = 0, z = start; n < count; n++) {
    z = evaluate({ z, c: wide, n: 0, history: [] })
    found.push(
      sizeOf(
        z.map((v, i) => v - start[i]),
        bits,
      ),
    )
  }
  return found
}

// 相似形の核から、画面の座標で offset だけ離れた c が、periods 周期の間に脱出するかどうか。
function escapes(formula, z0, { c, bits, depth, period }, offset, periods) {
  const { evaluate } = fixedFormula(formula, bits),
    limit = 4n << BigInt(bits)
  const point = c.map((v, i) => v + fixedPoint(offset[i], -Math.round(depth), bits))
  for (let n = 0, z = z0.map((v) => fixedPoint(v, 0, bits)); n < period * periods; n++) {
    z = evaluate({ z, c: point, n: 0, history: [] })
    if (!z || z.some((v) => v > limit || v < -limit)) return true
  }
  return false
}

const formulas = [
  ['z^2 + c'],
  ['z^3 + c'],
  ['conj(z)^2 + c'],
  ['(|Re(z)| + i*|Im(z)|)^2 + c'],
  ['z^2 + (0.25+0.1i)*z^3 + c'],
  ['z^2/(1+0.2*z^2) + c'],
  ['sin(z^2) + c'],
  ['c*z*(1-z)', [0.5, 0]],
]
for (const [formula, z0 = [0, 0]] of formulas) {
  test(`${formula} has a nucleus at the requested depth`, () => {
    for (const depth of [80, 700]) {
      const nucleus = first({ formula, z0, depth }),
        { c, bits, period } = nucleus
      assert.ok(nucleus.depth >= depth && nucleus.depth < depth + 12, `depth ${nucleus.depth}`)
      const near = distances(formula, z0, c, bits, period),
        gap = near.pop()
      // 途中では z0 から離れ、一周期後だけ、相似形の中の動きよりずっと近くへ戻る。
      assert.ok(Math.min(...near) > -12, `returns early: ${Math.min(...near)}`)
      assert.ok(gap < -depth / 3 - 100, `gap 2^${gap}`)
      // 核のそばは脱出せず、相似形の外は脱出する。
      assert.equal(escapes(formula, z0, nucleus, [0.05, 0.05], 24), false)
      assert.equal(escapes(formula, z0, nucleus, [40, 40], 24), true)
    }
  })
}

test('the reported size of a z^2 + c copy agrees with its derivatives', () => {
  const { c, bits, depth, period } = first({ formula: 'z^2 + c', depth: 300, seed: 2 }),
    unit = BigInt(bits)
  const times = ([a, b], [p, q]) => [(a * p - b * q) >> unit, (a * q + b * p) >> unit]
  const one = [1n << unit, 0n],
    size = ([x, y]) => logOf(x * x + y * y, 2 * bits) / 2
  let z = [...c],
    byC = one,
    byZ = one
  for (let n = 1; n < period; n++) {
    const twice = z.map((v) => 2n * v)
    byZ = times(twice, byZ)
    byC = times(twice, byC).map((v, i) => v + one[i])
    z = times(z, z).map((v, i) => v + c[i])
  }
  assert.ok(Math.abs(size(byC) + size(byZ) - depth) < 1)
})

test('the same seed gives the same nuclei, and different ones follow', () => {
  const take = (seed) => [...findNuclei({ formula: 'z^2 + c', depth: 60, seed }).take(3)].map(({ c }) => c.join())
  assert.deepEqual(take(3), take(3))
  assert.equal(new Set(take(3)).size, 3)
})

test('formulas without a nucleus are rejected with a reason', () => {
  assert.throws(() => first({ formula: 'c*z*(1-z)', depth: 60 }), /not an exact critical point/)
  assert.throws(() => first({ formula: 'z^2 + zAt(1) + c', depth: 60 }), /only on z and c/)
  assert.equal(first({ formula: 'z^2 + 1', depth: 60, attempts: 20 }), undefined)
})

test('the shared link opens the copy at the size of a zoom-1 view', () => {
  const formula = 'z^2 + (0.25+0.1i)*z^3 + c',
    nucleus = first({ formula, depth: 200 }),
    { c, bits, depth } = nucleus
  const options = { formula, z0: [0, 0], radius: 4, iterations: 123_456, url: 'http://localhost:3030/' }
  const settings = decodeSettings(readLinkParams(new URL(nucleusLink(nucleus, options)))),
    { scale } = settings.zoom
  assert.ok(Math.abs(logOf(BigInt(settings.zoom.bigInt), scale) - depth) < 1e-6)
  // 画面の虚部は下が正。
  const center = settings.center.map(({ bigInt }) => BigInt(bigInt)),
    nucleusAt = [c[0], -c[1]].map((v) => v >> BigInt(bits - scale))
  assert.deepEqual(center, nucleusAt)
  const { iterationFunction, fractalType, fractalDataPresetIndex, max_iter } = settings
  assert.deepEqual(
    { iterationFunction, fractalType, fractalDataPresetIndex, max_iter },
    { iterationFunction: formula, fractalType: 'custom', fractalDataPresetIndex: 'preset:-1', max_iter: 123_456 },
  )
  assert.equal(nucleusLink({ c, bits: 300_000, depth: 250_000 }, options), null)
})

test('zoom values beyond double precision are read and written', () => {
  assert.equal(parseZoom('2^20000'), 20000)
  assert.ok(Math.abs(parseZoom('1.5e5000') - (Math.log2(1.5) + 5000 * Math.log2(10))) < 1e-6)
  assert.equal(formatZoom(parseZoom('2.5e5000')), '2.50e5000')
  for (const text of ['5', 'abc', '1e-9', '']) assert.throws(() => parseZoom(text), /--zoom/)
  assert.equal(formatDecimal(-5n, 2, 3), '-1.250')
  assert.equal(formatDecimal(1n, 2, 3), '0.250')
})

// 画面の座標（虚部は上が正）と倍率から、近くの核を探す。
const nearby = (formula, x, y, zoom, options = {}) =>
  findNearestNucleus({
    formula,
    center: [x, y].map((v) => fixedPoint(v, 0, 192)),
    bits: 192,
    depth: Math.log2(zoom),
    aspect: 0.7,
    ...options,
  })
const near = (nucleus) => nucleus.c.map((v) => Number(rescaled(v, nucleus.bits)) / 2 ** 60)
const rescaled = (v, bits) => (bits > 60 ? v >> BigInt(bits - 60) : v << BigInt(60 - bits))

test('the nearest copy to the tip of the antenna is the well-known largest one', () => {
  const found = nearby('z^2 + c', -1.75, 0.001, 4),
    [x, y] = near(found)
  assert.equal(found.period, 3)
  assert.ok(Math.abs(x + 1.7548776662466927) < 1e-15 && Math.abs(y) < 1e-15, `${x}, ${y}`)
})

test('the nearest search picks the closest copy of similar size, not the largest in the view', () => {
  // 周期 3 と 4 の相似形の間で、中心を少しずつ動かす。
  const copies = { 3: -1.7548776662466927, 4: -1.9407998065294848 }
  for (const [period, x] of Object.entries(copies))
    for (const offset of [-0.004, 0.004]) {
      const found = nearby('z^2 + c', x + offset, 0, 2)
      assert.equal(found.period, Number(period), `${x} + ${offset}`)
    }
})

test('the nearest search stays at the copy it moved to', () => {
  for (const [formula, z0 = [0, 0]] of formulas)
    for (const [x, y, zoom] of [
      [-0.5, 0, 1],
      [-0.7436438870371587, 0.1318259042053119, 1000],
      [-0.1, 0.1, 1e30],
    ]) {
      const found = nearby(formula, x, y, zoom, { z0 })
      assert.ok(!found.centered, formula)
      // 画面の形が違っても、全体が見える画角からは動かない。
      for (const aspect of [1, 0.7, 0.3]) {
        const { center, zoom: fitted } = nucleusView(found, aspect),
          options = { formula, z0, bits: center[0].scale, depth: logOf(fitted.bigInt, fitted.scale), aspect }
        const again = findNearestNucleus({ ...options, center: [center[0].bigInt, -center[1].bigInt] })
        assert.ok(again.centered, `${formula} moved from period ${found.period} to ${again.period}`)
        assert.equal(again.period, found.period)
      }
    }
})

test('the nearest search recognizes a deep copy, and one exactly in the center of a wider view', () => {
  for (const [digits, seed] of [[200, 1], [293, 1011], [300, 1013], [1000, 2]]) {
    const depth = digits / Math.log10(2)
    const { center, zoom, nucleus } = findRandomNucleus({
      formula: 'z^2 + c', center: [0n, 0n], bits: 64, depth: 0, aspect: 0.64, seed, least: depth - 3, most: depth + 3, reach: depth,
    })
    const again = (out) =>
      findNearestNucleus({
        formula: 'z^2 + c', center: [center[0].bigInt, -center[1].bigInt], bits: center[0].scale,
        depth: logOf(zoom.bigInt, zoom.scale) - out, aspect: 0.64,
      })
    const same = again(0)
    assert.ok(same?.centered && same.period === nucleus.period, `1e${digits}: moved to period ${same?.period}`)
    assert.ok(again(5), `1e${digits}: nothing in the wider view`)
  }
})

test('the nearest search widens the view inside and outside the set', () => {
  for (const [x, y, zoom] of [
    [-0.1, 0.1, 16],
    [-0.1, 0.1, 1e30],
    [1, 1, 4],
  ])
    assert.ok(nearby('z^2 + c', x, y, zoom)?.period > 2, `${x}, ${y}`)
  // 図形から遠く離れていても、図形の中の相似形へ戻れる。
  for (const [x, y, zoom] of [
    [100, 100, 1],
    [1000, -1000, 1e6],
  ])
    assert.ok(nearby('z^2 + c', x, y, zoom)?.period > 2, `${x}, ${y}`)
})

test('the nearest search finds a copy that returns exactly to z0 for other formulas', () => {
  for (const [formula, z0 = [0, 0]] of formulas) {
    const found = nearby(formula, -0.5, 0, 1, { z0 })
    assert.ok(found, formula)
    const steps = distances(formula, z0, found.c, found.bits, found.period)
    assert.ok(steps.at(-1) < -64, `${formula}: ${steps.at(-1)}`)
    assert.ok(Math.min(...steps.slice(0, -1), 0) > -40, `${formula}: returned before the period`)
    // 中心は脱出せず、相似形の幅の 4 倍離れると脱出する。
    assert.ok(!escapes(formula, z0, found, [0, 0], 30), formula)
    assert.ok(
      [
        [4, 0],
        [0, 4],
        [-4, 0],
        [0, -4],
      ].some((offset) => escapes(formula, z0, found, offset, 60)),
      formula,
    )
  }
})

test('unsupported formulas and starting values are reported', () => {
  for (const [formula, z0] of [
    ['z^2 + c + 0.01*sin(n*z)', [0, 0]],
    ['z^2 + c', [0.3, 0]],
    ['sin(z) + c', [0, 0]],
  ])
    assert.throws(() => nearby(formula, -0.5, 0, 1, { z0 }), UnsupportedFormula, formula)
})

test('a wide window shows the whole copy', () => {
  const nucleus = first({ formula: 'z^2 + c', depth: 80 }),
    zoom = (aspect) => logOf(nucleusView(nucleus, aspect).zoom.bigInt, nucleusView(nucleus, aspect).zoom.scale)
  assert.ok(Math.abs(zoom(1) - nucleus.depth) < 1e-9)
  assert.ok(Math.abs(zoom(0.3125) - nucleus.depth + 1) < 1e-9)
})

test('random moves use the chosen magnification and enough iterations', () => {
  for (const [least, most, ...range] of [
    [17, 332, 17, 332],
    [0, 332, 10, 332],
    [100, 100, 100, 100],
    [-5, 5, 5, 5],
    [-5, -1, -1, -1],
  ])
    assert.deepEqual(
      [0, 1].map((v) => Math.round(randomDepth(least, most, () => v))),
      range,
    )
  assert.equal(iterationsFor(100), 5000)
  assert.equal(iterationsFor(3), 1000)
  assert.equal(iterationsFor(12_000), 100_000)
})

test('random moves can keep the current zoom', () => {
  const move = (depth, seed, center = [0n, 0n], bits = 64) =>
    findRandomNucleus({ formula: 'z^2 + c', center, bits, depth, aspect: 0.625, seed })
  for (const depth of [14, 40.5, 400]) {
    const places = [1, 2, 3, 4, 5, 6].map((seed) => {
      const { zoom, center } = move(depth, seed)
      assert.equal(zoom, null, `zoom changed at 2^${depth}`)
      return center.map(({ bigInt, scale }) => bigInt >> BigInt(scale - 60)).join()
    })
    assert.ok(new Set(places).size >= 3, `${new Set(places).size} places at 2^${depth}`)
  }
  // 浅い倍率では、相似形が見える倍率まで拡大する。
  const { zoom } = move(0, 1)
  assert.ok(logOf(zoom.bigInt, zoom.scale) > 7)
  // いま中央にある相似形は選ばない。
  const shown = move(40, 1)
  const again = move(40, 1, [shown.center[0].bigInt, -shown.center[1].bigInt], shown.center[0].scale)
  assert.notDeepEqual(again.center, shown.center)
})

test('random moves stay within the depth range', () => {
  const move = (formula, range, options) => {
    const [least, most] = range.map((digits) => digits / Math.log10(2))
    return findRandomNucleus({ formula, center: [0n, 0n], bits: 64, depth: 0, aspect: 0.3, least, most, ...options })
  }
  for (const [formula, ...ranges] of [
    ['z^2 + c', [0, 100], [5, 100], [50, 50], [99.5, 101], [300, 300], [1000, 1010]],
    ['z^3 + c', [5, 100], [50, 50]],
    ['(|Re(z)| + i*|Im(z)|)^2 + c', [5, 100], [50, 50]],
    ['sin(z^2) + c', [5, 100], [50, 50]],
  ])
    for (const range of ranges)
      for (const seed of [1, 2, 3]) {
        const reach = randomDepth(range[0] / Math.log10(2), range[1] / Math.log10(2), () => (seed - 1) / 2)
        // 横長の画面で縮めた後の倍率が、範囲に収まる。
        const found = move(formula, range, { seed, reach })
        assert.ok(found, `nothing for ${formula} in ${range}, seed ${seed}`)
        const zoom = logOf(found.zoom.bigInt, found.zoom.scale) * Math.log10(2)
        assert.ok(zoom >= range[0] && zoom <= range[1] + 1e-9, `1e${zoom} is outside ${range} for ${formula}`)
      }
  // 相似形のない浅い範囲や、周期の上限の中で届かない深さでは、範囲の外へ移らない。
  for (const range of [
    [0, 1],
    [60_000, 60_000],
  ])
    assert.equal(move('z^2 + c', range, { seed: 1, reach: range[1] / Math.log10(2) }), null)
})
