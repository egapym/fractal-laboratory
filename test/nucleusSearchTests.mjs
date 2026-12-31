// 作った核が、指定した深さの相似形の核になっていることと、共有リンクが同じ画角を開くことを確かめる。
import assert from 'node:assert/strict'
import test from 'node:test'
import { fixedFormula } from '../customFixedFormula.mjs'
import { fixedPoint } from '../deepReference.mjs'
import { decodeSettings, readLinkParams } from '../settingsState.mjs'
import { formatDecimal, formatZoom, nucleusLink, parseZoom } from './findNucleus.mjs'
import { findNuclei, logOf } from './nucleusSearch.mjs'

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
