// 桁の多い BigInt の計算を FFT で行う関数を、BigInt だけの計算と比べる。
import assert from 'node:assert/strict'
import test from 'node:test'
import { fixedMath } from '../customFixedMath.mjs'
import { LEAST_LONG, longComplex, longPower, over, release, reserve, times, timesReal } from '../longComplex.mjs'

const BITS = LEAST_LONG + 1234
const shift = (v, by) => (by >= 0 ? v << BigInt(by) : v >> BigInt(-by))
function random(bits) {
  let text = '0x1'
  while (text.length < bits / 4)
    text += Math.floor(Math.random() * 2 ** 32)
      .toString(16)
      .padStart(8, '0')
  return BigInt(text) & ((1n << BigInt(bits)) - 1n)
}
const near = (found, exact, most, name) =>
  found.forEach((v, i) => {
    const off = v - exact[i]
    assert.ok(off <= most && off >= -most, `${name}: part ${i} is off by ${off.toString(2).length} bits`)
  })
const product = ([a, b], [c, d], bits) => [(a * c - b * d) >> BigInt(bits), (a * d + b * c) >> BigInt(bits)]

test('long products and quotients of every size match BigInt', () => {
  // 大きさの違う値、0 を含む値、1 より大きい値。
  const values = [
    [random(BITS), -random(BITS)],
    [-random(BITS - 5000), random(BITS)],
    [random(BITS + 300), random(BITS + 290)],
    [0n, random(BITS)],
    [-random(BITS), 0n],
  ]
  for (const [i, x] of values.entries())
    for (const [j, y] of values.entries()) {
      near(times(x, y, BITS), product(x, y, BITS), 2n, `product ${i},${j}`)
      const [c, d] = y,
        size = c * c + d * d,
        [re, im] = product(x, [c, -d], 0)
      const quotient = [re, im].map((v) => (v << BigInt(BITS)) / size)
      near(over(x, y, BITS), quotient, 1n << 300n, `quotient ${i},${j}`)
      if (i !== 2 && j !== 2) near(over(x, y, BITS), quotient, 4n, `quotient ${i},${j}`)
    }
  const [a, b] = values[0]
  near([timesReal(a, b, BITS)], [(a * b) >> BigInt(BITS)], 2n, 'real product')
  assert.equal(timesReal(a >> 200_000n, 5n, BITS), null, 'Short factors are left to BigInt')
})

test('long powers match repeated products', () => {
  const a = [random(BITS) >> 1n, -(random(BITS) >> 2n)]
  for (const k of [1, 2, 7, 12]) {
    const { m, e } = longPower(a, k, BITS)
    let exact = a
    for (let i = 1; i < k; i++) exact = product(exact, a, BITS)
    near(
      m.map((v) => shift(v, e)),
      exact,
      1n << 8n,
      `power ${k}`,
    )
  }
  assert.equal(longPower([1n << 99n, 0n], 3, 100), null)
})

test('sums that begin with a subtracted product and squares from two halves match plain products', () => {
  const unit = 18,
    long = longComplex(unit)
  for (const bits of [9000, 41_000, 130_000]) {
    const n = long.digitsFor(bits),
      fine = unit * (n - 1)
    reserve(n)
    const read = (z) => long.toBig(z, fine),
      [a, b, c] = Array.from({ length: 3 }, () => [random(bits), -random(bits)]),
      [x, y, more] = [a, b, c].map((z) => long.keep(long.fromBig(z, bits, n)))
    const spectra = [x, y].map((z) => long.spectrum(z, n)),
      [p, q, r] = [product(a, b, 2 * bits - fine), product(a, a, 2 * bits - fine), c.map((v) => shift(v, fine - bits))]
    const error = 1n << BigInt(unit + 6)
    for (const [name, terms, by, exact] of [
      ['all subtracted', [[...spectra, -1]], 1, p.map((v, i) => r[i] - v)],
      [
        'first subtracted',
        [
          [...spectra, -1],
          [spectra[0], spectra[0]],
        ],
        1,
        p.map((v, i) => r[i] + q[i] - v),
      ],
      ['negative factor', [spectra], -3, p.map((v, i) => r[i] - 3n * v)],
    ])
      near(read(long.products(terms, n, more, by)), exact, error, `${name}, ${bits} bits`)
    release(...spectra)

    const half = long.splitFor(n, 10)
    if (!half) continue
    const upper = long.spectrum(long.top(x, half), half)
    near(
      read(long.squareWith(x, half, upper, 2, more)),
      q.map((v, i) => 2n * v + r[i]),
      error,
      `split square, ${bits} bits`,
    )
  }
  reserve(long.digitsFor(130_000))
  assert.ok(long.splitFor(long.digitsFor(130_000), 10) > 0, 'The split square must be covered')
})

test('fixed-point products share the transforms of a square without changing the result', () => {
  const quick = fixedMath(BITS, null, true),
    exact = fixedMath(BITS)
  const [x, y, other] = [random(BITS), -random(BITS), random(BITS - 7)]
  near([quick.squareDifference(x, y)], [exact.squareDifference(x, y)], 4n, 'difference of squares')
  // 直前の二乗で求めた積と、覚えていない組の積。
  for (const [a, b] of [
    [x, y],
    [y, x],
    [x + x, y],
    [x, other],
    [other, y],
    [x, 0n],
  ])
    near([quick.mul(a, b)], [exact.mul(a, b)], 4n, 'product')
})
