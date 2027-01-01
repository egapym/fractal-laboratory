// 周期軌道を長く回る核を、回る部分をまとめて求める計算と、描画に使う短い軌道を、一反復ずつの計算と比べる。
import assert from 'node:assert/strict'
import test from 'node:test'
import { coilOf, coilShown, findCoil, rememberCoil, searchCoil, searchShown } from '../coiledOrbit.mjs'
import { fixedFormula } from '../customFixedFormula.mjs'
import { runHere, runSegment } from '../cyclePassage.mjs'
import { lengthFor, longComplex, release, reserve, RoundingError } from '../longComplex.mjs'
import { findNuclei, logOf } from '../nucleusSearch.mjs'

const sizeOf = (z, bits) => Math.max(...z.map((v) => logOf(v, bits)))
const shift = (v, by) => (by >= 0 ? v << BigInt(by) : v >> BigInt(-by))
const sub = (a, b) => a.map((v, i) => v - b[i])
const random = (bits) => {
  let text = '0x1'
  for (; text.length < bits / 4; )
    text += Math.floor(Math.random() * 2 ** 32)
      .toString(16)
      .padStart(8, '0')
  return BigInt(text) & ((1n << BigInt(bits)) - 1n)
}
const point = (bits) => [random(bits), -random(bits)]

// 核の軌道を、十分な桁で一反復ずつ進めた点。
function orbit(formula, c, bits, count, start = [0, 0]) {
  const wide = bits + 256,
    { evaluate } = fixedFormula(formula, wide),
    at = c.map((v) => v << 256n),
    points = [start.map((v) => BigInt(v) << BigInt(wide))]
  for (let n = 0; n < count; n++) points.push(evaluate({ z: points[n], c: at, n: 0, history: [] }))
  return { points, bits: wide }
}

// SIMD の記憶域がある場合とない場合の両方で、変換の長さが切り替わる桁数を含めて確かめる。
test('long complex products match BigInt with and without SIMD', () => {
  const unit = 20,
    long = longComplex(unit)
  const lengths = new Set()
  for (const simd of [false, true]) {
    for (const bits of [300, 2000, 5100, 13_000, 41_000, 70_000, 200_000]) {
      const n = long.digitsFor(bits),
        fine = unit * (n - 1),
        [a, b] = [point(bits), point(bits)],
        [x, y] = [a, b].map((z) => long.fromBig(z, bits, n))
      if (simd) reserve(n)
      lengths.add(lengthFor(2 * n))
      assert.deepEqual(long.toBig(x, bits), a, `digits of ${bits} bits`)
      const check = (name, found, [re, im]) =>
        assert.ok(
          sizeOf(sub(long.toBig(found, fine), [shift(re, fine - 2 * bits), shift(im, fine - 2 * bits)]), fine) <
            (3 * unit) / 2 - fine + unit,
          `${name}: ${bits} bits, SIMD ${simd}`,
        )
      const [p, q] = [
        [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]],
        [a[0] * a[0] - a[1] * a[1], 2n * a[0] * a[1]],
      ]
      check('product', long.mul(x, y), p)
      check('square', long.square(x), q)
      const spectra = [long.spectrum(x, n), long.spectrum(y, n)]
      check('sum of products', long.products([[...spectra], [spectra[0], spectra[0], -1]], n), sub(p, q))
      release(...spectra)
    }
  }
  assert.ok(
    [...lengths].some((n) => n % 3 === 0) && [...lengths].some((n) => n % 3),
    'Both transform lengths must be covered',
  )
  // 一桁が大きすぎて整数を読み取れないときは、誤った積を返さない。
  const wide = longComplex(25),
    digits = Float64Array.from({ length: 2 * 4000 }, () => Math.round((Math.random() - 0.5) * 2 ** 25))
  assert.throws(() => wide.square(digits), RoundingError)
})

for (const [formula, digits, seed, start = [0, 0]] of [
  ['z^2+c', 4200, 1],
  ['z^3+c', 5800, 5],
  ['(z^2+c)^2+c', 4100, 2],
  ['3*z^3-5*z^2+c', 4000, 2],
  ['z^4+0.3*z^2+c', 4100, 3],
  // 微分を差分から求める式。共役の関数になる反復があるものと、一周期に奇数回現れるものも含める。
  ['c*(z+1/z)', 4000, 1, [1, 0]],
  ['(|Re(z)| - i*|Im(z)|)^2 + c', 4000, 1],
  ['conj(z)^2+c', 4400, 1],
]) {
  test(`deep nucleus of ${formula} is found by passing the repelling cycle at once`, () => {
    const options = { formula, z0: start, depth: digits * Math.log2(10), seed, approach: 8 },
      later = findNuclei({ ...options, later: true }).next().value
    assert.equal(typeof later.work, 'function', 'The direct method was used')
    const { c, bits, period, depth } = runHere(later.work())
    const { points, bits: wide } = orbit(formula, c, bits, period, start),
      back = (z) => sizeOf(sub(z, points[0]), wide)
    // 始点へ戻るまでのずれは、核の位置の誤差の 2^(深さの半分から三分の二) 倍になる。
    // 核の位置には、相似形の大きさより細かい桁も余分に残す。その桁まで正しければ、ここまで近くへ戻る。
    assert.ok(back(points[period]) < Math.min(-depth / 4 - 60, depth - bits), `Does not return: 2^${back(points[period])}`)
    assert.ok(
      points.slice(1, period).every((z) => back(z) > -depth / 4),
      'Returns earlier',
    )
    // 途中の桁で返す核は、残りの計算を終えた核と同じものを指す。
    assert.ok(
      sizeOf(
        sub(
          later.c.map((v) => shift(v, bits - later.bits)),
          c,
        ),
        bits,
      ) < -later.certain,
    )

    // 短い軌道の点は、一反復ずつ進めた軌道の、対応する点と同じになる。
    const coil = coilOf({ formula, start, c, bits })
    assert.equal(coil.period, period)
    assert.ok(coil.points.length < 400 && coil.rounds > 500, `${coil.points.length} points, ${coil.rounds} rounds`)
    const skipped = coil.cycle * coil.rounds - 1
    coil.points.forEach((z, n) => {
      const exact = points[n <= coil.at ? n : n + skipped].map((v) => shift(v, coil.scale - wide))
      assert.ok(sizeOf(sub(z, exact), coil.scale) < -200, `point ${n} of ${coil.points.length}`)
    })

    // 画面の中心が核から離れていても、同じ核を求め直せる。
    const away = BigInt(Math.floor(bits - depth)),
      center = [c[0] + (3n << away), c[1] - (1n << away)],
      found = findCoil({ formula, start, center, bits })
    assert.equal(found.period, period)
    assert.ok(
      sizeOf(
        sub(
          found.c,
          c.map((v) => shift(v, found.bits - bits)),
        ),
        found.bits,
      ) <
        -depth - 100,
    )

    // 見えている核は、画面のまわりを調べずに、同じ大きさのものとして返す。
    const look = (center, zoom, known) =>
      runHere(searchShown({ formula, start, center, bits, depth: zoom, known }))
    for (const known of [null, coil]) {
      const shown = look(c, depth, known)
      assert.ok(
        shown.centered && shown.period === period && Math.abs(shown.depth - depth) < 1,
        `${shown.depth} instead of ${depth}`,
      )
    }
    const aside = [c[0] + (1n << BigInt(Math.floor(bits - depth) - 1)), c[1]]
    assert.equal(look(aside, depth - 1, coil).centered, false)
    assert.equal(look(aside, depth + 3, coil), null, 'The copy is outside the view')
    assert.equal(look(c, depth - 20, coil), null, 'The copy is too small to see')
    // 核が画面の端の近くにあっても、画面の中なら同じ核へ戻る。上下の端は、画面の高さで決まる。
    const beside = (x, y) =>
      [x, y].map((v, i) => c[i] + shift(BigInt(Math.round(v * 2 ** (41 + Math.ceil(depth) - depth))), bits - Math.ceil(depth) - 40))
    for (const [x, y, seen] of [[0.9, 0, true], [-0.9, -0.5, true], [1.1, 0, false], [0, 0.7, false]]) {
      const shown = runHere(searchShown({ formula, start, center: beside(x, y), bits, depth, view: depth, aspect: 0.6, known: coil }))
      assert.equal(shown?.period ?? null, seen ? period : null, `The copy at ${x}, ${y}`)
    }
    // 覚えた核は、始点の設定が省かれていても見つかる。
    rememberCoil(coil)
    const zoomed = (log) => ({ bigInt: 1n << BigInt(Math.floor(log)), scale: 0 })
    assert.equal(
      coilShown({ formula: ` ${formula} `, start: start.map((v) => v || undefined), center: c, bits, zoom: zoomed(depth) }),
      coil,
    )
    // 核が画面の外にあっても、相似形の中なら同じ軌道を使える。相似形から離れた画面では使えない。
    const kept = (center, zoom) => coilShown({ formula, start, center, bits, zoom: zoomed(zoom) })
    assert.equal(kept(aside, depth + 3), coil)
    assert.equal(kept([c[0] + (1n << BigInt(bits - coil.away)), c[1]], depth + 3), null)
  })
}

// 一反復ずつの計算が重い式では、離れた中心から違う桁数で求め直した核と比べる。
test('deep nucleus of a transcendental formula is the same from another center', () => {
  const formula = 'sinh(z*z)+c',
    start = [0, 0],
    { work, depth, period } = findNuclei({ formula, depth: 3800 * Math.log2(10), approach: 8, later: true }).next().value,
    { c, bits } = runHere(work()),
    center = [c[0] + (5n << BigInt(Math.floor(bits - depth) + 1)), c[1]],
    found = findCoil({ formula, start, center: center.map((v) => v >> 128n), bits: bits - 128 })
  assert.equal(found.period, period)
  const least = Math.min(bits, found.bits),
    [a, b] = [[c, bits], [found.c, found.bits]].map(([v, from]) => v.map((x) => shift(x, least - from)))
  assert.ok(sizeOf(sub(a, b), least) < -depth - 1000)
})

// 区間に分けるのは長い桁だけなので、分けた数も確かめる。
test('splitting the passage into segments does not change the nucleus', () => {
  const { work } = findNuclei({
    formula: 'z^2+c',
    depth: 20_000 * Math.log2(10),
    seed: 5,
    approach: 8,
    later: true,
  }).next().value
  const whole = runHere(work(1)),
    running = work(8)
  let step = running.next(),
    most = 0
  while (!step.done) {
    most = Math.max(most, step.value.length)
    step = running.next(step.value.map(runSegment))
  }
  assert.equal(most, 8)
  assert.ok(sizeOf(sub(step.value.c, whole.c), whole.bits) < 8 - whole.bits)

  // 丸めに余裕がなければ、一桁のビット数を減らして同じ核を求める。
  const retried = work(1),
    units = new Set()
  for (step = retried.next(); !step.done; ) {
    units.add(step.value[0].unit)
    step = units.size < 2 ? retried.throw(new RoundingError('test')) : retried.next(step.value.map(runSegment))
  }
  assert.equal(units.size, 2)
  assert.ok(sizeOf(sub(step.value.c, whole.c), whole.bits) < 8 - whole.bits)
})

test('formulas and parameters without a long stay near a cycle are left to the ordinary orbit', () => {
  const bits = 8000,
    one = 1n << BigInt(bits),
    at = (x, y) => [x, y].map((v) => (BigInt(Math.round(v * 2 ** 40)) * one) >> 40n)
  const none = (formula, c) => assert.equal(coilOf({ formula, start: [0, 0], c, bits }), null, formula)
  none('z^2+c', at(0.1, 0.1)) // 吸引する不動点へ落ちる。
  none('z^2+c', at(1, 1)) // 脱出する。
  none('sin(z^2)+c', at(-1.5, 0))
  none('conj(z)^2+c', at(-1.5, 0))
  assert.equal(runHere(searchCoil({ formula: 'z^2+c', start: [0, 0], center: at(0.1, 0.1), bits })), null)
})
