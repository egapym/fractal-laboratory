import assert from 'node:assert/strict'
import test from 'node:test'
import { convergingPeriod, markedStart } from '../convergingPeriod.mjs'
import { findsConverging } from '../orbitPeriod.mjs'

function orbit(step, c, length) {
  const real = new Float64Array(length), imag = new Float64Array(length)
  for (let n = 1; n < length; n++) [real[n], imag[n]] = step(real[n - 1], imag[n - 1], c)
  return convergingPeriod(real, imag, length)
}
const square = (x, y, [re, im]) => [x * x - y * y + re, 2 * x * y + im]
const ship = (x, y, [re, im]) => [x * x - y * y + re, -2 * Math.abs(x * y) + im]

// 周期 period の点の周りを、一周ごとに rate 倍、turn ラジアンずつ回りながら近づく軌道。
function spiral(period, rate, turn, length, scale = 0.01) {
  const real = new Float64Array(length), imag = new Float64Array(length)
  for (let n = 0; n < length; n++) {
    const phase = n % period, laps = n / period, size = scale * rate ** laps
    real[n] = Math.cos(2.4 * phase) * (1 + phase / period) + size * Math.cos(turn * laps)
    imag[n] = Math.sin(2.4 * phase) * (1 + phase / period) + size * Math.sin(turn * laps)
  }
  return convergingPeriod(real, imag, length)
}

test('a long cycle is found before the orbit settles to the tolerance', () => {
  // 3,000 反復では 18 周しか回らず、最後の一周の差は 1e-8 より大きい。
  assert.equal(orbit(ship, [-0.3841109869543284, 0.6704355518146452], 3001), 160)
  for (const period of [7, 50, 160]) {
    for (const rate of [0.05, 0.5, 0.8]) {
      for (const turn of [0, 1, 2.5]) assert.equal(spiral(period, rate, turn, 3001), period, `period ${period}, rate ${rate}, turn ${turn}`)
    }
  }
})

test('a cycle keeps its smallest period next to a period doubling', () => {
  // -3/4 の左右では乗数が -1 に近く、二周ごとの差の方が小さくなる。
  for (const [c, period] of [[-0.6, 1], [-0.65, 1], [-0.85, 2], [-1, 2], [-1.2, 2], [-1.3, 4], [-1.3815, 8], [-1.7549, 3]])
    assert.equal(orbit(square, [c, 0], 3001), period, `c = ${c}`)
})

test('a candidate left by an early transient is not confirmed by a multiple of the real period', () => {
  // 印の直後に 41 反復前とほぼ同じ点を通ってから、周期 3 に落ち着く軌道。確認する間隔 123 は 3 の倍数でもある。
  const length = 5001, real = new Float64Array(length), imag = new Float64Array(length)
  for (let n = 0; n < length; n++) {
    const settled = n >= 700
    real[n] = settled ? Math.cos(2 * Math.PI * (n % 3) / 3) : 3 * Math.sin(n * n)
    imag[n] = settled ? Math.sin(2 * Math.PI * (n % 3) / 3) : 3 * Math.cos(n * n * 1.7)
  }
  real[512 + 41] = real[512] + 5e-3
  imag[512 + 41] = imag[512]
  assert.equal(convergingPeriod(real, imag, length), 3)
})

test('the points before the marked start do not change the period', () => {
  const length = 3001
  for (const c of [[-0.6, 0], [-1.3, 0.01], [-0.12, 0.74], [-1.7549, 0], [0.3, 0.02], [-0.7436, 0.1318], [-1.4, 0]]) {
    const real = new Float64Array(length), imag = new Float64Array(length)
    for (let n = 1; n < length; n++) [real[n], imag[n]] = square(real[n - 1], imag[n - 1], c)
    const gap = (n, m) => Math.max(Math.abs(real[n] - real[m]), Math.abs(imag[n] - imag[m]))
    const start = markedStart(length - 1, length - 1, gap), expected = convergingPeriod(real, imag, length)
    for (let n = 0; n < start; n++) real[n] = 100 + 10 * n
    assert.equal(convergingPeriod(real, imag, length), expected, `c = ${c}, start = ${start}`)
  }
  // 候補の現れない軌道は、最後に始められる印まで進む。候補が現れた区間からは飛ばさない。
  const far = (n, m) => Math.abs(n - m), near = (n, m) => (m === 500 && n === 700 ? 1e-3 : 1)
  assert.deepEqual([markedStart(3000, 1500, far), markedStart(3000, 254, far), markedStart(3000, 3000, near)], [999, 249, 499])
})

test('orbits without an attracting cycle have no period', () => {
  // 回転だけの軌道、カオス的な軌道、縮み方が遅すぎる軌道。
  const angle = 2 * Math.PI * (Math.sqrt(5) - 1) / 2
  assert.equal(orbit(square, [Math.cos(angle) / 2 - Math.cos(2 * angle) / 4, Math.sin(angle) / 2 - Math.sin(2 * angle) / 4], 3001), 0)
  for (const c of [-1.5437, -1.9]) assert.equal(orbit(square, [c, 0], 3001), 0, `c = ${c}`)
  assert.equal(spiral(160, 0.98, 1, 3001), 0)
})

test('chaotic bands that stay close together have no period', () => {
  // 21 個の狭い帯を巡るカオス的な軌道。63 反復前との差は 1e-3 ほどのまま縮まないが、4 周だけなら縮んで見えることがある。
  const center = [-0.41761644445544466, 0.6478054203930972], step = 4 / 2198353.4 / 506
  for (const [x, y] of [[137, 232], [250, 80], [375, 138], [327, 92]]) {
    const c = [center[0] + (x - 253) * step, center[1] - (y - 159) * step]
    for (const length of [1001, 3001, 4001]) assert.equal(orbit(ship, c, length), 0, `pixel ${x},${y}, length ${length}`)
  }
})

test('short orbits are left undecided', () => {
  for (const length of [1, 2, 5, 12, 161]) assert.equal(spiral(160, 0.5, 1, length), 0)
})

test('converging orbits are examined for every autonomous formula, including convergence formulas', () => {
  const newton = 'converge(z+c, (2/3)*z + 1/(3*z^2), z^3-1, 1e-5)'
  const examines = (iterationFunction, requiredPrecision, fractalType = 'custom') => findsConverging({ iterationFunction, requiredPrecision, fractalType })
  assert.deepEqual([12, 21, 48, 49].map((bits) => examines(newton, bits)), [true, true, true, false])
  assert.deepEqual([12, 21, 48, 49].map((bits) => examines('z^3 + c', bits)), [false, true, true, false])
  assert.equal(examines('converge(z+c, z-0.1*zDelay(1), z^3-1, 1e-5)', 30), false)
  // 標準の描画に残ったカスタム式は、判定に影響しない。
  assert.deepEqual([12, 21].map((bits) => examines(newton, bits, 'mandelbrot')), [false, true])
})
