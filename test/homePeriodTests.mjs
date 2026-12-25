import assert from 'node:assert/strict'
import test from 'node:test'
import { homePeriod } from '../homePeriod.mjs'

// 小さい相似形の内側の軌道。lap 回ごとに始点の近くへ戻り、その位置は縮小した w^2 + c に従う。
function miniature(re, im, lap, laps, scale = 1e-40) {
  const length = lap * laps + 1, real = new Float64Array(length), imag = new Float64Array(length)
  let x = 0, y = 0
  for (let n = 0; n < length; n++) {
    if (n % lap) {
      // 途中の点は 1e-8 の範囲では一周ごとに同じに見える。
      real[n] = Math.cos(n % lap)
      imag[n] = Math.sin(n % lap)
      continue
    }
    real[n] = x * scale
    imag[n] = y * scale
    const next = x * x - y * y + re
    y = 2 * x * y + im
    x = next
  }
  return homePeriod(real, imag, length, 1, [0, 0], 1e-10)
}

test('returns to the start separate a miniature from its attached disks', () => {
  for (const [re, im, turns] of [[0, 0, 1], [-0.5, 0, 1], [-0.3, 0.4, 1], [-1, 0, 2], [-1.15, 0.1, 2], [-0.1225611669, 0.7448617666, 3],
    [-0.13, 0.76, 3], [-1.3107026413, 0, 4], [0.2822713907, 0.5300606175, 4], [0.379513588, 0.334932306, 5]]) {
    for (const lap of [7, 5005]) assert.equal(miniature(re, im, lap, 200), lap * turns, `${re}+${im}i, lap ${lap}`)
  }
})

test('a slowly converging miniature keeps its own period', () => {
  let resolved = 0
  for (let i = 0; i < 400; i++) {
    const angle = 0.2 + i * 0.007, size = 0.5 + (i % 23) * 0.02
    const re = size * Math.cos(angle) / 2 - size * size * Math.cos(2 * angle) / 4
    const im = size * Math.sin(angle) / 2 - size * size * Math.sin(2 * angle) / 4
    if (miniature(re, im, 11, 200) === 11) resolved++
  }
  assert.ok(resolved >= 392, `${resolved} of 400`)
})

test('orbits that never return to the start leave the choice to the absolute test', () => {
  assert.equal(homePeriod(new Float64Array(100).fill(0.5), new Float64Array(100), 100, 1, [0, 0], 1e-3), null)
})
