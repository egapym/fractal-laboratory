import assert from 'node:assert/strict'
import test from 'node:test'
import { findOrbitPeriodLabels } from '../orbitPeriodLabels.mjs'

const measure = (period) => ({ width: 0.6 * String(period).length, height: 0.7 })
const options = { minSize: 3, maxSize: 9, padding: 0.5 }

// 領域を 1 画素ずつ広げ、領域に収まる長方形をすべて調べた正解。
function bruteForce(periods, width, height) {
  const regionOf = new Int32Array(periods.length).fill(-1), labels = []
  for (let start = 0; start < periods.length; start++) {
    if (!periods[start] || regionOf[start] >= 0) continue
    const members = [start], ink = measure(periods[start])
    regionOf[start] = start
    for (const i of members) {
      const x = i % width
      for (const next of [x > 0 && i - 1, x < width - 1 && i + 1, i >= width && i - width, i + width < periods.length && i + width]) {
        if (next === false || regionOf[next] >= 0 || periods[next] !== periods[start]) continue
        regionOf[next] = start
        members.push(next)
      }
    }
    if (members.length < Math.ceil(ink.width * 3 + 1) * Math.ceil(ink.height * 3 + 1)) continue
    const centerX = members.reduce((sum, i) => sum + i % width, 0) / members.length + 0.5
    const centerY = members.reduce((sum, i) => sum + Math.floor(i / width), 0) / members.length + 0.5
    let best = null
    for (const corner of members) {
      let widest = Infinity
      for (let bottom = Math.floor(corner / width); bottom < height && widest; bottom++) {
        const left = corner % width, top = Math.floor(corner / width)
        let run = 0
        while (left + run < width && run < widest && regionOf[bottom * width + left + run] === start) run++
        widest = run
        for (let right = left + 1; right <= left + widest; right++) {
          const size = Math.floor(Math.min(9, (right - left - 1) / ink.width, (bottom + 1 - top - 1) / ink.height))
          if (size < 3) continue
          const place = (low, high, half, center) => Math.max(low + half, Math.min(high - half, center))
          const x = place(left, right, (ink.width * size) / 2 + 0.5, centerX), y = place(top, bottom + 1, (ink.height * size) / 2 + 0.5, centerY)
          const distance = (x - centerX) ** 2 + (y - centerY) ** 2
          if (!best || size > best.size || (size === best.size && distance < best.distance)) best = { period: periods[start], size, distance }
        }
      }
    }
    if (best) labels.push({ ...best, centerX, centerY })
  }
  return labels
}

test('周期のラベルは、連結した領域ごとに、入る最大の大きさで重心の近くへ置く', () => {
  let seed = 5, placed = 0
  const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647
  for (let trial = 0; trial < 200; trial++) {
    const width = 1 + Math.floor(random() * 26), height = 1 + Math.floor(random() * 22)
    // 入り組んだ形と、あとから下でつながる形を含める。
    const periods = new Uint32Array(width * height).fill(1 + trial % 3)
    for (let n = Math.floor(random() * 9); n > 0; n--) {
      const x = Math.floor(random() * width), y = Math.floor(random() * height), across = random() < 0.5, value = Math.floor(random() * 3) * (trial % 5 ? 1 : 12)
      for (let i = 0; i < 14; i++) if (across ? x + i < width : y + i < height) periods[across ? y * width + x + i : (y + i) * width + x] = value
    }
    const labels = findOrbitPeriodLabels(periods, width, height, measure, options), expected = bruteForce(periods, width, height)
    assert.deepEqual(labels.map(({ period, size }) => [period, size]), expected.map(({ period, size }) => [period, size]))
    labels.forEach(({ x, y, left, top, right, bottom, period }, i) => {
      const { distance, centerX, centerY } = expected[i]
      assert.ok(Math.abs((x - centerX) ** 2 + (y - centerY) ** 2 - distance) < 1e-9)
      for (let row = top; row < bottom; row++) for (let column = left; column < right; column++) assert.equal(periods[row * width + column], period)
    })
    placed += labels.length
  }
  assert.ok(placed > 100)
})
