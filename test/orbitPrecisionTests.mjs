import assert from 'node:assert/strict'
import test from 'node:test'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { fromNumber } from '../fxp.mjs'
import { staysUndecided } from '../rebasedOrbitGpu.mjs'

const [w, h] = [160, 156], stopped = () => false

function decide(iterationFunction, center, bits, options = {}) {
  const half = 2 ** (1 - bits), corner = (sign) => center.map((value, i) => fromNumber(value + sign * half * (i ? h / w : 1), 96))
  const deep = new CustomDeepZoom({
    w, h, frameWidth: w, frameHeight: h, xOffset: 0, yOffset: 0, fractalType: 'custom', iterationFunction, maxIter: 750, escapeRadius: 4,
    z0Real: 0, z0Imag: 0, smooth: true, supersampling: 0, precision: 96, requiredPrecision: bits + 14, recordOrbit: true, closeOrbit: true,
    frameTopLeft: corner(-1), frameBottomRight: corner(1), ...options,
  }, stopped, true)
  return staysUndecided(deep, deep.references[0])
}
const boundary = [-0.7422572544642858, -0.10484095982142858]

test('views where most pixels leave the reference without escaping start in paired precision', () => {
  assert.equal(decide('z^2 + c', boundary, 15), true)
  // 変換された式と、配列を使い回す組み込みの式で結果が変わらない。
  assert.equal(decide('z*z + 0*sin(z) + c', boundary, 15), true)
})

test('views that escape, settle or cost too much to probe keep the single precision pass', () => {
  // 大半が脱出する画角。
  assert.equal(decide('z^2 + c', [-0.75, 0.3], 15), false)
  // 全体が周期 3 の成分に入る画角。
  assert.equal(decide('z^2 + c', [-0.140743775, 0.654647313], 25), false)
  // 標本を調べる演算が多すぎる画角。軌道は脱出せずに巡り続ける。
  const folded = ['boxFold(z,1)*2 + c', [-0.6934291294642858, -0.24351283482142855], 15]
  assert.equal(decide(...folded), true)
  assert.equal(decide(...folded, { maxIter: 10 ** 5 }), false)
})
