import assert from 'node:assert/strict'
import test from 'node:test'
import { MAX_DELTA_BITS } from '../customDeepZoom.mjs'
import { parseDecimalString } from '../decimalText.mjs'
import * as fxp from '../fxp.mjs'

globalThis.document = { documentElement: { lang: 'en' }, getElementById: () => ({ width: 1920 }) }
const { exceedsLimit, INPUT_LIMITS, log2Of, maxZoom } = await import('../inputLimits.mjs')
const over = (id, text) => exceedsLimit(text, INPUT_LIMITS[id])

test('limits compare decimal text without rounding it to a number', () => {
  for (const [id, accepted, rejected] of [
    ['max-iterations', ['1000', '1e300', '10e299', '0.1e301', '1E+300', '1.000e300'], ['1e301', '1.0000000000000000000001e300', '10e300', '1e999999999999']],
    ['coordZoom', ['50', '0', '1e-300', '1e5050440', '9.9e5050439', '00.1e5050441'], ['1.01e5050440', '1e5050441', '1e8000000', '1' + '0'.repeat(5050441)]],
    ['mini-copy-min-zoom', ['1e5', '1e5000'], ['1.1e5000', '1e5001']],
    ['coordX', ['-0.75', '-1.7e308', '1e-9999999'], ['1.8e308', '-1.8e308']],
    ['z0-real', ['-3.4e38', '3.4e38'], ['3.5e38', '-1e39']],
    ['palette-rotate-input', ['-180', '180.0', '179.9'], ['180.1', '-181', '1000']],
    ['palette-density-input', ['1040', '-1040'], ['1041', '-1041']],
    ['ot-tia-triangle-cycles', ['64', '0'], ['64.1', '65']],
    ['buddha-iterations', ['140737488355328'], ['140737488355329']],
    ['ot-start-iter', ['16777216'], ['16777217']],
  ]) {
    for (const text of accepted) assert.equal(over(id, text), false, `${id} accepts ${text.slice(0, 40)}`)
    for (const text of rejected) assert.equal(over(id, text), true, `${id} rejects ${text.slice(0, 40)}`)
  }
})

test('the largest zoom is parsed and stays within the exponent range at every canvas width', () => {
  for (const width of [320, 1920, 3840, 16384]) {
    const zoom = parseDecimalString(maxZoom(width), 64)
    assert.ok(zoom.multiply(fxp.fromNumber(width, zoom.scale)).bits() + 5 <= MAX_DELTA_BITS, `${width} px`)
  }
})

test('unfinished text and values below a one-sided minimum are left to the existing checks', () => {
  for (const text of ['', '-', '1e', 'abc', '.']) assert.equal(over('coordZoom', text), false)
  assert.equal(over('max-iterations', '-1e400'), false)
})

test('the depth range is read beyond double precision', () => {
  for (const [text, digits] of [
    ['1e50', 50],
    ['1e5000', 5000],
    [' 1E+400 ', 400],
    ['0.01', -2],
    ['1' + '0'.repeat(400), 400],
  ])
    assert.ok(Math.abs(log2Of(text) * Math.log10(2) - digits) < 1e-9, text)
  for (const text of ['', 'abc', '0', '-5', '1e', '1e5x']) assert.ok(Number.isNaN(log2Of(text)), text)
})
