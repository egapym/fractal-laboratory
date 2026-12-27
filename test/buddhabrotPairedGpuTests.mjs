import assert from 'node:assert/strict'
import test from 'node:test'
import { pairedBuddhabrotProgram } from '../buddhabrotPairedGpu.mjs'
import { fromNumber } from '../fxp.mjs'

const view = (zoom) => ({ center: [fromNumber(0, 80).toJSON(), fromNumber(0, 80).toJSON()], zoom: fromNumber(zoom, 80).toJSON() })
const supported = (iterationFunction, zoom, extra = {}) =>
  !!pairedBuddhabrotProgram({ iterationFunction, width: 960, fixedView: view(zoom), ...extra })

test('Pairs of single-precision values cover deep views up to 46 bits', () => {
  assert(supported('(|Re(z)| - i*|Im(z)|)^2 + c', 9131.28), 'The reported Burning Ship view must stay on the GPU')
  assert(supported(undefined, 1e9), 'An omitted formula must mean z^2 + c')
  assert(!supported('z^2 + c', 1e10))
  assert.equal(pairedBuddhabrotProgram({ iterationFunction: 'z^2 + c', width: 960 }), null, 'Ordinary views must keep single precision')
  assert(!supported('z^2 + c', 1e4, { fixedSampling: view(1e10) }), 'A locked sampling range also needs its precision')
  assert(supported('z^2 + c', 1, { fixedSampling: view(1e6) }))
})

test('Zoom-independent disk samples switch precision while the points are still dense', () => {
  const disk = (zoom, iterationFunction = '(|Re(z)| - i*|Im(z)|)^2 + c', samplingRadius = 4) =>
    !!pairedBuddhabrotProgram({ iterationFunction, width: 960, zoom, samplingRadius })
  assert(!disk(60))
  assert(disk(100))
  assert(disk(6381.8), 'The reported shallow view must use the same arithmetic as the deeper one')
  assert(!disk(6381.8, 'sin(z) + c'), 'Costly formulas must keep single precision while it resolves pixels')
  assert(!disk(6381.8, 'z^2 + c', 0), 'Current View samples change with the zoom')
})

test('Formulas without a per-sample paired evaluation stay on the Workers', () => {
  assert(supported('sin(z) + c', 1e6))
  assert(supported('z^2 + c + zDelay(3)/10', 1e6))
  for (const formula of ['zeta(z) + c', 'z^2 + c + zDelay(n/2)/10', 'z^2 + c + zDelay(100)/10']) {
    assert(!supported(formula, 1e6), formula)
  }
})
