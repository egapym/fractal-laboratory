import assert from 'node:assert/strict'
import test from 'node:test'
import { canDeltaBuddhabrot, canExtendBuddhabrot } from '../buddhabrotDeltaGpu.mjs'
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

test('Each formula keeps the paired evaluation only while it is exact', () => {
  assert(supported('sin(z) + c', 1e6))
  assert(supported('z^2 + c + zDelay(3)/10', 1e6))
  assert(supported('zeta(z) + c', 1e6, { zoom: 1e6 }), 'The series length must follow the escape radius')
  assert(supported('z^2 + c + zDelay(n/2)/10', 1e6, { maxIter: 1000 }), 'A history chosen by the iteration number is planned in advance')
  assert(!supported('z^2 + c + zDelay(100)/10', 1e6))
  assert(!supported('zeta(z) + c', 1e6, { escapeRadius: 1e20 }), 'No series length covers an unbounded orbit')
  const long = { iterationFunction: 'z^2 + c + zDelay(n/2)/10', width: 960, zoom: 1 }
  assert(pairedBuddhabrotProgram({ ...long, maxIter: 4000 }), 'A history too long for the ordinary shader is planned even in shallow views')
  assert.equal(pairedBuddhabrotProgram({ ...long, maxIter: 1000 }), null)
})

test('Views deeper than 46 bits share one reference orbit', () => {
  const deep = (iterationFunction, zoom, extra = {}) =>
    canDeltaBuddhabrot({ iterationFunction, width: 960, maxIter: 1000, fractalType: 'custom', fixedView: view(zoom), ...extra })
  const far = { center: [fromNumber(0, 1200).toJSON(), fromNumber(0, 1200).toJSON()], zoom: { bigInt: (10n ** 330n << 1200n).toString(), scale: 1200 } }
  for (const formula of [undefined, 'sin(z) + c', 'zeta(z) + c', 'z^2 + c + zDelay(n/2)/10']) {
    assert(deep(formula, 1e12), formula)
    assert(deep(formula, 1, { fixedView: far }), `${formula} beyond the double-precision range`)
  }
  assert(!deep('z^2 + c', 1e12, { maxIter: 2 ** 21 }), 'The reference must stay short enough to compute before drawing')
  const disk = { samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5, samplingRadius: 4 }
  assert(canExtendBuddhabrot({ iterationFunction: 'z^2 + c', width: 960, maxIter: 1000, fixedView: view(1e12), ...disk }), 'Wide samples of c do not gather below the paired spacing')
  assert(deep('z^2 + c', 1e12, { ...disk, fractalType: 'julia-custom' }), 'Julia samples share c whatever their range')
})
