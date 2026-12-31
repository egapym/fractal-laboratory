import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'
import { isParameterOnlyAst, parseExprFromString } from '../wgslCompiler.mjs'
import { getParsedIteration } from '../customFunctionParser.mjs'
import { getBuddhabrotDrivenModel, getBuddhabrotLinearModel } from '../buddhabrotDeepLinearGpu.mjs'
import { CONTINUOUS_SAMPLES } from '../buddhabrotContinuous.mjs'
import { FixedBuddhabrotSamples, getInitialBuddhabrotSamplingRange } from '../buddhabrotSampling.mjs'

// 固定点CPU・汎用GPU・両摂動の不変項判定を共通化しても採否とノード上限は変えない。
const parameterAst = expression => parseExprFromString(getParsedIteration(expression).step)
for (const expression of ['c', 'sin(c)+1', 'zeta(c+2)', 'Re(c)*Im(c)']) assert.ok(isParameterOnlyAst(parameterAst(expression)))
for (const expression of ['z+c', 'n+c', 'c+zDelay(2)', 'let(w,c,w+1)', 'iflt(Re(c),0,c,0)']) assert.equal(isParameterOnlyAst(parameterAst(expression)), false)
assert.equal(isParameterOnlyAst(parameterAst('sin(c)+1'), 1), false)
assert.ok(isParameterOnlyAst(parameterAst('sin(c)+1'), 256))

// 倍精度で0に見える定数でも、固定小数点では深い画角の中心を動かす。
assert.deepEqual(getBuddhabrotLinearModel('(2+i)*z+7.5e-1*c'), [[2, -1, 0.75, 0], [1, 2, 0, 0.75]])
assert.equal(getBuddhabrotLinearModel('4*z+c+(0.250000000000000000000001-0.25)'), null)
assert.equal(getBuddhabrotLinearModel('4*z+c+1e-400'), null)
assert.equal(getBuddhabrotLinearModel('4*z+c+c*z'), null)
assert.equal(getBuddhabrotLinearModel('4*z+c+zDelay(n/2)'), null)
// c だけを読む不変項は分離できるが、z 依存の非線形・履歴・時変の項は分離しない。
assert.deepEqual(getBuddhabrotDrivenModel('(2+i)*z+(exp(c)-1)'), [[2, -1, 1, 0], [1, 2, 0, 1]])
assert.ok(getBuddhabrotDrivenModel('2*z+c+0.125'))
assert.equal(getBuddhabrotDrivenModel('2*z+sin(z)+c'), null)
assert.equal(getBuddhabrotDrivenModel('2*z+zDelay(n/2)'), null)
assert.equal(getBuddhabrotDrivenModel('2*z+n+c'), null)

let seeds = 10
const fixed = new FixedBuddhabrotSamples(() => seeds++)
const first = { center: { x: -0.5, y: 0 }, zoom: 1, width: 800, height: 600 }
const original = fixed.apply(first, 'main')
const moved = fixed.apply({ ...first, center: { x: 5, y: 6 }, zoom: 20, height: 400 }, 'main')
assert.equal(original.sampleSeed, moved.sampleSeed)
assert.deepEqual(moved.samplingCenter, first.center)
assert.equal(moved.samplingZoom, 1)
assert.equal(moved.samplingAspect, 0.75)
assert.equal(moved.center.x, 5, 'Display projection must still move')
assert.equal(moved.zoom, 20)
assert.equal(seeds, 11, 'Navigation must not request fresh entropy')
const julia = fixed.apply(first, 'julia')
assert.notEqual(julia.sampleSeed, original.sampleSeed)
fixed.clear()
assert.notEqual(fixed.apply(first, 'main').sampleSeed, original.sampleSeed)

// 固定を有効にしたら新しい乱数を要求せず、直前の描画のシードを使う。
const inherited = new FixedBuddhabrotSamples(() => seeds++)
const beforeAdopt = seeds
const adopted = inherited.apply({ ...first, sampleSeed: 123456 }, 'main')
assert.equal(adopted.sampleSeed, 123456)
assert.equal(seeds, beforeAdopt)
inherited.reseed('main')
const refreshed = inherited.apply({ ...first, center: { x: 8, y: 9 }, zoom: 10 }, 'main')
assert.notEqual(refreshed.sampleSeed, adopted.sampleSeed)
assert.deepEqual(refreshed.samplingCenter, first.center, 'Manual reseeding must keep the fixed sampling range')
assert.equal(refreshed.samplingZoom, first.zoom)
assert.equal(inherited.apply(first, 'main').sampleSeed, refreshed.sampleSeed)

// 固定サンプルのロックを保つ処理を含め、実際の切り替えの同期を検証する。
const source = readFileSync(new URL('../index.js', import.meta.url), 'utf8')
// 表示域全体が Mandelbrot 集合の内部に入り、表示域からのサンプルがすべて不採用になる場合も、Continuous は固定範囲から点を取る。
const executionLock = new FixedBuddhabrotSamples(() => 456)
const executionContext = {
  DOM: { buddha: { fixedSamples: { checked: true }, continuous: { checked: false } } },
  fixedBuddhaSamples: executionLock,
  CONTINUOUS_SAMPLES,
}
const applyStart = source.indexOf('function applyFixedBuddhaSamples(')
runInNewContext(source.slice(applyStart, source.indexOf('let realtimeBuddhaDrag', applyStart)), executionContext)
const insideView = { ...first, center: { x: 0, y: 0 }, zoom: 100, height: 800 }
for (const kind of ['main', 'julia']) {
  for (const domain of [first, { ...first, samplingCenter: { x: -1, y: 0 }, samplingZoom: 0.5, samplingRadius: 4 }]) {
    executionLock.clear()
    const locked = executionContext.applyFixedBuddhaSamples(domain, kind)
    for (const gpu of [false, true]) {
      executionContext.DOM.buddha.continuous.checked = true
      const continuous = executionContext.applyFixedBuddhaSamples({ ...insideView, gpu, samples: CONTINUOUS_SAMPLES }, kind)
      for (const key of ['samplingCenter', 'samplingZoom', 'samplingRadius', 'samplingAspect']) {
        assert.deepEqual(continuous[key], locked[key], `Continuous must retain ${kind} ${key} with GPU ${gpu}`)
      }
      assert.deepEqual(continuous.center, insideView.center)
      assert.equal(continuous.zoom, insideView.zoom, 'Display projection must keep the zoomed view')
      assert.equal(continuous.sampleSeed, undefined, 'Continuous must draw fresh samples')
      const prepared = executionContext.applyFixedBuddhaSamples({ ...insideView, gpu, samples: 20000 }, kind)
      for (const key of ['sampleSeed', 'samplingCenter', 'samplingZoom', 'samplingRadius', 'samplingAspect']) {
        assert.deepEqual(prepared[key], locked[key], `A finite animation frame must keep the locked ${key} while Continuous is ON`)
      }
      executionContext.DOM.buddha.continuous.checked = false
      const resumed = executionContext.applyFixedBuddhaSamples(insideView, kind)
      assert.equal(resumed.sampleSeed, locked.sampleSeed, 'Returning to finite rendering must replay the saved seed')
      assert.deepEqual(resumed.samplingCenter, locked.samplingCenter)
    }
  }
}
executionContext.DOM.buddha.fixedSamples.checked = false
executionContext.DOM.buddha.continuous.checked = true
const unlockedContinuous = executionContext.applyFixedBuddhaSamples({ ...insideView, samples: CONTINUOUS_SAMPLES }, 'main')
assert.equal(unlockedContinuous.samplingCenter, undefined, 'Unlocked Continuous must follow Current View')
assert.equal(unlockedContinuous.sampleSeed, undefined)
assert.equal(executionContext.applyFixedBuddhaSamples({ ...insideView, samples: 20000 }, 'main').sampleSeed, 456,
  'Unlocked animation frames must share one seed while Continuous is ON')
console.log('PASS: Continuous retains locked rectangular/disk domains for CPU/GPU and main/Julia; finite seed survives')
// 通常描画とリアルタイム描画に共通の範囲選択を検証する。
const samplingContext = {
  getInitialBuddhabrotSamplingRange,
  document: { getElementById: () => null },
  DOM: { buddha: { samplingRange: { value: 'initial' } }, fractalTypeSelect: { value: 'preset:0' } },
  functionPresets: [{ coordX: -0.5, coordY: 0 }],
  getInitialFractalZoom: () => ({ toNumber: () => 1 }),
}
const samplingStart = source.indexOf('function getBuddhaSamplingRange(')
runInNewContext(source.slice(samplingStart, source.indexOf('function applyFixedBuddhaSamples(', samplingStart)), samplingContext)
function resolveRange(zoom, kind = 'main', options = {}) {
  const renderer = { precision: 64, zoom: { toNumber: () => zoom }, ...options }
  const range = samplingContext.getBuddhaSamplingRange(renderer, kind)
  return JSON.parse(JSON.stringify(range))
}
for (const kind of ['main', 'julia']) {
  for (const zoom of [0.01, 0.9566303671497955, 1, 1.0231724767554273, 10]) {
    assert.deepEqual(resolveRange(zoom, kind), {
      samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5, samplingRadius: 4,
    }, 'Initial View must always sample the origin-centered radius-4 disk')
  }
}
samplingContext.DOM.fractalTypeSelect.value = 'preset:-1'
samplingContext.getInitialFractalZoom = () => ({ toNumber: () => 1.5 })
assert.equal(resolveRange(0.5).samplingRadius, 4, 'Custom presets and embedded zoom must not change the disk')
assert.deepEqual(resolveRange(1, 'main', { z0Real: 1, z0Components: 'real' }), {
  samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5, samplingRadius: 4,
}, 'A variable z0 must not shift the sampling disk by a constant first iterate')
const reportedFormula = '(|Re(z)| + i*|Im(z)|)^z - conj(z) + c'
for (const zoom of [0.01, 1, 100]) {
  assert.deepEqual(resolveRange(zoom, 'main', { iterationFunction: reportedFormula }), {
    samplingCenter: { x: -1, y: 0 }, samplingZoom: 0.5, samplingRadius: 4,
  })
}
const range = getInitialBuddhabrotSamplingRange
assert.deepEqual(range({ iterationFunction: 'z*z + 2*c + 2 + 4*i' }), {
  samplingCenter: { x: -1, y: -2 }, samplingZoom: 1, samplingRadius: 2,
})
assert.deepEqual(range({ iterationFunction: 'z*z + c*i + 2', escapeRadius: 8 }), {
  samplingCenter: { x: 0, y: 2 }, samplingZoom: 0.25, samplingRadius: 8,
})
assert.deepEqual(range({ iterationFunction: 'z*z+c', z0Real: 1, z0Imag: 2 }), {
  samplingCenter: { x: 3, y: -4 }, samplingZoom: 0.5, samplingRadius: 4,
})
assert.deepEqual(range({ iterationFunction: 'converge(z+2*c, z/2, z, 1e-4)', z0Real: 2 }), {
  samplingCenter: { x: -1, y: 0 }, samplingZoom: 1, samplingRadius: 2,
})
assert.equal(range({ iterationFunction: 'zDelay(1)+c' }).samplingRadius, 4)
for (const iterationFunction of ['sin(c)+z', 'c*c+z', 'z*c+1', 'z*z+c-c', 'exp(1000)+c']) {
  assert.deepEqual(range({ iterationFunction, escapeRadius: 8 }), range(),
    `Unproven or singular formulas must fall back to radius 4: ${iterationFunction}`)
}
for (const escapeRadius of [0, -1, Infinity, NaN]) assert.deepEqual(range({ escapeRadius }), range())
assert.deepEqual(range({ iterationFunction: '1e-40*c' }), range(), 'Unrepresentable GPU disks must fall back')
assert.equal(range({ fractalType: 'julia-custom', iterationFunction: 'sin(c)', escapeRadius: 8 }).samplingRadius, 8)
// 次の要求の条件が変わっても、固定した列では最初に求めた取得範囲を保つ。
const adaptiveLock = new FixedBuddhabrotSamples(() => 42)
const adaptiveLocked = adaptiveLock.apply({ ...first, ...range({ iterationFunction: reportedFormula }) }, 'main')
const replay = adaptiveLock.apply({ ...first, ...range({ iterationFunction: '2*c' }) }, 'main')
assert.deepEqual(replay.samplingCenter, adaptiveLocked.samplingCenter)
assert.equal(replay.samplingRadius, adaptiveLocked.samplingRadius)
console.log('PASS: affine first-step disks, shifted formula, Julia, fallback and fixed adaptive ranges')
samplingContext.DOM.buddha.samplingRange.value = 'current'
for (const zoom of [0.5, 1, 10]) assert.deepEqual(resolveRange(zoom), {})
const diskLock = new FixedBuddhabrotSamples(() => 12345)
const diskParams = { ...first, samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5, samplingRadius: 4 }
diskLock.apply(diskParams, 'main')
assert.equal(diskLock.apply({ ...first, zoom: 10 }, 'main').samplingRadius, 4,
  'Fixed Samples must retain the disk when display/settings change')
const rectangleLock = new FixedBuddhabrotSamples(() => 12345)
rectangleLock.apply(first, 'main')
assert.equal(rectangleLock.apply(diskParams, 'main').samplingRadius, undefined,
  'A fixed rectangular range must not inherit a later disk setting')
console.log('PASS: Initial View default disk; Current View and Fixed Samples retain their ranges')

const context = {
  t: (text) => text,
  DOM: { buddha: {
    iterations: { value: '1000', readOnly: false },
    regenerateSeed: { disabled: false },
    continuous: { checked: true }, fixedSamples: { checked: true, disabled: false },
  } },
  performance: { now: () => 0 }, fixedBuddhaSamples: fixed,
  syncBuddhaPointBatchSize() {},
}
runInNewContext(source.slice(source.indexOf('let buddhaFiniteSampleValue = null'),
  source.indexOf('function wrapContinuousBuddhaRunner(')), context)
const lockedViews = new Map(fixed.views)
context.syncBuddhaContinuousModeUi()
assert.equal(context.DOM.buddha.fixedSamples.checked, true)
assert.equal(context.DOM.buddha.fixedSamples.disabled, true)
assert.deepEqual(fixed.views, lockedViews, 'Continuous must retain the fixed seeds and sampling ranges')
assert.equal(context.DOM.buddha.regenerateSeed.disabled, true)
runInNewContext('buddhaContinuousStopped = true', context)
context.syncBuddhaFixedSamplesUi()
assert.equal(context.DOM.buddha.continuous.checked, true)
assert.equal(context.DOM.buddha.fixedSamples.disabled, false)
assert.equal(context.DOM.buddha.regenerateSeed.disabled, false)
assert.deepEqual(fixed.views, lockedViews, 'Stop must retain the fixed seeds and sampling ranges')
context.DOM.buddha.continuous.checked = false
context.syncBuddhaContinuousModeUi()
assert.equal(context.DOM.buddha.fixedSamples.disabled, false)
assert.equal(context.DOM.buddha.fixedSamples.checked, true, 'Disabling Continuous must keep Fixed Samples ON')
assert.deepEqual(fixed.views, lockedViews)
assert.equal(context.DOM.buddha.regenerateSeed.disabled, false)
context.DOM.buddha.fixedSamples.checked = false
context.DOM.buddha.continuous.checked = true
context.syncBuddhaContinuousModeUi()
assert.equal(context.DOM.buddha.fixedSamples.disabled, true, 'Reenabling Continuous must lock Fixed Samples')
context.DOM.buddha.continuous.checked = false
context.syncBuddhaContinuousModeUi()
assert.equal(context.DOM.buddha.fixedSamples.checked, false, 'Continuous must also preserve Fixed Samples OFF')
assert.equal(context.DOM.buddha.regenerateSeed.disabled, true)
console.log('PASS: fixed sample ranges, deterministic streams, independent targets, reset and lock preservation across Continuous')

// Sampling Range は非表示でも再描画前に両対象をクリアし、ON/OFF は保つ。
let rangeChange
let rangeRedraws = 0
let expectedFixedSamples = true
const rangeContext = {
  DOM: { buddha: {
    fixedSamples: { checked: true },
    samplingRange: { addEventListener(event, handler) {
      assert.equal(event, 'change')
      rangeChange = handler
    } },
  } },
  fixedBuddhaSamples: fixed,
  syncBuddhaFixedSamplesUi() {},
  redrawBuddhaForRenderSettingChange() {
    assert.equal(rangeContext.DOM.buddha.fixedSamples.checked, expectedFixedSamples)
    assert.equal(fixed.views.size, 0, 'Both main and Julia locks must clear before redraw')
    rangeRedraws++
  },
}
fixed.apply(first, 'main')
fixed.apply(first, 'julia')
const rangeStart = source.indexOf("  DOM.buddha.samplingRange?.addEventListener('change', () => {")
assert.ok(rangeStart >= 0)
runInNewContext(source.slice(rangeStart, source.indexOf('// Buddhabrot 描画・停止ボタン', rangeStart)), rangeContext)
for (const enabled of [true, false]) {
  expectedFixedSamples = enabled
  rangeContext.DOM.buddha.fixedSamples.checked = enabled
  fixed.apply(first, 'main')
  fixed.apply(first, 'julia')
  rangeChange()
  assert.equal(rangeContext.DOM.buddha.fixedSamples.checked, enabled)
  for (const kind of ['main', 'julia']) {
    assert.equal(fixed.apply({ ...first, zoom: 5 }, kind).samplingZoom, 5,
      'The next lock must adopt the newly selected range')
  }
}
assert.equal(rangeRedraws, 2)
console.log('PASS: Sampling Range preserves Fixed Samples ON/OFF and clears both target ranges before redraw')

// Render は固定シードを再利用し、明示的にシードボタンを押した場合だけ変更する。
const callbacks = {}
const renderFixed = new FixedBuddhabrotSamples(() => seeds++)
const locked = renderFixed.apply(first, 'main')
const otherTarget = renderFixed.apply(first, 'julia')
let rendered
let redraws = 0
const buttonContext = {
  t: (text) => text,
  buddhaRenderButtonIsStop: false,
  buddhaRenderRequestGeneration: 0,
  DOM: { buddha: {
    fixedSamples: { checked: true }, continuous: { checked: false },
    regenerateSeed: { addEventListener(event, callback) { callbacks.reseed = callback } },
    render: { addEventListener(event, callback) { callbacks.render = callback } },
  } },
  fixedBuddhaSamples: renderFixed,
  getBuddhabrotTargetSnapshot: () => ({ kind: 'main' }),
  async startBuddhaRender() { rendered = renderFixed.apply(first, 'main') },
  redrawBuddhaForExecutionSettingChange({ showIfHidden }) {
    assert.equal(showIfHidden, true, 'Explicit reseeding must render even if View is OFF')
    redraws++
  },
  console,
}
const buttonStart = source.indexOf("  DOM.buddha.regenerateSeed?.addEventListener('click'")
runInNewContext(source.slice(source.indexOf('let buddhaFiniteSampleValue = null'),
  source.indexOf('function wrapContinuousBuddhaRunner(')), buttonContext)
runInNewContext(source.slice(buttonStart, source.indexOf('// 画像保存ボタン', buttonStart)), buttonContext)
await callbacks.render()
await callbacks.render()
assert.equal(rendered.sampleSeed, locked.sampleSeed, 'Repeated Render must keep the locked seed')
callbacks.reseed()
assert.equal(redraws, 1, 'Explicit reseeding requests a new render')
await callbacks.render()
assert.notEqual(rendered.sampleSeed, locked.sampleSeed)
assert.deepEqual(rendered.samplingCenter, locked.samplingCenter)
assert.equal(renderFixed.apply(first, 'julia').sampleSeed, otherTarget.sampleSeed)
const newSeed = rendered.sampleSeed
await callbacks.render()
assert.equal(rendered.sampleSeed, newSeed, 'Render must keep the manually regenerated seed')
buttonContext.DOM.buddha.continuous.checked = true
callbacks.reseed()
buttonContext.DOM.buddha.continuous.checked = false
buttonContext.DOM.buddha.fixedSamples.checked = false
callbacks.reseed()
assert.equal(redraws, 1, 'Reseeding is blocked while Continuous is locked or Fixed Samples is OFF')
buttonContext.DOM.buddha.continuous.checked = true
buttonContext.DOM.buddha.fixedSamples.checked = true
runInNewContext('buddhaContinuousStopped = true', buttonContext)
callbacks.reseed()
assert.equal(redraws, 2, 'Reseeding after Stop must restart the render')
await callbacks.render()
assert.notEqual(rendered.sampleSeed, newSeed, 'Reseeding after Stop must save a new seed')
console.log('PASS: Render retains locked seeds; explicit reseeding preserves range and the other target')
