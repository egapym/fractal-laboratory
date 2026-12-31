import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'
import { getBuddhabrotFrameTransform } from '../buddhabrotRealtime.mjs'
import { BUDDHABROT_GPU_PREVIEW_INTERVAL_MS } from '../buddhabrotRenderConfig.mjs'

// 縮小やピンチの中心移動も含め、再投影を数値で検証する。
for (const [width, height] of [[1600, 900], [390, 844]]) {
  for (const from of [
    { center: { x: -0.5, y: 0 }, zoom: 1 },
    { center: { x: 0.2, y: -0.3 }, zoom: 12 },
  ]) {
    for (const to of [
      from,
      { center: { x: -0.4, y: 0.25 }, zoom: 0.1 },
      { center: { x: -0.1, y: 0.2 }, zoom: 24 },
    ]) {
      const t = getBuddhabrotFrameTransform(width, height, from, to)
      for (const point of [{ x: 0, y: 0 }, { x: -0.75, y: 0.3 }]) {
        const before = {
          x: width / 2 + (point.x - from.center.x) * from.zoom * width / 4,
          y: height / 2 + (point.y - from.center.y) * from.zoom * width / 4,
        }
        const expected = {
          x: width / 2 + (point.x - to.center.x) * to.zoom * width / 4,
          y: height / 2 + (point.y - to.center.y) * to.zoom * width / 4,
        }
        assert.ok(Math.abs(before.x * t.scale + t.x - expected.x) < 1e-8)
        assert.ok(Math.abs(before.y * t.scale + t.y - expected.y) < 1e-8)
      }
    }
  }
}

// 実際の UI ハンドラーで、解放前に始まった描画を同じ位置で再実行しないことを確認する。
const appSource = readFileSync(new URL('../index.js', import.meta.url), 'utf8')
const navigationHandlers = appSource.slice(
  appSource.indexOf('function cancelRealtimeBuddhaDrag('),
  appSource.indexOf('function beginRealtimeBuddhaNavigation('),
)
for (const continuous of [false, true]) {
  const starts = [], cleared = []
  const drag = {
    changed: true, renderStarted: false, wheelTimer: 1, renderTimer: 2, pointers: new Map(),
    canvas: { classList: { remove() {} } },
  }
  const scope = {
    realtimeBuddhaDrag: drag,
    realtimeBuddhaFrame: 'source',
    DOM: { buddha: { continuous: { checked: continuous } } },
    clearTimeout: id => cleared.push(id),
    updatePermalink() {}, showZoomFactor() {},
    startBuddhaRender: options => { starts.push(options); return Promise.resolve() },
    buddhaRenderRequestGeneration: 0,
  }
  runInNewContext(navigationHandlers, scope)
  scope.startRealtimeBuddhaRender(drag)
  assert.equal(starts.length, 1, 'Render starts while the pointer is still held')
  scope.finishRealtimeBuddhaDrag()
  scope.startRealtimeBuddhaRender(drag)
  assert.equal(starts.length, 1, 'Release and stale timers must not start a second job')
  assert.equal(starts[0].navigation, drag)
  assert.equal(starts[0].showEmptyPreview, continuous, 'Only an unbounded render can show an empty intermediate result')
  assert.equal(scope.realtimeBuddhaDrag, null)
  assert.deepEqual(cleared, [1, 2])
  scope.realtimeBuddhaDrag = { ...drag, changed: false, renderStarted: false }
  scope.finishRealtimeBuddhaDrag()
  assert.equal(starts.length, 1, 'A stationary click or tap must not render')
  scope.realtimeBuddhaDrag = { ...drag, renderStarted: false }
  scope.finishRealtimeBuddhaDrag()
  assert.equal(starts.length, 2, 'A short gesture renders once at release')
  assert.equal(scope.realtimeBuddhaFrame, 'source', 'The source image stays available until the next image arrives')
  scope.cancelRealtimeBuddhaDrag()
  assert.equal(scope.realtimeBuddhaFrame, null, 'Leaving navigation discards the source image')
}
console.log('PASS: Buddhabrot navigation avoids duplicate sampling and cancels stale timers')

// 高精度 GPU だけを制限し、最後の途中差分は新しい通知がなくても一度反映する。
function createPreviewTest({ preserveSourceRender = false, deepGpu = true } = {}) {
  let now = 0, id = 0
  const timers = new Map(), frames = new Map(), paints = []
  const runner = { renderDelay: 0, running: true }
  const context = {
    buddhaRunner: runner, buddhaRunnerGeneration: 1, preserveSourceRender,
    BUDDHABROT_GPU_PREVIEW_INTERVAL_MS, pal: {}, performance: { now: () => now }, console,
    setTimeout: (fn, wait) => { timers.set(++id, { fn, at: now + wait }); return id },
    clearTimeout: key => timers.delete(key),
    requestAnimationFrame: fn => { frames.set(++id, fn); return id },
    cancelAnimationFrame: key => frames.delete(key),
    drawBuddhaDensityChannels: () => paints.push(now),
  }
  const start = appSource.indexOf('    let drawFrame = null', appSource.indexOf('async function startBuddhaRender('))
  const end = appSource.indexOf('    try {\n      const runnerOptions', start)
  const controls = runInNewContext(appSource.slice(start, end) +
    `hasDeepGpu = ${deepGpu}; ({ scheduleDraw, cancelDraw })`, context)
  const advance = to => {
    now = to
    for (const [key, task] of timers) {
      if (task.at > now) continue
      timers.delete(key); task.fn()
    }
    for (const fn of frames.values()) fn()
    frames.clear()
  }
  return { ...controls, advance, paints, timers, runner, context }
}

const interval = BUDDHABROT_GPU_PREVIEW_INTERVAL_MS
{
  const p = createPreviewTest()
  p.scheduleDraw()
  p.advance(100)
  p.scheduleDraw()
  assert.equal(p.timers.size, 1)
  p.advance(interval - 1)
  assert.deepEqual(p.paints, [])
  p.advance(interval)
  assert.deepEqual(p.paints, [interval])
  p.scheduleDraw()
  p.runner.renderDelay = 24
  p.scheduleDraw()
  p.advance(interval + 20)
  assert.deepEqual(p.paints, [interval, interval + 20], 'Stepped mode must not inherit the fast mode delay')
  assert.equal(p.timers.size, 0)
}

for (const stop of ['finish', 'stopped runner', 'next generation']) {
  const p = createPreviewTest()
  p.scheduleDraw()
  if (stop === 'finish') p.cancelDraw()
  if (stop === 'stopped runner') p.runner.running = false
  if (stop === 'next generation') p.context.buddhaRunnerGeneration++
  p.advance(interval)
  assert.deepEqual(p.paints, [], 'A pending preview may not overwrite ' + stop)
}

for (const options of [{ deepGpu: false }, { preserveSourceRender: true }]) {
  const p = createPreviewTest(options)
  p.scheduleDraw()
  p.advance(16)
  assert.deepEqual(p.paints, [16], 'CPU and interactive Julia retain their existing cadence')
}

// 同じ Julia の c でのメイン再描画も含め、設定変更は次の描画要求から適用する。実行中の密度計算は変更しない。
let refreshFrame
let refreshed = 0
const settingsContext = {
  fractal: { max_iter: 1000, initPallete() {} },
  DOM: { iterations: { value: '1000' } },
  buddhaRunner: { maxIter: 1000 },
  _clearPinnedOrbits() {},
  updatePermalink() {},
  juliaState: { active: true },
  isBuddhabrotViewShownOnJulia: () => true,
  getCurrentJuliaCFromMain: () => ({ re: -0.5, im: 0 }),
  lastBuddhaRenderParams: { juliaRe: -0.5, juliaIm: 0, maxIter: 1000 },
  requestAnimationFrame: (callback) => { refreshFrame = callback; return 1 },
  startBuddhaRender: (options) => {
    assert.equal(options.preserveSourceRender, true)
    refreshed++
    return Promise.resolve()
  },
  buddhaRenderRequestGeneration: 0,
  console,
}
runInNewContext(appSource.slice(
  appSource.indexOf('function showIterations() {'),
  appSource.indexOf('/**\n * 入力欄の座標', appSource.indexOf('function setIterations(value) {')),
) + appSource.slice(
  appSource.indexOf('let juliaBuddhabrotSourceRedrawFrame = null'),
  appSource.indexOf('/**\n * 現在の Mandelbrot 中心', appSource.indexOf('let juliaBuddhabrotSourceRedrawFrame = null')),
), settingsContext)
settingsContext.scheduleJuliaBuddhabrotSourceRedraw()
refreshFrame()
assert.equal(refreshed, 0, 'Unchanged settings and Julia c must skip duplicate refreshes')
assert.equal(settingsContext.setIterations(2500), true)
assert.equal(settingsContext.DOM.iterations.value, '2500', 'The input must show the applied Max iterations')
assert.equal(refreshed, 0, 'Changing Max iterations must not restart Buddhabrot on its own')
assert.equal(settingsContext.buddhaRunner.maxIter, 1000, 'Active job must retain its original iteration limit')
settingsContext.scheduleJuliaBuddhabrotSourceRedraw()
refreshFrame()
assert.equal(refreshed, 1, 'The next source refresh must apply Max iterations even with the same Julia c')
console.log('PASS: deferred Max iterations changes refresh Julia without mixing active sampling settings')

// 倍精度では中心座標がどちらも 1 になる。スケールが変わっても 1px の移動を保つ。
{
  const view = (scale, offset) => {
    const unit = 1n << BigInt(scale)
    const value = n => ({ bigInt: String(n), scale })
    const zoom = 1n << 130n
    const delta = offset * unit / (zoom * 256n)
    return { fixedView: { zoom: value(unit * zoom), center: [value(unit + delta), value(unit - delta)] } }
  }
  assert.deepEqual(getBuddhabrotFrameTransform(1024, 768, view(200, 0n), view(201, 1n)), { scale: 1, x: -1, y: 1 })
}
