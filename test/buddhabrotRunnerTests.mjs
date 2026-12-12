import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'
import { getRenderPointBatchLimit, normalizeRenderPointBatchSize } from '../buddhabrotRenderConfig.mjs'

for (const [samples, maximum] of [
  [100, 100], [101, 101], [3, 3], [0, 1], [3000000, 1024], [1600, 1024],
  [1023, 1023], [1024, 1024], [1025, 1024],
]) {
  assert.equal(getRenderPointBatchLimit(samples), maximum)
  assert.equal(normalizeRenderPointBatchSize(9999, maximum), maximum)
}

Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { hardwareConcurrency: 1 } })
globalThis.location = { href: 'http://localhost/' }

class FakeWorker {
  static instances = []

  constructor() {
    this.messages = []
    FakeWorker.instances.push(this)
  }
  postMessage(message) {
    this.messages.push(message)
  }
  terminate() {}
}

globalThis.fetch = async () => ({ ok: true, text: async () => '' })
URL.createObjectURL = () => 'blob:fake-worker'
globalThis.Worker = FakeWorker

const { BuddhabrotRunner, prepareBuddhabrotWorkers } = await import('../buddhabrot.mjs')
const makeRunner = (onComplete) => new BuddhabrotRunner({
  workerCount: 1,
  width: 2,
  height: 2,
  onComplete,
})

let completed = 0
await prepareBuddhabrotWorkers(1)
assert.equal(FakeWorker.instances.length, 1)
const first = makeRunner(() => completed++)
assert.equal(first.renderPointBatchSize, 64, 'Initial default batch size changed')
await first._workersReady
await first.start({ samples: 10 })
const worker = first.workers[0]
assert.equal(worker, FakeWorker.instances[0], 'first render did not use the prepared worker')
assert.equal(worker.messages.at(-1).renderPointBatchSize, 10, 'Start did not clamp batch size to assigned samples')
first.setRenderPointBatchSize(1)
assert.equal(worker.messages.at(-1).cmd, 'setPointBatchSize')
assert.equal(worker.messages.at(-1).renderPointBatchSize, 1)
first.setRenderPointBatchSize(9999)
assert.equal(first.renderPointBatchSize, 10)
first.setRenderPointBatchSize(0)
assert.equal(first.renderPointBatchSize, 1)
first.setRenderPointBatchSize(NaN)
assert.equal(first.renderPointBatchSize, 10)
const oldJobId = first._currentJobId
first.terminate()
assert.equal(worker.messages.at(-1).cmd, 'stop')

const second = makeRunner(() => completed++)
await second._workersReady
assert.equal(second.workers[0], worker, 'idle worker was not reused')
await second.start({ samples: 10, renderPointBatchSize: 1024,
  center: { x: 1, y: 2 }, zoom: 8, samplingCenter: { x: -0.5, y: 0 }, samplingZoom: 1, samplingRadius: 4 })
assert.deepEqual(worker.messages.at(-1).samplingCenter, { x: -0.5, y: 0 })
assert.equal(worker.messages.at(-1).samplingZoom, 1)
assert.equal(worker.messages.at(-1).samplingRadius, 4)
assert.deepEqual(worker.messages.at(-1).center, { x: 1, y: 2 })
assert.equal(worker.messages.at(-1).zoom, 8)
assert.equal(worker.messages.at(-1).renderPointBatchSize, 10, 'Start did not propagate the effective batch limit to reused worker')
const newJobId = second._currentJobId
assert.notEqual(newJobId, oldJobId)

second.running = true
second._pendingWorkers = 1
worker.onmessage({ data: { type: 'done', jobId: oldJobId }, target: worker })
assert.equal(second._pendingWorkers, 1, 'stale completion changed the new job')
assert.equal(completed, 0, 'stale completion fired onComplete')

worker.onmessage({ data: { type: 'done', jobId: newJobId }, target: worker })
assert.equal(second.running, false)
assert.equal(completed, 1)
second.terminate()
console.log('PASS: pooled worker reuse ignores stale completion from prior runner')

const navigation = makeRunner(() => {})
const previewDensities = []
navigation.onChunk = () => previewDensities.push(navigation.densityR[0])
const previewJob = { continuous: true, showEmptyPreview: true }
await navigation.start(previewJob)
const navigationWorker = navigation.workers[0]
const sendNavigationProgress = (done, jobId = navigation._currentJobId) => {
  navigationWorker.onmessage({ data: { type: 'progress', done, jobId }, target: navigationWorker })
}
const emptyViewJobId = navigation._currentJobId
sendNavigationProgress(0)
assert.deepEqual(previewDensities, [])
sendNavigationProgress(100)
sendNavigationProgress(200)
assert.deepEqual(previewDensities, [0], 'An empty Continuous view must replace its preview once')

navigation.stop()
await navigation.start(previewJob)
sendNavigationProgress(300, emptyViewJobId)
navigationWorker.onmessage({ data: {
  type: 'chunk', jobId: navigation._currentJobId,
  chunk: { x: 0, y: 0, w: 2, h: 2, indices: [0], r: [1], g: [0], b: [0] },
}, target: navigationWorker })
sendNavigationProgress(100)
assert.deepEqual(previewDensities, [0, 1], 'Stale progress and a real chunk must not trigger an empty preview')

navigation.stop()
await navigation.start({ ...previewJob, samplingCenter: { x: 0, y: 0 } })
sendNavigationProgress(100)
assert.deepEqual(previewDensities, [0, 1], 'A separate sampling range must keep the preview until a real chunk arrives')
navigation.terminate()

const frames = new Map()
let frameId = 0
let currentTime = 0
const originalNow = Date.now
Date.now = () => currentTime
globalThis.requestAnimationFrame = (callback) => {
  frames.set(++frameId, callback)
  return frameId
}
globalThis.cancelAnimationFrame = (id) => frames.delete(id)
const nextFrame = (time) => {
  currentTime = time
  const callbacks = [...frames.values()]
  frames.clear()
  for (const callback of callbacks) callback()
}
const displayed = []
const coalesced = []
const coalescedChunks = []
const aggregate = new BuddhabrotRunner({
  workerCount: 2,
  width: 2,
  height: 2,
  onChunk: (_chunk, chunks) => {
    coalesced.push(Array.from(aggregate.densityR).reduce((sum, value) => sum + value, 0))
    coalescedChunks.push(chunks.map((chunk) => Array.from(chunk.indices)))
  },
})
await aggregate._workersReady
await aggregate.start({ samples: 10, renderDelay: 100, renderPointBatchSize: 2 })
for (const [i, aggregateWorker] of aggregate.workers.entries()) {
  aggregateWorker.onmessage({ data: { type: 'chunk', jobId: aggregate._currentJobId, chunk: {
    x: 0, y: 0, w: 2, h: 2, indices: [i], r: [1], presentationId: i + 1,
  } }, target: aggregateWorker })
}
nextFrame(0)
assert.deepEqual(coalesced, [2], 'Ready workers recolored the canvas more than once')
assert.deepEqual(coalescedChunks, [[[0], [1]]], 'Incremental drawing lost a coalesced worker chunk')
assert.equal(aggregate.workers.flatMap((w) => w.messages).filter((m) => m.cmd === 'presented').length, 2)
aggregate.terminate()

const parallel = new BuddhabrotRunner({
  workerCount: 5, width: 2, height: 2,
  onChunk: () => displayed.push(Array.from(parallel.densityR).reduce((sum, value) => sum + value, 0)),
})
await parallel._workersReady
await parallel.start({ samples: 1600, renderDelay: 100, renderPointBatchSize: 1024 })
assert.equal(parallel.maxRenderPointBatchSize, 1024)
assert.deepEqual(parallel.workers.map((w) => w.messages.at(-1).trajectorySlots), [205, 205, 205, 205, 204],
  'Maximum batch did not allocate all 1024 global trajectory slots')
parallel.stop()
await parallel.start({ samples: 3, renderDelay: 100, renderPointBatchSize: 1024 })
assert.equal(parallel.maxRenderPointBatchSize, 3)
assert.deepEqual(parallel.workers.map((w) => w.messages.at(-1).trajectorySlots), [1, 1, 1, 0, 0],
  'Small sample count was incorrectly limited to one worker capacity')
parallel.stop()
await parallel.start({ samples: 10, renderDelay: 100, renderPointBatchSize: 1 })
assert.deepEqual(parallel.workers.map((w) => w.messages.at(-1).trajectorySlots), [1, 0, 0, 0, 0])
const emit = (runner, worker, type, chunk) => worker.onmessage({
  data: { type, jobId: runner._currentJobId, chunk }, target: worker,
})
const chunk = (id, index = 0) => ({
  x: 0, y: 0, w: 2, h: 2, indices: [index], r: [1], presentationId: id,
})
emit(parallel, parallel.workers[0], 'chunk', chunk(1))
nextFrame(0)
assert.deepEqual(displayed, [1], 'Batch 1 must initially draw exactly one point')
emit(parallel, parallel.workers[0], 'done')
assert.deepEqual(parallel._trajectorySlots, [0, 1, 0, 0, 0], 'Finished worker did not immediately release its slot')
parallel.setRenderPointBatchSize(2)
assert.deepEqual(parallel._trajectorySlots, [0, 1, 1, 0, 0])
const [, workerA, workerB] = parallel.workers
emit(parallel, workerA, 'chunk', chunk(1))
nextFrame(10)
emit(parallel, workerB, 'chunk', chunk(1))
nextFrame(50)
emit(parallel, workerA, 'chunk', chunk(2))
emit(parallel, workerB, 'chunk', chunk(2))
nextFrame(109)
assert.deepEqual(displayed, [1, 2, 3])
nextFrame(110)
assert.deepEqual(displayed, [1, 2, 3, 4], 'Worker A waited for worker B')
nextFrame(150)
assert.deepEqual(displayed, [1, 2, 3, 4, 5], 'Worker B did not use its independent Delay clock')
emit(parallel, workerA, 'chunk', chunk(3))
nextFrame(210)
assert.equal(displayed.at(-1), 6, 'Worker A stalled when B had no ready chunk')
emit(parallel, workerA, 'chunk', chunk(4))
parallel.setRenderSpeed(10)
nextFrame(220)
assert.equal(displayed.at(-1), 7)
emit(parallel, workerA, 'chunk', chunk(5))
parallel.stop()
nextFrame(300)
assert.equal(displayed.at(-1), 7, 'Stop displayed a queued batch')
assert.equal(frames.size, 0)
await parallel.start({ samples: 10, renderDelay: 0 })
emit(parallel, parallel.workers[0], 'chunk', { ...chunk(undefined), r: [2] })
assert.equal(displayed.at(-1), 2, 'Zero Delay did not merge immediately')
parallel.terminate()

// 従来の上限5msより遅いキャンバス描画で UI の値の対応を検証する。ゼロ以外の設定では描画完了後にも待機すること。
const uiSource = readFileSync(new URL('../index.js', import.meta.url), 'utf8')
const delayFunction = uiSource.match(/function getCpuBuddhabrotRenderDelay\(value\) \{[\s\S]*?\n\}/)[0]
const getDelay = runInNewContext(`(${delayFunction})`)
const originalSetTimeout = globalThis.setTimeout
const originalClearTimeout = globalThis.clearTimeout
const timers = new Map()
globalThis.setTimeout = (callback, wait) => {
  const id = ++frameId
  timers.set(id, { callback, due: currentTime + wait })
  return id
}
globalThis.clearTimeout = (id) => timers.delete(id)
const advance = (time) => {
  nextFrame(time)
  for (const [id, timer] of [...timers]) {
    if (timer.due <= currentTime) {
      timers.delete(id)
      timer.callback()
    }
  }
}
let previousDelay = 0
for (let value = 1; value <= 50; value++) {
  const delay = getDelay(value)
  assert.ok(delay > previousDelay, 'Slowdown must increase across the entire slider range')
  previousDelay = delay
  let draws = 0
  const slowCanvas = new BuddhabrotRunner({
    workerCount: 1, width: 2, height: 2,
    onChunk: () => { draws++; currentTime += 100 },
  })
  await slowCanvas._workersReady
  await slowCanvas.start({ samples: 10, renderDelay: delay })
  emit(slowCanvas, slowCanvas.workers[0], 'chunk', chunk(1))
  advance(currentTime)
  const completedAt = currentTime
  emit(slowCanvas, slowCanvas.workers[0], 'chunk', chunk(2))
  advance(completedAt + delay / 2)
  assert.equal(draws, 1, `Slowdown ${value} was consumed by canvas drawing`)
  advance(completedAt + delay + 0.001)
  assert.equal(draws, 2, `Slowdown ${value} did not release the next draw`)
  slowCanvas.terminate()
}
assert.equal(getDelay(0), 0, 'Zero Slowdown must retain full speed')
globalThis.setTimeout = originalSetTimeout
globalThis.clearTimeout = originalClearTimeout
Date.now = originalNow
console.log('PASS: Slowdown 1-50 waits after expensive canvas drawing')
console.log('PASS: global trajectory slots, independent worker clocks, immediate slot reuse, live Delay and Stop')
