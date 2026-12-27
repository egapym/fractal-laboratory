import { createDeepTrajectory } from '../buddhabrotDeepZoom.mjs'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import vm from 'node:vm'
import { BUDDHA_PALETTES } from '../buddhaPalettes.mjs'
import { DEFAULT_RENDER_POINT_BATCH_SIZE, normalizeRenderPointBatchSize } from '../buddhabrotRenderConfig.mjs'
import { compileIterationFunction, isConvergenceIteration } from '../customFunctionParser.mjs'
import { getBuddhabrotProjection } from '../buddhabrotProjection.mjs'
import { insideMainBulbs } from '../sharedCalculations.mjs'
import { mixBuddhabrotSampleWord } from '../buddhabrotSampling.mjs'
import { fromNumber } from '../fxp.mjs'

const source = readFileSync(
  process.env.BUDDHA_WORKER_SOURCE || new URL('../buddhabrotWorker.mjs', import.meta.url),
  'utf8',
).replace(/^import .*$/gm, '')
// Float32 への格納前に Worker の実際の寄与を観測し、丸めによる合計差があってもバッチ処理で各ヒットと色が正確に保たれることを確認する。
function observe(workerSource) {
  const instrumented = workerSource.replace(
    /local([RGB])\[idx\] \+= ([^\n]+)/g,
    (_, channel, value) => `local${channel}[idx] += recordContribution('${channel}', idx, ${value})`,
  ).replace(/(    const sampleIm = [^\n]+)/, '$1\n    recordSample(sampleRe, 0 - sampleIm)')
  return workerSource.includes('function* drawTrajectory')
    ? instrumented.replace('    const sampleRe =', '    const observedSampleId = nextSample - 1\n    const sampleRe =')
      .replace('      const pr = points[k * 2]', '      recordStep(observedSampleId, k)\n      const pr = points[k * 2]')
    : instrumented
}
const observedSource = observe(source)
const referenceSource = process.env.BUDDHA_REFERENCE_WORKER
  ? observe(readFileSync(process.env.BUDDHA_REFERENCE_WORKER, 'utf8').replace(/^import .*$/gm, ''))
  : null
const referenceTrajectory = process.env.BUDDHA_REFERENCE_TRAJECTORY
  ? (await import(pathToFileURL(process.env.BUDDHA_REFERENCE_TRAJECTORY))).createDeepTrajectory
  : null
const base = {
  width: 160,
  height: 90,
  samples: 512,
  maxIter: 1000,
  center: { x: -0.5, y: 0 },
  zoom: 1,
  escapeRadius: 4,
  z0Real: 1,
  z0Imag: 0,
  mode: 'antibuddha',
  iterationFunction: 'c*(z+1/(z^2))',
}

async function sample(options = {}, delay = 0, onYield = null, pointBatchSize = DEFAULT_RENDER_POINT_BATCH_SIZE, onPresentation = null) {
  const opts = { ...base, ...options }
  const density = Array.from({ length: 3 }, () => new Float64Array(opts.width * opts.height))
  const contributions = Object.fromEntries(
    ['R', 'G', 'B'].map((key) => [key, new Float64Array(opts.width * opts.height)]),
  )
  const hits = new Map()
  const stepFrames = []
  const sampledCoordinates = []
  let pendingSteps = []
  const progress = []
  const waits = []
  let chunks = 0
  let clock = 0
  const context = vm.createContext({
    self: {},
    console,
    compileIterationFunction,
    isConvergenceIteration,
    getBuddhabrotProjection,
    createDeepTrajectory: (options.useReferenceTrajectory && referenceTrajectory) || createDeepTrajectory,
    insideMainBulbs,
    mixBuddhabrotSampleWord,
    DEFAULT_RENDER_POINT_BATCH_SIZE,
    normalizeRenderPointBatchSize,
    recordSample(re, im) {
      sampledCoordinates.push([re, im])
    },
    recordContribution(channel, index, value) {
      contributions[channel][index] += value
      const key = `${channel}:${index}:${value}`
      hits.set(key, (hits.get(key) || 0) + 1)
      return value
    },
    recordStep(sample, step) {
      pendingSteps.push([sample, step])
    },
    Math: Object.assign(Object.create(Math), { random: () => 0.25 }),
    Date: { now: () => (clock += opts.clockStep ?? 8) },
    postMessage(message) {
      if (message.type === 'progress') progress.push(message.done)
      if (message.type !== 'chunk') return
      chunks++
      stepFrames.push(pendingSteps)
      pendingSteps = []
      const chunk = message.chunk
      for (const [channel, key] of ['r', 'g', 'b'].entries()) {
        for (let i = 0; i < chunk[key].length; i++) density[channel][chunk.indices[i]] += chunk[key][i]
      }
      if (chunk.presentationId !== undefined) {
        const chunkCount = chunks
        queueMicrotask(() => {
          assert.equal(chunks, chunkCount, 'Worker produced another batch before presentation')
          if (onPresentation) onPresentation(context, message)
          else context.self.onmessage({ data: {
            cmd: 'presented', jobId: message.jobId, presentationId: chunk.presentationId,
          } })
        })
      }
    },
    setTimeout(callback, ms) {
      waits.push(ms)
      queueMicrotask(() => {
        onYield?.(context, waits.length, ms)
        callback()
      })
    },
  })
  vm.runInContext(opts.workerSource || observedSource, context)
  vm.runInContext(`running = true; currentJobId = 1; renderDelay = ${delay}`, context)
  context.self.onmessage({ data: { cmd: 'setPointBatchSize', renderPointBatchSize: pointBatchSize } })
  await context.runSampling({
    ...opts,
    iterationFunctionCompiled: opts.iterationFunction ? compileIterationFunction(opts.iterationFunction) : null,
  })
  return { density, contributions, hits, progress, waits, chunks, stepFrames, sampledCoordinates }
}

function equalDensity(expected, actual, exact = false) {
  assert.deepEqual(actual.hits, expected.hits, 'Orbit hits or band colors changed')
  if (exact) assert.deepEqual(actual.density, expected.density, 'Immediate Float32 density changed')
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < expected.density[c].length; i++) {
      // バッチ化で Float32 の加算単位が変わっても、すべてのヒットと色を保持すること。
      const tolerance = Math.max(0.0001, Math.abs(expected.density[c][i]) * 0.0001)
      assert.ok(
        Math.abs(expected.density[c][i] - actual.density[c][i]) <= tolerance,
        `density channel ${c}, pixel ${i}: ${expected.density[c][i]} versus ${actual.density[c][i]}`,
      )
    }
  }
}

// 実際に取得した座標を観測し、画面の縦横比が変わるパンやズームでも同じシードと取得範囲を保持することを確認する。
const seeded = await sample({ sampleSeed: 12345 })
const replayed = await sample({ sampleSeed: 12345 })
assert.deepEqual(seeded.sampledCoordinates, replayed.sampledCoordinates)
const movedSeeded = await sample({ sampleSeed: 12345, center: { x: 10, y: 20 }, zoom: 8,
  height: 80, samplingCenter: base.center, samplingZoom: base.zoom, samplingAspect: base.height / base.width })
assert.deepEqual(seeded.sampledCoordinates, movedSeeded.sampledCoordinates)
assert.notDeepEqual(seeded.sampledCoordinates, (await sample({ sampleSeed: 54321 })).sampledCoordinates)

// Worker の数を変えても、合わせれば同じ標本列になる。32 bit を越える番号でも一つの列を分け合う。
const samplesOf = ({ sampledCoordinates }) => sampledCoordinates.map(String).toSorted()
const shared = await Promise.all([0, 1, 2].map((sampleOffset) => sample({ sampleSeed: 12345, samples: 32, sampleOffset, sampleStride: 3 })))
assert.deepEqual(shared.flatMap(({ sampledCoordinates }) => sampledCoordinates.map(String)).toSorted(),
  samplesOf(await sample({ sampleSeed: 12345, samples: 96 })), 'Workers must share one sample sequence')
const late = 2 ** 32 - 8
assert.deepEqual(
  (await Promise.all([0, 1].map((k) => sample({ sampleSeed: 12345, samples: 8, sampleOffset: late + k, sampleStride: 2 }))))
    .flatMap(({ sampledCoordinates }) => sampledCoordinates.map(String)).toSorted(),
  samplesOf(await sample({ sampleSeed: 12345, samples: 16, sampleOffset: late })), 'Sample sequence broke at a 32-bit boundary')

// 要求した範囲だけでなく、実際のサンプル座標を観測する。
const diskOptions = { samples: 4096, maxIter: 1, iterationFunction: 'c', z0Real: 0,
  escapeRadius: 10, sampleSeed: 12345, samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5, samplingRadius: 4 }
const disk = await sample(diskOptions)
const diskMoved = await sample({ ...diskOptions, center: { x: 9, y: -12 }, zoom: 0.1, height: 160 })
assert.deepEqual(disk.sampledCoordinates, diskMoved.sampledCoordinates,
  'Disk sampling must ignore display center, zoom and aspect ratio')
let radiusSquaredSum = 0
const quadrants = [0, 0, 0, 0]
for (const [x, y] of disk.sampledCoordinates) {
  const radiusSquared = x * x + y * y
  assert.ok(radiusSquared <= 16 + 1e-12, 'A sample escaped the radius-4 disk')
  radiusSquaredSum += radiusSquared
  quadrants[(x >= 0 ? 1 : 0) + (y >= 0 ? 2 : 0)]++
}
assert.ok(Math.abs(radiusSquaredSum / diskOptions.samples - 8) < 0.3,
  'Disk samples must be uniform in area, rather than uniform in radius')
assert.ok(quadrants.every(n => n > 850 && n < 1200), 'Disk samples must cover all four quadrants')
console.log('PASS: worker disk sampling bounds, uniform area density and navigation/aspect independence')

// 長い軌道は最初の200点を過ぎてから拡大表示域に入る場合がある。
// 現在の表示域外に出ても固定した軌道を打ち切らないこと。
const lateEntry = { samples: 1, maxIter: 600, mode: 'antibuddha',
  iterationFunction: 'z+0.005', z0Real: 0, center: { x: 1.5, y: 0 }, zoom: 1000,
  sampleSeed: 12345, samplingCenter: { x: 0, y: 0 }, samplingZoom: 1,
  convergenceView: { center: { x: 0, y: 0 }, zoom: 1, width: 160, height: 90 } }
assert.ok((await sample(lateEntry)).hits.size > 0, 'Deep zoom discarded an orbit before it entered the view')
equalDensity(await sample({ ...lateEntry, convergenceView: undefined }), await sample(lateEntry))

// Preset-05 の黄・赤の色帯は軌道の最初の200ステップより後に現れる。
// 小さな固定格子から縮小しても、その外にあったステップが配色されること。
const zoomOutPalette = { samples: 1, maxIter: 600, mode: 'antibuddha',
  iterationFunction: 'z+0.005', z0Real: 0, center: { x: 1.5, y: 0 }, zoom: 1,
  sampleSeed: 12345, samplingCenter: { x: 0, y: 0 }, samplingZoom: 1,
  paletteStops: BUDDHA_PALETTES[4], buddhaBandMode: 'perPoint' }
const widePalette = await sample(zoomOutPalette)
const lockedZoomOutPalette = await sample({ ...zoomOutPalette,
  convergenceView: { center: { x: 1.5, y: 0 }, zoom: 1000, width: 160, height: 90 } })
equalDensity(widePalette, lockedZoomOutPalette)
equalDensity(widePalette, await sample({ ...zoomOutPalette,
  convergenceView: { center: { x: 1.5, y: 0 }, zoom: 1000, width: 160, height: 90 } }, 10))
assert.ok(lockedZoomOutPalette.contributions.R.some(value => value > 0), 'Preset-05 lost its yellow/red bands outside the locked view')

const immediate = await sample()
const interactiveImmediate = await sample({ interactive: true })
equalDensity(immediate, interactiveImmediate)
assert.ok(interactiveImmediate.chunks > immediate.chunks, 'Interactive jobs did not present partial density sooner')
const continuousImmediate = await sample({ continuous: true })
assert.deepEqual(immediate.sampledCoordinates, continuousImmediate.sampledCoordinates)
equalDensity(immediate, continuousImmediate, true)
assert.deepEqual(immediate.waits, continuousImmediate.waits, 'Finite jobs must share the continuous yield cadence')
equalDensity(continuousImmediate, await sample({ continuous: true }, 10))

// 処理済みサンプルを作らずに、同じ下位語を持つ長時間描画の座標を比較する。
async function sampleAt(offset, continuous) {
  const result = await sample({
    continuous, samples: offset + 4,
    workerSource: observedSource.replace('let nextSample = 0', `let nextSample = ${offset}`),
  })
  assert.equal(result.sampledCoordinates.length, 4)
  return result.sampledCoordinates
}
const wraps = await sampleAt(0x100000000 - 2)
assert.deepEqual(wraps.slice(2), (await sampleAt(0x100000000)).slice(0, 2))
for (const offset of [0x100000000, 20_000_000_000]) {
  const earlier = await sampleAt(offset >>> 0, false)
  const later = await sampleAt(offset, false)
  assert.deepEqual(later, await sampleAt(offset, true))
  for (const [i, coordinates] of later.entries()) assert.notDeepEqual(coordinates, earlier[i])
}
// シードを固定し、パンやズーム後も初期範囲から点を取得しながら現在の表示域に軌道を投影することを確認する。
for (const fractalType of ['mandelbrot', 'julia']) {
  for (const mode of ['buddha', 'antibuddha']) {
    const options = { fractalType, mode, iterationFunction: 'z*z+c', z0Real: 0, juliaRe: -0.7, juliaIm: 0.2 }
    const initial = await sample(options)
    assert.ok(initial.hits.size > 0, 'Initial view must have orbit hits for the projection check')
    const fixed = await sample({ ...options, center: { x: 100, y: 100 }, zoom: 8,
      samplingCenter: base.center, samplingZoom: base.zoom })
    assert.deepEqual(fixed.sampledCoordinates, initial.sampledCoordinates, 'Pan/zoom changed initial-view sampling')
    assert.equal(fixed.hits.size, 0, 'Orbit hits were projected into sampling bounds instead of display bounds')
    const current = await sample({ ...options, center: { x: 100, y: 100 }, zoom: 8 })
    assert.notDeepEqual(current.sampledCoordinates, initial.sampledCoordinates, 'Current-view sampling ignored pan/zoom')
    for (const [re, im] of current.sampledCoordinates) {
      assert.ok(re >= 99.75 && re <= 100.25 && im >= 99.859375 && im <= 100.140625)
    }
  }
}
const explicitCurrent = await sample({ samplingCenter: base.center, samplingZoom: base.zoom })
equalDensity(immediate, explicitCurrent, true)
console.log('PASS: initial-view sampling is independent of pan/zoom; orbit hits use current display bounds')
// 高速なサンプル処理では、個数の確認ごとにタイマーを待たないこと。
// 時間のかかる区間では、表示可能な密度があっても停止を受け付けること。
const fastSlices = await sample({ clockStep: 0 })
assert.equal(fastSlices.waits.length, 0, 'Cheap immediate samples paid timer roundtrips')
assert.equal(fastSlices.chunks, 1, 'Jobs shorter than the display interval must publish their final density')
equalDensity(immediate, fastSlices)
const stoppedImmediate = await sample({}, 0,
  (context) => context.self.onmessage({ data: { cmd: 'stop' } }))
assert.equal(stoppedImmediate.waits.length, 1, 'Immediate rendering ignored Stop at a slice boundary')
assert.ok(!stoppedImmediate.progress.includes(base.samples))
for (const delay of [0.01, 1, 10, 100]) {
  const delayed = await sample({}, delay)
  // 画面上で重なる全軌道も maxIter まで進む。タイマーの回数はサンプル数と軌道長の積ではなく、並行する表示フレームに応じて増えること。
  const maxFrames = base.maxIter * Math.ceil(base.samples / DEFAULT_RENDER_POINT_BATCH_SIZE)
  assert.ok(delayed.waits.length <= maxFrames + Math.ceil(base.samples / 100),
    `Long anti-buddhabrot orbits waited ${delayed.waits.length} times`)
  assert.ok(delayed.chunks > 0, 'Missing visible density')
  assert.equal(delayed.progress.at(-1), base.samples)
  equalDensity(immediate, delayed)
}

// 同一軌道の全点とグラデーションの色を、少数サンプルの直接計算と比較する。
for (const buddhaBandMode of ['perPoint', 'perTrajectory']) {
  const params = { mode: 'antibuddha', iterationFunction: '-z+0.125', z0Real: 0, maxIter: 67,
    paletteStops: BUDDHA_PALETTES[0], buddhaBandMode, clockStep: 0 }
  const single = await sample({ ...params, samples: 1 })
  const many = await sample({ ...params, samples: 1024 })
  assert.ok(single.hits.size > 0)
  assert.deepEqual(many.hits, new Map(Array.from(single.hits, ([key, count]) => [key, count * 1024])))
}

let cases = 4, paletteCase = 0
const exhaustive = process.env.BUDDHA_TEST_EXHAUSTIVE === '1' || !!referenceSource
const palettes = [null, ...BUDDHA_PALETTES]
for (const expression of [null, 'z*z+c', 'z*z+c*i', 'z*z+c+i', 'c*(z+1/(z^2))', 'z*z+c+0.1*zDelay(2)']) {
  for (const mode of ['buddha', 'antibuddha']) {
    for (const buddhaBandMode of ['perPoint', 'perTrajectory']) {
      // 通常は全式・両モード・両バンドと無指定/各パレットを組合せで網羅。代表式では全色を比較。
      const selectedPalettes = exhaustive || expression === null ? palettes : [palettes[paletteCase++ % palettes.length]]
      for (const paletteStops of selectedPalettes) {
        const opts = { iterationFunction: expression, mode, buddhaBandMode, paletteStops, samples: 128, maxIter: 240 }
        equalDensity(await sample(opts), await sample(opts, 10))
        if (referenceSource) equalDensity(await sample({ ...opts, workerSource: referenceSource }), await sample(opts), true)
        cases++
      }
    }
  }
}

for (const fractalType of ['julia', 'julia-custom']) {
  for (const mode of ['buddha', 'antibuddha']) {
    for (const maxIter of [1, 2, 240]) {
      const opts = {
        fractalType,
        mode,
        maxIter,
        samples: 128,
        juliaRe: -0.7,
        juliaIm: 0.2,
        iterationFunction: fractalType === 'julia-custom' ? 'z*z+c+0.1*zAt(0)' : null,
      }
      equalDensity(await sample(opts), await sample(opts, 10))
      if (referenceSource) equalDensity(await sample({ ...opts, workerSource: referenceSource }), await sample(opts), true)
      cases++
    }
  }
}

// 既定値以外の初期状態で Float32/Float64 の軌道格納、収束境界、ゼロ・負の比率でのパレットの丸めを検証する。
for (const maxIter of [0, 199, 200, 201, 5000, 5001]) {
  for (const buddhaBandMode of ['perPoint', 'perTrajectory']) {
    const opts = {
      samples: 16, maxIter, buddhaBandMode, iterationFunction: 'z*z+c+0.1*zDelay(2)',
      z0Real: 0.1, z0Imag: -0.2, escapeRadius: 2,
      paletteStops: { bands: [
        { color: [201, 50, 255], ratio: 0.04 },
        { color: [0, 0, 0], ratio: 0 },
        { color: [17, 83, 129], ratio: -0.01 },
        { color: [230, 58, 15], ratio: 0.97 },
      ] },
    }
    equalDensity(await sample(opts), await sample(opts, 10))
    if (referenceSource) equalDensity(await sample({ ...opts, workerSource: referenceSource }), await sample(opts), true)
    cases++
  }
}

for (const options of [
  { iterationFunction: '-1', center: { x: 1, y: 0 }, zoom: 100 },
  { paletteStops: { bands: [{ color: [0, 0, 0], ratio: 1 }] } },
]) {
  const empty = await sample(options, 10)
  assert.equal(empty.chunks, 0)
  assert.ok(empty.waits.length > 0, 'Invisible trajectories never yielded')
  assert.ok(
    empty.waits.every((ms) => ms === 0),
    'Empty density incurred render delay',
  )
  assert.ok(
    empty.progress.some((done) => done > 0 && done < base.samples),
    'Missing intermediate progress',
  )
  const stopped = await sample(options, 10, (context) => context.self.onmessage({ data: { cmd: 'stop' } }))
  assert.equal(stopped.waits.length, 1, 'Stop did not interrupt invisible trajectories')
  assert.ok(!stopped.progress.includes(base.samples), 'Stopped job reported completion')
}

let speedChanged = false
const changedSpeed = await sample({}, 10, (context, _count, ms) => {
  if (ms > 0 && !speedChanged) {
    speedChanged = true
    context.self.onmessage({ data: { cmd: 'setSpeed', renderDelay: 0 } })
  }
})
assert.equal(changedSpeed.waits.filter((ms) => ms > 0).length, 1)
equalDensity(immediate, changedSpeed)

const batchOptions = { iterationFunction: 'z+0.005', z0Real: 0, samples: 16, maxIter: 128 }
const defaultBatch = await sample(batchOptions, 10)
const pointwise = await sample(batchOptions, 10, null, 1)
const maximumBatch = await sample(batchOptions, 10, null, 1024)
equalDensity(defaultBatch, pointwise)
equalDensity(defaultBatch, maximumBatch)
assert.ok(pointwise.chunks > defaultBatch.chunks, 'Smaller batches did not produce more updates')
assert.equal(defaultBatch.chunks, maximumBatch.chunks, 'Batch size above the sample count changed orbit speed')
for (const count of [1, 4, 16]) {
  const concurrent = await sample(batchOptions, 10, null, count)
  for (const [frame, steps] of concurrent.stepFrames.entries()) {
    assert.equal(steps.length, count, 'Unexpected number of concurrent trajectory steps')
    const firstOrbitStep = steps.find(([sample]) => sample === 0)?.[1]
    if (firstOrbitStep !== undefined) assert.equal(firstOrbitStep, frame, 'Batch size accelerated one orbit')
    assert.equal(new Set(steps.map(([sample]) => sample)).size, steps.length, 'One trajectory advanced twice in a frame')
  }
  assert.equal(concurrent.stepFrames.filter((steps) => steps.some(([sample]) => sample === 0)).length, 128)
  equalDensity(pointwise, concurrent)
}
assert.deepEqual((await sample(batchOptions, 10, null, 64)).waits, defaultBatch.waits)

// 描画できる軌道で全枠を埋め、実際の上限を検証する。
const boundaryOptions = { ...batchOptions, samples: 1025, maxIter: 4 }
const boundaryImmediate = await sample(boundaryOptions)
for (const requested of [1023, 1024, 1025]) {
  const concurrent = await sample(boundaryOptions, 10, null, requested)
  const effective = Math.min(requested, 1024)
  assert.equal(concurrent.stepFrames[0].length, effective, 'Worker did not draw the effective maximum batch')
  assert.equal(new Set(concurrent.stepFrames[0].map(([sample]) => sample)).size, effective)
  for (let frame = 0; frame < boundaryOptions.maxIter; frame++) {
    assert.equal(concurrent.stepFrames[frame].length, effective)
    assert.ok(concurrent.stepFrames[frame].every(([, step]) => step === frame),
      'Maximum batch did not advance each trajectory exactly one step per pass')
  }
  equalDensity(boundaryImmediate, concurrent)
}

const changedBatch = await sample(batchOptions, 10, (context, count) => {
  if (count === 1) context.self.onmessage({ data: { cmd: 'setPointBatchSize', renderPointBatchSize: 1024 } })
}, 1)
equalDensity(defaultBatch, changedBatch)
assert.ok(changedBatch.chunks < pointwise.chunks, 'Live batch-size change was not applied')
const resized = await sample(batchOptions, 10, (context, count, ms) => {
  if (ms > 0 && count === 1) context.self.onmessage({ data: { cmd: 'setPointBatchSize', renderPointBatchSize: 1 } })
  if (ms > 0 && count === 4) context.self.onmessage({ data: { cmd: 'setPointBatchSize', renderPointBatchSize: 8 } })
}, 4)
assert.deepEqual(resized.stepFrames.slice(0, 6).map((steps) => steps.length), [4, 1, 1, 1, 8, 8])
assert.deepEqual(resized.stepFrames.slice(0, 6).map((steps) => steps.find(([sample]) => sample === 0)[1]), [0, 1, 2, 3, 4, 5])
equalDensity(pointwise, resized)
for (const size of [1, 1024]) {
  equalDensity(immediate, await sample({}, 0, null, size))
  const stopped = await sample(batchOptions, 10, (context) => context.self.onmessage({ data: { cmd: 'stop' } }), size)
  assert.equal(stopped.waits.length, 1, 'Stop did not interrupt a point batch')
  assert.ok(!stopped.progress.includes(batchOptions.samples), 'Stopped batch reported completion')
}

const presented = await sample({ ...batchOptions, waitForPresentation: true }, 10, null, 1)
equalDensity(pointwise, presented)
assert.equal(presented.waits.length, 0, 'Worker duplicated the presentation delay')
const stoppedAwaitingPresentation = await sample({ ...batchOptions, waitForPresentation: true }, 10, null, 1,
  (context) => context.self.onmessage({ data: { cmd: 'stop' } }))
assert.equal(stoppedAwaitingPresentation.chunks, 1, 'Stop failed while awaiting presentation')
assert.ok(!stoppedAwaitingPresentation.progress.includes(batchOptions.samples))

let staleAcks = 0
const acknowledged = await sample({ ...batchOptions, waitForPresentation: true }, 10, null, 1, (context, message) => {
  const ack = { cmd: 'presented', jobId: message.jobId, presentationId: message.chunk.presentationId }
  context.self.onmessage({ data: { ...ack, jobId: -1 } })
  assert.equal(vm.runInContext('pendingPresentations.size', context), 1, 'Stale acknowledgement released this job')
  staleAcks++
  context.self.onmessage({ data: ack })
})
equalDensity(pointwise, acknowledged)
assert.equal(staleAcks, acknowledged.chunks)
console.log(`PASS: ${cases} density comparisons; concurrent trajectories advance one step per Delay, live resize, ACK and Stop`)

// 既知の軌道が比率 0、1/4、1/2、3/4 を順に通る。前半を灰色から白に補間すると各チャンネルへの寄与は順に 0.4、0.8、1.2、1.2 になる。
const gradientBands = [{ color: [85, 85, 85], ratio: 1 }, { color: [255, 255, 255], ratio: 1 }]
for (const [buddhaBandMode, iterationFunction, mode, expected] of [
  ['perPoint', 'z+0.25', 'antibuddha', 3.6],
  ['perTrajectory', 'z+2', 'buddha', 0.8],
]) {
  const options = { samples: 1, maxIter: 4, z0Real: 0, escapeRadius: 3, zoom: 0.5,
    iterationFunction, mode, buddhaBandMode, paletteStops: { bands: gradientBands, gradient: true } }
  const rendered = await sample(options)
  for (const density of rendered.density) {
    const total = density.reduce((a, b) => a + b, 0)
    assert.ok(Math.abs(total - expected) < 1e-6, `${buddhaBandMode}: expected ${expected}, got ${total}`)
  }
  const omitted = await sample({ ...options, paletteStops: { bands: gradientBands } })
  const disabled = await sample({ ...options, paletteStops: { bands: gradientBands, gradient: false } })
  equalDensity(omitted, disabled, true)
  assert.notDeepEqual(rendered.density, disabled.density, 'Gradient did not change band colors')
  const blackBands = [{ color: [0, 0, 0], ratio: 1 }, gradientBands[1]]
  const blackOptions = { ...options, paletteStops: { bands: blackBands, gradient: true } }
  const blackGradient = await sample(blackOptions)
  const blackStepped = await sample({ ...blackOptions, paletteStops: { bands: blackBands, gradient: false } })
  equalDensity(blackStepped, blackGradient, true)
}
console.log('PASS: gradient midpoints, endpoints, final band, both band modes and disabled compatibility')

// 各サンプルが c へ着地する式。表示域と取得域は固定小数点で独立に動かせる。
{
  const scale = 192
  const unit = 1n << BigInt(scale)
  const value = n => ({ scale, bigInt: String(n) })
  const fixedView = { center: [value(unit), value(0n)], zoom: value(unit * 10n ** 40n) }
  const opts = { width: 16, height: 12, zoom: 1e40, center: { x: 1, y: 0 }, fixedView,
    iterationFunction: 'c', z0Real: 0, samples: 256, sampleSeed: 79, maxIter: 3 }
  const result = await sample(opts)
  assert.ok(result.hits.size > 64, 'Deep samples collapsed to one pixel')
  const moved = await sample({ ...opts, fixedSampling: fixedView, fixedView: {
    ...fixedView, center: [value(unit + unit / 10n ** 38n), value(0n)],
  } })
  assert.equal(moved.hits.size, 0)
  // 右端・下端より 2^32 画素以上離れた点を左端・上端へ折り返さない。
  for (const [iterationFunction, axis] of [['c+1', 0], ['c-i', 1]]) {
    const trace = createDeepTrajectory({ ...opts, mode: 'antibuddha', iterationFunction }, getBuddhabrotProjection('z*z+c'))
    const points = new Int32Array(2 * opts.maxIter)
    assert.equal(trace(points, 0.5, 0.5), opts.maxIter)
    for (let i = 0; i < opts.maxIter; i++) assert.equal(points[2 * i + axis], -1, iterationFunction)
  }
  const escaped = await sample({ ...opts, mode: 'buddha', iterationFunction: 'c + 5*n' })
  assert.ok(escaped.hits.size > 64)
  const julia = await sample({ ...opts, fractalType: 'julia-custom', iterationFunction: 'z' })
  assert.ok(julia.hits.size > 64)
}

// 境界付近の軌道、固定された取得範囲、色帯を変更せず高速に判定する。
{
  const center = { x: -0.743643887037151, y: -0.13182590420533 }
  const asView = ({ x, y }, zoom) => ({
    center: [fromNumber(x, 80).toJSON(), fromNumber(y, 80).toJSON()],
    zoom: fromNumber(zoom, 80).toJSON(),
  })
  const opts = { center, zoom: 32_000, fixedView: asView(center, 32_000), width: 377, height: 440,
    samples: 512, sampleSeed: 0x9ce362a8, maxIter: 1000, mode: 'buddha',
    iterationFunction: 'z^2+c', z0Real: 0, paletteStops: BUDDHA_PALETTES[4], clockStep: 0 }
  const cases = [
    opts,
    { ...opts, mode: 'antibuddha', buddhaBandMode: 'perPoint' },
    { ...opts, mode: 'antibuddha', iterationFunction: 'conj(z)^2+c' },
    { ...opts, mode: 'antibuddha', iterationFunction: '(|Re(z)|-i*|Im(z)|)^2+c' },
    { ...opts, mode: 'antibuddha', iterationFunction: '(|Re(z)|+i*|Im(z)|)^2+c' },
    { ...opts, mode: 'antibuddha', fractalType: 'julia-custom',
      juliaRe: -0.7436, juliaIm: 0.1318, juliaComponents: 'real' },
    { ...opts, iterationFunction: 'z^2+i*c', fixedSampling: asView({ x: 0, y: 0 }, 0.5),
      samplingRadius: 4, samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5 },
    { ...opts, iterationFunction: '0.5*z+c+0.1*zDelay(2)', mode: 'antibuddha', maxIter: 192 },
  ]
  for (const [index, scene] of cases.entries()) {
    const actual = await sample(scene)
    const exact = await sample({ ...scene, directOnly: true })
    if (index === 0 || index === 1) assert.ok(actual.hits.size > 0, 'Deep trajectory produced no visible hits')
    assert.equal(actual.progress.at(-1), scene.samples)
    equalDensity(exact, actual, true)
    if (referenceTrajectory) equalDensity(await sample({ ...scene, useReferenceTrajectory: true }), actual, true)
    const projection = getBuddhabrotProjection(scene.iterationFunction, scene.fractalType)
    const quickTrace = createDeepTrajectory(scene, projection)
    const exactTrace = createDeepTrajectory({ ...scene, directOnly: true }, projection)
    // 軌道点の画素番号・順序を、端と整数画素の直近を含めて比較する。
    const quickPath = new Int32Array(2 * (scene.maxIter + 1))
    const exactPath = new Int32Array(quickPath.length)
    for (const rx of [0, 1 / 377, 0.5 - Number.EPSILON, 0.5, 0.5 + Number.EPSILON, 1]) {
      for (const ry of [0, 1 / 440, 0.5, 1]) {
        const expected = exactTrace(exactPath, rx, ry, 2 * rx - 1, 2 * ry - 1)
        assert.equal(quickTrace(quickPath, rx, ry, 2 * rx - 1, 2 * ry - 1), expected, scene.iterationFunction)
        assert.deepEqual(quickPath.subarray(0, 2 * expected), exactPath.subarray(0, 2 * expected), scene.iterationFunction)
      }
    }
  }
  const pending = { ...opts, continuous: true, clockStep: 40 }
  const stopped = await sample(pending, 0, (context) => context.self.onmessage({ data: { cmd: 'stop' } }))
  assert.equal(stopped.waits.length, 1)
  assert.ok(!stopped.progress.includes(opts.samples))
  equalDensity(await sample({ ...opts, continuous: true }), await sample(opts), true)
}
console.log('PASS: deep Buddha/Anti fixed-point trajectory, density, band and continuous-stop parity')

// c=i の近くにある周期 121 のミニ集合の核（大きさ約 1.5e-90）。参照軌道が 0 の近くを通るので、
// 差分の二次の項を省く GPU に成否を任せると、脱出する標本まで非脱出と判定される。
{
  const bits = 900n, unit = 1n << bits, period = 121, maxIter = 1000
  const mul = ([a, b], [c, d]) => [(a * c - b * d) >> bits, (a * d + b * c) >> bits]
  const divide = (a, [c, d]) => mul(a, [c, -d]).map(v => (v << bits) / ((c * c + d * d) >> bits))
  let nucleus = [0n, unit]
  for (let k = 0; k < 12; k++) {
    let z = [0n, 0n], slope = [0n, 0n]
    for (let n = 0; n < period; n++) {
      slope = mul(z, slope).map((v, i) => 2n * v + (i ? 0n : unit))
      z = mul(z, z).map((v, i) => v + nucleus[i])
    }
    nucleus = divide(z, slope).map((v, i) => nucleus[i] - v)
  }
  // 実装とは別に、900 bit の固定小数点で脱出までの点の数を数える。
  const escapeLength = (cr, ci) => {
    let zr = 0n, zi = 0n
    for (let n = 0; n < maxIter; n++) {
      [zr, zi] = [((zr * zr - zi * zi) >> bits) + cr, ((2n * zr * zi) >> bits) + ci]
      if (zr * zr + zi * zi > 16n * unit * unit) return n
    }
    return null
  }
  globalThis.GPUBufferUsage ??= { STORAGE: 1, COPY_DST: 2, UNIFORM: 4, COPY_SRC: 8, MAP_READ: 16 }
  const device = () => ({
    createBuffer: options => ({ ...options, destroy() {} }), createShaderModule: () => ({}),
    createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }), queue: { writeBuffer() {} },
  })
  const width = 480, height = 360, projection = getBuddhabrotProjection('z^2+c')
  const points = new Int32Array(2 * maxIter)
  for (const [depth, insideOnly] of [[29, false], [69, false], [86, false], [89, false], [100, true]]) {
    const scale = Math.ceil(depth * 3.33) + 120, zoom = 10n ** BigInt(depth)
    const json = v => ({ scale, bigInt: String(v) })
    const center = [nucleus[0], -nucleus[1]].map(v => v >> (bits - BigInt(scale)))
    const fixedView = { center: center.map(json), zoom: json(zoom << BigInt(scale)) }
    const opts = { width, height, maxIter, fixedView, zoom: 10 ** depth, center: { x: 0, y: -1 }, iterationFunction: 'z^2 + c' }
    const buddha = createDeepTrajectory({ ...opts, mode: 'buddha' }, projection)
    const anti = createDeepTrajectory({ ...opts, mode: 'antibuddha' }, projection)
    const [re, im] = center.map(v => v << (bits - BigInt(scale)))
    const span = 2n * unit / zoom, part = v => BigInt(v * 1024)
    let escaped = 0, count = 0
    for (let x = 1 / 16; x < 1; x += 1 / 8) {
      for (let y = 1 / 16; y < 1; y += 1 / 8, count++) {
        const length = escapeLength(re + (span * part(2 * x - 1) >> 10n),
          -im + (span * BigInt(height) / BigInt(width) * part(1 - 2 * y) >> 10n))
        if (length !== null) escaped++
        assert.equal(buddha(points, x, y), length ?? 0, `Buddha, 1e${depth}`)
        assert.equal(anti(points, x, y), length === null ? maxIter : 0, `Anti, 1e${depth}`)
      }
    }
    assert.equal(escaped === 0, insideOnly, `1e${depth}: ${escaped} of ${count} samples escaped`)
    if (depth < 60) continue
    const batch = await buddha.prepareGpu(device(), () => false)
    assert.equal(batch !== null, insideOnly, insideOnly ? 'A view inside the minibrot left the GPU'
      : `1e${depth}: the GPU decided escapes without the quadratic term`)
    batch?.dispose()
  }
}
console.log('PASS: deep minibrot escapes match independent fixed-point orbits and are not discarded by the GPU')
