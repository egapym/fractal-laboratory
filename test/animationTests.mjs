import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  AnimationStore,
  AUTO_SECONDS,
  automaticAnimationSeconds,
  STORAGE_BUDGET,
  ANALYSIS_SAMPLES,
  analyzeAnimationIterations,
  analyzeAnimationPath,
  animationErrorMessage,
  createAnimationAdjustmentProfile,
  createAnimationPath,
  fitAnimationPath,
  logZoom,
  ZOOM_PROFILE,
  IMAGE_BUDGET,
  PreparedAnimation,
  resolveAnimationMinimum,
  validateAnimationSize,
  withAnimationAdjustment,
  zoomFromLog,
  decodedImageCount,
  usesWebpFrames,
} from '../animation.mjs'
import { indexedFrame, unpackFrame } from '../indexedFrame.mjs'
import { AnimationGpuSession } from '../animationGpuSession.mjs'
import * as fxp from '../fxp.mjs'
import { colorRange, initPallet, isFixedPalette, paintColors, paletteFrom, PALETTES, pixelSettings, renderColorTable, usesColorTable } from '../palette.js'

const point = (x, y) => [fxp.fromNumber(x), fxp.fromNumber(y)]

test('GPU error details go to console, not the user-facing message', (t) => {
  const log = t.mock.method(console, 'error', () => {})
  const error = new Error('Write range (bufferOffset: 0, size: 8016) does not fit in [Buffer "zr buffer"] size (8008)')
  const animation = new PreparedAnimation()
  animation.reportError(error)
  assert.match(animation.error, /could not be prepared/)
  assert.doesNotMatch(animation.error, /8016|bufferOffset|zr buffer/)
  assert.equal(log.mock.calls[0].arguments[1], error)
  animation.reportError(new DOMException('Stopped', 'AbortError'))
  assert.equal(log.mock.calls.length, 1)
})
const options = {
  startCenter: point(-0.5, 0),
  startZoom: fxp.fromNumber(1),
  targetCenter: point(-0.7, 0.2),
  targetZoom: fxp.fromNumber(1000),
}
const wait = () => new Promise((resolve) => setTimeout(resolve, 0))
const deferred = () => {
  let resolve
  const promise = new Promise((done) => {
    resolve = done
  })
  return { resolve, promise }
}
function memoryStore() {
  return {
    files: [],
    disposed: false,
    async put(i, blob) {
      this.files[i] = blob
    },
    async get(i) {
      return this.files[i]
    },
    async dispose() {
      this.disposed = true
    },
  }
}

test('path preserves pan first, slows through the full ending ramp, exact endpoints and fps', () => {
  const path = createAnimationPath(options)
  assert.equal(path.panMs, 700)
  assert.equal(path.at(0).center[0].toNumber(), -0.5)
  assert.equal(path.at(10).zoom.toNumber(), 1)
  const frame = path.at(30) // パン700msとズーム300msで合計1000ms。
  assert.equal(frame.center[0].toNumber(), options.targetCenter[0].toNumber())
  assert.ok(frame.zoom.toNumber() > 1 && frame.zoom.toNumber() < options.targetZoom.toNumber())
  const framesBeforeEnd = [3, 2, 1].map((frames) => path.at(path.count - 1 - frames).zoom.toNumber())
  const finalZoom = path.at(path.count - 1).zoom.toNumber()
  const finalSteps = [
    framesBeforeEnd[1] - framesBeforeEnd[0],
    framesBeforeEnd[2] - framesBeforeEnd[1],
    finalZoom - framesBeforeEnd[2],
  ]
  assert.ok(finalSteps[2] < finalSteps[1] && finalSteps[1] < finalSteps[0], 'Zoom must decelerate until the target')
  assert.deepEqual(path.at(path.count - 1), { center: options.targetCenter, zoom: options.targetZoom })
  for (const fps of [15, 30, 60]) {
    const p = createAnimationPath({ ...options, fps })
    assert.equal(p.count, Math.ceil((p.duration * fps) / 1000) + 1)
  }
})

test('the whole path fits the chosen duration at every depth, including zooms beyond the double range', () => {
  const e10000 = new fxp.FxP(10n ** 10000n << 64n, 64)
  for (const targetZoom of [1.5, 1000, 1e100, 1e-20, 1].map((zoom) => fxp.fromNumber(zoom, 160)).concat(e10000)) {
    for (const seconds of [5, 15, 300]) {
      const path = createAnimationPath({ ...options, targetZoom, seconds, fps: 30 })
      assert.deepEqual([path.duration, path.count], [seconds * 1000, seconds * 30 + 1])
      assert.equal(path.at(path.count - 1).zoom, targetZoom)
      // 途中で終点に着いて止まったり、最後の 1 枚で飛んだりしない。
      const total = Math.abs(logZoom(targetZoom)), last = Math.abs(logZoom(path.at(path.count - 2).zoom))
      if (total) assert.ok(last < total && total - last < total * 0.001, `${seconds} s: the last step is ${total - last} of ${total}`)
    }
  }
})

test('zoom starts after the pan, never reverses and keeps the same ramps at every duration and depth', () => {
  const { ACCELERATION, DECELERATION, START, END, MIN_RAMP_MS, PAN } = ZOOM_PROFILE
  assert.ok(DECELERATION < ACCELERATION)
  const e10000 = new fxp.FxP(10n ** 10000n << 64n, 64)
  for (const targetZoom of [1.5, 1000, 1e100, 1e-20].map((zoom) => fxp.fromNumber(zoom, 160)).concat(e10000)) {
    for (const seconds of [2, 5, 15, 60, 300]) {
      const path = createAnimationPath({ ...options, targetZoom, seconds, fps: 60 })
      assert.equal(path.panMs, Math.min(700, seconds * 1000 * PAN))
      const zoomMs = path.duration - path.panMs, peak = path.peakDigits * Math.LN10 / 1000
      const total = Math.abs(logZoom(targetZoom)), tolerance = 1e-6 + total * 1e-12
      // ゆっくりした拡大だけは、短すぎる加減速を避けるために弱める。
      const shortest = Math.min(MIN_RAMP_MS, zoomMs * START)
      const strength = Math.min(1, peak / (ACCELERATION * shortest))
      const accelerationMs = Math.min(zoomMs * START, peak / (ACCELERATION * strength))
      const decelerationMs = Math.min(zoomMs * END, peak / (DECELERATION * strength))
      let previous = 0
      for (let i = 0; i < path.count - 1; i++) {
        const time = (i * 1000) / path.fps - path.panMs, left = zoomMs - time
        const { center, zoom: current } = path.at(i)
        const progress = Math.abs(logZoom(current))
        assert.ok(progress >= previous - tolerance, 'Zoom moved backwards')
        assert.ok(progress - previous <= peak * 1000 / path.fps + tolerance, 'Zoom exceeded its peak rate')
        previous = progress
        if (time <= 0) {
          assert.equal(progress, 0, 'Zoom moved during the pan')
          continue
        }
        assert.deepEqual(center, options.targetCenter)
        if (time <= accelerationMs)
          assert.ok(Math.abs(progress - (ACCELERATION * strength * time * time) / 2) < tolerance, `Start ramp at ${seconds} s`)
        if (left <= decelerationMs)
          assert.ok(Math.abs(total - progress - (DECELERATION * strength * left * left) / 2) < tolerance, `End ramp at ${seconds} s`)
      }
    }
  }
})

test('the automatic duration grows with depth up to the slider maximum and fits the storage budget', () => {
  const secondsAt = (digits, size = {}) => automaticAnimationSeconds({
    ...options, targetZoom: new fxp.FxP(10n ** BigInt(digits) << 64n, 64), width: 952, height: 701, fps: 30, ...size,
  })
  const depths = [0, 3, 10, 28, 100, 300, 500, 1000, 10000, 100000]
  assert.deepEqual(depths.map((digits) => secondsAt(digits)), [15, 15, 15, 19, 43, 109, 176, 343, 1200, 1200])
  for (const digits of [28, 100, 300, 500]) {
    const path = createAnimationPath({ ...options, targetZoom: new fxp.FxP(10n ** BigInt(digits) << 64n, 64), seconds: secondsAt(digits) })
    assert.ok(path.peakDigits > 2 && path.peakDigits <= 3, `1e${digits} peaks at ${path.peakDigits} digits/s`)
  }
  assert.equal(automaticAnimationSeconds({
    ...options, startCenter: options.targetCenter, startZoom: fxp.fromNumber(1e100, 400), targetZoom: fxp.fromNumber(1), width: 952, height: 701, fps: 30,
  }), 43)
  for (const size of [{ width: 3840, height: 2160 }, { fps: 60 }, { width: 2048, height: 1600 }]) {
    const { width, height, fps } = { width: 952, height: 701, fps: 30, ...size }
    const seconds = secondsAt(10000, size)
    assert.ok(seconds >= AUTO_SECONDS.MIN && seconds * fps * width * height * 0.8 <= STORAGE_BUDGET)
  }
  assert.equal(secondsAt(10000, { width: 7680, height: 4320, fps: 60 }), 21)
})

// 深いほど細かくなり、1 枚ごとにもばらつく画像の容量。
const detailedSize = (path, frame, index = 0) => Math.round(1e6 * (0.8 + 1.6 * (logZoom(frame.zoom) / logZoom(path.at(path.count - 1).zoom)) ** 3 + 0.1 * Math.sin(index * 12.9898)))
const deepOptions = { ...options, targetZoom: new fxp.FxP(10n ** 10000n << 64n, 64) }

test('the automatic duration is shortened to fit the measured frame sizes', async () => {
  const path = withAnimationAdjustment(createAnimationPath({ ...deepOptions, seconds: 300 }), { atZoom: () => ({ maxIter: 7 }) })
  const total = (fitted) => {
    let bytes = 0
    for (let i = 0; i < fitted.count; i++) bytes += detailedSize(path, fitted.at(i), i)
    return bytes
  }
  for (const budget of [total(path) * 0.8, total(path) * 0.2]) {
    let measured = 0
    const fitted = await fitAnimationPath(path, { budget, frameBytes: 4e6 }, async (frames) => {
      measured += frames.length
      return frames.map((frame, i) => detailedSize(path, frame, i))
    })
    assert.ok(measured > 0 && measured <= 64)
    assert.ok(fitted.duration < path.duration)
    const used = total(fitted) / budget
    assert.ok(used > 0.88 && used <= 1, `uses ${used} of the budget`)
    assert.equal(fitted.at(0).maxIter, 7)
    assert.equal(fitted.at(fitted.count - 1).zoom, deepOptions.targetZoom)
  }
})

test('the duration is kept when the frames fit, and never drops below the automatic minimum', async () => {
  const path = createAnimationPath({ ...deepOptions, seconds: 300 })
  const sized = (size) => async (frames) => frames.map(() => size)
  assert.equal(await fitAnimationPath(path, { budget: path.count * 4, frameBytes: 4 }, () => assert.fail('measured')), path)
  assert.equal(await fitAnimationPath(path, { budget: path.count * 3, frameBytes: 4 }, sized(2)), path)
  const shortest = await fitAnimationPath(path, { budget: 10, frameBytes: 4 }, sized(2))
  assert.equal(shortest.duration, AUTO_SECONDS.MIN * 1000)
  const still = createAnimationPath({ ...options, targetZoom: options.startZoom, seconds: 100 })
  assert.equal((await fitAnimationPath(still, { budget: still.count, frameBytes: 4 }, sized(2))).duration, 46000)
})

test('preparation measures sample frames only for an automatic duration and stores the shortened path', async () => {
  const path = createAnimationPath({ ...options, seconds: 60, fps: 15 })
  const run = async (frameBytes) => {
    const store = Object.assign(memoryStore(), { budget: 1000 * path.count })
    const animation = new PreparedAnimation({ createStore: async () => store, wait })
    let samples = 0, active = 0, most = 0
    await animation.prepare(path, async (frame, signal, position) => {
      most = Math.max(most, ++active)
      await null
      active--
      if (!position) samples++
      return { blob: Promise.resolve({ size: 2000 }) }
    }, { frameBytes, concurrency: () => 2 })
    assert.equal(animation.state, 'ready')
    assert.equal(store.files.length, animation.path.count)
    assert.ok(most <= 2)
    return { samples, seconds: animation.path.duration / 1000 }
  }
  assert.deepEqual(await run(0), { samples: 0, seconds: 60 })
  assert.deepEqual(await run(900), { samples: 0, seconds: 60 })
  assert.deepEqual(await run(4000), { samples: 64, seconds: 28 })
})

test('Stop while measuring waits for the sample frames and discards the storage', async () => {
  const store = Object.assign(memoryStore(), { budget: 1 })
  const animation = new PreparedAnimation({ createStore: async () => store, wait })
  const entered = deferred(), gate = deferred()
  let finished = false
  const preparing = animation.prepare(createAnimationPath({ ...options, seconds: 60 }), async () => {
    entered.resolve()
    await gate.promise
    finished = true
    return { blob: { size: 1 } }
  }, { frameBytes: 4 })
  await entered.promise
  const stopping = animation.stop()
  assert.equal(store.disposed, false)
  gate.resolve()
  await Promise.all([preparing, stopping])
  assert.ok(finished && store.disposed)
  assert.deepEqual([animation.state, animation.error, store.files.length], ['idle', '', 0])
})

test('a path without zoom pans for the whole duration', () => {
  const path = createAnimationPath({ ...options, targetZoom: options.startZoom, seconds: 10 })
  assert.deepEqual([path.panMs, path.peakDigits], [10000, 0])
  assert.ok(Math.abs(path.at(150).center[0].toNumber() + 0.6) < 1e-9)
})

test('equal zoom and zoom out remain finite and reach exact target', () => {
  for (const zoom of [1, 0.1]) {
    const path = createAnimationPath({ ...options, targetZoom: fxp.fromNumber(zoom) })
    for (let i = 0; i < path.count; i++) assert.ok(Number.isFinite(path.at(i).zoom.toNumber()))
    assert.equal(path.at(path.count - 1).zoom.toNumber(), fxp.fromNumber(zoom).toNumber())
  }
  for (const seconds of [0, -1, NaN]) assert.throws(() => createAnimationPath({ ...options, seconds }))
})

// 約 1e1097 倍。number に直すと Infinity になる。
const beyondDouble = new fxp.FxP(3n << 7308n, 3664)

test('small fixed-point values survive conversion at any precision', () => {
  for (const scale of [600, 1022, 1023, 1074, 1100, 1584, 3664])
    for (const exponent of [3, 500, 561, 572, 900, 1021]) {
      const shift = scale - exponent
      if (shift < 0) continue
      assert.equal(fxp.toNumber(3n << BigInt(shift), scale), 3 * 2 ** -exponent, `2^-${exponent} at ${scale} bits`)
      assert.equal(fxp.toNumber(-3n << BigInt(shift), scale), -3 * 2 ** -exponent, `-2^-${exponent} at ${scale} bits`)
    }
  assert.equal(fxp.toNumber(1n, 3664), 0)
  assert.equal(beyondDouble.toNumber(), Infinity)
})

test('zoom logarithms keep the double result and continue past its range', () => {
  for (const zoom of [1e-20, 0.1, 1, 1000, 1e300]) {
    const value = fxp.fromNumber(zoom, 160)
    assert.equal(logZoom(value), Math.log(value.toNumber()))
    assert.deepEqual(zoomFromLog(Math.log(zoom), 160), fxp.fromNumber(Math.exp(Math.log(zoom)), 160))
  }
  const log = Math.log(3) + 3644 * Math.LN2
  assert.ok(Math.abs(logZoom(beyondDouble) - log) < 1e-9)
  assert.ok(Math.abs(logZoom(zoomFromLog(log, 3664)) - log) < 1e-9)
  for (const bits of [1020, 1023, 1024, 1025, 5000]) assert.ok(Math.abs(logZoom(zoomFromLog(bits * Math.LN2, 64)) - bits * Math.LN2) < 1e-9)
  assert.equal(Number.isFinite(logZoom(fxp.fromNumber(0))), false)
})

test('zooms beyond the double range advance evenly, are analyzed and share references by depth', async () => {
  const startZoom = fxp.fromNumber(1), targetZoom = beyondDouble
  const path = createAnimationPath({ ...options, startZoom, targetZoom, seconds: 120, fps: 15 })
  const limit = (path.peakDigits * Math.LN10) / 15 + 1e-6
  let last = logZoom(startZoom)
  for (let i = 0; i < path.count; i++) {
    const log = logZoom(path.at(i).zoom), step = log - last
    assert.ok(step >= -1e-9 && step <= limit, `Frame ${i} moved by ${step}`)
    last = log
  }
  assert.equal(path.at(path.count - 1).zoom, targetZoom)

  const depths = []
  const adjusted = await analyzeAnimationPath(
    { path, startZoom, targetZoom, targetCenter: options.targetCenter, minimum: '', targetMaxIter: 100000, targetDensity: 1 },
    async ({ zoom }) => {
      depths.push(logZoom(zoom))
      // 集合の内側も映る画面とし、終点の上限に切り替わらない深度を調べる。
      return { values: Array.from({ length: 100 }, (_, k) => (k < 5 ? 2 : 2000 + 10 * depths.length + k)) }
    }, undefined, () => {},
  )
  const spacing = (logZoom(targetZoom) - logZoom(startZoom)) / (ANALYSIS_SAMPLES - 1)
  // 参照の計算が重い、深い画角から調べる。
  depths.forEach((depth, i) => assert.ok(Math.abs(depth - logZoom(targetZoom) + i * spacing) < 1e-6))
  assert.ok(adjusted.at(path.count >> 1).maxIter < 100000)

  // 参照を共有するフレームの倍率は、2^8 の幅に収める。
  const shown = []
  const session = Object.assign(Object.create(AnimationGpuSession.prototype), {
    targetMaxIter: 100000, view: { iterationFunction: 'z^2 + c', precision: 3700, width: 80, height: 60 }, z0: [0, 0], pool: { members: [{}, {}] }, route: path,
    show: (frame) => (shown.push(logZoom(frame.zoom)), { requiredPrecision: 3000 }),
  })
  const shared = session.groupFor({ path: adjusted, index: path.count >> 1 })
  const [wide, deep] = shown
  assert.ok(shared && wide < deep && deep - wide <= 8 * Math.LN2 + 1e-9, `${wide} to ${deep}`)
  assert.ok(Math.abs(shown[2] - logZoom(beyondDouble)) < 1e-9, 'The shared orbit must come from the deepest frame')
})

test('enough frames are requested ahead to keep whole groups waiting for every worker', () => {
  const ahead = (width, height, workers) => Object.assign(Object.create(AnimationGpuSession.prototype), {
    view: { width, height }, pool: workers ? { members: Array(workers).fill({}) } : null,
  }).concurrency
  assert.equal(ahead(377, 368, 0), 1)
  assert.equal(ahead(377, 368, 6), 16 * 3 * 6)
  assert.equal(ahead(3840, 2160, 1), 32, 'Large frames are limited by memory')
})

test('preflight rejects unsafe buffers, reference memory, decoded images and dispatch before allocation', () => {
  const limits = {
    maxBufferSize: 2 ** 28,
    maxStorageBufferBindingSize: 2 ** 27,
    maxComputeWorkgroupsPerDimension: 65535,
  }
  const size = { width: 1920, height: 1080, maxIter: 1000 }
  assert.equal(validateAnimationSize(size, limits), 1920 * 1080 * 4)
  assert.throws(() => validateAnimationSize({ ...size, width: NaN }, limits))
  assert.throws(() => validateAnimationSize({ ...size, width: 100000, height: 100000 }, limits))
  assert.throws(() => validateAnimationSize(size, { ...limits, maxStorageBufferBindingSize: 32 }))
  assert.throws(() => validateAnimationSize(size, { ...limits, maxComputeWorkgroupsPerDimension: 1 }))
  assert.throws(() => validateAnimationSize({ ...size, bitmapBytes: 2 ** 29 }, limits))
  assert.throws(() => validateAnimationSize({ ...size, perturbation: true, maxIter: IMAGE_BUDGET }, limits))
})

test('only fully saved frames advance progress; Play is unavailable until all frames are saved', async () => {
  const gate = deferred()
  const store = memoryStore()
  const observed = []
  const put = store.put.bind(store)
  store.put = async (i, blob) => {
    if (i === 1) await gate.promise
    await put(i, blob)
  }
  const animation = new PreparedAnimation({
    createStore: async () => store,
    changed: (a) => observed.push(a.progress),
    wait,
  })
  const path = { count: 2, at: (i) => i }
  const preparing = animation.prepare(path, async (frame) => frame)
  while (animation.progress < 50) await wait()
  assert.equal(animation.state, 'preparing')
  await animation.play(() => assert.fail('cannot play partial preparation'))
  assert.equal(animation.progress, 50)
  gate.resolve()
  await preparing
  assert.equal(animation.state, 'ready')
  assert.equal(animation.progress, 100)
  assert.deepEqual(store.files, [0, 1])
  assert.ok(observed.includes(50))
})

test('Stop waits for in-flight render, discards partial storage and rejects late output', async () => {
  const gate = deferred()
  const entered = deferred()
  const store = memoryStore()
  const animation = new PreparedAnimation({ createStore: async () => store, wait })
  const preparing = animation.prepare({ count: 2, at: (i) => i }, async () => {
    entered.resolve()
    await gate.promise
    return 'late'
  })
  await entered.promise
  const stopping = animation.stop()
  assert.equal(animation.busy, true)
  assert.equal(store.disposed, false)
  gate.resolve()
  await Promise.all([preparing, stopping])
  assert.equal(animation.state, 'idle')
  assert.equal(animation.busy, false)
  assert.equal(store.disposed, true)
  assert.equal(store.files.length, 0)
  const replacement = memoryStore()
  animation.createStore = async () => replacement
  await animation.prepare({ count: 1, at: () => 7 }, async (x) => x)
  assert.deepEqual(replacement.files, [7])
})

test('GPU or storage failures stop preparation instead of producing a ready animation', async (t) => {
  t.mock.method(console, 'error', () => {})
  for (const failure of ['GPU lost', 'QuotaExceededError']) {
    const store = memoryStore()
    if (failure === 'QuotaExceededError')
      store.put = async () => {
        throw new Error(failure)
      }
    const animation = new PreparedAnimation({ createStore: async () => store, wait })
    await animation.prepare({ count: 2, at: (i) => i }, async () => {
      if (failure === 'GPU lost') throw new Error(failure)
      return 'frame'
    })
    assert.equal(animation.state, 'idle')
    assert.equal(animation.error, animationErrorMessage(new Error(failure)))
    assert.equal(store.disposed, true)
  }
})

test('playback never renders, retains at most two decoded images and resumes from the paused frame', async () => {
  let alive = 0
  let maximum = 0
  const animation = new PreparedAnimation({
    createStore: async () => memoryStore(),
    wait,
    decode: async (value) => {
      alive++
      maximum = Math.max(maximum, alive)
      return {
        value,
        close() {
          alive--
        },
      }
    },
  })
  await animation.prepare({ count: 4, fps: 60, at: (i) => i }, async (x) => x)
  const first = []
  await animation.play((_image, frame) => {
    first.push(frame)
    if (frame === 1) void animation.stop()
  })
  while (animation.busy) await wait()
  assert.deepEqual(first, [0, 1])
  assert.equal(alive, 0)
  const second = []
  await animation.play((_image, frame) => second.push(frame))
  assert.deepEqual(second, [1, 2, 3])
  // 終点まで表示した後は最初から始まる。
  const again = []
  await animation.play((_image, frame) => again.push(frame))
  assert.deepEqual(again, [0, 1, 2, 3])
  const last = []
  await animation.play((_image, frame) => last.push(frame), { start: 3 })
  assert.deepEqual(last, [3])
  assert.equal(animation.state, 'ready')
  assert.equal(alive, 0)
  assert.ok(maximum <= 2)
  await animation.discard()
  assert.equal(animation.state, 'idle')
})

test('storage budget fits the longest duration at the default frame rate and leaves a share of the free quota', async (t) => {
  const { count } = createAnimationPath({
    startCenter: point(-0.5, 0), startZoom: fxp.fromNumber(1),
    targetCenter: point(-0.55, -0.88), targetZoom: fxp.fromNumber(2e275), seconds: AUTO_SECONDS.MAX, fps: 30,
  })
  assert.equal(count, 36001)
  let allocatable = 0
  const files = new Set()
  const directory = {
    getDirectoryHandle: async () => directory,
    getFileHandle: async (name) => (files.add(name), { createWritable: async () => ({
      abort: async () => {},
      truncate: async (size) => { if (size > allocatable) throw new DOMException('Too large', 'QuotaExceededError') },
    }) }),
    removeEntry: async (name) => { files.delete(name) },
  }
  const original = Object.getOwnPropertyDescriptor(globalThis, 'navigator')
  t.after(() => Object.defineProperty(globalThis, 'navigator', original))
  const budgetFor = async (estimate, limit = 0) => {
    allocatable = limit
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: {
      storage: { getDirectory: async () => directory, estimate: async () => estimate },
      locks: { request: async (_name, hold) => hold() },
    } })
    const store = await AnimationStore.create()
    assert.deepEqual([...files], ['frames.pack'])
    await store.dispose()
    return store.budget
  }
  // 1040×620 の画面で、1 枚の PNG は平均約 715 KB だった。
  const GiB = 1024 ** 3
  assert.ok(await budgetFor({ quota: 64 * GiB, usage: 0 }) > count * 720_000)
  // 報告が実際より小さいブラウザーでは、広げられた大きさを空き容量とみなす。
  assert.equal(await budgetFor({ quota: 10 * GiB, usage: 0 }, 276 * GiB), 32 * GiB)
  assert.equal(await budgetFor({ quota: 10 * GiB, usage: 0 }, 27 * GiB), 20 * GiB)
  assert.equal(await budgetFor({ quota: 10 * GiB, usage: 0 }), 8 * GiB)
  assert.equal(await budgetFor({ quota: 2000, usage: 1000 }), 800)
  assert.equal(await budgetFor({ quota: 1024 ** 4, usage: 0 }), 32 * GiB)
})

test('a disk that fills up while preparing is reported as missing storage space', async (t) => {
  t.mock.method(console, 'error', () => {})
  const missing = () => Promise.reject(new DOMException('Already removed', 'NotFoundError'))
  for (const name of ['QuotaExceededError', 'NotReadableError']) for (const failing of ['write', 'close']) {
    const fail = (kind) => async () => { if (kind === failing) throw new DOMException('Write failed', name) }
    let unlocked = false
    const store = new AnimationStore({
      root: { removeEntry: missing }, name: 'session-test', budget: 1e9, unlock: () => { unlocked = true }, packedFile: {}, frames: new Map(),
      writer: { write: fail('write'), close: fail('close'), abort: missing },
    })
    const animation = new PreparedAnimation({ createStore: async () => store, wait })
    await animation.prepare(createAnimationPath(options), async () => ({ blob: new Blob(['frame']) }))
    assert.equal(animation.state, 'idle')
    assert.match(animation.error, /^There is not enough storage space/, `${name} on ${failing}`)
    assert.ok(unlocked)
  }
})

test('storage budget is enforced before opening a file', async () => {
  let opened = false
  const store = new AnimationStore({
    budget: 4,
    directory: {
      getFileHandle() {
        opened = true
      },
    },
  })
  await assert.rejects(store.put(0, new Blob(['12345'])), /storage limit/)
  assert.equal(opened, false)
})

test('playback decodes ahead in order within the image budget and closes every image', async () => {
  // 1720×1402 は 4 枚、4000×3000 は予算の 128 MiB に 2 枚だけ入る。
  for (const [width, height, limit] of [[1720, 1402, 4], [4000, 3000, 2]]) {
    let alive = 0, maximum = 0
    const animation = new PreparedAnimation({
      createStore: async () => memoryStore(),
      wait,
      decode: async (value) => {
        maximum = Math.max(maximum, ++alive)
        // 後のフレームほど早く復号が終わる場合も、表示の順序は変わらない。
        for (let k = value % 4; k < 4; k++) await wait()
        return { value, width, height, close() { alive-- } }
      },
    })
    await animation.prepare({ count: 12, fps: 60, at: (i) => i }, async (x) => x)
    const shown = []
    await animation.play((image, frame) => shown.push([image.value, frame]))
    assert.deepEqual(shown, Array.from({ length: 12 }, (_, i) => [i, i]))
    assert.equal(maximum, limit)
    assert.equal(alive, 0)
    await animation.play((_image, frame) => { if (frame === 5) void animation.stop() })
    while (animation.busy) await wait()
    assert.equal(alive, 0)
    assert.equal(animation.state, 'ready')
  }
})

test('frames too large to decode four ahead stay PNG', () => {
  assert.deepEqual([[860, 701], [3840, 2160], [4000, 2160], [5120, 2880], [5700, 2900]].map(([w, h]) => [decodedImageCount(w, h), usesWebpFrames(w, h)]),
    [[4, true], [4, true], [3, false], [2, false], [2, false]])
})

test('seeking shows the chosen frames while paused, and playback continues from a position chosen during playback', async () => {
  let alive = 0
  const animation = new PreparedAnimation({
    createStore: async () => memoryStore(), wait,
    decode: async (value) => ({ value, width: 8, height: 8, close() { alive-- }, ...(alive++, {}) }),
  })
  await animation.prepare({ count: 8, fps: 60, at: (i) => i }, async (x) => x)
  assert.equal(animation.hold(3), false)
  const shown = []
  const display = (image, frame) => { assert.equal(image.value, frame); shown.push(frame) }
  // 止めた状態では、指定した位置だけを表示して止まる。
  const scrub = animation.play(display, { start: 5, scrub: true })
  assert.equal(animation.scrubbing, true)
  while (shown.length < 1) await wait()
  for (let k = 0; k < 5; k++) await wait()
  assert.deepEqual(shown, [5])
  animation.hold(7)
  while (shown.length < 2) await wait()
  // 表示する前に離しても、最後の位置は表示する。
  animation.hold(2)
  animation.release()
  await scrub
  assert.deepEqual(shown, [5, 7, 2])
  assert.deepEqual([animation.state, animation.position, animation.scrubbing, alive], ['ready', 2, false, 0])
  // 再生中の操作では、離した位置から再生が続く。終点に置いたままでも、離すまでは終わらない。
  shown.length = 0
  const playing = animation.play((image, frame) => {
    display(image, frame)
    if (shown.length === 2) animation.hold(7)
  })
  while (shown.length < 3) await wait()
  for (let k = 0; k < 5; k++) await wait()
  assert.equal(animation.state, 'playing')
  animation.hold(4)
  while (shown.length < 4) await wait()
  animation.release()
  await playing
  assert.deepEqual(shown, [2, 3, 7, 4, 5, 6, 7])
  assert.equal(alive, 0)
  // 位置の操作を待つ間も中止できる。
  const held = animation.play(display, { start: 1, scrub: true })
  while (animation.position !== 1) await wait()
  await animation.stop()
  await held
  assert.deepEqual([animation.state, alive], ['ready', 0])
  await animation.discard()
  assert.equal(animation.position, 0)
})

test('saving reads every frame in order, keeps the frames after Stop or failure, and returns no partial file', async (t) => {
  t.mock.method(console, 'error', () => {})
  const store = memoryStore()
  const animation = new PreparedAnimation({ createStore: async () => store, wait, decode: async (value) => value })
  await animation.prepare({ count: 4, fps: 30, at: (i) => i }, async (x) => x)
  const encode = async ({ count, fps, image }, signal, report) => {
    const seen = []
    for (let i = 0; i < count; i++) {
      seen.push(await image(i))
      report((i + 1) / count)
      if (signal.aborted) throw signal.reason
    }
    return { fps, seen }
  }
  assert.deepEqual(await animation.save(encode), { fps: 30, seen: [0, 1, 2, 3] })
  assert.equal(animation.state, 'ready')
  const stopped = animation.save((frames, signal, report) => encode(frames, signal, (value) => {
    assert.equal(animation.state, 'saving')
    report(value)
    if (value === 0.5) void animation.stop()
  }))
  assert.equal(await stopped, null)
  while (animation.busy) await wait()
  assert.deepEqual([animation.state, animation.error, store.disposed], ['ready', '', false])
  assert.equal(await animation.save(async () => { throw new Error('H.264 encoding is unavailable') }), null)
  assert.match(animation.error, /cannot save MP4/)
  assert.deepEqual([animation.state, store.disposed], ['ready', false])
})

test('the displayed peak matches the fastest pair of neighboring frames', () => {
  const path = createAnimationPath({ ...options, targetZoom: fxp.fromNumber(1e12), seconds: 10, fps: 60 })
  let fastest = 0
  for (let i = 1; i < path.count; i++) fastest = Math.max(fastest, logZoom(path.at(i).zoom) - logZoom(path.at(i - 1).zoom))
  assert.ok(Math.abs((fastest * 60) / Math.LN10 / path.peakDigits - 1) < 1e-3)
})

test('a later frame that fails to decode ends playback only after the frames before it', async (t) => {
  t.mock.method(console, 'error', () => {})
  let alive = 0
  const store = memoryStore()
  const animation = new PreparedAnimation({
    createStore: async () => store,
    wait,
    decode: async (value) => {
      if (value === 3) throw new Error('Broken frame')
      alive++
      return { width: 8, height: 8, close() { alive-- } }
    },
  })
  await animation.prepare({ count: 6, fps: 60, at: (i) => i }, async (x) => x)
  const shown = []
  await animation.play((_image, frame) => shown.push(frame))
  assert.deepEqual(shown, [0, 1, 2])
  assert.equal(alive, 0)
  assert.equal(animation.state, 'idle')
  assert.equal(store.disposed, true)
})

test('Stop during image decoding closes the late bitmap without displaying it', async () => {
  const gate = deferred()
  const entered = deferred()
  let closed = 0
  const animation = new PreparedAnimation({
    createStore: async () => memoryStore(),
    wait,
    decode: async () => {
      entered.resolve()
      await gate.promise
      return {
        close() {
          closed++
        },
      }
    },
  })
  await animation.prepare({ count: 1, fps: 30, at: (i) => i }, async (x) => x)
  const playing = animation.play(() => assert.fail('late image displayed'))
  await entered.promise
  const stopping = animation.stop()
  gate.resolve()
  await Promise.all([playing, stopping])
  assert.equal(closed, 1)
  assert.equal(animation.state, 'ready')
})

test('missing stored frames invalidate playback and release storage', async (t) => {
  t.mock.method(console, 'error', () => {})
  const store = memoryStore()
  const animation = new PreparedAnimation({ createStore: async () => store, wait })
  await animation.prepare({ count: 1, fps: 30, at: (i) => i }, async (x) => x)
  store.get = async () => {
    throw new Error('Stored frame missing')
  }
  await animation.play(() => assert.fail('missing frame displayed'))
  assert.equal(animation.state, 'idle')
  assert.equal(animation.store, null)
  assert.equal(animation.error, animationErrorMessage(new Error('Stored frame missing'), 'play'))
  assert.equal(store.disposed, true)
})

test('write failure aborts the writer without counting an unsaved frame', async () => {
  let aborted = false
  const store = new AnimationStore({
    budget: 1024,
    directory: {
      async getFileHandle() {
        return {
          async createWritable() {
            return {
              async write() {
                throw new Error('Disk full')
              },
              async abort() {
                aborted = true
              },
            }
          },
        }
      },
    },
  })
  await assert.rejects(store.put(0, new Blob(['frame'])), /Disk full/)
  assert.equal(aborted, true)
  assert.equal(store.bytes, 0)
})

test('minimum defaults to 1000, caps at the target and rejects invalid integers', () => {
  for (const value of ['', ' ', null, undefined]) {
    assert.equal(resolveAnimationMinimum(value, 5000), 1000)
    assert.equal(resolveAnimationMinimum(value, 64), 64)
  }
  for (const value of ['5000', '8000']) assert.equal(resolveAnimationMinimum(value, 5000), 5000)
  assert.equal(resolveAnimationMinimum('25', 5000), 25)
  for (const value of ['0', '-1', '1.5', 'bad', 'Infinity', '9007199254740992'])
    assert.throws(() => resolveAnimationMinimum(value, 5000))
})

test('analysis ignores markers and measures escaped iteration count and robust spread', () => {
  assert.equal(analyzeAnimationIterations(new Int32Array(100).fill(2)), null)
  assert.equal(analyzeAnimationIterations(new Int32Array(31).fill(4)), null)
  const values = [0, 1, 2, 3, NaN, Infinity, ...Array.from({ length: 100 }, (_, i) => i + 4)]
  const stats = analyzeAnimationIterations(values)
  assert.equal(stats.count, 100)
  assert.ok(Math.abs(stats.inside - 6 / 106) < 1e-9)
  // 集合の 6 画素に対して外せるのは 0.12 画素まで。
  assert.ok(Math.abs(stats.high - (1 + 99 * 0.9988)) < 1e-9)
  assert.ok(Math.abs(stats.spread - 89.1) < 1e-9)
  assert.equal(analyzeAnimationIterations(new Int32Array(32).fill(20)).spread, 0)
})

const profileOptions = {
  minimum: '100', targetMaxIter: 1000, targetDensity: 20,
  startZoom: fxp.fromNumber(1), targetZoom: fxp.fromNumber(10000),
  samples: [{ high: 100, spread: 160 }, { high: 400, spread: 80 }, { high: 800, spread: 40 }],
}

test('measured iteration quantiles and exponential palette coefficients set nonlinear anchor values', () => {
  const profile = createAnimationAdjustmentProfile(profileOptions)
  // 開始時も、測った反復数が最小値より多ければそれに合わせる。
  assert.deepEqual(profile.atZoom(fxp.fromNumber(1)), { maxIter: 110, paletteDensity: 0 })
  const middle = profile.atZoom(fxp.fromNumber(100))
  assert.equal(middle.maxIter, 440)
  assert.equal(middle.paletteDensity, 10)
  // 中央の基準点では周波数と広がりの積が目標値に一致する。
  assert.equal(2 ** (middle.paletteDensity / 10) * 80, 2 ** (20 / 10) * 40)
  assert.deepEqual(profile.atZoom(fxp.fromNumber(10000)), { maxIter: 1000, paletteDensity: 20 })
})

test('fixed-endpoint regression pools reversals and the cubic interpolation never overshoots', () => {
  for (const targetDensity of [30, -30, 0]) {
    const samples = Array.from({ length: ANALYSIS_SAMPLES }, (_, i) => ({
      high: i % 2 ? 900 : 200,
      spread: 40 * 2 ** ((targetDensity - (i % 2 ? targetDensity * 0.8 : targetDensity * 0.2)) / 10),
    }))
    samples[samples.length - 1].spread = 40
    const profile = createAnimationAdjustmentProfile({ ...profileOptions, targetDensity, samples })
    let previous = profile.atZoom(profileOptions.startZoom)
    for (let i = 1; i <= 1000; i++) {
      const current = profile.atZoom(fxp.fromNumber(10000 ** (i / 1000)))
      assert.ok(Number.isInteger(current.maxIter) && current.maxIter >= previous.maxIter && current.maxIter <= 1000)
      assert.ok(current.paletteDensity >= Math.min(0, targetDensity) && current.paletteDensity <= Math.max(0, targetDensity))
      assert.ok(targetDensity >= 0 ? current.paletteDensity >= previous.paletteDensity : current.paletteDensity <= previous.paletteDensity)
      previous = current
    }
    assert.deepEqual(previous, { maxIter: 1000, paletteDensity: targetDensity })
  }
})

test('iterations stay above the staircase of escape counts between samples', () => {
  // 利用者の経路で測った、深度（10 の指数）ごとの必要な反復数。小さい相似形のそばを通るたびに段になる。
  const steps = [[0, 45], [20, 55], [45, 153], [58, 481], [100, 1029], [111, 1520], [120, 2157], [131, 4952], [167, 5528], [185, 6000], [202, 9921], [222, 10700], [233, 11541], [240, 15100], [257, 19938], [262, 25000], [271, 35000]]
  const needed = (exponent) => steps.findLast(([from]) => exponent >= from)[1]
  const samples = Array.from({ length: ANALYSIS_SAMPLES }, (_, i) => ({ high: needed(275 * i / (ANALYSIS_SAMPLES - 1)), spread: 40 }))
  const profile = createAnimationAdjustmentProfile({ ...profileOptions, minimum: '1', targetMaxIter: 100_000, targetZoom: fxp.fromNumber(1e275, 936), samples })
  for (let exponent = 0; exponent < 275; exponent++) {
    const { maxIter } = profile.atZoom(fxp.fromNumber(10 ** exponent, 936))
    assert.ok(maxIter > needed(exponent), `1e${exponent}: ${maxIter}`)
    if (exponent <= 275 * 15 / 16) assert.ok(maxIter < 40_000, 'The target limit is not used where fewer iterations are enough')
    else assert.equal(maxIter, 100_000, 'The last interval shows the target')
  }
  assert.equal(profile.atZoom(fxp.fromNumber(1e275, 936)).maxIter, 100_000)
})

test('iterations follow the measured need down again, and use the target limit where every pixel escapes and near the target', () => {
  const at = (needs) => {
    const samples = needs.map(([high, inside]) => ({ high, inside, spread: 40 }))
    const profile = createAnimationAdjustmentProfile({ ...profileOptions, minimum: '1', targetMaxIter: 5000, samples })
    return [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4].map((exponent) => profile.atZoom(fxp.fromNumber(10 ** exponent)).maxIter)
  }
  assert.deepEqual(at([[200, 0.1], [600, 0.1], [100, 0.2], [100, 0.2], [100, 0.2]]), [220, 660, 660, 660, 660, 110, 110, 5000, 5000])
  assert.deepEqual(at([[200, 0.1], [600, 0], [100, 0.2], [100, 0.2], [100, 0.2]]), [220, 5000, 5000, 5000, 5000, 110, 110, 5000, 5000])
})

test('a minibrot keeps its outline: the iterations cover all but a sliver of the pixels around it', () => {
  // 集合が 80 画素だけ映り、その周りの 120 画素だけが多くの反復を要する画面。全体の 1% を外すと、周りがすべて黒くなる。
  const around = Array.from({ length: 120 }, (_, i) => 30_000 + 900 * i)
  const values = [...Array(80).fill(2), ...Array(19_800).fill(15_000), ...around].map((v, i) => (i < 80 ? v : v + 3))
  const { high, inside } = analyzeAnimationIterations(values)
  assert.ok(inside >= 0.001)
  assert.ok(around.filter((need) => need > high).length <= 80 * 0.02 + 1, `${high}`)
  // 集合が広く映る画面では、わずかな画素のために反復数を増やさない。
  const wide = analyzeAnimationIterations([...Array(1000).fill(2), ...Array(995).fill(100), ...Array(5).fill(1e6)])
  assert.ok(wide.high < 200, `${wide.high}`)
})

test('missing samples keep the known iterations and use depth smoothstep for density; equal/higher minima stay fixed', () => {
  for (const [samples, maxIter] of [[[null, null, null], 100], [Array(3).fill({ high: 200, spread: 0 }), 220], [[{ high: 300, spread: 40 }, null, null], 330]]) {
    const profile = createAnimationAdjustmentProfile({ ...profileOptions, samples })
    assert.deepEqual(profile.atZoom(fxp.fromNumber(100)), { maxIter, paletteDensity: 10 })
  }
  for (const [minimum, targetMaxIter] of [['1000', 1000], ['2000', 1000], ['', 64]]) {
    const profile = createAnimationAdjustmentProfile({ ...profileOptions, minimum, targetMaxIter })
    for (const zoom of [1, 10, 100, 1000, 10000]) assert.equal(profile.atZoom(fxp.fromNumber(zoom)).maxIter, targetMaxIter)
  }
})

test('adjusted paths retain geometry and pan settings, handle zoom out and equal zoom', () => {
  const original = createAnimationPath({ ...options, targetZoom: profileOptions.targetZoom })
  const path = withAnimationAdjustment(original, createAnimationAdjustmentProfile(profileOptions))
  for (let i = 0; i < path.count; i++) {
    const { maxIter, paletteDensity, ...geometry } = path.at(i)
    assert.deepEqual(geometry, original.at(i))
    if (i * 1000 / path.fps <= path.panMs) assert.deepEqual({ maxIter, paletteDensity }, { maxIter: 110, paletteDensity: 0 })
  }
  assert.equal(path.at(path.count - 1).maxIter, 1000)
  assert.equal(path.at(path.count - 1).paletteDensity, 20)
  const out = createAnimationAdjustmentProfile({ ...profileOptions, startZoom: profileOptions.targetZoom, targetZoom: profileOptions.startZoom })
  assert.deepEqual(out.atZoom(fxp.fromNumber(10000)), { maxIter: 110, paletteDensity: 0 })
  assert.equal(out.atZoom(fxp.fromNumber(100)).maxIter, 440)
  assert.deepEqual(out.atZoom(fxp.fromNumber(1)), { maxIter: 1000, paletteDensity: 20 })
  const equal = createAnimationAdjustmentProfile({ ...profileOptions, targetZoom: profileOptions.startZoom, samples: [] })
  assert.deepEqual(equal.atZoom(fxp.fromNumber(1)), { maxIter: 1000, paletteDensity: 20 })
})

test('pan uses analyzed starting density rather than forcing zero, and joins zoom continuously', () => {
  for (const [targetDensity, spread, expectedDensity] of [[20, 80, 10], [-20, 20, -10], [0, 80, 0]]) {
    const profile = createAnimationAdjustmentProfile({
      ...profileOptions, targetDensity,
      samples: [{ high: 100, spread }, { high: 400, spread }, { high: 800, spread: 40 }],
    })
    const original = createAnimationPath({ ...options, targetZoom: profileOptions.targetZoom })
    const path = withAnimationAdjustment(original, profile)
    let previousDensity = expectedDensity
    for (let i = 0; i < path.count; i++) {
      const frame = path.at(i)
      const time = i * 1000 / path.fps
      if (time <= path.panMs) {
        assert.equal(frame.maxIter, 110)
        assert.equal(frame.paletteDensity, expectedDensity)
      }
      assert.ok(targetDensity >= 0 ? frame.paletteDensity >= previousDensity : frame.paletteDensity <= previousDensity)
      previousDensity = frame.paletteDensity
    }
    assert.equal(previousDensity, targetDensity)
    const firstZoomIndex = Math.floor(path.panMs * path.fps / 1000) + 1
    assert.ok(Math.abs(path.at(firstZoomIndex).paletteDensity - expectedDensity) < 0.01)
  }
})

test('path analysis probes 17 equal log-depth samples at the target center, with exact endpoints', async () => {
  const calls = []
  const progress = []
  const path = createAnimationPath(options)
  const adjusted = await analyzeAnimationPath({ ...profileOptions, targetZoom: options.targetZoom,
    path, targetCenter: options.targetCenter }, async (frame) => {
    calls.push(frame)
    return { values: Int32Array.from({ length: 100 }, (_, i) => i + 4) }
  }, new AbortController().signal, (p) => progress.push(p))
  assert.equal(calls.length, 17)
  calls.reverse()
  for (let i = 0; i < calls.length; i++) {
    assert.deepEqual(calls[i].center, options.targetCenter)
    assert.ok(Math.abs(Math.log(calls[i].zoom.toNumber()) - Math.log(1000) * i / 16) < 1e-9)
  }
  assert.equal(calls[0].zoom, profileOptions.startZoom)
  assert.equal(calls[16].zoom, options.targetZoom)
  assert.equal(progress[16], 1)
  assert.equal(adjusted.at(adjusted.count - 1).maxIter, 1000)
})

test('the iteration profile follows the depth of each probe, not the order they are taken in', async () => {
  const { targetZoom, targetCenter } = options, path = createAnimationPath(options), from = logZoom(profileOptions.startZoom), span = logZoom(targetZoom) - from
  for (const outward of [false, true]) {
    const ends = outward ? { startZoom: targetZoom, targetZoom: profileOptions.startZoom } : { startZoom: profileOptions.startZoom, targetZoom }, order = []
    const adjusted = await analyzeAnimationPath({ ...profileOptions, ...ends, targetMaxIter: 1e6, path, targetCenter }, async ({ zoom }) => {
      const share = (logZoom(zoom) - from) / span
      order.push(share)
      return { values: Int32Array.from({ length: 100 }, (_, k) => (k < 5 ? 2 : Math.round(100 + 4000 * share))) }
    }, new AbortController().signal, () => {})
    assert.deepEqual(order, order.toSorted((a, b) => b - a), 'The deepest view comes first')
    const first = adjusted.at(0).maxIter, middle = adjusted.at(path.count * 3 >> 2).maxIter
    if (!outward) assert.ok(first < middle, `${first} ${middle}`)
  }
})

test('analysis runs its probes together and settles all of them before reporting a failure', async () => {
  const path = createAnimationPath(options), gates = []
  const analysis = analyzeAnimationPath({ ...profileOptions, targetZoom: options.targetZoom, path, targetCenter: options.targetCenter },
    () => { gates.push(Promise.withResolvers()); return gates.at(-1).promise }, new AbortController().signal, () => {})
  let settled = false
  const outcome = analysis.then(() => 'done', (error) => error.message).finally(() => { settled = true })
  assert.equal(gates.length, 17)
  gates[3].reject(new Error('probe failed'))
  await new Promise((resolve) => setTimeout(resolve))
  assert.equal(settled, false, 'Running probes are not abandoned')
  for (const gate of gates) gate.resolve({ values: Int32Array.from({ length: 100 }, (_, i) => i + 4) })
  assert.equal(await outcome, 'probe failed')
})

test('a worker paints each frame in one pass exactly like the layers on the canvas', () => {
  const fixed = PALETTES.filter((palette) => usesColorTable(palette) && isFixedPalette(palette))
  assert.ok(fixed.length > 5 && !fixed.some(({ custom }) => custom))
  // Canvas は、不透明度を掛けた色と、下の色に残りの割合を掛けた値を別々に丸めて足す。
  const part = (c, a) => { const t = c * a + 128; return (t + (t >> 8)) >> 8 }
  const maxIter = 900, iterations = [2, 3, 4, 5, 77, 78, 500, maxIter + 3], bytes = (pixels) => [...new Uint8Array(pixels.buffer)]
  for (const [bits, levels] of [[22, 255], [24, 63]]) {
    const cells = iterations.flatMap((value) => Array.from({ length: levels + 1 }, (_, level) => [value, level]))
    const words = Uint32Array.from(cells, ([value, level], i) => (value | (i % 4) << bits | level << (bits + 2)) >>> 0)
    const values = Int32Array.from(cells, ([value]) => value), smooth = Uint8ClampedArray.from(cells, ([, level]) => level * (255 / levels))
    for (const palette of fixed) for (const [density, rotate] of [[1, 0], [-12.5, 35], [40, 300]]) {
      const table = initPallet(palette, density, rotate, 1, maxIter), layers = [0, 1].map(() => new Uint8ClampedArray(cells.length * 4))
      renderColorTable(...layers, values, smooth, null, table, true)
      const [base, over] = layers.map((layer) => [...layer]), flat = base
      const blended = base.map((v, k) => (k % 4 === 3 ? 255 : part(over[k], over[k | 3]) + part(v, 255 - over[k | 3])))
      for (const [on, expected] of [[true, blended], [false, flat]]) for (const answer of [{ words, bits, levels }, { values, smooth: on ? smooth : null }])
        for (const source of [{ table }, { palette: palette.id, density, rotate, maxIter }]) {
          const pixels = new Int32Array(cells.length)
          paintColors(pixels, answer, { ...source, smooth: on })
          assert.deepEqual(bytes(pixels), expected, `${palette.id} ${bits} ${on} ${Object.keys(answer)[0]} ${Object.keys(source)[0]}`)
        }
    }
  }
})

test('the GPU color range holds the same colors as the whole table', () => {
  const maxIter = 900
  for (const palette of PALETTES.filter((item) => usesColorTable(item) && isFixedPalette(item))) {
    const table = initPallet(palette, -5, 40, 1, maxIter), all = new Uint32Array(table.buffer)
    for (const color of [{ table }, { palette: palette.id, density: -5, rotate: 40, maxIter }]) for (const [first, last] of [[4, 40], [300, 1200]]) {
      const expected = [all[2], all[3], ...Array.from({ length: last - first + 1 }, (_, i) => all[first + i] ?? 0)]
      assert.deepEqual([...colorRange(color, first, last)], expected, `${palette.id} ${Object.keys(color)[0]} ${first}`)
    }
  }
})

test('a worker rebuilds every palette that colors pixels one by one', () => {
  const count = 400, random = (scale) => Float32Array.from({ length: count }, (_, i) => ((i * 0.618034) % 1) * scale)
  const values = Int32Array.from({ length: count }, (_, i) => i % 97 + 2), signs = Int8Array.from({ length: count }, (_, i) => i % 7)
  const palettes = PALETTES.filter((item) => !usesColorTable(item))
  assert.ok(palettes.length > 6)
  for (const palette of palettes) {
    const table = initPallet(palette, 3, 25, 1, 200), settings = structuredClone(pixelSettings(palette))
    const [expected, actual] = [palette, paletteFrom(settings, palette.trapSpec)].map((item) => {
      const pixels = new Uint8ClampedArray(4 * count)
      item.renderPixels(pixels, null, values, null, signs, table, false, random(2), random(3), random(9), 25)
      return pixels
    })
    assert.ok(new Set(new Uint32Array(expected.buffer)).size > 1, palette.id)
    assert.deepEqual(actual, expected, palette.id)
  }
})

test('a worker only calculates the colors a frame uses', (t) => {
  const palette = PALETTES.find((item) => usesColorTable(item) && isFixedPalette(item)), getColor = t.mock.method(palette, 'getColor')
  paintColors(new Int32Array(6), { values: Int32Array.from([2, 3, 4, 4, 500, 90003]), smooth: new Uint8Array(6) }, { palette: palette.id, density: 1, rotate: 0, maxIter: 100000, smooth: true })
  assert.equal(getColor.mock.callCount(), 6)
})

test('worker frames reuse only matching colors and fill newly visible iterations', (t) => {
  const [first, second] = PALETTES.filter((item) => usesColorTable(item) && isFixedPalette(item))
  const getColor = t.mock.method(first, 'getColor'), cache = {}
  const settings = { palette: first.id, density: 1, rotate: 0, maxIter: 2000000, smooth: true }
  const paint = (color, last, reuse) => {
    const pixels = new Int32Array(4)
    paintColors(pixels, { values: [2, 4, 10, last], smooth: [0, 100, 50, 200] }, color, reuse)
    return pixels
  }
  const firstFrame = paint(settings, 300, cache)
  const calls = getColor.mock.callCount()
  assert.deepEqual(paint({ ...settings }, 300, cache), firstFrame)
  assert.equal(getColor.mock.callCount(), calls)
  const next = paint(settings, 400, cache)
  assert.equal(getColor.mock.callCount(), calls + 2)
  assert.deepEqual(next, paint(settings, 400))
  for (const change of [{ density: 7 }, { rotate: 40 }, { maxIter: 400 }, { palette: second.id }]) {
    const color = { ...settings, ...change }
    assert.deepEqual(paint(color, 404, cache), paint(color, 404))
  }
})

test('analysis owns the first 10% of progress and only saved frames complete preparation', async () => {
  const analysisGate = deferred()
  const saveGate = deferred()
  const entered = deferred()
  const store = memoryStore()
  const originalPut = store.put.bind(store)
  store.put = async (i, value) => { if (i === 1) await saveGate.promise; await originalPut(i, value) }
  const animation = new PreparedAnimation({ createStore: async () => store })
  const preparing = animation.prepare({ count: 2, at: (i) => i }, async (frame) => frame, {
    analyze: async (_signal, report) => {
      report(0.5)
      entered.resolve()
      await analysisGate.promise
      report(1)
      return { count: 2, at: (i) => i + 10 }
    },
  })
  await entered.promise
  assert.equal(animation.phase, 'analysis')
  assert.equal(animation.progress, 5)
  assert.equal(store.files.length, 0)
  analysisGate.resolve()
  while (animation.progress < 55) await wait()
  assert.equal(animation.phase, 'frames')
  assert.equal(animation.progress, 55)
  assert.equal(animation.state, 'preparing')
  saveGate.resolve()
  await preparing
  assert.equal(animation.progress, 100)
  assert.equal(animation.state, 'ready')
  assert.deepEqual(store.files, [10, 11])
})

test('Stop during analysis waits for the probe, discards storage and never starts frame rendering', async () => {
  const gate = deferred()
  const entered = deferred()
  const store = memoryStore()
  const animation = new PreparedAnimation({ createStore: async () => store })
  const path = { count: 1, at: () => 1 }
  const preparing = animation.prepare(path, async () => assert.fail('rendered after stopped analysis'), {
    analyze: async (signal, report) => {
      report(0.5)
      entered.resolve()
      await gate.promise
      assert.equal(signal.aborted, true)
      return path
    },
  })
  await entered.promise
  const stopped = animation.stop()
  assert.equal(animation.busy, true)
  assert.equal(store.disposed, false)
  gate.resolve()
  await Promise.all([preparing, stopped])
  assert.equal(animation.state, 'idle')
  assert.equal(animation.phase, '')
  assert.equal(animation.progress, 0)
  assert.equal(store.disposed, true)
})

test('analysis GPU failures abort preparation and release storage', async (t) => {
  t.mock.method(console, 'error', () => {})
  const store = memoryStore()
  const animation = new PreparedAnimation({ createStore: async () => store })
  await animation.prepare({ count: 1, at: () => 1 }, async () => assert.fail('rendered after failed analysis'), {
    analyze: async () => { throw new Error('GPU lost during analysis') },
  })
  assert.equal(animation.state, 'idle')
  assert.equal(store.disposed, true)
  assert.match(animation.error, /graphics device/)
})

test('preparation overlaps encoding and ordered writes with at most two frame snapshots', async () => {
  const gates = [deferred(), deferred(), deferred()]
  const rendered = []
  const store = memoryStore()
  const animation = new PreparedAnimation({ createStore: async () => store })
  const preparing = animation.prepare({ count: 3, at: i => i }, async i => {
    rendered.push(i)
    return { blob: gates[i].promise }
  })
  await wait()
  assert.deepEqual(rendered, [0, 1])
  assert.equal(animation.progress, 0)
  gates[1].resolve(new Blob(['second']))
  await wait()
  assert.equal(store.files.length, 0, 'Encoding completion must not reorder writes')
  gates[0].resolve(new Blob(['first']))
  while (rendered.length < 3) await wait()
  gates[2].resolve(new Blob(['third']))
  await preparing
  assert.equal(animation.state, 'ready')
  assert.deepEqual(await Promise.all(store.files.map(blob => blob.text())), ['first', 'second', 'third'])
})

test('preparation computes several frames at once but writes them in order', async () => {
  const gates = Array.from({ length: 7 }, deferred)
  const started = []
  const store = memoryStore(), written = []
  const put = store.put
  store.put = async function (i, blob) { written.push(i); return put.call(this, i, blob) }
  const animation = new PreparedAnimation({ createStore: async () => store })
  const path = { count: 7, at: (i) => i * 10 }
  const preparing = animation.prepare(path, async (frame, _signal, position) => {
    started.push([frame, position.path === path, position.index])
    return gates[position.index].promise
  }, { concurrency: () => 3 })
  await wait()
  assert.deepEqual(started, [[0, true, 0], [10, true, 1], [20, true, 2]])
  gates[2].resolve({ blob: new Blob(['2']) })
  while (started.length < 4) await wait()
  assert.deepEqual(written, [], 'A later frame must wait for the earlier ones')
  for (const [i, gate] of gates.entries()) gate.resolve({ blob: new Blob([String(i)]) })
  await preparing
  assert.equal(animation.state, 'ready')
  assert.deepEqual(written, [0, 1, 2, 3, 4, 5, 6])
  assert.deepEqual(await Promise.all(store.files.map((blob) => blob.text())), ['0', '1', '2', '3', '4', '5', '6'])
})

test('Stop waits for every frame being computed before preparation settles', async () => {
  const gates = [deferred(), deferred()]
  let settled = false
  const store = memoryStore()
  const animation = new PreparedAnimation({ createStore: async () => store })
  const preparing = animation.prepare({ count: 9, at: (i) => i }, async (i, signal) => {
    await gates[i].promise
    signal.throwIfAborted()
    return new Blob(['frame'])
  }, { concurrency: () => 2 }).then(() => { settled = true })
  await wait()
  const stopping = animation.stop()
  gates[0].resolve()
  await wait()
  assert.equal(settled, false, 'The renderer is disposed after preparation settles')
  gates[1].resolve()
  await Promise.all([preparing, stopping])
  assert.equal(animation.state, 'idle')
  assert.equal(store.files.length, 0)
  assert.equal(store.disposed, true)
})

test('Stop drains a pending encoder before disposing partial storage', async () => {
  const encode = deferred()
  const store = memoryStore()
  const animation = new PreparedAnimation({ createStore: async () => store })
  const preparing = animation.prepare({ count: 1, at: i => i }, async () => ({ blob: encode.promise }))
  await wait()
  const stopping = animation.stop()
  await wait()
  assert.equal(store.disposed, false)
  encode.resolve(new Blob(['late']))
  await Promise.all([preparing, stopping])
  assert.equal(store.disposed, true)
  assert.equal(store.files.length, 0)
  assert.equal(animation.state, 'idle')
})

test('100 percent and ready wait for the packed file commit; a commit failure discards frames', async (t) => {
  t.mock.method(console, 'error', () => {})
  for (const failure of [false, true]) {
    const commit = deferred()
    const store = memoryStore()
    store.finalize = async () => { await commit.promise; if (failure) throw new Error('commit failed') }
    const animation = new PreparedAnimation({ createStore: async () => store })
    const preparing = animation.prepare({ count: 1, at: i => i }, async () => new Blob(['frame']))
    while (!store.files.length) await wait()
    assert.equal(animation.state, 'preparing')
    assert.ok(animation.progress < 100)
    commit.resolve()
    await preparing
    assert.equal(animation.state, failure ? 'idle' : 'ready')
    assert.equal(store.disposed, failure)
    assert.equal(animation.progress, failure ? 0 : 100)
  }
})

test('packed OPFS stores lossless frame slices with one writer and one immutable file snapshot', async () => {
  const chunks = []
  let closes = 0, reads = 0
  const store = new AnimationStore({
    budget: 100,
    frames: new Map(),
    writer: { write: async blob => chunks.push(blob), close: async () => { closes++ } },
    packedFile: { getFile: async () => { reads++; return new Blob(chunks) } },
  })
  await store.put(0, new Blob(['first'], { type: 'image/png' }))
  await store.put(1, new Blob(['second'], { type: 'image/png' }))
  await store.finalize()
  assert.equal((await store.get(0)).type, 'image/png')
  assert.equal(await (await store.get(1)).text(), 'second')
  assert.equal(await (await store.get(0)).text(), 'first')
  assert.equal(closes, 1)
  assert.equal(reads, 1)
  assert.equal(store.bytes, 11)
  await assert.rejects(store.get(2), /Missing/)
  await assert.rejects(store.put(2, new Blob(['late'])), /finalized/)
})

test('frames arriving during a write are saved together in order, and a failed write rejects them all', async () => {
  const gates = [Promise.withResolvers(), Promise.withResolvers()], chunks = []
  const store = new AnimationStore({
    budget: 100, frames: new Map(), packedFile: { getFile: async () => new Blob(chunks) },
    writer: { write: async (blob) => { chunks.push(blob); await gates[chunks.length - 1].promise }, close: async () => {} },
  })
  const saved = ['first', 'second', 'third'].map((text, i) => {
    const saving = store.put(i, new Blob([text]))
    return i ? saving : saving.then(() => 'saved')
  })
  await wait()
  assert.equal(chunks.length, 1)
  const late = store.put(3, new Blob(['late'])), later = store.put(4, new Blob(['later']))
  gates[0].resolve()
  await Promise.all(saved)
  await wait()
  assert.equal(chunks.length, 2, 'The waiting frames are written once')
  assert.equal(await new Blob(chunks).text(), 'firstsecondthirdlatelater')
  assert.deepEqual(store.frames.get(4), { offset: 20, size: 5, type: '' })
  gates[1].reject(new Error('disk full'))
  for (const failed of [late, later, store.put(5, new Blob(['x']))]) await assert.rejects(failed, /storage space ran out/)
})

test('a rendering failure cancels queued saves and drains the previous encoder', async (t) => {
  t.mock.method(console, 'error', () => {})
  const encode = deferred()
  const failed = deferred()
  const store = memoryStore()
  const animation = new PreparedAnimation({ createStore: async () => store })
  const preparing = animation.prepare({ count: 2, at: i => i }, async i => {
    if (i) { failed.resolve(); throw new Error('GPU lost') }
    return { blob: encode.promise }
  })
  await failed.promise
  await wait()
  assert.equal(store.disposed, false)
  encode.resolve(new Blob(['stale']))
  await preparing
  assert.equal(animation.state, 'idle')
  assert.equal(animation.progress, 0)
  assert.equal(store.files.length, 0)
  assert.equal(store.disposed, true)
})

test('indexed frames preserve opaque colors, rare entries and dimensions within a strict byte limit', async () => {
  const width = 512, height = 256
  for (const color of [() => 0xffffff, (i) => i % 4, (i) => i < 32768 ? (i * 509) : 0]) {
    const pixels = Uint32Array.from({ length: width * height }, (_, i) => 0xff000000 | color(i))
    const frame = indexedFrame(pixels, width, height, pixels.byteLength)
    assert.ok(frame.size < pixels.byteLength / 2)
    const buffer = await frame.arrayBuffer()
    assert.deepEqual(unpackFrame(buffer), { pixels, width, height })
    assert.throws(() => unpackFrame(buffer.slice(0, -1)))
    assert.equal(indexedFrame(pixels, width, height, frame.size), null)
  }
})

test('indexed frames leave transparency and excessive color counts to the image encoder', () => {
  const pixels = Uint32Array.from({ length: 32769 }, (_, i) => 0xff000000 | i)
  assert.equal(indexedFrame(pixels, pixels.length, 1, pixels.byteLength), null)
  pixels.fill(0xffffffff)
  pixels[1] = 0x80ffffff
  assert.equal(indexedFrame(pixels, pixels.length, 1, pixels.byteLength), null)
})
