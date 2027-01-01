import { AnimationStore, analyzeAnimationIterations, analyzeAnimationPath, createAnimationPath } from '../animation.mjs'
import { AnimationGpuSession } from '../animationGpuSession.mjs'
import { decodeFrame, indexedFrame } from '../indexedFrame.mjs'
import { functionPresets } from '../functionPresets.mjs'
import * as fxp from '../fxp.mjs'
import { COLOR_PATTERN, colorRange, getPalette, initPallet, paintColors, paletteFrom, trapColorTable } from '../palette.js'
import { encodeWebp } from '../webpEncoder.mjs'
import { WebpGpuEncoder } from '../webpGpuEncoder.mjs'

const assert = (condition, message) => {
  if (!condition) throw new Error(message)
}
const rejects = async (operation, message) => {
  let rejected = false
  try {
    await operation()
  } catch {
    rejected = true
  }
  assert(rejected, message)
}

async function storageChecks() {
  const store = await AnimationStore.create()
  try {
    await store.put(0, new Blob(['frame']))
    await AnimationStore.cleanup()
    assert((await (await store.get(0)).text()) === 'frame', 'Cleanup deleted an active session')
    const root = await AnimationStore.root()
    const orphan = `session-${crypto.randomUUID()}`
    await root.getDirectoryHandle(orphan, { create: true })
    await AnimationStore.cleanup()
    await rejects(() => root.getDirectoryHandle(orphan), 'Abandoned data was not removed')
    const quotaStore = new AnimationStore({ budget: 1, directory: store.directory })
    await rejects(() => quotaStore.put(1, new Blob(['too large'])), 'Storage quota was not enforced')
  } finally {
    await store.dispose()
  }
  await rejects(() => store.root.getDirectoryHandle(store.name), 'Disposed session was not deleted')
}

function fixture(device, kind, { maxIter = 64, z0Components, workerCount = 0, palette: chosen } = {}) {
  const palette = chosen ?? (kind === 'orbit' ? Object.assign(Object.create(getPalette('blue_gold')), {
    trapSpec: { mode: 'distance_closest', shape: 'ring', size: 0.5 },
  }) : getPalette('blue_gold'))
  const view = {
    width: 63,
    height: 35,
    max_iter: maxIter,
    precision: 64,
    requiredPrecision: 32,
    smooth: true,
    supersampling: 2,
    escapeRadius: 4,
    fractalType: kind === 'direct' ? 'custom' : 'mandelbrot',
    iterationFunction: kind === 'direct' ? 'z*z + c + 0.01*zDelay(2)' : 'z*z+c',
    palette: initPallet(palette, 20, 0, undefined, maxIter),
    paletteComponent: { palette, density: '20', rotate: '0' },
    setZoom(zoom) {
      this.zoom = zoom
    },
    setCenter(center) {
      this.center = center
    },
    canvas2complex(x, y) {
      return [fxp.fromNumber(-2 + (x / this.width) * 3, 64), fxp.fromNumber(-1 + (y / this.height) * 2, 64)]
    },
  }
  let created = false
  let received = false
  let receivedRgba = false
  const targetComponent = view.paletteComponent
  const session = new AnimationGpuSession({
    view,
    sources: Object.fromEntries(['direct', 'perturbation', 'orbit'].map((name) =>
      [name, { devicePromise: Promise.resolve(device), available: true }])),
    select: (_view, { analysis = false } = {}) => analysis && kind === 'orbit' ? 'direct' : kind,
    z0: [0, 0],
    z0Components,
    colorPatternId: chosen?._colorPatternId ?? 'cosine_rgb',
    workerCount,
    createScreen() {
      created = true
      const canvas = document.createElement('canvas')
      canvas.width = view.width
      canvas.height = view.height
      const screen = {
        canvas,
        offscreen: canvas,
        smoothscreen: canvas,
        renderRgba(rgba) {
          receivedRgba = true
          received = rgba.some((value) => value !== 0)
          canvas.getContext('2d').putImageData(new ImageData(rgba, view.width, view.height), 0, 0)
        },
        render(lookup, _maxIter, smooth, paletteObj, rotate) {
          received = this.values.some((value) => value > 4)
          const base = new ImageData(view.width, view.height)
          const overlay = new ImageData(view.width, view.height)
          paletteObj.renderPixels(base.data, overlay.data, this.values, this.smooth, this.signs, lookup,
            smooth, this.zreal, this.zimag, this.otData, rotate)
          const context = canvas.getContext('2d')
          context.putImageData(base, 0, 0)
          if (smooth && paletteObj.supportsSmooth) {
            const temporary = document.createElement('canvas')
            temporary.width = view.width
            temporary.height = view.height
            temporary.getContext('2d').putImageData(overlay, 0, 0)
            context.drawImage(temporary, 0, 0)
          }
        },
      }
      for (const key of ['values', 'smooth', 'signs', 'zreal', 'zimag', 'otData'])
        screen[key] = new Float32Array(view.width * view.height)
      return screen
    },
  })
  return { session, view, targetComponent, created: () => created, received: () => received, receivedRgba: () => receivedRgba }
}

const imageHash = async (blob) => {
  const bitmap = await createImageBitmap(blob)
  try {
    const canvas = document.createElement('canvas')
    canvas.width = bitmap.width
    canvas.height = bitmap.height
    const context = canvas.getContext('2d')
    context.drawImage(bitmap, 0, 0)
    const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data
    return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', pixels)), (byte) => byte.toString(16).padStart(2, '0')).join('')
  } finally { bitmap.close() }
}

// 符号化した画像をブラウザーで復号し、元の画素と比べる。
async function encoderChecks() {
  let seed = 1
  const random = () => (seed = Math.imul(seed, 1103515245) + 12345 >>> 0) / 2 ** 32
  const spread = (x, y, k) => 127 + 127 * Math.sin(k + Math.hypot(x - 40, y - 30) / (4 + k))
  const images = {
    flat: () => [12, 34, 56],
    // 一色の広い領域を、残差 0 の番号を上書きする雑音で挟む。
    mixed: (x, y) => (y % 40 < 6 ? [random() * 256, random() * 256, random() * 256] : [9, 200, 31]),
    noise: () => [random() * 256, random() * 256, random() * 256],
    smooth: (x, y) => [spread(x, y, 0), spread(x, y, 1), spread(x, y, 2)],
    bands: (x, y) => [((x * y) >> 5) * 20, ((x * y) >> 5) * 50, ((x + y) >> 4) * 9],
    late: (x, y) => (y > 90 ? [x * 7, y * 5, x ^ y] : [0, 0, 0]),
  }
  for (const [width, height] of [[1, 1], [1, 70], [70, 1], [31, 33], [32, 64], [215, 175], [900, 130]]) {
    for (const [name, color] of Object.entries(images)) {
      const image = new ImageData(width, height)
      for (let i = 0; i < width * height; i++) image.data.set([...color(i % width, Math.floor(i / width)), 255], 4 * i)
      const blob = encodeWebp(image.data, width, height)
      assert(blob?.type === 'image/webp', `${name} ${width}x${height}: not encoded`)
      const bitmap = await createImageBitmap(blob)
      const context = new OffscreenCanvas(width, height).getContext('2d')
      assert(bitmap.width === width && bitmap.height === height, `${name} ${width}x${height}: wrong size`)
      context.drawImage(bitmap, 0, 0)
      bitmap.close()
      const decoded = context.getImageData(0, 0, width, height).data
      assert(decoded.every((value, i) => value === image.data[i]), `${name} ${width}x${height}: pixels changed`)
      image.data[4 * (width * height - 1) + 3] = 254
      assert(encodeWebp(image.data, width, height) === null, `${name} ${width}x${height}: transparency was dropped`)
    }
  }
}

const readPixels = async (blob) => {
  const bitmap = await decodeFrame(blob), { width, height } = bitmap
  const context = new OffscreenCanvas(width, height).getContext('2d')
  context.drawImage(bitmap, 0, 0)
  bitmap.close()
  return context.getImageData(0, 0, width, height).data
}

// GPU が配色して符号化した画像は、CPU で同じ結果を配色した画素と一致する。
async function gpuEncoderChecks(device) {
  let seed = 7
  const random = (range) => (seed = Math.imul(seed, 1103515245) + 12345 >>> 0) % range
  const near = (x, y) => Math.floor(40 + 30 * Math.sin(Math.hypot(x - 90, y - 50) / 9))
  const images = {
    inside: () => 2,
    smooth: near,
    // 色の範囲も出現回数も、直前の画像と大きく変わる。
    far: (x, y) => 9000 + near(x, y),
    noise: () => 4 + random(3000),
    mixed: (x, y) => (y % 40 < 6 ? 4 + random(900) : x < 60 ? 3 : 77),
  }
  for (const [width, height] of [[1, 1], [1, 70], [70, 1], [31, 33], [215, 175], [900, 130]]) for (const [bits, levels] of [[22, 255], [24, 63]]) {
    const encoder = new WebpGpuEncoder(device, width, height)
    const source = device.createBuffer({ size: 4 * width * height, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
    try {
      for (const smooth of [true, false]) for (const [name, value] of Object.entries(images)) {
        const words = Uint32Array.from({ length: width * height }, (_, i) => {
          const v = value(i % width, Math.floor(i / width))
          return (v | i % 4 << bits | (v < 4 ? 0 : random(levels + 1)) << (bits + 2)) >>> 0
        })
        const color = { palette: 'mandelbrot', density: 5, rotate: 30, maxIter: 10000, smooth }, expected = new Int32Array(words.length)
        paintColors(expected, { words, bits, levels }, color)
        device.queue.writeBuffer(source, 0, words)
        const label = `GPU encoder ${name} ${width}x${height} ${bits} ${smooth}`
        const colors = (first, last) => colorRange(color, first, last), format = { bits, levels, smooth }
        const blob = await encoder.encode(source, format, colors)
        assert(blob?.type === 'image/webp', `${label}: not encoded`)
        if (name === 'noise' && !smooth && width === 900) {
          const indexed = await encoder.readPixels((pixels) => indexedFrame(pixels, width, height, blob.size))
          assert(indexed && indexed.size < blob.size, `${label}: no storage saving`)
          const restored = new Int32Array((await readPixels(indexed)).buffer)
          assert(restored.length === expected.length && restored.every((v, i) => v === expected[i]), `${label}: indexed pixels changed`)
        }
        // 直前の画像に合わせた符号が合わなければ、その画像に合わせて書き直す。
        const again = await encoder.encode(source, format, colors)
        assert(blob.size <= 1.05 * again.size + 64, `${label}: ${blob.size} bytes with the previous codes, ${again.size} bytes with its own`)
        const decoded = new Int32Array((await readPixels(blob)).buffer)
        assert(decoded.length === expected.length && decoded.every((v, i) => v === expected[i]), `${label}: pixels changed`)
      }
      // 決まっていない画素が残る画像は、呼び出し側の計算に任せる。
      device.queue.writeBuffer(source, 0, new Uint32Array(1))
      const color = { palette: 'mandelbrot', density: 5, rotate: 30, maxIter: 10000 }
      assert(await encoder.encode(source, { bits, levels, smooth: false }, (first, last) => colorRange(color, first, last)) === null, 'GPU encoder kept an undecided pixel')
    } finally {
      encoder.dispose()
      source.destroy()
    }
  }
}

// 軌道の集計値を GPU で配色した画像は、CPU の配色と 1 段階までしか違わない。
async function gpuTrapEncoderChecks(device) {
  const width = 190, height = 140, bits = 22, encoder = new WebpGpuEncoder(device, width, height)
  const source = device.createBuffer({ size: 8 * width * height, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
  const values = Int32Array.from({ length: width * height }, (_, i) => (i % 97 ? 4 + i % 300 : 2)), signs = new Int8Array(values.length)
  const measured = {
    [COLOR_PATTERN.COSINE_RGB]: (i) => (i * 0.00037) ** 2, [COLOR_PATTERN.HSL_CAPTURE]: (i) => (i % 11 ? i % 5000 + (i % 89) / 89 : 0), [COLOR_PATTERN.TIA_TRIANGLE]: (i) => i / values.length,
  }
  const chosen = [[250, 10, 60], [20, 130, 40], [0, 90, 255]], failures = []
  try {
    for (const [pattern, value] of Object.entries(measured)) for (const colors of [undefined, chosen]) for (const cycles of [undefined, 7.3]) {
      const settings = { inSetColor: [9, 8, 7], trap: true, pattern, colors, cycles }, label = `GPU trap colors ${pattern} ${!!colors} ${cycles}`
      const otData = Float32Array.from(values, (_, i) => value(i)), words = new Uint32Array(2 * values.length)
      values.forEach((v, i) => { words[2 * i] = v | 1 << bits })
      new Float32Array(words.buffer).forEach((_, i, all) => { if (i % 2) all[i] = otData[i >> 1] })
      const expected = new Uint8ClampedArray(4 * values.length)
      paletteFrom(settings, { mode: 'tia' }).renderPixels(expected, null, values, null, signs, null, false, null, null, otData)
      device.queue.writeBuffer(source, 0, words)
      const actual = await readPixels(await encoder.encodeTraps(source, { bits }, trapColorTable(settings)))
      const changes = expected.map((v, i) => Math.abs(v - actual[i])), changed = changes.filter((v) => v).length
      if (Math.max(...changes.filter((v) => v), 0) > 1 || changed > expected.length / 1000) failures.push(`${label}: ${changed} components changed`)
    }
    assert(!failures.length, failures.join('\n'))
    // 決まっていない画素と、単精度では周回の端数が決まらない値は、CPU の配色に任せる。
    const table = trapColorTable({ inSetColor: [0, 0, 0], pattern: COLOR_PATTERN.COSINE_RGB })
    for (const pair of [[0, 0], [9, 1e30]]) {
      encoder.rest = 0
      device.queue.writeBuffer(source, 0, new Uint32Array([pair[0], new Uint32Array(new Float32Array([pair[1]]).buffer)[0]]))
      assert(await encoder.encodeTraps(source, { bits }, table) === null, `GPU trap colors kept an undecided value ${pair}`)
    }
    const pixels = Uint32Array.from(values, (v, i) => 0xff000000 | Math.imul(v, 7919) & 0xffffff ^ i)
    const decoded = new Uint32Array((await readPixels(await encoder.encodePixels(pixels))).buffer)
    assert(decoded.every((v, i) => v === pixels[i]), 'GPU encoder changed painted pixels')
  } finally {
    encoder.dispose()
    source.destroy()
  }
}

// Worker が配色して圧縮したフレームは、メインスレッドで描いたフレームと同じ画素になる。
async function workerChecks(device, frame) {
  for (const smooth of [true, false]) {
    const local = fixture(device, 'direct'), pooled = fixture(device, 'direct', { workerCount: 1 })
    try {
      local.view.smooth = pooled.view.smooth = smooth
      const signal = new AbortController().signal
      const expected = await local.session.render(frame, signal), blob = await pooled.session.render(frame, signal)
      assert(blob.type === 'image/webp' && !pooled.created(), 'The worker did not encode the frame')
      assert(await imageHash(blob) === await imageHash(expected), 'The worker frame differs from the page frame')
    } finally {
      local.session.dispose()
      pooled.session.dispose()
    }
  }
}

// 色の表だけでは決まらない配色も、Worker とメインスレッドで同じ画素になる。
async function workerPaletteChecks(device, frame) {
  for (const [kind, id, preset] of [['direct', 'stripe'], ['direct', 'grid'], ['direct', 'convergence', 'Newton · Cube Roots of Unity'], ['orbit', 'orbit_trap_ring'], ['orbit', 'orbit_trap_cross'], ['orbit', 'orbit_trap_tia']]) {
    const palette = getPalette(id), tests = [0, 1].map((workerCount) => fixture(device, kind, { workerCount, palette }))
    try {
      const signal = new AbortController().signal, images = []
      for (const { session, view } of tests) {
        view.supersampling = 0
        if (preset) view.iterationFunction = functionPresets.find(({ label }) => label === preset).expr
        images.push(await readPixels(await session.render(frame, signal)))
      }
      assert(!tests[1].created(), `${id}: the page painted a worker frame`)
      assert(new Set(new Uint32Array(images[0].buffer)).size > 1, `${id}: blank frame`)
      assert(images[0].every((v, i) => v === images[1][i]), `${id}: the worker colors differ from the page`)
    } finally {
      for (const { session } of tests) session.dispose()
    }
  }
}

// 参照と区間の表を共有する連続フレームは、一枚ずつ計算したフレームと同じ絵になる。
async function sharedFrameChecks(device) {
  const scale = 256, center = [fxp.fromNumber(0, scale), fxp.fromNumber(1, scale)]
  const path = { count: 6, at: (i) => ({ zoom: fxp.fromNumber(2 ** (110 + i)), center }) }
  for (const id of ['mandelbrot', 'orbit_trap_ring', 'orbit_trap_cross', 'orbit_trap_tia']) {
    const palette = getPalette(id), tests = [0, 1].map((workerCount) => fixture(device, 'direct', { maxIter: 400, workerCount, palette }))
    try {
      for (const { view } of tests) {
        Object.assign(view, { requiredPrecision: 130, precision: scale, supersampling: 0, iterationFunction: 'z^2 + c' })
        view.setZoom = (zoom) => { view.zoom = zoom }
        view.canvas2complex = (x, y) => [[x / view.width - 0.5, 0], [y / view.height - 0.5, 1]].map(([v, k]) =>
          fxp.fromNumber(v * 3 / view.zoom.toNumber(), scale).add(center[k]))
      }
      const signal = new AbortController().signal
      const frames = await Promise.all(Array.from({ length: path.count }, (_, index) => tests[1].session.prepareFrame(path.at(index), signal, { path, index })))
      assert(tests[1].session.groups[0].shared?.id, `${id}: the frames did not share a reference`)
      for (let i = 0; i < path.count; i++) {
        const [expected, actual] = [await readPixels(await tests[0].session.render(path.at(i), signal)), await readPixels(await frames[i].blob)]
        assert(new Set(new Uint32Array(expected.buffer)).size > 1, `${id} ${i}: blank frame`)
        // 通常の配色は参照を、軌道の配色は先頭を飛ばす多項式を群で共有する。単精度の丸めが境目にある画素の、わずかな差だけを認める。
        const changes = expected.map((v, k) => Math.abs(v - actual[k])), changed = changes.reduce((sum, v) => sum + Number(v > 0), 0)
        assert(changed <= expected.length / 1000 && Math.max(...changes) <= 8, `${id} ${i}: ${changed} shared components differ`)
      }
    } finally {
      for (const { session } of tests) session.dispose()
    }
  }
}

async function adjustmentChecks(device) {
  const metrics = []
  for (const name of ['mandelbrot', 'history', 'deep', 'stripe', 'grid', 'orbit']) {
    document.querySelector('#result').textContent = `Checking adjustment: ${name}`
    const kind = name === 'deep' ? 'perturbation' : name === 'orbit' ? 'orbit' : 'direct'
    const targetMaxIter = name === 'deep' ? 1200 : 512
    const test = fixture(device, kind, { maxIter: targetMaxIter })
    const { view, session } = test
    view.width = 320
    view.height = 180
    view.precision = 96
    view.requiredPrecision = name === 'deep' ? 80 : 32
    if (name !== 'history') view.iterationFunction = 'z*z+c'
    if (name === 'stripe' || name === 'grid') view.paletteComponent.palette = getPalette(name)
    view.palette = initPallet(view.paletteComponent.palette, 20, 0, undefined, targetMaxIter)
    view.canvas2complex = function (x, y) {
      const scale = fxp.fromNumber(this.width / 4, this.precision).multiply(this.zoom.withScale(this.precision))
      return [x - this.width / 2, y - this.height / 2].map((offset, i) =>
        this.center[i].withScale(this.precision).add(fxp.fromNumber(offset, this.precision).divide(scale)))
    }
    const center = name === 'deep' ? [0.2500098571777344, 0] : [-0.745, 0.186]
    const targetCenter = center.map((v) => fxp.fromNumber(v, 96))
    const startZoom = fxp.fromNumber(1, 96)
    const targetZoom = fxp.fromNumber(name === 'deep' ? 1e10 : 100, 96)
    const targetFrame = { center: targetCenter, zoom: targetZoom }
    const controller = new AbortController()
    try {
      const baseline = await imageHash(await session.render(targetFrame, controller.signal))
      const path = createAnimationPath({ startCenter: targetCenter, startZoom, targetCenter, targetZoom, seconds: 5, fps: 15 })
      let probes = 0
      let targetStats
      const adjusted = await analyzeAnimationPath({ path, startZoom, targetZoom, targetCenter,
        minimum: '16', targetMaxIter, targetDensity: 20 }, async (frame, signal) => {
        const answer = await session.probe(frame, signal)
        assert(answer.values.length === 192 * 108, `${name}: incorrect probe resolution`)
        probes++
        if (probes === 17) targetStats = analyzeAnimationIterations(answer.values)
        return answer
      }, controller.signal, () => {})
      assert(probes === 17, `${name}: incorrect analysis count`)
      assert(view.smooth && view.supersampling === 2, `${name}: probes changed final quality`)
      const first = adjusted.at(0)
      assert(first.maxIter >= 16 && first.maxIter < targetMaxIter && first.paletteDensity >= 0 && first.paletteDensity <= 20,
        `${name}: incorrect start settings`)
      if (name !== 'deep') assert(first.paletteDensity > 0, `${name}: measured start density was forced to zero`)
      const lastPanIndex = Math.floor(adjusted.panMs * adjusted.fps / 1000)
      assert(adjusted.at(lastPanIndex).paletteDensity === first.paletteDensity, `${name}: pan density changed`)
      await session.render(first, controller.signal)
      const middle = adjusted.at(Math.floor(adjusted.count / 2))
      await session.render(middle, controller.signal)
      const final = adjusted.at(adjusted.count - 1)
      assert(final.maxIter === targetMaxIter && final.paletteDensity === 20, `${name}: incorrect target settings`)
      assert(await imageHash(await session.render(final, controller.signal)) === baseline, `${name}: final image changed`)
      assert(await imageHash(await session.render(targetFrame, controller.signal)) === baseline, `${name}: OFF image changed`)
      assert(test.targetComponent.density === '20' && test.targetComponent !== view.paletteComponent,
        `${name}: target component changed`)
      // 同じ深度の目標反復数に対する途中フレームの打ち切りを測る。集合内と脱出の印がサンプル平均で混ざらないようにする。
      view.smooth = false
      view.supersampling = 0
      const reference = await session.compute({ center: middle.center, zoom: middle.zoom }, controller.signal)
      const result = await session.compute(middle, controller.signal)
      let escaped = 0
      let lost = 0
      for (let i = 0; i < reference.values?.length; i++) {
        if (reference.values[i] >= 4) { escaped++; if (result.values[i] < 4) lost++ }
      }
      const referenceStats = reference.values && analyzeAnimationIterations(reference.values)
      const currentStats = result.values && analyzeAnimationIterations(result.values)
      assert(!escaped || lost / escaped < 0.02, `${name}: ${lost} of ${escaped} escaping pixels were cut off`)
      metrics.push({ name, startDensity: first.paletteDensity, iterations: middle.maxIter, density: middle.paletteDensity,
        escaped, lost, lossFraction: escaped ? lost / escaped : null,
        bandWidth: currentStats ? 2 ** (middle.paletteDensity / 10) * currentStats.spread : null,
        referenceBandWidth: referenceStats ? 2 ** (20 / 10) * referenceStats.spread : null,
        targetBandWidth: targetStats ? 2 ** (20 / 10) * targetStats.spread : null })
    } finally { session.dispose() }
  }
  globalThis.animationAdjustmentMetrics = metrics
}

async function gpuChecks() {
  const adapter = await navigator.gpu?.requestAdapter()
  const device = await adapter?.requestDevice()
  assert(device, 'WebGPU is required; CPU fallback must not pass this test')
  const errors = []
  device.addEventListener('uncapturederror', (event) => errors.push(event.error.message))
  const frame = { zoom: fxp.fromNumber(1), center: [fxp.fromNumber(-0.5), fxp.fromNumber(0)] }
  try {
    for (const kind of ['direct', 'perturbation', 'orbit']) {
      const test = fixture(device, kind)
      try {
        const blob = await test.session.render(frame, new AbortController().signal)
        assert(blob.type === 'image/png' && blob.size > 0 && test.received(), `${kind}: no completed GPU frame`)
        const abort = new AbortController()
        abort.abort()
        await rejects(() => test.session.render(frame, abort.signal), `${kind}: ignored cancellation`)
      } finally {
        test.session.dispose()
      }
    }
    await gpuEncoderChecks(device)
    await gpuTrapEncoderChecks(device)
    await workerChecks(device, frame)
    await workerPaletteChecks(device, frame)
    await sharedFrameChecks(device)
    for (const kind of ['direct', 'orbit']) {
      const hashes = new Set()
      for (const z0Components of ['both', 'real', 'imag', 'none']) {
        const { session } = fixture(device, kind, { z0Components })
        try {
          hashes.add(await imageHash(await session.render(frame, new AbortController().signal)))
        } finally {
          session.dispose()
        }
      }
      assert(hashes.size === 4, kind + ': animation lost z0 component selection')
    }
    const convergence = fixture(device, 'direct')
    try {
      convergence.view.iterationFunction = functionPresets.find(({ label }) => label === 'Newton · Cube Roots of Unity').expr
      convergence.view.paletteComponent.palette = getPalette('convergence')
      const blob = await convergence.session.render(frame, new AbortController().signal)
      assert(convergence.receivedRgba(), 'Newton supersampling did not render per-sample colors')
      const bitmap = await createImageBitmap(blob)
      try {
        const canvas = document.createElement('canvas')
        canvas.width = bitmap.width
        canvas.height = bitmap.height
        const context = canvas.getContext('2d')
        context.drawImage(bitmap, 0, 0)
        const pixels = context.getImageData(0, 0, bitmap.width, bitmap.height).data
        const basins = new Set()
        for (let i = 0; i < pixels.length; i += 4) {
          const [r, g, b] = [pixels[i], pixels[i + 1], pixels[i + 2]]
          if (r > g + 30 && r > b + 30) basins.add('R')
          if (g > r + 30 && g > b + 30) basins.add('G')
          if (b > r + 30 && b > g + 30) basins.add('B')
        }
        assert(basins.size === 3, 'Newton animation did not preserve all three basin hues')
      } finally {
        bitmap.close()
      }
    } finally {
      convergence.session.dispose()
    }
    await adjustmentChecks(device)
    const limited = new Proxy(device, {
      get(target, key) {
        if (key === 'limits')
          return { maxBufferSize: 32, maxStorageBufferBindingSize: 32, maxComputeWorkgroupsPerDimension: 1 }
        const value = Reflect.get(target, key, target)
        return typeof value === 'function' ? value.bind(target) : value
      },
    })
    const oversized = fixture(limited, 'direct')
    try {
      await rejects(() => oversized.session.render(frame, new AbortController().signal), 'GPU buffer limit was ignored')
      assert(!oversized.created(), 'Screen allocated before buffer validation')
    } finally {
      oversized.session.dispose()
    }
    const failed = fixture(device, 'direct')
    try {
      const { renderer } = await failed.session.rendererFor('direct')
      renderer.pipeline.getPipeline = async () => {
        throw new Error('Injected GPU pipeline failure')
      }
      await rejects(
        () => failed.session.render(frame, new AbortController().signal),
        'GPU pipeline failure silently succeeded',
      )
    } finally {
      failed.session.dispose()
    }
    assert(errors.length === 0, errors.join('\n'))
    const lost = fixture(device, 'direct')
    try {
      await lost.session.render(frame, new AbortController().signal)
      device.destroy()
      await device.lost
      await rejects(() => lost.session.render(frame, new AbortController().signal), 'Lost device silently succeeded')
    } finally {
      lost.session.dispose()
    }
  } finally {
    device.destroy()
  }
}

try {
  await storageChecks()
  await encoderChecks()
  await gpuChecks()
  document.querySelector('#result').textContent =
    'PASS: OPFS roundtrip, active lock protection, orphan cleanup, quota, lossless WebP roundtrip, GPU WebP roundtrip, worker/page frame and palette parity, shared deep frames, direct/history, Newton basin hues, perturbation, Orbit Trap, supersampling, analysis, adaptive iterations/density, target/OFF image parity, intermediate metrics, cancellation, allocation preflight, pipeline failure, device loss'
  document.documentElement.dataset.result = 'passed'
} catch (error) {
  document.querySelector('#result').textContent = error.stack
  document.documentElement.dataset.result = 'failed'
  console.error(error)
}
