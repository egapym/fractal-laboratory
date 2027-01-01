// アニメーションのフレームを、メインスレッドから独立した GPU デバイスで計算し、配色して可逆圧縮の画像にする。
import { usesWebpFrames } from './animation.mjs'
import { AnimationFrameRenderer } from './animationFrameRenderer.mjs'
import { ReferenceExchange } from './animationReference.mjs'
import { rememberCoil } from './coiledOrbit.mjs'
import * as fxp from './fxp.mjs'
import { indexedFrame } from './indexedFrame.mjs'
import { colorRange, initPallet, paintColors, paletteFrom, trapColorTable } from './palette.js'
import { isBitmapTrap } from './rebasedTrap.mjs'
import { encodeWebp } from './webpEncoder.mjs'
import { warmWebpEncoder, WebpGpuEncoder } from './webpGpuEncoder.mjs'

const channels = ['values', 'smooth', 'signs', 'zreal', 'zimag', 'otData', 'rgba']
let controller = new AbortController()
let trapSpec = null
let device = null
// 並行して進めるフレームの描画器。一つが GPU を待つ間に、もう一つが次のフレームを準備する。
const lanes = []
// 大きい画像は GPU が律速になるので、バッファーを増やさずに 1 枚ずつ進める。
const LANES = 2, MAX_PARALLEL_PIXELS = 2 ** 20
let running = 0
let painter = null
const colorCache = {}
// 中心が動かない区間の参照。計算する Worker は、先に頼まれた順に AnimationFramePool が決める。
const references = new ReferenceExchange((id) => self.postMessage({ type: 'path', id }))
const jobs = []

async function start() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
  device = await adapter?.requestDevice()
  if (!device) throw new Error('WebGPU is unavailable in workers')
  // 次の準備まで Worker を残すので、待つ間にデバイスを失ったことも伝える。
  device.lost.then(() => self.postMessage({ type: 'unavailable', message: 'WebGPU device lost' }))
  warmWebpEncoder(device)
  const source = { available: true, devicePromise: Promise.resolve(device) }
  for (let i = 0; i < LANES; i++) lanes.push({ renderer: new AnimationFrameRenderer({ direct: source, perturbation: source, orbit: source }), encoder: null })
}
const started = start().then(
  () => self.postMessage({ type: 'ready' }),
  (error) => self.postMessage({ type: 'unavailable', message: error.message }),
)

// 座標の BigInt は複製できるが、クラスの情報は失われる。
function reviveView(view) {
  view.frameTopLeft = view.frameTopLeft.map(fxp.fromJSON)
  view.frameBottomRight = view.frameBottomRight.map(fxp.fromJSON)
}

function encoderFor(lane, w, h) {
  if (lane.encoder?.width !== w || lane.encoder.height !== h) {
    lane.encoder?.dispose()
    lane.encoder = new WebpGpuEncoder(device, w, h)
  }
  return lane.encoder
}

// 色の表だけでは決まらない配色は、画素ごとの値から色を計算する。
function paintPixels(data, { values, ...answer }, { pixels, density, rotate, maxIter }) {
  const key = JSON.stringify([pixels, rotate])
  if (painter?.key !== key) painter = { key, palette: paletteFrom(pixels, trapSpec) }
  const { palette } = painter
  // 明るさの表を使うのは、収束する式の配色だけ。
  if (pixels.convergence && painter.range !== `${maxIter}:${density}`) {
    painter.range = `${maxIter}:${density}`
    painter.table = initPallet(palette, density, rotate, 0, maxIter)
  }
  // 計算側が省いた配列は、すべて 0 とみなす。
  if (painter.empty?.length !== values.length) painter.empty = new Float32Array(values.length)
  const [signs, real, imag, trapped] = ['signs', 'zreal', 'zimag', 'otData'].map((name) => answer[name] ?? painter.empty)
  palette.renderPixels(data, null, values, null, signs, painter.table, false, real, imag, trapped, rotate)
}

// 配色した画素を可逆圧縮の画像にする。GPU で配色まで済んだ結果はそのまま使う。
async function encode(lane, { w, h }, answer, color) {
  if (lane.screen?.width !== w || lane.screen.height !== h) lane.screen = { width: w, height: h }
  const { screen } = lane
  screen.image ??= new ImageData(w, h)
  const { image } = screen
  if (answer.rgba) image.data.set(answer.rgba)
  else if (color.pixels) paintPixels(image.data, answer, color)
  else paintColors(new Int32Array(image.data.buffer), answer, color, colorCache)
  const webp = usesWebpFrames(w, h)
    ? (isOpaque(image.data) && await encoderFor(lane, w, h).encodePixels(image.data)) || encodeWebp(image.data, w, h) : null
  if (webp) return webp
  screen.canvas ??= new OffscreenCanvas(w, h)
  // GPU に置くと、書き込みと読み出しのたびに転送が要る。
  screen.canvas.getContext('2d', { willReadFrequently: true }).putImageData(image, 0, 0)
  return screen.canvas.convertToBlob({ type: 'image/png' })
}

const isOpaque = ({ buffer }) => {
  const colors = new Int32Array(buffer)
  let all = -1
  for (let i = 0; i < colors.length; i++) all &= colors[i]
  return all >>> 24 === 255
}

// WebP が十分に縮んだ画像では、画素の読み戻しと再圧縮を省く。
function shouldTryIndexed({ w, h }, blob) {
  return blob.type === 'image/webp' && w * h >= 16384 && blob.size > w * h
}

async function compactGpu(lane, task, blob) {
  if (!shouldTryIndexed(task, blob)) return blob
  return await lane.encoder.readPixels((rgba) => indexedFrame(rgba, task.w, task.h, blob.size)) ?? blob
}

// 配色済みの画像だけを手元に残し、描画器を次の計算に返してから圧縮する。
async function compactImage(screen, blob, signal) {
  const { image } = screen
  screen.image = null
  try {
    await afterNextFrame()
    signal.throwIfAborted()
    return indexedFrame(new Uint32Array(image.data.buffer), image.width, image.height, blob.size) ?? blob
  } finally {
    screen.image ??= image
  }
}

// 色の表で描く画像は、計算結果を読み戻さずに GPU で圧縮まで済ませる。
function frameEncoder(lane, { w, h }, color) {
  if (!usesWebpFrames(w, h)) return null
  if (color.pixels) {
    if (!color.pixels.trap || isBitmapTrap(trapSpec)) return null
    const table = trapColorTable(color.pixels)
    return (source, format) => encoderFor(lane, w, h).encodeTraps(source, format, table)
  }
  return (source, format) => encoderFor(lane, w, h).encode(source, { ...format, smooth: color.smooth }, (first, last) => colorRange(color, first, last))
}

async function report(id, work) {
  try {
    const { result, transfer = [] } = await work()
    self.postMessage({ type: 'result', id, result }, transfer)
  } catch (error) {
    self.postMessage({ type: 'error', id, name: error.name, message: error.message })
  }
}

// 配色と圧縮は、続くフレームを GPU へ渡した後に回し、その計算を待つ間に進める。
// タイマーは続けて使うと下限の待ち時間が付くので、メッセージで順番を譲る。
const turn = new MessageChannel(), turns = []
turn.port1.onmessage = () => turns.shift()()
const afterNextFrame = () => new Promise((resolve) => {
  turns.push(resolve)
  turn.port2.postMessage(null)
})

async function render(lane, { id, kind, task, color, signal }) {
  try {
    task.trapSpec = task.trapSpec ? trapSpec : null
    for (const view of [task, task.group?.deepest, task.group?.widest]) if (view) reviveView(view)
    const path = task.group?.path
    if (path) path.obtain = (compute) => references.obtain(path.id, signal, compute)
    // 色の表で描く場合は、画素ごとの配列へ分ける前の結果を受け取る。
    task.keepWords = !!color && !color.pixels
    if (color) task.encodeFrame = frameEncoder(lane, task, color)
    const answer = await lane.renderer.run(kind, task, signal)
    if (answer.blob) return void await report(id, async () => ({ result: { blob: await compactGpu(lane, task, answer.blob) } }))
    if (answer.rgba || color) {
      // 続くフレームを GPU へ渡してから塗り、その計算を待つ間に進める。
      await afterNextFrame()
      const blob = await encode(lane, task, answer, color)
      // report が結果とエラーを引き受けるので、色番号の圧縮完了を待たずに次の描画を始められる。
      void report(id, async () => {
        const frame = shouldTryIndexed(task, blob) ? await compactImage(lane.screen, blob, signal) : blob
        return { result: { blob: frame } }
      })
      return
    }
    const result = {}
    for (const name of channels) if (answer[name]) result[name] = answer[name]
    await report(id, async () => ({ result, transfer: [...new Set(Object.values(result).map(({ buffer }) => buffer))] }))
  } catch (error) {
    self.postMessage({ type: 'error', id, name: error.name, message: error.message })
  }
}

// 空いている描画器へ、届いた順にフレームを渡す。
async function advance() {
  await started
  while (jobs.length && running < (jobs[0].task.w * jobs[0].task.h > MAX_PARALLEL_PIXELS ? 1 : LANES)) {
    const lane = lanes.shift()
    running++
    render(lane, jobs.shift()).finally(() => {
      running--
      // 大きさの同じバッファーを持つ、使ったばかりの描画器を先に使う。
      lanes.unshift(lane)
      advance()
    })
    // 次のフレームの準備で Worker を占有する前に、届いた結果を返す。
    await afterNextFrame()
  }
}

self.onmessage = ({ data }) => {
  if (data.type === 'frame') {
    jobs.push({ ...data, signal: controller.signal })
    advance()
  }
  else if (data.type === 'path') references.receive(data)
  else if (data.type === 'coil') rememberCoil(data.coil)
  // 画像のトラップは大きいので、フレームごとに複製せず一度だけ受け取る。
  else if (data.type === 'trap') {
    trapSpec = data.trapSpec
    painter = null
  } else if (data.type === 'cancel') {
    controller.abort()
    controller = new AbortController()
  }
}
