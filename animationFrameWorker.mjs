// アニメーションのフレームを、メインスレッドから独立した GPU デバイスで計算し、配色して可逆圧縮の画像にする。
import { usesWebpFrames } from './animation.mjs'
import { AnimationFrameRenderer } from './animationFrameRenderer.mjs'
import * as fxp from './fxp.mjs'
import { paintColors } from './palette.js'
import { encodeWebp } from './webpEncoder.mjs'

const channels = ['values', 'smooth', 'signs', 'zreal', 'zimag', 'otData', 'rgba']
const controller = new AbortController()
let trapSpec = null
let renderer = null
let screen = null
let queue = Promise.resolve()
let encoding = Promise.resolve()

async function start() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
  const device = await adapter?.requestDevice()
  if (!device) throw new Error('WebGPU is unavailable in workers')
  const source = { available: true, devicePromise: Promise.resolve(device) }
  renderer = new AnimationFrameRenderer({ direct: source, perturbation: source, orbit: source })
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

// 配色した画素を可逆圧縮の画像にする。GPU で配色まで済んだ結果はそのまま使う。
async function encode({ w, h }, answer, color) {
  if (screen?.width !== w || screen.height !== h) screen = { width: w, height: h, image: new ImageData(w, h) }
  const { image } = screen
  if (answer.rgba) image.data.set(answer.rgba)
  else paintColors(new Int32Array(image.data.buffer), answer, color)
  const webp = usesWebpFrames(w, h) ? encodeWebp(image.data, w, h) : null
  if (webp) return webp
  screen.canvas ??= new OffscreenCanvas(w, h)
  // GPU に置くと、書き込みと読み出しのたびに転送が要る。
  screen.canvas.getContext('2d', { willReadFrequently: true }).putImageData(image, 0, 0)
  return screen.canvas.convertToBlob({ type: 'image/png' })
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

async function render({ id, kind, task, color }) {
  try {
    await started
    task.trapSpec = task.trapSpec ? trapSpec : null
    for (const view of [task, task.group?.deepest, task.group?.widest, task.group?.path?.deepest]) if (view) reviveView(view)
    // 色の表で描く場合は、画素ごとの配列へ分ける前の結果を受け取る。
    task.keepWords = !!color
    const answer = await renderer.run(kind, task, controller.signal)
    if (answer.rgba || color) {
      encoding = encoding.then(afterNextFrame).then(() => report(id, async () => ({ result: { blob: await encode(task, answer, color) } })))
      return
    }
    const result = {}
    for (const name of channels) if (answer[name]) result[name] = answer[name]
    await report(id, async () => ({ result, transfer: [...new Set(Object.values(result).map(({ buffer }) => buffer))] }))
  } catch (error) {
    self.postMessage({ type: 'error', id, name: error.name, message: error.message })
  }
}

self.onmessage = ({ data }) => {
  if (data.type === 'frame') queue = queue.then(() => render(data))
  // 画像のトラップは大きいので、フレームごとに複製せず一度だけ受け取る。
  else if (data.type === 'trap') trapSpec = data.trapSpec
  else if (data.type === 'cancel') controller.abort()
}
