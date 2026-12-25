// アニメーションのフレームを、メインスレッドから独立した GPU デバイスで計算し、配色して PNG にする。
import { AnimationFrameRenderer } from './animationFrameRenderer.mjs'
import * as fxp from './fxp.mjs'
import { renderColorTable } from './palette.js'

const channels = ['values', 'smooth', 'signs', 'zreal', 'zimag', 'otData', 'rgba']
const controller = new AbortController()
let trapSpec = null
let renderer = null
let screen = null
let queue = Promise.resolve()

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

function createScreen(width, height) {
  const layer = () => {
    const canvas = new OffscreenCanvas(width, height)
    const context = canvas.getContext('2d')
    return { canvas, context, image: context.createImageData(width, height) }
  }
  return { width, height, base: layer(), overlay: layer(), output: layer() }
}

// 画面の Offscreen と同じ順に重ね、PNG にする。GPU で配色まで済んだ結果はそのまま使う。
function encode({ w, h }, { values, smooth, rgba }, color) {
  if (screen?.width !== w || screen.height !== h) screen = createScreen(w, h)
  const { base, overlay, output } = screen
  const blend = !rgba && color.smooth
  if (rgba) base.image.data.set(rgba)
  else renderColorTable(base.image.data, overlay.image.data, values, smooth ?? new Uint8Array(w * h), null, color.table, blend)
  base.context.putImageData(base.image, 0, 0)
  output.context.drawImage(base.canvas, 0, 0)
  if (blend) {
    overlay.context.putImageData(overlay.image, 0, 0)
    output.context.drawImage(overlay.canvas, 0, 0)
  }
  return output.canvas.convertToBlob({ type: 'image/png' })
}

async function render({ id, kind, task, color }) {
  try {
    await started
    task.trapSpec = task.trapSpec ? trapSpec : null
    for (const view of [task, task.group?.deepest, task.group?.widest]) if (view) reviveView(view)
    const answer = await renderer.run(kind, task, controller.signal)
    if (answer.rgba || color) {
      self.postMessage({ type: 'result', id, result: { blob: await encode(task, answer, color) } })
      return
    }
    const result = {}
    for (const name of channels) if (answer[name]) result[name] = answer[name]
    self.postMessage({ type: 'result', id, result }, [...new Set(Object.values(result).map(({ buffer }) => buffer))])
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
