/**
 * @author Bert Baron
 * @modified 2026-01-30
 */

import { functionCache } from './customFunctionParser.mjs'
import { probeCycle } from './cycleProbe.mjs'
import { MAX_ITERATIONS, needsDeepZoom } from './deepZoomRules.mjs'
import * as fxp from './fxp.mjs'
import { MandelbrotCustom } from './mandelbrotCustom.mjs'
import { MandelbrotFloat } from './mandelbrotFloat.mjs'
import { MandelbrotPerturbation } from './mandelbrotPerturbation.mjs'
import { MandelbrotPerturbationExtFloat } from './mandelbrotPerturbationExtFloat.mjs'
import { WorkerContext } from './workerContext.mjs'

const ctx = new WorkerContext()

async function initMandelbrotFloat() {
  // 不要なイベントループ待ちを避けるため、そのまま初期化する
  return new MandelbrotFloat(ctx)
}

async function initMandelbrotPerturbation() {
  return new MandelbrotPerturbation(ctx)
}

async function initMandelbrotPerturbationExtFloat() {
  return new MandelbrotPerturbationExtFloat(ctx)
}

async function initMandelbrotCustom() {
  return new MandelbrotCustom(ctx)
}

const mandelbrotFloat = initMandelbrotFloat()
const mandelbrotPerturbation = initMandelbrotPerturbation()
const mandelbrotPerturbationExtFloat = initMandelbrotPerturbationExtFloat()
const mandelbrotCustom = initMandelbrotCustom()

self.onmessage = handleInOrder

let previousFractalType = null
let trapSpec = null

// 使う画面だけがモジュールを読み込むので、待つ間に届いた描画が追い越さないよう、届いた順に進める。
let turn = Promise.resolve()
async function handleInOrder(msg) {
  const before = turn
  let finish
  turn = new Promise((resolve) => { finish = resolve })
  await before
  try {
    await handleMessage(msg)
  } finally {
    finish()
  }
}

async function handleMessage(msg) {
  if (msg.data.type === 'batch') {
    if (msg.data.trapSpec) trapSpec = msg.data.trapSpec
    const answers = []
    const { shared } = msg.data
    for (const tile of msg.data.tasks) {
      const task = shared ? { ...shared, ...tile } : tile
      task.trapSpec = task.useTrap ? trapSpec : null
      answers.push(await processTask(parseMessage({ data: task })))
    }
    sendResult({ type: 'batch-answer', answers }, answers, !shared)
    return
  }
  if (msg.data.type === 'pixels') {
    await finishLong(parseMessage(msg))
    return
  }
  if (msg.data.type === 'passage') {
    const { answerPassage } = await import('./passageCrew.mjs')
    answerPassage(msg.data)
    return
  }
  if (msg.data.type === 'coil') {
    await findCoiled(msg.data)
    return
  }
  if (msg.data.type === 'nucleus') {
    await findNucleus(msg.data)
    return
  }
  const message = parseMessage(msg)

  if (message.type === 'task') {
    sendResult(await processTask(message))
  }
}

async function processTask(message) {
  // 大半の画面は、軽い下調べだけで当てはまらないと分かる。
  if (!probeCycle(message)) return processClosed(message)
  const { closeCycle } = await import('./exactCycle.mjs')
  const closed = closeCycle(message, false)
  if (closed === message) return processClosed(message)
  const result = await processClosed(closed)
  if (result) result.task = message
  return result
}

async function processClosed(message) {
  // フラクタル種類が変わったら関数キャッシュを消す
  if (message.fractalType !== previousFractalType) {
    functionCache.clear()
    previousFractalType = message.fractalType
  }

  // 長い反復は、標準の式も共通の計算でまとめて進める。
  if (message.maxIter > MAX_ITERATIONS) {
    const result = await renderLong(message)
    if (result) return result
  }

  // カスタム系は専用実装を使う
  // 高精度の Julia とトラップも共通の固定小数点評価器を使う。
  const implPromise =
    message.fractalType === 'custom' || message.fractalType === 'julia-custom' || needsDeepZoom(message)
      ? mandelbrotCustom
      : message.fractalType === 'julia' || message.periodRotation != null
        ? mandelbrotFloat
        : message.requiredPrecision > 1020
          ? mandelbrotPerturbationExtFloat
          : message.requiredPrecision > 58
            ? mandelbrotPerturbation
            : mandelbrotFloat

  const impl = await implPromise

  ctx.initTask(message.jobToken)
  ctx.resetStats()
  return await impl.process(message)
}

// 参照を閉じられない画角では null を返し、一反復ずつの計算に任せる。使う画面だけがモジュールを読み込む。
async function renderLong(message) {
  const { asLongTask, canRenderLong, longSampler } = await import('./rebasedCpu.mjs')
  if (!canRenderLong(message)) return null
  ctx.initTask(message.jobToken)
  ctx.resetStats()
  const task = asLongTask(message)
  const longSample = longSampler(task, () => ctx.shouldStop(message.jobToken))
  if (!longSample) return null
  const result = await (await mandelbrotCustom).process({ ...task, longSample })
  result.task = message
  return result
}

// 決まるまでの長い軌道が残った画素だけを受け取り、結果を同じ順に返す。
async function finishLong({ task, pixels, patience, orbits, options }) {
  try {
    const { finishPixels } = await import('./rebasedCpu.mjs')
    ctx.initTask(task.jobToken)
    const answer = finishPixels(task, pixels, () => ctx.shouldStop(task.jobToken), ctx, patience, orbits, options)
    postMessage({ type: 'pixels-answer', ...answer })
  } catch (error) {
    postMessage({ type: 'pixels-answer', error: String(error?.message ?? error) })
  }
}

// 深い画角の中心のそばにある核を求め、描画に使う短い軌道を返す。
async function findCoiled({ request }) {
  try {
    const [{ searchCoil }, { runTogether }] = await Promise.all([import('./coiledOrbit.mjs'), import('./passageCrew.mjs')])
    postMessage({ type: 'coil-answer', coil: await runTogether((width) => searchCoil(request, width)) })
  } catch (error) {
    postMessage({ type: 'coil-answer', error: String(error?.message ?? error) })
  }
}

// 小さな相似形を一つ探し、その全体が見える画角を返す。使う操作だけがモジュールを読み込む。
async function findNucleus({ request }) {
  try {
    const { UnsupportedFormula, findNearestNucleus, logOf, nucleusView, predictPeriods, searchRandomly, shrinkage } = await import('./nucleusSearch.mjs')
    const { nearby, predicts, view, coil, ...options } = request, startOf = ({ z0 }) => [0, 1].map((i) => z0?.[i] ?? 0)
    // 画面の虚部は下が正なので、式の座標へ直す。
    const from = view && {
      ...options, center: [view.center[0].bigInt, -view.center[1].bigInt], bits: view.center[0].scale,
      depth: logOf(view.zoom.bigInt, view.zoom.scale),
    }
    try {
      let answer = null
      if (predicts) answer = predictPeriods(options)
      else if (nearby) {
        // 周期軌道を長く回る核が見えていれば、画面のまわりの核を一つずつ調べずに決まる。
        const [{ searchShown }, { runTogether }] = await Promise.all([import('./coiledOrbit.mjs'), import('./passageCrew.mjs')])
        const shown = await runTogether((width) => searchShown({ ...from, view: from.depth, depth: from.depth + shrinkage(options.aspect), start: startOf(options), known: coil }, width, findNearestNucleus))
        const nucleus = shown ?? findNearestNucleus(from)
        if (nucleus) answer = { ...nucleusView(nucleus, options.aspect), nucleus }
      } else {
        const { runTogether } = await import('./passageCrew.mjs')
        answer = await runTogether((width) => searchRandomly(from, width))
      }
      if (answer?.nucleus) {
        // 深い核の参照は、求めた核からすぐに作れる。描画で同じ計算を繰り返さないように、一緒に渡す。
        // 相似形の中の核は、元の核の軌道から参照を作る。
        const { coilOf } = await import('./coiledOrbit.mjs'), { coil: whole, ...nucleus } = answer.nucleus, { c, bits } = nucleus
        answer.coil = whole ?? coilOf({ formula: options.formula, start: startOf(options), c, bits })
        answer.nucleus = nucleus
      }
      postMessage({ type: 'nucleus-answer', answer })
    } catch (error) {
      if (!(error instanceof UnsupportedFormula)) throw error
      postMessage({ type: 'nucleus-answer', unsupported: true })
    }
  } catch (error) {
    postMessage({ type: 'nucleus-answer', error: String(error?.message ?? error) })
  }
}

const RESULT_ARRAYS = ['values', 'smooth', 'signs', 'zreal', 'zimag', 'otData', 'rgba', 'orbitPeriods']

// 小さなバッファを1つずつ転送すると受信側の復元が重いため、バッチの結果を1つのバッファへまとめる。
function packAnswers(answers) {
  const align = (bytes) => (bytes + 7) & ~7
  let size = 0
  for (const answer of answers) {
    for (const name of RESULT_ARRAYS) if (answer[name]) size += align(answer[name].byteLength)
  }
  const buffer = new ArrayBuffer(size)
  let offset = 0
  for (const answer of answers) {
    for (const name of RESULT_ARRAYS) {
      const source = answer[name]
      if (!source) continue
      const packed = new source.constructor(buffer, offset, source.length)
      packed.set(source)
      answer[name] = packed
      offset += align(source.byteLength)
    }
  }
  return buffer
}

// 共通設定をまとめて受け取ったバッチでは、送信側が保持しているタスクを返さない。
function sendResult(result, answers = [result], includeTask = true) {
  // TypedArray のバッファを転送してコピーを避ける
  try {
    const transfers = []
    for (const answer of answers) {
      // 大きなトラップやビットマップの設定は Worker に保持し、タイルごとにメインスレッドに複製して返すのを避ける。
      delete answer.task.trapSpec
      delete answer.task.periodGpuRgba
      delete answer.task.periodGpuLabels
      delete answer.task.tiaGpuUncertain
      if (!includeTask) delete answer.task
      if (includeTask) {
        for (const name of RESULT_ARRAYS) if (answer[name]?.buffer) transfers.push(answer[name].buffer)
      }
    }
    if (!includeTask) transfers.push(packAnswers(answers))
    if (transfers.length > 0) postMessage(result, transfers)
    else postMessage(result)
  } catch (_e) {
    // 転送に失敗したら通常の postMessage に戻す
    postMessage(result)
  }
}

function parseMessage(msg) {
  const task = msg.data.type === 'task' ? msg.data : msg.data.type === 'pixels' ? msg.data.task : null
  if (task) {
    task.frameTopLeft = task.frameTopLeft.map(fxp.fromJSON)
    task.frameBottomRight = task.frameBottomRight.map(fxp.fromJSON)
  }
  return msg.data
}
