import * as fxp from '../fxp.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { MandelbrotFloat } from '../mandelbrotFloat.mjs'

function assert(condition, message) {
  if (!condition) throw new Error(message)
}

function equal(expected, actual) {
  for (const key of ['values', 'smooth', 'signs', 'zreal', 'zimag', 'otData']) {
    const a = expected[key],
      b = actual[key]
    assert(a?.length === b?.length, `${key}: length`)
    if (a) for (let i = 0; i < a.length; i++) assert(Object.is(a[i], b[i]), `${key}[${i}]`)
  }
}

const worker = new Worker('../worker.js', { type: 'module' })
function send(message) {
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => (data.type === 'error' ? reject(new Error(data.message)) : resolve(data))
    worker.onerror = reject
    worker.postMessage(message)
  })
}

const jobToken = URL.createObjectURL(new Blob())
const base = {
  type: 'task',
  w: 7,
  h: 5,
  frameWidth: 28,
  frameHeight: 5,
  xOffset: 0,
  yOffset: 0,
  frameTopLeft: [fxp.fromNumber(-1.7), fxp.fromNumber(-0.8)],
  frameBottomRight: [fxp.fromNumber(0.4), fxp.fromNumber(0.7)],
  requiredPrecision: 40,
  maxIter: 40,
  smooth: true,
  supersampling: 0,
  jobToken,
}

try {
  const spec = {
    shape: 'bitmap',
    mode: 'closest',
    angle: 0.2,
    size: 1,
    bitmapWidth: 2,
    bitmapHeight: 1,
    bitmapData: new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 0]),
  }
  for (const [iteration, fractalType] of ['mandelbrot', 'custom', 'julia-custom', 'julia', 'custom'].entries()) {
    if (iteration === 2) Object.assign(spec, { angle: 1.1, size: 0.6, bitmapWidth: 1, bitmapHeight: 2 })
    const useTrap = iteration !== 3
    const tasks = Array.from({ length: 4 }, (_, i) => ({
      ...base,
      xOffset: i * 7,
      fractalType,
      useTrap,
      iterationFunction: 'z*z+c+0.1*zDelay(2)',
      juliaRe: -0.7,
      juliaIm: 0.2,
    }))
    const result = await send({ type: 'batch', tasks, trapSpec: iteration === 0 || iteration === 2 ? spec : undefined })
    assert(result.type === 'batch-answer' && result.answers.length === 4, 'Incorrect batch response')
    for (let i = 0; i < tasks.length; i++) {
      const Cls = fractalType.includes('custom') ? MandelbrotCustom : MandelbrotFloat
      const expected = await new Cls({ shouldStop: () => false }).process({
        ...tasks[i],
        trapSpec: useTrap ? spec : null,
      })
      equal(expected, result.answers[i])
      assert(!('trapSpec' in result.answers[i].task), 'Trap bitmap copied back with a tile')
    }
  }
  // 長いタスクが onmessage を塞いでも、取り消されたジョブが停止すること。
  // 共通設定を1回だけ送る形式でも、タイルごとに設定を送る形式と同じ結果を順番どおりに返す。
  for (const settings of [
    { fractalType: 'mandelbrot', useTrap: false },
    { fractalType: 'mandelbrot', useTrap: false, periodRotation: 0 },
    { fractalType: 'custom', useTrap: true, iterationFunction: 'z*z+c+0.1*zDelay(2)' },
  ]) {
    const common = { ...base, ...settings }
    const tiles = Array.from({ length: 4 }, (_, i) => ({ taskNumber: i, xOffset: i * 7, yOffset: 0, w: i === 3 ? 5 : 7, h: 5 }))
    const expected = await send({ type: 'batch', tasks: tiles.map((tile) => ({ ...common, ...tile })), trapSpec: spec })
    const packed = await send({ type: 'batch', shared: common, tasks: tiles, trapSpec: spec })
    assert(packed.answers.length === tiles.length, 'Incorrect shared batch response')
    for (let i = 0; i < tiles.length; i++) {
      assert(!packed.answers[i].task, 'Shared batch returned its task')
      equal(expected.answers[i], packed.answers[i])
      for (const key of ['rgba', 'orbitPeriods']) {
        const a = expected.answers[i][key], b = packed.answers[i][key]
        assert(a?.length === b?.length && (!a || a.every((value, k) => value === b[k])), `Shared batch ${key}`)
      }
    }
  }

  const stoppedToken = URL.createObjectURL(new Blob())
  URL.revokeObjectURL(stoppedToken)
  const stopped = await send({
    type: 'batch',
    tasks: [
      {
        ...base,
        w: 16,
        h: 16,
        frameWidth: 16,
        frameHeight: 16,
        // 放物型の境界点では周期短縮が働かず、停止確認の時間を超えて反復する。
        frameTopLeft: [fxp.fromNumber(0.25), fxp.fromNumber(0)],
        frameBottomRight: [fxp.fromNumber(0.25), fxp.fromNumber(0)],
        fractalType: 'mandelbrot',
        maxIter: 10000000,
        jobToken: stoppedToken,
        useTrap: false,
      },
    ],
  })
  assert(stopped.answers[0].values.includes(0), 'Revoked job continued to completion')
  // 10 万回を超える反復は別のモジュールで進める。反復数と内側の判定は、一反復ずつの計算と変わらない。
  const long = { ...base, xOffset: 14, fractalType: 'mandelbrot', useTrap: false, maxIter: 150000 }
  const [answer] = (await send({ type: 'batch', tasks: [long] })).answers, plain = await new MandelbrotFloat({ shouldStop: () => false }).process(long)
  assert(answer.values.includes(2) && answer.values.some((value) => value > 3), 'Long iteration view is flat')
  assert(answer.values.every((value, i) => value === plain.values[i]) && answer.signs.every((sign, i) => sign === plain.signs[i]), 'Long iteration values')
  const next = await send({ type: 'batch', tasks: [{ ...base, fractalType: 'mandelbrot', useTrap: false }] })
  equal(await new MandelbrotFloat({ shouldStop: () => false }).process(base), next.answers[0])
  document.querySelector('#result').textContent =
    'PASS: four-tile batches, bitmap reuse/update, history, Julia, trap OFF/ON, transfer channels, cancellation, next job'
  document.documentElement.dataset.result = 'passed'
} catch (error) {
  document.querySelector('#result').textContent = error.stack
  document.documentElement.dataset.result = 'failed'
  console.error(error)
} finally {
  worker.terminate()
  URL.revokeObjectURL(jobToken)
}
