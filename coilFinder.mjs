// 深い画角の参照に使う短い軌道（coiledOrbit.mjs）を、画面を止めないように Worker で求める。
import { coilFor, coilRequest, LEAST_BITS, rememberCoil } from './coiledOrbit.mjs'
import { CustomDeepZoom } from './customDeepZoom.mjs'
import { createWorkerFrom, mandelbrotWorkerScript } from './workerLoader.mjs'

// 求められなかった画角を覚えておく数。描き直すたびに探し直さない。
const MAX_MISSED = 8
const missed = []

// 中断されたら Worker ごと終える。
function ask(worker, request, stopped) {
  return new Promise((resolve, reject) => {
    const timer = setInterval(() => stopped() && finish(resolve, null), 100)
    const finish = (settle, value) => {
      clearInterval(timer)
      worker.terminate()
      settle(value)
    }
    worker.onmessage = ({ data }) => (data.error ? finish(reject, new Error(data.error)) : finish(resolve, data))
    worker.onerror = worker.onmessageerror = (event) =>
      finish(reject, new Error(event.message ?? 'Worker response could not be read'))
    worker.postMessage({ type: 'coil', request })
  })
}

/** 画面のそばに周期軌道を長く回る核があれば、描画の前に求めて覚える。中断したら null を、ほかは task を返す。 */
export async function prepareCoil(task, stopped) {
  if (!task.coiled || !(task.requiredPrecision > LEAST_BITS) || task.sharedReference) return task
  const deep = new CustomDeepZoom({ ...task, traceLater: {} }, stopped, true, undefined, true)
  if (stopped()) return null
  const request = coilFor(deep) ? null : coilRequest(deep)
  if (!request) return task
  const same = (other) =>
    other.formula === request.formula &&
    other.bits === request.bits &&
    [0, 1].every((i) => other.center[i] === request.center[i] && other.start[i] === request.start[i])
  if (missed.some(same)) return task
  try {
    const answer = await ask(await createWorkerFrom(mandelbrotWorkerScript), request, stopped)
    if (!answer || stopped()) return null
    if (answer.coil) rememberCoil(answer.coil)
    // 求めた核が画面から遠くて使えないときも、同じ画角では探し直さない。
    if (!coilFor(deep)) missed.unshift(request)
  } catch (error) {
    // 参照を一反復ずつ計算する従来の方法で描く。
    console.warn('Finding the nucleus failed:', error)
    missed.unshift(request)
  }
  missed.length = Math.min(missed.length, MAX_MISSED)
  return task
}
