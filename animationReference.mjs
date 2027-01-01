// アニメーションの中心が動かない区間で、最も深い画角の参照軌道を一つの Worker だけで計算し、残りの Worker へ直接渡す。
import { FixedOrbit, FollowedOrbit } from './deepReference.mjs'
import * as fxp from './fxp.mjs'

const COPIED = ['fixedC', 'period', 'junction', 'cycle', 'offset', 'precision', 'nearness', 'error', 'turn', 'tests', 'testParts']

/** 参照を Worker の間で渡せる形にする。画角に合わせて作った隙間の写像などを含む参照は、渡せないので null を返す。 */
export function packReference(reference) {
  const { orbit, c, result } = reference ?? {}
  if (!orbit || orbit.gaps || orbit.rough) return null
  const copied = Object.fromEntries(COPIED.map((key) => [key, orbit[key]])), points = Float64Array.from(orbit.flat())
  const fixed = orbit.fixed instanceof FollowedOrbit ? orbit.fixed.copy(orbit.length) : orbit.fixed
  if (!(fixed instanceof FixedOrbit)) return { c, result, copied, points, fixed: fixed && [...fixed] }
  const { start, precision, parts, scales, stored, last, scale } = fixed
  // 始点との差は、どの Worker も表を作るときに使うので、先に求めて渡す。
  const gaps = new Float64Array(4 * fixed.length)
  for (let n = 0; n < fixed.length; n++) gaps.set(fixed.gap(n).flat(), 4 * n)
  return { c, result, copied, points, orbit: { start, precision, parts, scales: Int32Array.from(scales), stored, last, scale, gaps } }
}

export function unpackReference({ c, result, copied, points, fixed, orbit: values }) {
  const orbit = Array.from({ length: points.length / 2 }, (_, n) => [points[2 * n], points[2 * n + 1]])
  for (const key of COPIED) if (copied[key] !== undefined) orbit[key] = copied[key]
  orbit.fixed = values
    ? Object.assign(new FixedOrbit(values.start, values.precision), values, { scales: Array.from(values.scales), gaps: Array.from(values.gaps) })
    : fixed
  // 自動で作る写像の表は、画角ごとに要るときだけ作る。
  return { c, result, orbit, bla: null }
}

/** 画面の表示で求めてあった参照を、確かめる条件と一緒に渡せる形にする。 */
export function packKept(entry) {
  const packed = entry && packReference({ c: null, orbit: entry.orbit, result: entry.result })
  return packed ? { key: entry.key, pixel: entry.pixel, precision: entry.precision, packed } : null
}

function revive(view) {
  for (const key of ['frameTopLeft', 'frameBottomRight']) view[key] = view[key].map(fxp.fromJSON)
  return view
}

/** Worker の中で、区間ごとの参照を一つだけ待つ。ask は、計算する Worker を決めるよう呼び出し元へ頼む。 */
export class ReferenceExchange {
  constructor(ask) {
    this.ask = ask
    this.id = null
  }

  enter(id) {
    if (this.id === id) return
    this.id = id
    this.asked = false
    this.found = null
    this.role = new Promise((resolve) => { this.assign = resolve })
  }

  // 役割が決まった。ports があれば自分が計算して配り、port があれば受け取る。どちらもなければ、参照は共有できない。
  receive({ id, view, kept, ports, port }) {
    this.enter(id)
    if (ports) this.assign({ view: revive(view), kept, ports })
    else this.assign({ arrived: port && new Promise((resolve) => {
      port.onmessage = ({ data }) => {
        port.close()
        resolve(data)
      }
    }) })
  }

  /**
   * 参照を返す。compute は計算を任されたときだけ、最も深い画角と、画面の表示で求めてあった参照を受け取って呼ばれる。
   * 渡せない参照なら undefined を返すので、フレームごとの計算に任せる。
   */
  obtain(id, signal, compute) {
    this.enter(id)
    if (!this.asked) {
      this.asked = true
      this.ask(id)
    }
    const { role } = this
    this.found ??= role.then(async ({ view, kept, ports, arrived }) => {
      if (!ports) {
        const packed = await arrived
        return packed ? unpackReference(packed) : undefined
      }
      let packed = null
      try {
        const reference = await compute(view, kept && { ...kept, orbit: unpackReference(kept.packed).orbit, result: kept.packed.result })
        packed = packReference(reference)
        return packed ? reference : undefined
      } finally {
        for (const port of ports) {
          port.postMessage(packed)
          port.close()
        }
      }
    })
    // 計算する Worker が止まっても、待っているフレームは中断できる。
    return Promise.race([this.found, new Promise((_, reject) => {
      if (signal.aborted) reject(signal.reason)
      signal.addEventListener('abort', () => reject(signal.reason), { once: true })
    })])
  }
}
