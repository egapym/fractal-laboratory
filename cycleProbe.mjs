// どの画素の軌道も有限回で同じ周期にちょうど乗る式かどうかを、倍精度の軌道だけで下調べする。
// 大半の式はここで当てはまらないと分かるので、Worker は、残った式だけで重い確認（exactCycle.mjs）を読み込む。
import { compileIterationFunction, isAutonomousIteration } from './customFunctionParser.mjs'
import { TRAP_MODE } from './orbitTrap.mjs'
import { coordinateMask } from './sharedCalculations.mjs'

// 画面を縦横に分けて調べる点の数。等式が一部の枝だけで成り立つ式を見分けられるよう、広い範囲から選ぶ。
const GRID = 24
// 画面の大半が脱出する画角では、全面へ散らした最初の点だけで打ち切る。
const PROBES = 128
const TOLERANCE = 2 ** -32
let compiled, latest

// 軌道の先頭の 16 点のうちに、前の点と同じ点へ戻る区間を [始まり, 終わり] で返す。なければ null。
export function closedCycle(orbit, tolerance = 2 ** -40) {
  const gap = (n, k) => Math.hypot(orbit[n][0] - orbit[k][0], orbit[n][1] - orbit[k][1])
  for (let end = 1; end < Math.min(orbit.length, 16); end++)
    for (let start = 0; start < end; start++)
      // 直前の点どうしも近ければ、周期へ引き込まれる途中の軌道であり、ちょうど乗ったとは言えない。
      if (gap(end, start) < tolerance) return start > 0 && gap(end - 1, start - 1) < 2 ** -20 ? null : [start, end]
  return null
}

// 画面の中央の点を通る軌道の、倍精度の始点。虚部は上向きを正とする。
export function directView(task) {
  const mask = coordinateMask(task.fractalType === 'julia' || task.fractalType === 'julia-custom', task)
  const center = task.frameTopLeft.map((v, i) => (i ? -1 : 1) * (v.toNumber() + task.frameBottomRight[i].toNumber()) / 2)
  const size = [task.frameWidth, -task.frameHeight]
  return {
    mask, step: size.map((v, i) => task.frameBottomRight[i].subtract(task.frameTopLeft[i]).toNumber() / v),
    c: [mask & 1 ? task.juliaRe ?? 0 : center[0], mask & 2 ? task.juliaIm ?? 0 : center[1]],
    z: [mask & 4 ? center[0] : task.z0Real ?? task.z0?.[0] ?? 0, mask & 8 ? center[1] : task.z0Imag ?? task.z0?.[1] ?? 0],
  }
}

// 倍精度の軌道で、脱出しない点がすべて同じ番号で閉じるかを調べる。大半の式は、最初の数点で当てはまらないと分かる。
function findCycle(task, limit) {
  const { mask, step, c: middle, z: initial } = directView(task)
  if (compiled?.source !== task.iterationFunction) {
    compiled = { source: task.iterationFunction }
    // 解釈できない式の扱いは、それぞれの描画に任せる。
    try {
      compiled.next = compileIterationFunction(task.iterationFunction)
    } catch {}
  }
  if (!compiled.next) return null
  const { frameWidth: w, frameHeight: h } = task, last = GRID - 1, closed = []
  let cycle = null, growing = false, repelling = false
  for (let k = 0; k < GRID * GRID; k++) {
    if (k === PROBES && !cycle) return null
    // 画面の全体へ散らした順に調べる。c=0 のような孤立した特異点や座標軸には、画素の格子から半端にずらして重ならないようにする。
    const i = (k * 251 + 300) % (GRID * GRID)
    const x = ((i % GRID) * (w - 1)) / last + 0.381966, y = (Math.floor(i / GRID) * (h - 1)) / last + 0.236068
    const point = [middle[0] + (x - w / 2) * step[0], middle[1] + (y - h / 2) * step[1]]
    const c = middle.map((v, j) => (mask & (1 << j) ? v : point[j])), orbit = [initial.map((v, j) => (mask & (4 << j) ? point[j] : v))]
    const count = cycle ? cycle[1] : 15
    let [re, im] = orbit[0]
    while (orbit.length <= count && re * re + im * im <= limit * limit) {
      ;[re, im] = compiled.next(re, im, c[0], c[1], orbit.length - 1, { z: [] })
      if (!Number.isFinite(re + im)) break
      orbit.push([re, im])
    }
    // 途中で脱出した点や値の定まらない点からは、何も決められない。
    if (orbit.length <= count) continue
    const found = cycle ?? closedCycle(orbit, TOLERANCE)
    if (!found) return null
    const [start, end] = found, peak = Math.max(1, ...orbit.slice(0, end + 1).map((v) => Math.hypot(...v)))
    if (!(Math.hypot(orbit[end][0] - orbit[start][0], orbit[end][1] - orbit[start][1]) < TOLERANCE * Math.min(peak * peak, 4096))) return null
    // 一周期の後のずれが縮まない周期と、はっきり育つ周期。
    if (!repelling) {
      const shift = 1e-6 * peak
      let z = [orbit[start][0] + shift, orbit[start][1] + shift]
      for (let n = start; n < end; n++) z = compiled.next(...z, ...c, n, { z: [] })
      const growth = Math.hypot(z[0] - orbit[end][0], z[1] - orbit[end][1]) / (Math.SQRT2 * shift)
      growing ||= !(growth < 0.99)
      repelling = !(growth < 1.01)
    }
    cycle = found
    closed.push([x, y])
  }
  // どの点でも周期へ引き込まれるなら、丸め誤差は育たない。
  if (closed.length < 8 || !growing) return null
  return { limit, cycle, closed, whole: closed.length === GRID * GRID, repelling }
}

// 当てはまりそうな軌道の閉じ方を返す。タイルに分けた描画では、同じ画面を調べ直さない。
export function probeCycle(task) {
  const { iterationFunction, escapeRadius = 4, fractalType } = task
  if ((fractalType !== 'custom' && fractalType !== 'julia-custom') || !iterationFunction || !Number.isFinite(escapeRadius) || !isAutonomousIteration(iterationFunction)) return null
  // TIA は、脱出円より先の点も集計する。
  const limit = task.trapSpec?.mode === TRAP_MODE.TIA ? Math.max(escapeRadius, 1e10) : escapeRadius
  const key = JSON.stringify([iterationFunction, limit, fractalType, task.frameWidth, task.frameHeight, task.z0Components, task.juliaComponents,
    task.z0Real, task.z0Imag, task.z0, task.juliaRe, task.juliaIm, ...[...task.frameTopLeft, ...task.frameBottomRight].map((v) => `${v.bigInt}/${v.scale}`)])
  if (latest?.key !== key) latest = { key, found: findCycle(task, limit) }
  return latest.found
}
