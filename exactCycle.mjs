// どの画素の軌道も有限回で同じ周期にちょうど乗る式（z0=1 で 1 → c → 1 を繰り返す c/z^(c/z) など）を、描画の入口で見分ける。
// 周期が反発的なら、反復のたびに丸め誤差だけが育ち、脱出しないはずの画素が脱出する。軌道が閉じた後は、元の点をそのまま使えば誤差は育たない。
import { getBuddhabrotProjection } from './buddhabrotProjection.mjs'
import { closedCycle, CustomDeepZoom, needsCustomDeepZoom } from './customDeepZoom.mjs'
import { compileIterationFunction, isAutonomousIteration } from './customFunctionParser.mjs'
import { parseFormulaDeclarations } from './formulaForms.mjs'
import { fromJSON, fromNumber } from './fxp.mjs'
import { REPEATS } from './orbitPeriod.mjs'
import { TRAP_MODE } from './orbitTrap.mjs'
import { directView } from './rebasedPerturbation.mjs'

// 画面を縦横に分けて調べる点の数。等式が一部の枝だけで成り立つ式を見分けられるよう、広い範囲から選ぶ。
const GRID = 24
// 画面の大半が脱出する画角では、全面へ散らした最初の点だけで打ち切る。
const PROBES = 128
const TOLERANCE = 2 ** -32
let compiled, latest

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
  const deep = new CustomDeepZoom({ ...task, escapeRadius: limit, xOffset: 0, yOffset: 0, periodRotation: null, trapSpec: null, directOnly: true }, () => false)
  if (!deep.cycleCloses(cycle, closed.filter((_, k) => k % Math.ceil(closed.length / 12) === 0), true)) return null
  return { cycle, whole: closed.length === GRID * GRID, repelling }
}

// 軌道が閉じる番号を cycle: [始まり, 終わり] で、調べた点がすべて閉じたかどうかを whole で返す。タイルに分けた描画では、同じ画面を調べ直さない。
export function viewCycle(task) {
  const { iterationFunction, escapeRadius = 4, fractalType } = task
  if ((fractalType !== 'custom' && fractalType !== 'julia-custom') || !iterationFunction || !Number.isFinite(escapeRadius) || !isAutonomousIteration(iterationFunction)) return null
  // TIA は、脱出円より先の点も集計する。
  const limit = task.trapSpec?.mode === TRAP_MODE.TIA ? Math.max(escapeRadius, 1e10) : escapeRadius
  const key = JSON.stringify([iterationFunction, limit, fractalType, task.frameWidth, task.frameHeight, task.z0Components, task.juliaComponents,
    task.z0Real, task.z0Imag, task.z0, task.juliaRe, task.juliaIm, ...[...task.frameTopLeft, ...task.frameBottomRight].map((v) => `${v.bigInt}/${v.scale}`)])
  if (latest?.key !== key) latest = { key, found: findCycle(task, limit) }
  return latest.found
}

// 軌道が閉じる番号から先を、前の周期の点に置き換えた式。折り返しの差は、番号の前後で正確に 0 と 1 になる。
export function closedFormula(formula, [start, end]) {
  const { result } = parseFormulaDeclarations(formula) ?? { result: formula }
  const head = formula.slice(0, formula.lastIndexOf(result))
  const closed = `(0.5+0.5*(fold(n-${end - 1}+1)-fold(n-${end - 1})))`
  return `${head}(1-${closed})*(${result.trim()})+${closed}*zDelay(${end - start - 1})`
}

// 閉じた軌道の続きが結果を変えない描画では、反復をそこで終える。それ以外は元の設定をそのまま返す。
export function shortenCycle(task) {
  const { cycle } = viewCycle(task) ?? {}, { trapSpec: trap } = task
  if (!cycle) return task
  const [start, end] = cycle, period = end - start
  // 通常の配色は、軌道が閉じるまでに脱出しなければ内側と決まる。連続するフレームで共有する参照は、反復数をそろえる。
  let maxIter = task.group ? Infinity : end
  if (task.periodRotation != null) {
    // 周期は、軌道が閉じた後の数周の点だけで決まる。
    maxIter = end + (REPEATS + 1) * period
  } else if (trap) {
    // 平均は全反復の点で決まる。ほかの集計は一周期の点で決まり、最後に通る点の順番だけを元の反復数に合わせる。
    if (trap.mode === TRAP_MODE.TIA || trap.mode === TRAP_MODE.DISTANCE_AVERAGE) return task
    const enough = Math.ceil(Math.max(end, trap.startIter ?? 0, trap.captureStep ?? 0)) + period
    maxIter = enough + ((((task.maxIter - enough) % period) + period) % period)
  }
  return maxIter < task.maxIter ? { ...task, maxIter } : task
}

// 周期にちょうど乗る画面なら、誤差の育たない描画に置き換える。それ以外は元の設定をそのまま返す。
export function closeCycle(task, gpu = true) {
  const { cycle, whole } = viewCycle(task) ?? {}
  if (!cycle || task.maxIter <= cycle[1]) return task
  const closed = { formula: task.iterationFunction, cycle }
  task = shortenCycle(task)
  if (!task.trapSpec && task.periodRotation == null) return task
  // 全体が周期に乗る深い画角の周期表示は、式を置き換えなくても一色と決まる。
  if (whole && !task.trapSpec && needsCustomDeepZoom({ ...task, periodRotation: null }, gpu)) return task
  const iterationFunction = closedFormula(task.iterationFunction, cycle)
  try {
    compileIterationFunction(iterationFunction)
  } catch {
    // 長さの上限を越える式は、置き換えられない。
    return task
  }
  return { ...task, iterationFunction, closed }
}

// Buddhabrot の標本を取る範囲で同じことを調べる。閉じた軌道が丸めだけで脱出すると、存在しない像が密度に入る。
// 置き換える前の式と、閉じる番号は closed に残す。
export function closeSamples(params) {
  const { iterationFunction, fixedView, fixedSampling, samplingCenter, samplingRadius, width, height, maxIter } = params
  if (params.closed || !iterationFunction || !(width > 0 && height > 0)) return params
  const sampling = fixedSampling ?? (samplingCenter ? null : fixedView), read = (v) => (sampling ? fromJSON(v) : fromNumber(v))
  const { x = 0, y = 0 } = samplingCenter ?? params.center ?? {}
  const zoom = read(sampling?.zoom ?? params.samplingZoom ?? params.zoom ?? 1), scale = Math.max(128, 2 * zoom.scale) + 64
  const size = zoom.withScale(scale).bigInt
  if (size <= 0n) return params
  const middle = (sampling?.center ?? [x, y]).map((v) => read(v).withScale(scale))
  const radius = samplingRadius > 0 ? fromNumber(samplingRadius).withScale(scale).bigInt : 0n, half = radius || (2n << BigInt(2 * scale)) / size
  const tall = radius || (half * BigInt(Math.round((params.samplingAspect ?? height / width) * 2 ** 30))) >> 30n
  const corner = (sign) => middle.map((v, i) => v.add({ bigInt: sign * (i ? tall : half), scale }))
  const requiredPrecision = Math.max(0, scale - half.toString(2).length) + 16
  const { cycle, repelling } = viewCycle({
    ...params, w: width, h: height, frameWidth: width, frameHeight: height, xOffset: 0, yOffset: 0, smooth: false, supersampling: 0,
    requiredPrecision, precision: requiredPrecision + 48, frameTopLeft: corner(-1n), frameBottomRight: corner(1n),
  }) ?? {}
  // z のように動かないだけの式では、丸めが育たない。
  if (!repelling || maxIter <= cycle[1]) return params
  const formula = closedFormula(iterationFunction, cycle), shape = (text) => JSON.stringify(getBuddhabrotProjection(text, params.fractalType))
  try {
    compileIterationFunction(formula)
    // 軌道の座標から画面への写し方が変わる式は、置き換えない。
    if (shape(formula) !== shape(iterationFunction)) return params
  } catch {
    return params
  }
  return { ...params, iterationFunction: formula, closed: { formula: iterationFunction, cycle } }
}
