// どの画素の軌道も有限回で同じ周期にちょうど乗る式（z0=1 で 1 → c → 1 を繰り返す c/z^(c/z) など）を、描画の入口で見分ける。
// 周期が反発的なら、反復のたびに丸め誤差だけが育ち、脱出しないはずの画素が脱出する。軌道が閉じた後は、元の点をそのまま使えば誤差は育たない。
import { getBuddhabrotProjection } from './buddhabrotProjection.mjs'
import { CustomDeepZoom, needsCustomDeepZoom } from './customDeepZoom.mjs'
import { compileIterationFunction } from './customFunctionParser.mjs'
import { probeCycle } from './cycleProbe.mjs'
import { parseFormulaDeclarations } from './formulaForms.mjs'
import { fromJSON, fromNumber } from './fxp.mjs'
import { REPEATS } from './orbitPeriod.mjs'
import { TRAP_MODE } from './orbitTrap.mjs'

let latest

// 下調べで残った式を、誤差の範囲付きの計算で確かめる。
function confirm(task, { limit, cycle, closed, whole, repelling }) {
  const deep = new CustomDeepZoom({ ...task, escapeRadius: limit, xOffset: 0, yOffset: 0, periodRotation: null, trapSpec: null, directOnly: true }, () => false)
  if (!deep.cycleCloses(cycle, closed.filter((_, k) => k % Math.ceil(closed.length / 12) === 0), true)) return null
  return { cycle, whole, repelling }
}

// 軌道が閉じる番号を cycle: [始まり, 終わり] で、調べた点がすべて閉じたかどうかを whole で返す。タイルに分けた描画では、同じ画面を調べ直さない。
export function viewCycle(task) {
  const probe = probeCycle(task)
  if (!probe) return null
  if (latest?.probe !== probe) latest = { probe, found: confirm(task, probe) }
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
