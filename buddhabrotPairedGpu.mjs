/** Fractal Laboratory プロジェクトの一部。ライセンスは GPL-3.0。 */
// 単精度の座標では画素を区別できない倍率の Buddhabrot を、単精度 2 個の組（約 48 bit）で描く WGSL の部品。
// 標本列、色、加算、空いたレーンに次の標本を渡す仕組みは、単精度の描画と共用する。
import { fixedFormula } from './customFixedFormula.mjs'
import { getIterationHistoryRequirements, getParsedIteration } from './customFunctionParser.mjs'
import { deltaProgram, kernelProgram, makeDelta } from './customPerturbation.mjs'
import { fromJSON } from './fxp.mjs'
import { historyStride, planHistory } from './rebasedHistory.mjs'
import { canPair, historyLength, pairedFloatFunctions, pairedHistory, pairedStep, splitPair, widePairedStep, widePairFunctions } from './pairedFloatWgsl.mjs'
import { coordinateMask } from './sharedCalculations.mjs'

// 画素の間隔に対して、座標の丸めを十分に小さく保てる精度。通常描画の組の精度の経路と同じ。
export const MAX_PAIRED_BITS = 46
// 標本域が倍率によらない円盤のとき、軽い式はこの精度から組で描く。同じ標本の点がまばらに見える倍率で
// 演算が替わると、丸めに敏感な軌道の点だけが動く。点が密で違いの見えない倍率のうちに替えておく。
const MIN_DISK_BITS = 22
const MAX_HISTORY = 64
// 画角に必要な精度に加える余裕。通常描画の requiredPrecision と同じ。
const PRECISION_MARGIN = 5

// 標準の 'z^2 + c' を省略した呼び出しも同じ式として扱う。
export const formulaOf = (params) => params.iterationFunction || 'z^2 + c'
// 倍率は数値か、固定小数点を直列化した値で受け取る。倍精度の上限を越える倍率も扱う。
function magnitude(zoom) {
  if (typeof zoom === 'number') return Math.log2(zoom)
  const digits = BigInt(zoom.bigInt), drop = Math.max(0, digits.toString(2).length - 60)
  return Math.log2(Number(digits >> BigInt(drop))) + drop - zoom.scale
}
export const viewBits = (zoom, width) => Math.ceil(Math.max(0, magnitude(zoom) + Math.log2(width))) + PRECISION_MARGIN
/** 標本域の広さを、画面と同じ幅の画角とみなしたときに必要な精度。 */
export const samplingBits = ({ fixedView, fixedSampling, samplingCenter, samplingZoom, zoom }, width) =>
  viewBits((fixedSampling ?? (samplingCenter ? null : fixedView))?.zoom ?? samplingZoom ?? zoom ?? 1, width)

// f32 の範囲を越えるか、桁を失う途中の値が現れない演算。組でも速い。
const PLAIN_KINDS = new Set(['const', 'index', '+', '-', '*', 'abs', 'max', 'test', 'choose', 'merge', 'fract', 'at', 'delay'])
const isPlain = ({ ops }) => ops.every(({ kind }) => PLAIN_KINDS.has(kind))

// ゼータ関数の級数は、虚部が大きい点ほど多くの項が要る。脱出円と標本域の中の点で、項数を倍にしても
// 値が変わらない項数を選ぶ。脱出判定のない収束式は、軌道がどこまで離れるかを決められない。
const MAX_SERIES_TERMS = 96
const SERIES_CHECKS = 192
const seriesPrograms = new Map()
function seriesProgram(formula, radius, [x, y, reach]) {
  const key = JSON.stringify([formula, radius, x, y, reach])
  if (seriesPrograms.has(key)) return seriesPrograms.get(key)
  const points = Array.from({ length: SERIES_CHECKS }, (_, k) => {
    // 縁に近い点ほど級数の条件が厳しいので、半分は円周に置く。
    const spot = (size, turn, part) => [size * Math.cos(turn), size * Math.sin(turn)].map((v) => v * (k & 1 ? 1 : Math.sqrt(part % 1)))
    const [u, v] = spot(reach, k * 1.7, k * 0.7548776662)
    return { z: spot(radius, k * 2.399963, k * 0.6180339887), c: [x + u, y + v] }
  })
  const values = (program) => {
    const delta = makeDelta(program)
    return points.map(({ z, c }) => { delta(z, c, [0, 0], [0, 0], 1, []); return [...delta.value()] })
  }
  let found = null
  for (let program = canPair(formula); program && program.terms <= MAX_SERIES_TERMS;) {
    const next = deltaProgram(formula, 2 * program.terms)
    if (!next) break
    const finer = values(next)
    if (values(program).every(([re, im], k) => {
      const [x1, y1] = finer[k], size = Math.hypot(x1, y1)
      return !(size < 1e6) || Math.hypot(re - x1, im - y1) < 1e-11 * (1 + size)
    })) {
      found = program
      break
    }
    program = next
  }
  if (seriesPrograms.size >= 16) seriesPrograms.delete(seriesPrograms.keys().next().value)
  seriesPrograms.set(key, found)
  return found
}

function samplingRegion(params) {
  const { fixedView, fixedSampling, samplingCenter, samplingRadius, center } = params
  const view = fixedSampling ?? (samplingCenter ? null : fixedView)
  const [x, y] = view ? view.center.map((v) => fromJSON(v).toNumber()) : [(samplingCenter ?? center)?.x ?? 0, (samplingCenter ?? center)?.y ?? 0]
  const half = 2 / (view ? fromJSON(view.zoom).toNumber() : params.samplingZoom ?? params.zoom ?? 1)
  return [x, -y, samplingRadius > 0 ? samplingRadius : half * Math.hypot(1, params.samplingAspect ?? 1)]
}

const historyPlans = new WeakMap()
/** 反復番号だけで決まる添字の履歴の、標本ごとに残す点の計画。残す点が多すぎる場合は null を返す。 */
export function pairedHistoryPlan(program, params) {
  const last = historyPlans.get(program)
  if (last?.maxIter === params.maxIter) return last.plan
  const plan = planHistory(program, params.maxIter, fixedFormula(formulaOf(params), 128).historyIndex)
  historyPlans.set(program, { maxIter: params.maxIter, plan })
  return plan
}

/** 組の精度で描く画角と式なら演算列を返す。単精度で描く画角と、組で描けない場合は null を返す。 */
export function pairedBuddhabrotProgram(params, width = params.width) {
  const early = !params.fixedView && !params.fixedSampling
  // 単精度のシェーダーがスレッド別に確保できる長さを越える履歴も、残す点を絞ればこちらで描ける。
  const longHistory = early && !getIterationHistoryRequirements(params.iterationFunction, params.maxIter).supportedOnGpu
  if (early && !longHistory && !(params.samplingRadius > 0 && viewBits(params.zoom, width) >= MIN_DISK_BITS)) return null
  // c が標本ごとに違えば、標本域が広い限り、画角がさらに深くても軌道の点が画面の幅より細かく集まることはない。
  const julia = params.fractalType === 'julia' || params.fractalType === 'julia-custom'
  const gathers = (coordinateMask(julia, params) & 3) === 3
  if (samplingBits(params, width) > MAX_PAIRED_BITS) return null
  if (params.fixedView && gathers && viewBits(params.fixedView.zoom, width) > MAX_PAIRED_BITS) return null
  let program
  try {
    program = canPair(formulaOf(params), kernelProgram(deltaProgram(formulaOf(params))))
    if (program?.terms) {
      const radius = Math.abs(params.escapeRadius ?? 4)
      program = program.history || program.converge || !(radius <= MAX_SERIES_TERMS) ? null : seriesProgram(formulaOf(params), radius, samplingRegion(params))
    }
    if (!program || program.dynamic || historyLength(program) > MAX_HISTORY) return null
    if (program.reads?.length && !(params.maxIter > 0 && pairedHistoryPlan(program, params))) return null
  } catch {
    return null
  }
  if (early && !longHistory && (program.converge || !isPlain(program))) return null
  return program
}

const POLE = 'vec4f(1e20, 0.0, 0.0, 0.0)'

/** 単精度の uniform の後ろに続く、組の精度の座標。16 バイト境界から始める。 */
export const PAIRED_UNIFORM_OFFSET = 112
export const PAIRED_UNIFORMS = `
  pairPadding: u32,
  pairCenter: vec4f, pairSamplingCenter: vec4f, pairSamplingHalf: vec4f,
  pairInitial: vec4f, pairJulia: vec4f,`

export function pairedUniformData(params, { width, height }) {
  const sampling = params.samplingCenter || params.center
  const half = 2 / (params.samplingZoom || params.zoom || 1)
  const vertical = half * (params.samplingAspect ?? height / width)
  // 画面の座標は下向きが正なので、虚部の符号を戻す。
  return new Float32Array([
    params.center?.x ?? 0, 0 - (params.center?.y ?? 0),
    sampling?.x ?? 0, 0 - (sampling?.y ?? 0),
    params.samplingRadius > 0 ? params.samplingRadius : half, vertical,
    params.z0Real ?? 0, params.z0Imag ?? 0,
    params.juliaRe ?? 0, params.juliaIm ?? 0,
  ].flatMap(splitPair))
}

const literal = (value) => `vec2f(${splitPair(value).map((v) => v.toExponential()).join(', ')})`
/** 点 point と画面の中心 center の差を、画面の向きで x と y に置く WGSL。 */
export function pairedProjection(projection, point, center) {
  const axis = (real, imag, offset) => {
    const terms = [[real, `${point}.xy`], [imag, `${point}.zw`]].filter(([k]) => k !== 0)
      .map(([k, name]) => k === 1 ? name : k === -1 ? `-${name}` : `pMul(${literal(k)}, ${name})`)
    if (offset !== 0) terms.push(literal(offset))
    return terms.reduceRight((sum, term) => sum ? `pAdd(${term}, ${sum})` : term, '') || 'vec2f(0.0)'
  }
  return `let x = pSub(${axis(projection.xx, projection.xy, projection.tx)}, ${center}.xy);
  let y = pSub(${center}.zw, ${axis(projection.yx, projection.yy, projection.ty)});`
}

/** 反復・標本座標・投影の WGSL。座標は (実部上位, 実部下位, 虚部上位, 虚部下位) で持つ。 */
export function pairedBuddhabrotShader(program, projection, { samplingRadius, slots }) {
  const { converge } = program
  const parts = [program, ...(converge ? [converge.seed, converge.residual] : [])]
  const wide = !parts.every(isPlain)
  return `
${pairedFloatFunctions}${wide ? widePairFunctions : ''}
${program.reads?.length ? `@group(0) @binding(3) var<storage, read> table: array<vec4f>;
var<private> savedPoints: array<vec4f, ${slots}>;
fn planAt(n: u32, part: u32) -> vec4f { return table[n * ${historyStride(program)}u + part]; }
fn recallPair(k: f32, slot: f32) -> vec4f { return select(vec4f(0.0), savedPoints[u32(slot)], k >= 0.0); }` : ''}
${program.history ? pairedHistory(program) : ''}
${pairedStep(program, 'pairAdvance')}${wide ? widePairedStep(program, 'pairAdvanceWide') : ''}
${converge ? pairedStep(converge.seed, 'pairSeed') + pairedStep(converge.residual, 'pairResidual') : ''}
var<private> pairConverged: bool;

fn pairOrbit(z: vec4f, c: vec4f, n: f32) -> vec4f {
  ${wide ? '// 同じ標本をたどり直すときも、先頭から同じ演算を選ぶ。\n  if (n == 0.0) { pairWide = false; }' : ''}
  ${converge ? `pairConverged = false;
  if (n == 0.0) {
    let first = pairSeed(z, c, n);
    return select(first, ${POLE}, pOverflowed(first));
  }
  let rest = pairResidual(z, c, n).xz;
  if (dot(rest, rest) <= ${(converge.tolerance ** 2).toExponential()}) { pairConverged = true; return z; }` : ''}
  ${wide ? `var next: vec4f;
  if (!pairWide) {
    next = pairAdvance(z, c, n);
    pairWide = pairWide || pOverflowed(next);
  }
  if (pairWide) { next = pairAdvanceWide(z, c, n); }` : 'let next = pairAdvance(z, c, n);'}
  return select(next, ${POLE}, pOverflowed(next));
}

fn pairUnit(word: u32) -> vec2f {
  // 32 bit の乱数を丸めずに [0,1) へ移す。
  return pQuick(f32(word >> 16u) * 0x1p-16, f32(word & 0xffffu) * 0x1p-32);
}
fn pairSample(id: u32) -> vec4f {
  let words = sampleWords(id);
  let x = pairUnit(words.x);
  let y = pairUnit(words.y);
  ${samplingRadius ? `let radius = pMul(u.pairSamplingHalf.xy, pSqrt(x));
  let turn = pSinCos(pMul(${literal(2 * Math.PI)}, y));
  let dx = pMul(radius, turn.zw);
  let dy = -pMul(radius, turn.xy);` : `let dx = pMul(u.pairSamplingHalf.xy, pAdd(2.0 * x, vec2f(-1.0, 0.0)));
  let dy = pMul(u.pairSamplingHalf.zw, pAdd(-2.0 * y, vec2f(1.0, 0.0)));`}
  return vec4f(pAdd(u.pairSamplingCenter.xy, dx), pAdd(u.pairSamplingCenter.zw, dy));
}

fn pairToIndex(p: vec4f) -> vec2f {
  // 中心との差は組の精度で求める。差そのものは画素の番号に比べて小さく、単精度で足りる。
  let scale = u.zoom * f32(u.width) / 4.0;
  ${pairedProjection(projection, 'p', 'u.pairCenter')}
  return vec2f(x.x * scale + f32(u.width) / 2.0, y.x * scale + f32(u.height) / 2.0);
}
`
}

/** 式を WGSL へ変換した結果の代わりに渡す、組の精度の一反復。 */
export function pairedIteration(params, program) {
  return {
    seed: getParsedIteration(formulaOf(params)).seed,
    paired: true,
    code: (name) => `let ${name} = pairOrbit(z, c, n);${program.converge ? ' let converged = pairConverged;' : ''}`,
  }
}
