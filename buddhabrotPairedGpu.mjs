/** Fractal Laboratory プロジェクトの一部。ライセンスは GPL-3.0。 */
// 単精度の座標では画素を区別できない倍率の Buddhabrot を、単精度 2 個の組（約 48 bit）で描く WGSL の部品。
// 標本列、色、加算、空いたレーンに次の標本を渡す仕組みは、単精度の描画と共用する。
import { fromJSON } from './fxp.mjs'
import { getParsedIteration } from './customFunctionParser.mjs'
import { canPair, historyLength, pairedFloatFunctions, pairedHistory, pairedStep, splitPair, widePairedStep, widePairFunctions } from './pairedFloatWgsl.mjs'

// 画素の間隔に対して、座標の丸めを十分に小さく保てる精度。通常描画の組の精度の経路と同じ。
const MAX_PAIRED_BITS = 46
// 標本域が倍率によらない円盤のとき、軽い式はこの精度から組で描く。同じ標本の点がまばらに見える倍率で
// 演算が替わると、丸めに敏感な軌道の点だけが動く。点が密で違いの見えない倍率のうちに替えておく。
const MIN_DISK_BITS = 22
const MAX_HISTORY = 64
// 画角に必要な精度に加える余裕。通常描画の requiredPrecision と同じ。
const PRECISION_MARGIN = 5

// 標準の 'z^2 + c' を省略した呼び出しも同じ式として扱う。
const formulaOf = (params) => params.iterationFunction || 'z^2 + c'
const viewBits = (zoom, width) => Math.ceil(Math.log2(Math.max(1, zoom * width))) + PRECISION_MARGIN

// f32 の範囲を越えるか、桁を失う途中の値が現れない演算。組でも速い。
const PLAIN_KINDS = new Set(['const', 'index', '+', '-', '*', 'abs', 'max', 'test', 'choose', 'merge', 'fract', 'at', 'delay'])
const isPlain = ({ ops }) => ops.every(({ kind }) => PLAIN_KINDS.has(kind))

/** 組の精度で描く画角と式なら演算列を返す。単精度で描く画角と、組で描けない場合は null を返す。 */
export function pairedBuddhabrotProgram(params, width = params.width) {
  const views = [params.fixedView, params.fixedSampling].filter(Boolean)
  const early = !views.length
  if (early && !(params.samplingRadius > 0 && viewBits(params.zoom, width) >= MIN_DISK_BITS)) return null
  if (!views.every((view) => viewBits(fromJSON(view.zoom).toNumber(), width) <= MAX_PAIRED_BITS)) return null
  let program
  try {
    program = canPair(formulaOf(params))
  } catch {
    return null
  }
  // ゼータ関数の級数が有効範囲に収まるかは確かめられず、反復番号で決まる履歴は標本ごとに持てない。
  if (!program || program.dynamic || program.terms || historyLength(program) > MAX_HISTORY) return null
  if (early && (program.converge || !isPlain(program))) return null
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

/** 反復・標本座標・投影の WGSL。座標は (実部上位, 実部下位, 虚部上位, 虚部下位) で持つ。 */
export function pairedBuddhabrotShader(program, projection, { samplingRadius }) {
  const { converge } = program
  const parts = [program, ...(converge ? [converge.seed, converge.residual] : [])]
  const wide = !parts.every(isPlain)
  const literal = (value) => `vec2f(${splitPair(value).map((v) => v.toExponential()).join(', ')})`
  const axis = (real, imag, offset) => {
    const terms = [[real, 'p.xy'], [imag, 'p.zw']].filter(([k]) => k !== 0)
      .map(([k, name]) => k === 1 ? name : k === -1 ? `-${name}` : `pMul(${literal(k)}, ${name})`)
    if (offset !== 0) terms.push(literal(offset))
    return terms.reduceRight((sum, term) => sum ? `pAdd(${term}, ${sum})` : term, '') || 'vec2f(0.0)'
  }
  return `
${pairedFloatFunctions}${wide ? widePairFunctions : ''}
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
  let x = pSub(${axis(projection.xx, projection.xy, projection.tx)}, u.pairCenter.xy);
  let y = pSub(u.pairCenter.zw, ${axis(projection.yx, projection.yy, projection.ty)});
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
