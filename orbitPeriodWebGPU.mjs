import { FIXED48_WGSL } from './fixed48Wgsl.mjs'
import { coordinateMask } from './sharedCalculations.mjs'
import { getPeriodFunction, getQuadraticOrbitVariant, usesIterationHistory } from './customFunctionParser.mjs'
import {
  canMirrorPeriodRows, oppositePeriodRow, ORBIT_PERIOD_CPU_PIXEL, REPEATS, sampleAxis, TOLERANCE_SQUARED,
  LONG_CANDIDATE_TOLERANCE_SQUARED, renderOrbitPeriod, SHORT_ORBIT_PERIOD, shortPeriodLimit,
} from './orbitPeriod.mjs'
import {
  orbitHistoryShader,
  prepareOrbitIteration,
  compileIterationToWGSL,
  CONVERGENCE_WGSL,
  getCustomFunctionWgslHelpers,
  wgslIterationStep,
} from './wgslCompiler.mjs'
import { createWorkerFrom, mandelbrotWorkerScript } from './workerLoader.mjs'
import { ORBIT_PERIOD_COLORS, orbitPeriodRgb } from './palette.js'

const WORKGROUP_X = 8
const WORKGROUP_Y = 8
// 末尾の履歴は短い周期の分だけ持つ。長い周期は、途中で保存した点へ戻るかどうかで見つける。
const TAIL_LENGTH = REPEATS * SHORT_ORBIT_PERIOD
// 48 bit 固定小数点の差がこの幅まで縮んだら、残りの反復でも同じ周期を保つ。
const SETTLED_UNITS = 256
const CLOSE_UNITS = Math.floor(Math.sqrt(TOLERANCE_SQUARED) * 2 ** 48)
export const ORBIT_PERIOD_GPU_FRACTION_BITS = 48
export const ORBIT_PERIOD_GPU_MAX_ESCAPE_RADIUS = 64
const pipelines = new WeakMap()
const EARLY_ITERATIONS = 8
const CONTRACTION_ITERATIONS = 128
const ADAPTIVE_CONTRACTION_ITERATIONS = 384
const NEEDS_CPU = 255
// 補正前だけ、赤チャネルに原因の番号、アルファに CPU 補正マーカーを入れる。
export const periodRefinementReasons = ['other', 'escapeBoundary', 'uncertainty', 'iterationLimit', 'nonFinite']
const BOUNDARY = NEEDS_CPU + 1
const UNCERTAINTY = NEEDS_CPU + 2
const LIMIT = NEEDS_CPU + 3
const NON_FINITE = NEEDS_CPU + 4
// 確定した長い周期は、この値に周期を足して返す。CPU へ回す理由の番号と重ならない。
const LONG_PERIOD = 512
// 8 bit に収まらない周期の印。色の欄に周期を入れ、読み戻した後に色を求める。
export const LONG_PERIOD_PIXEL = 253
const MAX_READBACK_TILES = 4
const MAX_ROW_GROWTH = 32
const READBACK_BATCH_BYTES = 8 * 1024 * 1024

const hardwareGpu = (device) => !device.adapterInfo?.isFallbackAdapter &&
  !/swiftshader/i.test(device.adapterInfo?.architecture ?? '')
const extendContraction = (periodFunction, hardware) =>
  hardware && (periodFunction === 'sin' || periodFunction === 'cos' || periodFunction === 'tan_squared')

const shaderBindings = /* wgsl */ `
struct Params {
  width: u32,
  rows: u32,
  rowOffset: u32,
  samples: u32,
  maxIter: u32,
  showLabels: u32,
  rowMapOffset: u32,
  columnMapOffset: u32,
  z0: vec4u,
  radius: vec2u,
  bailout: vec2u,
  maxPeriod: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> axes: array<vec2u>;
@group(0) @binding(2) var<storage, read> colors: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;

`

function fixedIteration(variant, mask, hardware) {
  const verifyBoundary = variant !== 'mandelbrot'
  // SwiftShader では折り返し式の誤差追跡より、従来の CPU 補正が速い。
  const certifyLateEscape = verifyBoundary && (hardware || variant === 'tricorn')
  const foldImag = variant === 'fold_imag_conjugate'
  const square = `let ri = ${variant?.startsWith('burning_ship') ? 'mul(magnitude(zr), magnitude(zi))' : foldImag ? 'mul(zr, magnitude(zi))' : 'mul(zr, zi)'};
    let doubled = add(ri, ri);`
  const escaped = certifyLateEscape
    ? `if (n <= ${EARLY_ITERATIONS}u) { return 0u; } return certifiedEscape(zr, zi, uncertainty, radius);`
    : verifyBoundary ? `return select(0u, ${NEEDS_CPU}u, n > ${EARLY_ITERATIONS}u);` : 'return 0u;'
  return /* wgsl */ `
${FIXED48_WGSL}
fn greater(a: vec2u, b: vec2u) -> bool {
  return a.y > b.y || (a.y == b.y && a.x > b.x);
}

fn distance(a: vec2u, b: vec2u) -> f32 {
  let delta = magnitude(add(a, neg(b)));
  return f32(delta.y) * 0x1p-16 + f32(delta.x) * 0x1p-48;
}

${certifyLateEscape ? `
fn positiveFloat(a: vec2u) -> f32 {
  return f32(a.y) * 0x1p-16 + f32(a.x) * 0x1p-48;
}
fn certifiedEscape(zr: vec2u, zi: vec2u, width: f32, radius: f32) -> u32 {
  let mag = length(vec2f(positiveFloat(magnitude(zr)), positiveFloat(magnitude(zi))));
  return select(${BOUNDARY}u, 0u, mag - radius > width + 1e-5 * (1.0 + mag));
}
` : ''}

fn advance(z: vec4u, cr: vec2u, ci: vec2u) -> vec4u {
  let zr = z.xy;
  let zi = z.zw;
  ${square}
  return vec4u(add(add(mul(zr, zr), neg(mul(zi, zi))), cr), add(${foldImag || variant === 'tricorn' || variant === 'burning_ship_conjugate' ? 'neg(doubled)' : 'doubled'}, ci));
}

// 高位語だけで大半の点を除き、近い点だけの距離を求める。
fn nearby(a: vec4u, b: vec4u) -> bool {
  return a.y - b.y + 1u <= 2u && a.w - b.w + 1u <= 2u;
}

fn periodAt(re: vec2u, im: vec2u) -> u32 {
  var zr = ${mask & 4 ? 're' : 'params.z0.xy'};
  var zi = ${mask & 8 ? 'im' : 'params.z0.zw'};
  let cr = ${mask & 1 ? 'params.z0.xy' : 're'};
  let ci = ${mask & 2 ? 'params.z0.zw' : 'im'};
  let length = max(1u, params.maxPeriod * ${REPEATS}u);
  let first = params.maxIter + 1u - length;
  var tail: array<vec4u, ${TAIL_LENGTH}>;
  // 収束した軌道を早く見つけるための印。間隔を倍にしながら選び直す。
  var mark = vec4u(zr, zi);
  var markAt = 0u;
  var cycle = 0u;
  var shadow = mark;
  var checking = 0u;
  var widest = 0.0;
  var searching = params.maxPeriod > 0u;
  ${verifyBoundary ? '' : `// 最後まで決まらない軌道から、長い周期の候補を拾うための印。残りの反復の 1/3 ごとに選び直す。
  var late = mark;
  var lateAt = 0xffffffffu;
  var nextLate = params.maxIter - params.maxIter / 3u;
  var candidate = false;`}
  ${certifyLateEscape ? 'var uncertainty = 8e-12; let radius = positiveFloat(params.radius);' : ''}
  for (var n = 0u; n <= params.maxIter; n++) {
    if (greater(magnitude(zr), params.radius) || greater(magnitude(zi), params.radius)) {
      ${escaped}
    }
    let rr = mul(zr, zr);
    let ii = mul(zi, zi);
    let norm = add(rr, ii);
    if (greater(norm, params.bailout)) {
      ${escaped}
    }
    if (n >= first) { tail[n - first] = vec4u(zr, zi); }
    let here = vec4u(zr, zi);
    // 一周分の並走が終わるまで、すべての位相の差を調べる。画素ごとに一周をまとめて計算すると、
    // 同時に進む他の画素が待つことになる。
    if (checking > 0u) {
      shadow = advance(shadow, cr, ci);
      let dr = distance(zr, shadow.xy);
      let di = distance(zi, shadow.zw);
      widest = max(widest, dr * dr + di * di);
      checking--;
      if (widest > ${4 * TOLERANCE_SQUARED}) { checking = 0u; cycle = 0u; }
      else if (checking == 0u && widest > ${TOLERANCE_SQUARED / 4}) { searching = false; }
    }
    if (searching && nearby(here, mark) && n > markAt) {
      let dr = magnitude(add(zr, neg(mark.xy)));
      let di = magnitude(add(zi, neg(mark.zw)));
      let gap = max(dr.x, di.x);
      if (dr.y == 0u && di.y == 0u && gap <= ${CLOSE_UNITS}u) {
        // 閾値の内側で最初に一致した間隔を周期とし、差が十分に縮むまで確定を待つ。
        if (cycle == 0u && n + 2u * (n - markAt) <= params.maxIter + 1u) {
          cycle = n - markAt;
          checking = cycle;
          shadow = mark;
          widest = 0.0;
        } else if (cycle > 0u && checking == 0u && gap <= ${SETTLED_UNITS}u) {
          return select(${LONG_PERIOD}u + cycle, cycle + 1u, cycle <= ${SHORT_ORBIT_PERIOD}u);
        }
      }
    }
    if (n == 2u * markAt + 16u) {
      mark = here;
      markAt = n;
      cycle = 0u;
      checking = 0u;
      searching = params.maxPeriod > 0u;
    }
    ${verifyBoundary ? '' : `if (n >= nextLate) {
      late = here;
      lateAt = n;
      let rest = (params.maxIter - n) / 3u;
      nextLate = select(0xffffffffu, params.maxIter - rest, rest >= length);
    } else if (n > lateAt && n - lateAt >= length && !candidate && nearby(here, late)) {
      let dr = distance(zr, late.xy);
      let di = distance(zi, late.zw);
      candidate = dr * dr + di * di <= ${LONG_CANDIDATE_TOLERANCE_SQUARED};
    }`}
    if (n == params.maxIter) { break; }
    ${certifyLateEscape ? `
    // 折り返し・共役は距離を拡大しない。二乗の誤差を桁丸めと一緒に伝播する。
    // CPU がすでに脱出した場合も、必要なのは脱出時刻ではなく最終的な内外だけ。
    // 下位桁を切った誤差を加え、平方根の接線で 2|z| を上から見積もる。
    let q = f32(norm.y) * 0x1p-16 + 0.00002;
    let slope = min(2.0 * radius, min(1.0 + q, min(2.0 + 0.5*q, 4.0 + 0.25*q)));
    uncertainty = min(uncertainty, 2.0 * radius + 1e-4);
    uncertainty = (slope + uncertainty + 1e-4) * uncertainty + 8e-12;
    ` : ''}
    ${square}
    zr = add(add(rr, neg(ii)), cr);
    zi = add(${foldImag || variant === 'tricorn' || variant === 'burning_ship_conjugate' ? 'neg(doubled)' : 'doubled'}, ci);
  }
  let maxPeriod = length / ${REPEATS}u;
  for (var period = 1u; period <= maxPeriod; period++) {
    var matched = true;
    let start = length - (${REPEATS}u - 1u) * period;
    for (var j = length; j > start; j--) {
      let a = tail[j - 1u];
      let b = tail[j - 1u - period];
      let dr = distance(a.xy, b.xy);
      let di = distance(a.zw, b.zw);
      if (dr * dr + di * di > ${TOLERANCE_SQUARED}) {
        matched = false;
        break;
      }
    }
    if (matched) { return period + 1u; }
  }
  // 長い周期の候補だけを、軌道全体を保持できる CPU で確かめる。末尾の履歴に収まる間隔は、最後の点だけで絞れる。
  ${verifyBoundary ? `return ${NEEDS_CPU}u;` : `for (var period = ${SHORT_ORBIT_PERIOD + 1}u; period < length && !candidate; period++) {
    let a = tail[length - 1u];
    let b = tail[length - 1u - period];
    let dr = distance(a.xy, b.xy);
    let di = distance(a.zw, b.zw);
    candidate = dr * dr + di * di <= ${TOLERANCE_SQUARED * 1.1};
  }
  return select(1u, ${LIMIT}u, candidate);`}
}

`
}

// 近くの軌道が縮む式では GPU で短い周期を推定する。導関数だけでは
// 判定できないので、半径 r の円板内での導関数の上限も見積もる。
function contractionBound(normalized, matrix) {
  switch (normalized) {
    case 'sin':
    case 'cos':
      // 加法定理より |f'(z+h)| ≦ |f'(z)| cosh(r) + |f(z)| sinh(r)。
      return `let slope = length(vec2f(${normalized === 'sin' ? 'cos' : 'sin'}(z.x), sinh(z.y)));
        let rate = slope * 1.00002 + length(image) * 1.001 * r;`
    case 'tan_squared':
      // tan の加法定理で極を避け、2 tan(z) (1 + tan²(z)) の変化を抑える。
      return `if (length(vec2f(cos(z.x),sinh(z.y))) < 0.01) { return ${NEEDS_CPU}u; }
        let t = sqrt(length(image));
        let d = length(vec2f(1,0) + image);
        if (t * r >= 0.5) { return ${NEEDS_CPU}u; }
        let shift = d * 1.001 * r / (1.0 - t * 1.001 * r);
        let rate = 2.0 * (t + shift) * (d + shift * (2.0 * t + shift));`
    case 'exp_square_imag':
      // ソフトウェア GPU では行列の積よりも CPU 補正の方が速い。単純な円板の上界だけを使う。
      if (!matrix) return `let radius = length(z) + r;
        let slope = radius * (radius + 2.0 * (abs(z.y) + r));
        let rate = (length(image) + roundoff) * exp(slope * r) * slope * 1.0001;`
      // g(z) = z² Im(z) とし、二つの実偏微分を複素数として乗算する。
      return `let radius = length(z) + r;
        let slope = radius * (radius + 2.0 * (abs(z.y) + r));
        let mag = length(image);
        let rate = (mag + roundoff) * exp(slope * r) * slope * 1.0001;
        let mix = vec2f(2.0*z.x*z.y, 2.0*z.y*z.y);
        let dy = vec2f(z.x*z.x - 3.0*z.y*z.y, 4.0*z.x*z.y);
        let jac = mat2x2f(complexProduct(image, mix), complexProduct(image, dy));
        let jacNorm = matrixNorm(jac);
        // 円板全体の二階微分上界。指数の丸めと行列積の丸めにも余裕を持たせる。
        let hessian = (mag + roundoff) * exp(slope * r) *
          (slope*slope + 2.0 * (abs(z.y) + r) + 4.0*radius) * 1.001;
        let jacError = 2e-5 * (1.0 + mag + length(c)) * (1.0 + slope);`
    default:
      return ''
  }
}

// 実 2×2 行列の最大特異値。複素線形・反線形成分の絶対値の和に等しい。
const exponentialMetric = /* wgsl */ `
fn matrixNorm(m: mat2x2f) -> f32 {
  return 0.5 * (length(m[0] + vec2f(m[1].y, -m[1].x)) +
                length(m[0] - vec2f(m[1].y, -m[1].x)));
}
fn complexProduct(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}
// 1 ステップの作用素ノルムが 1 以上でも、数ステップで縮む不動点はある。
// ||v||* = Σ_{i=0}^{k-1} |J^i v|。|J^k| < 1 ならこのノルムでの収縮を判定できる。
fn certifyReturn(jac: mat2x2f, variation: f32, radius: f32, gap: f32, error: f32, remaining: f32) -> bool {
  var power = mat2x2f(1,0,0,1);
  var sum = 1.0;
  var drift = 0.0;
  let j = matrixNorm(jac);
  for (var k=1; k<=8; k++) {
    drift = j * drift + 1e-5 * (1.0 + j * matrixNorm(power));
    power = jac * power;
    let bound = matrixNorm(power) + drift;
    let margin = (1.0 - bound) / sum - sum * variation;
    if (sum * error >= radius) { break; }
    if (sum * gap < radius * margin && margin * remaining > 18.0) { return true; }
    sum += bound;
  }
  return false;
}
`

const NEWTON_CUBIC = 'converge(z+c,(2/3)*z+1/(3*z^2),z^3-1,1e-5)'
const NEWTON_LIMIT = 48
const isCubicNewton = (formula) => formula.replace(/\s/g, '') === NEWTON_CUBIC

function cubicNewtonIteration(mask) {
  return /* wgsl */ `
fn periodAt(re: vec2u, im: vec2u) -> u32 {
  let point = bitcast<vec2f>(vec2u(re.x, im.x));
  let fixedPoint = bitcast<vec2f>(params.z0.xz);
  // 初期化式 z+c の後から反復を始める。CPU と同じく最終反復位置では収束を検査しない。
  let c = vec2f(${mask & 1 ? 'fixedPoint.x' : 'point.x'}, ${mask & 2 ? 'fixedPoint.y' : 'point.y'});
  let z0 = vec2f(${mask & 4 ? 'point.x' : 'fixedPoint.x'}, ${mask & 8 ? 'point.y' : 'fixedPoint.y'});
  var z = z0 + c;
  var width = 1e-6 * (1.0 + length(z0) + length(c));
  for (var n=1u; n<min(params.maxIter, ${NEWTON_LIMIT + 1}u); n++) {
    let mag = length(z);
    let low = mag - width;
    let high = mag + width;
    if (!(low > 0.03125 && high < 32.0 && width < 0.005)) { return ${UNCERTAINTY}u; }
    let square = vec2f(z.x*z.x-z.y*z.y, 2.0*z.x*z.y);
    let cube = vec2f(z.x*square.x-z.y*square.y, z.x*square.y+z.y*square.x);
    let residual = length(cube-vec2f(1.0,0.0)) + 5e-7*(1.0+high*high*high) + 3.0*high*high*width;
    if (residual < 1e-5) { return 1u; }
    // N'(z) = (2/3)(z³−1)/z³。円板が極に近ければ上で補正へ戻す。
    let rate = (2.0/3.0)*residual/(low*low*low);
    width = width * rate * 1.00001 + 4e-7*(1.0+high+1.0/(low*low));
    z = (2.0/3.0)*z + vec2f(square.x,-square.y)/(3.0*dot(square,square));
  }
  return ${LIMIT}u;
}
`
}

function customIteration(formula, mask, hardware, extraTail) {
  if (isCubicNewton(formula)) return cubicNewtonIteration(mask)
  const periodFunction = getPeriodFunction(formula)
  const expFormula = periodFunction === 'exp_square_imag'
  const exponential = expFormula && hardware
  const bound = contractionBound(periodFunction, exponential)
  const history = usesIterationHistory(formula)
  // CPU の同じプリセットと同じ順に二乗する。通常配色のシェーダーは変えない。
  const sourceIteration = compileIterationToWGSL(expFormula ? 'exp((z*z)*Im(z))+c' : formula, { orbitHistory: history })
  const { iteration, setup } = prepareOrbitIteration(sourceIteration, { legacyFactorial: false })
  const step = iteration.seed
    ? wgslIterationStep({ ...iteration, tolerance: `(${iteration.tolerance}) * 0.125` }, 'z_next')
    : wgslIterationStep(iteration, 'z_next')
  return /* wgsl */ `
${exponential ? exponentialMetric : ''}
${getCustomFunctionWgslHelpers(sourceIteration)}
${iteration.seed ? CONVERGENCE_WGSL : ''}
${history ? orbitHistoryShader(EARLY_ITERATIONS + 1) : ''}

fn periodAt(re: vec2u, im: vec2u) -> u32 {
  let point = bitcast<vec2f>(vec2u(re.x, im.x));
  let fixedPoint = bitcast<vec2f>(params.z0.xz);
  let c = vec2f(${mask & 1 ? 'fixedPoint.x' : 'point.x'}, ${mask & 2 ? 'fixedPoint.y' : 'point.y'});
  var z = vec2f(${mask & 4 ? 'point.x' : 'fixedPoint.x'}, ${mask & 8 ? 'point.y' : 'fixedPoint.y'});
  let bailout = bitcast<f32>(params.bailout.x);
  ${setup}
  let limit = min(params.maxIter, ${extraTail ? ADAPTIVE_CONTRACTION_ITERATIONS : bound ? CONTRACTION_ITERATIONS : EARLY_ITERATIONS}u);
  ${bound ? `var uncertainty = 1e-6 * (1.0 + length(z)); var recent:array<vec4f,${exponential ? 8 : 4}>;` : ''}
  ${exponential ? `var product = mat2x2f(1,0,0,1); var startError = uncertainty; var noise = 0.0;
    var derivatives:array<mat2x2f,8>; var variations:array<vec2f,8>;` : ''}
  for (var iter = 0; iter <= i32(limit); iter++) {
    // GPU の丸めで周期が変わりやすい軌道や、特異点に近い軌道は CPU で再評価する。
    let bits = bitcast<vec2u>(z);
    if (any((bits & vec2u(0x7f800000u)) == vec2u(0x7f800000u)) ||
        any(abs(z) >= vec2f(1e10))) { return ${NON_FINITE}u; }
    ${bound ? `if (length(z) - uncertainty > sqrt(bailout)) { return 0u; }
    if (length(z) + uncertainty >= sqrt(bailout) || length(z) > 4.0) { return ${BOUNDARY}u; }` :
    iteration.seed ? '' : `let norm = dot(z, z);
    if (norm > bailout) {
      return select(${NEEDS_CPU}u, 0u, norm > bailout * 1.5 + 1e-5);
    }`}
    if (iter == i32(limit)) { break; }
    let n = f32(iter);
${history ? '    orbitHistory[u32(iter)] = z;' : ''}
    ${step}
    ${iteration.seed ? 'if (converged) { return 1u; }' : ''}
    ${bound ? `
    // 単精度の丸めを含む誤差の目安を伝播し、半径 r に収まらない場合は CPU へ戻す。
    let r = 0.005;
    let image = z_next - c;
    // 指数の引数 z² Im(z) では、絶対誤差が引数の大きさにも比例する。
    let roundoff = 2e-6 * (1.0 + length(c) + length(image)${expFormula ? ' * (1.0 + dot(z,z) * abs(z.y))' : ''});
    ${bound}
    ${exponential ? `
    let indexNow = u32(iter) & 7u;
    derivatives[indexNow] = jac;
    variations[indexNow] = vec2f(hessian, jacError);
    let previous = uncertainty;
    // 端点誤差を数ステップ分のヤコビ行列の積で運ぶ。非線形の剰余と丸めは毎回加算する。
    if ((u32(iter) & 7u) == 0u) {
      product = mat2x2f(1,0,0,1); startError = previous; noise = 0.0;
    }
    noise = jacNorm * noise + (jacError + 0.5 * hessian * previous) * previous + roundoff +
      1e-5 * (1.0 + jacNorm * matrixNorm(product)) * startError;
    product = jac * product;
    uncertainty = min(rate * previous + roundoff, matrixNorm(product) * startError + noise);
    let fixedRadius = 0.001;
    let gapOne = length(z_next-z) + roundoff;
    if (gapOne < fixedRadius && length(z)+fixedRadius < sqrt(bailout) && params.maxIter > u32(iter) + 3u &&
        certifyReturn(jac, jacError+hessian*fixedRadius, fixedRadius, gapOne, previous, f32(params.maxIter - u32(iter) - 3u))) {
      return 2u;
    }` : 'uncertainty = rate * uncertainty + roundoff;'}
    // 次の点が確実に脱出していれば、次の微分評価に使う半径には収まらなくてよい。
    if (length(z_next) - uncertainty > sqrt(bailout)) { return 0u; }
    if (!(uncertainty < r)) { return ${UNCERTAINTY}u; }
    // 直近の候補を順に調べ、円板が一周後に自身の内部へ戻るときだけ採用する。
    let index = u32(iter);
    recent[index & ${exponential ? 7 : 3}u] = vec4f(z,rate,roundoff);
    ${extraTail ? `
    // 上限を一律に増やさず、直近のどれかの位相へ戻りかけた画素だけ続行する。
    if (index >= ${CONTRACTION_ITERATIONS}u) {
      var close = false;
      for (var p = 0u; p < 4u; p++) {
        let delta = z_next - recent[(index - p) & 3u].xy;
        if (dot(delta, delta) <= 0.00015625) { close = true; break; }
      }
      if (!close) { return ${LIMIT}u; }
    }` : ''}
    ${exponential ? `
    // 複数ステップの周期でも一周分の微分を合成する。すべての位相が分離したときだけ最短周期を返す。
    for (var period = 2u; period <= min(params.maxPeriod, min(index + 1u, 8u)); period++) {
      let start = index + 1u - period;
      let gap = length(z_next - recent[start & 7u].xy);
      if (gap >= fixedRadius || params.maxIter <= index + 4u * period) { continue; }
      var chain = mat2x2f(1,0,0,1);
      var variation = 0.0;
      var centerError = 0.0;
      var width = fixedRadius;
      var safe = true;
      for (var j = start; j <= index; j++) {
        let k = j & 7u;
        let point = recent[k];
        if (width > r || length(point.xy) + width >= sqrt(bailout)) { safe=false; break; }
        for (var i=start; i<j; i++) {
          if (length(point.xy - recent[i & 7u].xy) < 2.01*r) { safe=false; break; }
        }
        if (!safe) { break; }
        let stepJac = derivatives[k];
        let norm = matrixNorm(stepJac);
        let drift = dot(variations[k], vec2f(width,1));
        let oldNorm = matrixNorm(chain);
        variation = norm*variation + drift*(oldNorm+variation) + 1e-5*(1.0+norm*oldNorm);
        centerError = (norm + drift) * centerError + point.w;
        chain = stepJac * chain;
        width = (matrixNorm(chain) + variation) * fixedRadius + centerError;
      }
      let cycles = (params.maxIter - index - 1u)/period - ${REPEATS}u;
      if (safe && certifyReturn(chain, variation, fixedRadius, gap + centerError,
          gap + uncertainty, f32(cycles))) { return period + 1u; }
    }` : ''}
    for (var p = 1u; p <= min(params.maxPeriod, min(index + 1u, 4u)); p++) {
      let start = index + 1u - p;
      let anchor = recent[start & ${exponential ? 7 : 3}u].xy;
      let gap = length(z_next - anchor);
      if (gap >= r || params.maxIter <= index + ${REPEATS}u * p) { continue; }
      var width = r;
      var factor = 1.0;
      for (var j = start; j <= index; j++) {
        let step = recent[j & ${exponential ? 7 : 3}u];
        // 短い周期との区別と、脱出円・微分の評価範囲の両方に余裕が必要。
        if (width > r || length(step.xy) + width >= sqrt(bailout) ||
            (j != start && length(step.xy - anchor) <= 2.01 * r)) {
          width = r;
          break;
        }
        width = width * step.z + step.w;
        factor *= step.z;
      }
      // 末尾の 3 周より前に 2r * exp(-16) < 1e-8 まで縮むことを要求する。
      let cycles = (params.maxIter - index) / p - ${REPEATS}u;
      if (width + gap < r && (1.0 - factor) * f32(cycles) > 16.0) { return p + 1u; }
    }
    ` : ''}
    z = z_next;
  }
  return ${LIMIT}u;
}
`
}

function colorShader(mirrorRows, sparseColumns) {
  return /* wgsl */ `
fn roundedMean(sum: u32, count: u32) -> u32 {
  let floor = sum / count;
  let twiceRemainder = 2u * (sum % count);
  // CPU の Uint8ClampedArray と同じく、ちょうど中間なら偶数へ丸める。
  return floor + u32(twiceRemainder > count || (twiceRemainder == count && (floor & 1u) == 1u));
}

@compute @workgroup_size(${WORKGROUP_X}, ${WORKGROUP_Y})
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.width || id.y >= params.rows) { return; }
  let samples = params.samples;
  let rowIndex = id.y + params.rowOffset;
  ${
    sparseColumns
      ? `let row = axes[params.rowMapOffset + rowIndex];
  let sparse = row.y != 0u;
  if (sparse && id.x >= row.y) { return; }
  var col = id.x;
  if (sparse) { col = axes[params.columnMapOffset + id.x].x; }
  let x = col * samples;
  let y = (params.width + row.x) * samples;`
      : `let x = id.x * samples;
  let row = ${mirrorRows ? 'axes[params.rowMapOffset + rowIndex].x' : 'rowIndex'};
  let y = (params.width + row) * samples;`
  }
  // 0 は脱出、1 は周期なし、それ以降は周期に 1 を足した値。色の表の添字と一致する。
  var pixelPeriod = 0u;
  var rgb = vec3u(0u);
  for (var sy = 0u; sy < samples; sy++) {
    for (var sx = 0u; sx < samples; sx++) {
      var period = periodAt(axes[x + sx], axes[y + sy]);
      if (period >= ${NEEDS_CPU}u && period < ${LONG_PERIOD}u) {
        output[id.y * params.width + id.x] = (${ORBIT_PERIOD_CPU_PIXEL}u << 24u) | (period - ${NEEDS_CPU}u);
        return;
      }
      if (period > ${LONG_PERIOD}u) { period -= ${LONG_PERIOD - 1}u; }
      let color = colors[select(period, (period - 2u) % ${ORBIT_PERIOD_COLORS}u + 2u, period > ${ORBIT_PERIOD_COLORS + 1}u)];
      rgb += vec3u(color & 255u, (color >> 8u) & 255u, (color >> 16u) & 255u);
      if (params.showLabels != 0u) {
        if (sx == 0u && sy == 0u) {
          pixelPeriod = period;
        } else if (period != pixelPeriod) {
          pixelPeriod = 0u;
        }
      }
    }
  }
  let count = samples * samples;
  let label = max(pixelPeriod, 1u) - 1u;
  if (params.showLabels != 0u && label >= ${LONG_PERIOD_PIXEL}u) {
    output[id.y * params.width + id.x] = ${LONG_PERIOD_PIXEL << 24 >>> 0}u | min(label, 0xffffffu);
    return;
  }
  let alpha = select(255u, label, params.showLabels != 0u);
  output[id.y * params.width + id.x] = roundedMean(rgb.r, count)
    | (roundedMean(rgb.g, count) << 8u) | (roundedMean(rgb.b, count) << 16u) | (alpha << 24u);
}
`
}

function getPipeline(device, variant, formula, mask, mirrorRows, sparseColumns, extraTail) {
  if (!pipelines.has(device)) pipelines.set(device, new Map())
  const cache = pipelines.get(device)
  const key = JSON.stringify([variant, formula, mask, mirrorRows, sparseColumns, extraTail])
  if (!cache.has(key)) {
    const hardware = hardwareGpu(device)
    const iteration = variant ? fixedIteration(variant, mask, hardware) : customIteration(formula, mask, hardware, extraTail)
    const module = device.createShaderModule({
      code: shaderBindings + iteration + colorShader(mirrorRows, sparseColumns),
      label: 'Orbit Period',
    })
    const pipeline = device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
    if (cache.size >= 8) cache.delete(cache.keys().next().value)
    cache.set(key, pipeline)
  }
  return cache.get(key)
}

let periodColors
// 周期に 1 を足した番号で引く色の表。反復回数から、現れ得る周期の分だけを作る。
export function orbitPeriodColors({ maxIter, periodRotation, periodStyle }, longest = Math.floor((maxIter + 1) / REPEATS)) {
  const length = Math.min(longest, ORBIT_PERIOD_COLORS) + 2
  const key = JSON.stringify([length, periodRotation, periodStyle])
  if (periodColors?.key !== key) periodColors = {
    key,
    table: Uint32Array.from({ length }, (_, i) => {
      const [r, g, b] = orbitPeriodRgb(i - 1, periodRotation, periodStyle)
      return r | (g << 8) | (b << 16)
    }),
  }
  return periodColors.table
}

function writeFixed(target, offset, value) {
  if (!Number.isFinite(value) || Math.abs(value) > 8192)
    throw new Error('Orbit Period coordinate exceeds GPU precision range')
  const fixed = BigInt(Math.round(value * 2 ** ORBIT_PERIOD_GPU_FRACTION_BITS))
  target[offset] = Number(BigInt.asUintN(32, fixed))
  target[offset + 1] = Number(fixed >> 32n)
}

export function canRenderOrbitPeriodWebGPU({ escapeRadius, max_iter: maxIter, requiredPrecision = 0 }) {
  return (
    requiredPrecision <= ORBIT_PERIOD_GPU_FRACTION_BITS &&
    maxIter < 0xffffffff &&
    escapeRadius >= 0 &&
    escapeRadius <= ORBIT_PERIOD_GPU_MAX_ESCAPE_RADIUS
  )
}

export async function renderOrbitPeriodWebGPU(device, task, shouldStop = () => false, borrowWorker = () => null, onProgress) {
  if (!device) throw new Error('WebGPU device unavailable')
  if (shouldStop()) return null
  const isJulia = task.fractalType === 'julia' || task.fractalType === 'julia-custom'
  const isCustom = task.fractalType === 'custom' || task.fractalType === 'julia-custom'
  const formula = task.iterationFunction || 'z^2 + c'
  const variant = isCustom ? getQuadraticOrbitVariant(formula) : 'mandelbrot'
  const { w, h, frameTopLeft, frameBottomRight, xOffset, yOffset, frameWidth, frameHeight } = task
  const samples = Math.max(1, task.supersampling || 1)
  const xs = sampleAxis(frameTopLeft[0], frameBottomRight[0], xOffset, w, frameWidth, samples, false)
  const ys = sampleAxis(frameTopLeft[1], frameBottomRight[1], yOffset, h, frameHeight, samples, false)
  const axis = isCustom ? -1 : 1
  const axes = variant ? new Uint32Array(2 * (xs.length + ys.length)) : new Float32Array(2 * (xs.length + ys.length))
  const writeAxis = variant ? writeFixed : writeFloat
  xs.forEach((value, i) => writeAxis(axes, 2 * i, value))
  ys.forEach((value, i) => writeAxis(axes, 2 * (xs.length + i), axis * value))
  const mask = coordinateMask(isJulia, task)
  const conjugate = (task.juliaIm ?? 0) === 0
  // 両成分を固定した場合だけ z と -z で同じ c を使い、1反復で一致する。周期判定の末尾に初期点が入る場合は共用できない。
  let rowPlan =
    (mask & 3) === 3 && variant === 'mandelbrot' && (conjugate || task.maxIter >= TAIL_LENGTH)
      ? planPeriodRows(axes, w, h, samples, conjugate)
      : null
  const periodFunction = isCustom ? getPeriodFunction(formula) : null
  // Julia の計測では帯の追加処理を打ち消すだけの短縮が出なかった。
  const extraTail = !isJulia && extendContraction(periodFunction, hardwareGpu(device))
  const mirrorCustom = canMirrorPeriodRows(task, periodFunction ?? variant)
  if (mirrorCustom) rowPlan = planPeriodRows(axes, w, h, samples, true, variant === 'tricorn' ? null : ys)
  // Tricorn は GPU の固定小数点では共役でも、入力の倍精度が違えば CPU 補正を共有しない。
  const mirrorRefinement = mirrorCustom && rowPlan
    ? rowPlan.mirrors.map((target, i) => target >= 0 && oppositePeriodRow(ys, rowPlan.rows[i], target, samples))
    : null
  const renderHeight = rowPlan?.rows.length ?? h
  const maxPeriod = shortPeriodLimit(task.maxIter)
  const pipeline = await getPipeline(
    device,
    variant,
    variant ? null : formula,
    mask,
    !!rowPlan,
    !!rowPlan?.columns?.length,
    extraTail,
  )
  if (shouldStop()) return null
  const colors = orbitPeriodColors(task, variant ? undefined : maxPeriod)
  // 反復回数とサンプル数に合わせて分割し、停止時には次の描画命令を送らない。
  const estimate = isCubicNewton(formula) ? NEWTON_LIMIT
    : extraTail ? ADAPTIVE_CONTRACTION_ITERATIONS
    : periodFunction ? CONTRACTION_ITERATIONS : EARLY_ITERATIONS
  const steps = variant ? task.maxIter : Math.min(task.maxIter, estimate)
  // 途中で周期が決まる画角では、最も遅い画素を待つ時間が大半になる。実測を見ながら、一度に計算する行を増やす。
  let rows = Math.min(
    renderHeight,
    Math.max(
      1,
      Math.floor(32_000_000 / (w * samples ** 2 * steps)),
    ),
  )
  const smallestRows = rows, largestRows = variant ? Math.min(renderHeight, rows * MAX_ROW_GROWTH) : rows
  const byteSize = w * largestRows * 4
  const tilesPerReadback = Math.max(
    1,
    Math.min(MAX_READBACK_TILES, Math.ceil(renderHeight / rows), Math.floor(READBACK_BATCH_BYTES / byteSize)),
  )
  const uniform = new Uint32Array(20)
  uniform.set([
    w,
    rows,
    0,
    samples,
    task.maxIter,
    Number(!!task.showPeriodLabels),
    axes.length / 2,
    axes.length / 2 + renderHeight,
  ])
  // vec4u のアラインメントに合わせて初期値を 32 バイト目から格納する。
  const radius = task.escapeRadius ?? 4
  if (variant && !(radius >= 0 && radius <= ORBIT_PERIOD_GPU_MAX_ESCAPE_RADIUS)) {
    throw new Error('Orbit Period escape radius exceeds GPU precision range')
  }
  const numericUniform = variant ? uniform : new Float32Array(uniform.buffer)
  writeAxis(numericUniform, 8, (isJulia ? task.juliaRe : task.z0Real) ?? 0)
  writeAxis(numericUniform, 10, -axis * ((isJulia ? task.juliaIm : task.z0Imag) ?? 0))
  writeAxis(numericUniform, 12, radius)
  writeAxis(numericUniform, 14, radius ** 2)
  uniform[16] = maxPeriod

  const buffers = []
  const allocate = (size, usage) => {
    const buffer = device.createBuffer({ size, usage })
    buffers.push(buffer)
    return buffer
  }
  const rgba = new Uint8ClampedArray(w * h * 4), words = new Uint32Array(rgba.buffer)
  const orbitPeriods = task.showPeriodLabels ? new Uint32Array(w * h) : null
  // 固定精度でも判定が残りやすい大きい画角では、最初の読み戻しを小さくして
  // CPU 補正を次の GPU 計算と重ねる。対称行の合成、軽い画像、ソフトGPUは従来どおり。
  const overlap = variant && variant !== 'mandelbrot' && !rowPlan && hardwareGpu(device) &&
    tilesPerReadback > 1 && rows * 3 < h && (navigator.hardwareConcurrency || 4) >= 4
  const workerLimit = Math.max(1, Math.floor((navigator.hardwareConcurrency || 4) / 2))
  let early = null, refinedRows = 0, cancelRefinement = false
  let correctionTotal = 0, correctionDone = 0, correctionTotalKnown = false
  const publishCorrection = () => {
    if (correctionTotalKnown && correctionTotal > 0) onProgress?.('correction', correctionDone, correctionTotal)
  }
  const countCorrection = onProgress && ((amount) => {
    correctionDone += amount
    publishCorrection()
  })
  const refine = (start, end, workers) => {
    const marks = new Uint32Array(end - start)
    let needsCpu = 0
    for (let y = start; y < end; y++) {
      let marked = 0
      for (let i = y * w; i < (y + 1) * w; i++) {
        const alpha = 4 * i + 3
        if (rgba[alpha] === ORBIT_PERIOD_CPU_PIXEL) marked++
        else if (orbitPeriods) {
          orbitPeriods[i] = rgba[alpha]
          rgba[alpha] = 255
          if (orbitPeriods[i] === LONG_PERIOD_PIXEL) {
            const period = (orbitPeriods[i] = words[i] & 0xffffff)
            words[i] = colors[((period - 1) % ORBIT_PERIOD_COLORS) + 2] | 0xff000000
          }
        }
      }
      marks[y - start] = marked
      needsCpu += marked
    }
    correctionTotal += needsCpu
    if (!needsCpu) return null
    const tile = { ...task, h: end - start, yOffset: task.yOffset + start }
    const pixels = rgba.subarray(start * w * 4, end * w * 4)
    const labels = orbitPeriods?.subarray(start * w, end * w)
    // ごく少ない二次式の補正は、同じ CPU 判定をその場で行う方が Worker 起動より軽い。
    if (variant === 'mandelbrot' && needsCpu * samples ** 2 * task.maxIter <= 512 * 1024) {
      renderOrbitPeriod({ ...tile, periodGpuRgba: pixels, periodGpuLabels: labels }, { shouldStop })
      countCorrection?.(needsCpu)
      return null
    }
    // コールバックは Worker に転送する task に入れない。
    return refineOnCpu(tile, pixels, labels,
      marks, needsCpu, () => cancelRefinement || shouldStop(), borrowWorker, workers, countCorrection)
  }
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  try {
    const rowData = rowPlan?.data
    const coordinates = allocate(
      axes.byteLength + (rowData?.byteLength ?? 0),
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    )
    const palette = allocate(colors.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    const output = allocate(byteSize, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const readback = allocate(
      w * Math.min(renderHeight, largestRows * tilesPerReadback) * 4,
      GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    )
    const layout = pipeline.getBindGroupLayout(0)
    const tiles = Array.from({ length: tilesPerReadback }, () => {
      const params = allocate(uniform.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
      const bindGroup = device.createBindGroup({
        layout,
        entries: [params, coordinates, palette, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
      })
      return { params, bindGroup }
    })
    device.queue.writeBuffer(coordinates, 0, axes)
    if (rowData) device.queue.writeBuffer(coordinates, axes.byteLength, rowData)
    device.queue.writeBuffer(palette, 0, colors)
    for (let y = 0; y < renderHeight; ) {
      if (shouldStop()) {
        cancelRefinement = true
        return null
      }
      const count = Math.min(overlap && !y ? 2 * rows : rows * tilesPerReadback, renderHeight - y)
      const encoder = device.createCommandEncoder()
      // タイルごとの出力を同じ読み戻しバッファに集め、マッピング待ちをまとめる。
      for (let row = 0; row < count; row += rows) {
        const tileRows = Math.min(rows, count - row)
        const { params, bindGroup } = tiles[row / rows]
        uniform[1] = tileRows
        uniform[2] = y + row
        device.queue.writeBuffer(params, 0, uniform)
        const pass = encoder.beginComputePass()
        pass.setPipeline(pipeline)
        pass.setBindGroup(0, bindGroup)
        pass.dispatchWorkgroups(Math.ceil(w / WORKGROUP_X), Math.ceil(tileRows / WORKGROUP_Y))
        pass.end()
        encoder.copyBufferToBuffer(output, 0, readback, w * row * 4, w * tileRows * 4)
      }
      const submitted = performance.now()
      device.queue.submit([encoder.finish()])
      const size = w * count * 4
      await readback.mapAsync(GPUMapMode.READ, 0, size)
      const tileTime = (performance.now() - submitted) / Math.ceil(count / rows)
      if (tileTime < 8) rows = Math.min(largestRows, rows * 2)
      else if (tileTime > 40) rows = Math.max(smallestRows, rows >> 1)
      const pixels = new Uint8Array(readback.getMappedRange(0, size))
      if (rowPlan) {
        const rowBytes = w * 4
        const words = new Uint32Array(rgba.buffer)
        const renderedWords = new Uint32Array(pixels.buffer)
        const { rows, mirrors, columns, sparseStart } = rowPlan
        for (let i = 0; i < count; i++) {
          const row = y + i
          if (row < sparseStart) {
            const rendered = pixels.subarray(i * rowBytes, (i + 1) * rowBytes)
            rgba.set(rendered, rows[row] * rowBytes)
            if (!mirrorRefinement?.[row] && !columns && mirrors[row] >= 0) rgba.set(rendered, mirrors[row] * rowBytes)
          } else {
            const offset = rows[row] * w
            for (let x = 0; x < columns.length; x++) words[offset + columns[x]] = renderedWords[i * w + x]
          }
        }
      } else {
        rgba.set(pixels, y * w * 4)
      }
      readback.unmap()
      if (overlap && !y && !shouldStop()) {
        refinedRows = count
        early = refine(0, count, workerLimit)?.then(() => null, (error) => error)
      }
      y += count
      // 対称コピーを除いた、実際に投入して読み戻す行数で示す。
      if (onProgress && !shouldStop()) onProgress('gpuRows', y, renderHeight)
    }
  } catch (error) {
    cancelRefinement = true
    throw error
  } finally {
    const validation = device.popErrorScope()
    const allocation = device.popErrorScope()
    for (const buffer of buffers) buffer.destroy()
    const errors = await Promise.all([validation, allocation])
    const failure = errors.find(Boolean)
    if (failure) {
      cancelRefinement = true
      throw new Error(failure.message)
    }
  }
  if (shouldStop()) return null
  if (rowPlan?.oppositeColumns) {
    const words = new Uint32Array(rgba.buffer)
    const { rows, mirrors, oppositeColumns, sparseStart } = rowPlan
    for (let i = 0; i < sparseStart; i++) {
      if (mirrors[i] < 0) continue
      const source = rows[i] * w
      const target = mirrors[i] * w
      for (let x = 0; x < w; x++) {
        const opposite = oppositeColumns[x]
        if (opposite >= 0) words[target + opposite] = words[source + x]
      }
    }
  }
  const result = { rgba, orbitPeriods }
  if (orbitPeriods || variant !== 'mandelbrot' || task.maxIter + 1 > REPEATS * SHORT_ORBIT_PERIOD) {
    try {
      const tail = refine(refinedRows, h, early ? Math.max(1, (navigator.hardwareConcurrency || 4) - workerLimit) : undefined)
      correctionTotalKnown = true
      publishCorrection()
      if ((tail && !(await tail)) || shouldStop()) return null
      const error = await early
      if (error) throw error
      if (shouldStop()) return null
    } finally {
      cancelRefinement = true
    }
  }
  if (result && mirrorRefinement) {
    rowPlan.mirrors.forEach((target, i) => {
      if (!mirrorRefinement[i]) return
      const start = rowPlan.rows[i] * w
      rgba.copyWithin(target * w * 4, start * 4, (start + w) * 4)
      orbitPeriods?.copyWithin(target * w, start, start + w)
    })
  }
  return result
}

function oppositeJuliaSample(axes, start, index, candidate, samples) {
  for (let i = 0; i < samples; i++) {
    const a = 2 * (start + index * samples + i)
    const b = 2 * (start + candidate * samples + samples - i - 1)
    const low = axes[a]
    const oppositeLow = -low >>> 0
    const oppositeHigh = (~axes[a + 1] + Number(low === 0)) >>> 0
    if (axes[b] !== oppositeLow || axes[b + 1] !== oppositeHigh) return false
  }
  return true
}

function planPeriodRows(axes, width, height, samples, conjugate, ys) {
  function oppositeRow(y, opposite) {
    if (!ys) return oppositeJuliaSample(axes, width * samples, y, opposite, samples)
    return oppositePeriodRow(ys, y, opposite, samples)
  }
  const rows = []
  const mirrors = []
  const covered = new Uint8Array(height)
  const lastOpposite = samples === 1 ? height : height - 1
  for (let y = 0; y < height; y++) {
    if (covered[y]) continue
    const opposite = lastOpposite - y
    const paired = opposite > y && opposite < height && oppositeRow(y, opposite)
    rows.push(y)
    mirrors.push(paired ? opposite : -1)
    if (paired) covered[opposite] = 1
  }
  if (rows.length === height) return null
  const sparseStart = rows.length
  let columns = null
  let oppositeColumns = null
  if (!conjugate) {
    // 複素数 c では、共用できない列だけを対称側の行で再計算する。
    columns = []
    oppositeColumns = new Int32Array(width).fill(-1)
    const lastColumn = samples === 1 ? width : width - 1
    for (let x = 0; x < width; x++) {
      const opposite = lastColumn - x
      if (opposite >= 0 && opposite < width && oppositeJuliaSample(axes, 0, x, opposite, samples)) {
        oppositeColumns[x] = opposite
      } else columns.push(x)
    }
    if (columns.length >= width * 0.75) return null
    if (columns.length) rows.push(...mirrors.filter((y) => y >= 0))
  }
  const data = new Uint32Array(2 * (rows.length + (columns?.length ?? 0)))
  rows.forEach((row, i) => {
    data[2 * i] = row
    if (i >= sparseStart) data[2 * i + 1] = columns.length
  })
  columns?.forEach((col, i) => {
    data[2 * (rows.length + i)] = col
  })
  return { rows, mirrors, data, columns, oppositeColumns, sparseStart }
}

function writeFloat(target, offset, value) {
  target[offset] = value
}

// アルファ値に ORBIT_PERIOD_CPU_PIXEL を持つ画素だけを Worker で求め直す。
export async function refineOnCpu(
  task, rgba, orbitPeriods, markedRows, markedPixels, shouldStop, borrowWorker = () => null, limit = navigator.hardwareConcurrency || 4,
  onProgress, batch,
) {
  const { w, h } = task
  const samples = Math.max(1, task.supersampling || 1)
  // GPU で短周期を除いた後の画素は長い反復が多いため、少数でもワーカーに分散する。
  const specialized = getPeriodFunction(task.iterationFunction)
  const pixelsPerWorker = batch ?? (specialized ? 3000 : 12_000)
  const workerCount = Math.min(h, limit, Math.ceil((markedPixels * samples ** 2) / pixelsPerWorker))
  // 密度を目安に小分けし、各ワーカーが計算を終えた順に次の帯を受け取る。
  const slices = workerCount * (specialized || batch ? 8 : 3)
  const bounds = [markedRows.findIndex((count) => count > 0)]
  const last = markedRows.findLastIndex((count) => count > 0) + 1
  let count = 0
  for (let y = bounds[0]; y < last - 1 && bounds.length < slices; y++) {
    count += markedRows[y]
    if (count >= (markedPixels * bounds.length) / slices && markedRows[y] > 0) bounds.push(y + 1)
  }
  bounds.push(last)
  const workers = []
  const frameTopLeft = task.frameTopLeft.map((point) => point.toJSON())
  const frameBottomRight = task.frameBottomRight.map((point) => point.toJSON())
  let next = 0
  let stopped = false
  let cancel
  const cancelled = new Promise((resolve) => {
    cancel = resolve
  })
  const stopCheck = setInterval(() => {
    if (shouldStop()) cancel(null)
  }, 16)
  try {
    const jobs = Array.from({ length: Math.min(workerCount, bounds.length - 1) }, async () => {
      const lease = borrowWorker()
      const worker = lease?.worker ?? (await createWorkerFrom(mandelbrotWorkerScript))
      if (!lease) {
        if (stopped) {
          worker.terminate()
          return
        }
        workers.push(worker)
      }
      try {
        while (!stopped && !shouldStop() && next < bounds.length - 1) {
          const first = bounds[next++]
          const end = bounds[next]
          const pixels = rgba.slice(first * w * 4, end * w * 4)
          const labels = orbitPeriods?.slice(first * w, end * w)
          const answer = await new Promise((resolve, reject) => {
            let reportedError
            worker.onmessage = ({ data }) => {
              if (data.type === 'error') reportedError = new Error(data.error ?? data.message)
              // エラー通知のあとにも結果が届く。ワーカーを返すのはその結果を受け取ってから。
              else if (data.type === 'answer') {
                if (reportedError) reject(reportedError)
                else resolve(data)
              }
            }
            worker.onerror = (error) => reject(new Error(error.message))
            worker.onmessageerror = () => reject(new Error('Could not read Orbit Period Worker response'))
            worker.postMessage(
              {
                ...task,
                type: 'task',
                h: end - first,
                yOffset: task.yOffset + first,
                frameTopLeft,
                frameBottomRight,
                periodGpuRgba: pixels,
                periodGpuLabels: labels,
              },
              labels ? [pixels.buffer, labels.buffer] : [pixels.buffer],
            )
          })
          if (stopped || shouldStop()) return
          rgba.set(answer.rgba, first * w * 4)
          if (orbitPeriods) orbitPeriods.set(answer.orbitPeriods, first * w)
          if (onProgress) {
            let corrected = 0
            for (let y = first; y < end; y++) corrected += markedRows[y]
            if (corrected) onProgress(corrected)
          }
        }
      } finally {
        // 中断後も、実行中のタスクが応答するまでは借りたワーカーを通常描画へ返さない。
        lease?.release()
      }
    })
    return await Promise.race([cancelled, Promise.all(jobs).then(() => (shouldStop() ? null : { rgba, orbitPeriods }))])
  } finally {
    stopped = true
    clearInterval(stopCheck)
    for (const worker of workers) worker.terminate()
  }
}
