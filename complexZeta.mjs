import { LANCZOS_COEFFICIENTS, logFactorial } from './complexFactorial.mjs'

// DLMF 25.2.9 のベルヌーイ補正 B₂k/(2k)!。
const coefficients = [
  1 / 12,
  -1 / 720,
  1 / 30240,
  -1 / 1209600,
  1 / 47900160,
  -691 / 1307674368000,
  1 / 74724249600,
  -3617 / 10670622842880000,
]
const logTwoPi = Math.log(2 * Math.PI)
const maxTerms = 2048
const logs = Array.from({ length: maxTerms }, (_, k) => Math.log(k + 1))

function zetaEulerMaclaurin(x, y) {
  // |Im(s)| が大きいと級数の振動が速くなるため、打ち切り点を遠ざける。
  const terms = Math.min(maxTerms, Math.max(12, 8 + Math.ceil(0.5 * Math.abs(y))))
  let real = 0
  let imag = 0
  for (let k = 1; k < terms; k++) {
    const log = logs[k - 1]
    const magnitude = Math.exp(-x * log)
    const angle = -y * log
    real += magnitude * Math.cos(angle)
    imag += magnitude * Math.sin(angle)
  }
  const log = logs[terms - 1]
  const magnitude = Math.exp(-x * log)
  const angle = -y * log
  const powerReal = magnitude * Math.cos(angle)
  const powerImag = magnitude * Math.sin(angle)
  const a = x - 1
  const denominator = a * a + y * y
  real += powerReal * 0.5 + (terms * (powerReal * a + powerImag * y)) / denominator
  imag += powerImag * 0.5 + (terms * (powerImag * a - powerReal * y)) / denominator

  // n のべきを積に先に割り当て、Pochhammer 記号だけが大きくなるのを防ぐ。
  let risingReal = x / terms
  let risingImag = y / terms
  let correctionReal = 0
  let correctionImag = 0
  for (let k = 0; k < coefficients.length; k++) {
    correctionReal += coefficients[k] * risingReal
    correctionImag += coefficients[k] * risingImag
    const first = (x + 2 * k + 1) / terms
    const second = first + 1 / terms
    const imaginary = y / terms
    const pairReal = first * second - imaginary * imaginary
    const pairImag = (first + second) * imaginary
    const next = risingReal * pairReal - risingImag * pairImag
    risingImag = risingReal * pairImag + risingImag * pairReal
    risingReal = next
  }
  return [
    real + powerReal * correctionReal - powerImag * correctionImag,
    imag + powerReal * correctionImag + powerImag * correctionReal,
  ]
}

export function complexZeta([x, y]) {
  if (x === 1 && y === 0) return [1e20, 0]
  if (x > -2) return zetaEulerMaclaurin(x, y)

  // DLMF 25.4.2。左半平面は反射し、大きな項の差で小さい値を失うのを防ぐ。
  const nearest = Math.round(x / 2)
  if (y === 0 && x === 2 * nearest) return [0, 0]
  const angle = Math.PI * (x / 2 - nearest)
  const b = (Math.PI * y) / 2
  const scale = Math.abs(b) < 1 ? 0 : Math.abs(b)
  const tail = Math.exp(-2 * scale)
  const parity = nearest % 2 === 0 ? 1 : -1
  const sineReal = Math.sin(angle) * (scale === 0 ? Math.cosh(b) : (1 + tail) / 2)
  const sineImag = Math.cos(angle) * (scale === 0 ? Math.sinh(b) : (Math.sign(b) * (1 - tail)) / 2)
  const [gammaReal, gammaImag] = logFactorial(-x, -y)
  const logMagnitude = (x - 1) * logTwoPi + gammaReal + scale + Math.log(2 * Math.hypot(sineReal, sineImag))
  const magnitude = parity * Math.exp(logMagnitude)
  const phase = y * logTwoPi + gammaImag + Math.atan2(sineImag, sineReal)
  const re = magnitude * Math.cos(phase)
  const im = magnitude * Math.sin(phase)
  const [valueReal, valueImag] = zetaEulerMaclaurin(1 - x, -y)
  return [re * valueReal - im * valueImag, re * valueImag + im * valueReal]
}

export const COMPLEX_ZETA_WGSL = `
// 左半平面の値は単精度の範囲を超えるため、比だけを使う反復では exp(-zetaShift) 倍した値で計算する。
var<private> zetaShift: f32 = 0.0;

fn zetaMul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn zetaPower(k: u32, s: vec2f) -> vec2f {
  let logK = log(f32(k));
  let angle = -s.y * logK;
  return exp(-s.x * logK) * vec2f(cos(angle), sin(angle));
}

// 実部が大きいと級数が速く収束するため、補正項なしで足し切れる項数。単精度の丸めより小さい項は省く。
fn zetaShortCount(s: vec2f, scale: f32) -> u32 {
  if (s.x < 6.0) { return ${maxTerms}u; }
  return u32(ceil(scale * exp(18.5 / (s.x - 1.0)))) + 1u;
}

fn zetaEulerMaclaurin(s: vec2f) -> vec2f {
  let full = u32(clamp(8.0 + ceil(0.5 * abs(s.y)), 12.0, ${maxTerms}.0));
  let short = zetaShortCount(s, 1.0);
  let count = min(full, short);
  var sum = vec2f(0.0);
  var error = vec2f(0.0);
  for (var k = 1u; k < count; k++) {
    let term = zetaPower(k, s) - error;
    let next = sum + term;
    error = (next - sum) - term;
    sum = next;
  }
  if (short < full) { return sum; }
  let terms = f32(count);
  let power = zetaPower(count, s);
  let p = s - vec2f(1.0, 0.0);
  sum += zetaMul(power, vec2f(0.5, 0.0) + (terms / dot(p, p)) * vec2f(p.x, -p.y));
  let coefficients = array<f32, ${coefficients.length}>(${coefficients.join(', ')});
  let step = 1.0 / terms;
  var rising = s * step;
  var correction = vec2f(0.0);
  for (var k = 0u; k < ${coefficients.length}u; k++) {
    correction += coefficients[k] * rising;
    let first = (s + vec2f(2.0 * f32(k) + 1.0, 0.0)) * step;
    rising = zetaMul(rising, zetaMul(first, first + vec2f(step, 0.0)));
  }
  return sum + zetaMul(power, correction);
}

fn complexZeta(s: vec2<f32>) -> vec2<f32> {
  if (s.x == 1.0 && s.y == 0.0) { return vec2f(1e20, 0.0); }
  // 単精度では、実部が負の級数は大きな項の打ち消しで桁を失うため、CPU より手前で反射する。
  if (s.x >= 0.0) { return zetaEulerMaclaurin(s) * select(1.0, exp(-zetaShift), zetaShift > 0.0); }
  let nearest = round(s.x * 0.5);
  if (s.y == 0.0 && s.x == 2.0 * nearest) { return vec2f(0.0); }
  let angle = ${Math.PI} * (s.x * 0.5 - nearest);
  let b = ${Math.PI / 2} * s.y;
  var scale = 0.0;
  var hyperbolic: vec2f;
  if (abs(b) < 1.0) {
    let b2 = b * b;
    let sinhB = select(sinh(b), b * (1.0 + b2 * (1.0 / 6.0 + b2 / 120.0)), abs(b) < 0.25);
    hyperbolic = vec2f(cosh(b), sinhB);
  } else {
    scale = abs(b);
    let tail = exp(-2.0 * scale);
    hyperbolic = 0.5 * vec2f(1.0 + tail, sign(b) * (1.0 - tail));
  }
  let sine = vec2f(sin(angle), cos(angle)) * hyperbolic;
  let gamma = logFactorial(-s);
  let logMagnitude = (s.x - 1.0) * ${logTwoPi} + gamma.x + scale + log(2.0 * length(sine));
  let parity = select(-1.0, 1.0, nearest == 2.0 * floor(nearest * 0.5));
  let magnitude = parity * exp(logMagnitude - zetaShift);
  let phase = s.y * ${logTwoPi} + gamma.y + atan2(sine.y, sine.x);
  let prefactor = magnitude * vec2f(cos(phase), sin(phase));
  return zetaMul(prefactor, zetaEulerMaclaurin(vec2f(1.0, 0.0) - s));
}
`

// 反復の値が ζ の比だけで決まる式で使う倍率。倍精度でもあふれる範囲は 0 とし、CPU と同じく脱出させる。
export const ZETA_SCALE_WGSL = `
fn zetaOverflowShift(s: vec2f) -> f32 {
  if (s.x > -8.0) { return 0.0; }
  let size = (0.5 - s.x) * log(length(s) / ${2 * Math.PI}) + s.x + abs(s.y) * atan2(-s.x, abs(s.y));
  return select(max(0.0, size - 40.0), 0.0, size > ${Math.log(Number.MAX_VALUE)});
}

// 更新量が z の丸めまで小さければ、残差が許容値に届かなくても零点に達している。
fn zetaStepStalled(next: vec2f, z: vec2f) -> bool {
  return all(abs(next - z) <= vec2f(${2 ** -22} * max(abs(z.x), abs(z.y))));
}
`

// ζ(s + h) - ζ(s - h)。値どうしを引くと単精度では傾きの桁が残らないため、項ごとの差を足す。
export const ZETA_CENTRAL_WGSL = `
fn zetaCentralSeries(s: vec2f, h: f32) -> vec4f {
  let full = u32(clamp(8.0 + ceil(0.5 * abs(s.y)), 12.0, ${maxTerms}.0));
  // 差は 2^(-Re s) 程度まで小さくなるため、その大きさに対して足りる項数にする。
  let short = zetaShortCount(s, 3.0);
  let count = min(full, short);
  var sum = vec4f(0.0);
  var error = vec4f(0.0);
  for (var k = 1u; k < count; k++) {
    let power = zetaPower(k, s);
    let t = h * log(f32(k));
    let term = vec4f(power, -2.0 * t * (1.0 + t * t / 6.0) * power) - error;
    let next = sum + term;
    error = (next - sum) - term;
    sum = next;
  }
  if (short < full) { return sum; }
  let terms = f32(count);
  let power = zetaPower(count, s);
  let p = s - vec2f(1.0, 0.0);
  let square = zetaMul(p, p) - vec2f(h * h, 0.0);
  let inverse = (terms / dot(square, square)) * vec2f(square.x, -square.y);
  var value = vec2f(0.5, 0.0) + zetaMul(p, inverse);
  var slope = -inverse;
  let coefficients = array<f32, ${coefficients.length}>(${coefficients.join(', ')});
  let step = 1.0 / terms;
  var rising = s * step;
  var risingSlope = vec2f(step, 0.0);
  for (var k = 0u; k < ${coefficients.length}u; k++) {
    value += coefficients[k] * rising;
    slope += coefficients[k] * risingSlope;
    let first = (s + vec2f(2.0 * f32(k) + 1.0, 0.0)) * step;
    let factor = zetaMul(first, first + vec2f(step, 0.0));
    risingSlope = zetaMul(risingSlope, factor) + zetaMul(rising, step * (2.0 * first + vec2f(step, 0.0)));
    rising = zetaMul(rising, factor);
  }
  let t = h * log(terms);
  let difference = 2.0 * h * (1.0 + t * t * 0.5) * slope - 2.0 * t * (1.0 + t * t / 6.0) * value;
  return sum + vec4f(zetaMul(power, value), zetaMul(power, difference));
}

// log((z)!) の微分。logFactorial と同じ Lanczos 展開を使う。
fn logFactorialSlope(z: vec2f) -> vec2f {
  let coefficients = array<f32, ${LANCZOS_COEFFICIENTS.length}>(${LANCZOS_COEFFICIENTS.join(', ')});
  var sum = vec2f(coefficients[0], 0.0);
  var slope = vec2f(0.0);
  for (var k = 1u; k < ${LANCZOS_COEFFICIENTS.length}u; k++) {
    let offset = z + vec2f(f32(k), 0.0);
    let inverse = vec2f(offset.x, -offset.y) / dot(offset, offset);
    sum += coefficients[k] * inverse;
    slope -= coefficients[k] * zetaMul(inverse, inverse);
  }
  let t = z + vec2f(7.5, 0.0);
  let ratio = zetaMul(z + vec2f(0.5, 0.0), vec2f(t.x, -t.y)) / dot(t, t);
  return vec2f(log(length(t)) - 1.0, atan2(t.y, t.x)) + ratio + zetaMul(slope, vec2f(sum.x, -sum.y)) / dot(sum, sum);
}

fn complexZetaCentral(s: vec2f, h: f32) -> vec2f {
  if (s.x >= 0.0) { return zetaCentralSeries(s, h).zw * select(1.0, exp(-zetaShift), zetaShift > 0.0); }
  // 反射公式の sin と、残りの指数部の変化を分け、自明な零点の近くでも桁を保つ。
  let nearest = round(s.x * 0.5);
  let angle = ${Math.PI} * (s.x * 0.5 - nearest);
  let b = ${Math.PI / 2} * s.y;
  let scale = abs(b);
  let tail = exp(-2.0 * scale);
  let odd = select(sign(b) * (1.0 - tail), 2.0 * b * (1.0 + b * b / 6.0) * exp(-scale), scale < 0.1);
  let hyperbolic = 0.5 * vec2f(1.0 + tail, odd);
  let sine = vec2f(sin(angle), cos(angle)) * hyperbolic * cos(${Math.PI / 2} * h);
  let cosine = vec2f(cos(angle), -sin(angle)) * hyperbolic * sin(${Math.PI / 2} * h);
  let growth = h * (vec2f(${logTwoPi}, 0.0) - logFactorialSlope(-s));
  let square = zetaMul(growth, growth);
  let even = vec2f(1.0, 0.0) + 0.5 * square;
  let change = growth + zetaMul(growth, square) / 6.0;
  let mirrored = zetaCentralSeries(vec2f(1.0, 0.0) - s, h);
  let combined = 2.0 * zetaMul(zetaMul(sine, change) + zetaMul(cosine, even), mirrored.xy) -
    zetaMul(zetaMul(sine, even) + zetaMul(cosine, change), mirrored.zw);
  let gamma = logFactorial(-s);
  let parity = select(-1.0, 1.0, nearest == 2.0 * floor(nearest * 0.5));
  let magnitude = 2.0 * parity * exp((s.x - 1.0) * ${logTwoPi} + gamma.x + scale - zetaShift);
  let phase = s.y * ${logTwoPi} + gamma.y;
  return zetaMul(magnitude * vec2f(cos(phase), sin(phase)), combined);
}
`
