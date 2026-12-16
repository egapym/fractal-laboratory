import { logFactorial } from './complexFactorial.mjs'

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
fn zetaMul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn zetaPower(k: u32, s: vec2f) -> vec2f {
  let logK = log(f32(k));
  let angle = -s.y * logK;
  return exp(-s.x * logK) * vec2f(cos(angle), sin(angle));
}

fn zetaEulerMaclaurin(s: vec2f) -> vec2f {
  let count = u32(clamp(8.0 + ceil(0.5 * abs(s.y)), 12.0, ${maxTerms}.0));
  var sum = vec2f(0.0);
  var error = vec2f(0.0);
  for (var k = 1u; k < count; k++) {
    let term = zetaPower(k, s) - error;
    let next = sum + term;
    error = (next - sum) - term;
    sum = next;
  }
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
  if (s.x > -2.0) { return zetaEulerMaclaurin(s); }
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
  let magnitude = parity * exp(logMagnitude);
  let phase = s.y * ${logTwoPi} + gamma.y + atan2(sine.y, sine.x);
  let prefactor = magnitude * vec2f(cos(phase), sin(phase));
  return zetaMul(prefactor, zetaEulerMaclaurin(vec2f(1.0, 0.0) - s));
}
`
