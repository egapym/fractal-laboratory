// GSL の specfunc/gamma.c に基づく Lanczos 係数（g = 7）。
export const LANCZOS_COEFFICIENTS = [
  0.99999999999980993,
  676.5203681218851,
  -1259.1392167224028,
  771.32342877765313,
  -176.61502916214059,
  12.507343278686905,
  -0.13857109526572012,
  9.9843695780195716e-6,
  1.5056327351493116e-7,
]
const LOG_SQRT_TWO_PI = 0.9189385332046727
const DIVERGED = 1e20

// x >= -0.5 で log(Gamma(x + i*y + 1)) を計算する。
export function logFactorial(x, y) {
  let sumReal = LANCZOS_COEFFICIENTS[0]
  let sumImag = 0
  for (let k = 1; k < LANCZOS_COEFFICIENTS.length; k++) {
    const offset = x + k
    const scale = Math.max(offset, Math.abs(y))
    const real = offset / scale
    const imag = y / scale
    const ratio = (LANCZOS_COEFFICIENTS[k] / scale) / (real * real + imag * imag)
    sumReal += ratio * real
    sumImag -= ratio * imag
  }
  const t = x + 7.5
  const logRadius = Math.log(Math.hypot(t, y))
  const angle = Math.atan2(y, t)
  return [
    (x + 0.5) * logRadius - y * angle - t + LOG_SQRT_TWO_PI + Math.log(Math.hypot(sumReal, sumImag)),
    (x + 0.5) * angle + y * (logRadius - 1) + Math.atan2(sumImag, sumReal),
  ]
}

export function complexFactorial([x, y]) {
  if (!Number.isFinite(x) || !Number.isFinite(y)) return [DIVERGED, 0]
  if (y === 0 && Number.isInteger(x)) {
    if (x < 0 || x > 170) return [DIVERGED, 0]
    let product = 1
    for (let k = 2; k <= x; k++) product *= k
    return [product, 0]
  }

  let logValue
  if (x >= -0.5) {
    logValue = logFactorial(x, y)
  } else {
    const reflected = logFactorial(-1 - x, -y)
    // Gamma(x+1+iy) = pi / (sin(pi*(x+1+iy)) * Gamma(-x-iy)).
    // 極の近くでも精度を保つため、sin を取る前に角度を縮約する。
    const nearest = Math.round(x)
    const parity = nearest % 2 === 0 ? -1 : 1
    const angle = Math.PI * (x - nearest)
    const b = Math.PI * y
    // |b| が大きいときは exp(|b|) をくくり出し、sinh と cosh のオーバーフローを防ぐ。
    const scale = Math.abs(b) < 1 ? 0 : Math.abs(b)
    const tail = Math.exp(-2 * scale)
    const real = parity * Math.sin(angle) * (scale === 0 ? Math.cosh(b) : (1 + tail) / 2)
    const imag = parity * Math.cos(angle) * (scale === 0 ? Math.sinh(b) : Math.sign(b) * (1 - tail) / 2)
    logValue = [
      Math.log(Math.PI) - Math.log(Math.hypot(real, imag)) - scale - reflected[0],
      -Math.atan2(imag, real) - reflected[1],
    ]
  }

  const magnitude = Math.exp(logValue[0])
  if (magnitude === 0) return [0, 0]
  if (!Number.isFinite(magnitude) || !Number.isFinite(logValue[1])) return [DIVERGED, 0]
  return [magnitude * Math.cos(logValue[1]), y === 0 ? 0 : magnitude * Math.sin(logValue[1])]
}

export const COMPLEX_FACTORIAL_WGSL = `
fn factorialLogLength(z: vec2<f32>) -> f32 {
  let scale = max(abs(z.x), abs(z.y));
  return log(scale) + log(length(z / scale));
}

fn logFactorial(z: vec2<f32>) -> vec2<f32> {
  let coefficients = array<f32, ${LANCZOS_COEFFICIENTS.length}>(${LANCZOS_COEFFICIENTS.join(', ')});
  var sum = vec2<f32>(coefficients[0], 0.0);
  for (var k = 1u; k < ${LANCZOS_COEFFICIENTS.length}u; k++) {
    let offset = z.x + f32(k);
    let scale = max(offset, abs(z.y));
    let scaled = vec2<f32>(offset, -z.y) / scale;
    sum += ((coefficients[k] / scale) / dot(scaled, scaled)) * scaled;
  }
  let t = z.x + 7.5;
  let logRadius = factorialLogLength(vec2<f32>(t, z.y));
  let angle = atan2(z.y, t);
  return vec2<f32>(
    (z.x + 0.5) * logRadius - z.y * angle - t + ${LOG_SQRT_TWO_PI} + factorialLogLength(sum),
    (z.x + 0.5) * angle + z.y * (logRadius - 1.0) + atan2(sum.y, sum.x)
  );
}

fn complexFactorial(z: vec2<f32>) -> vec2<f32> {
  let diverged = vec2<f32>(${DIVERGED.toExponential()}, 0.0);
  if (z.y == 0.0 && z.x == floor(z.x)) {
    if (z.x < 0.0 || z.x > 34.0) { return diverged; }
    var product = 1.0;
    for (var k = 2.0; k <= z.x; k += 1.0) { product *= k; }
    return vec2<f32>(product, 0.0);
  }

  var logValue: vec2<f32>;
  if (z.x >= -0.5) {
    logValue = logFactorial(z);
  } else {
    let reflected = logFactorial(vec2<f32>(-1.0 - z.x, -z.y));
    let nearest = round(z.x);
    let parity = select(1.0, -1.0, nearest == 2.0 * floor(nearest / 2.0));
    let angle = ${Math.PI} * (z.x - nearest);
    let b = ${Math.PI} * z.y;
    var scale = 0.0;
    var hyperbolic: vec2<f32>;
    if (abs(b) < 1.0) {
      // 小さい引数では級数展開を使い、sinh の桁落ちを避ける。
      let sinhB = select(sinh(b), b * (1.0 + b * b / 6.0), abs(b) < 0.01);
      hyperbolic = vec2<f32>(cosh(b), sinhB);
    } else {
      scale = abs(b);
      let tail = exp(-2.0 * scale);
      hyperbolic = 0.5 * vec2<f32>(1.0 + tail, sign(b) * (1.0 - tail));
    }
    let sine = parity * vec2<f32>(sin(angle), cos(angle)) * hyperbolic;
    logValue = vec2<f32>(
      ${Math.log(Math.PI)} - factorialLogLength(sine) - scale - reflected.x,
      -atan2(sine.y, sine.x) - reflected.y
    );
  }

  if (logValue.x > 88.72283) { return diverged; }
  let magnitude = exp(logValue.x);
  if (magnitude == 0.0) { return vec2<f32>(0.0); }
  if (z.y == 0.0) { return vec2<f32>(magnitude * cos(logValue.y), 0.0); }
  return magnitude * vec2<f32>(cos(logValue.y), sin(logValue.y));
}
`
