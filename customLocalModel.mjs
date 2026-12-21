// 固有の差分公式がない関数は、高精度の中心差分から局所的な一次式を作る。
// 偏微分の前後差・複合方向・分岐・収束ステップを調べ、使えない区間は画素別に計算する。
import { usesIterationHistory } from './customFunctionParser.mjs'
import { transform } from './customPerturbation.mjs'

export const localProgram = Object.freeze({ local: true })
export function canUseLocalModel(formula, precision, maxIter) {
  return precision > 27 && maxIter <= 100000 && !usesIterationHistory(formula)
}

function linearize(deep, frame, base, path, probeBits) {
  const h = 1n << BigInt(deep.precision - probeBits)
  const width = 2 ** -probeBits
  // 中間倍率では画面全体を含む幅で分岐と曲率を検査し、変化が大きい場合は使わない。
  const tolerance = Math.max(1e-7, Math.min(0.01, 32 * width))
  const matrix = new Float64Array(8)
  const variable = [
    frame.n > 0 || !!(deep.mask & 4),
    frame.n > 0 || !!(deep.mask & 8),
    !(deep.mask & 1),
    !(deep.mask & 2),
  ]
  const coordinates = [...frame.z, ...frame.c]
  const probe = (offsets) => {
    const values = coordinates.map((value, i) => value + BigInt(offsets[i]) * h)
    const trial = { n: frame.n, z: values.slice(0, 2), c: values.slice(2), path: '' }
    const z = deep.evaluate(trial)
    if (trial.path !== path || !!z !== !!base) return null
    if (!base) return [0, 0]
    return z.map((v, i) => deep.number(v - base[i]) / width)
  }
  const diagonal = [0, 0, 0, 0]
  for (let i = 0; i < 4; i++) {
    if (!variable[i]) continue
    const offset = [0, 0, 0, 0]
    offset[i] = 1
    const plus = probe(offset)
    offset[i] = -1
    const minus = probe(offset)
    if (!plus || !minus) return null
    for (let j = 0; j < 2; j++) {
      const slope = (plus[j] - minus[j]) / 2
      if (
        !Number.isFinite(slope) ||
        Math.abs(slope) > 1e12 ||
        Math.abs(plus[j] + minus[j]) > tolerance * Math.max(1, Math.abs(slope))
      )
        return null
      matrix[j * 4 + i] = slope
    }
    diagonal[i] = i % 2 ? -1 : 1
  }
  const combined = probe(diagonal)
  if (!combined) return null
  const expected = transform(matrix, diagonal, diagonal.slice(2))
  if (combined.some((v, i) => Math.abs(v - expected[i]) > tolerance * Math.max(1, Math.abs(v)))) return null
  return matrix
}

export function buildLocalModel(deep, x, y) {
  if (!(deep.bound <= 2 ** -9)) return null
  const probeBits = Math.min(46, Math.max(12, Math.floor(-Math.log2(deep.bound)) - 4))
  const radius = Math.max(deep.bound, 2 ** -probeBits)
  const frame = deep.frame(x, y)
  const c = frame.c.map((v) => deep.number(v))
  const orbit = [frame.z.map((v) => deep.number(v))]
  const steps = []
  let converged = false
  let checkpoint, checkpointIndex
  for (; frame.n < deep.task.maxIter; frame.n++) {
    // 設定上限が大きくても、早く脱出・収束する式は GPU に渡せる。
    if (deep.stopped()) return null
    // 固定小数点で周期が確定した自律系は、その周期のヤコビ行列も再利用できる。
    // 初回だけ変数マスクが異なるため、周期の起点は 1 反復目以降に置く。
    if (deep.autonomous && frame.n > 0) {
      if (checkpoint && frame.z[0] === checkpoint[0] && frame.z[1] === checkpoint[1]) {
        const period = frame.n - checkpointIndex
        while (steps.length < deep.task.maxIter) {
          const i = steps.length - period
          steps.push(steps[i])
          orbit.push(orbit[i + 1])
        }
        break
      }
      if ((frame.n & (frame.n + 1)) === 0) {
        checkpoint = frame.z
        checkpointIndex = frame.n
      }
    }
    if (frame.n >= 4096) return null
    frame.path = ''
    const next = deep.evaluate(frame)
    if (next?.some((v) => Math.abs(deep.number(v)) >= 1e19)) return null
    const matrix = linearize(deep, frame, next, frame.path, probeBits)
    if (!matrix) {
      // 一次化できた区間までは差分を使い、分岐や特異点の手前で通常の GPU 反復へ接続する。
      if (deep.allowResume && steps.length) break
      return null
    }
    if (!next) {
      converged = true
      break
    }
    steps.push(matrix)
    frame.z = next
    const point = next.map((v) => deep.number(v))
    orbit.push(point)
    if (point[0] ** 2 + point[1] ** 2 > deep.bailout) break
  }
  const [re, im] = orbit.at(-1)
  const q = re * re + im * im
  const result = converged
    ? [steps.length + 4, 0, re, -im, true]
    : q > deep.bailout
      ? [steps.length + 3, q, re, -im]
      : [2, 0, 0, 0]
  return { x, y, c, orbit, steps, converged, radius, result }
}
