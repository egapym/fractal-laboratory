// 参照の各点で、写像を差分の高次のべき級数で表す。
// ゼータ関数やガンマ関数のように一反復の演算が多い正則な式では、画素が参照から離れても収束半径の内側にいる間、
// 式を計算し直さずに、複素数の積だけで反復を進められる。
import { deltaProgram, kernelProgram } from './customPerturbation.mjs'
import { compileIterationFunction, isAutonomousStep } from './customFunctionParser.mjs'
import { fromNumber, toNumber } from './fxp.mjs'

const SERIES_ORDER = 16
// 一点の行数。先頭の行は使える半径とその逆数、参照点での残差。続いて写像、収束式の残差の順に、係数を二つずつ並べる。
// 残差の値も級数と同じ項数で求める。別に求めた値と足すと、項数の違いの分だけ収束の判定がずれる。
const SERIES_ROWS = 1 + SERIES_ORDER
// 級数の計算が、式を計算し直すより十分に軽くなる演算数。
const HEAVY = 512
// 用意する点の数の上限。
const MAX_POINTS = 4096
// 使う半径の範囲（log2）。これより狭い範囲は、三次までの展開係数で足りる。
const LEAST_RADIUS = -6, MOST_RADIUS = 2
// 省く項と、固定小数点の値との食い違いの許容差。
const TAIL = 2 ** -24, AGREEMENT = 2 ** -20
const MAX_TERMS = 768
// どの分岐を選んでも同じ関数を表す演算だけを使う。値が跳ぶ分岐や折り目は、点の近くの係数では表せない。
const KINDS = new Set(['const', '+', '-', '*', '/', 'max', 'merge', 'hypot', 'exp', 'logr', 'angle', 'powr', 'sin', 'cos', 'sinh', 'cosh'])
const inputsOf = ({ kind, a, b }) => (kind === 'const' ? [] : [a, b].flat().filter((i) => i !== undefined))
const parts = (program) => [program, ...(program.converge ? [program.converge.residual] : [])]
export const readsParameter = ({ ops, output }) => output.some((i) => i === 2 || i === 3) ||
  ops.some((op) => !['index', 'at', 'delay', 'read', 'test'].includes(op.kind) && inputsOf(op).some((i) => i === 2 || i === 3))

/** 級数で進められる式かどうか。still は、c が画面全体で同じ値かどうか。 */
export function hasSeries(program, still) {
  const all = parts(program)
  return all.reduce((sum, { ops }) => sum + ops.length, 0) >= HEAVY &&
    all.every((part) => part.ops.every(({ kind }) => KINDS.has(kind)) && (still || !readsParameter(part)))
}

// 実軸の向きに動かしたときの値を、べき級数のまま演算列に通す。正則な式なら、結果は複素数のべき級数の係数になる。
function makeSeriesEvaluator({ ops, output }) {
  const size = SERIES_ORDER + 1, s = new Float64Array((ops.length + 4) * size)
  const product = (to, p, q) => {
    for (let n = 0; n < size; n++) {
      let sum = 0
      for (let k = 0; k <= n; k++) sum += s[p + k] * s[q + n - k]
      to[n] = sum
    }
  }
  const left = new Float64Array(size), log = new Float64Array(size), x = new Float64Array(size), y = new Float64Array(size)
  const quotient = (at, p, q) => {
    for (let n = 0; n < size; n++) {
      let sum = p[n]
      for (let k = 1; k <= n; k++) sum -= q[k] * s[at + n - k]
      s[at + n] = sum / q[0]
    }
  }
  // y' = x'·y の漸化式。x は配列 from の位置 p から始まる。
  const exponential = (at, from, p) => {
    s[at] = Math.exp(from[p])
    for (let n = 1; n < size; n++) {
      let sum = 0
      for (let k = 1; k <= n; k++) sum += k * from[p + k] * s[at + n - k]
      s[at + n] = sum / n
    }
  }
  const other = new Float64Array(size)
  const wave = (at, p, kind) => {
    const hyperbolic = kind.endsWith('h'), sine = kind.startsWith('sin'), f = hyperbolic ? Math.sinh : Math.sin, g = hyperbolic ? Math.cosh : Math.cos
    s[at] = (sine ? f : g)(s[p])
    other[0] = (sine ? g : f)(s[p])
    // sin と cos は微分で互いに移る。cos の微分だけ符号が変わる。
    const own = hyperbolic || sine ? 1 : -1, back = hyperbolic || !sine ? 1 : -1
    for (let n = 1; n < size; n++) {
      let a = 0, b = 0
      for (let k = 1; k <= n; k++) {
        a += k * s[p + k] * other[n - k]
        b += k * s[p + k] * s[at + n - k]
      }
      s[at + n] = own * a / n
      other[n] = back * b / n
    }
  }
  return (point, c) => {
    s.fill(0, 0, 4 * size)
    ;[...point, ...c].forEach((v, i) => { s[i * size] = v })
    s[1] = 1
    for (let j = 0; j < ops.length; j++) {
      const { kind, a, b } = ops[j], at = (j + 4) * size, p = a * size, q = b * size
      switch (kind) {
        case 'const':
          s.fill(0, at, at + size)
          s[at] = a
          break
        case '+':
          for (let n = 0; n < size; n++) s[at + n] = s[p + n] + s[q + n]
          break
        case '-':
          for (let n = 0; n < size; n++) s[at + n] = s[p + n] - s[q + n]
          break
        case '*':
          product(left, p, q)
          s.set(left, at)
          break
        case '/':
          quotient(at, s.subarray(p, p + size), s.subarray(q, q + size))
          break
        case 'max':
        case 'merge': {
          const from = kind === 'max' ? (s[p] >= s[q] ? p : q) : (s[p] < 0 ? b[0] : b[1]) * size
          s.copyWithin(at, from, from + size)
          break
        }
        case 'hypot':
        case 'logr':
        case 'angle': {
          // 二乗が倍精度の範囲を越えないように、2 の冪で大きさをそろえる。
          const top = 2 ** Math.floor(Math.log2(Math.max(Math.abs(s[p]), Math.abs(s[q]))))
          for (let n = 0; n < size; n++) {
            x[n] = s[p + n] / top
            y[n] = s[q + n] / top
          }
          for (let n = 0; n < size; n++) {
            let sum = 0
            for (let k = 0; k <= n; k++) sum += x[k] * x[n - k] + y[k] * y[n - k]
            left[n] = sum
          }
          if (kind === 'hypot') {
            s[at] = Math.sqrt(left[0])
            for (let n = 1; n < size; n++) {
              let sum = left[n]
              for (let k = 1; k < n; k++) sum -= s[at + k] * s[at + n - k]
              s[at + n] = sum / (2 * s[at])
            }
            for (let n = 0; n < size; n++) s[at + n] *= top
          } else {
            // ln|w| と arg w の微分は、(xx'+yy')/|w|² と (xy'-yx')/|w|²。
            const angle = kind === 'angle'
            s[at] = angle ? Math.atan2(s[q], s[p]) : Math.log(left[0]) / 2 + Math.log(top)
            for (let n = 1; n < size; n++) {
              let sum = 0
              for (let k = 1; k <= n; k++) sum += k * (angle ? x[n - k] * y[k] - y[n - k] * x[k] : x[n - k] * x[k] + y[n - k] * y[k])
              for (let k = 1; k < n; k++) sum -= k * s[at + k] * left[n - k]
              s[at + n] = sum / (n * left[0])
            }
          }
          break
        }
        case 'powr':
          product(log, p, q)
          exponential(at, log, 0)
          break
        case 'exp':
          exponential(at, s, p)
          break
        default:
          wave(at, p, kind)
      }
    }
    return output.map((i) => s.slice(i * size, (i + 1) * size))
  }
}

const sizes = ([re, im]) => Array.from(re, (v, k) => Math.hypot(v, im[k]))
// 省いた項が小さく保たれる最も広い半径。
function radiusOf(list) {
  const fits = (log) => {
    const terms = list.map((v, k) => v * 2 ** (k * log)), most = Math.max(...terms.slice(1))
    return most < Infinity && Math.max(...terms.slice(-2)) <= TAIL * most
  }
  if (!fits(LEAST_RADIUS)) return 0
  let low = LEAST_RADIUS, high = MOST_RADIUS
  if (fits(high)) return 2 ** high
  while (high - low > 0.05) {
    const middle = (low + high) / 2
    if (fits(middle)) low = middle
    else high = middle
  }
  return 2 ** low
}

// 半径の内側で、値の大きさが limit を下回らないことを確かめる。対数の級数で、中心の値からの変化の大きさを押さえる。
function staysAbove(series, radius, limit) {
  const size = SERIES_ORDER + 1, x = new Float64Array(size), y = new Float64Array(size), center = Math.hypot(series[0][0], series[1][0])
  const [re, im] = series.map((list) => list.map((v) => v / center))
  let change = 0, tail = 0
  for (let n = 1; n < size; n++) {
    // n·w0·l_n = n·w_n - Σ k·l_k·w_(n-k)
    let u = n * re[n], v = n * im[n]
    for (let k = 1; k < n; k++) {
      u -= k * (x[k] * re[n - k] - y[k] * im[n - k])
      v -= k * (x[k] * im[n - k] + y[k] * re[n - k])
    }
    x[n] = (u * re[0] + v * im[0]) / n
    y[n] = (v * re[0] - u * im[0]) / n
    tail = Math.max(n > size - 3 ? tail : 0, Math.hypot(x[n], y[n]) * radius ** n)
    change += Math.hypot(x[n], y[n]) * radius ** n
  }
  return tail < 2 ** -6 && center * Math.exp(-change - 1) > limit
}

/**
 * wanted が真を返す反復の級数を並べる。先頭の行は、最初の反復と点の数。
 * 級数の項数は、固定小数点の軌道と合うまで増やす。係数は、半径の縁の一点を固定小数点で計算して確かめる。
 * exact は、収束しない反復でも残差の大きさを使う場合。
 */
export function buildSeries(deep, { orbit, c }, last, wanted, exact) {
  const { precision, task } = deep, { fixed, fixedC } = orbit
  let first = 0, end = Math.min(last, orbit.length - 1)
  while (first < end && !wanted(first)) first++
  while (end > first && !wanted(end - 1)) end--
  if (first >= end || end - first > MAX_POINTS) return null
  let program = kernelProgram(deep.program), evaluators = parts(program).map(makeSeriesEvaluator)
  const values = [first, end - first, 0, 0]
  const move = (z, d) => z.map((v, k) => v + BigInt(Math.round(d[k] * 2 ** 40)) * 2n ** BigInt(precision - 40))
  const direction = [Math.cos(2.4), Math.sin(2.4)]
  let used = 0
  for (let n = first; n < end; n++) {
    if (deep.stopped()) return null
    const row = new Float64Array(4 * SERIES_ROWS)
    values.push(...row)
    if (!wanted(n)) continue
    const next = orbit[n + 1], scale = 1 + Math.hypot(...next)
    let found = evaluators.map((evaluate) => evaluate(orbit[n], c))
    const off = () => Math.hypot(...found[0].map((list, k) => list[0] - next[k]))
    while (program.terms && off() > TAIL * 2 ** -4 * scale && 2 * program.terms <= MAX_TERMS) {
      const longer = deltaProgram(task.iterationFunction, 2 * program.terms)
      if (!longer) break
      program = kernelProgram(longer)
      evaluators = parts(program).map(makeSeriesEvaluator)
      found = evaluators.map((evaluate) => evaluate(orbit[n], c))
    }
    if (!(off() <= AGREEMENT * scale)) continue
    const [step, residual] = found
    let radius = radiusOf(sizes(step))
    // 許容値まで下がらない残差は、参照の値のまま比べても結果が変わらない。
    const plain = !!residual && !exact && radius > 0 && staysAbove(residual, radius, 4 * program.converge.tolerance)
    if (residual && !plain) radius = Math.min(radius, radiusOf(sizes(residual)))
    if (!radius) continue
    // 縁の一点で、級数の値を固定小数点の値と比べる。
    const d = direction.map((v) => Math.round(v * radius * 2 ** 40) / 2 ** 40), moved = deep.evaluate({ z: move(fixed.at(n), d), c: fixedC, n, history: [] })
    if (!moved) continue
    let re = 0, im = 0
    for (let k = SERIES_ORDER; k > 0; k--) {
      re += step[0][k]
      im += step[1][k]
      ;[re, im] = [re * d[0] - im * d[1], re * d[1] + im * d[0]]
    }
    const reached = fixed.at(n + 1), actual = moved.map((v, k) => toNumber(v - reached[k], precision))
    if (!(Math.hypot(re - actual[0], im - actual[1]) <= AGREEMENT * Math.hypot(...actual))) continue
    const at = values.length - row.length
    values[at] = radius
    values[at + 1] = 1 / radius
    if (residual) for (let k = 0; k < 2; k++) values[at + 2 + k] = residual[k][0]
    ;(plain ? [step] : found).forEach(([x, y], j) => {
      for (let k = 1; k <= SERIES_ORDER; k++) {
        const to = at + 4 + j * 2 * SERIES_ORDER + 2 * (k - 1), unit = radius ** k
        values[to] = x[k] * unit
        values[to + 1] = y[k] * unit
      }
    })
    used++
  }
  // covers は、その反復を級数で進められるかどうか。
  return used ? { values, covers: (n) => n >= first && n < end && values[4 + 4 * SERIES_ROWS * (n - first)] > 0 } : null
}

/** 級数を読む WGSL。base は表の中の先頭の行を表す式。 */
export const distantShader = (base) => `
fn seriesRow(m:u32,d:vec2f,e:i32)->u32{
  let base=${base};
  let head=table[base];
  let k=m-u32(head.x);
  if(e>60 || m<u32(head.x) || k>=u32(head.y)){return 0u;}
  let row=base+1u+${SERIES_ROWS}u*k;
  return select(0u,row,length(d)*power(-e)<table[row].x);
}
fn seriesDelta(row:u32,which:u32,d:vec2f)->vec2f{
  let u=d*table[row].y;
  let turned=vec2f(-u.y,u.x);
  var sum=vec2f(0.0);
  for(var k=${SERIES_ORDER / 2}u;k>0u;k--){
    let pair=table[row+${SERIES_ORDER / 2}u*which+k];
    sum=pair.zw+sum.x*u+sum.y*turned;
    sum=pair.xy+sum.x*u+sum.y*turned;
  }
  return sum.x*u+sum.y*turned;
}`

// 倍精度の一反復の誤差は、固定小数点の値と比べて見積もる。始めの EXACT 反復は固定小数点で進め、その後は AUDIT 反復ごとに比べて、最大の誤差に余裕を見込む。
// 始めの反復のずれほど、後の反復で大きく広がる。短い軌道は、すべて固定小数点で求めても時間がかからない。
const EXACT = 64, AUDIT = 32, LEAST_ERROR = 2 ** -48, MARGIN = 8
// 画素の間隔を単位とした、一反復の誤差の上限。周期を探す式では、画角の精度も ROUGH_BITS までに限る。
const ROUGH_SHIFT = 2 ** -10, ROUGH_BITS = 40
// 係数を求める円周上の点の数と、円の半径。
const ROUND = 8, ROUND_RADIUS = 2 ** -6

/**
 * 一反復の演算が多い式の、参照の次の点を倍精度で求める。固定小数点で求めると、参照の計算が描画の時間の大半を占める。
 * 誤差は参照に近い画素すべてに同じずれとして加わるので、画素の間隔より十分に小さい間だけ使い、足りない反復では undefined を返す。
 * 固定小数点の値と合わない式では wrong を立てる。
 */
export function makeRoughStep(deep) {
  const { task, precision } = deep, program = kernelProgram(deep.program)
  // 収束式の終点は根に集まるので、終点の座標も求める描画で使える。
  if (!program?.ops || !deep.rebasable || !isAutonomousStep(task.iterationFunction) || task.closed || (task.readEscapeZ && !program.converge) || !(task.requiredPrecision <= ROUGH_BITS || program.converge) ||
    program.history || program.comparisons || !hasSeries(program, (deep.mask & 3) === 3)) return null
  const step = compileIterationFunction(task.iterationFunction), history = { z: [] }
  let apart = Math.log2(Math.max(...deep.step.map(Math.abs))), worst = LEAST_ERROR
  const rough = {
    wrong: false,
    // この幅より細かい画角では、倍精度で進めた反復の誤差が大きすぎることがある。
    spacing: 2 ** apart,
    // 収束した点には、値の後に印が付く。収束の判定は固定小数点の値に任せる。
    at: (x, y) => {
      const next = step(x, y, rough.c[0], rough.c[1], 1, history)
      return next?.length === 2 ? next : null
    },
    advance(frame, x, y) {
      if (!rough.c) rough.c = frame.c.map((v) => toNumber(v, precision))
      const { n } = frame
      if (!n && program.converge) return undefined
      // 画素の間隔は、写像の微分を掛けて追う。
      const h = 2 ** -16 * (1 + Math.abs(x) + Math.abs(y)), right = rough.at(x + h, y), left = rough.at(x - h, y), before = apart
      apart += right && left ? Math.log2(Math.hypot(right[0] - left[0], right[1] - left[1]) / (2 * h)) : -Infinity
      const next = rough.at(x, y), scale = next ? 1 + Math.hypot(x, y) + Math.hypot(...next) : Infinity, narrow = 2 ** Math.min(before, apart)
      if (!(scale * worst * MARGIN < ROUGH_SHIFT * narrow)) return undefined
      const fixed = next.map((v) => fromNumber(v, precision).bigInt)
      if (n > EXACT && n % AUDIT) return fixed
      const exact = deep.evaluate(frame), error = exact ? Math.hypot(...exact.map((v, k) => toNumber(v - fixed[k], precision))) : Infinity
      worst = Math.max(worst, error / scale)
      // 始めの反復は固定小数点の値で進めているので、見積もりにだけ使う。
      if (n > EXACT && !(error < ROUGH_SHIFT * narrow)) rough.wrong = true
      return exact
    },
  }
  return rough
}

// 参照点での三次までの係数を、まわりの円周上の倍精度の値から求める。
function roundTerms(rough, [x, y], limit) {
  for (let radius = Math.min(ROUND_RADIUS, limit); radius > 2 ** -10; radius /= 4) {
    const values = Array.from({ length: ROUND }, (_, k) => rough.at(x + radius * Math.cos(2 * Math.PI * k / ROUND), y + radius * Math.sin(2 * Math.PI * k / ROUND)))
    if (!values.every((v) => v && Math.hypot(...v) < 1e6)) continue
    const term = (n) => {
      let re = 0, im = 0
      values.forEach(([u, v], k) => {
        const turn = 2 * Math.PI * ((k * n) % ROUND) / ROUND, cos = Math.cos(turn), sin = Math.sin(turn)
        re += u * cos + v * sin
        im += v * cos - u * sin
      })
      return [re / ROUND, im / ROUND]
    }
    const [a, b, c, end, ...noise] = [1, 2, 3, ROUND / 2, ROUND - 2, ROUND - 1].map(term), size = Math.hypot(...a)
    // 高次の項が十分に小さければ、折り返して一次の係数に混ざる項は f32 の丸めより小さい。
    // 正則な式では最後の二つの項はほぼ 0 になり、残る大きさは倍精度の評価の誤差を表す。
    if (!(size > 0 && Math.hypot(...end) < 2 ** -12 * size && noise.every((v) => Math.hypot(...v) < 2 ** -24 * size))) continue
    return [a, b, c].map((list, k) => list.map((v) => v / radius ** (k + 1)))
  }
  return null
}

/** 三次までの展開係数。並びは makeExpansion と同じ。 */
export function roundExpansion(rough, point, limit) {
  const terms = roundTerms(rough, point, limit)
  if (!terms) return null
  const [[p, q], [u, v], [r, s]] = terms
  const groups = [[p, -q, q, p], [0, 0, 0, 0], [2 * u, 2 * v, -4 * v, 4 * u, -2 * u, -2 * v, 0, 0], Array(8).fill(0), [r, s, -3 * s, 3 * r, -3 * r, -3 * s, s, -r]]
  const exponents = groups.map((list) => Math.max(...list.map(Math.abs))).map((top) => (top > 0 ? Math.floor(Math.log2(top)) : -Infinity))
  return { values: groups.flatMap((list, k) => list.map((v) => (v ? v * 2 ** -exponents[k] : 0))), exponents: exponents.map((v, k) => (k === 2 ? v - 1 : v)) }
}

/** 小さい差分の並びを一反復進める。四次の項が無視できる幅 ROUND_STEP まで使える。 */
export const ROUND_STEP = 2 ** -10
export function roundStep(rough, point, [re, im], spare) {
  const terms = roundTerms(rough, point, Infinity)
  if (!terms) return null
  const [[p, q], [u, v], [r, s]] = terms, next = spare ?? [new Float64Array(re.length), new Float64Array(re.length)]
  for (let k = 0; k < re.length; k++) {
    const x = re[k], y = im[k]
    let a = u + r * x - s * y, b = v + r * y + s * x
    ;[a, b] = [p + a * x - b * y, q + a * y + b * x]
    next[0][k] = a * x - b * y
    next[1][k] = a * y + b * x
  }
  return next
}
