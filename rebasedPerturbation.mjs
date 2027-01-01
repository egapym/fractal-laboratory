// 任意の自律式を一本の参照軌道だけで描くための前計算。
// 画素の軌道が参照の始点に近づいたら参照の先頭へ戻す（再基準化）ため、参照の追加や画素別の補正を減らせる。
// 式の名前や形には依存せず、検証済みの実数演算列から微分・有効半径・高精度の中間値を求める。
import { hasAtlas, prepareAtlas } from './formulaAtlas.mjs'
import { sharedStart } from './convergingPeriod.mjs'
import { fixedMath } from './customFixedMath.mjs'
import { referenceValues } from './customDeltaShader.mjs'
import { isAutonomousIteration, isAutonomousStep } from './customFunctionParser.mjs'
import { kernelProgram, makeDeltas, richLimit } from './customPerturbation.mjs'
import { CUBIC_LIMIT, CUBIC_STRIDE, CUBIC_VALUES, cubicStep, describeMap, makeJets, mergeCubic, SETTLED, usesCubic, writeCubic } from './rebasedCubic.mjs'
import { directView } from './cycleProbe.mjs'
import { toNumber } from './fxp.mjs'
import { signed } from './pairedDelta.mjs'
import { fixedPoint, gapAt } from './deepReference.mjs'
import { historyLength, historyPoints, splitPair } from './pairedFloatWgsl.mjs'
import { planHistory } from './rebasedHistory.mjs'
import { isBitmapTrap, summarizeLap, summarizeTrap, trapMargin, trapMeasure, TRAP_TOLERANCE, trapAggregate } from './rebasedTrap.mjs'
import { makeSeries, SERIES_STRIDE, SERIES_VALUES } from './rebasedTrapSeries.mjs'
import { buildSeries, hasSeries, readsParameter, ROUND_STEP, roundExpansion, roundStep } from './referenceSeries.mjs'
import { hasRepeats, makeLabels } from './repeatedPoints.mjs'

// f32 の仮数より 2 ビット粗い相対誤差まで、二次以上の項を省略する。
const TOLERANCE = 2 ** -22
// 一次近似を許す差分の上限。三次以上の項の相対的な寄与も許容誤差の近くに抑える。
const RADIUS_LIMIT = 2 ** -11
// 微分がこれより小さい反復は、f32 の積がアンダーフローする可能性がある。
const TINY_DERIVATIVE = 2 ** -50
// δc がこの指数までなら、同じ程度の大きさの積は f32 の仮数だけで表せる。
const PLAIN_EXPONENT = 96
// 丸め誤差がこの倍率を超えて残る反復は、高精度の中間値か展開係数を使う。
const CANCELLATION = 256
// 丸め誤差がこの画素数を越える参照では、先頭の差分を固定小数点から求める。通常の軌道は 1/50 画素前後に収まる。
const MAX_NOISE = 1 / 4
// 先頭の差分を表す二次式の、検査点での相対誤差の上限と、差分の大きさの上限。
const PREFIX_TOLERANCE = 2 ** -17
const PREFIX_LIMIT = 2 ** -6
// 中間値の表が大きくなり過ぎる参照は従来の経路に任せる。
const MAX_TABLE_VALUES = 2 ** 22
// 参照側の中間値を渡すのは、全反復ぶんがこの組数（vec4f）に収まる場合だけにする。
const MAX_REFERENCE_VALUES = 2 ** 19
// 4 反復より短い区間は、通常の差分計算と比べて得にならない。
export const FIRST_LEVEL = 2
// 周期をまとめる段数の上限。反復回数は倍精度で表せる範囲に収まる。
const MAX_ROUNDS = 1000
// 0 の指数。f32 と i32 のどちらでも整数で表せ、2^24 bit の画角の指数を足し引きしても届かない。
export const NEVER = -(2 ** 28)
// 次の点の成分がこれを越えたら、単精度の範囲の外へ出たとみなす。
export const THROWN = 2 ** 67
// 始点からの距離が、参照との差のこの倍率（log2）より短い点で、始点へ戻ったかどうかを調べる。
export const HOME_GAP = 20
// 参照点の脱出円からの距離がこの幅に収まる反復は、|z|²-R² を渡す。参照から離れたとみなす差分（2^-4）より広く取る。
const RIM = 2 ** -3
// 画素が読まない区間に付ける番号。軌道の長さを越えるので、同じ値の点の番号とは重ならない。
const IDLE_ROW = 2 ** 30
// 高精度の記録が必要だが省いた反復の印。
export const UNRECORDED = 2 ** 100
// 差分の式を省いたカーネルで、参照を離れて進めてよい末尾の反復数と、そのときの差分の下限（log2）。
const LEAN_TAIL = 4, LEAN_SPREAD = -12
// 写像の表がある式で、参照を離れて進めてよい、画素の広がり（log2）。
const ATLAS_SPREAD = -28
// 覚えた写像で進める方が速いので、組の精度で差分の桁が残る範囲で早く参照を離れる。
export const ATLAS_EXPONENT = -20
// 隙間を抜ける点の印。負の値に、係数の位置を 2 倍して足す。
export const GAP_MARK = 2 ** 24
// 一周期の写像の微分を、f32 の組で掛け合わせたときの誤差（2 の冪）。
const SLOPE_NOISE = -38
export const GAP_ROWS = 14

const supported = new Set([
  'const', '+', '-', '*', '/', 'sin', 'cos', 'sinh', 'cosh', 'exp', 'abs', 'max', 'hypot', 'fract', 'test', 'choose',
  'logr', 'angle', 'powr', 'merge',
])
// 特殊関数の展開で長くなった演算列は、シェーダーの大きさで制限する。
const MAX_OPERATIONS = 160
const eligible = new WeakMap()

export function canRebase(program, formula) {
  if (!program?.ops || program.history || program.ops.length > (program.rich ? richLimit(program.terms) : MAX_OPERATIONS)) return false
  let result = eligible.get(program)
  if (result === undefined) {
    // max は分母の下限にだけ使う。右辺が定数でない形は差分式が異なる。
    result = (program.converge ? isAutonomousStep(formula) : isAutonomousIteration(formula)) && program.ops.every(({ kind, b }) =>
      supported.has(kind) && (kind !== 'max' || program.ops[b - 4]?.kind === 'const'))
    eligible.set(program, result)
  }
  return result
}

// 反復番号や、番号だけで決まる添字の履歴を読む式は、参照と同じ反復番号のまま進めれば同じカーネルで描ける。
const historyKinds = new Set(['index', 'at', 'delay', 'read'])
export const isLocked = (program) => program.ops.some(({ kind }) => historyKinds.has(kind))
function canLock(program) {
  return !!program?.ops && !program.dynamic && !program.converge && isLocked(program) &&
    program.ops.length <= (program.rich ? richLimit(program.terms) : MAX_OPERATIONS) &&
    program.ops.every(({ kind, b }) => historyKinds.has(kind) ||
      (supported.has(kind) && (kind !== 'max' || program.ops[b - 4]?.kind === 'const')))
}
export const canShareKernel = (program, formula) => canRebase(program, formula) || canLock(kernelProgram(program))

const clampLog = (value) => (value > 0 ? Math.max(NEVER, Math.log2(value)) : NEVER)

function singularValues(m, o = 0) {
  const a = m[o], b = m[o + 1], c = m[o + 2], d = m[o + 3]
  const p = Math.hypot(a + d, b - c), q = Math.hypot(a - d, b + c)
  return [Math.abs(p - q) / 2, (p + q) / 2]
}

const pairs = new Set(['+', '-', '*', '/', 'max', 'hypot', 'logr', 'angle', 'powr'])
export function parameterOperations(ops) {
  const fixed = [false, false, true, true]
  for (const { kind, a, b } of ops) {
    if (historyKinds.has(kind)) {
      fixed.push(false)
      continue
    }
    const inputs = kind === 'const' ? [] : kind === 'choose' || kind === 'merge' ? [a, ...b] : pairs.has(kind) ? [a, b] : [a]
    fixed.push(inputs.every((i) => fixed[i]))
  }
  return fixed.slice(4)
}

// 一反復の写像が z について正則かどうかを、数点での微分がコーシー・リーマンの関係を満たすことで決める。
const analytic = new WeakMap()
export function isAnalytic(program) {
  if (!analytic.has(program)) {
    const linearize = makeLinearizer(program), signs = [[1, 1], [1, -1], [-1, 1], [-1, -1]]
    analytic.set(program, signs.every(([p, q], i) => {
      const { a } = linearize(p * (0.37 + 0.55 * i), q * (0.53 + 0.21 * i), 0.31, -0.23, 0, 1), size = Math.hypot(...a)
      return Math.hypot(a[0] - a[3], a[1] + a[2]) <= 1e-9 * size
    }))
  }
  return analytic.get(program)
}

// 前の行を写す、同じ点が続く区間の最も短い長さ。
const TWIN_ROWS = 16
// f32 で桁を保って表せる、最も小さい値の目安。
const FAINT = 2 ** -100

// 前進モードの自動微分。二次の剰余、折り返しまでの距離、f32 での桁落ちも同じ順序で伝播する。
// stored があれば、差分の式が読む値を f64 で求めて渡す。GPU で求め直す場合より、値の丸めを大きく許せる。
export function makeLinearizer({ ops, output }, stored = null, plan = null) {
  const slack = stored ? 2 ** -27 : 2 ** -12, cancellation = stored ? 2 ** 27 : CANCELLATION
  const size = ops.length + 4
  const v = new Float64Array(size), h = new Float64Array(size), norm = new Float64Array(size)
  // 値の丸め、微分の丸め（値を正確とした場合とそうでない場合）。単位は f32 の相対誤差。
  const error = new Float64Array(size), added = new Float64Array(size), lost = new Float64Array(size)
  const g = new Float64Array(size * 4)
  for (let i = 0; i < 4; i++) g[i * 5] = 1
  norm[0] = norm[1] = added[0] = added[1] = lost[0] = lost[1] = 1
  const rounding = ops.map(({ kind, a }) => (kind === 'const' && Math.fround(a) !== a ? Math.abs(a) : 0))
  const out = { a: new Float64Array(4), b: new Float64Array(4), large: 0, bend: 0, limit: 0, radius: 0, mode: 0, re: 0, im: 0, value: 0, slope: 0, lost: false, settled: 0 }
  let limit, folded, settled
  // 折り返し・分岐の境界までの余裕を、z の差分だけで使える幅に直す。
  const guard = (i, distance, dc, share = 2 ** -12) => {
    const drift = Math.hypot(g[i * 4 + 2], g[i * 4 + 3]) * dc
    if (drift) settled = Math.min(settled, dc * (SETTLED * distance / drift))
    if (norm[i] === 0 && drift === 0) return
    limit = Math.min(limit, norm[i] ? Math.max(0, distance - 2 * drift) / norm[i] / 2 : distance > 2 * drift ? Infinity : 0)
    // 引き算で桁が落ちた境界は、f32 に丸めた参照値では左右を決められない。
    if (distance < error[i] * share && error[i] > 8 * distance) folded = true
    // 折り目に近すぎる参照は、f32 では 0 になり、左右が残らない。c だけで決まる分岐も、境界の位置がずれる。
    if (distance > 0 && distance < FAINT) folded = true
  }
  // c だけで決まる演算は、同じ参照の間は値も微分も変わらない。最初の一回だけ計算する。
  const constant = [], variable = []
  parameterOperations(ops).forEach((fixed, j) => (fixed ? constant : variable).push(j))
  let known = null
  const pass = (zx, zy, cx, cy, dc, room) => {
    const spread = (i) => (norm[i] + h[i] * room) * room
    v[0] = zx
    v[1] = zy
    v[2] = cx
    v[3] = cy
    for (let i = 0; i < 4; i++) error[i] = Math.abs(v[i])
    limit = Infinity
    folded = false
    settled = Infinity
    if (!(known?.cx === cx && known.cy === cy && known.dc === dc)) {
      evaluate(constant, dc, spread)
      known = { cx, cy, dc, limit, folded, settled }
    }
    limit = known.limit
    folded = known.folded
    settled = known.settled
    evaluate(variable, dc, spread)
    return Math.hypot(h[output[0]], h[output[1]])
  }
  let index = 0, past = null
  const evaluate = (indices, dc, spread) => {
    for (const j of indices) {
      const { kind, a, b } = ops[j]
      const i = j + 4
      // 履歴の点の差分は別に運ぶので、ここでは z と c に対する係数だけを求める。
      if (historyKinds.has(kind)) {
        const n = kind === 'read' ? plan.points[a][index] : kind === 'at' ? a : index - a
        v[i] = kind === 'index' ? index : n >= 0 && n <= index ? past(n)[b] : 0
        error[i] = kind === 'index' ? 0 : Math.abs(v[i])
        continue
      }
      // 値、a と b の微分、二次の剰余、微分係数の丸め。
      let value, dx = 1, dy = 0, bend = 0, slip = 0, two = false, growX = 0, growY = 0
      switch (kind) {
        case 'const':
          v[i] = a
          error[i] = rounding[j]
          continue
        case '+':
        case '-':
          two = true
          dy = kind === '+' ? 1 : -1
          value = v[a] + dy * v[b]
          break
        case '*':
          two = true
          value = v[a] * v[b]
          dx = v[b]
          dy = v[a]
          bend = norm[a] * norm[b]
          growX = spread(b)
          growY = spread(a)
          slip = error[b] * norm[a] + error[a] * norm[b]
          break
        case '/':
          two = true
          value = v[a] / v[b]
          dx = 1 / v[b]
          dy = -value * dx
          bend = (norm[a] + Math.abs(value) * norm[b]) * dx * (norm[b] * dx)
          growY = spread(a) * dx * dx
          slip = (error[a] + Math.abs(value) * error[b]) * Math.abs(dx) * (norm[b] * Math.abs(dx)) + error[b] * Math.abs(dx) * (norm[a] * Math.abs(dx))
          if (norm[b]) limit = Math.min(limit, Math.abs(v[b]) / norm[b] / 4)
          break
        case 'abs':
          guard(a, Math.abs(v[a]), dc, slack)
          value = Math.abs(v[a])
          dx = v[a] >= 0 ? 1 : -1
          break
        case 'max':
          guard(a, Math.abs(v[a] - v[b]), dc)
          value = Math.max(v[a], v[b])
          dx = v[a] >= v[b] ? 1 : 0
          break
        case 'test':
          guard(a, Math.abs(v[a]), dc, slack)
          value = v[a]
          break
        case 'choose':
        case 'merge': {
          const from = v[a] < 0 ? b[0] : b[1]
          v[i] = v[from]
          h[i] = h[from]
          norm[i] = norm[from]
          error[i] = error[from]
          added[i] = added[from]
          lost[i] = lost[from]
          for (let k = 0; k < 4; k++) g[i * 4 + k] = g[from * 4 + k]
          continue
        }
        case 'hypot':
          two = true
          value = Math.hypot(v[a], v[b])
          if (value === 0) {
            limit = dx = 0
          } else {
            dx = v[a] / value
            dy = v[b] / value
            bend = (norm[a] * (norm[a] / value) + norm[b] * (norm[b] / value)) / 2
            slip = (error[a] + error[b]) / value * (norm[a] + norm[b])
            limit = Math.min(limit, value / (4 * Math.hypot(norm[a], norm[b]) + 1e-300))
          }
          break
        case 'fract':
          value = v[a] - Math.floor(v[a])
          guard(a, Math.min(value, 1 - value), dc)
          break
        case 'logr':
        case 'angle': {
          two = true
          const size = v[a] * v[a] + v[b] * v[b]
          if (size === 0) {
            value = limit = dx = 0
            break
          }
          const x = v[a] / size, y = v[b] / size
          if (kind === 'logr') {
            value = Math.log(size) / 2
            dx = x
            dy = y
          } else {
            value = v[b] === 0 ? (v[a] < 0 ? Math.PI : 0) : Math.atan2(v[b], v[a])
            dx = -y
            dy = x
            // 負の実軸をまたぐと 2π 跳ぶ。
            if (v[a] < 0) guard(b, Math.abs(v[b]), dc, slack)
          }
          bend = (norm[a] * norm[a] + norm[b] * norm[b]) / (2 * size)
          growX = growY = Math.hypot(spread(a), spread(b)) / size
          slip = (error[a] + error[b]) / size * (norm[a] + norm[b])
          limit = Math.min(limit, Math.sqrt(size) / (4 * Math.hypot(norm[a], norm[b]) + 1e-300))
          break
        }
        case 'powr': {
          two = true
          const { a: p, b: q } = ops[a - 4]
          if (!v[p] && !v[q]) {
            value = Number(v[b] === 0)
            limit = dx = 0
            break
          }
          value = Math.exp(v[a] * v[b])
          dx = value * v[b]
          dy = value * v[a]
          const change = Math.abs(v[b]) * norm[a] + Math.abs(v[a]) * norm[b]
          bend = value * (0.5 * change * change + norm[a] * norm[b])
          growX = value * (Math.abs(v[b]) * (Math.abs(v[b]) * spread(a) + Math.abs(v[a]) * spread(b)) + spread(b))
          growY = value * (Math.abs(v[a]) * (Math.abs(v[b]) * spread(a) + Math.abs(v[a]) * spread(b)) + spread(a))
          slip = value * (Math.abs(v[b]) * error[a] + Math.abs(v[a]) * error[b]) * change
          limit = Math.min(limit, 1 / (4 * change + 1e-300))
          break
        }
        default: {
          value = Math[kind](v[a])
          dx = kind === 'sin' ? Math.cos(v[a]) : kind === 'cos' ? -Math.sin(v[a]) :
            kind === 'sinh' ? Math.cosh(v[a]) : kind === 'cosh' ? Math.sinh(v[a]) : value
          const curve = kind === 'exp' ? value : kind.endsWith('h') ? Math.cosh(v[a]) : 1
          bend = 0.5 * norm[a] * norm[a] * curve
          growX = curve * spread(a)
          slip = curve * error[a] * norm[a]
        }
      }
      // 高次の項が主になる臨界点では、差分の幅だけ係数を広げて二次の剰余を上から押さえる。
      const px = Math.abs(dx), py = Math.abs(dy)
      v[i] = value
      for (let k = 0; k < 4; k++) g[i * 4 + k] = dx * g[a * 4 + k] + (two ? dy * g[b * 4 + k] : 0)
      norm[i] = Math.hypot(g[i * 4], g[i * 4 + 1])
      h[i] = (px + growX) * h[a] + (two ? (py + growY) * h[b] : 0) + bend
      error[i] = px * error[a] + (two ? py * error[b] : 0) + Math.abs(value)
      added[i] = px * added[a] + (two ? py * added[b] : 0)
      lost[i] = px * lost[a] + (two ? py * lost[b] : 0) + slip
    }
  }
  const linearize = (zx, zy, cx, cy, dc, n = 0, point = null) => {
    index = n
    past = point
    let bend = pass(zx, zy, cx, cy, dc, 0)
    const [re, im] = output
    for (let k = 0; k < 2; k++) {
      out.a[k] = g[re * 4 + k]
      out.a[k + 2] = g[im * 4 + k]
      out.b[k] = g[re * 4 + 2 + k]
      out.b[k + 2] = g[im * 4 + 2 + k]
    }
    const large = singularValues(out.a)[1]
    // 一次式の相対誤差が許容内に収まる最大の差分。
    const reach = TOLERANCE * reachOf(out.a, 0)
    const extra = Math.hypot(lost[re], lost[im]), sum = Math.hypot(added[re], added[im])
    out.radius = Math.min(limit, bend > 0 ? reach / bend : Infinity, RADIUS_LIMIT)
    if (bend * RADIUS_LIMIT <= 4 * reach) {
      bend = pass(zx, zy, cx, cy, dc, out.radius)
      out.radius = Math.min(out.radius, bend > 0 ? reach / bend : out.radius)
    }
    out.large = large
    out.bend = bend
    out.limit = limit
    out.re = v[re]
    out.im = v[im]
    // 0: f32 で足りる。1: 中間値の指数と桁を保つ。2: 微分どうしが打ち消し合う。
    out.mode = sum > CANCELLATION * large ? 2 : folded || extra > cancellation * large ? 1 : 0
    // この反復で値と差分に加わる丸め。中間値を渡す反復では、参照値の丸めは差分に入らない。
    out.value = Math.hypot(error[re], error[im])
    out.slope = out.mode === 1 ? sum : Math.max(sum, extra)
    // f64 でも微分の相対精度が残らない点は、一次式で飛ばさない。
    // 折り返しまでの余裕が、δc の大きさで変わらない上限。
    out.settled = settled
    out.lost = Math.max(extra, sum) > 2 ** 27 * large
    if (out.lost) out.radius = 0
    return out
  }
  // 直前に調べた点の値を、GPU が読む順に書き出す。
  const partner = { sin: Math.cos, cos: Math.sin, sinh: Math.cosh, cosh: Math.sinh }
  linearize.write = (list, target, at) => {
    for (let k = 0; k < list.length; k++) {
      const [i, pair] = list[k], { kind, a } = ops[i - 4]
      target[at + k] = pair ? partner[kind](v[a]) : v[i]
    }
  }
  return linearize
}

// 一次の係数が最も縮む方向でも、省いた項が許容誤差に収まるように測る。階数の落ちた写像では大きい方向も考慮する。
export function reachOf(m, offset) {
  const [small, large] = singularValues(m, offset)
  return Math.max(small, large / 64)
}

function normalize(m, offset, exponent) {
  const peak = Math.max(Math.abs(m[offset]), Math.abs(m[offset + 1]), Math.abs(m[offset + 2]), Math.abs(m[offset + 3]))
  if (!(peak > 0)) return NEVER
  const shift = Math.floor(Math.log2(peak))
  // 倍精度の範囲の下限に近い値では、そろえる倍率が無限大になるので、二度に分ける。
  if (shift < -1000) {
    for (let k = 0; k < 4; k++) m[offset + k] *= 2 ** 500
    return normalize(m, offset, exponent - 500)
  }
  const scale = 2 ** -shift
  for (let k = 0; k < 4; k++) m[offset + k] *= scale
  return exponent + shift
}

// room は、δc を何倍にしても値が変わらないか。いまの δc で既に影響があれば、次の画角では必ず求め直す。
// 倍精度で 0 になる小さな δc からでも正しく広げられるように、一度に認める倍率を抑える。
const settledLimit = (room, logDc) => (room >= 1 ? logDc + Math.min(64, Math.log2(room)) : -Infinity)

// 三次式を使える差分の下限は、画角ごとに δc の大きさから求める。floors は、いまの δc で求めた二つの下限。
function keepFloor(level, i, floors, logDc) {
  level.floors[2 * i] = Math.log2(floors[0]) - 2 * logDc
  level.floors[2 * i + 1] = Math.log2(floors[1]) - logDc
}
function renewFloor({ cubic, floors }, i, logDc) {
  const at = i * CUBIC_VALUES + 22
  if (cubic?.[at] > NEVER) cubic[at + 1] = Math.max(NEVER, Math.min(floors[2 * i] + 2 * logDc, floors[2 * i + 1] + logDc))
}

function makeLevel(length, cubic, series) {
  return {
    m: new Float64Array(length * 8),
    e: new Float64Array(length * 3),
    cubic: cubic && new Float64Array(length * CUBIC_VALUES).fill(NEVER),
    series: series && new Float64Array(length * SERIES_VALUES),
  }
}

function copyRow({ m, e, cubic }, from, to) {
  for (let k = 0; k < 8; k++) m[8 * to + k] = m[8 * from + k]
  for (let k = 0; k < 3; k++) e[3 * to + k] = e[3 * from + k]
  if (cubic) for (let k = 0; k < CUBIC_VALUES; k++) cubic[CUBIC_VALUES * to + k] = cubic[CUBIC_VALUES * from + k]
}

function clearNode({ m, e, cubic, series }, i) {
  m.fill(0, i * 8, i * 8 + 8)
  e.fill(0, i * 3, i * 3 + 3)
  cubic?.fill(NEVER, i * CUBIC_VALUES, (i + 1) * CUBIC_VALUES)
  series?.fill(0, i * SERIES_VALUES, (i + 1) * SERIES_VALUES)
}

// 隣り合う二つの区間を一つずつ合成し、長さが倍の段を作る。係数の指数は仮数と分けるため、長い区間でもあふれない。
// split は、前後の区間をつなげない境目の番号。kept は前のフレームで求めた段。元の区間が変わっていない所は、そのまま使う。
function mergeLevel(level, length, l, logDc, series, moved, split = -1, frames = null) {
    const kept = frames?.level(l), next = kept ?? makeLevel(length, level.cubic, series)
    // 持ち越す段では、画角ごとに変わる δc の単位を係数に含めず、narrow で補う。
    const unit = kept ? 0 : 1 - logDc, narrow = kept ? 2 ** (logDc - 1) : 1
    const s = level.m, t = level.e, o = next.m
    let usable = false
    // 同じ番号の区間どうしの合成は同じ結果になるので、前に求めた区間を写す。
    const from = level.ids && !series && !kept ? level.ids : null, label = from && makeLabels(), first = [], ids = from && new Int32Array(length).fill(-1)
    for (let i = 0; i < length; i++) {
      if (kept) {
        const newest = Math.max(level.when[2 * i], level.when[2 * i + 1])
        if (kept.when[i] >= newest && logDc <= kept.settled[i]) {
          renewFloor(kept, i, logDc)
          usable ||= kept.e[i * 3 + 2] > NEVER || !!kept.cubic && kept.cubic[i * CUBIC_VALUES + 22] > NEVER
          continue
        }
        clearNode(kept, i)
        kept.when[i] = frames.turn
      }
      if (i === split) {
        next.e[i * 3 + 2] = NEVER
        continue
      }
      if (from && from[2 * i] >= 0 && from[2 * i + 1] >= 0) {
        const id = ids[i] = label(from[2 * i], from[2 * i + 1])
        if (id >= 0) {
          if (first[id] >= 0) {
            copyRow(next, first[id], i)
            continue
          }
          first[id] = i
        }
      }
      const x = i * 16, y = x + 8, z = i * 8, p = i * 6, q = p + 3
      let radius = NEVER, room = Infinity
      if (t[p + 2] > NEVER && t[q + 2] > NEVER) {
        const ax = singularValues(s, x)[1], bx = singularValues(s, x + 4)[1]
        // 後半に入る差分 |A||d|+|B||δc| が、後半の許容幅を越えない最大の入力を求める。
        const spent = clampLog(bx) + t[p + 1] + logDc
        room = SETTLED * 2 ** (t[q + 2] - spent)
        if (spent < t[q + 2] - 1e-6)
          radius = Math.min(t[p + 2], t[q + 2] + Math.log2(1 - 2 ** (spent - t[q + 2])) - clampLog(ax) - t[p])
      }
      next.e[i * 3 + 2] = Math.max(NEVER, radius)
      // 使えない区間は、それを含む長い区間も使えない。係数の合成も省ける。
      const before = i * 2 * CUBIC_VALUES, after = before + CUBIC_VALUES
      const bent = level.cubic && level.cubic[before + 22] > NEVER && level.cubic[after + 22] > NEVER
      if (kept) kept.settled[i] = settledLimit(room, logDc)
      if (!(radius > NEVER) && !bent) continue
      for (let r = 0; r < 4; r += 2) for (let c = 0; c < 2; c++)
        o[z + r + c] = s[y + r] * s[x + c] + s[y + r + 1] * s[x + 2 + c]
      next.e[i * 3] = normalize(o, z, t[p] + t[q])
      const map = bent && describeMap(level.cubic, before, { m: s, x, ka: t[p], kb: t[p + 1], exponent: unit, narrow, still: logDc === NEVER })
      const curved = !!map && mergeCubic(map, after, next.cubic, i * CUBIC_VALUES, {
        y, reaches: [reachOf(s, x), reachOf(s, y), reachOf(o, z)], shift: next.e[i * 3] - t[p] - t[q],
      })
      if (kept && map) {
        kept.settled[i] = settledLimit(Math.min(room, map.room), logDc)
        keepFloor(kept, i, map.floors, logDc)
      }
      if (curved && series) {
        const at = i * 2 * SERIES_VALUES
        series.pull(level.series, at + SERIES_VALUES, map, moved)
        series.combine(level.series, at, moved, next.series, i * SERIES_VALUES, 1 << (l - 1))
      }
      usable ||= radius > NEVER || curved
      const carry = t[q] + t[p + 1], own = t[q + 1], top = Math.max(carry, own)
      const f = 2 ** (carry - top), k = 2 ** (own - top)
      for (let r = 0; r < 4; r += 2) for (let c = 0; c < 2; c++)
        o[z + 4 + r + c] = f * (s[y + r] * s[x + 4 + c] + s[y + r + 1] * s[x + 6 + c]) + k * s[y + 4 + r + c]
      next.e[i * 3 + 1] = normalize(o, z + 4, top)
    }
    return { ...next, length, usable, ids }
}

// 1 反復目以降を 2 の冪の長さで合成する。
// steps.cubic があれば同じ区間の三次式も、series があれば区間内の軌道配色の集計も合成する。
// join は、参照が周期点へ乗り換わる点の番号。そこをまたぐ区間は作らない。
// kept は、使える区間がなくても最初の段を残す場合。表の有無が変わると、シェーダーを作り直すことになる。
function buildTable(steps, count, logDc, series, join, kept = false, carry = null) {
  const levels = [], moved = new Float64Array(SERIES_VALUES)
  let level = steps, length = count
  for (let l = 1; length >= 2; l++) {
    length >>= 1
    const middle = (join - 1) / 2 ** l
    level = mergeLevel(level, length, l, logDc, series, moved, middle % 1 === 0.5 ? Math.floor(middle) : -1, carry)
    if (!level.usable && !(kept && l <= FIRST_LEVEL)) break
    if (l >= FIRST_LEVEL) levels.push(level)
  }
  return levels
}

// 参照の一周期を 2^k 回まとめた写像を、反復の上限に届くまで倍々に合成する。
function buildLadder(steps, { junction: join, cycle, turn }, logDc, maxIter) {
  const pair = { m: new Float64Array(16), e: new Float64Array(6), cubic: steps.cubic && new Float64Array(2 * CUBIC_VALUES) }
  const put = (from, i, slot) => {
    for (let k = 0; k < 8; k++) pair.m[slot * 8 + k] = from.m[i * 8 + k]
    for (let k = 0; k < 3; k++) pair.e[slot * 3 + k] = from.e[i * 3 + k]
    if (pair.cubic) for (let k = 0; k < CUBIC_VALUES; k++) pair.cubic[slot * CUBIC_VALUES + k] = from.cubic[i * CUBIC_VALUES + k]
  }
  // 乗数と 1 の差は、足した後の値からは読めないほど小さくなる。差のまま倍にし、桁が残る大きさになるまで係数へ書き戻す。
  let n = turn.m.slice(), e = turn.e
  const correct = (level) => {
    const unit = e > -1000 ? 2 ** e : 0, size = Math.max(...n.map(Math.abs)) * unit
    if (!(size < 2 ** -20)) return false
    for (let k = 0; k < 4; k++) level.m[k] = n[k] * unit + (k % 3 ? 0 : 1)
    level.e[0] = normalize(level.m, 0, 0)
    const [p, q, r, s] = n
    n = [2 * p + unit * (p * p + q * r), 2 * q + unit * q * (p + s), 2 * r + unit * r * (p + s), 2 * s + unit * (s * s + q * r)]
    const shift = Math.floor(Math.log2(Math.max(...n.map(Math.abs), 2 ** -1000)))
    n = n.map((v) => v * 2 ** -shift)
    e += shift
    return true
  }
  put(steps, join - 1, 0)
  let level = { m: pair.m.slice(0, 8), e: pair.e.slice(0, 3), cubic: pair.cubic?.slice(0, CUBIC_VALUES) }
  for (let k = 1; k < cycle; k++) {
    put(steps, join - 1 + k, 1)
    level = mergeLevel(pair, 1, 1, logDc, null, null)
    // 一周期をまとめて進めない周期には、選ばれない段を一つだけ置く。画素は短い区間を継いで一周期を繰り返す。
    if (!level.usable) return { m: Array(8).fill(0), e: [0, 0, NEVER], cubic: pair.cubic && Array(CUBIC_VALUES).fill(NEVER), length: 1 }
    put(level, 0, 0)
  }
  const rounds = Math.min(MAX_ROUNDS, Math.floor(Math.log2(maxIter / cycle)))
  const all = { m: [], e: [], cubic: pair.cubic && [], length: 0 }
  let near = correct(level)
  for (let j = 0; j <= rounds; j++) {
    for (const key of ['m', 'e', 'cubic']) if (all[key]) for (const value of level[key]) all[key].push(value)
    all.length++
    put(level, 0, 0)
    put(level, 0, 1)
    level = mergeLevel(pair, 1, 1, logDc, null, null)
    if (!level.usable) break
    near &&= correct(level)
  }
  return all
}

// 周回をまとめた参照（coiledOrbit.mjs）の、まとめた部分の写像。全部の周回をまとめた段、2^k 周をまとめた段（長い順）と並べる。
// 途中で参照から離れる画素は、長い段から順に選んで、離れる直前の周回まで進む。last の周回をまとめた段は最後に置く。
function buildCoil(steps, { at, cycle, rounds, last }, logDc) {
  const turns = buildLadder(steps, { junction: at + 1, cycle, turn: { m: [1, 0, 0, 1], e: 0 } }, logDc, cycle * rounds)
  const pick = (i) => ({ m: turns.m.slice(8 * i, 8 * i + 8), e: turns.e.slice(3 * i, 3 * i + 3), cubic: turns.cubic?.slice(CUBIC_VALUES * i, CUBIC_VALUES * (i + 1)) })
  const keys = ['m', 'e', 'cubic'].filter((key) => turns[key]), all = { m: [], e: [], cubic: turns.cubic && [], length: 0 }
  const add = (level) => {
    for (const key of keys) for (const value of level[key]) all[key].push(value)
    all.length++
  }
  const gather = (rounds) => {
    let whole = null
    for (let k = 0; k < turns.length; k++) if (Math.floor(rounds / 2 ** k) % 2) {
      const next = pick(k)
      whole = whole ? mergeLevel(Object.fromEntries(keys.map((key) => [key, Float64Array.from([...whole[key], ...next[key]])])), 1, 1, logDc, null, null) : next
    }
    // 途中までの段しか作れなければ、全部の周回をまとめた段は選ばせない。
    if (whole && turns.length <= Math.floor(Math.log2(rounds))) whole.e[2] = NEVER
    return whole ?? { ...pick(0), e: [0, 0, NEVER] }
  }
  add(gather(rounds))
  for (let k = turns.length - 1; k >= 0; k--) add(pick(k))
  if (last) add(gather(last.rounds))
  return all
}
// まとめた周回による、画素の差の変化。一周期の写像を倍々に合成し、係数の指数を分けて持つ。
function coilGap({ at, cycle, rounds }, step) {
  const pack = (m, e) => {
    const shift = Math.floor(Math.log2(Math.max(...m.map(Math.abs)))), by = 2 ** -shift
    return Number.isFinite(shift) ? { m: m.map((v) => v * by), e: e + shift } : { m, e: 0 }
  }
  const times = (a, b) => [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3]]
  // 前の写像 p の後に q を続ける。
  const join = (p, q) => {
    const moved = times(q.a.m, p.b.m), e = q.a.e + p.b.e, top = Math.max(e, q.b.e), [u, v] = [e, q.b.e].map((k) => 2 ** Math.max(-1000, k - top))
    return { a: pack(times(q.a.m, p.a.m), q.a.e + p.a.e), b: pack(moved.map((w, i) => w * u + q.b.m[i] * v), top) }
  }
  let one = null, whole = null
  for (let k = 1; k <= cycle; k++) {
    const { a, b } = step(at + k), next = { a: pack(a.slice(), 0), b: pack(b.slice(), 0) }
    one = one ? join(one, next) : next
  }
  for (let left = rounds; left; left = Math.floor(left / 2)) {
    if (left % 2) whole = whole ? join(whole, one) : one
    one = join(one, one)
  }
  return { across: whole.a.m, lift: whole.a.e, shear: whole.b }
}

// 固定小数点の値を、f32 に収まる仮数と 2 の指数に分ける。
export function extended(value, precision) {
  if (value === 0n) return [0, NEVER]
  const size = (value < 0n ? -value : value).toString(16).length * 4
  const shift = Math.max(0, size - 60)
  const top = Number(value >> BigInt(shift)), k = Math.floor(Math.log2(Math.abs(top)))
  return [top / 2 ** k, k + shift - precision]
}

// 臨界点・折り返しの近くだけ、全演算の値を固定小数点で求めて仮数と指数に分ける。
export function makeRecorder({ ops }, precision, plan, split = extended, quick = false) {
  const m = fixedMath(precision, null, quick), f = m.functions
  const constants = ops.map(({ kind, a }) => (kind === 'const' ? m.literal(a) : 0n))
  const zero = [0, NEVER]
  const run = (z, c, n, past) => {
    const v = (run.values = [...z, ...c])
    // 0 に近い入力も f32 で消えないよう、中間値の前に座標と定数の仮数・指数を置く。
    const record = v.flatMap((value) => split(value, precision))
    for (let j = 0; j < ops.length; j++) {
      const { kind, a, b } = ops[j]
      let value, other
      switch (kind) {
        case 'const':
          value = constants[j]
          break
        case 'index':
          value = m.integer(n)
          break
        case 'read':
        case 'at':
        case 'delay': {
          const k = kind === 'read' ? plan.points[a][n] : kind === 'at' ? a : n - a
          value = k >= 0 && k <= n ? past[k][b] : 0n
          break
        }
        case '+':
          value = v[a] + v[b]
          break
        case '-':
          value = v[a] - v[b]
          break
        case '*':
          value = m.mul(v[a], v[b])
          break
        case '/':
          value = v[b] === 0n ? 0n : (v[a] << BigInt(precision)) / v[b]
          break
        case 'abs':
          value = m.abs(v[a])
          break
        case 'max':
          value = v[a] > v[b] ? v[a] : v[b]
          other = v[a] - v[b]
          break
        case 'hypot':
          value = f.complexAbs([v[a], v[b]])
          break
        case 'fract':
          value = f.complexFract([v[a]])[0]
          other = m.literal(1) - value
          break
        case 'test':
          value = v[a]
          break
        case 'choose':
          value = v[a] < 0n ? v[b[0]] : v[b[1]]
          other = v[b[1]] - v[b[0]]
          break
        case 'merge':
          value = v[a] < 0n ? v[b[0]] : v[b[1]]
          break
        case 'exp':
          value = f['Math.exp'](v[a])
          break
        case 'logr':
          value = v[a] || v[b] ? f.complexLog([v[a], v[b]])[0] : 0n
          break
        case 'angle':
          value = f.complexArg([v[a], v[b]])
          break
        case 'powr': {
          const { a: p, b: q } = ops[a - 4]
          value = v[p] || v[q] ? f['Math.exp'](m.mul(v[a], v[b])) : v[b] ? 0n : m.unit
          break
        }
        case 'sin':
        case 'cos':
          value = f[`Math.${kind}`](v[a])
          other = f[kind === 'sin' ? 'Math.cos' : 'Math.sin'](v[a])
          break
        default:
          value = f[`Math.${kind}`](v[a])
          other = f[kind === 'sinh' ? 'Math.cosh' : 'Math.sinh'](v[a])
      }
      v.push(value)
      record.push(...split(value, precision), ...(other === undefined ? zero : split(other, precision)))
    }
    return record
  }
  return run
}

// これより小さい微分は、倍精度の範囲の下に消えたかもしれない（2 の冪）。
const LEAST_SLOPE = -900
// 固定小数点で求め直した微分の、一反復ごとの割合の上限と、始めから許す回数。
const REFINED_SHARE = 1 / 256, REFINED_FREE = 16
// 差分の両側の違いが、差分のこの割合（2 の冪）を超えれば、折り目の上とみなす。
const ONE_SIDED = -20

// 値の符号で左右が分かれる演算。
const foldKinds = new Set(['abs', 'max', 'test'])
const recorders = new WeakMap()
// 固定小数点の差分で求めた、z と c での微分。仮数の組と 2 の指数に分ける。折り目の上では null を返す。
function exactSlope(program, z, c, bits, n) {
  let known = recorders.get(program)
  if (!known) recorders.set(program, known = new Map())
  // 刻みは点の最後の桁より小さくし、差に 60 桁ほど残す。
  const wide = 2 * bits + 128, step = 1n << BigInt(bits + 64), raise = (v) => v << BigInt(bits + 128)
  let record = known.get(wide)
  if (!record) known.set(wide, record = makeRecorder(program, wide, null, extended, true))
  if (known.size > 32) known.delete(known.keys().next().value)
  const from = [...z, ...c].map(raise), analytic = isAnalytic(program)
  const at = (k, by) => {
    const moved = from.slice()
    if (by) moved[k] += by
    record(moved.slice(0, 2), moved.slice(2), n, null)
    return program.output.map((i) => record.values[i])
  }
  const middle = analytic ? null : at(0, 0n)
  const slope = (first) => {
    const columns = []
    for (let k = first; k < first + (analytic ? 1 : 2); k++) {
      const up = at(k, step), down = at(k, -step), column = up.map((v, i) => v - down[i])
      if (middle) {
        const apart = Math.max(...up.map((v, i) => extended(v + down[i] - 2n * middle[i], wide)[1]))
        if (apart > ONE_SIDED + Math.max(...column.map((v) => extended(v, wide)[1]))) return null
      }
      columns.push(column)
    }
    if (analytic) columns.push([-columns[0][1], columns[0][0]])
    // 刻みの二倍で割る。
    const parts = [columns[0][0], columns[1][0], columns[0][1], columns[1][1]].map((v) => extended(v, wide)), top = Math.max(...parts.map(([v, k]) => (v ? k : NEVER)))
    return { m: Float64Array.from(parts, ([v, k]) => (v ? v * 2 ** Math.max(-1000, k - top) : 0)), e: top === NEVER ? NEVER : top + bits + 63 }
  }
  const a = slope(0), b = a && slope(2)
  return b && { a, b }
}

/**
 * 一反復の微分を返す関数を作る。倍精度で足りる点では makeLinearizer の結果をそのまま返す。
 * 臨界点へ倍精度の範囲より近づいた点と、桁が打ち消し合う点だけ、固定小数点の点から求め直し、a の指数を shift に分ける。
 * exact は、その点と c と小数部の桁数を返す。求め直せなければ lost を立てる。cancelled は、桁が打ち消し合う点を表す。
 */
export function makeSlopes(program, linearize = makeLinearizer(program)) {
  const usable = !program.history && !program.special && !program.converge, folds = program.ops.some(({ kind }) => foldKinds.has(kind))
  let count = 0
  return (x, y, cx, cy, n, spread, exact) => {
    // 折り目の左右は、倍精度では 0 に消える座標の符号で決まる。
    if (n && folds && (!x || !y)) [x, y] = exact()[0].map((v, i) => [x, y][i] || (v ? signed(0, v < 0n) : 0))
    const step = linearize(x, y, cx, cy, 0, n)
    // これまでの微分が 0 なら、z での微分は使わない。
    if (!n && !spread.m.some(Boolean)) return step.lost ? { ...step, lost: false } : step
    if (!step.lost && !(step.large < 2 ** LEAST_SLOPE && spread.large > -LEAST_SLOPE - 60)) return step
    if (!usable || count > REFINED_FREE + n * REFINED_SHARE) return { ...step, lost: true }
    count++
    const [z, c, bits] = exact(), found = exactSlope(program, z, c, bits, n)
    if (!found) return { ...step, lost: true }
    const { a, b } = found, depth = Math.log2(Math.max(...a.m.map(Math.abs))) + a.e, unit = b.e === NEVER ? 0 : 2 ** b.e
    // z での微分がちょうど 0 なら、c での微分から始め直す。
    return { ...step, a: a.m, b: b.m.map((v) => v * unit), shift: a.e === NEVER ? -spread.exponent : a.e, large: 0, depth: a.e === NEVER ? NEVER : depth, cancelled: step.mode === 2, mode: 2, lost: false }
  }
}

// 実軸に沿って並ぶ 5 点の値から四次の多項式を決め、確認用の二点（i と 1+i）で合えば、軸の外の点の値を返す。
// 三次の係数が f32 の計算に影響しない程度まで合うことを求める。step は点の間隔の log2 の符号を変えたもの。
function holomorphicPoints(line, checks, step) {
  const s = BigInt(step), [a, b, o, c, d] = line
  // 24 倍した係数。割り算の丸めを最後の一回だけにする。
  const terms = [0, 1].map((k) => [
    2n * (a[k] - 8n * b[k] + 8n * c[k] - d[k]), 16n * (b[k] + c[k]) - 30n * o[k] - a[k] - d[k],
    2n * (d[k] - a[k]) + 4n * (b[k] - c[k]), a[k] + d[k] - 4n * (b[k] + c[k]) + 6n * o[k],
  ])
  const value = (x, y) => {
    let re = 0n, im = 0n, u = 1n, v = 0n
    for (let j = 0; j < 4; j++) {
      ;[u, v] = [u * x - v * y, u * y + v * x]
      const p = terms[0][j], q = terms[1][j]
      re += p * u - q * v
      im += p * v + q * u
    }
    return [o[0] + re / 24n, o[1] + im / 24n]
  }
  const size = (j) => terms.reduce((sum, list) => sum + (list[j] < 0n ? -list[j] : list[j]), 0n)
  const allowed = 2n + ((size(0) >> (2n * s + 6n)) + (size(1) >> (s + 12n)) + (size(2) >> 8n)) / 24n
  const near = ([x, y], [u, v]) => x - u <= allowed && u - x <= allowed && y - v <= allowed && v - y <= allowed
  const n = value(0n, 1n), ne = value(1n, 1n)
  if (!near(n, checks[0]) || !near(ne, checks[1])) return null
  return [n, ne, value(0n, -1n), value(0n, 2n), value(0n, -2n), value(-1n, -1n), value(1n, -1n), value(-1n, 1n)]
}

// 微分どうしが打ち消し合う点では、固定小数点の差分商から三次までの展開係数を求める。
// moving は、式が c を読むかどうか。
function makeExpansion(evaluate, precision, mask, moving) {
  // 刻みの三乗が評価器の丸めより十分大きく、二乗が f32 の桁より十分小さくなる幅にする。
  const s = Math.floor(precision / 6), step = 1n << BigInt(precision - s)
  return (z, c, limit, iteration) => {
    const at = (x, y, u = 0, w = 0) => {
      const point = evaluate({
        z: [z[0] + step * BigInt(x), z[1] + step * BigInt(y)],
        c: [c[0] + step * BigInt(u), c[1] + step * BigInt(w)],
        n: iteration,
        history: [],
      })
      if (!point) throw new RangeError('expansion')
      return point
    }
    const o = at(0, 0)
    const e = at(1, 0), w = at(-1, 0), ee = at(2, 0), ww = at(-2, 0), checks = [at(0, 1), at(1, 1)]
    // 正則な写像なら、実軸の向きの差分だけで他の点の値も決まる。軸上と斜めの二点で確かめ、合わなければ全部の点を計算する。
    const [n, ne, t, nn, tt, sw, se, nw] = holomorphicPoints([ww, w, o, e, ee], checks, s) ??
      [...checks, ...[[0, -1], [0, 2], [0, -2], [-1, -1], [1, -1], [-1, 1]].map(([x, y]) => at(x, y))]
    const none = [0n, 0n]
    const parameter = [[1, 0], [0, 1]].map(([p, q], i) => {
      if (!moving || mask & (1 << i)) return { b: none, m: [none, none] }
      const up = at(0, 0, p, q), down = at(0, 0, -p, -q)
      return {
        b: [0, 1].map((k) => (up[k] - down[k]) / 2n),
        m: [[1, 0, e], [0, 1, n]].map(([x, y, side]) => {
          const both = at(x, y, p, q)
          return [0, 1].map((k) => both[k] - side[k] - up[k] + o[k])
        }),
      }
    })
    // 係数の組ごとに指数を一つ使う。order は差分商の分母に掛かる刻みの次数。
    const values = [], exponents = []
    const group = (list, order) => {
      const parts = list.map((value) => extended(value, precision))
      const top = Math.max(...parts.map(([, k]) => k))
      values.push(...parts.map(([m, k]) => m * 2 ** Math.max(-200, k - top)))
      exponents.push(top === NEVER ? NEVER : top + order * s)
    }
    const third = [0, 1].map((k) => [
      (ee[k] - 2n * e[k] + 2n * w[k] - ww[k]) / 2n,
      (ne[k] + nw[k] - 2n * n[k] - se[k] - sw[k] + 2n * t[k]) / 2n,
      (ne[k] + se[k] - 2n * e[k] - nw[k] - sw[k] + 2n * w[k]) / 2n,
      (nn[k] - 2n * n[k] + 2n * t[k] - tt[k]) / 2n,
    ])
    group([0, 1].flatMap((k) => [(e[k] - w[k]) / 2n - third[k][0] / 6n, (n[k] - t[k]) / 2n - third[k][3] / 6n]), 1)
    group([0, 1].flatMap((k) => parameter.map(({ b }) => b[k])), 1)
    // d の二次形式 xx/2·x²+xy·xy+yy/2·y²。GPU では列ごとに読む。
    group([
      e[0] + w[0] - 2n * o[0], e[1] + w[1] - 2n * o[1],
      (ne[0] - se[0] - nw[0] + sw[0]) / 2n, (ne[1] - se[1] - nw[1] + sw[1]) / 2n,
      n[0] + t[0] - 2n * o[0], n[1] + t[1] - 2n * o[1], 0n, 0n,
    ], 2)
    exponents[2] = exponents[2] === NEVER ? NEVER : exponents[2] - 1
    group(parameter.flatMap(({ m }) => m.flat()), 2)
    // xxx/6, xxy/2, xyy/2, yyy/6。
    group([0, 1, 2, 3].flatMap((i) => [0, 1].map((k) => third[k][i] / (i % 3 ? 2n : 6n))), 3)
    return [...values, ...exponents, clampLog(Math.min(2 ** -9, limit)), 0, 0]
  }
}

// 初期差分から現在の差分への写像を、2 の指数を分けて進める。
// 隣の画素まで参照から離れたかどうかと、画面全体がまだ参照に重なっているかどうかの見積もりだけに使う。
function makeGrowth(parameterFixed) {
  // 毎反復呼ぶので、配列を作り直さない。
  let g0 = Number(parameterFixed), g1 = 0, g2 = 0, g3 = g0, exponent = 0
  // 係数の指数を分けて持つ写像 m·2^p, n·2^q で、何反復ぶんかをまとめて進める。
  grow.compose = (m, p, n, q) => {
    const { mean, peak } = grow(m, n, q - p)
    exponent += p
    return { mean: mean + p, peak: peak + p }
  }
  return grow
  function grow(m, n, shift = 0) {
    const lift = Math.max(0, shift - exponent)
    if (lift) {
      const scale = 2 ** -lift
      g0 *= scale
      g1 *= scale
      g2 *= scale
      g3 *= scale
      exponent += lift
    }
    const k = parameterFixed ? 0 : 2 ** (shift - exponent)
    const a = m[0] * g0 + m[1] * g2 + k * n[0], b = m[0] * g1 + m[1] * g3 + k * n[1]
    const c = m[2] * g0 + m[3] * g2 + k * n[2], d = m[2] * g1 + m[3] * g3 + k * n[3]
    const peak = Math.max(Math.abs(a), Math.abs(b), Math.abs(c), Math.abs(d))
    if (!(peak > 0 && peak < Infinity)) return { mean: NEVER, peak: peak > 0 ? Infinity : NEVER }
    const move = Math.floor(Math.log2(peak)), scale = 2 ** -move
    g0 = a * scale
    g1 = b * scale
    g2 = c * scale
    g3 = d * scale
    exponent += move
    return { mean: exponent + clampLog(Math.abs(g0 * g3 - g1 * g2)) / 2, peak: exponent + 2 }
  }
}

// 反復番号で変わる写像では、不安定になっていく点を軌道がなぞり、画素間の差は小さいまま丸め誤差だけが育つことがある。
// 各反復で加わる誤差の共分散を参照の微分で進め、画素間の差に対する比を求める。通常の混沌とした軌道では差も同じだけ育つ。
const varies = (program) => program.ops.some(({ kind }) => kind === 'index')
function makeNoise(parameterFixed) {
  let g = parameterFixed ? [1, 0, 0, 1] : [0, 0, 0, 0], p = [0, 0, 0], unit = 1
  return ([a, b, c, d], [q, r, s, t], relative, absolute) => {
    const k = parameterFixed ? 0 : unit
    const own = (relative * Math.hypot(...g)) ** 2 + (absolute * unit) ** 2
    g = [a * g[0] + b * g[2] + k * q, a * g[1] + b * g[3] + k * r, c * g[0] + d * g[2] + k * s, c * g[1] + d * g[3] + k * t]
    p = [
      a * a * p[0] + 2 * a * b * p[1] + b * b * p[2] + own,
      a * c * p[0] + (a * d + b * c) * p[1] + b * d * p[2],
      c * c * p[0] + 2 * c * d * p[1] + d * d * p[2] + own,
    ]
    const size = Math.hypot(...g)
    if (size > 2 ** 64 || (size && size < 2 ** -64)) {
      g = g.map((v) => v / size)
      p = p.map((v) => v / size / size)
      unit /= size
      return Math.sqrt(p[0] + p[2])
    }
    return size ? Math.sqrt(p[0] + p[2]) / size : 0
  }
}

// 参照を使わない組の精度の直接計算でも、上と同じ理由で画素の区別が失われるかどうか。
export function directLosesPixels(task, program) {
  if (!varies(program)) return false
  const { mask, step: [pixel], c, z } = directView(task)
  const linearize = makeLinearizer(program), noise = makeNoise((mask & 3) === 3), orbit = [z]
  for (let n = 0; n < task.maxIter && Math.hypot(...orbit[n]) <= (task.escapeRadius ?? 4); n++) {
    const step = linearize(...orbit[n], ...c, 0, n, (k) => orbit[k])
    if (noise(step.a, step.b, 0, step.value) * 2 ** -48 > MAX_NOISE * pixel) return true
    orbit.push([step.re, step.im])
  }
  return false
}

// 参照を使わない直接計算でも、画面全体が同じ動きをする先頭の反復は、倍精度の軌道と多項式の差分でまとめて飛ばせる。
// 始める反復 n と、履歴に残す過去の点を含む行（中心の軌道の点、差分の係数）を返す。飛ばせなければ null。
export function directLead(task, program, stopped) {
  const { mask, step, c, z } = directView(task)
  const bailout = (task.escapeRadius ?? 4) ** 2, escape = Math.sqrt(bailout) * (1 - 2 ** -14)
  const dc = Math.max(task.frameWidth, task.frameHeight) * Math.abs(step[0])
  const linearize = makeLinearizer(program), orbit = [z], allowed = []
  const longest = Math.min(task.maxIter, LEAD_WORK / (fitLead().all.length * program.ops.length))
  for (let n = 0; n < longest && Math.hypot(...orbit[n]) < escape; n++) {
    const next = linearize(...orbit[n], ...c, dc, n, (k) => orbit[k])
    allowed.push(next.lost ? 0 : next.limit)
    orbit.push([next.re, next.im])
  }
  const x = task.frameWidth / 2, y = task.frameHeight / 2
  const deep = { task: { ...task, w: task.frameWidth, h: task.frameHeight }, step, mask, program, stopped }
  const tolerance = Math.min(LEAD_DIRECT_TOLERANCE, Math.max(1, ...c.map(Math.abs)) * 2 * PAIRED_ROUNDING / dc)
  const lead = makeLead(deep, { x, y, c, orbit }, { allowed, last: orbit.length - 1, exponent: 0, escape, tolerance })
  if (!lead || !lead.values[2]) return null
  const stride = 4 * prefixStride(LEAD_DEGREE), rows = []
  for (let at = 4; at < lead.values.length; at += stride) {
    const row = lead.values.slice(at, at + stride), last = 2 * prefixPowers(LEAD_DEGREE).length
    rows.push({ n: row[last + 1], point: orbit[row[last + 1]], terms: row.slice(0, last).map((v) => v * 2 ** -row[last]) })
  }
  return { n: lead.values[2], center: [x, y], reach: lead.values.slice(0, 2), rows }
}

// 先頭の各反復で、画面全体の差分を画素の位置の多項式で表す。微分を一反復ずつ掛けても上の誤差が同じだけ育つため、
// 固定小数点で求めた近くの軌道との差から係数を決め、別の点で確かめられた範囲だけを使う。
export const prefixPowers = (degree) => Array.from({ length: degree }, (_, k) => Array.from({ length: k + 2 }, (_, j) => [k + 1 - j, j])).flat()
// 画面の端までの距離の半分を単位とする、係数を決める点。次数が低いときは先頭だけを使う。
const PREFIX_NODES = [[2, 0], [0, 2], [-2, 0], [2, 2], [0, -2], [1, 0], [-2, 2], [2, -2], [0, 1]]
const PREFIX_CHECKS = [[-2, -2], [1, -1]]
const monomials = (powers, [u, v]) => powers.map(([i, j]) => (u / 2) ** i * (v / 2) ** j)
// 各点の値から係数への行列を掃き出し法で求める。
function invert(matrix) {
  const size = matrix.length
  const rows = matrix.map((row, i) => [...row, ...row.map((_, j) => Number(i === j))])
  for (let i = 0; i < size; i++) {
    let pivot = i
    for (let j = i + 1; j < size; j++) if (Math.abs(rows[j][i]) > Math.abs(rows[pivot][i])) pivot = j
    ;[rows[i], rows[pivot]] = [rows[pivot], rows[i]]
    rows[i] = rows[i].map((v) => v / rows[i][i])
    rows.forEach((row, j) => { if (j !== i) rows[j] = row.map((v, k) => v - row[i] * rows[i][k]) })
  }
  return rows.map((row) => row.slice(size))
}
const fits = new Map()
function prefixFit(degree) {
  let fit = fits.get(degree)
  if (fit) return fit
  const powers = prefixPowers(degree), size = powers.length
  fit = {
    size, matrix: invert(PREFIX_NODES.slice(0, size).map((node) => monomials(powers, node))),
    checks: PREFIX_CHECKS.map((node) => monomials(powers, node)),
  }
  fits.set(degree, fit)
  return fit
}
export const prefixStride = (degree) => Math.ceil((2 * prefixPowers(degree).length + 1) / 4)
function makePrefix(deep, { x, y, orbit }, last, exponent, escape) {
  const { task, precision } = deep, { fixed } = orbit
  // 画面が狭いほど、差分は低い次数で表せる。
  const degree = exponent < 20 ? 3 : 2
  const { size, matrix, checks } = prefixFit(degree), stride = 4 * prefixStride(degree)
  const reach = [Math.max(x, task.w - x), Math.max(y, task.h - y)].map((v) => Math.ceil(v / 2))
  const frames = [...PREFIX_NODES.slice(0, size), ...PREFIX_CHECKS].map(([u, v]) => deep.frame(x + u * reach[0], y + v * reach[1]))
  const values = [2 * reach[0], 2 * reach[1], 0, 0]
  for (let n = 0; n < last; n++) {
    if (!(n & 15) && deep.stopped()) return null
    const d = frames.map(({ z }) => z.map((v, i) => toNumber(v - fixed[n][i], precision - exponent)))
    const largest = Math.max(...d.map((v) => Math.hypot(...v))), distance = largest * 2 ** -exponent
    if (!(distance < PREFIX_LIMIT && Math.hypot(...orbit[n]) + distance < escape)) break
    const at = (weights, points) => [0, 1].map((i) => weights.reduce((sum, w, j) => sum + w * points[j][i], 0))
    const terms = matrix.map((weights) => at(weights, d))
    if (!checks.every((weights, k) => {
      const [re, im] = at(weights, terms), actual = d[size + k]
      return Math.hypot(re - actual[0], im - actual[1]) <= PREFIX_TOLERANCE * largest
    })) break
    const shift = largest ? Math.floor(Math.log2(largest)) : 0
    const entry = values.length
    values.push(...terms.flat().map((v) => (Math.abs(v) > largest * 2 ** -44 ? v * 2 ** -shift : 0)), exponent - shift)
    while (values.length < entry + stride) values.push(0)
    values[2] = values[3] = n
    for (const frame of frames) {
      const next = deep.evaluate(frame)
      if (!next) return { values, degree }
      frame.z = next
      frame.n++
    }
  }
  return { values, degree }
}

// 軌道の途中の点を使わない描画では、画面全体の差分が一つの多項式で表せる最後の反復から、全画素を始める。
// 区間の表が使えるのは差分がごく小さい間だけなので、その後、画素ごとの軌道がばらばらになるまでの反復を省ける。
// 式の微分は使わず、画面上の点の差分を倍精度で進めて多項式を決めるため、演算列で表せる式ならどれにも使える。
const LEAD_DEGREE = 5
export const LEAD_TOLERANCE = 2 ** -20
// 参照の先頭へ戻らない履歴式では、始めの誤差が最後まで育つので、f32 の丸めに近い精度まで求める。
const LEAD_HISTORY_TOLERANCE = 2 ** -22
// 組の精度の座標（48 bit）の丸め。直接計算の始点を求める多項式の誤差を、浅い画角ではこれと同じ程度に抑える。
const PAIRED_ROUNDING = 2 ** -48, LEAD_DIRECT_TOLERANCE = 2 ** -30
// 差分を進める演算の総量。長い参照や大きい式で、前計算が描画より長くならないようにする。
// 特殊関数は一反復ごとの高精度の記録がさらに重いので、多めに使う。
const LEAD_WORK = 2 ** 23, SPECIAL_LEAD_WORK = 2 ** 26
// 飛ばす反復の高精度の記録がこの演算数を越える場合は、作らずに済ませる。
const SPARE_RECORDS = 2 ** 17
const LEAD_CHECKS = [[0.5, 0.3], [-0.7, 0.6], [0.2, -0.85], [-0.35, -0.45], [0.95, 0.1], [0, 0]]
let leadFit
const LEAD_POWERS = prefixPowers(LEAD_DEGREE)
const leadTerms = ([u, v]) => LEAD_POWERS.map(([i, j]) => u ** i * v ** j)
const weighted = (weights, points) => {
  let sum = 0
  for (let j = 0; j < weights.length; j++) sum += weights[j] * points[j]
  return sum
}
function fitLead() {
  if (leadFit) return leadFit
  // Padua 点は、この次数の多項式をちょうど決め、点の間でも誤差が大きくならない。四隅の一部を含む。
  const nodes = []
  for (let j = 0; j <= LEAD_DEGREE; j++)
    for (let k = j % 2; k <= LEAD_DEGREE + 1; k += 2) nodes.push([Math.cos((j * Math.PI) / LEAD_DEGREE), Math.cos((k * Math.PI) / (LEAD_DEGREE + 1))])
  leadFit = {
    nodes, all: [...nodes, ...LEAD_CHECKS],
    matrix: invert(nodes.map((node) => [1, ...leadTerms(node)])).slice(1), checks: LEAD_CHECKS.map(leadTerms),
  }
  return leadFit
}
// 四隅の間で差分が少し大きくなる分の余裕を見込む。
const leadSize = ([re, im]) => {
  let most = 0
  for (let k = 0; k < re.length; k++) most = Math.max(most, Math.hypot(re[k], im[k]))
  return 1.5 * most
}

// 画面上の点の差分を、反復の順に詰めて並べる。一反復ごとに配列を作らず、読む時にだけ切り出す。
const PATH_BLOCK = 256
class DeltaPath {
  constructor(lanes) {
    this.lanes = lanes
    this.length = 0
    this.blocks = []
  }

  // 点を加え、差分の長さの大きめの見積もりを返す。NaN は無限大とみなす。
  push([re, im]) {
    const { lanes } = this, row = this.length++ % PATH_BLOCK
    if (!row) this.blocks.push(new Float64Array(2 * lanes * PATH_BLOCK))
    const block = this.blocks[this.blocks.length - 1], at = 2 * lanes * row
    let most = 0
    for (let k = 0; k < lanes; k++) {
      const x = re[k], y = im[k], u = Math.abs(x), v = Math.abs(y)
      block[at + k] = x
      block[at + lanes + k] = y
      if (!(u <= most)) most = u
      if (!(v <= most)) most = v
    }
    return 1.5 * 1.4143 * most
  }

  at(n) {
    const { lanes } = this, block = this.blocks[Math.floor(n / PATH_BLOCK)], at = 2 * lanes * (n % PATH_BLOCK)
    return [block.subarray(at, at + lanes), block.subarray(at + lanes, at + 2 * lanes)]
  }
}

// 差分がまだ多項式で表せるかどうかを調べる間隔と、続けて表せなければやめる回数。
const FIT_STEPS = 64, FIT_MISSES = 4
// 画面上の点の差分を、first 反復後の値 d から進めて並べる。d を省くと軌道の先頭から始める。
function traceLead(deep, reference, { allowed, last, escape }, first, d) {
  const { x, y, orbit, c } = reference
  const { task, step, mask, program } = deep, { converge } = program, home = converge ? 1 : 0, { all } = fitLead()
  const reach = [Math.max(x, task.w - x), Math.max(y, task.h - y)]
  // シェーダーは始めた点から必ず一反復進むので、参照の最後の点からは始めない。
  const end = Math.min(allowed.length, last - 1, home + Math.floor((program.special ? SPECIAL_LEAD_WORK : LEAD_WORK) / (all.length * program.ops.length)))
  if (end < first) return null
  // 全部の点の差分をまとめて進める。reach の単位の位置から、成分ごとの配列にする。
  const lanes = all.length, zero = new Float64Array(lanes)
  const place = (axis) => Float64Array.from(all, (node) => node[axis] * reach[axis] * step[axis])
  const dc = [0, 1].map((axis) => (mask & (1 << axis) ? zero : place(axis)))
  const delta = makeDeltas(program, lanes)
  if (!d) {
    d = [0, 1].map((axis) => (mask & (4 << axis) ? place(axis) : zero))
    if (converge) d = makeDeltas(converge.seed, lanes)(orbit[0], c, d, dc, 0, orbit)
  }
  // 毎回の判定は、成分の最大から求めた大きめの値で足りることがほとんどで、足りないときだけ正確に求める。
  const within = (d, size, limit) => size <= limit || leadSize(d) <= limit
  const path = new DeltaPath(lanes)
  let size = path.push(d), lost = 0
  // 履歴を読む式は前の差分を後で読み返すので、同じ配列へ上書きしない。
  let spare = program.history ? null : [new Float64Array(lanes), new Float64Array(lanes)]
  const loses = losesReturn(deep, reference, home)
  for (let n = first; n < end && within(d, size, allowed[n]); n++) {
    if (n % 256 === 0 && deep.stopped()) return null
    const next = (orbit.rough?.c && n >= home && within(d, size, ROUND_STEP) && roundStep(orbit.rough, orbit[n], d, spare)) || delta(orbit[n], c, d, dc, n, orbit, spare)
    // 始点へ戻る画素の桁を失う反復は越えない。カーネルは一反復進めた後に乗り換えるかどうかを決めるので、戻る点の手前から始める。
    if (loses(n, size, next)) {
      if (n > first) path.length--
      break
    }
    // 最初の d は呼び出し側の配列なので、上書きに使わない。
    if (spare) spare = n === first ? [new Float64Array(lanes), new Float64Array(lanes)] : d
    d = next
    const [x, y] = orbit[n + 1], room = escape - Math.hypot(x, y)
    size = path.push(d)
    if (!(room > 0 && within(d, size, room * (1 - 2 ** -40)))) {
      // 円の外へ出うる点は使わない。
      path.length--
      break
    }
    // 多項式で表せない点が続けば、その先も使えない。
    if (!program.history && !(path.length % FIT_STEPS)) {
      if (fitDeltas(d, LEAD_TOLERANCE)) lost = 0
      else if (++lost > FIT_MISSES) break
    }
  }
  return { path, reach, home }
}

// 画面のどの点も、軌道の最後まで参照から reach より離れず、脱出もしないかどうか。別の条件で終わる収束式、比較で値が跳ぶ式、計算の量が多い画角では調べない。
// 差分がごく小さい範囲では一次の項が大半を占め、四隅のどれかで最大になる。間の点には余裕を見込む。
const CORNERS = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
const nearViews = new WeakMap()
export function staysNear(deep, reference, reach, guide = null) {
  // 参照の軌道は、式・精度・初期値・反復数が変われば別のオブジェクトになる。同じ画角の再描画では、前の結果を使う。
  const { task, step, mask } = deep, { x, y, orbit } = reference
  const key = [x, y, task.w, task.h, ...step, mask, task.maxIter, task.escapeRadius ?? 4, reach].join()
  const known = nearViews.get(orbit)
  if (known?.key === key) return known.near
  const near = followCorners(deep, reference, reach, guide)
  if (!deep.stopped()) nearViews.set(orbit, { key, near })
  return near
}

// 全画素を内側とみなすときに、参照からの距離に認める上限。差分の一次の項が大半を占める範囲に抑える。
const INSIDE_REACH = 2 ** -10

// 画面のどの点も参照の近くに留まり、最後まで脱出しない画角かどうか。shared は、倍率の近い画角と共有する表。
export function staysInside(deep, shared = null) {
  const [reference] = deep.references
  return !!deep.insideReference || (reference?.result[0] === 2 && staysNear(deep, reference, INSIDE_REACH, shared?.lead?.guide))
}

// 差分が一反復でこの比より縮んだ点は、臨界点のそばで微分が打ち消し合っている。倍精度の参照値では、臨界点からのわずかな距離が丸めで消え、
// 差分が本当より小さくなる。これほど縮まない反復では、消える桁は差分の相対精度に響かない。
const COLLAPSE = 2 ** -20
// 反復 n の差分 d から、次の差分を固定小数点で求める。固定小数点の点や、点だけで次が決まる式でなければ null を返す。
function exactDeltas(deep, { fixed, fixedC }, d, dc, n) {
  const { precision, program } = deep
  if (!fixed || !fixedC || program.history) return null
  const z = fixed.at(n), move = (point, part, k) => point.map((v, i) => v + fixedPoint(part[i][k], 0, precision))
  const from = deep.evaluate({ z, c: fixedC, n, history: [] }), next = [new Float64Array(d[0].length), new Float64Array(d[0].length)]
  for (let k = 0; k < d[0].length; k++) {
    const to = from && deep.evaluate({ z: move(z, d, k), c: move(fixedC, dc, k), n, history: [] })
    if (!to) return null
    for (let i = 0; i < 2; i++) next[i][k] = toNumber(to[i] - from[i], precision)
  }
  return next
}

function followCorners(deep, reference, reach, guide) {
  const { x, y, orbit, c } = reference
  const { task, step, mask, program } = deep, lanes = CORNERS.length, last = task.maxIter
  if (!program?.ops || program.converge || program.comparisons || orbit.length <= last || last * lanes * program.ops.length > LEAD_WORK) return false
  // 画素の間隔が倍精度で 0 に近づく倍率では、画面の端も参照と同じ点になってしまう。
  if (!step.every((v) => Math.abs(v) > 2 ** -1000)) return false
  const half = [Math.max(x, task.w - x), Math.max(y, task.h - y)], zero = new Float64Array(lanes)
  const place = (axis) => Float64Array.from(CORNERS, (edge) => edge[axis] * half[axis] * step[axis])
  const dc = [0, 1].map((axis) => (mask & (1 << axis) ? zero : place(axis))), delta = makeDeltas(program, lanes)
  // 最も広い画角の全体が reach の中に留まる反復までは、調べるまでもない。
  const known = guide?.n <= last && guide.widest <= reach
  let d = known ? guidedDeltas(guide, deep, reference, CORNERS) : [0, 1].map((axis) => (mask & (4 << axis) ? place(axis) : zero))
  for (let n = known ? guide.n : 0; ; n++) {
    const size = leadSize(d)
    if (!(size <= reach && Math.hypot(orbit[n][0], orbit[n][1]) + size < (task.escapeRadius ?? 4))) return false
    if (n === last) return true
    if (n % 256 === 0 && deep.stopped()) return false
    const next = delta(orbit[n], c, d, dc, n, orbit)
    if (leadSize(next) < COLLAPSE * size) {
      const exact = exactDeltas(deep, orbit, d, dc, n)
      if (!exact) return false
      // 固定小数点の桁より小さくなった差分は 0 に消えるので、大きい方を使う。
      d = leadSize(exact) < leadSize(next) ? next : exact
    } else d = next
  }
}

// 差分を多項式に当てはめ、別の点で相対誤差が tolerance に収まる場合だけ返す。
function fitDeltas(d, tolerance) {
  const { nodes, matrix, checks } = fitLead(), largest = leadSize(d) / 1.5
  const terms = matrix.map((weights) => d.map((part) => weighted(weights, part)))
  const parts = [0, 1].map((i) => terms.map((term) => term[i]))
  const holds = checks.every((weights, k) => {
    const [re, im] = parts.map((part, i) => weighted(weights, part) - d[i][nodes.length + k])
    return Math.hypot(re, im) <= tolerance * largest
  })
  return holds && { terms, parts, largest }
}

// 多項式からのずれは反復とともに増えるので、使える最後の反復を二分探索で求める。
function lastFit(count, fit) {
  let known = 0, found = fit(0)
  if (!found) return null
  for (let high = count; high - known > 1;) {
    const n = (known + high) >> 1, next = fit(n)
    if (next) [known, found] = [n, next]
    else high = n
  }
  return [known, found]
}

// 反復 known から始める画素が、その後に読む過去の点の番号。古い順に並べる。
function pastPoints(program, plan, known) {
  const points = new Set(historyPoints(program))
  for (let k = 1; k < historyLength(program); k++) points.add(known - k)
  for (const list of plan?.points ?? []) for (let n = known; n < list.length; n++) points.add(list[n])
  return [...points].filter((k) => k >= 0 && k < known).sort((a, b) => a - b)
}

// 飛ばす反復の軌道配色を、画面上の点ごとに集計する。番号ごとに、その番号までの集計と個数を返す。
// begun は、どの点でも同じとみなせる反復 first までの集計。
const LEAD_TRAP_TOLERANCE = 2 ** -22, SAME_POINT = 2 ** -44
function traceTrap(deep, { orbit, c }, { path, reach }, first, count, trap, begun) {
  const { step, mask } = deep, { all } = fitLead(), lanes = all.length
  // TIA は c からの距離も使うので、c の差も画素ごとに入れる。
  const own = [0, 1].map((axis) => Float64Array.from(all, (node) => c[axis] + (mask & (1 << axis) ? 0 : node[axis] * reach[axis] * step[axis])))
  const still = own.every((part, axis) => part.every((v) => Math.abs(v - c[axis]) < SAME_POINT))
  const state = trapAggregate(trap, own, lanes), xs = new Float64Array(lanes), ys = new Float64Array(lanes), sums = []
  if (begun) {
    state.values.fill(begun.value)
    state.count = begun.count
  }
  for (let n = 0; n <= count; n++) {
    if (n % 256 === 0 && deep.stopped()) return null
    if (first + n > 0 && (n || !begun)) {
      const [x, y] = orbit[first + n], [re, im] = path.at(n)
      // 集計の許容差に比べて差分がごく小さい反復は、一点だけで求める。
      let same = still
      for (let k = 0; k < lanes; k++) {
        xs[k] = x + re[k]
        ys[k] = y + im[k]
        same &&= Math.abs(re[k]) + Math.abs(im[k]) < SAME_POINT
      }
      if (!state.add(first + n, xs, ys, same)) break
    }
    sums.push([state.values.slice(), state.count])
  }
  return { sums, scale: state.sums }
}
// 集計を、画面の中央の値と、そこからの差の多項式で表す。
function fitTrap([values, count], sums) {
  const { nodes, matrix, checks } = fitLead(), base = values.at(-1), moved = values.map((v) => v - base)
  const terms = matrix.map((weights) => weighted(weights, moved))
  return checks.every((weights, k) => Math.abs(weighted(weights, terms) - moved[nodes.length + k]) <= LEAD_TRAP_TOLERANCE * Math.max(1, sums ? count : 1)) &&
    [base, count, 0, 0, ...terms]
}

// 始点に近い点では、差分の二乗以上の項だけが残る。差分が 2^-e のとき、そのどれかが f32 の範囲を下回って消え、しかも
// δc に比べて無視できないことがあれば、参照の先頭からの差分に置き換える。k 乗の項は (k-1)e > 100 で消えうるので、式の次数によらず e だけで決まる。
// 差分が始点までの距離のおよそ 2^HOME_RATIO 倍を越えるまでは、反復ごとの記録が桁を保つ。
const VANISHING = 100, NEGLIGIBLE = 30, HOME_RATIO = 2
// カーネルの条件。gap は始点までの距離、peak は差分の、2^-e を単位とした指数。limit は vanishingLimit の値。
export const powerVanishes = (limit, peak) => `(max(e,${VANISHING})+e<${limit} && gap+${HOME_RATIO + 1}<${peak})`
// 始点での微分がこの大きさに届く式では、始点の近くでも一次の項が残り、二乗以上の項が消えても値は変わらない。
const CRITICAL_SLOPE = 2 ** -8
const criticalStarts = new WeakMap()
function startsCritical({ program: source }, { orbit, c }) {
  let critical = criticalStarts.get(orbit)
  if (critical === undefined) {
    const program = kernelProgram(source), home = program.converge ? 1 : 0
    // 履歴を読む式は、参照の先頭へ乗り換えない。
    critical = !program.history && orbit.length > home && !(makeLinearizer(program)(...orbit[home], ...c, 0, home).large >= CRITICAL_SLOPE)
    criticalStarts.set(orbit, critical)
  }
  return critical
}
/** powerVanishes に渡す上限。exponent は δc の指数（δc は 2^-exponent ほど）。 */
export const vanishingLimit = (deep, reference, exponent) => (startsCritical(deep, reference) ? exponent + NEGLIGIBLE : NEVER)
// 絶対座標で始点のそばを通ると、始点からの距離で決まる項が、足し合わせる c の桁に埋もれる。その項が f32 の桁に届かなくなる距離まで
// 近づいた画素は参照の先頭からの差分へ戻し、桁の半分しか残らない距離では参照から離れさせない。二次の項が残る式なら 2^-12 と 2^-6、
// 四次なら 2^-6 と 2^-3 になる。次数を式の形から決めず、始点のまわりで式の値がどれだけ動くかを測る。
// 順に、値の動きの上限、二次式で使う距離の指数、最も広げたときの指数。
const HOME_REACHES = [[2 ** -24, 12, 4], [2 ** -12, 6, 2]]
const HOME_SIDES = [[1, 0], [0, 1], [Math.SQRT1_2, Math.SQRT1_2], [Math.SQRT1_2, -Math.SQRT1_2]]
const homeDistances = new WeakMap()
/** 参照の先頭へ戻す距離と、参照から離れさせない距離。始点が臨界点でない式では、二次式と同じ値を使う。 */
export function homeReach(deep, reference) {
  const { orbit, c } = reference
  let found = homeDistances.get(orbit)
  if (!found) {
    let moves = () => Infinity
    if (startsCritical(deep, reference)) {
      const program = kernelProgram(deep.program), home = program.converge ? 1 : 0, still = new Float64Array(HOME_SIDES.length)
      const delta = makeDeltas(program, HOME_SIDES.length)
      moves = (power) => {
        const [re, im] = delta(orbit[home], c, [0, 1].map((axis) => Float64Array.from(HOME_SIDES, (side) => side[axis] * 2 ** -power)), [still, still], home, orbit)
        return Math.max(...HOME_SIDES.map((_, k) => Math.hypot(re[k], im[k])))
      }
    }
    found = HOME_REACHES.map(([limit, usual, widest]) => {
      let power = usual
      while (power > widest && moves(power - 1) <= limit * 1.01) power--
      return 2 ** -power
    })
    homeDistances.set(orbit, found)
  }
  return found
}
// 反復 first + n の差分が、始点からの距離より大きいまま始点の近くへ戻っているかどうか。
function returnsHome(deep, reference, { path, home }, exponent, n, first) {
  const size = leadSize(path.at(n)), e = -Math.log2(size)
  return Math.max(e, VANISHING) + e < vanishingLimit(deep, reference, exponent) && first + n > home &&
    size > 2 ** HOME_RATIO * 2 ** Math.max(...gapAt(reference.orbit.fixed, first + n, deep.precision).map(([, k]) => k))
}

// 多項式の誤差は、画面内で最も大きい差分に比例する。始点（臨界点）へ戻る画素の値は、次の反復で二乗以上の項と δc だけになるので、
// その誤差が一画素分の δc より大きいと、中心の模様がつぶれる。戻る点の手前から始めれば、カーネルが戻った時点で参照の先頭へ乗り換えて桁を保つ。
// 反復 n の差分の長さ size と次の差分 next から、そのような画素が画面内にありうるかを返す関数を作る。
const RETURN_ERROR = 2 ** -10
function losesReturn(deep, reference, home) {
  const { orbit } = reference, { fixed } = orbit
  if (!fixed || !startsCritical(deep, reference)) return () => false
  const pixel = (deep.mask & 3) === 3 ? 0 : Math.min(...deep.step.map(Math.abs)), [u, v] = orbit[home]
  return (n, size, next) => {
    // 倍精度の点で遠いと分かる反復がほとんど。近い点だけ、固定小数点の差で確かめる。
    if (n <= home || Math.hypot(orbit[n][0] - u, orbit[n][1] - v) > size + 2 ** -50 * Math.hypot(u, v)) return false
    return LEAD_TOLERANCE * leadSize(next) > RETURN_ERROR * pixel && size > 2 ** Math.max(...gapAt(fixed, n, deep.precision).map(([, k]) => k))
  }
}

// guide は途中までの計算を共有する多項式。plan は履歴の置き場所。trap は、飛ばした反復の集計も求める軌道配色。
function makeLead(deep, reference, range, guide = null, traced = null, plan = null, trap = null, marked = false) {
  const { exponent } = range
  const { orbit } = reference, { fixed } = orbit
  if (marked) {
    // 参照の軌道だけで見ても判定の状態が決まらない反復までは、画面上の点を進めない。
    // 飛ばせる反復が少なくても途中から始める。多項式の有無でシェーダーを分けると、倍率を変えたときに初回のコンパイルが増える。
    const reachable = Math.min(range.allowed.length, orbit.length - 1)
    const alone = [0, 1].map((axis) => Float64Array.from({ length: reachable + 1 }, (_, n) => orbit[n][axis]))
    range = { ...range, last: Math.min(range.last, sharedStart(deep.task.maxIter, reachable, [alone]).start + 1) }
  }
  // 広い画角の多項式から、この画角の点の差分を途中の反復まで一度に求める。
  const first = guide?.n ?? (deep.program.converge ? 1 : 0)
  const trace = traced ?? traceLead(deep, reference, range, first, guide && guidedDeltas(guide, deep, reference))
  // 途中から始められない画角では、先頭から進め直す。
  const restart = () => (guide && !deep.stopped() ? makeLead(deep, reference, range, null, null, plan, trap) : null)
  if (!trace) return restart()
  const { path, reach } = trace
  const program = kernelProgram(deep.program), tolerance = range.tolerance ?? (program.history ? LEAD_HISTORY_TOLERANCE : LEAD_TOLERANCE)
  let [known, found] = lastFit(path.length, (n) => fitDeltas(path.at(n), tolerance)) ?? []
  if (!found) return restart()
  // 履歴式では、始める点から読む過去の点の差分も同じ形で表す。表せない点があれば、その手前から始める。
  let past = []
  while (program.history) {
    past = pastPoints(program, plan, known).map((n) => [fitDeltas(path.at(n), tolerance), n])
    const missing = past.find(([fit]) => !fit)
    if (!missing) break
    ;[known, found] = lastFit(missing[1], (n) => fitDeltas(path.at(n), tolerance)) ?? []
    if (!found) return null
  }
  if (marked) {
    // 収束の途中から周期を求める判定は、画面のどこでも同じ状態になる最後の反復から、その状態を添えて始める。
    const steps = Array.from({ length: known + 1 }, (_, n) => path.at(n))
    const orbits = Array.from({ length: path.lanes }, (_, k) => path.lanes - 1 - k).map((k) => [0, 1].map((axis) =>
      Float64Array.from({ length: first + known + 1 }, (_, n) => (n < first ? 0 : orbit[n][axis] + steps[n - first][axis][k]))))
    const { start, mark, closest, lag, checked } = sharedStart(deep.task.maxIter, first + known, orbits)
    known = start - first
    found = known >= 0 && fitDeltas(path.at(known), tolerance)
    if (!found) return null
    if (mark) {
      const beside = fitDeltas(path.at(mark - first), tolerance)
      if (!beside) return null
      // 印の番号は始める反復から分かるので、番号の欄には最後に調べた候補の間隔を入れる。
      past = [[beside, checked, Math.min(closest, 1e9), lag]]
    }
  }
  // 深い画角で始点の近くへ戻った点から始めると、差分が始点からの距離より大きいまま一反復進み、f32 では二乗の項が消える。
  // その項が δc に比べて無視できなければ、カーネルが参照の先頭へ乗り換えられるように、手前の点から始める。
  // 履歴式と、参照を使わない直接計算は、参照の先頭へ乗り換えない。
  const near = (n) => returnsHome(deep, reference, trace, exponent, n, first)
  // 軌道配色では、飛ばす反復の集計も多項式で表せる番号まで戻す。当てはまらないのは、折れ目をまたぐ末尾の数反復がほとんど。
  let total = null
  if (trap) {
    const trapped = traceTrap(deep, reference, trace, first, known, trap, guide?.begun)
    if (!trapped) return null
    let n = Math.min(known, trapped.sums.length - 1)
    for (let tries = 0; n >= 0; n -= Math.max(1, (tries++ >> 4) ** 2)) {
      if (fixed && !program.history && near(n)) continue
      total = fitTrap(trapped.sums[n], trapped.scale)
      if (!total) continue
      found = fitDeltas(path.at(n), tolerance)
      past = program.history ? pastPoints(program, plan, first + n).map((k) => [fitDeltas(path.at(k - first), tolerance), k]) : []
      if (found && past.every(([fit]) => fit)) break
    }
    if (n < 0) return restart()
    known = n
  }
  if (fixed && !program.history && !trap && near(known)) {
    while (known > 0 && near(known)) known--
    found = !near(known) && fitDeltas(path.at(known), tolerance)
    // guide の番号とそれより後がすべて始点の近くなら、その手前だけを調べ直す。
    if (!found) return guide && !deep.stopped() ? makeLead(deep, reference, { ...range, last: first + 1 }, guide.before ?? null, null, plan) : null
  }
  // 始める点の行の前に、過去の点の行を古い順に並べる。
  const rows = [...past, [found, first + known]]
  const values = [...reach, first + known, past.length]
  for (const [{ terms, largest }, n, ...rest] of rows) {
    // 係数を求める計算の丸めは落とす。実軸や対称軸の上の画素では、差分の片方の成分がちょうど 0 のまま進む。
    const shift = largest ? Math.floor(Math.log2(largest)) : -exponent
    values.push(...terms.flat().map((v) => (Math.abs(v) > largest * 2 ** -44 ? v * 2 ** -shift : 0)), -shift, n, ...rest)
    while (values.length % 4) values.push(0)
  }
  if (total) values.push(...total)
  return { values, degree: LEAD_DEGREE }
}

// 前のフレームと入力が同じ部分の計算を持ち越す。中心が動かないアニメーションでは、参照がフレームごとに少しずれても、
// 軌道の点は最後の一部を除いて倍精度で同じ値になる。式の係数、区間の写像、軌道配色の集計は、値が変わった点に掛かる分だけ作り直す。
// 許容幅は δc の大きさでも変わるので、変わらない上限を区間ごとに覚えておく。
export class RebaseCarry {
  constructor() {
    this.turn = 0
    this.key = null
  }

  // 一反復ごとの値と、区間の表の置き場所を用意する。表の作り方が前と違えば、最初から作る。
  begin(key, count, cubic, series) {
    if (this.key !== key) {
      this.key = key
      this.seen = []
      this.steps = this.near = this.points = this.alikes = null
      this.levels = []
      this.guide = undefined
      this.shape = { cubic, series }
    }
    this.turn++
    this.reserve(count)
  }

  // 倍率の近い画角の群が替わったら、先頭の多項式を作り直す。views は、参照を渡すと、群で最も広い画角と最も深い画角の計算条件を返す。
  enter(group, views) {
    if (this.group === group) return
    Object.assign(this, { group, views, guide: undefined })
  }

  reserve(count) {
    if (this.steps && this.steps.when.length >= count) return
    const size = Math.ceil(1.25 * count) + 64
    const next = copyInto(new Float64Array(3 * size).fill(NaN), this.steps?.next)
    this.steps = Object.assign(this.grown(this.steps, size), { next })
    this.near = copyInto(new Float64Array(2 * size), this.near)
    this.points = copyInto(new Float64Array(4 * size), this.points)
  }

  grown(old, size) {
    const level = makeLevel(size, this.shape.cubic, this.shape.series)
    level.when = new Int32Array(size)
    // 値が変わらない δc の上限（log2）。
    level.settled = new Float64Array(size)
    level.floors = new Float64Array(2 * size)
    if (old) for (const name of ['m', 'e', 'cubic', 'series', 'when', 'settled', 'floors']) copyInto(level[name], old[name])
    return level
  }

  copyRow(from, to) {
    const { settled, floors } = this.steps
    copyRow(this.steps, from, to)
    settled[to] = settled[from]
    floors[2 * to] = floors[2 * from]
    floors[2 * to + 1] = floors[2 * from + 1]
  }

  level(l) {
    const size = this.steps.when.length >> l
    if (!(this.levels[l]?.when.length >= size)) this.levels[l] = this.grown(this.levels[l], size)
    return this.levels[l]
  }
}
const copyInto = (target, source) => {
  if (source) target.set(source)
  return target
}

// 幅だけが違う画角の間で、差分を進める計算の前半を共有する。深い画角ほど差分が小さく、当てはめの誤差が目立つので、
// 最も広い画角で決めた多項式が、最も深い画角でも倍精度に近い桁で成り立つ最後の反復を選ぶ。
// 軌道配色は最初から進めた場合と画素を一致させるので、f32 への丸めが変わらない桁まで求める。
const GUIDE_TOLERANCE = 2 ** -30, CARRY_TOLERANCE = 2 ** -44
function makeGuide(wide, reference, deepest, range, outer, trap = null) {
  const tolerance = trap ? CARRY_TOLERANCE : GUIDE_TOLERANCE
  const home = wide.program.converge ? 1 : 0
  const inner = traceLead(deepest, deepest.references[0], range, home)
  if (!outer || !inner) return null
  const place = leadPlace(wide, reference)
  // 別の画角の参照が、この多項式の中心からどれだけずれているか。固定小数点の桁は画角ごとに違う。
  const center = [reference.x, reference.y], fit = (v, precision) => (v << BigInt(wide.precision)) >> BigInt(precision)
  const locate = ({ orbit }, precision) => orbit === reference.orbit ? [0, 0]
    : wide.locate(orbit.fixedC.map((v) => fit(v, precision))).map((v, i) => ((v - center[i]) * wide.step[i]) / place[i])
  let common = Math.min(outer.path.length, inner.path.length), sums = null
  if (trap) {
    // 軌道配色の集計も、最も広い画角の全体で同じとみなせる反復までだけ共有する。
    let same = 0
    while (same < common && leadSize(outer.path.at(same)) < SAME_POINT) same++
    sums = same && traceTrap(wide, reference, outer, home, same - 1, trap)?.sums
    if (!sums) return null
    common = Math.min(same, sums.length)
  }
  const [n, found] = lastFit(common, (n) => guideAt(n, tolerance, place, deepest, outer, inner)) ?? []
  if (!n) return null
  let widest = 0
  for (let k = 0; k <= n; k++) widest = Math.max(widest, leadSize(outer.path.at(k)))
  const guide = { n: home + n, ...found, locate, widest, begun: sums && { value: sums[n][0][0], count: sums[n][1] } }
  return { ...guide, before: trap || !reference.orbit.fixed || wide.program.history ? null : beforeReturn(guide, wide, reference, deepest, range, outer, inner) }
}
// 反復 n の差分を、最も広い画角の多項式で表す。最も深い画角でも tolerance に収まらなければ使えない。
function guideAt(n, tolerance, place, deepest, outer, inner) {
  const { parts } = fitDeltas(outer.path.at(n), tolerance) || {}
  if (!parts) return null
  const guess = guidedDeltas({ parts, place }, deepest, deepest.references[0]), actual = inner.path.at(n), largest = leadSize(actual) / 1.5
  return guess[0].every((v, k) => Math.hypot(v - actual[0][k], guess[1][k] - actual[1][k]) <= tolerance * largest) && { parts, place }
}

// guide の番号が始点の近くへ戻っていれば、フレームはそれより手前の番号から始める。先頭から進め直さずに済むように、
// 始点から離れている手前の番号の多項式も求めておく。係数を f32 へ丸めた値が先頭から進めた場合と変わらない桁まで求める。
const RETURN_STEPS = 256, RETURN_TOLERANCE = 2 ** -38
function beforeReturn({ n: from, place, locate }, wide, reference, deepest, range, outer, inner) {
  const { home } = outer, inside = deepest.references[0]
  const near = (n) => returnsHome(wide, reference, outer, range.exponent, n, home) || returnsHome(deepest, inside, inner, range.exponent, n, home)
  if (!near(from - home)) return null
  const fit = (n) => guideAt(n, RETURN_TOLERANCE, place, deepest, outer, inner), [last] = lastFit(from - home, fit) ?? [0]
  for (let n = last, tries = 0; n > 0 && tries < RETURN_STEPS; n--, tries++) {
    const found = !near(n) && fit(n)
    if (found) return { n: home + n, ...found, locate }
  }
  return null
}
const leadPlace = ({ task, step }, { x, y }) => [Math.max(x, task.w - x) * step[0], Math.max(y, task.h - y) * step[1]]
function guidedDeltas({ parts, place, locate }, deep, reference, nodes = fitLead().all) {
  const scale = leadPlace(deep, reference).map((v, i) => v / place[i])
  // 参照が多項式の中心からずれていれば、その分をずらして求め、参照自身の差分を引く。
  const [x, y] = locate?.(reference, deep.precision) ?? [0, 0], moved = x || y ? parts.map((part) => weighted(leadTerms([x, y]), part)) : [0, 0]
  const terms = nodes.map(([u, v]) => leadTerms([x + u * scale[0], y + v * scale[1]]))
  return parts.map((part, axis) => Float64Array.from(terms, (weights) => weighted(weights, part) - moved[axis]))
}

// 同じ画角の再描画では、軌道と一緒に残した表をそのまま使う。
const prepared = new WeakMap()
// tail は周期表示が末尾で比べる点の数。その手前までの反復は、通常の配色と同じようにまとめて飛ばせる。
// 反復の上限を越える値は、すべての点を順に調べることを表し、区間の表を作らない。
// returns は、始点の近くとみなす範囲（log2）。軌道が始点へ戻る点を一つずつ調べる場合に渡す。
// marked は、収束の途中の軌道から周期を求める場合。反復を順に調べるが、最後の印の点が分かれば途中から始められる。
export function prepareRebase(deep, reference, trap = null, tail = 0, returns = NEVER, marked = false) {
  const { task, span, size, mask, bailout } = deep
  const key = JSON.stringify([task.iterationFunction, task.maxIter, ...span.map(String), size, mask, bailout, reference.c, trap,
    task.supersampling || 0, tail, returns, marked, task.cycle, deep.mapped, deep.sight?.key])
  const last = prepared.get(reference.orbit)
  if (last?.key === key && !deep.stopped()) return last.data
  const data = buildRebase(deep, reference, trap, tail, returns, null, marked)
  if (data && !trap?.bitmapData) prepared.set(reference.orbit, { key, data })
  return data
}

// 中心が同じで幅だけが違う画角の間で共有する表を作る。deep は最も広い画角、deepest は最も深い画角の計算条件。
// 区間の有効半径は広い画角の差分で、桁落ちの記録と参照の長さは深い画角の差分で決めるので、間のどの画角にも使える。
// 誤差の見積もりが画角ごとに要る式には使えず、null を返す。
// carry を渡すと、前の群と同じ値になる計算を持ち越す。
export function prepareSharedRebase(deep, reference, deepest, carry = null) {
  if (varies(kernelProgram(deep.program))) return null
  return buildRebase(deep, reference, null, 0, NEVER, deepest, false, carry && canCarryRebase(deep) ? carry : null)
}

// 軌道配色の表を、前のフレームの計算を持ち越して作る。
export function prepareCarriedRebase(deep, reference, trap, carry) {
  return buildRebase(deep, reference, trap, 0, NEVER, null, false, carry)
}
export function canCarryRebase(deep) {
  const program = kernelProgram(deep.program), { orbit } = deep.references[0]
  return !varies(program) && !program.history && !program.converge && !deep.mask && !orbit.gaps && !orbit.junction
}

// 共有した表に、これから描く画角の多項式を入れる。広い画角の多項式の誤差は、深い画角の差分より大きくなることがある。
export function fitSharedRebase(data, deep, reference) {
  const { lead, prefix } = data
  if (!lead) return data
  const found = makeLead(deep, reference, { ...lead.range, last: Math.min(data.last, deep.task.maxIter) }, lead.guide)
  if (deep.stopped() || !found) return { ...data, prefix: undefined, degree: undefined, leap: false }
  data.table.set(found.values, 4 * prefix)
  // 並行して描くフレームが表を書き換えても、送る値は変わらない。
  return { ...data, fitted: found.values }
}

// 高次の級数を用意し始める差分の大きさ（log2）。
const SERIES_SPREAD = -10

// 画面の幅が 1 前後の仮数になる指数。
const viewExponent = ({ span, precision }) => -Math.max(...span.map((v) => extended(v, precision)[1]))

// 脱出円との前後を組の精度で決め直す、|z|² の幅。2^-20 は、f32 の座標から求めた |z|² の相対誤差に余裕を足した値。
// 円の外へ出れば必ず発散する二次式は 0、画素の間隔が f32 で足りる広い画面は負の値を返し、決め直さない。
function rimWidth({ quadratic, bailout }, { c }, exponent) {
  if (bailout === Infinity || (quadratic && bailout >= 4 && Math.hypot(...c) ** 2 < bailout)) return 0
  return exponent > 12 ? bailout * 2 ** -20 : -1
}

// カーネルが参照から離れる差分（各成分 2^-4）の長さに余裕を足した値。
const DETACHED = 0.1

// 隙間を抜ける写像の係数を、GPU が読む 4 個ずつの行に並べる。
function gapValues({ start, exit, count, exact, period, pace, reach, phase, delay, series, linear, square, half }, guardBase, guardCount) {
  // 遅れの係数は画面の端を ±1 とした値なので、c の差の仮数と指数に直す。
  const [[u, p], [w, q]] = half, top = Math.max(-p, -q), x = 2 ** Math.max(-1000, -p - top) / u, y = 2 ** Math.max(-1000, -q - top) / w
  const [a, b, c, d] = linear.m, [e, f, g, h, i, j] = square.m
  return [
    ...start.m, start.e, exit.e,
    ...exit.m, ...count,
    period, exact, pace, reach,
    ...delay.flat(),
    ...series.flat(),
    a * x, c * y, b * x, d * y,
    e * x * x, f * x * x, g * x * y, h * x * y,
    i * y * y, j * y * y, linear.e + top, square.e + 2 * top,
    phase, guardBase, guardCount, 0,
  ]
}

// 隙間を抜ける間に折り目をまたがないための条件を、GPU が読む 2 行ずつに並べる。
function guardValues({ guards, half }) {
  const [[u, p], [w, q]] = half, top = Math.max(-p, -q), x = 2 ** Math.max(-1000, -p - top) / u, y = 2 ** Math.max(-1000, -q - top) / w
  return guards.flatMap(({ values: [margin, a, b], slope, exponent }) => [margin, a * x, b * y, slope, top, Math.max(-1e6, Math.min(1e6, exponent)), 0, 0])
}

// 写像の表を作るときに軌道を追う、一辺あたりの画素の数と、表を広げるときに追う画素の数。
const PROBES = 20, GROWTH_PIXELS = 1024, CHASED_PIXELS = 2048
// 平均でこの反復数より短く終わる画面では、表を使わない。
const SHORT_ORBIT = 8
// 画面の幅のこの割合までの移動では、前の画角での判断を引き継ぐ。
const NEARBY = 0.25

// 最後に、軌道が短いので表を使わないと決めた式と画角。
let brief = null
// 画面に散らした画素の軌道が通るマスを用意する。grow は、表を外れた画素の軌道が通るマスを加える。
function surveyView(deep, reference, program, options) {
  const { orbit, c } = reference, [w, h] = deep.size, { mask } = deep
  const step = deep.span.map((v, i) => toNumber(v, deep.precision) / deep.size[i])
  const start = deep.scatter ?? ((x, y) => {
    const at = [(x - reference.x) * step[0], (y - reference.y) * step[1]]
    return [orbit[0].map((v, k) => v + (mask & (4 << k) ? at[k] : 0)), c.map((v, k) => v + (mask & (1 << k) ? 0 : at[k]))]
  })
  const prepare = (starts) => prepareAtlas(program, [deep.task.iterationFunction, deep.program.terms], c, starts, { ...options, stopped: () => deep.stopped() })
  const spread = []
  // 縦横に並ばないように少しずつずらした、PROBES 個ずつの画素。
  const shifted = (i, j) => (i + ((j * 7) % PROBES) / PROBES) / PROBES
  for (let j = 0; j < PROBES; j++) for (let i = 0; i < PROBES; i++) spread.push(start(shifted(i, j) * w, shifted(j, i) * h))
  const corners = [start(0, 0), start(w, h)].map((at) => at.flat()), name = JSON.stringify([deep.task.iterationFunction, deep.program.terms, options])
  // 画面の幅の NEARBY 倍までしか動いていない画角。
  const near = (last) => !!last && corners.every((at, k) => at.every((v, i) => Math.abs(v - last[k][i]) <= NEARBY * Math.abs(corners[1][i] - corners[0][i])))
  if (brief?.name === name && near(brief.corners)) return null
  const atlas = prepare(spread)
  // 軌道が数反復で終わる画面では、表を引く手間と、表用のカーネルを作る時間が勝る。
  if (atlas?.length < SHORT_ORBIT) brief = { name, corners }
  return atlas && atlas.length >= SHORT_ORBIT ? {
    atlas,
    // 近い画角で、広げても外れる画素が減らなくなっていれば、次の描画では広げない。
    settled: () => near(atlas.settled),
    settle: () => { atlas.settled = corners },
    // sampler があれば GPU でまとめて作り、なければ軌道を一つずつ追う。
    grow: async (pixels, sampler) => {
      const starts = pixels.map(([x, y]) => start(x, y)), stopped = () => deep.stopped()
      if (!sampler) return prepare(starts)
      return (await atlas.spreadFar(sampler, stopped)) && (await atlas.chase(atlas.begin(starts), options.limit, sampler, stopped)) && atlas
    },
  } : null
}

const put = (target, at, list) => {
  for (let k = 0; k < list.length; k++) target[at + k] = list[k]
}

// 反復 n から stop の手前まで、前の群で求めた行がそのまま使える間だけ進め、止まった番号を返す。
// buildRebase の反復と同じ条件を調べる。長い関数の中に置くと最適化されにくいので、独立した関数にする。
function skipSteady(steady, n, stop, startSlope) {
  const { carry, orbit, values, dc, logDc, folds, lead, grow, exponent, rimmed, radius, tiny, lag } = steady
  const { steps, points, seen } = carry, { next: from, settled } = steps
  for (; n < stop; n++) {
    const [x, y] = orbit[n], old = seen[n], at = 3 * n - 3
    if (!old || old.x !== x || old.y !== y || !(dc <= old.settled) || !(logDc <= settled[n - 1])) break
    const { step } = old, next = orbit[n + 1]
    if (step.mode || step.large < tiny || (folds && (!x || !y)) || (rimmed > 0 && Math.abs(Math.hypot(x, y) - radius) < RIM)) break
    const turn = steps.cubic ? turnLimit(old, logDc - lag, startSlope, step.limit) : from[at + 2]
    if (from[at] !== next[0] || from[at + 1] !== next[1] || from[at + 2] !== turn) break
    points[4 * n + 3] = 0
    renewFloor(steps, n - 1, logDc)
    if (values) for (let k = 0; k < old.values.length; k++) values.push(old.values[k])
    lead?.push(step.lost ? 0 : step.limit)
    steady.spread = grow(step.a, step.b).peak - exponent
  }
  return n
}
// 参照の先頭からの差分に直させるために、三次の写像を使わせる差分の幅を抑える。
const turnLimit = ({ moved, shift, away }, logDc, startSlope, limit) =>
  Math.min(limit, CUBIC_LIMIT, moved > Math.max(shift + logDc + 4, startSlope + away + 2) ? 2 ** (away - 1) : Infinity)

// 途中の点を描く計算でも、画面に入り得ない点が続く区間はまとめて進められる。distance は、参照の n 番目の点から画面までの
// 距離（log2）を返す。反復の終点の差分がその距離に届かない幅まで、有効半径を狭める。
function keepUnseen(distance, steps, curves, fresh, count, logDc, ids) {
  const at = curves.length ? new Map(fresh.map((k, i) => [k, i])) : null
  for (let k = 0; k < count; k++) {
    const { m, e } = steps, limit = distance(k + 2), drift = clampLog(singularValues(m, 8 * k + 4)[1]) + e[3 * k + 1] + logDc
    const room = limit > drift + 1e-6 ? limit + Math.log2(1 - 2 ** (drift - limit)) : NEVER
    const radius = room > NEVER ? Math.max(NEVER, room - clampLog(singularValues(m, 8 * k)[1]) - e[3 * k]) : NEVER
    const i = at?.get(k), near = i !== undefined && 2 ** room < curves[i].room
    if (!near && radius >= e[3 * k + 2]) continue
    e[3 * k + 2] = Math.min(e[3 * k + 2], radius)
    ids[k] = -1
    if (near) curves[i] = { ...curves[i], room: 2 ** room }
  }
}

// 参照軌道ごとの表を作る。画角の幅だけが変わった場合も有効半径は作り直す。
// trap を渡すと、飛ばした区間の軌道配色も参照側の集計で補えるようにする。
// carry を渡すと、前のフレームと同じ値になる計算を省く。
function buildRebase(deep, reference, trap, tail, returns, deepest = null, marked = false, carry = null) {
  const { orbit, c } = reference
  const { fixed, fixedC, junction: join } = orbit
  if (orbit.length < 2 || !(fixed?.length >= orbit.length)) return null
  // 長さの上限で途切れた参照は、続きを計算しても反復の上限まで届かない。
  if (reference.result?.[0] === 2 && !orbit.period && !join && orbit.length <= deep.task.maxIter) return null
  const { mask, precision, task } = deep
  const program = kernelProgram(deep.program)
  const { converge } = program
  const plan = program.reads?.length ? planHistory(program, task.maxIter, deep.historyIndex) : null
  if (program.reads?.length && !plan) return null
  // 収束式では初回の seed を通した点が、同じ写像を繰り返す区間の先頭になる。
  const home = converge ? 1 : 0
  if (home && !(fixed.length > 1)) return null
  const start = fixed.at(home), bailout = deep.bailout === Infinity ? 1e30 : deep.bailout
  // 以降は画素ごとに調整する。
  const exponent = viewExponent(deep), finest = deepest ? viewExponent(deepest) : exponent, unit = carry ? 0 : exponent
  const parameterFixed = (mask & 3) === 3
  const logDc = parameterFixed ? NEVER : 1 - exponent
  const dc = logDc < -1000 ? 0 : 2 ** logDc
  const listed = referenceValues(program)
  const stored = listed && listed.head + listed.stride * (orbit.period ?? (join ? orbit.length : task.maxIter)) <= MAX_REFERENCE_VALUES ? listed : null
  const linearize = makeLinearizer(program, stored, plan), values = []
  const grow = makeGrowth(parameterFixed)
  const measure = converge && makeLinearizer(converge.residual), residuals = []
  const noise = varies(program) ? makeNoise(parameterFixed) : null, reach = Math.hypot(...deep.size) / 2
  let worst = 0
  let seed, wideSeed = false
  if (converge) {
    // 初回の式は、画面全体で一次式とみなせる場合だけ係数で表す。広い画面では GPU で直接求める。
    const step = makeLinearizer(converge.seed)(...orbit[0], c[0], c[1], dc)
    wideSeed = exponent <= 20
    if (!wideSeed && (!(clampLog(step.limit) > 2 - exponent) || step.mode === 2)) return null
    seed = [...step.a, ...step.b]
  }
  // 参照が脱出しても、隣の画素の差がこの倍率で 1 に届くまでは続きが要る。
  const separated = finest + Math.log2(Math.max(...deep.size))
  const escape = Math.sqrt(bailout) * (1 - 2 ** -14)
  // 画像のトラップは画素の境目で値が跳ぶので、差分がごく小さい範囲だけを飛ばす。
  const curve = (tail <= task.maxIter || deep.sight) && !(trap && isBitmapTrap(trap)) && (usesCubic(program, orbit.length, exponent) || (join && usesCubic(program, 1, exponent))) ? makeJets(program, parameterOperations(program.ops)) : null
  const rimmed = rimWidth(deep, reference, exponent)
  // 参照が単精度の範囲の外へ脱出するかどうか。
  const thrown = !program.converge && !(Math.max(...orbit[orbit.length - 1].map(Math.abs)) < THROWN)
  const rim = []
  // 参照を延ばした分だけ、後で広げる。
  let near = carry ? null : new Float64Array(2 * orbit.length + 64), points = carry ? null : new Float64Array(2 * near.length), total = 0
  let steps = { m: new Float64Array(8 * orbit.length), e: new Float64Array(3 * orbit.length), cubic: curve && [], series: null }, count = 0
  const series = curve && trap ? makeSeries(trap.mode, trapMeasure(trap, c)) : null, traced = []
  const local = new Float64Array(SERIES_VALUES), carried = new Float64Array(SERIES_VALUES)
  // 軌道の途中の点を使わない描画では、先頭の反復をまとめて飛ばせる。画面全体の差分がこの幅に収まる間だけ使う。
  // 軌道配色は、飛ばす反復の集計も合わせて求める。軌道が閉じるまでの点を残す描画では使わない。
  const lead = !(program.history && deepest) && exponent < 900 && !task.cycle &&
    (trap ? !isBitmapTrap(trap) : tail ? marked || tail < task.maxIter : !task.recordOrbit) ? [] : null
  let last = orbit.length - 1, spread = Infinity, startSlope = 0
  // 反復ごとの、画面内の最も遠い点の差分の見積もり（log2）。
  const spreads = hasSeries(program, parameterFixed) && isAnalytic(program) ? [] : null
  // 反復ごとの、収束する画素が出ない差分の幅と、展開係数を使える幅。
  const margins = spreads && converge && !marked && !deepest ? [] : null
  const point = (n) => orbit[n] ?? orbit.tail[n - orbit.length]
  const folds = program.ops.some(({ kind }) => kind === 'abs')
  const pending = [], curves = [], fresh = []
  carry?.begin(JSON.stringify([task.iterationFunction, program.terms, orbit[0], bailout, c, trap, join, orbit.period, !!curve, !!series, stored?.stride]), orbit.length + 1, curve, series)
  // from 番目からの反復の行を、at 番目からへ写す。
  const copyRows = (from, at, length) => {
    near.copyWithin(2 * at, 2 * from, 2 * (from + length))
    points.copyWithin(4 * at, 4 * from, 4 * (from + length))
    steps.m.copyWithin(8 * (at - 1), 8 * (from - 1), 8 * (from - 1 + length))
    steps.e.copyWithin(3 * (at - 1), 3 * (from - 1), 3 * (from - 1 + length))
    for (let k = 0; k < length; k++) {
      rowIds[at - 1 + k] = rowIds[from - 1 + k]
      fresh.push(at - 1 + k)
      if (curve) curves.push(curves[from - 1 + k])
      lead?.push(lead[from + k])
    }
    if (stored) {
      const move = 4 * stored.stride * (at - from), start = 4 * (stored.head + at * stored.stride)
      for (let k = start; k < start + 4 * stored.stride * length; k++) values[k] = values[k - move]
    }
    count += length
    echoes.push([at, from, length])
  }
  const gaps = orbit.gaps && new Map(orbit.gaps.map((gap) => [gap.at, gap])), { coil } = orbit
  // 倍精度の値が同じ点では、一次近似も、前後の点が同じ区間の係数も同じになる。
  const alike = !carry && !gaps && !coil && !isLocked(program), label = alike && hasRepeats(orbit) ? makeLabels() : null, kept = [], rowLabel = label && makeLabels(), rows = [], rowIds = []
  let ahead = -1
  if (label && !series) steps.ids = rowIds
  // 前の群までに求めた、同じ値の点と区間。表の三次の係数はまとめて後で求めるので、写すのもその後にする。
  const alikes = carry && !series && !isLocked(program) && hasRepeats(orbit) ? (carry.alikes ??= { label: makeLabels(), rowLabel: makeLabels(), points: [], rows: [] }) : null, copies = []
  // 軌道の前の方と同じ点が続く区間は、行を写す。反復ごとに記録や集計が要る描画では使わない。
  const twins = alike && !converge && !noise && !spreads && !series && !trap && fixed.twins?.(TWIN_ROWS) || [], plain = twins.length ? new Uint8Array(orbit.length) : null, echoes = []
  let twin = 0
  // 前の群と値の変わらない反復は、行を確かめるだけで進める。反復ごとの記録や集計が要る式では使わない。
  const steady = carry && !noise && !spreads && !series && !converge && !gaps && !program.special && !program.history && returns === NEVER
    ? { carry, orbit, values: stored && values, dc, logDc, folds, lead, grow, exponent, rimmed, radius: Math.sqrt(bailout), tiny: finest > PLAIN_EXPONENT ? TINY_DERIVATIVE : 0, lag: finest - exponent } : null
  for (let n = 0; ; n++) {
    if (!(n & 127) && deep.stopped()) return null
    if (steady && n > home) {
      const from = n
      n = skipSteady(steady, n, Math.min(last - 1, (n | 127) + 1), startSlope)
      if (n > from) {
        count += n - from
        total = n
        spread = steady.spread
        if (!(n & 127)) {
          n--
          continue
        }
      }
    }
    const [x, y] = point(n), old = carry?.seen[n], same = !!old && old.x === x && old.y === y
    let seen = old
    while (twin < twins.length && n >= twins[twin].at + twins[twin].count - 1) twin++
    if (twin < twins.length && n >= twins[twin].at) {
      const { at, from, count: length, base } = twins[twin], first = from + n - at
      let end = plain.indexOf(0, first)
      // 次の点も同じ反復だけを写す。参照の終わりの反復は、続きが要るかどうかを調べる。
      end = Math.min(end < 0 ? Infinity : end - first, at + length - 1 - n, last - n)
      if (end > 0 && n > 1) {
        copyRows(first, n, end)
        fixed.core.sweep(base + n - at, end, grow.compose, (m) => {
          const step = linearize(...fixed.core.points[m], c[0], c[1], dc, n)
          grow(step.a, step.b)
        })
        n += end - 1
        ahead = -1
        continue
      }
    }
    total = n + 1
    if (carry) {
      carry.reserve(n + 1)
      ;({ steps, near, points } = carry)
    } else if (2 * n + 2 > near.length) {
      near = copyInto(new Float64Array(2 * near.length), near)
      points = copyInto(new Float64Array(2 * points.length), points)
    }
    if (!same) {
      // 始点との差は固定小数点のまま引き、仮数と共通の指数に分ける。
      const [u, w] = home ? fixed[n].map((v, i) => extended(v - start[i], precision)) : gapAt(fixed, n, precision)
      const top = Math.max(u[1], w[1])
      seen = { x, y, top, u: u[0] * 2 ** Math.max(-200, u[1] - top), w: w[0] * 2 ** Math.max(-200, w[1] - top), step: null }
      if (alikes) {
        const id = seen.id = alikes.label(x, y), known = alikes.points[id]
        if (known) Object.assign(seen, { step: known.step, settled: known.settled, values: known.values })
        else if (id >= 0) alikes.points[id] = seen
      }
      if (carry) {
        carry.seen[n] = seen
        if (n) steps.next[3 * n - 3] = NaN
      }
    }
    const { top } = seen
    // 同じ点の行は、持ち越した配列に残っている。
    if (!same) {
      near[2 * n] = seen.u
      near[2 * n + 1] = seen.w
      points[4 * n] = x
      points[4 * n + 1] = y
      points[4 * n + 2] = top
    }
    points[4 * n + 3] = 0
    const rimsBefore = rim.length
    // 画面全体の差がごく小さいまま参照が脱出円を越えたら、どの画素もここまでに脱出している。
    const size = Math.hypot(x, y)
    // 円をかすめる画素の内外は、f64 の軌道からも決まらない倍率がある。固定小数点のまま引く。
    if (rimmed > 0 && Math.abs(size - Math.sqrt(bailout)) < RIM)
      rim.push(n, ...extended(fixed.at(n).reduce((sum, v) => sum + v ** 2n, -(deep.fixedRadius ** 2n)), 2 * precision), 0)
    // 閉じた参照は、最後の点が始点と同じなので続きが要らない。
    // 円の外へ DETACHED より離れた点まで参照をたどる画素も、脱出しているか、もう参照から離れている。
    const ended = n >= last && (orbit.period || join || n >= task.maxIter || size > 1.001 * escape + (spread < -20 ? 0 : DETACHED))
    if (ended) break
    let quiet = Infinity
    if (converge) {
      const { re, im, large, limit, bend } = measure(x, y, c[0], c[1], dc)
      residuals.push(re, im)
      // 区間の途中で収束する画素が出ない幅に抑える。
      const room = Math.hypot(re, im) - 1.01 * converge.tolerance
      quiet = n && room > 0 ? Math.min(limit, room / (2 * large + 1e-300), bend > 0 ? Math.sqrt(room / (4 * bend)) : Infinity) : 0
      if (!n) {
        const { peak } = grow(seed.slice(0, 4), seed.slice(4))
        if (spreads) spreads[1] = peak - exponent
        lead?.push(0)
        continue
      }
      if (n >= last) break
    }
    const id = ahead >= 0 ? ahead : label ? label(x, y) : -1
    ahead = -1
    const known = dc <= seen.settled ? seen.step : null, again = kept[id]
    let step = known ?? again?.step ?? linearize(x, y, c[0], c[1], dc, n, point)
    const coiled = coil && (n < coil.ends ? n % coil.length === coil.at && coil : coil.last?.at === n && { ...coil, ...coil.last })
    const gap = gaps?.get(n) ?? (coiled ? coilGap(coiled, (k) => linearize(...point(k), c[0], c[1], dc, k)) : null)
    if (stored) {
      const at = 4 * (stored.head + n * stored.stride)
      while (values.length < at + 4 * stored.stride) values.push(0)
      if (known) {
        put(values, 0, carry.once)
        put(values, at, seen.values)
      } else if (again) {
        for (let k = 0; k < 4 * stored.stride; k++) values[at + k] = values[again.at + k]
      } else {
        linearize.write(stored.once, values, 0)
        linearize.write(stored.row, values, at)
        if (carry) {
          carry.once = values.slice(0, 4 * stored.head)
          seen.values = values.slice(at, at + 4 * stored.stride)
        }
      }
    }
    if (carry && !known) {
      seen.step = { ...step, a: step.a.slice(), b: step.b.slice() }
      seen.settled = dc <= step.settled ? step.settled : -1
    }
    if (id >= 0 && !again) {
      step = { ...step, a: step.a.slice(), b: step.b.slice() }
      kept[id] = { step, at: stored && 4 * (stored.head + n * stored.stride) }
    }
    // 展開した特殊関数は項数を固定している。有効範囲の外に出た参照では、差分の係数も使えない。
    if (program.special && n < last && n + 1 !== join && !gap) {
      const next = point(n + 1), size = Math.hypot(...next)
      if (size < 1e6 && !(Math.hypot(step.re - next[0], step.im - next[1]) < 1e-5 * (1 + size + Math.hypot(x, y)))) return null
    }
    if (n === home) startSlope = clampLog(step.large)
    if (n < orbit.length - 1) lead?.push(step.lost ? 0 : Math.min(quiet, step.limit))
    // 倍精度の範囲より始点へ近づいた点の微分は、固定小数点の点から求める。
    const faint = !gap && n > home && !parameterFixed && step.large < 2 ** LEAST_SLOPE && spread + exponent > -LEAST_SLOPE - 60 && !program.history && !program.special && (fixed.slope?.(n) ?? exactSlope(program, fixed.at(n), fixedC, precision, n))
    const growth = gap ? grow.compose(gap.across, gap.lift ?? 0, gap.shear.m, gap.shear.e) : faint ? grow.compose(faint.a.m, faint.a.e, faint.b.m, faint.b.e) : grow(step.a, step.b), arrived = spread
    spread = growth.peak - exponent
    if (spreads) spreads[n + 1] = spread
    if (margins) margins[n] = { quiet, limit: step.limit }
    if (gap) Object.assign(step, { radius: 0, limit: 0, mode: 0 })
    if (noise && spread < 0) worst = Math.max(worst, noise(step.a, step.b, step.slope, Math.hypot(...step.b)))
    if (n >= last) {
      if (growth.mean > separated || !(n + 1 < fixed.length || deep.extendReference(orbit))) break
      last++
    }
    // 履歴の点の差分は展開係数に含められない。
    let mode = step.mode === 2 && program.history ? 1 : step.mode
    // 倍精度でも 0 になるほど軸に近い点。
    if (!mode && !gap && folds && fixed.at(n).some((v, i) => v && !point(n)[i])) mode = 1
    if (!mode && !gap && finest > PLAIN_EXPONENT && step.large < TINY_DERIVATIVE) {
      // 差分は始点からの距離までしか育たない。参照の先頭へ戻った直後だけは任意の大きさになる。
      // δc より十分小さくなる積は消えても影響しない。
      const reach = n ? Math.min(0, top + 2) : 0
      // 先頭が折れ目の上にある式は、二次の項を幅 0 でしか測れない。高次の項が残るかどうか分からないので、記録を付ける。
      if ((!n && !step.limit) || Math.max(clampLog(step.large) + reach, clampLog(step.bend) + 2 * reach) > logDc - 26 - (finest - exponent)) mode = 1
    }
    if (mode) pending.push([n, mode, step.limit])
    // 飛ばす反復の記録を省く描画では、記録を持つ点を写さない。
    if (plain && n > 1 && n < last && rim.length === rimsBefore && !(mode && lead)) plain[n] = 1
    if (n > 0 && !program.history) {
      const k = count++
      // 参照を延ばした場合だけ、初めの長さでは足りなくなる。
      if (!carry && 8 * k >= steps.m.length) for (const key of ['m', 'e']) {
        const wider = new Float64Array(2 * steps[key].length)
        wider.set(steps[key])
        steps[key] = wider
      }
      // 次の点が脱出円に触れない幅も必要。
      const next = point(n + 1), distance = escape - Math.hypot(...next)
      // 始点へ戻る点を飛び越えると、その点での比較が抜ける。画面内の差より始点からずっと遠い点は、比較に使われない。
      const passes = returns === NEVER || top >= returns + 2 || arrived < top - HOME_GAP
      let turn = Infinity
      if (curve) {
        // 微分が 0 の始点のすぐ近くを通る反復は、参照の先頭からの差分に直さないと δc の桁が残らない。
        // 差分がその距離に届く画素だけは飛ばさず、一反復ずつ進めて乗り換えさせる。
        seen.away ??= top + clampLog(Math.hypot(seen.u, seen.w))
        seen.moved ??= Math.max(clampLog(step.large) + seen.away, clampLog(step.bend) + 2 * seen.away)
        seen.shift ??= clampLog(singularValues(step.b)[1])
        if (seen.moved > Math.max(seen.shift + logDc - (finest - exponent) + 4, startSlope + seen.away + 2)) turn = 2 ** (seen.away - 1)
      }
      if (carry) {
        // この反復の写像は、前後の点と、参照の先頭へ乗り換えさせる距離だけで決まる。
        const { next: from, when } = steps, at = 3 * k
        // 三次式を使う差分の上限より遠ければ、距離が変わっても写像は変わらない。
        turn = Math.min(turn, step.limit, CUBIC_LIMIT)
        if (known && logDc <= steps.settled[k] && from[at] === next[0] && from[at + 1] === next[1] && from[at + 2] === turn) {
          renewFloor(steps, k, logDc)
          continue
        }
        from[at] = next[0]
        from[at + 1] = next[1]
        from[at + 2] = turn
        when[k] = carry.turn
        const ahead = alikes && seen.id >= 0 ? alikes.label(next[0], next[1]) : -1
        const row = ahead >= 0 ? alikes.rowLabel(seen.id * 2 ** 24 + ahead, turn) : -1, model = alikes?.rows[row]
        // 写す元の行は、この群でも同じ点から同じ点へ進み、値が変わっていないものに限る。
        if (model < k && carry.seen[model + 1].id === seen.id && logDc <= steps.settled[model] && [...next, turn].every((v, i) => v === from[3 * model + i])) {
          copies.push(model, k)
          continue
        }
        if (row >= 0) alikes.rows[row] = k
        clearNode(steps, k)
      }
      if (id >= 0) {
        ahead = label(next[0], next[1])
        const row = ahead < 0 ? -1 : rowLabel((2 * id + Number(passes)) * 2 ** 24 + ahead, turn)
        rowIds[k] = row
        if (row >= 0) {
          const twin = rows[row]
          if (twin >= 0) {
            copyRow({ m: steps.m, e: steps.e }, twin, k)
            fresh.push(k)
            if (curve) curves.push(curves[twin])
            continue
          }
          rows[row] = k
        }
      } else rowIds[k] = -1
      const drift = singularValues(step.b)[1] * dc, margin = trap && (!series || (coil && n > coil.at && n <= coil.at + coil.cycle)) ? Math.min(distance, TRAP_TOLERANCE, trapMargin(trap, ...next)) : distance
      const room = !passes ? -1 : margin - drift
      if (carry) steps.settled[k] = settledLimit(SETTLED * margin / drift, logDc)
      const m = [...step.a, ...step.b]
      const e = [normalize(m, 0, 0), normalize(m, 4, 0), room > 0 ? clampLog(Math.min(step.radius, quiet, room / (step.large + 1e-300))) : NEVER]
      put(steps.m, k * 8, m)
      put(steps.e, k * 3, e)
      fresh.push(k)
      if (curve) curves.push({ reach: reachOf(step.a, 0), limit: step.radius > 0 && room > 0 ? Math.min(step.limit, quiet, turn) : 0,
        room, large: step.large, exponent, unit, parameterFixed })
    }
  }
  const noisy = worst * reach * 2 ** -24 > MAX_NOISE
  if (tail && !marked) lead?.splice(task.maxIter - tail)
  // 周期点へ乗り換える前の点までしか、差分をまとめて進められない。
  if (join) lead?.splice(join - 1)
  if (orbit.gaps) lead?.splice(orbit.gaps[0].at)
  if (coil) lead?.splice(coil.at)
  const range = lead && { allowed: lead, last, exponent, escape }
  // 共有する表では、最も広い画角の差分を下の guide でも使う。
  const outer = deepest && range && traceLead(deep, reference, range, home)
  if (carry?.views && range && carry.guide === undefined) {
    const [wide, deepest] = carry.views(reference)
    carry.guide = makeGuide(wide, wide.references[0], deepest, range, traceLead(wide, wide.references[0], range, home), trap)
  }
  const guide = carry?.guide ?? null
  const prefix = noisy ? makePrefix(deep, reference, last, exponent, escape) : range && makeLead(deep, reference, range, guide, outer, plan, trap, marked)
  // 丸めを避ける場合は末尾まで多項式を使うので、周期の判定では一反復ずつ進める。
  const leap = !!lead && !(marked && !prefix) && !(noisy && (tail || trap || program.history))
  // 先頭を飛ばせない通常の配色では、長い履歴を共有バッファに置く従来の経路の方が速い。軌道の配色と周期、対数などを含む式はこの経路だけで描ける。
  if (plan && deep.bufferedHistory && !program.rich && !trap && !task.recordOrbit && !(leap && prefix)) return null
  if (deep.stopped()) return null
  const extraBase = Math.ceil(total / 2), extra = []
  // 共有する表は画角ごとに飛ばす長さが違うので、記録をすべて残す。
  const known = prefix && leap && !deepest && !carry ? prefix.values[2] : 0
  // 先頭をまとめて飛ばした画素が、残りの反復で読む参照の点は、飛ばした先と、乗り換えた後の先頭だけになる。
  // 通常の配色の表は、先頭から進める CPU の計算でも使うので省かない。
  const idle = (trap || tail) && known && !join && !orbit.gaps ? [task.maxIter - known + 2, known - 1] : [0, 0]
  if (deep.sight) keepUnseen(deep.sight.distance, steps, curves, fresh, count, logDc, rowIds)
  // 三次の係数は、飛ばす番号が決まってから、使う反復だけで求める。
  const bents = []
  for (let i = 0; i < curves.length; i++) {
    if (!(i & 127) && deep.stopped()) return null
    const k = fresh[i]
    let bent = []
    if (k >= idle[0] && k < idle[1]) {
      steps.e[k * 3 + 2] = NEVER
      rowIds[k] = IDLE_ROW
      for (let i = 0; i < CUBIC_VALUES; i++) bent.push(NEVER)
    } else if (rowIds[k] >= 0 && bents[rowIds[k]]) {
      bent = bents[rowIds[k]]
    } else {
      const jets = curve(...point(k + 1), c[0], c[1], k + 1), room = cubicStep(jets, curves[i], steps.e[k * 3], bent)
      if (carry) {
        steps.settled[k] = Math.min(steps.settled[k], settledLimit(room, logDc))
        keepFloor(steps, k, jets.floors, logDc)
      }
      if (rowIds[k] >= 0) bents[rowIds[k]] = bent
    }
    put(steps.cubic, k * CUBIC_VALUES, bent)
  }
  for (let i = 0; i < copies.length; i += 2) carry.copyRow(copies[i], copies[i + 1])
  // 一反復の演算が多い式では、参照を離れた画素を、平面のマスごとに覚えた写像で進める。この表を読むカーネルだけが deep.mapped を立てる。
  // 途中の点を見ない通常の配色では、複数の反復もまとめる。
  const together = !trap && !tail && !marked && !task.recordOrbit
  const atlas = deep.mapped && !deepest && hasAtlas(program, parameterFixed) && isAnalytic(program) ? surveyView(deep, reference, program, { limit: task.maxIter, bailout, together }) : null
  // 差分が三次までの展開係数の範囲を越える画素のために、高次の級数を加える。
  const distant = spreads && !atlas ? buildSeries(deep, reference, last, (n) => n >= Math.max(home, known) && spreads[n] > SERIES_SPREAD, marked) : null
  if (deep.stopped()) return null
  // 参照に沿う間、どの反復も級数か展開係数で進められ、収束する画素も出ないなら、差分の式と残差の差分を省いたカーネルで描ける。
  // 参照の終わり近くで画素が散らばっていれば、残りは参照を離れて進めるので、係数も要らない。
  const begin = Math.max(home, known), expanded = new Set()
  // 画面の端の画素が参照を離れて表で進む反復では、残りの画素もそこで離れる。参照の記録は要らない。
  const leaves = (n) => !!(atlas && spreads) && spreads[n] > ATLAS_EXPONENT
  let lean = !!(distant || (atlas && spreads)) && !!margins
  for (let n = begin; n < last; n++) if (leaves(n)) points[4 * n + 3] = UNRECORDED
  for (let n = begin; lean && n < last; n++) if (!distant?.covers(n) && !leaves(n)) {
    if (margins[n]?.quiet > 2 ** (spreads[n] + 0.5)) expanded.add(n)
    else lean = atlas ? spreads[n] > ATLAS_SPREAD : last - n <= LEAN_TAIL && spreads[n] > LEAN_SPREAD
  }
  if (lean) {
    const listed = new Set(pending.map(([n]) => n))
    for (const n of expanded) if (!listed.has(n)) pending.push([n, 2, margins[n].limit])
    for (const entry of pending) {
      const n = entry[0]
      if (!margins[n]) continue
      if (expanded.has(n)) entry[1] = 2
      // この幅より遠い画素は収束していることもあるので、参照を離れて確かめる。
      entry[2] = Math.min(entry[2], margins[n].quiet)
    }
  }
  const spare = pending.filter(([n]) => n < known).length * program.ops.length > SPARE_RECORDS
  // 途中の値の記録がなければ、その値から差分を求める式はカーネルに要らない。
  let recorder, expansion, precise = false, records = 0
  for (let [n, mode, limit] of pending) {
    // 全画素が飛ばす反復と、級数で進める反復の記録を省いた印。参照の先頭へ戻った画素や、級数の範囲を外れた画素だけが読む。
    if ((n < known && (spare || (n > idle[0] && n <= idle[1]))) || distant?.covers(n) || leaves(n)) {
      points[4 * n + 3] = UNRECORDED
      continue
    }
    if (deep.stopped()) return null
    let record
    if (mode === 2) {
      expansion ??= makeExpansion(deep.evaluate, precision, mask, readsParameter(program))
      const round = orbit.rough?.c && roundExpansion(orbit.rough, point(n), limit)
      try {
        record = round ? [...round.values, ...round.exponents.map((v) => Math.max(NEVER, v)), clampLog(Math.min(2 ** -9, limit)), 0, 0] : expansion(fixed.at(n), fixedC, limit, n)
      } catch (error) {
        if (!(error instanceof RangeError)) throw error
      }
    }
    if (!record) {
      mode = 1
      recorder ??= makeRecorder(program, precision, plan)
      const point = fixed.at(n), seen = carry?.seen[n]
      // 全桁が同じ点の記録は、前の群で求めた値を使う。
      if (seen?.point && seen.precision === precision && [...point, ...fixedC].every((v, i) => v === seen.point[i])) record = seen.record
      else record = recorder(point, fixedC, n, fixed)
      if (seen) Object.assign(seen, { precision, point: [...point, ...fixedC], record })
    }
    if (expanded.has(n) && (mode !== 2 || !(record[37] > spreads[n]))) lean = false
    if (mode !== 2) precise = true
    points[4 * n + 3] = (mode === 2 ? -1 : 1) * (extraBase + extra.length / 4)
    for (const value of record) extra.push(value)
    if (extra.length > MAX_TABLE_VALUES) return null
    records++
  }
  // 同じ点の記録は一つで足りる。
  for (const [at, from, length] of echoes) for (let k = 0; k < length; k++) points[4 * (at + k) + 3] = points[4 * (from + k) + 3]
  for (const k of series ? fresh : []) {
    carried.fill(0)
    const map = describeMap(steps.cubic, k * CUBIC_VALUES, { m: steps.m, x: k * 8, ka: steps.e[k * 3], kb: steps.e[k * 3 + 1], exponent: unit, narrow: carry ? 2 ** -exponent : 1, still: parameterFixed })
    if (map) {
      series.expand(...point(k + 2), local)
      series.pull(local, 0, map, carried)
    }
    put(steps.series ?? traced, k * SERIES_VALUES, carried)
  }
  if (deep.stopped()) return null
  if (series) steps.series ??= traced
  const levels = program.history || (tail > task.maxIter && !deep.sight) ? [] : buildTable(steps, last - 1, logDc, series, join, idle[1] > idle[0], carry)
  const ladder = join ? buildLadder(steps, orbit, logDc, task.maxIter) : coil ? buildCoil(steps, coil, logDc) : null
  const used = levels.length
  if (ladder) levels.push(ladder)
  const summaries = trap && !series && used ? summarizeTrap(trap, last - 1, (k) => point(k + 2), c, levels.length) : null
  // 始点との差、下位の桁、記録、各段の区間を一つのバッファにまとめる。
  const stride = summaries ? 4 : curve ? 3 + CUBIC_STRIDE + (series ? SERIES_STRIDE : 0) : 3
  const low = extraBase + extra.length / 4
  const residualBase = low + extraBase
  const planBase = residualBase + Math.ceil(residuals.length / 4)
  const valueBase = planBase + (plan ? plan.table.length / 4 : 0)
  const rimBase = valueBase + values.length / 4
  const prefixBase = rimBase + 1 + rim.length / 4
  const gapBase = prefixBase + (prefix?.values.length ?? 0) / 4, passages = orbit.gaps ?? []
  const guardBases = [gapBase + passages.length * GAP_ROWS]
  for (const { guards } of passages) guardBases.push(guardBases.at(-1) + 2 * guards.length)
  const gapRows = [...passages.flatMap((gap, k) => gapValues(gap, guardBases[k], gap.guards.length)), ...passages.flatMap(guardValues)]
  orbit.gaps?.forEach(({ at }, k) => {
    points[4 * at + 3] = -(GAP_MARK + 2 * (gapBase + k * GAP_ROWS))
  })
  if (coil) for (let n = coil.at; n < Math.min(last, coil.ends); n += coil.length) points[4 * n + 3] = -GAP_MARK
  if (coil?.last?.at < last) points[4 * coil.last.at + 3] = -GAP_MARK - 2
  // 軌道配色では、周回をまとめた部分の集計を、一周分だけ持つ。
  const turns = !coil ? [] : trap ? summarizeLap(trap, coil.cycle, (k) => point(coil.at + 2 + k), c) : coil.turns?.values ?? []
  const turnBase = gapBase + gapRows.length / 4, distantBase = turnBase + turns.length / 4
  let size = distantBase + (distant?.values.length ?? 0) / 4
  const bases = levels.map(({ length }) => {
    const at = size
    size += length * stride
    return at
  })
  // 覚えた写像の表は、後から広げられるように最後へ置く。
  const cellsBase = size, cells = atlas?.atlas.rows(together, marked)
  size += (cells?.length ?? 0) / 4
  if (size > MAX_TABLE_VALUES) return null
  const table = new Float32Array(size * 4)
  table.set(near.subarray(0, 2 * total))
  table.set(extra, extraBase * 4)
  table.set(residuals, residualBase * 4)
  if (plan) table.set(plan.table, planBase * 4)
  table.set(values, valueBase * 4)
  table.set([rim.length / 4, ...splitPair(bailout), distant ? distantBase : atlas ? cellsBase : 0, ...rim], rimBase * 4)
  if (distant) table.set(distant.values, distantBase * 4)
  if (cells) table.set(cells, cellsBase * 4)
  if (prefix) table.set(prefix.values, prefixBase * 4)
  table.set(gapRows, gapBase * 4)
  table.set(turns, turnBase * 4)
  if (coil?.turns && !trap) {
    // 始点の行の空きに、内側とみなす 1 - |乗数| の下限を置く。この値は、集合の縁までの距離より小さくならない。
    // 縁が画素の 1/8 より近くを通る画素は、脱出するとしても事実上終わらないので、内側に含める。画素が乗数の丸めより細かければ、確かな画素だけを決める。
    const pixel = coil.turns.unit - separated - 3
    table[(turnBase + 3) * 4 + 2] = pixel > SLOPE_NOISE ? -(2 ** Math.min(pixel, -12)) : 2 ** SLOPE_NOISE
  }
  // f32 の軌道に足すと f64 相当になる下位の桁。周期の判定にだけ使う。
  for (let n = 0; n <= last; n++) {
    const [x, y] = point(n)
    table[low * 4 + 2 * n] = x - Math.fround(x)
    table[low * 4 + 2 * n + 1] = y - Math.fround(y)
  }
  levels.forEach(({ m, e, cubic, series: traces, length }, l) => {
    const summary = summaries?.[l]
    for (let i = 0, at = bases[l] * 4; i < length; i++, at += stride * 4) {
      for (let k = 0; k < 8; k++) table[at + k] = m[i * 8 + k]
      for (let k = 0; k < 3; k++) table[at + 8 + k] = e[i * 3 + k]
      if (summary) for (let k = 0; k < 5; k++) table[at + 11 + k] = summary[i * 5 + k]
      if (!cubic) continue
      // 周回をまとめた段の集計は、一周分の和から求めるので、級数を持たない。
      const limit = traces ? clampLog(series.range(traces, i * SERIES_VALUES)) : Infinity
      const radius = Math.min(cubic[i * CUBIC_VALUES + 22], limit), unit = writeCubic(cubic, i * CUBIC_VALUES, radius, table, at + 12, carry ? 2 ** -exponent : 1)
      table[at + 11] = unit
      table[at + 12 + 22] = unit > NEVER ? radius : NEVER
      if (!traces) continue
      table[at + 10] = unit > NEVER ? Math.min(table[at + 10], radius) : NEVER
      if (unit > NEVER) series.write(traces, i * SERIES_VALUES, table, at + 4 * (3 + CUBIC_STRIDE), unit)
    }
  })
  // 表を外れた標本の一覧から、軌道が通るマスを加えた新しい表を作る。place は標本の画素の位置を返す。
  const widen = async (list, place, sampler) => {
    const every = Math.max(1, Math.floor(list.length / (sampler ? CHASED_PIXELS : GROWTH_PIXELS))), picked = []
    for (let i = 0; i < list.length; i += every) picked.push(place(list[i]))
    const grown = (await atlas.grow(picked, sampler))?.rows?.(together, marked)
    if (!grown) return null
    const wider = new Float32Array(cellsBase * 4 + grown.length)
    wider.set(table.subarray(0, cellsBase * 4))
    wider.set(grown, cellsBase * 4)
    return wider
  }
  return { points: new Float32Array(points.subarray(0, 4 * total)), table, bases: bases.slice(0, used), low, stride, cubic: !!curve, distant: !!distant, shifted: !!atlas?.atlas.shifted, settled: atlas?.settled, settle: atlas?.settle, atlas: atlas && widen, lean, precise, valued: stored ? valueBase : 0, rim: rimBase, rimWidth: rimmed, thrown, ...(coil && { coil: { ...coil, base: bases[used], rows: ladder.length - Number(!!coil.last), degree: coil.turns?.degree ?? 0, turnBase } }), ...(join && { loop: { join, cycle: orbit.cycle, base: bases[used], rounds: ladder.length, shift: orbit.offset, turn: orbit.turn } }), ...(orbit.gaps && { gap: { at: orbit.gaps[0].at, base: gapBase } }), exponent, last, records, slots: plan?.slots ?? 0, plan: planBase, ...(prefix?.values[2] >= 0 && { prefix: prefixBase, degree: prefix.degree, leap }), ...(deepest && prefix && { lead: { range, guide: makeGuide(deep, reference, deepest, range, outer) } }), ...(converge && { seed, wideSeed, residuals: residualBase }) }
}
