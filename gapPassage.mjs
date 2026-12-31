// 周期点が消えた跡（尖点や円の付け根のすぐ外）を抜ける、極端に長い区間を一つの写像にまとめる。
// 一周期分の写像 F を、dw/dt=v(w) を時間 1 だけ進める流れとみなす。t=∫dw/v(w) が反復の回数になるので、
// 10^100 回の反復も積分の両端だけから求まる。F は値だけを円周上で標本化して級数に直すので、式の形には依存しない。
import { fixedFormula } from './customFixedFormula.mjs'
import { makeFolds } from './customFixedMath.mjs'
import { fixedPoint, readNumber } from './deepReference.mjs'

const MAX_TERMS = 72, MAX_POINTS = 8
// 桁が多いと一項ごとの計算が重い。項を減らし、周期点へもっと近づいてから使う。
const LONG_NEED = 160, LONG_TERMS = 48
const DELAY_TERMS = 10, ADVANCE_TERMS = 4
const PATH_STEPS = 4000
// 折り目をまたがないことを確かめる、道の途中の点の数と、条件の数の上限。
const GUARD_STEPS = 24, MAX_GUARDS = 512
// 遅れの係数を求めるときの、回数の誤差の上限（2 の冪）。
const SLOPE_NEED = 30
// 周期点の間隔に対する、流れの主要部だけで表せる距離。
const WIDE = 2 ** 10
const absolute = (v) => (v < 0n ? -v : v)
const bitLength = (v) => (v ? absolute(v).toString(2).length : 0)

// bits 桁の複素数の四則。値の大きさに上限を設けない。
function complexMath(bits) {
  const shift = BigInt(bits), one = 1n << shift
  const mul = ([a, b], [c, d]) => {
    const p = a * c, q = b * d
    return [(p - q) >> shift, ((a + b) * (c + d) - p - q) >> shift]
  }
  const div = ([a, b], [c, d]) => {
    const size = c * c + d * d
    if (!size) return null
    return [((a * c + b * d) << shift) / size, ((b * c - a * d) << shift) / size]
  }
  const add = ([a, b], [c, d]) => [a + c, b + d], sub = ([a, b], [c, d]) => [a - c, b - d]
  const scale = ([a, b], n) => [a * n, b * n], ratio = ([a, b], n) => [a / n, b / n]
  return { bits, one: [one, 0n], zero: [0n, 0n], add, sub, mul, div, scale, ratio }
}

// 値を、倍精度の仮数と 2 の指数に分ける。
export function scaled(value, bits) {
  const top = Math.max(...value.map(bitLength))
  if (!top) return { m: [0, 0], e: -Infinity }
  const drop = BigInt(Math.max(0, top - 60))
  return { m: value.map((v) => Number(v >> drop) * 2 ** (Number(drop) - top)), e: top - bits }
}
// 計算の丸めだけが残った成分を 0 にする。折り目の線上の画素は余裕がちょうど 0 なので、残りの符号で反対側とみなさない。
const quiet = (values, digits) => {
  const least = Math.max(...values.map(Math.abs)) * 2 ** -digits
  return values.map((v) => (Math.abs(v) < least ? 0 : v))
}
const log2Size = (value, bits) => {
  const { m, e } = scaled(value, bits)
  return e === -Infinity ? e : Math.log2(Math.hypot(...m)) + e
}

// 倍精度の複素多項式 c[0]+c[1]w+... の根。
function smallRoots(c) {
  const n = c.length - 1
  const mul = ([a, b], [p, q]) => [a * p - b * q, a * q + b * p]
  const div = ([a, b], [p, q]) => { const s = p * p + q * q; return [(a * p + b * q) / s, (b * p - a * q) / s] }
  const lead = c.map((v) => div(v, c[n]))
  let roots = Array.from({ length: n }, (_, k) => [Math.cos(2 * Math.PI * k / n + 0.7), Math.sin(2 * Math.PI * k / n + 0.7)])
  for (let step = 0; step < 200; step++) {
    let moved = 0
    roots = roots.map((z, i) => {
      let value = [1, 0]
      for (let k = n - 1; k >= 0; k--) { value = mul(value, z); value = [value[0] + lead[k][0], value[1] + lead[k][1]] }
      let below = [1, 0]
      roots.forEach((other, j) => { if (j !== i) below = mul(below, [z[0] - other[0], z[1] - other[1]]) })
      const move = div(value, below)
      moved = Math.max(moved, Math.hypot(...move))
      return [z[0] - move[0], z[1] - move[1]]
    })
    if (moved < 1e-14) break
  }
  return roots.every((z) => z.every(Number.isFinite)) ? roots : null
}

/**
 * 一周期の写像を流れに直す。base は周期点の近く、entry は隙間に入る点。need は、反復回数の誤差の上限（2^-need）。
 * signs は、絶対値などの折り目で使う側。戻り値の time は、二点の間を進む回数を返す。
 */
function makeFlow({ formula, bits, c, period, base, entry, need, stopped, signs = null }) {
  const folds = signs && makeFolds(), { evaluate, math } = fixedFormula(formula, bits, folds, true), C = complexMath(bits), shift = BigInt(bits)
  const cycle = (z) => {
    const frame = { z, c, n: 0, history: [] }
    folds?.start(signs)
    for (; frame.n < period; frame.n++) {
      if (!(frame.n & 127) && stopped()) return null
      if (!(frame.z = evaluate(frame))) return null
    }
    return frame.z
  }
  // 周期点と乗数は、回数の二乗に反比例する精度が要る。ごく小さい円の上の 4 点から求める。
  const near = BigInt(Math.floor(bits / 5)), tiny = 1n << (shift - near)
  const slopeAt = (z) => {
    let sum = C.zero
    for (const turn of [[1n, 0n], [0n, 1n], [-1n, 0n], [0n, -1n]]) {
      const value = cycle(C.add(z, C.scale(turn, tiny)))
      if (!value) return null
      sum = C.add(sum, C.mul(C.sub(value, z), C.scale([turn[0], -turn[1]], 1n << shift)))
    }
    return C.sub(C.scale(C.ratio(sum, 4n), 1n << near), C.one)
  }
  let excess
  for (let k = 0; ; k++) {
    const value = cycle(base)
    if (!value || k > 12 || !(excess = slopeAt(base))) return null
    const gap = C.sub(value, base)
    if (log2Size(gap, bits) < 6 - bits) break
    const move = C.div(gap, excess)
    if (!move) return null
    base = C.sub(base, move)
  }
  const far = log2Size(C.sub(entry, base), bits)
  // 標本を取る円の半径。入口までの距離の 4〜8 倍の、2 の冪にする。
  const radius = Math.floor(far) + 3
  if (!(far < 0) || radius >= 0) return null
  const down = BigInt(-radius), inner = (z) => C.sub(z, base).map((v) => v << down), outer = (x) => C.add(base, x.map((v) => v >> down))
  const sample = (count) => {
    const turn = math.sincos(2n * math.pi() / BigInt(count)), points = [C.one]
    for (let k = 1; k < count; k++) points.push(C.mul(points[k - 1], turn))
    const values = []
    for (const p of points) {
      const value = cycle(outer(p))
      if (!value) return null
      values.push(inner(value))
    }
    return (k) => {
      let sum = C.zero
      for (let j = 0; j < count; j++) {
        const p = points[(j * k) % count]
        sum = C.add(sum, C.mul(values[j], [p[0], -p[1]]))
      }
      return C.ratio(sum, BigInt(count))
    }
  }
  const rough = sample(16)
  if (!rough) return null
  let decay = -24
  for (let k = 2; k < 8; k++) decay = Math.max(decay, log2Size(rough(k), bits) / (k - 1))
  if (!(decay < 0.5)) return null
  let terms = Math.max(6, Math.ceil((need + 8) / (2 - decay)) + 2)
  // 速度の級数の係数は、次数の階乗の程度で育つ。桁が多いときは、その分だけ項を足す。
  if (need > LONG_NEED) while (terms <= LONG_TERMS && terms * (2 - decay - Math.log2(Math.max(1, terms / 17))) < need + 8) terms++
  if (terms > (need > LONG_NEED ? LONG_TERMS : MAX_TERMS)) return { short: true }
  const read = sample(Math.min(4 * terms, Math.max(terms + 4, Math.ceil((need + 8) / Math.max(0.5, -decay)) + 4)))
  if (!read) return null
  const f = Array.from({ length: terms + 1 }, (_, k) => read(k))
  if (log2Size(f[0], bits) > -need) return null
  f[0] = C.zero
  f[1] = C.add(C.one, excess)
  // 合成の作用素 g→g∘F の対数を id に施すと、流れの速度 v になる。
  const powers = [null, f]
  for (let k = 2; k <= terms; k++) {
    const next = Array.from({ length: terms + 1 }, () => C.zero)
    for (let i = k - 1; i < terms; i++) for (let j = 1; i + j <= terms; j++) next[i + j] = C.add(next[i + j], C.mul(powers[k - 1][i], f[j]))
    powers.push(next)
  }
  let change = f.slice(), v = f.map(() => C.zero)
  change[1] = C.sub(change[1], C.one)
  for (let n = 1; n <= terms; n++) {
    if (stopped()) return null
    v = v.map((value, i) => C.add(value, C.ratio(change[i], BigInt(n % 2 ? n : -n))))
    const next = change.map(([a, b]) => [-a, -b])
    for (let k = 1; k <= terms; k++) if (change[k][0] || change[k][1]) for (let i = 1; i <= terms; i++) next[i] = C.add(next[i], C.mul(change[k], powers[k][i]))
    change = next
  }
  v[1] = math.functions.complexLog(f[1])
  const at = (series, x) => series.reduceRight((sum, value) => C.add(C.mul(sum, x), value), C.zero)
  const slopeOf = (series) => series.slice(1).map((value, k) => C.scale(value, BigInt(k + 1)))
  const start = inner(entry), speed = slopeOf(v)
  // 入口よりずっと内側にある速度の零点が、すり抜ける周期点になる。
  const size = v.map((value) => log2Size(value, bits)), reach = log2Size(start, bits) - 1
  let count = 1
  for (let k = 2; k <= Math.min(MAX_POINTS, terms); k++) if (size[k] + k * reach > size[count] + count * reach) count = k
  if (count < 2) return null
  const unit = size[1] === -Infinity ? null : (size[1] - size[count]) / (count - 1)
  if (unit === null || !Number.isFinite(unit)) return null
  const spread = Math.round(unit)
  // 根の大きさを 1 前後にそろえた、速度の主要部。
  const lead = Array.from({ length: count }, (_, k) => {
    const { m, e } = scaled(v[k + 1], bits), power = e === -Infinity ? 0 : 2 ** Math.max(-1000, e + k * spread - size[1])
    return m.map((value) => value * power)
  })
  const roots = smallRoots(lead)
  if (!roots) return null
  const zeros = [C.zero]
  for (const root of roots) {
    let x = root.map((value) => fixedPoint(value, spread, bits))
    for (let k = 0; k < 12; k++) {
      const move = C.div(at(v, x), at(speed, x))
      if (!move) return null
      x = C.sub(x, move)
      if (log2Size(move, bits) < 8 - bits + Math.max(0, -size[1])) break
    }
    zeros.push(x)
  }
  // v=Π(x-x_i)·u と分け、1/v を極と正則な級数の和に直す。
  let rest = v
  const divide = (series, x) => {
    const out = Array(series.length - 1)
    let carry = C.zero
    for (let k = series.length - 1; k >= 1; k--) out[k - 1] = carry = C.add(C.mul(carry, x), series[k])
    return out
  }
  for (const x of zeros) rest = divide(rest, x)
  const inverse = []
  for (let k = 0; k <= terms; k++) {
    let sum = k ? C.zero : C.one
    for (let j = 1; j <= Math.min(k, rest.length - 1); j++) sum = C.sub(sum, C.mul(rest[j], inverse[k - j]))
    const value = C.div(sum, rest[0])
    if (!value) return null
    inverse.push(value)
  }
  let smooth = inverse
  for (const x of zeros) smooth = divide(smooth, x)
  const area = [C.zero, ...smooth.map((value, k) => C.ratio(value, BigInt(k + 1)))]
  const weights = zeros.map((x) => C.div(C.one, at(speed, x)))
  if (weights.some((w) => !w)) return null
  // 入口から主要部の流れをたどり、周期点の間を抜ける向きと、出口での偏角を調べる。
  const field = (x, y) => {
    let a = 0, b = 0
    for (let k = count - 1; k >= 0; k--) [a, b] = [a * x - b * y + lead[k][0], a * y + b * x + lead[k][1]]
    return [a * x - b * y, a * y + b * x]
  }
  const all = [[0, 0], ...roots]
  const enter = scaled(start, bits)
  if (enter.e - spread > 1000 / count) return null
  const edge = 2 ** (enter.e - spread)
  const first = enter.m.map((value) => value * edge), begin = Math.hypot(...first)
  // 周期点から遠い所の流れは、一番高い次数の項だけで決まる。-1/(νLw^ν) は、そこを過ぎた時間になる。
  const order = count - 1, [p0, q0] = lead[order]
  const clock = ([x, y]) => {
    const size = -order * Math.log(Math.hypot(x, y)), turn = -order * Math.atan2(y, x), rate = -1 / (order * (p0 * p0 + q0 * q0)), unit = Math.exp(size)
    const c = Math.cos(turn) * unit, d = Math.sin(turn) * unit
    return [rate * (c * p0 + d * q0), rate * (d * p0 - c * q0)]
  }
  const place = ([s, t], [x, y]) => {
    const size = s * s + t * t, rate = -1 / (order * size * (p0 * p0 + q0 * q0))
    const c = rate * (s * p0 - t * q0), d = -rate * (t * p0 + s * q0), radius = Math.hypot(c, d) ** (1 / order), angle = Math.atan2(d, c) / order
    let best = null
    for (let k = 0; k < order; k++) {
      const turn = angle + 2 * Math.PI * k / order, point = [radius * Math.cos(turn), radius * Math.sin(turn)]
      const score = (point[0] * x + point[1] * y) / (radius * Math.hypot(x, y))
      if (!best || score > best.score) best = { point, score }
    }
    return best.point
  }
  const angles = all.map(() => 0)
  const follow = ([x, y], [u, w]) => all.forEach(([p, q], i) => { angles[i] += Math.atan2((x - p) * (w - q) - (y - q) * (u - p), (x - p) * (u - p) + (y - q) * (w - q)) })
  const begun = clock(first)
  // 周期点へ近づいていく点だけを入口にする。離れていく点は、もう隙間を抜けている。
  if (!(begun[0] > Math.abs(begun[1]))) return null
  let place0 = first
  if (begin > WIDE) {
    const near = Math.hypot(...clock([WIDE, 0]))
    place0 = place([begun[0] + near, begun[1]], first)
    follow(first, place0)
  }
  const wide = Math.hypot(...place0)
  let [x, y] = place0, inside = false, passed = false
  // 道の途中の点と、そこまでに回った角度。
  const track = [{ point: place0, angles: angles.slice() }]
  for (let k = 0; k < PATH_STEPS; k++) {
    const go = field(x, y), gap = Math.min(...all.map(([p, q]) => Math.hypot(x - p, y - q)))
    const h = 0.08 * gap / Math.hypot(...go)
    const p2 = field(x + h / 2 * go[0], y + h / 2 * go[1]), p3 = field(x + h / 2 * p2[0], y + h / 2 * p2[1]), p4 = field(x + h * p3[0], y + h * p3[1])
    const nx = x + h / 6 * (go[0] + 2 * p2[0] + 2 * p3[0] + p4[0]), ny = y + h / 6 * (go[1] + 2 * p2[1] + 2 * p3[1] + p4[1])
    if (!(Number.isFinite(nx) && Number.isFinite(ny))) return null
    follow([x, y], [nx, ny])
    ;[x, y] = [nx, ny]
    track.push({ point: [x, y], angles: angles.slice() })
    const now = Math.hypot(x, y)
    if (now < wide * 0.7) inside = true
    if (inside && now >= wide) { passed = true; break }
  }
  if (!passed) {
    // 三つ以上の周期点が並ぶ所では、抜けずに、そのうちの吸引的な点へ落ち着くことがある。
    const near = all.reduce((best, [p, q], i) => (Math.hypot(x - p, y - q) < Math.hypot(x - all[best][0], y - all[best][1]) ? i : best), 0)
    return Math.hypot(x - all[near][0], y - all[near][1]) < 2 ** -10 && at(speed, zeros[near])[0] < 0n ? { settled: outer(zeros[near]) } : null
  }
  // 出口は、入口と同じだけ周期点から離れた点にする。
  const last = place([-Math.hypot(...begun), 0], [x, y])
  follow([x, y], last)
  const finish = last.map((value) => fixedPoint(value, spread, bits))
  const log = (value) => {
    // 小さい値は、対数を取る前に 1 前後へそろえる。
    const top = BigInt(bits - Math.max(...value.map(bitLength))), moved = value.map((w) => (top > 0n ? w << top : w >> -top))
    const result = math.functions.complexLog(moved)
    return [result[0] - top * math.log(2n << shift), result[1]]
  }
  const pi = math.pi()
  const angle = ([a, b]) => Math.atan2(...((s) => [s.m[1], s.m[0]])(scaled([a, b], bits)))
  // 入口 from から出口 to までの反復回数。途中の点では、そこまでに回った角度を stop に渡す。
  const time = (from, to, passing = true, stop = null) => {
    let sum = C.sub(at(area, to), at(area, from))
    for (let i = 0; i < zeros.length; i++) {
      const before = C.sub(from, zeros[i]), after = C.sub(to, zeros[i])
      const drift = C.div(after, C.sub(stop?.at ?? finish, zeros[i])), moved = C.div(before, C.sub(start, zeros[i]))
      const along = (stop?.angles ?? angles)[i] + angle(drift) - angle(moved)
      const step = C.sub(log(after), log(before)), turns = Math.round(((passing ? along : angle(C.div(after, before))) - readNumber(step[1], bits)) / (2 * Math.PI))
      step[1] += 2n * BigInt(turns) * pi
      sum = C.add(sum, C.mul(weights[i], step))
    }
    return sum
  }
  // 折り目までの余裕。符号は、使っている側に留まる向きを正とする。
  const margins = folds && ((x) => (cycle(outer(x)) ? folds.values : null))
  // 道の途中の点を、入口から出口まで並べる。周期点から遠い所では、距離の比をそろえて選ぶ。
  const stops = () => {
    const picked = [], add = (point) => picked.push(point.map((value) => fixedPoint(value, spread, bits)))
    const decades = Math.log2(begin / wide), far = Math.min(GUARD_STEPS, Math.ceil(decades / 2))
    const between = (from, to) => {
      const near = clock(from), rate = Math.hypot(...clock(to)) / Math.hypot(...near)
      for (let k = 0; k < far; k++) add(place([near[0] * rate ** (k / far), near[1]], from))
    }
    if (far > 0) between(first, place0)
    for (let k = 0; k < GUARD_STEPS; k++) add(track[Math.floor(k * (track.length - 1) / (GUARD_STEPS - 1))].point)
    if (far > 0) between(last, [x, y])
    return picked
  }
  // 入口から、道のそばの点 w までの反復回数。
  const until = (w) => {
    const part = scaled(w, bits), scale = 2 ** Math.max(-1000, Math.min(1000, part.e - spread)), [p, q] = part.m.map((value) => value * scale)
    let turned = track[0]
    if (Math.hypot(p, q) >= wide) {
      // 入口と出口のどちら側にいるかを、向きで決める。
      const toward = ([a, b]) => (p * a + q * b) / Math.hypot(a, b)
      if (toward(last) > toward(first)) turned = { point: last, angles }
      else if (begin > wide) turned = { point: first, angles: angles.map(() => 0) }
    } else for (const stop of track) if (Math.hypot(p - stop.point[0], q - stop.point[1]) < Math.hypot(p - turned.point[0], q - turned.point[1])) turned = stop
    return time(start, w, true, { at: turned.point.map((value) => fixedPoint(value, spread, bits)), angles: turned.angles })
  }
  return { C, cycle, inner, outer, start, finish, v, speed, at, time, radius, terms, zeros, weights, log, margins, stops, until }
}

// 倍精度の複素数の級数。
const product = ([a, b], [c, d]) => [a * c - b * d, a * d + b * c]
const quotient = ([a, b], [c, d]) => { const s = c * c + d * d; return [(a * c + b * d) / s, (b * c - a * d) / s] }

// 入口から w·e^y へずれた点が、何周期ぶん先にいるかを y の多項式で表す。y を使うと、大きなずれでも少ない項で足りる。
// reach は、省いた項の誤差が 2^-10 周期に収まる |y| の上限。
function delays(speedAt, from, center) {
  const count = 32, size = 0.5, values = Array.from({ length: count }, (_, j) => {
    const turn = 2 * Math.PI * j / count, grow = Math.exp(size * Math.cos(turn)), side = size * Math.sin(turn)
    const at = product(from, [grow * Math.cos(side), grow * Math.sin(side)])
    return quotient(at, speedAt([center[0] + at[0], center[1] + at[1]]))
  })
  const large = Math.max(...values.map((value) => Math.hypot(...value)))
  const terms = Array.from({ length: DELAY_TERMS + 3 }, (_, k) => {
    let x = 0, y = 0
    values.forEach(([a, b], j) => {
      const turn = -2 * Math.PI * j * k / count, c = Math.cos(turn), d = Math.sin(turn)
      x += a * c - b * d
      y += a * d + b * c
    })
    const scale = 1 / (count * size ** k * (k + 1))
    return [x, y].map((value) => (Math.abs(value) < large * 2 ** -44 ? 0 : value * scale))
  })
  const reach = Math.min(size, ...terms.slice(DELAY_TERMS).map((v, k) => (2 ** -11 / Math.hypot(...v)) ** (1 / (DELAY_TERMS + k + 1))))
  return { delay: terms.slice(0, DELAY_TERMS), reach }
}

// 遅れ s·pace だけ先へ進んだ点の、出口からのずれを、出口の位置 scale に対する比で表す。
function advances(terms, from, scale) {
  const pace = 1 / Math.hypot(...quotient(terms.reduceRight((sum, v) => { const [a, b] = product(sum, from); return [a + v[0], b + v[1]] }, [0, 0]), from))
  const x = [from]
  for (let k = 0; k < ADVANCE_TERMS; k++) {
    // v(x(s)) の s^k の係数。
    let sum = [0, 0]
    let power = Array.from({ length: k + 1 }, (_, i) => (i ? [0, 0] : [1, 0]))
    for (const term of terms) {
      const [a, b] = product(term, power[k])
      sum = [sum[0] + a, sum[1] + b]
      const next = power.map(() => [0, 0])
      for (let i = 0; i <= k; i++) for (let j = 0; i + j <= k; j++) { const [c, d] = product(power[i], x[j]); next[i + j][0] += c; next[i + j][1] += d }
      power = next
    }
    x.push(sum.map((v) => v * pace / (k + 1)))
  }
  return { pace, series: x.slice(1).map((v) => quiet(quotient(v, scale), 44)) }
}

// 画素の軌道が、道の途中で折り目をまたがない条件を並べる。c の差を画面の端で ±1、入口のずれを進んだ時間の虚部で表す。
// 一行は [参照の余裕, c の差による変化 2 個, 時間の虚部による変化の仮数と指数]。和が正なら、その折り目をまたがない。
function guardRows(flow, plain, sides, bits, latest) {
  const { C, at, v } = flow, rows = []
  // 画素の道は、時間の虚部だけ横へずれる。道の進み具合の差は、折り目との関係を変えない。
  const across = (of, w, turn) => C.add(w, C.mul(at(of.v, w), [0n, turn]))
  // 時間の虚部が goal になる所まで、道を横切って寄せる。
  const settle = (of, w, goal) => {
    for (let k = 0, before = Infinity; k < 16; k++) {
      const turn = goal - of.until(w)[1], size = bitLength(turn)
      if (!turn || size >= before) break
      before = size
      w = across(of, w, turn)
    }
    return w
  }
  for (let w of flow.stops()) {
    w = settle(flow, w, 0n)
    const own = flow.margins(w)
    if (!own) return null
    const begun = plain.until(plain.inner(flow.outer(w)))[1]
    const moved = sides.map((side) => {
      if (!side) return own
      // 桁を抑えた写像どうしで比べ、打ち切りの誤差を打ち消す。
      return side.margins(settle(side, side.inner(flow.outer(w)), begun))
    })
    // 横へずらす幅は、余裕の変化が一次式で足りる小ささにする。
    const shift = Math.max(-bits, Math.floor(log2Size(w, bits) - log2Size(at(v, w), bits)) - 40)
    const beyond = flow.margins(across(flow, w, 1n << BigInt(bits + shift)))
    if (!beyond || moved.some((values) => !values)) return null
    own.forEach((margin, k) => {
      const change = moved.map((values) => values[k] - margin), slope = beyond[k] - margin
      // 参照の側が既に折り目の向こうにある。
      const size = [margin, ...change].reduce((most, value) => Math.max(most, bitLength(value)), 0)
      const part = scaled([slope, 0n], bits), values = quiet([margin, ...change].map((value) => readNumber(value, size)), 56)
      const row = { values, slope: part.m[0], exponent: part.m[0] ? part.e - shift - (size - bits) : 0 }, last = rows.at(-1)
      // 余裕が画素ごとの変化よりずっと大きい行と、同じ値を二度読む行は省く。
      const most = Math.abs(values[1]) + Math.abs(values[2]) + Math.abs(row.slope) * 2 ** Math.min(1000, row.exponent + latest)
      if (values[0] > 8 * most || (last && last.exponent === row.exponent && last.slope === row.slope && last.values.every((value, i) => value === values[i]))) return
      rows.push(row)
    })
  }
  return rows.length > MAX_GUARDS ? null : rows
}

/**
 * 隙間の入口 entry から、反対側の出口までをまとめる。half は、画面の幅の半分に当たる c の差。
 * 抜けずに落ち着く軌道では、その周期点を settled に返す。
 * 戻り値は、周期の回数 rounds、出口の点 point、画素ごとのずれを出口へ移す係数。まだ入口が遠すぎれば short を返す。
 */
export function crossGap(options) {
  const { bits, half, c, entry, need } = options
  const flow = makeFlow({ ...options, need: need + 8 })
  if (!flow?.time) return flow
  const { C, at, v, time, start } = flow
  let exit = flow.finish, rounds
  for (let k = 0; ; k++) {
    if (k > 24) return null
    const total = time(start, exit)
    rounds ??= (total[0] + (1n << BigInt(bits - 1))) >> BigInt(bits)
    const move = C.mul(C.sub(total, [rounds << BigInt(bits), 0n]), at(v, exit)), size = log2Size(move, bits)
    if (size > log2Size(exit, bits) - 1.5) return null
    exit = C.sub(exit, move)
    if (size < Math.max(8 - bits, log2Size(at(v, exit), bits) - need - 8)) break
  }
  if (rounds <= 0n) return null
  // 一周期で時間がちょうど 1 進むことを、級数の打ち切りと正則性の検査に使う。
  const after = flow.cycle(entry), error = after && log2Size(C.sub(time(start, flow.inner(after), false), C.one), bits)
  if (!(error < -need)) return { short: true }
  const point = flow.outer(exit)
  // c を動かしたときの遅れを、画面の端までの一次と二次の係数で表す。
  const beside = new Map()
  const late = (u, w) => {
    const moved = makeFlow({ ...options, need: options.slope ?? SLOPE_NEED, c: [c[0] + BigInt(u) * half[0], c[1] + BigInt(w) * half[1]] })
    beside.set(u + 3 * w, moved)
    return moved?.time && C.sub([rounds << BigInt(bits), 0n], moved.time(moved.inner(entry), moved.inner(point)))
  }
  const own = late(0, 0), read = (u, w) => { const value = late(u, w); return value && C.sub(value, own) }
  if (!own) return null
  const zero = [0n, 0n], axes = [[1, 0], [0, 1]].map(([u, w]) => (half[u ? 0 : 1] ? [read(u, w), read(-u, -w)] : [zero, zero]))
  if (axes.flat().some((value) => !value)) return null
  const linear = axes.map(([a, b]) => C.ratio(C.sub(a, b), 2n)), square = axes.map(([a, b]) => C.ratio(C.add(a, b), 2n))
  let cross = zero
  if (half[0] && half[1]) {
    const corners = [read(1, 1), read(-1, 1)]
    if (corners.some((value) => !value)) return null
    const plain = C.add(square[0], square[1])
    cross = C.sub(corners[0], C.add(plain, C.add(linear[0], linear[1])))
    // 二次式で表せない広さの画面では使わない。色が一反復ごとに変わる範囲をずっと越えた遅れでは、相対誤差だけを見る。
    const left = log2Size(C.sub(corners[1], C.add(C.sub(plain, cross), C.sub(linear[1], linear[0]))), bits)
    const whole = Math.max(...linear.map((value) => log2Size(value, bits)))
    if (left > -5 && (whole < 14 || left > whole - 8)) return null
  }
  const pack = (values) => {
    const parts = values.map((value) => scaled(value, bits)), top = Math.max(...parts.map((p) => p.e))
    return { m: parts.flatMap(({ m, e }) => m.map((x) => (e === -Infinity ? 0 : x * 2 ** Math.max(-1000, e - top)))), e: top }
  }
  // 入口と出口の近くの速度は、倍精度で足りる。
  const speeds = v.map((value) => { const { m, e } = scaled(value, bits); return m.map((x) => (e < -1000 ? 0 : x * 2 ** e)) })
  const speedAt = (x) => speeds.reduceRight((sum, value) => { const [a, b] = product(sum, x); return [a + value[0], b + value[1]] }, [0, 0])
  const number = (value) => { const { m, e } = scaled(value, bits); return m.map((x) => x * 2 ** e) }
  const place = (value) => { const { m, e } = scaled(value, bits); return { m: quiet(m, 56), e: e + flow.radius } }
  // 入口と出口のずれは、すり抜ける周期点の重心から測る。周期点が座標軸に対称なら重心も軸の上に来て、
  // 軸の上の画素の計算に、打ち消し合うはずの成分の丸めが残らない。
  const middle = C.ratio(flow.zeros.reduce((sum, x) => C.add(sum, x)), BigInt(flow.zeros.length))
  const [from, leave] = [start, exit].map((value) => C.sub(value, middle)), to = number(exit), delay = delays(speedAt, number(from), number(middle))
  // 入口のずれが取りうる、最も大きい時間の差（2 の冪）。
  const latest = Math.log2(delay.reach) + log2Size(from, bits) - log2Size(at(v, start), bits)
  const guards = flow.margins ? guardRows(flow, beside.get(0), [half[0] ? beside.get(1) : null, half[1] ? beside.get(3) : null], bits, latest) : []
  if (!guards) return null
  // 時間の誤差が、折り目までの余裕より十分小さくなる桁を求める。
  const precise = guards.reduce((most, { slope, exponent }) => (slope ? Math.max(most, Math.ceil(Math.log2(Math.abs(slope)) + exponent) + 20) : most), 0)
  // 周期点の集まりから見た、入口での時間の虚部。遠くでは 0 に近づくように、極の寄与だけを足す。
  const phase = readNumber(flow.zeros.reduce((sum, x, i) => {
    const near = C.div(C.sub(start, x), start)
    return near ? C.add(sum, C.mul(flow.weights[i], flow.log(near))) : sum
  }, C.zero)[1], bits)
  return {
    rounds, point, error, terms: flow.terms, zeros: flow.zeros.length,
    start: place(from), exit: place(leave), ...delay, ...advances(speeds, to, number(leave)),
    // 画面の端を ±1 とした c の差に対する遅れ。[実部, 虚部] を、軸ごとと積の順に並べる。
    linear: pack(linear), square: pack([square[0], cross, square[1]]),
    phase, guards, precise, slope: quotient(speedAt(to), speedAt(number(start))), speed: { m: speedAt(to), e: flow.radius },
  }
}
