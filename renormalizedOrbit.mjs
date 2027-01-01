// 相似形の中では、一周期分の反復が u → A·u^d + B·δc という一つの写像になる（u は始点からのずれ、δc は核からのずれ）。
// 座標を κ 倍すると w → w^d + C にそろうので、どれほど深い相似形の中でも、浅い画角と同じ桁数で軌道と核を求められる。
// 三次以降の項は、相似形の大きさの平方根より小さい比でしか効かない。
import { add, over, rescale, sizeOf, sub, times } from './cyclePassage.mjs'

// 始点からこれより遠くへ戻る周回（2 の冪）は、ほかの周回と同じ点では表せない。
export const SHARED = -200

const shift = (v, by) => (by >= 0 ? v << BigInt(by) : v >> BigInt(-by))

/**
 * 仮数と 2 の指数を分けた複素数 { m, e }。m は 2^-bits が単位の整数の組で、値は m·2^e。
 */
export function floats(bits) {
  const trim = (m, e = 0) => {
    if (!m.some(Boolean)) return { m: [0n, 0n], e: -Infinity }
    const by = sizeOf(m, bits)
    return { m: m.map((v) => shift(v, -by)), e: e + by }
  }
  const mul = (a, b) => (a.e === -Infinity || b.e === -Infinity ? zero : trim(times(a.m, b.m, bits), a.e + b.e))
  const plus = (a, b) => {
    const [high, low] = a.e >= b.e ? [a, b] : [b, a]
    if (high.e - low.e > bits + 8) return high
    return trim(
      add(
        high.m,
        low.m.map((v) => shift(v, low.e - high.e)),
      ),
      high.e,
    )
  }
  const zero = { m: [0n, 0n], e: -Infinity },
    one = { m: [1n << BigInt(bits), 0n], e: 0 }
  return {
    bits,
    zero,
    one,
    mul,
    plus,
    over: (a, b) => (a.e === -Infinity ? zero : trim(over(a.m, b.m, bits), a.e - b.e)),
    minus: (a) => ({ m: a.m.map((v) => -v), e: a.e }),
    // 2^-from が単位の整数の組を読む。
    read: (z, from) => {
      const size = sizeOf(z, from)
      return z.some(Boolean)
        ? trim(
            z.map((v) => shift(v, bits - from - size)),
            size,
          )
        : zero
    },
    // 2^-to が単位の整数の組へ直す。
    write: (a, to) => (a.e === -Infinity ? [0n, 0n] : a.m.map((v) => shift(v, to - bits + a.e))),
    power: (a, k) => {
      let whole = one
      for (let square = a; k; k >>= 1) {
        if (k & 1) whole = mul(whole, square)
        if (k > 1) square = mul(square, square)
      }
      return whole
    },
    log: (a) => {
      const [x, y] = a.m.map((v) => Number(shift(v, 60 - bits)))
      return a.e - 60 + Math.log2(Math.hypot(x, y))
    },
    // 桁数の違う道具の値を読む。
    from: (a, other) => (a.e === -Infinity ? zero : trim(rescale(a.m, other, bits), a.e)),
  }
}

/** 一周期分の写像 u → A·u^degree + B·δc を、相対誤差 2^-bits で求める。unroll は、桁数を選んで軌道の点を求める関数。 */
export function returnMap(tool, coil, bits, unroll) {
  const number = floats(bits + 32),
    { at, cycle, landing } = coil,
    // 点から始点へ戻るまでに誤差が育つ分。
    growth = growthOf(tool, coil),
    leaving = Math.ceil(bits / 2) + 32,
    scale = bits + leaving + growth + 128
  if (!(coil.away > 2 * leaving) || scale > landing.scale) return null
  const fine = unroll(tool, coil, scale, leaving)
  if (!fine || fine.points.length < 3) return null
  const { points, turned, moved, bend } = fine,
    near = bits + 40,
    wide = Math.max(scale, 2 * near + 64),
    { step } = tool.at(wide),
    c = rescale(landing.c, landing.scale, wide),
    h = [1n << BigInt(wide - near), 0n]
  const rates = (z) => {
    const from = rescale(z, scale, wide),
      base = step(from, c),
      read = (to) =>
        number.read(
          sub(to, base).map((v) => shift(v, near)),
          wide,
        )
    return [read(step(add(from, h), c)), read(step(from, add(c, h)))]
  }
  // 始点は臨界点なので、ずれの degree 乗で動く。
  const { degree, lead } = leadOf(tool, coil, number)
  const born = rates(points[0])[1]
  let inC = born,
    inZ = lead
  const pass = (z) => {
    const [slope, other] = rates(z)
    inC = number.plus(number.mul(slope, inC), other)
    inZ = number.mul(slope, inZ)
  }
  for (let n = 1; n < at; n++) pass(points[n])
  // 周回の間は λ 倍になる。c のずれは、周期点の動きとしても効く。
  const { mul, plus } = number
  let turn = number.one,
    added = number.zero
  let z = rescale(landing.point, landing.scale, scale)
  const { step: next } = tool.at(scale),
    parameter = rescale(landing.c, landing.scale, scale)
  for (let n = 0; n < cycle; n++) {
    const [slope, other] = rates(z)
    added = plus(mul(slope, added), other)
    turn = mul(slope, turn)
    z = next(z, parameter)
  }
  inC = plus(inC, number.over(added, plus(turn, number.minus(number.one))))
  // ψ(x) = x + bend·x² の微分も掛ける。
  const whole = mul(
    number.from({ m: turned.m, e: turned.e }, scale),
    plus(
      number.one,
      number.read(
        times(bend, moved, scale).map((v) => 2n * v),
        scale,
      ),
    ),
  )
  // 周期軌道へ着いた所での、始点と c のずれの効き方。
  const landed = { inC, inZ }
  inC = mul(inC, whole)
  inZ = mul(inZ, whole)
  for (let n = at + 1; n < points.length - 1; n++) {
    const [slope] = rates(points[n])
    inC = mul(slope, inC)
    inZ = mul(slope, inZ)
  }
  // κ^(d-1) = A で w = κu。
  const scaled = rootOf(number, inZ, degree - 1)
  return { number, degree, lead, born, landed, inC, inZ, kappa: scaled, unit: mul(scaled, inC) }
}

function growthOf(tool, { points, scale, at, landing }) {
  const { step } = tool.at(scale),
    c = rescale(landing.c, landing.scale, scale),
    h = [1n << BigInt(scale - 200), 0n]
  let most = 0,
    now = 0
  // 途中のどの点からでも、育つ分だけ余裕を取る。
  for (let n = at + 1; n < points.length - 1; n++) {
    now = Math.max(0, now + sizeOf(sub(step(add(points[n], h), c), step(points[n], c)), scale) + 200)
    most = Math.max(most, now)
  }
  return Math.ceil(most)
}

// 始点からのずれ u による一反復の変化 lead·u^degree。
function leadOf(tool, { landing }, number) {
  const change = (by, bits) => {
    const { step, start } = tool.at(bits),
      c = rescale(landing.c, landing.scale, bits)
    return sub(step(add(start, [1n << BigInt(bits - by), 0n]), c), step(start, c))
  }
  const [close, closer] = [40, 80].map((by) => sizeOf(change(by, 2048), 2048)),
    degree = Math.round((close - closer) / 40),
    by = number.bits + 8,
    bits = (degree + 1) * by + 64,
    lead = number.read(change(by, bits), bits)
  return { degree, lead: { m: lead.m, e: lead.e + degree * by } }
}

// a の k 乗根を一つ返す。
function rootOf(number, a, k) {
  if (k === 1) return a
  const over = ((a.e % k) + k) % k,
    [x, y] = a.m.map((v) => Number(shift(v, 60 - number.bits)) * 2 ** (over - 60)),
    size = Math.hypot(x, y) ** (1 / k),
    turn = Math.atan2(y, x) / k
  const target = { m: a.m, e: over }
  let root = number.read(
    [size * Math.cos(turn), size * Math.sin(turn)].map((v) => BigInt(Math.round(v * 2 ** 50))),
    50,
  )
  const share = number.read([(1n << BigInt(number.bits)) / BigInt(k), 0n], number.bits)
  for (let good = 40; good < 2 * number.bits; good *= 2) {
    const other = number.power(root, k - 1),
      gap = number.plus(number.over(target, other), number.minus(root))
    root = number.plus(root, number.mul(gap, share))
  }
  return { m: root.m, e: root.e + (a.e - over) / k }
}

/**
 * w → w^degree + C の面で、中心 center（float）から半径 2^reach の円の中にある核のうち、最も短い周期のものを返す。
 * steps は、調べる周期の上限。円が脱出するまでに見つからなければ null。
 */
export function nucleusWithin(number, degree, center, reach, steps) {
  const { bits } = number,
    near = bits - 8
  const run = (c, count, found) => {
    const at = number.write(c, bits)
    let w = at,
      // 微分は倍精度の仮数と指数で足りる。
      d = [1, 0],
      e = 0
    for (let n = 1; n <= count; n++) {
      if (n > 1) {
        let p = w
        for (let k = 2; k < degree; k++) p = times(p, w, bits)
        const size = p.some(Boolean) ? sizeOf(p, bits) : 0,
          [x, y] = p.map((v) => Number(shift(v, 60 - bits - size)) * 2 ** -60 * degree),
          one = size + e > 1000 ? 0 : 2 ** Math.max(-1074, -size - e)
        d = [x * d[0] - y * d[1] + one, x * d[1] + y * d[0]]
        e += size
        const by = Math.floor(Math.log2(Math.hypot(...d)))
        d = d.map((v) => v * 2 ** -by)
        e += by
        w = add(times(p, w, bits), at)
      }
      const size = w.some(Boolean) ? sizeOf(w, bits) : -Infinity
      if (found(n, w, d, e, size)) return { n, w, d, e }
      if (size > 3) return null
    }
    return null
  }
  const first = run(center, steps, (_n, _w, d, e, size) => size < reach + e + Math.log2(Math.hypot(...d)))
  if (!first) return null
  let c = center
  for (let tries = 0; tries < 20 + bits / 20; tries++) {
    const last = run(c, first.n, (n) => n === first.n)
    if (!last) return null
    if (!last.w.some(Boolean)) break
    const rate = { m: last.d.map((v) => BigInt(Math.round(v * 2 ** 50)) << BigInt(bits - 50)), e: last.e },
      move = number.over(number.read(last.w, bits), rate)
    c = number.plus(c, number.minus(move))
    if (move.e < -near) break
    if (move.e > reach + 3) return null
  }
  const apart = number.plus(c, number.minus(center))
  if (apart.e > reach + 2) return null
  // 円の大きさで決めた周期は、本当の周期の倍数のことがある。
  const returns = []
  let period = 0
  run(c, first.n, (n, w, _d, _e, size) => {
    if (size < -bits / 2) period = n
    else returns.push(number.read(w, bits))
    return period > 0
  })
  return period ? { c, period, returns } : null
}

/** w → w^degree + C の面で、C = c の軌道が脱出するまでの回数。steps 回で脱出しなければ steps を返す。 */
export function escapeCount(number, degree, c, steps) {
  const { bits } = number,
    at = number.write(c, bits)
  let w = at
  for (let n = 1; n < steps; n++) {
    if (sizeOf(w, bits) > 3) return n
    let p = w
    for (let k = 1; k < degree; k++) p = times(p, w, bits)
    w = add(p, at)
  }
  return steps
}
