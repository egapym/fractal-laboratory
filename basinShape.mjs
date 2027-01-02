// 中立に近い周期点の吸引域を、c の関数として一度だけ求める。
// 写像が ζ → λζ に直る座標 z = h(ζ;c) の係数は c について正則なので、画面の中でほとんど変わらない。画素ごとに作り直さず、
// 画面を囲む円周の上の c で求めた値を結んで使う。使うのは式の値と微分だけで、式の形にはよらない。
import { ESCAPED, ORBIT } from './orbitWasm.mjs'
import { isAnalytic, parameterOperations } from './rebasedPerturbation.mjs'

// 円周上のずれは、領域が一周期で縮む幅のこの割合より小さくなければならない。
export const TIGHT = 0.05

export const over = (a, b) => { const s = b[0] ** 2 + b[1] ** 2; return [(a[0] * b[0] + a[1] * b[1]) / s, (a[1] * b[0] - a[0] * b[1]) / s] }

const tables = new Map()
function table(n) {
  let found = tables.get(n)
  if (!found) {
    const angle = (_, i) => 2 * Math.PI * i / n
    found = [Float64Array.from({ length: n / 2 }, angle).map(Math.cos), Float64Array.from({ length: n / 2 }, angle).map(Math.sin)]
    tables.set(n, found)
  }
  return found
}

// 長さが 2 の冪の複素数の列をフーリエ変換する。sign が 1 なら係数から円周上の値へ直す。
export function transform(re, im, sign) {
  const n = re.length, [cos, sin] = table(n)
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    for (; j & bit; bit >>= 1) j ^= bit
    j ^= bit
    if (i >= j) continue
    const x = re[i], y = im[i]
    re[i] = re[j]
    im[i] = im[j]
    re[j] = x
    im[j] = y
  }
  for (let half = 1; half < n; half *= 2) {
    const turn = n / 2 / half
    for (let k = 0; k < half; k++) {
      const c = cos[k * turn], s = sign * sin[k * turn]
      for (let i = k; i < n; i += 2 * half) {
        const j = i + half, x = re[j] * c - im[j] * s, y = re[j] * s + im[j] * c
        re[j] = re[i] - x
        im[j] = im[i] - y
        re[i] += x
        im[i] += y
      }
    }
  }
}

// 確認のたびに作業用の配列を作ると、回収されるまでの分が Worker ごとに数十 MB たまる。大きさごとに一組を使い回す。
const spaces = new Map()
export function workspace(n) {
  if (!spaces.has(n)) spaces.set(n, Array.from({ length: 10 }, () => new Float64Array(n)))
  const space = spaces.get(n)
  for (const list of space) list.fill(0)
  return space
}

// ζ を u+iv 倍した点での h になるように、係数を直す。
export function turned(hx, hy, [u, v]) {
  for (let j = 1, c = u, d = v; j < hx.length / 2; j++) {
    const t = hx[j] * c - hy[j] * d
    hy[j] = hx[j] * d + hy[j] * c
    hx[j] = t
    const e = c * u - d * v
    d = c * v + d * u
    c = e
  }
}

// h(λζ) の係数 q と、像の円周に沿った微分の係数 d を求める。戻り値は、高い次数の係数の大きさ。
export function image(hx, hy, size, angle, qx, qy, dx, dy) {
  const n = hx.length
  let tail = 0
  for (let j = 1; j < n / 2; j++) {
    const g = size ** j, c = g * Math.cos(angle * j), d = g * Math.sin(angle * j)
    qx[j] = hx[j] * c - hy[j] * d
    qy[j] = hx[j] * d + hy[j] * c
    dx[j] = j * qx[j]
    dy[j] = j * qy[j]
    if (j > 0.45 * n) tail = Math.max(tail, Math.abs(hx[j]), Math.abs(hy[j]))
  }
  return tail
}

// 円周の点を一周期進め、像 q とのずれを微分 d で割った値を p に残す。ずれの最大値と、微分の二乗の最小値は outcome に書く。
export const outcome = new Float64Array(2)
export function compare({ words, run }, period, px, py, qx, qy, dx, dy) {
  let miss = 0, slowest = Infinity
  for (let i = 0; i < px.length; i++) {
    words[ORBIT.X] = px[i]
    words[ORBIT.Y] = py[i]
    words[ORBIT.CLOSEST] = 0
    run(period)
    if (words[ORBIT.STATE] === ESCAPED) {
      miss = Infinity
      break
    }
    const ex = words[ORBIT.X] - qx[i], ey = words[ORBIT.Y] - qy[i], d = dx[i] ** 2 + dy[i] ** 2
    miss = Math.max(miss, Math.hypot(ex, ey))
    slowest = Math.min(slowest, d)
    px[i] = (ex * dx[i] + ey * dy[i]) / d
    py[i] = (ey * dx[i] - ex * dy[i]) / d
  }
  outcome[0] = miss
  outcome[1] = slowest
}

// h を ζh'(ζ)w だけ動かす。w は w(λζ)-w(ζ) がずれ p に等しくなるように、係数ごとに求まる。
export function correct(hx, hy, size, angle, px, py, wx, wy, tx, ty) {
  const n = hx.length
  for (let j = 1; j < n / 2; j++) {
    const g = size ** j, c = g * Math.cos(angle * j) - 1, d = g * Math.sin(angle * j), m = n * (c * c + d * d)
    wx[j] = -(px[j] * c + py[j] * d) / m
    wy[j] = -(py[j] * c - px[j] * d) / m
    tx[j] = j * hx[j]
    ty[j] = j * hy[j]
  }
  transform(wx, wy, 1)
  transform(tx, ty, 1)
  for (let i = 0; i < n; i++) {
    const u = wx[i] * tx[i] - wy[i] * ty[i]
    wy[i] = wx[i] * ty[i] + wy[i] * tx[i]
    wx[i] = u
  }
  transform(wx, wy, -1)
  for (let j = 1; j < n / 2; j++) {
    hx[j] -= wx[j] / n
    hy[j] -= wy[j] / n
  }
}

// c の円板 |c-center|≤reach の全体で使う、吸引域の形。h(ζ;c) の係数と λ(c) は c について正則なので、円周上の c で求めた値を
// c の差の多項式で結ぶ。写像とのずれも c について正則で、円周の上で最大になる。そこで一度だけ確かめれば、円板の中のどの画素でも
// 形を作り直さずに、軌道が領域に入ったかどうかだけで内側と決められる。
const ANCHORS = 8, LEVELS = [0.99, 0.97, 0.93, 0.85, 0.7, 0.5], FAMILY_SIZE = 1024, MAX_SPLITS = 5
export function buildFamily(kernel, [re, im], bailout, period, found, center, reach) {
  const { words, turn } = kernel
  const settle = (c, from, scale) => {
    // 周期点と乗数。
    let [a, b] = [from.a, from.b], slope
    for (let round = 0, jump = 1; jump > 1e-14; round++) {
      if (round > 12) return null
      words.fill(0)
      words.set([a, b, ...c, bailout])
      if (!turn(period)) return null
      slope = Array.from({ length: 4 }, (_, k) => words[ORBIT.SLOPE + k])
      const [p, q, r, s] = slope, u = words[ORBIT.X] - a, v = words[ORBIT.Y] - b, det = (p - 1) * (s - 1) - q * r
      const dx = ((s - 1) * u - q * v) / det, dy = ((p - 1) * v - r * u) / det
      a -= dx
      b -= dy
      jump = Math.hypot(dx, dy)
      if (!(jump < 1e-2)) return null
    }
    const [p, q, r, s] = slope, size = Math.hypot(p + s, r - q) / 2, angle = Math.atan2(r - q, p + s)
    if (Math.hypot(p - s, q + r) > 1e-9) return null
    let { n } = from, hx = from.hx.slice(), hy = from.hy.slice()
    words.fill(0)
    words.set([0, 0, ...c, bailout])
    const fit = () => turned(hx, hy, over([scale, 0], [hx[1], hy[1]]))
    fit()
    for (let round = 0, before = Infinity; round < 20; round++) {
      const [px, py, qx, qy, dx, dy, wx, wy, tx, ty] = workspace(n)
      px.set(hx)
      py.set(hy)
      px[0] = qx[0] = a
      py[0] = qy[0] = b
      const tail = image(hx, hy, size, angle, qx, qy, dx, dy)
      transform(px, py, 1)
      transform(qx, qy, 1)
      transform(dx, dy, 1)
      compare(kernel, period, px, py, qx, qy, dx, dy)
      const [miss] = outcome
      if (!(miss < 0.1)) return null
      if (miss < 1e-14 || (miss < 1e-12 && miss > before / 4)) return { a, b, size, angle, n, hx, hy }
      if (round && tail > 1e-3 * miss && tail > 1e-15) {
        if (2 * n > FAMILY_SIZE) return null
        n *= 2
        ;[hx, hy] = [hx, hy].map((list) => {
          const next = new Float64Array(n)
          next.set(list.subarray(0, n / 4))
          return next
        })
        before = Infinity
        continue
      }
      if (round > 4 && miss > before / 2) return null
      before = miss
      transform(px, py, -1)
      correct(hx, hy, size, angle, px, py, wx, wy, tx, ty)
      fit()
    }
    return null
  }
  // 手前で確かめられた大きさから始め、標本で表せる限り縁の近くまで広げる。
  let base = null
  for (let scale = Math.hypot(found.hx[1], found.hy[1]), from = found, step = 1.3; step > 1.004; ) {
    const next = settle([re, im], from, scale)
    if (next) {
      base = from = { ...next, scale }
      scale *= step
    } else {
      if (!base) return null
      step = Math.sqrt(step)
      scale = base.scale * step
    }
  }
  const around = (k, count) => [center[0] + reach * Math.cos(2 * Math.PI * k / count), center[1] + reach * Math.sin(2 * Math.PI * k / count)]
  for (const level of LEVELS) {
    const scale = base.scale * level, anchors = []
    for (let k = 0; k < ANCHORS; k++) {
      const anchor = settle(around(k, ANCHORS), anchors.at(-1) ?? base, scale)
      if (!anchor) break
      anchors.push(anchor)
    }
    if (anchors.length < ANCHORS) continue
    const n = Math.max(...anchors.map((v) => v.n)), terms = Array.from({ length: ANCHORS }, () => ({ x: new Float64Array(n), y: new Float64Array(n), size: 0, turn: 0 }))
    // 係数 0 には周期点、乗数は実部と虚部で結ぶ。
    anchors.forEach((v, k) => {
      for (let t = 0; t < ANCHORS; t++) {
        const angle = -2 * Math.PI * k * t / ANCHORS, p = Math.cos(angle) / ANCHORS, q = Math.sin(angle) / ANCHORS, term = terms[t]
        for (let j = 0; j < v.n / 2; j++) {
          const x = j ? v.hx[j] : v.a, y = j ? v.hy[j] : v.b
          term.x[j] += x * p - y * q
          term.y[j] += x * q + y * p
        }
        const x = v.size * Math.cos(v.angle), y = v.size * Math.sin(v.angle)
        term.size += x * p - y * q
        term.turn += x * q + y * p
      }
    })
    const at = (c, lists, parts) => {
      const [u, v] = [(c[0] - center[0]) / reach, (c[1] - center[1]) / reach], [x, y] = lists
      x.fill(0)
      y.fill(0)
      for (let t = ANCHORS - 1; t >= 0; t--) {
        const { x: p, y: q } = parts[t]
        for (let j = 0; j < n; j++) {
          const s = x[j] * u - y[j] * v + p[j]
          y[j] = x[j] * v + y[j] * u + q[j]
          x[j] = s
        }
      }
    }
    const multiplier = (c) => {
      const [u, v] = [(c[0] - center[0]) / reach, (c[1] - center[1]) / reach]
      let x = 0, y = 0
      for (let t = ANCHORS - 1; t >= 0; t--) [x, y] = [x * u - y * v + terms[t].size, x * v + y * u + terms[t].turn]
      return [x, y]
    }
    let most = 0, least = Infinity
    for (let k = 0; k < 2 * ANCHORS; k++) {
      const c = around(k + 0.5, 2 * ANCHORS), [px, py, qx, qy, dx, dy, hx, hy] = workspace(n), [p, q] = multiplier(c)
      at(c, [hx, hy], terms)
      px.set(hx)
      py.set(hy)
      qx[0] = hx[0]
      qy[0] = hy[0]
      image(hx, hy, Math.hypot(p, q), Math.atan2(q, p), qx, qy, dx, dy)
      transform(px, py, 1)
      transform(qx, qy, 1)
      transform(dx, dy, 1)
      words.fill(0)
      words.set([0, 0, ...c, bailout])
      compare(kernel, period, px, py, qx, qy, dx, dy)
      most = Math.max(most, outcome[0])
      least = Math.min(least, outcome[1])
    }
    if (!(most < 1e-9)) continue
    // 縮む幅がこれより小さい画素では、ずれに埋もれて決められない。
    const pull = most / (TIGHT * Math.sqrt(least)), curves = terms.map(({ x, y }) => {
      const px = x.slice(), py = y.slice(), shrink = 1 - 20 / Math.min(n, 256) ** 2
      for (let j = 0, g = 1; j < n; j++, g *= shrink) {
        px[j] *= g
        py[j] *= g
      }
      transform(px, py, 1)
      return { x: px, y: py }
    })
    const covers = ([x, y]) => Math.hypot(x - center[0], y - center[1]) <= reach && 1 - Math.hypot(...multiplier([x, y])) > pull
    const holds = (x, y, c) => {
      const [px, py] = workspace(n)
      at(c, [px, py], curves)
      let inside = false
      for (let i = 0, j = n - 1; i < n; j = i++) {
        if (py[i] > y !== py[j] > y && x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i]) + px[i]) inside = !inside
      }
      return inside
    }
    // 領域がすべて入る円の半径。中心は、円板の中心の c での周期点。
    const extent = Math.max(...curves[0].x.map((_, i) => curves.reduce((sum, { x, y }, t) => sum + Math.hypot(x[i] - (t ? 0 : terms[0].x[0]), y[i] - (t ? 0 : terms[0].y[0])), 0)))
    // 周期の中のどの位相にあるかは軌道によって違うので、一周期の間の点を順に調べる。
    const captures = (x, y, c) => {
      const { words, run } = kernel
      for (let k = 0; ; k++) {
        if (Math.hypot(x - terms[0].x[0], y - terms[0].y[0]) < extent && holds(x, y, c)) return true
        if (k + 1 >= period) return false
        words.fill(0)
        words.set([x, y, ...c, bailout])
        run(1)
        x = words[ORBIT.X]
        y = words[ORBIT.Y]
      }
    }
    const pullAt = (c) => 1 - Math.hypot(...multiplier(c))
    return { kernel, bailout, period, captures, center, covers, curves, holds, multiplier, pullAt, terms, n, level, pull, reach, most }
  }
  return null
}

// z についての多項式なら、次数の上限を返す。c だけで決まる演算は、どれも次数 0 とみなせる。
function degreeOf({ ops, output }) {
  const fixed = parameterOperations(ops), degrees = [1, 1, 0, 0]
  ops.forEach(({ kind, a, b }, i) => {
    const [p, q] = [degrees[a], degrees[b]]
    degrees.push(fixed[i] || kind === 'const' ? 0 : kind === '*' ? p + q : kind === '+' || kind === '-' ? Math.max(p, q) : kind === '/' && q === 0 ? p : Infinity)
  })
  return Math.max(...output.map((i) => degrees[i]))
}

// 吸引的な周期は、必ず臨界点を引き寄せる（Fatou）。初期値が多項式のただ一つの臨界点なら、吸引的な周期がある c では、
// 初期値の軌道も必ずその周期に落ち着く。そのような式では、乗数だけで内側と決められる。
// f(z) = a(z-z0)^d + b かどうかを、z0 のまわりの円周で求めた係数から調べる。
const MAX_DEGREE = 64, EXACT = 1e-13
export function startsAtSoleCritical(program, { words, run }, { start, center, reach }, bailout) {
  if (!start || program.history || program.converge || program.special || !isAnalytic(program)) return false
  const degree = degreeOf(program)
  if (!(degree >= 2 && degree < MAX_DEGREE)) return false
  const n = 2 * MAX_DEGREE, x = new Float64Array(n), y = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    words.fill(0)
    words.set([start[0] + Math.cos(2 * Math.PI * i / n), start[1] + Math.sin(2 * Math.PI * i / n), ...center, Infinity])
    run(1)
    x[i] = words[ORBIT.X]
    y[i] = words[ORBIT.Y]
  }
  transform(x, y, -1)
  const sizes = Array.from(x, (v, i) => Math.hypot(v, y[i]) / n), top = Math.max(...sizes.slice(1)), at = sizes.indexOf(top, 1)
  if (!(at >= 2 && at <= degree) || !sizes.every((size, i) => i === 0 || i === at || size < EXACT * Math.max(top, sizes[0]))) return false
  // 脱出半径が小さいと、引き寄せられる軌道も途中で脱出と数える。有界な軌道の届く範囲が、半径に収まることを確かめる。
  const offset = Math.hypot(...start), bound = Math.sqrt(bailout) / 1.01
  return top * (bound - offset) ** at - sizes[0] - 2 * reach > bound && bound > offset + 1
}

// c の円板の全体で、周期点の乗数を c の多項式で結ぶ。軌道の入る先を調べなくてよい式では、これだけで足りる。
export function buildRates(kernel, c, bailout, period, found, center, reach) {
  const { words, turn } = kernel, around = (k, count) => [center[0] + reach * Math.cos(2 * Math.PI * k / count), center[1] + reach * Math.sin(2 * Math.PI * k / count)]
  let point = [found.a, found.b]
  // 直前の c の周期点から続けて、次の c の周期点と乗数を求める。
  const settle = (c) => {
    let [a, b] = point
    for (let round = 0, last = false; round < 24; round++) {
      words.fill(0)
      words.set([a, b, ...c, bailout])
      if (!turn(period)) return null
      const [p, q, r, s] = words.subarray(ORBIT.SLOPE, ORBIT.SLOPE + 4)
      if (last) {
        point = [a, b]
        return [(p + s) / 2, (r - q) / 2]
      }
      const u = words[ORBIT.X] - a, v = words[ORBIT.Y] - b, det = (p - 1) * (s - 1) - q * r, dx = ((s - 1) * u - q * v) / det, dy = ((p - 1) * v - r * u) / det
      a -= dx
      b -= dy
      const jump = Math.hypot(dx, dy)
      if (!(jump < 1e-2)) return null
      last = jump < 1e-13
    }
    return null
  }
  if (!settle(c)) return null
  const first = settle(around(0, 1)), begun = point, rates = []
  if (!first) return null
  for (let k = 0; k < 3 * ANCHORS; k++) {
    const rate = settle(around(k, 3 * ANCHORS))
    if (!rate) return null
    rates.push(rate)
  }
  // 一周して別の周期点に移るなら、円の中に分岐点がある。
  if (!settle(around(0, 1)) || Math.hypot(point[0] - begun[0], point[1] - begun[1]) > 1e-9) return null
  const terms = Array.from({ length: ANCHORS }, (_, t) => {
    let size = 0, turn = 0
    for (let k = 0; k < ANCHORS; k++) {
      const [x, y] = rates[3 * k], [p, q] = [Math.cos(-2 * Math.PI * k * t / ANCHORS) / ANCHORS, Math.sin(-2 * Math.PI * k * t / ANCHORS) / ANCHORS]
      size += x * p - y * q
      turn += x * q + y * p
    }
    return { size, turn }
  })
  const multiplier = (c) => {
    const [u, v] = [(c[0] - center[0]) / reach, (c[1] - center[1]) / reach]
    let x = 0, y = 0
    for (let t = ANCHORS - 1; t >= 0; t--) [x, y] = [x * u - y * v + terms[t].size, x * v + y * u + terms[t].turn]
    return [x, y]
  }
  // 結ぶのに使わなかった点でのずれが、円板の中のずれの上限になる。
  const pull = 4 * Math.max(...rates.map(([x, y], k) => {
    const [p, q] = multiplier(around(k, 3 * ANCHORS))
    return Math.hypot(p - x, q - y)
  })) + 1e-12
  if (!(pull < 1e-6)) return null
  const pullAt = (c) => 1 - Math.hypot(...multiplier(c))
  return { kernel, bailout, period, center, reach, terms, multiplier, pull, pullAt, covers: (c) => Math.hypot(c[0] - center[0], c[1] - center[1]) <= reach && pullAt(c) > pull, captures: () => true, curves: null }
}

// 画面ごとの、作った形と、作れなかった回数。
let families = { key: '', list: [], failed: 0 }
// 領域のある画素で、縮みが積もってこの量になるまでは領域に入るのを待つ。調べ直す間隔と、最初に調べる早さ。
export const PATIENT = 4, RECHECK = 1.25, EARLIER = 16
// 形を作れない画素が続けば、その画面ではあきらめる。
const MAX_FAILED = 6, MAX_FAMILIES = 32
export function familiesFor(kernel, bailout, view) {
  const key = view ? [...(view.start ?? []), ...view.center, view.reach, bailout].join() : ''
  if (families.kernel !== kernel || families.key !== key) families = { kernel, key, list: [], failed: 0 }
  return families
}
// その画面では、乗数だけで内側と決められるか。
export const decidedByRate = (known, kernel, bailout, view, program) => (known.sole ??= startsAtSoleCritical(program, kernel, view, bailout))
// 画素 c を含む円板で形を作る。画面全体で作れなければ、画素のまわりへ狭めていく。
export function addFamily(known, kernel, c, bailout, shape, view, program) {
  decidedByRate(known, kernel, bailout, view, program)
  if (known.failed >= MAX_FAILED || known.list.length >= MAX_FAMILIES || known.list.some((family) => family.period === shape.period && family.covers(c))) return
  for (let k = 0; k < MAX_SPLITS; k++) {
    const family = (known.sole ? buildRates : buildFamily)(kernel, c, bailout, shape.period, shape, k ? c : view.center, view.reach / 4 ** k)
    if (!family?.covers(c)) continue
    known.list.push(family)
    return
  }
  known.failed++
}
