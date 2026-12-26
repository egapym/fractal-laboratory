// WebGPU を使えない環境で、長い反復を CPU で描く。GPU の共通カーネルと同じ参照・区間の表・はしごを倍精度で読み、
// 参照に沿う間はまとめて進め、離れた後は絶対座標で進めながら、画素自身の吸引的な周期を確かめる。
import { compileIterationFunction } from './customFunctionParser.mjs'
import { CustomDeepZoom, isLight, iterationLimit, MAX_ITERATIONS } from './customDeepZoom.mjs'
import { deltaProgram, kernelProgram } from './customPerturbation.mjs'
import { FIRST_LEVEL, makeLinearizer, prepareRebase } from './rebasedPerturbation.mjs'
import { encodeCount, isVast } from './rebasedPerturbationGpu.mjs'
import { BAILOUT_SMOOTH } from './sharedCalculations.mjs'

const inside = [2, 0, 0, 0]
const LARGE = 1e20
// 差分の二乗と三乗が倍精度の範囲に収まる倍率。これより深い画角には指数を分けた計算が要る。
const MAX_PRECISION = 320
// 桁落ちを補う点がある式では、倍精度の差分が桁を保てる倍率に限る。
const MAX_PLAIN_PRECISION = 48
// 参照との差がこれより大きくなった画素は、絶対座標で進める。
const FREE = 2 ** -4
// 離れた画素が始点へ戻ったとみなす距離。
const HOME = 2 ** -6
// 一標本に使う手順の上限。周期に捕まったことを確かめられず、脱出もしない画素は、集合の境界のすぐそばにある。
const STEP_LIMIT = 2 ** 21
// 合流点へ戻った回数がこの値の 2 の冪倍になるたびに、吸引的な周期に捕まったかどうかを調べる。
const FIRST_LAP = 8
const MAX_TRIAL = 2 ** 17

export function canRenderLong(task) {
  if (!(task.maxIter > MAX_ITERATIONS) || task.trapSpec || task.periodRotation != null || task.convergenceSupersampling) return false
  if (!(task.requiredPrecision > 27 && task.requiredPrecision <= MAX_PRECISION)) return false
  // 画素の間隔が 0 の画角には、差分の単位がない。
  if (task.frameTopLeft.some((v, i) => v.bigInt === task.frameBottomRight[i].bigInt)) return false
  const formula = formulaOf(task), program = deltaProgram(formula)
  return !!program && !program.converge && task.maxIter <= iterationLimit(formula, program) &&
    (isLight(program) || task.requiredPrecision <= MAX_PLAIN_PRECISION || !program.special)
}

// 二次式の標準の画角も、同じ計算で描けるように式と脱出半径をそろえる。
export const asLongTask = (task) => (task.fractalType === 'mandelbrot' || task.fractalType === 'julia' ? {
  ...task, fractalType: task.fractalType === 'julia' ? 'julia-custom' : 'custom', iterationFunction: 'z^2 + c',
  ...(task.fractalType === 'mandelbrot' && {
    z0: [0, 0], z0Real: 0, z0Imag: 0, z0Components: null, juliaComponents: null,
    escapeRadius: task.smooth ? Math.sqrt(BAILOUT_SMOOTH) : task.escapeRadius ?? 4,
  }),
} : task)

const formulaOf = (task) => (task.fractalType === 'mandelbrot' || task.fractalType === 'julia' ? 'z^2 + c' : task.iterationFunction)

// 画面全体で一本の参照を使う。同じ Worker が受け持つタイルの間では、参照と表を使い回す。
let saved = null
export function longSampler(task, asked) {
  // 停止の問い合わせは、続けて呼ぶと次から false に戻る。途中で止めた参照を残さないよう、一度止まったら止まったままにする。
  let halted = false
  const stopped = () => (halted ||= asked())
  const key = JSON.stringify([formulaOf(task), task.maxIter, task.escapeRadius, task.frameWidth, task.frameHeight, task.precision,
    task.z0Real, task.z0Imag, task.juliaRe, task.juliaIm, task.fractalType, task.z0Components, task.juliaComponents,
    ...[...task.frameTopLeft, ...task.frameBottomRight].map((v) => String(v.bigInt))])
  if (saved?.key !== key) {
    const whole = { ...task, iterationFunction: formulaOf(task), xOffset: 0, yOffset: 0, w: task.frameWidth, h: task.frameHeight, supersampling: 0, finalOnly: false }
    const deep = new CustomDeepZoom(whole, stopped, true, undefined, true)
    const sample = stopped() ? null : makeSampler(deep)
    if (stopped()) return null
    saved = { key, sample }
  }
  const { sample } = saved
  return sample && ((x, y) => sample(x + task.xOffset, y + task.yOffset, stopped))
}

function makeSampler(deep) {
  const { task, bailout, mask, step, delta } = deep, ref = deep.references[0]
  if (!ref || !deep.rebasable || !(bailout < Infinity)) return null
  const { c, result } = ref
  let { orbit } = ref
  if (orbit.gaps || (result[0] === 2 && !orbit.period && !orbit.junction && orbit.length <= task.maxIter)) return null
  const data = prepareRebase(deep, ref)
  if (!data || (data.records && !isLight(deep.program) && task.requiredPrecision > MAX_PLAIN_PRECISION)) return null
  // 脱出した参照は、画素が離れるまで延ばした点を続けて持つ。
  if (orbit.tail) orbit = Object.assign([...orbit, ...orbit.tail], { fixed: orbit.fixed })
  const { table, bases, last, loop, cubic } = data, stride = 4 * data.stride, max = task.maxIter
  const advance = compileIterationFunction(task.iterationFunction), linearize = makeLinearizer(kernelProgram(deep.program))
  const vast = isVast(task), code = vast ? encodeCount : (n) => n
  // c の差分に掛ける係数は、画素の間隔を 1 前後にそろえた単位で表されている。
  const unit = 2 ** data.exponent, start = orbit[0], junction = loop?.join ?? -1
  const shift = loop ? loop.shift.m.map((v) => v * 2 ** loop.shift.e) : null
  // 始点からの差は、近い点では表にある桁の揃った値を使う。
  const fromStart = (m) => {
    const x = orbit[m][0] - start[0], y = orbit[m][1] - start[1]
    if (Math.max(Math.abs(x), Math.abs(y)) > 2 ** -26) return [x, y]
    const scale = 2 ** data.points[4 * m + 2]
    return [table[2 * m] * scale, table[2 * m + 1] * scale]
  }
  const fits = (at, size) => (table[at + 10] > size ? 1 : cubic && table[at + 34] > size && table[at + 35] < size ? 2 : 0)
  // 区間の表の写像を差分に当てる。dx・dy を書き換える。
  let dx = 0, dy = 0
  const apply = (at, kind, cx, cy) => {
    const ka = 2 ** table[at + 8], kb = 2 ** table[at + 9]
    let x = table[at] * dx + table[at + 1] * dy, y = table[at + 2] * dx + table[at + 3] * dy
    if (kind === 2) {
      const q = at + 12, X = dx * 2 ** -table[at + 11], Y = dy * 2 ** -table[at + 11]
      const T = (i) => table[q + i]
      const p = cx * unit, r = cy * unit
      x += (T(14) * p + T(16) * r) * dx + (T(15) * p + T(17) * r) * dy
      y += (T(18) * p + T(20) * r) * dx + (T(19) * p + T(21) * r) * dy
      x += dx * (X * (T(0) + X * T(6) + Y * T(8)) + Y * (T(2) + Y * T(10))) + dy * Y * (T(4) + Y * T(12))
      y += dx * (X * (T(1) + X * T(7) + Y * T(9)) + Y * (T(3) + Y * T(11))) + dy * Y * (T(5) + Y * T(13))
    }
    dx = ka * x + kb * (table[at + 4] * cx + table[at + 5] * cy)
    dy = ka * y + kb * (table[at + 6] * cx + table[at + 7] * cy)
  }
  // 一周期の三次写像の係数から、画素自身の周期点を求め、いまの差分がその縮小域に入っているかを決める。
  // 式の値の差分商より桁が多く、中立に極端に近い周期も見分けられる。
  const captured = (cx, cy) => {
    const at = 4 * loop.base, q = table.subarray(at + 12, at + 36), range = 2 ** Math.min(q[22], 100)
    const size = 2 ** table[at + 8], push = 2 ** table[at + 9], bend = 2 ** -table[at + 11], turn = 2 ** loop.turn.e
    const x = dx, y = dy, p = cx * unit, r = cy * unit
    if (!(Math.max(Math.abs(x), Math.abs(y)) < range)) return false
    const line = loop.turn.m.map((v, i) => v * turn + size * (q[14 + i + (i > 1 ? 2 : 0)] * p + q[16 + i + (i > 1 ? 2 : 0)] * r))
    const bx = push * (table[at + 4] * cx + table[at + 5] * cy), by = push * (table[at + 6] * cx + table[at + 7] * cy)
    const norm = (i) => Math.hypot(q[i], q[i + 1])
    let a = x, b = y, near = Infinity, j = null
    for (let k = 0; k < 14; k++) {
      if (!(Math.max(Math.abs(a), Math.abs(b)) < range)) return false
      const X = a * bend, Y = b * bend
      const value = (i) => a * (X * (q[i] + X * q[6 + i] + Y * q[8 + i]) + Y * (q[2 + i] + Y * q[10 + i])) + b * Y * (q[4 + i] + Y * q[12 + i])
      const left = (i) => 2 * X * q[i] + Y * q[2 + i] + 3 * X * X * q[6 + i] + 2 * X * Y * q[8 + i] + Y * Y * q[10 + i]
      const right = (i) => X * q[2 + i] + 2 * Y * q[4 + i] + X * X * q[8 + i] + 2 * X * Y * q[10 + i] + 3 * Y * Y * q[12 + i]
      const mx = line[0] * a + line[1] * b + bx + size * value(0), my = line[2] * a + line[3] * b + by + size * value(1)
      j = [line[0] + size * left(0), line[1] + size * right(0), line[2] + size * left(1), line[3] + size * right(1)]
      const det = j[0] * j[3] - j[1] * j[2]
      if (!det) return false
      const ux = (j[3] * mx - j[1] * my) / det, uy = (j[0] * my - j[2] * mx) / det
      a -= ux
      b -= uy
      const settled = near <= 1e-6 * Math.max(Math.abs(a), Math.abs(b))
      near = Math.max(Math.abs(ux), Math.abs(uy))
      if (settled) break
    }
    const away = Math.hypot(x - a, y - b), reach = Math.hypot(a, b), mu = Math.hypot(j[0], j[2]), first = norm(0)
    if (!(near <= 1e-3 * away || near <= 1e-5 * reach)) return false
    const grow = growth(j) * 2
    // 係数は単精度で保存されているので、その丸めの分を差し引く。
    const slack = 2e-7 * (mu + 2 * size * first * reach * bend) + 40 * size * first * bend * near
    if (!(grow < -slack)) return false
    if (Math.hypot(j[0] - j[3], j[1] + j[2]) <= 0.01 * mu && Math.hypot(q[4] + q[0], q[5] + q[1]) + Math.hypot(q[2] + 2 * q[1], q[3] - 2 * q[0]) <= 0.01 * first) {
      const px = size * bend * q[0], py = size * bend * q[1], s = px * px + py * py
      const ox = (j[0] * px + j[2] * py) / s, oy = (j[2] * px - j[0] * py) / s, gap = Math.hypot(ox, oy)
      let ratio = away / Math.hypot(x - a + ox, y - b + oy)
      if (ratio < 0.98) {
        ratio *= Math.exp(Math.min(4 * norm(6) / first * bend * gap * (1 + ratio / (1 - ratio)), 10))
        if (ratio < 0.98 && reach + gap * ratio / (1 - ratio) < range / 2) return true
      }
    }
    // 円板の中で微分が変わる幅。
    const R = away * bend, P = reach * bend
    const change = size * (2 * (first + norm(2) + norm(4)) * R + 3 * (norm(6) + norm(8) + norm(10) + norm(12)) * (2 * P + R) * R)
    return change < -grow / 4 && Math.max(away + reach, Math.hypot(x, y)) < range
  }
  // 一周期の終わりは合流点へ戻る。合流点では、参照の点との差を周期点との差に直す。
  const arrive = (m) => {
    if (m === junction) {
      dx += shift[0]
      dy += shift[1]
    } else if (loop && m === last) return junction
    return m
  }

  return (px, py, stopped) => {
    const cx = mask & 1 ? 0 : (px - ref.x) * step[0], cy = mask & 2 ? 0 : (py - ref.y) * step[1]
    // z0 だけを画素に対応させる式では、差分の初期値も画素の座標から決める。
    dx = mask & 4 ? (px - ref.x) * step[0] : 0
    dy = mask & 8 ? (py - ref.y) * step[1] : 0
    if ((start[0] + dx) ** 2 + (start[1] + dy) ** 2 >= bailout * (1 - 1e-13)) return deep.direct(px, py)
    const re = c[0] + cx, im = c[1] + cy, dc = [cx, cy]
    const escape = (n, x, y) => [code(n + 3), Math.min(x * x + y * y, 1e30), x || Math.sign(dx) * Number.MIN_VALUE, -(y || Math.sign(dy) * Number.MIN_VALUE), false]
    let m = 0, n = 0, rung = 0, laps = 0, apart = false, x = 0, y = 0, work = 0
    let markX = 1e10, markY = 0, markN = 0, closest = 1e30, closestAt = 0, next = 64
    // 同じ所へ戻るまでの反復数を測り、手順の数が 2 の冪に達するたびに、その周期に捕まったかどうかを確かめる。
    // 参照に沿う間も調べる。周期ごとに参照の先頭へ戻る画素は、離れている時間がほとんどない。
    const caught = () => {
      const size = Math.max(Math.abs(x - markX), Math.abs(y - markY))
      if (size < closest && n > markN) {
        closest = size / 2
        closestAt = n - markN
      }
      if (work < next) return false
      next = 2 * work
      if (closest < 1e-3 && closestAt <= MAX_TRIAL && 40 * closestAt <= work && settles(advance, linearize, x, y, re, im, closestAt, bailout)) return true
      markX = x
      markY = y
      markN = n
      closest = 1e30
      closestAt = 0
      return false
    }
    for (;;) {
      if ((++work & 4095) === 0 && stopped()) return inside
      if (work > STEP_LIMIT) return inside
      if (apart) {
        const point = advance(x, y, re, im, n)
        if (point[0] === x && point[1] === y) return inside
        x = point[0]
        y = point[1]
        n++
        const q = x * x + y * y
        if (!(q <= bailout)) return Math.abs(x) < LARGE && Math.abs(y) < LARGE ? escape(n, x, y) : [code(n + 3), 1e30, LARGE, 0]
        if (n >= max) return inside
        const ax = x - start[0], ay = y - start[1]
        if (ax < HOME && ax > -HOME && ay < HOME && ay > -HOME) {
          dx = ax
          dy = ay
          m = 0
          apart = false
        }
        if (caught()) return inside
        continue
      }
      const size = Math.log2(Math.max(Math.abs(dx), Math.abs(dy))) + 0.5
      if (m === junction) {
        laps++
        if (cubic && !(laps & (laps - 1)) && laps >= FIRST_LAP && captured(cx, cy)) return inside
        const at = (k) => 4 * loop.base + stride * k
        while (rung > 0 && !fits(at(rung), size)) rung--
        let fit = fits(at(rung), size)
        if (fit) {
          for (let more; rung + 1 < loop.rounds && (more = fits(at(rung + 1), size)); rung++) fit = more
          // 範囲に収まる区間では脱出しないので、上限をまたぐ区間に入った画素は内側と決まる。
          n += loop.cycle * 2 ** rung
          if (n >= max) return inside
          apply(at(rung), fit, cx, cy)
          continue
        }
        rung = 0
      }
      let length = 0
      if (m > 0 && ((m - 1) & ((1 << FIRST_LEVEL) - 1)) === 0) {
        let block = 0, kind = 0
        for (let l = 0; l < bases.length; l++) {
          const bits = l + FIRST_LEVEL, k = (m - 1) >> bits, long = 1 << bits
          if (k << bits !== m - 1 || m + long > last || n + long > max) break
          const at = 4 * bases[l] + stride * k, fit = fits(at, size)
          if (!fit) break
          length = long
          block = at
          kind = fit
        }
        if (length) apply(block, kind, cx, cy)
      }
      if (length) {
        m += length
        n += length
        m = arrive(m)
      } else {
        ;[dx, dy] = delta(orbit[m], c, [dx, dy], dc, m, orbit)
        m = arrive(m + 1)
        n++
      }
      x = orbit[m][0] + dx
      y = orbit[m][1] + dy
      const q = x * x + y * y, far = Math.max(Math.abs(dx), Math.abs(dy))
      if (!(q <= bailout)) return Math.abs(x) < LARGE && Math.abs(y) < LARGE ? escape(n, x, y) : [code(n + 3), 1e30, LARGE, 0]
      if (n >= max || caught()) return inside
      if (far >= FREE) {
        apart = true
        continue
      }
      // 始点からの距離が参照との差より短くなったら、参照の先頭からの差分に置き換える。
      if (m >= last || Math.max(Math.abs(orbit[m][0] - start[0]), Math.abs(orbit[m][1] - start[1])) < 8 * far) {
        const [sx, sy] = fromStart(m), ax = sx + dx, ay = sy + dy
        if (ax * ax + ay * ay < dx * dx + dy * dy) {
          dx = ax
          dy = ay
          m = 0
        } else if (m >= last) apart = true
      }
    }
  }
}

// (1+J) の作用素ノルムの二乗から 1 を引いた値の半分。負なら、周期点のそばの差はどの向きにも縮む。
function growth([a, b, c, d]) {
  const p = 2 * a + a * a + c * c, r = 2 * d + b * b + d * d
  return (p + r + Math.hypot(p - r, 2 * (b + c + a * b + c * d))) / 4
}

// いまの点の近くの周期点をニュートン法で求め、周期点を中心とする円板で一周期の写像が縮むかどうかを決める。
// 式の値だけを使うので、どの式にも使える。GPU のカーネルの settlingShader と同じ考え方による。
function settles(advance, linearize, x, y, re, im, period, bailout) {
  // 一周回った点のずれと、一周期の写像から恒等写像を引いた微分。
  const turn = (a, b) => {
    let u = a, v = b, p = 1, q = 0, r = 0, s = 1
    for (let k = 0; k < period; k++) {
      const { a: m } = linearize(u, v, re, im, 0, k), point = advance(u, v, re, im, 0)
      ;[p, q, r, s] = [m[0] * p + m[1] * r, m[0] * q + m[1] * s, m[2] * p + m[3] * r, m[2] * q + m[3] * s]
      u = point[0]
      v = point[1]
      if (!(u * u + v * v <= bailout)) return null
    }
    return { miss: [u - a, v - b], j: [p - 1, q, r, s - 1] }
  }
  let a = x, b = y, first = null, firstMiss = null, before = null
  for (let round = 0; round < 12; round++) {
    const now = turn(a, b)
    if (!now) return false
    const { miss, j } = now
    first ??= j
    firstMiss ??= miss
    const det = j[0] * j[3] - j[1] * j[2]
    if (!det) return false
    const ux = (j[3] * miss[0] - j[1] * miss[1]) / det, uy = (j[0] * miss[1] - j[2] * miss[0]) / det
    const away = Math.hypot(x - a, y - b), jump = Math.hypot(ux, uy)
    if (!(jump + away < 1 / 16)) return false
    // 周期点が並ぶ所では、残りのずれが小さく見えても微分はまだ変わる。前の回から変わらなくなるまで続ける。
    const moved = before ? Math.hypot(...j.map((v, i) => before[i] - v)) : Infinity
    before = j
    const grow = growth(j)
    if (jump <= Math.max(1e-6 * away, 1e-12) && moved <= 0.02 * Math.abs(grow)) {
      const change = Math.hypot(...j.map((v, i) => first[i] - v))
      // 微分を合成する間に積もる丸め。
      const slack = 1e-13 * period
      if (!(grow < -slack)) return false
      return 2 * change < -grow || contracts(j, first, firstMiss, x - a, y - b, away, slack)
    }
    a -= ux
    b -= uy
  }
  return false
}

// z について正則な写像では、二つの周期点が並ぶ所でも、比 (z-p1)/(z-p2) の等高線の内側から出ないことを使える。
function contracts(j, first, miss, x, y, away, slack) {
  const over = (a, b) => { const s = b[0] ** 2 + b[1] ** 2; return [(a[0] * b[0] + a[1] * b[1]) / s, (a[1] * b[0] - a[0] * b[1]) / s] }
  const times = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
  const mu = [j[0], j[2]], size = Math.hypot(...mu), change = first.map((v, i) => v - j[i])
  if (Math.hypot(j[0] - j[3], j[1] + j[2]) > 0.01 * size + slack || Math.hypot(change[0] - change[3], change[1] + change[2]) > 0.02 * Math.hypot(change[0], change[2]) + slack) return false
  const at = [x, y], line = times(mu, at), rest = over([miss[0] - line[0], miss[1] - line[1]], at)
  const cube = [change[0] - 2 * rest[0], change[2] - 2 * rest[1]], bend = [3 * rest[0] - change[0], 3 * rest[1] - change[2]]
  if (!(Math.hypot(...cube) < 0.5 * Math.hypot(...bend))) return false
  const other = times(over(mu, bend), at), apart = Math.hypot(...other)
  let ratio = away / Math.hypot(x + other[0], y + other[1])
  if (!(ratio < 0.98)) return false
  ratio *= Math.exp(Math.min((4 * Math.hypot(...cube) / (Math.hypot(...bend) * away)) * apart * (1 + ratio / (1 - ratio)), 10))
  if (!(ratio < 0.98)) return false
  const wide = apart * ratio / (1 - ratio)
  return wide < 8 * away && wide < 1 / 16
}
