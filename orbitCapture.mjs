// 吸引されるのが遅すぎて周期点のそばまで来ない軌道が、二度と外へ出ないことを確かめる。
// 中立に近い周期点のまわりを回る軌道は、周期点を中心とする円板には収まらない。そこで、写像が ζ → λζ に直る座標
// z = h(ζ) を軌道から求め、いまの点を含む領域 h(|ζ|≤1) が一周期の写像で自分の内側へ縮むことを円周の上で確かめる。
// 使うのは式の値と微分だけで、式の形にはよらない。領域の中で正則でない写像では、確かめられないものとして扱う。
import { makeAtlas, worthwhile } from './orbitAtlas.mjs'
import { compileLanes, LANES } from './orbitLanes.mjs'
import { compileOrbit, ESCAPED, ORBIT, RESTED } from './orbitWasm.mjs'

// 軌道の時間平均に使う点の数。両端で滑らかに 0 になる重みを掛けると、回転の成分が急速に消える。
// 周期点の場所は少ない点で見当を付け、反発的でなければ残りも使う。
const AVERAGE = 1024, GLANCE = 256
const bump = (n) => {
  const list = Float64Array.from({ length: n }, (_, i) => Math.exp(-((n / (i + 0.5)) * (n / (n - i - 0.5))))), total = list.reduce((a, b) => a + b)
  return list.map((v) => v / total)
}
const weights = bump(AVERAGE), glance = bump(GLANCE)
const FIRST_SIZE = 64
// いまの点は ζ=1 に当たる。その外側に取る余裕。渡された点の丸めを含む。
const MARGIN = 1 + 2 ** -13
// 円周上のずれは、領域が一周期で縮む幅のこの割合より小さくなければならない。
const TIGHT = 0.05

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
function transform(re, im, sign) {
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

// 座標を表す標本の数の上限。これで足りない領域は、軌道をさらに進めると滑らかな内側に入る。極端に長い軌道では、進める手間に見合うまで広げる。
const largestSize = (n) => Math.max(1024, Math.min(2 ** 15, n / 2 ** 12))
// 最初に確かめる反復数と、停止を問い合わせる間隔。
const FIRST_CHECK = 2 ** 16, SPAN = 2 ** 20
// 並べて進める一区間の反復数。
const BLOCK = 2 ** 10, LONG_BLOCK = 2 ** 16
// これより長い軌道は、並べずに一本ずつ進める。全体の時間を決めるので、一本の待ち時間の短い方がよい。
const LONE = 2 ** 24
// 途中で返してまとめ直す価値のある反復数。
const WORTH_RETURN = 2 ** 17
// 通った場所の写像を覚えながら進めるときの、一度に進める手間。停止への応答を保てる長さにする。
const ATLAS_EFFORT = 2 ** 26
// 停止への応答を保つために、一度の確認に使う反復数と、確かめる周期の長さを抑える。
const MAX_EFFORT = 2 ** 23, MAX_PERIOD = 2 ** 20
const divisor = (a, b) => {
  while (b) [a, b] = [b, a % b]
  return a
}

// 点 z から始まる軌道が、吸引的な周期から離れられないと確かめられたら true を返す。n はそこまでに進んだ反復数で、
// 確かめる手間をこの数に比例させる。reject には、反発的と分かった周期を覚えておき、同じ軌道では二度調べない。
export function isTrapped(kernel, [x, y], c, bailout, n, analytic, reject) {
  const { words, run } = kernel, span = Math.min(n / 32, MAX_PERIOD), effort = Math.min(n / 4, MAX_EFFORT)
  // 自分の近くへ戻るまでの反復数を、近づくたびに記録する。回転する軌道では、周期の異なる倍数が並ぶ。
  const load = (home) => {
    words.fill(0)
    words.set([x, y, ...c, bailout, x, y, home, x, y, 1e30])
  }
  load(0)
  const returns = []
  for (let done = 0, m = 1; m <= span; m *= 2) {
    run(m - done)
    done = m
    if (words[ORBIT.STATE] === ESCAPED) return false
    if (words[ORBIT.STATE] === RESTED) return true
    if (words[ORBIT.CLOSEST_AT] !== returns.at(-1)) returns.push(words[ORBIT.CLOSEST_AT])
  }
  const near = 2 * words[ORBIT.CLOSEST]
  if (near < 1e-3) {
    // 記録した反復数は周期の何倍かになりうる。同じくらい近くへ最初に戻る反復数を使う。
    load(Math.max(16 * near, 1e-12))
    if (settles(kernel, x, y, ...c, run(returns.at(-1)), bailout)) return true
  }
  if (!analytic) return false
  // 早い記録には、周期の倍数でないものが混じる。後ろから順に最大公約数を取り、短い周期から調べる。
  const periods = new Set()
  let common = 0
  for (let k = returns.length - 1; k >= 0; k--) {
    common = divisor(returns[k], common)
    if (k < returns.length - 1 && 2 * AVERAGE * common < effort) periods.add(common)
  }
  for (const period of [...periods].sort((a, b) => a - b)) {
    if (reject.has(period)) continue
    const found = isCaptured(kernel, [x, y], c, bailout, period, effort, largestSize(n))
    if (found) return true
    if (found === false) reject.add(period)
  }
  return false
}

// 確認のたびに作業用の配列を作ると、回収されるまでの分が Worker ごとに数十 MB たまる。大きさごとに一組を使い回す。
const spaces = new Map()
function workspace(n) {
  if (!spaces.has(n)) spaces.set(n, Array.from({ length: 10 }, () => new Float64Array(n)))
  const space = spaces.get(n)
  for (const list of space) list.fill(0)
  return space
}

// 直前に確かめた領域の座標。隣の画素の領域はほとんど同じ形なので、そこから始めれば円を広げる手順が要らない。
let previous = null
// 一周期ごとの位置を xs・ys に残しながら進める。範囲を出れば false を返す。
function record({ words, run }, period, xs, ys, from, to) {
  for (let k = from; k < to; k++) {
    xs[k] = words[ORBIT.X]
    ys[k] = words[ORBIT.Y]
    words[ORBIT.CLOSEST] = 0
    run(period)
    if (words[ORBIT.STATE] === ESCAPED) return false
  }
  return true
}

// 周期点 (a, b) のまわりの位置から、回転の一周ごとに繰り返す成分を取り出す。
function leading(xs, ys, a, b, pull, angle) {
  let x = 0, y = 0
  for (let k = 0; k < AVERAGE; k++) {
    const w = weights[k] * Math.exp(Math.min(pull * k, 700)), c = w * Math.cos(angle * k), d = -w * Math.sin(angle * k), u = xs[k] - a, v = ys[k] - b
    x += u * c - v * d
    y += u * d + v * c
  }
  return [x, y]
}

// ζ を u+iv 倍した点での h になるように、係数を直す。
function turned(hx, hy, [u, v]) {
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
function image(hx, hy, size, angle, qx, qy, dx, dy) {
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
const outcome = new Float64Array(2)
function compare({ words, run }, period, px, py, qx, qy, dx, dy) {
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
function correct(hx, hy, size, angle, px, py, wx, wy, tx, ty) {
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

// 点 z がこの周期の吸引域の中にあれば true。周期点が反発的なら false、決められなければ null を返す。
export function isCaptured(kernel, [zx, zy], [re, im], bailout, period, effort = Infinity, largest = 1024) {
  const { words, run, turn } = kernel
  let spent = 0
  words.fill(0)
  words[ORBIT.RE] = re
  words[ORBIT.IM] = im
  words[ORBIT.BAILOUT] = bailout

  // 時間平均から始めて、軌道が囲む周期点をニュートン法で求める。
  const [xs, ys] = workspace(AVERAGE)
  const follow = (from, to) => {
    spent += (to - from) * period
    return record(kernel, period, xs, ys, from, to)
  }
  words[ORBIT.X] = zx
  words[ORBIT.Y] = zy
  if (!follow(0, GLANCE)) return null
  const nextX = words[ORBIT.X], nextY = words[ORBIT.Y]
  let a = 0, b = 0
  for (let k = 0; k < GLANCE; k++) {
    a += glance[k] * xs[k]
    b += glance[k] * ys[k]
  }
  let slope = null
  for (let round = 0, jump = 1; jump > 1e-14; round++) {
    if (round > 12) return null
    words[ORBIT.X] = a
    words[ORBIT.Y] = b
    if (!turn(period)) return null
    slope = Array.from({ length: 4 }, (_, k) => words[ORBIT.SLOPE + k])
    const [p, q, r, s] = slope, u = words[ORBIT.X] - a, v = words[ORBIT.Y] - b, det = (p - 1) * (s - 1) - q * r
    const dx = ((s - 1) * u - q * v) / det, dy = ((p - 1) * v - r * u) / det
    a -= dx
    b -= dy
    jump = Math.hypot(dx, dy)
    if (!(jump < 1)) return null
  }
  const [p, q, r, s] = slope
  if (Math.hypot(p - s, q + r) > 1e-9) return null
  const size = Math.hypot(p + s, r - q) / 2, angle = Math.atan2(r - q, p + s), pull = 1 - size
  // 微分を合成する間に積もる丸めより、はっきり小さいか。
  if (!(Math.abs(pull) > 1e-14 * period)) return null
  if (pull < 0) return false
  words[ORBIT.X] = nextX
  words[ORBIT.Y] = nextY
  if (!follow(GLANCE, AVERAGE)) return null

  // 軌道の回転の一周ごとの成分から、いまの点を ζ=1 とする座標の一次の係数を求める。
  const first = leading(xs, ys, a, b, pull, angle)
  // 小さな円から始め、h(λζ)=f(h(ζ)) をニュートン法で満たしながら、いまの点を含む大きさまで広げる。
  let n, hx, hy, radius, growth = 1.5, kept = null, retries = 0, reused = previous?.kernel === kernel && previous.period === period
  const start = () => {
    n = FIRST_SIZE
    hx = new Float64Array(n)
    hy = new Float64Array(n)
    radius = 0.3
    hx[1] = first[0] * radius
    hy[1] = first[1] * radius
  }
  if (reused) {
    // 一次の係数の比だけ ζ を回して、いまの点を ζ=1 にそろえる。
    ;({ n, radius } = previous)
    hx = previous.hx.slice()
    hy = previous.hy.slice()
    turned(hx, hy, over(first, previous.first))
    // 丸めだけになった高い次数を落とす。円を広げる向きの比では、丸めも大きくなる。
    while (n > FIRST_SIZE && hx.subarray(n / 4, n / 2).every((v, j) => Math.abs(v) < 1e-13 && Math.abs(hy[n / 4 + j]) < 1e-13)) n /= 2
    hx = hx.slice(0, n)
    hy = hy.slice(0, n)
    hx.fill(0, n / 2)
    hy.fill(0, n / 2)
  } else start()
  for (;;) {
    let state = '', before = Infinity
    for (let round = 0; round < 12 && !state; round++) {
      if (spent > effort) return null
      const [px, py, qx, qy, dx, dy, wx, wy, tx, ty] = workspace(n)
      px.set(hx)
      py.set(hy)
      px[0] = qx[0] = a
      py[0] = qy[0] = b
      const tail = image(hx, hy, size, angle, qx, qy, dx, dy)
      transform(px, py, 1)
      transform(qx, qy, 1)
      transform(dx, dy, 1)
      // 円周上のずれを、像の円周に沿った微分で割る。
      spent += n * period
      compare(kernel, period, px, py, qx, qy, dx, dy)
      const [miss, slowest] = outcome
      if (!(miss < 1)) state = 'lost'
      else if (radius >= MARGIN && miss < TIGHT * pull * Math.sqrt(slowest)) {
        if (!holds(hx, hy, zx - a, zy - b)) return null
        previous = { kernel, period, n, radius, hx, hy, first }
        return true
      }
      else if (radius < MARGIN && miss < 1e-6 && tail < 1e-7) state = 'ready'
      else if (round && tail > 1e-3 * miss && tail > 1e-15) state = 'short'
      else if (round > 2 && miss > before / 2) state = 'lost'
      if (state) break
      before = miss
      transform(px, py, -1)
      correct(hx, hy, size, angle, px, py, wx, wy, tx, ty)
    }
    if (state === 'short') {
      if (2 * n > largest) return null
      n *= 2
      const wide = (list) => {
        const next = new Float64Array(n)
        next.set(list.subarray(0, n / 4))
        return next
      }
      hx = wide(hx)
      hy = wide(hy)
      continue
    }
    if (state !== 'ready' && reused) {
      reused = false
      start()
      continue
    }
    if (state === 'ready') kept = { hx: hx.slice(), hy: hy.slice(), n, radius }
    else {
      if (!kept || ++retries > 8) return null
      ;({ n, radius } = kept)
      hx = kept.hx.slice()
      hy = kept.hy.slice()
      growth = 1 + (growth - 1) / 3
    }
    const factor = Math.min(growth, MARGIN * (1 + 1e-9) / radius)
    turned(hx, hy, [factor, 0])
    radius *= factor
  }
}

// 点が領域の内側にあるか。境界の曲線が点のまわりを一度だけ回ることを確かめる。
function holds(hx, hy, x, y) {
  const px = hx.slice(), py = hy.slice(), n = px.length
  transform(px, py, 1)
  let around = 0
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const ax = px[j] - x, ay = py[j] - y, bx = px[i] - x, by = py[i] - y
    around += Math.atan2(ax * by - ay * bx, ax * bx + ay * by)
  }
  return Math.round(around / (2 * Math.PI)) === 1
}

// 軌道を絶対座標で最後まで進める。脱出するか、二度と脱出しないと確かめられるか、max 反復に達するまで続ける。
// orbits の各要素の x・y・n・c を始めの状態とし、結果の state に ESCAPED（脱出）、RESTED（内側と確定）、
// 0（limit 反復まで進めても決まらない）、UNFINISHED（後回し）のいずれかを書き込む。
// 確かめられないまま反復の終わりに着いた軌道には spent の印を付ける。
// patience 反復より長い軌道は、ほかの軌道がすべて終われば後回しにして返す。そのうち、一本ずつ進める長さのものには lone の印を付ける。
// analytic でない式では、円板が縮むことだけで確かめる。
export const UNFINISHED = 4
// 写像の表は大きいので、式ごとに一つを使い回す。別の軌道に移ると、表は中身だけを忘れる。
const atlases = new WeakMap()
// 折り目を持つ式などには、脱出せず、周期にも近づかない軌道が画面の広い範囲を占める画角がある。いくら進めても決まらない。
// 通常の境界では、反復を数倍に延ばすたびに残りの半分以上が決まる。そこで段ごとに実際に決まった割合を数え、
// ほとんど決まらない段が見つかれば、その先へは進めずに未確定とする。式の種類は判定に使わない。
// enough は、段ごとに、判断に使う軌道の数を返す。window を超えた分は古い結果から重みを減らすので、決まるようになれば元に戻る。
const HOPELESS = 0.75
export function makeOutlook(enough, window = Infinity) {
  const stages = new Map()
  const known = (stage) => (stages.get(stage)?.tried ?? 0) >= enough(stage)
  const hopeless = (stage) => known(stage) && stages.get(stage).kept > HOPELESS * stages.get(stage).tried
  return {
    note(stage, tried, kept) {
      const seen = stages.get(stage) ?? { tried: 0, kept: 0 }, scale = seen.tried + tried > window ? 0.5 : 1
      stages.set(stage, { tried: scale * (seen.tried + tried), kept: scale * (seen.kept + kept) })
    },
    // その段の見通しを立てられるだけの結果が揃ったか。
    known,
    // その段を始めた軌道が、ほとんど決まらなかったか。
    hopeless,
    // その段まで進める価値があるか。from より早い段の結果は数えない。
    worth: (stage, from = 0) => ![...stages.keys()].some((at) => at >= from && at <= stage && hopeless(at)),
  }
}
export function followOrbits(program, orbits, { bailout, max, limit, analytic, patience = Infinity, together = false, gather = false }, stopped) {
  const kernel = compileOrbit(program), last = Math.min(max, limit), lanes = compileLanes(program), active = new Array(LANES).fill(null)
  const late = [], far = worthwhile(kernel)
  // すでに一本ずつ進めている軌道は、そのまま続ける。together では、長い軌道も並べて進める。
  if (patience < Infinity && !together && !orbits.every((orbit) => orbit.lone)) patience = Math.min(patience, LONE)
  let waiting = 0, running = 0
  // 一本だけを正確な反復数とともに進め、終われば true を返す。
  const exactly = (orbit, steps) => {
    const { words, run } = kernel
    words.fill(0)
    words.set([orbit.x, orbit.y, ...orbit.c, bailout])
    words[ORBIT.MARK_X] = 1e10
    orbit.n += run(Math.min(steps, last - orbit.n))
    orbit.x = words[ORBIT.X]
    orbit.y = words[ORBIT.Y]
    orbit.state = words[ORBIT.STATE]
    return orbit.state > 0
  }
  // 一本だけを進める。範囲を出るまでは、近づいた点の記録などを省いた計算で足りる。
  const single = lanes && compileLanes(program, true)
  const alone = (orbit, steps) => {
    for (const goal = Math.min(last, orbit.n + steps); single && orbit.n + LONG_BLOCK <= goal; orbit.n += LONG_BLOCK) {
      single.x[0] = single.x[1] = orbit.x
      single.y[0] = single.y[1] = orbit.y
      single.re[0] = single.re[1] = orbit.c[0]
      single.im[0] = single.im[1] = orbit.c[1]
      single.doubt.fill(0)
      single.bailout[0] = bailout
      single.run(LONG_BLOCK)
      if (single.doubt[0]) return exactly(orbit, LONG_BLOCK)
      orbit.x = single.x[0]
      orbit.y = single.y[0]
      steps -= LONG_BLOCK
    }
    return steps > 0 && exactly(orbit, steps)
  }
  const jump = (orbit) => {
    if (!atlases.has(kernel)) atlases.set(kernel, makeAtlas(kernel))
    const travel = atlases.get(kernel)
    const { escaped, steps, x, y, stuck } = travel(orbit.x, orbit.y, orbit.c, bailout, Math.min(last, orbit.check) - orbit.n, ATLAS_EFFORT)
    Object.assign(orbit, { x, y, n: orbit.n + steps, stuck })
    if (escaped) orbit.state = ESCAPED
    return escaped
  }
  const ended = (orbit) => {
    if (orbit.n >= last) {
      orbit.state = orbit.n >= max ? RESTED : 0
      orbit.spent = true
      return true
    }
    if (orbit.n < orbit.check) return false
    orbit.check = 2 * orbit.n
    if (!isTrapped(kernel, [orbit.x, orbit.y], orbit.c, bailout, orbit.n, analytic, orbit.reject)) return false
    orbit.state = RESTED
    return true
  }
  // 一反復が重い式ほど、早く確かめて反復を減らす方が得になる。
  const first = 2 ** Math.round(Math.log2(FIRST_CHECK / kernel.weight))
  const begin = (orbit) => Object.assign(orbit, { check: orbit.check ?? Math.max(2 * orbit.n, first), reject: orbit.reject ?? new Set(), state: 0 })
  const put = (i, orbit) => {
    lanes.x[i] = orbit?.x ?? 0
    lanes.y[i] = orbit?.y ?? 0
    lanes.re[i] = orbit?.c[0] ?? 0
    lanes.im[i] = orbit?.c[1] ?? 0
  }
  for (let round = 1; lanes; round++) {
    for (let i = 0; i < LANES; i++) {
      if (active[i] || waiting === orbits.length) continue
      put(i, active[i] = begin(orbits[waiting++]))
      running++
    }
    // 残りが一本なら、並べて進める意味はない。
    if (running < 2 || ((round & 63) === 0 && stopped())) break
    if (waiting === orbits.length && active.every((orbit) => !orbit || orbit.n >= patience)) break
    // gather では、並べる幅を半分も満たせなくなれば、残りを返してほかの束の残りとまとめ直してもらう。
    if (gather && waiting === orbits.length && running <= LANES / 2 && active.every((orbit) => !orbit || orbit.n >= WORTH_RETURN)) break
    lanes.doubt.fill(0)
    lanes.bailout[0] = bailout
    lanes.run(BLOCK)
    for (let i = 0; i < LANES; i++) {
      const orbit = active[i]
      if (!orbit) continue
      let over = false
      // 途中で範囲を出た軌道と反復の上限をまたぐ軌道は、この区間を一本で進め直して正確な反復数を得る。
      if (lanes.doubt[2 * i] || orbit.n + BLOCK > last) {
        over = exactly(orbit, BLOCK)
        put(i, orbit)
      } else {
        orbit.x = lanes.x[i]
        orbit.y = lanes.y[i]
        orbit.n += BLOCK
      }
      if (!over && !ended(orbit)) {
        // patience に達した軌道は、待っている軌道があれば席を譲る。
        if (orbit.n < patience ? orbit.n < LONE || together : waiting === orbits.length && (orbit.n < LONE || together)) continue
        late.push(orbit)
      }
      active[i] = null
      put(i, null)
      running--
    }
  }
  const rest = [...late, ...active.filter(Boolean), ...orbits.slice(waiting).map(begin)]
  for (const orbit of rest) {
    for (;;) {
      if (stopped()) return
      if (orbit.n >= patience || (gather && orbit.n >= WORTH_RETURN)) {
        orbit.state = UNFINISHED
        orbit.early = orbit.n < patience
        orbit.lone = orbit.n >= LONE
        break
      }
      if ((orbit.n >= far && !orbit.stuck ? jump(orbit) : alone(orbit, Math.min(SPAN, orbit.check - orbit.n, orbit.n < far ? far - orbit.n : SPAN))) || ended(orbit)) break
    }
  }
}

export const over = (a, b) => { const s = b[0] ** 2 + b[1] ** 2; return [(a[0] * b[0] + a[1] * b[1]) / s, (a[1] * b[0] - a[0] * b[1]) / s] }
export const times = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]

// (1+J) の作用素ノルムの二乗から 1 を引いた値の半分。負なら、周期点のそばの差はどの向きにも縮む。
export function growth([a, b, c, d]) {
  const p = 2 * a + a * a + c * c, r = 2 * d + b * b + d * d
  return (p + r + Math.hypot(p - r, 2 * (b + c + a * b + c * d))) / 4
}

// いまの点の近くの周期点をニュートン法で求め、周期点を中心とする円板で一周期の写像が縮むかどうかを決める。
// 式の値だけを使うので、どの式にも使える。GPU のカーネルの settlingShader と同じ考え方による。
export function settles(kernel, x, y, re, im, period, bailout, advance, linearize) {
  // 一周回った点のずれと、一周期の写像から恒等写像を引いた微分。
  const turn = (a, b) => {
    if (kernel) {
      const { words } = kernel, k = ORBIT.SLOPE
      words.set([a, b, re, im, bailout])
      return kernel.turn(period) ? { miss: [words[0] - a, words[1] - b], j: [words[k] - 1, words[k + 1], words[k + 2], words[k + 3] - 1] } : null
    }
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
