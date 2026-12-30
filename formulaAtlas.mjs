// 平面をマスに分け、正則な写像をマスごとに多項式で覚える。
// 一反復の演算が多い式でも、画素は多項式を一度評価するだけで進める。軌道が通る場所は画面のどの画素でもほぼ同じなので、
// 少数の画素を先に追って、通ったマスだけを用意する。続けて使われるマスには、2^k 反復をまとめた写像も用意する。
// 使うのは式の値だけで、多項式で足りるかどうかは円周上の値から確かめる。どの正則な式でも同じ手順になる。
import { readsParameter } from './referenceSeries.mjs'

// 円周上の標本の数と、使う係数の数。係数は、マスの外接円の倍の円の上の値から求める。
const SAMPLES = 48, TERMS = 24
// 単精度では桁が足りない係数の数。残りは打ち消し合わないほど小さい。
const PAIRED = 12
// 一つの多項式の行数と、マスの行数。先頭の 2 行に続けて、多項式を二つ並べる。
const POLY_ROWS = PAIRED + (TERMS - PAIRED) / 2
export const ATLAS_ROWS = 2 + 2 * POLY_ROWS
// 省く項の許容差。組の精度の丸めと同じ程度にする。
const TAIL = 2 ** -44
// 最も粗いマスの幅（log2）の範囲と、分ける段数の上限。原点から離れるほど、幅を距離に合わせて広げる。
const ROOT = 4, LAST_ROOT = 67, DEPTH = 12
const ROOTS = 16 * (LAST_ROOT - ROOT + 1)
// 次の点の成分がこれを越えると、収束式の描画は範囲を越えたとみなして終える。
const THROWN = 1e20
// 円の半径。マスの幅の 2·RIM 倍。
const RIM = 0.75
// 雑音とみなす残りの上限。
const NOISE = 2 ** -26
// 用意するマスの上限と、まとめる反復数（log2）の候補。
const MAX_LEAVES = 16384, SPANS = [6, 4, 2]
// まとめた写像を作る手間に見合う、標本の訪問数。
const WORTH = 12
// マスにならない場所を、この回数通った軌道は追わない。
const PATIENCE = 8
// まとめて用意する遠方の範囲（log2）、最も細かいマスの幅の比、一度に求めるマスの数。
const FAR_ROOT = 6, FAR_LEAST = 1 / 16, FAR_BATCH = 2048
// 並べて追う軌道のために、マスを作る回数の上限。
const ROUNDS = 40
const cos = Float64Array.from({ length: SAMPLES }, (_, i) => Math.cos(2 * Math.PI * i / SAMPLES))
const sin = Float64Array.from({ length: SAMPLES }, (_, i) => Math.sin(2 * Math.PI * i / SAMPLES))

// 演算列を倍精度で評価する。並んだ点を演算ごとにまとめて進め、演算の種類を選ぶ手間を分け合う。
// 公開ページの CSP は文字列からの関数の生成を許さないので、演算列を JavaScript に直す方法は使えない。
// 戻り値の関数は、into の配列に、次の点の二つの成分、残差の二つの成分、残差の 2 の指数を並べる。
// 並んだ点の途中で式の分岐が変わったら、crossed を立てる。
let crossed = false
function evaluator({ ops }, output) {
  let v = new Float64Array(0)
  return (xs, ys, c, count, into) => {
    if (v.length < (ops.length + 4) * count) v = new Float64Array((ops.length + 4) * count)
    for (let i = 0; i < count; i++) {
      v[i] = xs[i]
      v[count + i] = ys[i]
      v[2 * count + i] = c[0]
      v[3 * count + i] = c[1]
    }
    for (let k = 0, to = 4 * count; k < ops.length; k++, to += count) {
      const { kind, a, b } = ops[k], p = a * count, q = b * count
      switch (kind) {
        case 'const': v.fill(a, to, to + count); break
        case '+': for (let i = 0; i < count; i++) v[to + i] = v[p + i] + v[q + i]; break
        case '-': for (let i = 0; i < count; i++) v[to + i] = v[p + i] - v[q + i]; break
        case '*': for (let i = 0; i < count; i++) v[to + i] = v[p + i] * v[q + i]; break
        case '/': for (let i = 0; i < count; i++) v[to + i] = v[p + i] / v[q + i]; break
        case 'max': for (let i = 0; i < count; i++) v[to + i] = Math.max(v[p + i], v[q + i]); break
        case 'test': v.copyWithin(to, p, p + count); break
        case 'merge': case 'choose': {
          let below = 0
          for (let i = 0; i < count; i++) {
            const less = v[p + i] < 0
            if (less) below++
            v[to + i] = v[(less ? b[0] : b[1]) * count + i]
          }
          if (below && below < count) crossed = true
          break
        }
        case 'hypot': for (let i = 0; i < count; i++) v[to + i] = Math.hypot(v[p + i], v[q + i]); break
        case 'logr': for (let i = 0; i < count; i++) v[to + i] = Math.log(Math.hypot(v[p + i], v[q + i])); break
        case 'angle': for (let i = 0; i < count; i++) v[to + i] = Math.atan2(v[q + i], v[p + i]); break
        case 'powr': for (let i = 0; i < count; i++) v[to + i] = Math.exp(v[p + i] * v[q + i]); break
        case 'exp': for (let i = 0; i < count; i++) v[to + i] = Math.exp(v[p + i]); break
        case 'sin': for (let i = 0; i < count; i++) v[to + i] = Math.sin(v[p + i]); break
        case 'cos': for (let i = 0; i < count; i++) v[to + i] = Math.cos(v[p + i]); break
        case 'fract': for (let i = 0; i < count; i++) v[to + i] = v[p + i] - Math.floor(v[p + i]); break
        default: for (let i = 0; i < count; i++) v[to + i] = Math[kind](v[p + i])
      }
    }
    output.forEach((from, k) => { for (let i = 0; i < count; i++) into[k][i] = v[from * count + i] })
    into[4].fill(0, 0, count)
  }
}

// 途中の値が倍精度の範囲を越える点のために、2 の指数を分けて評価する。
const LOW = Math.LN2 - 0.6931471803691238
const wideRun = {
  x: 0, e: 0,
  set(x, e) {
    if (x !== 0 && !(Math.abs(x) < 1e100 && Math.abs(x) > 1e-100)) {
      const k = Math.floor(Math.log2(Math.abs(x)))
      if (Number.isFinite(k)) {
        x *= 2 ** -Math.trunc(k / 2)
        x *= 2 ** -(k - Math.trunc(k / 2))
        e += k
      }
    }
    this.x = x
    this.e = x === 0 ? 0 : e
  },
  plain: (x, e) => (e > 2000 ? x * Infinity : x * 2 ** e),
  add(a, p, b, q) {
    if (a === 0) this.set(b, q)
    else if (b === 0) this.set(a, p)
    else if (p >= q) this.set(a + b * 2 ** (q - p), p)
    else this.set(a * 2 ** (p - q) + b, q)
  },
  exp(x) {
    // 固定小数点や GPU の計算と同じ大きさで、範囲を越えたとみなす。
    if (!(Math.abs(x) < 2 ** 20)) {
      this.x = x > 0 ? Infinity : x < 0 ? 0 : NaN
      this.e = 0
      return
    }
    const k = Math.round(x / Math.LN2)
    this.set(Math.exp(x - k * 0.6931471803691238 - k * LOW), k)
  },
  polar(kind, a, p, b, q) {
    const e = a === 0 ? q : b === 0 ? p : Math.max(p, q), x = a * 2 ** (p - e), y = b * 2 ** (q - e)
    if (kind === 'angle') this.set(Math.atan2(y, x), 0)
    else if (kind === 'hypot') this.set(Math.hypot(x, y), e)
    else this.set(Math.log(Math.hypot(x, y)) + e * Math.LN2, 0)
  },
  hyperbolic(kind, x) {
    if (Math.abs(x) < 300) return this.set(Math[kind](x), 0)
    this.exp(Math.abs(x))
    this.set(this.x * (kind === 'sinh' && x < 0 ? -0.5 : 0.5), this.e)
  },
}
// 一点を、指数を分けた値で評価する。
function wideEvaluator({ ops }, output) {
  const v = new Float64Array(ops.length + 4), e = new Float64Array(ops.length + 4), w = wideRun, plain = (i) => w.plain(v[i], e[i])
  return (x, y, c, i, into) => {
    v[0] = x
    v[1] = y
    v[2] = c[0]
    v[3] = c[1]
    for (let k = 0; k < ops.length; k++) {
      const { kind, a, b } = ops[k]
      switch (kind) {
        case 'const': w.set(a, 0); break
        case '+': w.add(v[a], e[a], v[b], e[b]); break
        case '-': w.add(v[a], e[a], -v[b], e[b]); break
        case '*': w.set(v[a] * v[b], e[a] + e[b]); break
        case '/': w.set(v[a] / v[b], e[a] - e[b]); break
        case 'max': {
          w.add(v[a], e[a], -v[b], e[b])
          const from = w.x < 0 ? b : a
          w.set(v[from], e[from])
          break
        }
        case 'test': w.set(v[a], e[a]); break
        case 'merge': case 'choose': {
          const from = v[a] < 0 ? b[0] : b[1]
          w.set(v[from], e[from])
          break
        }
        case 'hypot': case 'logr': case 'angle': w.polar(kind, v[a], e[a], v[b], e[b]); break
        case 'exp': w.exp(plain(a)); break
        case 'powr': w.exp(plain(a) * plain(b)); break
        case 'sinh': case 'cosh': w.hyperbolic(kind, plain(a)); break
        default: w.set(Math[kind](plain(a)), 0)
      }
      v[k + 4] = w.x
      e[k + 4] = w.e
    }
    into[0][i] = plain(output[0])
    into[1][i] = plain(output[1])
    if (output.length < 4) return
    // 残差は、二つの成分の指数をそろえて返す。
    const [p, q] = [output[2], output[3]], shared = Math.max(v[p] === 0 ? -1e9 : e[p], v[q] === 0 ? -1e9 : e[q])
    into[2][i] = v[p] === 0 ? 0 : v[p] * 2 ** (e[p] - shared)
    into[3][i] = v[q] === 0 ? 0 : v[q] * 2 ** (e[q] - shared)
    into[4][i] = shared < -1e8 ? 0 : shared
  }
}

// 円周上の値から係数を求める。
const x = new Float64Array(SAMPLES), y = new Float64Array(SAMPLES), size = new Float64Array(SAMPLES)
let most = 0, rest = 0, ends = 0
function spectrum(re, im) {
  for (let k = 0; k < SAMPLES; k++) {
    let a = 0, b = 0
    for (let q = 0, t = 0; q < SAMPLES; q++) {
      a += re[q] * cos[t] + im[q] * sin[t]
      b += im[q] * cos[t] - re[q] * sin[t]
      t += k
      if (t >= SAMPLES) t -= SAMPLES
    }
    x[k] = a / SAMPLES
    y[k] = b / SAMPLES
    size[k] = Math.hypot(x[k], y[k])
  }
  most = rest = 0
  for (let k = 1; k < TERMS; k++) most = Math.max(most, size[k] * 2 ** -k)
  for (let k = TERMS; k < SAMPLES; k++) rest += size[k] * 2 ** -k
  ends = Math.max(size[SAMPLES - 1], size[SAMPLES - 2])
}
// 負の次数に当たる係数や、使わない次数の係数が残れば、その円では多項式にできない。
// noise は、親のマスで残った大きさ。分けても小さくならない残りは式の評価の雑音で、多項式の側の誤差ではない。
const fits = (room, noise) => (rest <= room && ends <= 8 * room) || (noise > 0 && ends > noise / 16 && ends <= NOISE * (most + size[0]))
// 単位をマスの幅にそろえる。円の半径は幅の 2·RIM 倍。
function listed(real) {
  const list = new Float64Array(2 * TERMS)
  for (let k = 0, unit = 1; k < TERMS; k++, unit /= 2 * RIM) {
    list[2 * k] = x[k] * unit
    list[2 * k + 1] = real ? 0 : y[k] * unit
  }
  return list
}
const horner = (list, u, v, out) => {
  let a = 0, b = 0
  for (let k = 2 * TERMS - 2; k >= 0; k -= 2) {
    const t = a * u - b * v + list[k]
    b = a * v + b * u + list[k + 1]
    a = t
  }
  out[0] = a
  out[1] = b
}
// 円周を一周する間に、値が原点の周りを回らないこと。隣の標本までに大きく回るなら、数えられないので false を返す。
function winds(re, im) {
  let turn = 0
  for (let q = 0; q < SAMPLES; q++) {
    const p = (q + 1) % SAMPLES, d = Math.atan2(im[p] * re[q] - re[p] * im[q], re[p] * re[q] + im[p] * im[q])
    if (!(Math.abs(d) < 2)) return false
    turn += d
  }
  return Math.abs(turn) < 1
}
const ring = () => new Float64Array(SAMPLES), px = ring(), py = ring(), zr = ring(), zi = ring(), fr = ring(), fi = ring(), fe = ring(), gr = ring(), gi = ring()
const other = new Float64Array(2), lx = ring(), ly = ring(), at = new Float64Array(2)
const lanes = (count) => Array.from({ length: 5 }, () => new Float64Array(count))
// 分岐をまたぐマスを確かめる、マスの幅を単位とした点。
const INNER = [[-0.47, -0.41], [0.43, -0.46], [-0.44, 0.45], [0.46, 0.42], [0.02, -0.03], [-0.21, 0.19], [0.24, 0.17], [-0.03, -0.24]]
// 円周上の点のうち、先に調べる点と、残りの点。
const COARSE = Array.from({ length: SAMPLES }, (_, q) => q).filter((q) => q % 4 === 0), BETWEEN = Array.from({ length: SAMPLES }, (_, q) => q).filter((q) => q % 4)

// 表で進める方が、式を計算し直すより十分に軽くなる演算数。
const HEAVY = 128
// 値が折れる演算や、反復の番号と履歴を読む演算は、z だけの滑らかな写像にならない。分岐は、境目を避けたマスで使える。
const KINDS = new Set(['const', '+', '-', '*', '/', 'max', 'merge', 'test', 'choose', 'hypot', 'exp', 'logr', 'angle', 'powr', 'sin', 'cos', 'sinh', 'cosh'])
const PLACES = [[0.37, 0.53], [-1.18, 0.74], [2.21, -1.63], [-0.66, -2.42]]
const shifts = new WeakMap()
// 次の点が「z だけの式 + c」になるかどうか。c が画素ごとに違っても、z だけの部分を表にできる。
function isShifted(program) {
  if (!shifts.has(program)) {
    const run = evaluator(program, program.output), at = ([x, y], c) => { const into = lanes(1); run([x], [y], c, 1, into); return into.map(([value]) => value) }
    shifts.set(program, !program.converge && PLACES.every((z, k) => {
      const c = PLACES[(k + 1) % 4], p = at(z, [0, 0]), q = at(z, c), size = Math.hypot(p[0], p[1]) + 4
      return Math.hypot(q[0] - p[0] - c[0], q[1] - p[1] - c[1]) < 1e-12 * size
    }))
  }
  return shifts.get(program)
}
/** 覚えた写像で進められる式か。still は、c が画面全体で同じ値かどうか。 */
export function hasAtlas(program, still) {
  const all = [program, ...(program.converge ? [program.converge.residual] : [])]
  return !program.history && all.every((part) => part.ops.every(({ kind }) => KINDS.has(kind))) &&
    all.reduce((sum, { ops }) => sum + ops.length, 0) >= HEAVY && (still || all.every((part) => !readsParameter(part)) || isShifted(program))
}

export class FormulaAtlas {
  constructor(program, c, bailout) {
    // c を足すだけの式では、c を 0 とした写像を覚え、進めるたびに c を足す。
    this.shifted = readsParameter(program) && isShifted(program)
    this.c = this.shifted ? [0, 0] : c
    const { converge } = program, joined = !converge || program.bound
    // 残差は、次の点と一緒に求まる式と、別の演算列で求める式がある。
    const parts = (make) => [joined ? null : make(converge.residual, [0, 0, ...converge.residual.output]), make(program, [...program.output, ...(program.bound ?? [])])].filter(Boolean)
    this.narrow = parts(evaluator)
    this.makeWide = () => parts(wideEvaluator)
    this.wide = null
    this.residual = !!converge
    this.start = converge ? evaluator(converge.seed, converge.seed.output) : null
    this.tolerance = converge?.tolerance ?? 0
    this.bailout = converge ? THROWN ** 2 : bailout
    this.orbit = 0
    this.roots = new Array(ROOTS).fill(null)
    this.leaves = []
    // 表が変わった回数。
    this.changes = 0
    this.out = new Float64Array(5)
    this.values = lanes(SAMPLES)
  }
  // 実軸について対称な写像か。実軸上の点は、実軸から離れない。
  get mirrored() {
    const { out } = this, near = (a, b) => Math.abs(a - b) <= 1e-12 * (Math.abs(a) + 1)
    return (this.even ??= PLACES.every(([a, b]) => {
      this.sample(a, b)
      const [x, y, p, q, e] = out
      this.sample(a, -b)
      return near(x, out[0]) && near(y, -out[1]) && (!this.residual || (near(p, out[2]) && near(q, -out[3]) && e === out[4]))
    }))
  }
  // 値を調べる円の中心と、多項式の単位。対称な写像で実軸に接するマスは、中心を実軸に置き、実数の係数で表す。
  // 実軸の根へ近づく点の、実軸までの距離も桁を失わずに求められる。根がまれな遠方では、マスを増やさない方を選ぶ。
  place(node) {
    return Math.abs(node.y) === node.h / 2 && Math.abs(node.x) < 2 ** FAR_ROOT && this.mirrored ? { x: node.x, y: 0, h: 2 * node.h, real: true } : { x: node.x, y: node.y, h: node.h, real: false }
  }
  // 並んだ点の、次の点と残差。values の並びは evaluator と同じ。倍精度で表せない点だけを、指数を分けて求め直す。
  measure(xs, ys, count) {
    const { values, c } = this
    // 別の演算列で残差を求める式では、次の点を後から上書きする。残差の指数はどちらも 0 になる。
    for (const run of this.narrow) run(xs, ys, c, count, values)
    let ranged = true
    for (let i = 0; i < count; i++) if (!Number.isFinite(values[0][i] + values[1][i] + (this.residual ? values[2][i] + values[3][i] : 0))) {
      ranged = false
      for (const run of (this.wide ??= this.makeWide())) run(xs[i], ys[i], c, i, values)
    }
    return ranged
  }
  // 一点の値。次の点を out[0], out[1]、残差を out[2], out[3]、残差の 2 の指数を out[4] に置く。
  sample(a, b) {
    at[0] = a
    at[1] = b
    this.ranged = this.measure(at, at.subarray(1), 1)
    for (let k = 0; k < 5; k++) this.out[k] = this.values[k][0]
  }
  // 円周上の点 q（picks の番号）の値をまとめて求める。
  probe(picks) {
    picks.forEach((q, k) => {
      lx[k] = px[q]
      ly[k] = py[q]
    })
    this.measure(lx, ly, picks.length)
    const [a, b, p, q, e] = this.values
    picks.forEach((to, k) => {
      zr[to] = a[k]
      zi[to] = b[k]
      fr[to] = p[k]
      fi[to] = q[k]
      fe[to] = e[k]
    })
  }
  left() { return Math.hypot(this.out[2], this.out[3]) * 2 ** Math.min(1000, this.out[4]) }
  // 多項式で表せる円の内側で、残差が許容値まで下がらないこと。円周上の最小値と、偏角の回り方から 0 を含まないことを確かめる。
  clear(re, im, scale) {
    let least = Infinity
    for (let q = 0; q < SAMPLES; q++) least = Math.min(least, Math.hypot(re[q], im[q]))
    return least > 4 * this.tolerance * scale && winds(re, im)
  }
  circle(node, px, py) {
    for (let q = 0; q < SAMPLES; q++) {
      px[q] = node.x + 2 * RIM * node.h * cos[q]
      py[q] = node.y + 2 * RIM * node.h * sin[q]
    }
  }
  // 円周の一部の点だけで、多項式になりそうもないマスを見分ける。
  hopeless(node) {
    const count = SAMPLES / 4, far = Math.hypot(node.x, node.y)
    let thrown = 0
    this.probe(COARSE)
    for (const q of COARSE) {
      if (!(Math.max(Math.abs(zr[q]), Math.abs(zi[q])) < THROWN)) thrown++
    }
    if (thrown) return thrown < count
    let peak = 0, middle = 0
    for (let k = 0; k < count; k++) {
      let a = 0, b = 0
      for (let q = 0; q < SAMPLES; q += 4) {
        const t = (k * q) % SAMPLES, x = zr[q] - px[q], y = zi[q] - py[q]
        a += x * cos[t] + y * sin[t]
        b += y * cos[t] - x * sin[t]
      }
      const size = Math.hypot(a, b)
      peak = Math.max(peak, size)
      if (Math.abs(k - count / 2) < 2) middle = Math.max(middle, size)
    }
    if (!(middle > peak / 8 && middle > 2 ** -36 * far)) return false
    // 進む幅が滑らかでなくても、残差が滑らかなら商で表せる。
    let turning = 0
    if (this.residual) for (let q = 0; q < SAMPLES; q += 4) {
      const p = (q + 4) % SAMPLES
      turning = Math.max(turning, Math.abs(Math.atan2(fi[p] * fr[q] - fr[p] * fi[q], fr[p] * fr[q] + fi[p] * fi[q])), Math.abs(fe[p] - fe[q]) / 8)
    }
    return !this.residual || turning > 2.5
  }
  // 残差が激しく回って 0 を数えられない遠くのマスでは、残差の代わりに、進む幅 d の 0 を数える。
  // 残差の対数の傾きが d の逆数に比例する式では、残差の 0 は d の 0 と同じ場所にしかない。式ごとに一度だけ確かめる。
  rooted() {
    if (this.tied !== undefined) return this.tied
    const { out } = this, ratios = []
    for (const [x, y] of [[3.1, 2.3], [-1.7, 5.9], [6.3, -4.7], [11.9, 7.3], [-5.3, -9.1], [4.7, 13.1]]) {
      this.sample(x, y)
      const [zx, zy, p, q, e] = out, a = zx - x, b = zy - y, size = Math.hypot(a, b), step = Math.min(size, 1) / 2 ** 12, at = x + step
      if (!(size < 1e6 && size > 1e-9)) continue
      this.sample(at, y)
      const d = p * p + q * q, s = 2 ** (out[4] - e), u = (out[2] * p + out[3] * q) / d * s, v = (out[3] * p - out[2] * q) / d * s
      const g = Math.log(Math.hypot(u, v)) / (at - x), h = Math.atan2(v, u) / (at - x)
      ratios.push([g * a - h * b, g * b + h * a])
    }
    const [[u, v] = [0, 0]] = ratios, size = Math.hypot(u, v)
    return (this.tied = ratios.length > 3 && size > 0.1 && size < 10 && ratios.every(([a, b]) => Math.hypot(a - u, b - v) < 0.02 * size))
  }
  farClear() {
    for (let q = 0; q < SAMPLES; q++) if (!(Math.hypot(fr[q], fi[q]) * 2 ** Math.min(1000, fe[q]) > 16 * this.tolerance)) return false
    return winds(gr, gi) && this.rooted()
  }
  fill(node) {
    this.circle(this.place(node), px, py)
    if (this.hopeless(node)) return null
    crossed = false
    this.probe(BETWEEN)
    // 分岐の境目では、式の値がわずかに段になることがある。雑音と区別できないので、段を含むマスは作らない。
    if (!crossed) return this.fit(node)
    node.noise = node.restNoise = node.overNoise = 0
    const leaf = this.fit(node)
    return leaf && (leaf.thrown || this.agrees(node, leaf)) ? leaf : null
  }
  // マスの中に散らした点で、多項式の一歩が式の一歩と一致するか。
  agrees(node, leaf) {
    const { out } = this
    return INNER.every(([u, v]) => {
      const a = node.x + u * node.h, b = node.y + v * node.h
      this.sample(a, b)
      const [x, y] = out
      this.advance(leaf, a, b, out)
      return Math.hypot(out[0] - x, out[1] - y) <= 2 ** -40 * (Math.hypot(a, b) + (x - a) ** 2 + (y - b) ** 2)
    })
  }
  // 円周上の値からマスの写像を作る。
  fit(node) {
    const at = this.place(node), far = Math.hypot(at.x, at.y) + at.h
    let top = -Infinity, thrown = 0, lost = 0
    for (let q = 0; q < SAMPLES; q++) {
      if (!(Math.max(Math.abs(zr[q]), Math.abs(zi[q])) < THROWN)) thrown++
      if (!Number.isFinite(fr[q] + fi[q])) lost++
      // 進む幅を多項式にする。遠くの点でも、動きの小さい成分の桁を失わない。
      gr[q] = zr[q] - px[q]
      gi[q] = zi[q] - py[q]
      top = Math.max(top, fe[q])
    }
    const leaf = { ...at, one: null, over: null, rest: null, scale: 1, clear: true, thrown: false, visits: 0, many: undefined, span: 1 }
    if (thrown) {
      if (thrown < SAMPLES || !this.residual) return null
      leaf.thrown = true
      leaf.one = new Float64Array(2 * TERMS)
      leaf.one[0] = leaf.one[1] = 2 * THROWN
      leaf.many = null
      if (lost === SAMPLES) return leaf
    } else {
      spectrum(gr, gi)
      if (fits(Math.max(TAIL * Math.max(most, at.h), 2 ** -47 * far), node.noise)) leaf.one = listed(at.real)
      node.noise = ends
      if (!this.residual) return leaf.one && leaf
      if (leaf.one && this.farClear()) return leaf
    }
    if (lost) return null
    // 残差 f は、極を持つ反復でも滑らかなことが多い。大きさを 1 にそろえて多項式にする。
    let peak = 0
    for (let q = 0; q < SAMPLES; q++) {
      const s = 2 ** (fe[q] - top)
      fr[q] *= s
      fi[q] *= s
      peak = Math.max(peak, Math.hypot(fr[q], fi[q]))
    }
    if (!(peak > 0)) return null
    const unit = 2 ** -Math.round(Math.log2(peak))
    let steep = 0, wide = 0
    for (let q = 0; q < SAMPLES; q++) {
      fr[q] *= unit
      fi[q] *= unit
      // z − f/g が次の点になる g。ニュートン法なら f の傾きで、f と同じように滑らかになる。
      const a = -gr[q], b = -gi[q], d = a * a + b * b
      gr[q] = (fr[q] * a + fi[q] * b) / d
      gi[q] = (fi[q] * a - fr[q] * b) / d
      steep += gr[q] ** 2 + gi[q] ** 2
      wide += fr[q] ** 2 + fi[q] ** 2
    }
    steep = Math.sqrt(steep / SAMPLES)
    wide = Math.sqrt(wide / SAMPLES)
    leaf.scale = unit * 2 ** -Math.max(-1000, Math.min(1000, top))
    spectrum(fr, fi)
    const smooth = fits(Math.max(TAIL * far * steep, 2 ** -47 * size[0]), node.restNoise)
    // 極がなければ、多項式に直せなくても、円周上の値だけで 0 を含まないことを確かめられる。
    leaf.clear = ends <= 2 ** -20 && this.clear(fr, fi, leaf.scale)
    if (smooth) leaf.rest = listed(at.real)
    if (leaf.one && leaf.clear) return leaf
    node.restNoise = ends
    if (!smooth || leaf.thrown) return null
    if (!Number.isFinite(steep)) return leaf.one && leaf
    spectrum(gr, gi)
    const divided = fits(Math.max(TAIL * far * steep * steep / wide, 2 ** -47 * size[0]), node.overNoise)
    node.overNoise = ends
    if (divided) {
      leaf.over = listed(at.real)
      leaf.one = null
    }
    return divided || leaf.one ? leaf : null
  }
  // マスの中の点を一反復進める。収束を確かめるマスでは、残差の大きさを返す。
  advance(leaf, a, b, out) {
    const u = (a - leaf.x) / leaf.h, v = (b - leaf.y) / leaf.h
    let size = Infinity
    if (leaf.rest && !(leaf.one && leaf.clear)) {
      horner(leaf.rest, u, v, other)
      size = Math.hypot(other[0], other[1]) / leaf.scale
    }
    if (leaf.one) horner(leaf.one, u, v, out)
    else {
      const p = other[0], q = other[1]
      horner(leaf.over, u, v, other)
      const d = other[0] ** 2 + other[1] ** 2
      out[0] = -(p * other[0] + q * other[1]) / d
      out[1] = -(q * other[0] - p * other[1]) / d
    }
    out[0] += a
    out[1] += b
    return size
  }
  // マスの並びを、sampler で求めた値からまとめて作る。
  async fillFar(nodes, sampler, stopped) {
    if (!nodes.length) return true
    const points = new Float32Array(nodes.length * SAMPLES * 4)
    nodes.forEach((node, k) => {
      this.circle(this.place(node), px, py)
      for (let q = 0, at = 4 * k * SAMPLES; q < SAMPLES; q++, at += 4) points.set([px[q], px[q] - Math.fround(px[q]), py[q], py[q] - Math.fround(py[q])], at)
    })
    const values = await sampler(points)
    if (stopped()) return false
    nodes.forEach((node, k) => {
      this.circle(this.place(node), px, py)
      for (let q = 0, at = 8 * k * SAMPLES; q < SAMPLES; q++, at += 8) {
        zr[q] = values[at] + values[at + 1]
        zi[q] = values[at + 2] + values[at + 3]
        fr[q] = values[at + 4] + values[at + 5]
        fi[q] = values[at + 6] + values[at + 7]
        fe[q] = 0
      }
      node.leaf = this.fit(node)
      if (node.leaf) this.leaves.push(node.leaf)
      this.changes++
    })
    return true
  }
  // 多くの軌道を並べて追い、足りないマスを一巡ごとにまとめて作る。遠方に零点が細かく並ぶ式では、軌道ごとに違うマスを通る。
  async chase(starts, limit, sampler, stopped) {
    const { out } = this
    this.orbit = 0
    let running = starts.map(([[a, b]]) => ({ a, b, n: 0, lost: 0 }))
    for (let round = 0; round < ROUNDS && running.length && this.leaves.length < MAX_LEAVES; round++) {
      const wanted = new Set(), next = []
      for (const orbit of running) {
        for (; orbit.n < limit; orbit.n++) {
          const { a, b } = orbit, leaf = this.find(a, b, Math.max(Math.abs(a), Math.abs(b)) < 2 ** FAR_ROOT)
          if (leaf) {
            if (this.advance(leaf, a, b, out) <= this.tolerance) break
          } else {
            const node = this.hole(a, b)
            if (node) {
              wanted.add(node)
              next.push(orbit)
              break
            }
            if (++orbit.lost > PATIENCE) break
            this.sample(a, b)
            if (this.left() <= this.tolerance) break
          }
          orbit.a = out[0]
          orbit.b = out[1]
          if (!(out[0] ** 2 + out[1] ** 2 <= this.bailout)) break
        }
      }
      const nodes = [...wanted].slice(0, MAX_LEAVES - this.leaves.length)
      for (let k = 0; k < nodes.length; k += FAR_BATCH) if (!(await this.fillFar(nodes.slice(k, k + FAR_BATCH), sampler, stopped))) return false
      running = next
    }
    return true
  }
  // 点を含むマスのうち、まだ作っていない最も大きいもの。どの大きさでも作れないと分かっていれば null を返す。
  hole(a, b) {
    const reach = Math.max(Math.abs(a), Math.abs(b)), level = Math.max(ROOT, Math.floor(Math.log2(reach)))
    if (!(level <= LAST_ROOT)) return null
    let node = this.root(a, b, level)
    for (let depth = 0; node.leaf !== undefined; depth++) {
      if (node.leaf || depth >= DEPTH) return null
      const k = (a >= node.x ? 1 : 0) + (b >= node.y ? 2 : 0)
      node.kids ??= [null, null, null, null]
      node = node.kids[k] ??= this.child(node, k)
    }
    return node
  }
  root(a, b, level) {
    const w = 2 ** level, i = Math.max(-2, Math.min(1, Math.floor(a / w))), j = Math.max(-2, Math.min(1, Math.floor(b / w)))
    return (this.roots[16 * (level - ROOT) + 4 * (j + 2) + i + 2] ??= { x: (i + 0.5) * w, y: (j + 0.5) * w, h: w, leaf: undefined, kids: null })
  }
  // 原点から遠い場所のマスを、式ごとに一度だけまとめて用意する。遠くの写像は滑らかで、広いマスで足りる。
  // 遠くをゆっくり進む軌道は、上限の反復まで続くことが多く、少しでも式の計算が残ると全体を待たせる。
  // sampler は、点の並びを GPU で一反復進め、次の点と残差を返す。
  async spreadFar(sampler, stopped) {
    if (this.spread || !this.residual) return true
    let queue = []
    for (let level = FAR_ROOT; level <= LAST_ROOT; level++) for (let k = 0; k < 16; k++) {
      const i = (k & 3) - 2, j = (k >> 2) - 2, w = 2 ** level
      if ((i === -1 || i === 0) && (j === -1 || j === 0)) continue
      const node = (this.roots[16 * (level - ROOT) + k] ??= { x: (i + 0.5) * w, y: (j + 0.5) * w, h: w, leaf: undefined, kids: null })
      queue.push([node, w * FAR_LEAST])
    }
    for (; queue.length; ) {
      const now = queue.splice(0, FAR_BATCH)
      if (!(await this.fillFar(now.map(([node]) => node).filter((node) => node.leaf === undefined), sampler, stopped))) return false
      for (const [node, least] of now) if (!node.leaf && node.h > least) {
        node.kids ??= [null, null, null, null]
        for (let k = 0; k < 4; k++) queue.push([(node.kids[k] ??= this.child(node, k)), least])
      }
    }
    this.spread = true
    return true
  }
  child(node, k) {
    return { x: node.x + (k & 1 ? 0.25 : -0.25) * node.h, y: node.y + (k & 2 ? 0.25 : -0.25) * node.h, h: node.h / 2, leaf: undefined, kids: null, orbit: node.leaf === null ? 0 : undefined, noise: node.noise, restNoise: node.restNoise, overNoise: node.overNoise }
  }
  // 点を含むマス。grow なら、なければ分けながら作る。
  find(a, b, grow) {
    const reach = Math.max(Math.abs(a), Math.abs(b)), level = Math.max(ROOT, Math.floor(Math.log2(reach)))
    if (!(level <= LAST_ROOT)) return null
    const w = 2 ** level, i = Math.max(-2, Math.min(1, Math.floor(a / w))), j = Math.max(-2, Math.min(1, Math.floor(b / w)))
    let node = (this.roots[16 * (level - ROOT) + 4 * (j + 2) + i + 2] ??= grow ? { x: (i + 0.5) * w, y: (j + 0.5) * w, h: w, leaf: undefined, kids: null } : null)
    for (let depth = 0; node; depth++) {
      if (node.leaf) return node.leaf
      if (node.leaf === undefined) {
        if (!grow || this.leaves.length >= MAX_LEAVES) return null
        // 倍精度の範囲を越える遠くの点は評価が遅い。二つ目の軌道が通るまでは作らない。
        if (node.orbit === undefined) {
          this.sample(node.x, node.y)
          node.orbit = this.ranged ? 0 : this.orbit
        }
        if (this.orbit && node.orbit === this.orbit) return null
        node.leaf = this.fill(node)
        if (node.leaf) {
          this.leaves.push(node.leaf)
          this.changes++
          return node.leaf
        }
      }
      if (depth >= DEPTH) return null
      const right = a >= node.x, up = b >= node.y, k = (right ? 1 : 0) + (up ? 2 : 0)
      node.kids ??= [null, null, null, null]
      if (!node.kids[k] && !grow) return null
      node = node.kids[k] ??= this.child(node, k)
    }
    return null
  }
  // 一つの点を limit まで追い、通ったマスを数える。
  trace(a, b, limit, grow, [p, q] = this.c) {
    const out = this.out
    let lost = 0
    this.orbit++
    for (let n = 0; n < limit;) {
      const leaf = this.find(a, b, grow)
      let span = 1
      if (leaf) {
        leaf.visits++
        span = leaf.span
        if (leaf.many) {
          horner(leaf.many, (a - leaf.x) / leaf.h, (b - leaf.y) / leaf.h, out)
          out[0] += a
          out[1] += b
        } else if (this.advance(leaf, a, b, out) <= this.tolerance) return n
      } else {
        // マスにならない場所を回り続ける軌道は、追っても表が増えない。
        if (++lost > PATIENCE) return n
        this.sample(a, b)
        if (this.residual && this.left() <= this.tolerance) return n
      }
      a = out[0]
      b = out[1]
      if (this.shifted) {
        a += p
        b += q
      }
      n += span
      if (!(a * a + b * b <= this.bailout)) return n
    }
    return limit
  }
  // 途中で脱出も収束もしないことを確かめながら、2^k 反復をまとめた写像を作る。
  lengthen(leaf) {
    this.orbit = 0
    const { out } = this, limit = Math.sqrt(this.bailout), found = []
    this.circle(leaf, px, py)
    for (let n = 0; n < 2 ** SPANS[0] && leaf.clear; n++) {
      // 円周上の点が、収束しないと分かっているマスだけを通ることを確かめる。
      let fine = true
      for (let q = 0; q < SAMPLES && fine; q++) {
        // ここで新しいマスを作ると、円周上の点を置いた配列が上書きされる。足りなければ、マスが増えてからやり直す。
        const cell = this.find(px[q], py[q], false)
        if (!cell) {
          leaf.short = this.leaves.length
          return
        }
        fine = cell.clear && !cell.thrown
        if (!fine) break
        this.advance(cell, px[q], py[q], out)
        px[q] = out[0]
        py[q] = out[1]
        fine = Math.hypot(px[q], py[q]) < (this.residual ? THROWN : limit)
      }
      if (!fine) break
      const k = SPANS.indexOf(Math.log2(n + 1))
      if (k < 0) continue
      for (let q = 0; q < SAMPLES; q++) {
        gr[q] = px[q] - (leaf.x + 2 * RIM * leaf.h * cos[q])
        gi[q] = py[q] - (leaf.y + 2 * RIM * leaf.h * sin[q])
      }
      spectrum(gr, gi)
      if (!fits(4 * Math.max(TAIL * Math.max(most, leaf.h), 2 ** -47 * Math.hypot(leaf.x, leaf.y)), 0)) break
      found.push([n + 1, listed(leaf.real)])
    }
    const best = found.at(-1)
    leaf.many = best?.[1] ?? null
    leaf.span = best?.[0] ?? 1
    this.changes++
  }
  // 始点の一覧を、最初の一反復だけ別の式を使う収束式では、その式を通した点に直す。
  begin(starts) {
    return this.start ? starts.map(([[a, b], c]) => {
      this.start([a], [b], c, 1, this.values)
      return [[this.values[0][0], this.values[1][0]], c]
    }) : starts
  }
  // 画面に散らした点の軌道を追い、通ったマスをそろえる。
  survey(starts, limit, together, stopped) {
    let total = 0
    for (const leaf of this.leaves) leaf.visits = 0
    for (const [[a, b], c] of starts) {
      if (stopped()) return false
      total += this.trace(a, b, limit, true, c)
    }
    // 追った軌道の平均の長さ。
    this.length = total / starts.length
    if (together && !this.shifted) for (const leaf of [...this.leaves]) if (leaf.many === undefined && leaf.visits >= WORTH && leaf.short !== this.leaves.length) {
      if (stopped()) return false
      this.lengthen(leaf)
    }
    return true
  }
  // 表に並べる。位置は、この表の先頭からの行数で書く。together は、まとめた写像を使うかどうか。
  // 画角を動かすたびに呼ばれるので、マスが増えていなければ前の結果を使う。
  // watched は、収束しないと分かっているマスでも、残差を求められるようにするかどうか。
  rows(together, watched) {
    const last = this.packed
    if (last?.changes === this.changes && last.together === together && last.watched === watched) return last.values
    const capacity = ROOTS / 4
    const nodes = [], order = new Map()
    const walk = (node) => {
      if (!node || node.leaf) return
      if (!node.kids) return
      order.set(node, nodes.length)
      nodes.push(node)
      node.kids.forEach(walk)
    }
    this.roots.forEach(walk)
    const leafAt = new Map(), start = capacity + nodes.length
    this.leaves.forEach((leaf, k) => leafAt.set(leaf, start + k * ATLAS_ROWS))
    const at = (node) => (!node ? 0 : node.leaf ? leafAt.get(node.leaf) : node.kids ? -(capacity + order.get(node)) : 0)
    const values = new Float32Array(4 * (capacity + nodes.length + this.leaves.length * ATLAS_ROWS))
    this.roots.forEach((node, k) => { values[k] = at(node) })
    nodes.forEach((node, k) => values.set(node.kids.map(at), 4 * (capacity + k)))
    this.leaves.forEach((leaf, k) => {
      const to = 4 * (start + k * ATLAS_ROWS), many = together && leaf.many, divided = !many && !leaf.one
      const bare = many || (leaf.clear && !(watched && leaf.rest))
      values.set([leaf.x, leaf.y, 1 / leaf.h, (many ? leaf.span : 1) * (bare ? 1 : -1), divided ? 1 : 0, 1 / leaf.scale], to)
      const write = (list, to) => {
        for (let n = 0; n < 2 * TERMS; n++) {
          const high = Math.fround(list[n])
          values[to++] = high
          if (n < 2 * PAIRED) values[to++] = list[n] - high
        }
      }
      write(many || leaf.one || leaf.rest, to + 8)
      const second = divided ? leaf.over : bare ? null : leaf.rest
      if (second) write(second, to + 8 + 4 * POLY_ROWS)
    })
    this.packed = { changes: this.changes, together, watched, values }
    return values
  }
}

// 式ごとの表。画角が変わっても使い回す。
const kept = new Map(), KEPT = 4

/** 画面の画素が通るマスの表を返す。starts は散らした画素の始点。 */
export function prepareAtlas(program, key, c, starts, { limit, bailout, together, stopped }) {
  const name = JSON.stringify([key, readsParameter(program) && !isShifted(program) ? c : null, program.converge ? 0 : bailout])
  let atlas = kept.get(name)
  kept.delete(name)
  atlas ??= new FormulaAtlas(program, c, bailout)
  kept.set(name, atlas)
  if (!atlas.survey(atlas.begin(starts), limit, together, stopped)) return null
  if (kept.size > KEPT) kept.delete(kept.keys().next().value)
  return atlas
}

/** 表を読む WGSL。base は表の先頭の行を表す式。 */
export const atlasShader = (base) => `
fn atlasLeaf(z:vec2f)->u32{
  let reach=max(abs(z.x),abs(z.y));
  if(!(reach<${(2 ** (LAST_ROOT + 1)).toExponential()})){return 0u;}
  let level=max(${ROOT}i,i32((bitcast<u32>(reach)>>23u)&255u)-127);
  let scaled=z*pPower(-level);
  let cell=floor(scaled);
  let root=vec2u(vec2i(cell)+2);
  let slot=16u*u32(level-${ROOT})+4u*root.y+root.x;
  var next=table[${base}+(slot>>2u)][slot&3u];
  var p=scaled-cell;
  for(var k=0u;k<${DEPTH + 1}u && next<0.0;k++){
    p*=2.0;
    let half=select(vec2f(0.0),vec2f(1.0),p>=vec2f(1.0));
    p-=half;
    next=table[${base}+u32(-next)][u32(half.x+2.0*half.y)];
  }
  return select(0u,${base}+u32(next),next>0.0);
}
// 残差を調べるマスでは、残差も求めて atlasLeft に残す。
var<private> atlasLeft:vec2f;
fn atlasPoly(at:u32,u:vec2f,v:vec2f)->vec4f{
  let flat=vec2f(u.x,v.x);
  let turned=vec2f(-v.x,u.x);
  var s=vec2f(0.0);
  for(var k=${POLY_ROWS}u;k>${PAIRED}u;k--){
    let pair=table[at+k-1u];
    s=pair.zw+s.x*flat+s.y*turned;
    s=pair.xy+s.x*flat+s.y*turned;
  }
  var a=vec2f(s.x,0.0);
  var b=vec2f(s.y,0.0);
  for(var k=${PAIRED}u;k>0u;k--){
    let row=table[at+k-1u];
    let next=pAdd(pSub(pMul(a,u),pMul(b,v)),row.xy);
    b=pAdd(pAdd(pMul(a,v),pMul(b,u)),row.zw);
    a=next;
  }
  return vec4f(a,b);
}
fn atlasStep(leaf:u32,z:vec4f)->vec4f{
  let head=table[leaf];
  let u=pSum(kept(z.x-head.x)*head.z,z.y*head.z);
  let v=pSum(kept(z.z-head.y)*head.z,z.w*head.z);
  let more=table[leaf+1u];
  // 多項式は、進む幅を表す。
  let first=atlasPoly(leaf+2u,u,v);
  if(more.x==0.0){
    if(head.w<0.0){atlasLeft=atlasPoly(leaf+${2 + POLY_ROWS}u,u,v).xz*more.y;}
    return vec4f(pAdd(z.xy,first.xy),pAdd(z.zw,first.zw));
  }
  // 極を持つ反復は、z−f/g の形で進める。
  let g=atlasPoly(leaf+${2 + POLY_ROWS}u,u,v);
  atlasLeft=first.xz*more.y;
  let d=pAdd(pMul(g.xy,g.xy),pMul(g.zw,g.zw));
  let p=pDiv(pAdd(pMul(first.xy,g.xy),pMul(first.zw,g.zw)),d);
  let q=pDiv(pSub(pMul(first.zw,g.xy),pMul(first.xy,g.zw)),d);
  return vec4f(pSub(z.xy,p),pSub(z.zw,q));
}`
