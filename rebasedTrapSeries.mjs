// 飛ばした区間の Orbit Trap と TIA を、区間の先頭での差分の二次式として集計する。
// 値と一次・二次の係数に加え、省いた項が許容誤差に収まる差分の範囲を、写像の三次式と同じ区間ごとに求める。
import { TRAP_MODE } from './orbitTrap.mjs'

// 一反復あたりの値に許す誤差。f32 で求める距離の丸めに合わせる。
const TOLERANCE = 2 ** -22
const STEP = 2 ** -17
// 値と判定の範囲を調べる最小の半径。深い画角では差分がはるかに小さいので、倍精度で見分けられる幅まで調べる。
// 形の大きさと閾値が等しいリングや三角形の中心では、ごく狭い範囲だけで値や判定が変わる。
const NARROW = 2 ** -58
const DIRECTIONS = Array.from({ length: 8 }, (_, i) => [Math.cos(i * Math.PI / 4 + 0.3), Math.sin(i * Math.PI / 4 + 0.3)])

// 円の外側をかすめる折れ目は 8 方向の標本に掛からないので、確かめた半径より内側だけを使う。
const SHRINK = 0.7

// 値、一次 2、二次 3、二次式の範囲、差分に対する変化率の上限、判定が変わらない範囲、個数か順番、δc による変化、最後の値。
const V = 0, G = 1, H = 3, RANGE = 6, SLOPE = 7, FIRM = 8, COUNT = 9, DRIFT = 10, LAST = 11
export const SERIES_VALUES = 12
export const SERIES_STRIDE = 2

// measure は点での値を返す。集計の対象にならない点では null を返す。
export function makeSeries(mode, measure) {
  const sums = mode === TRAP_MODE.TIA || mode === TRAP_MODE.DISTANCE_AVERAGE
  const free = mode === TRAP_MODE.CAPTURE_STEP
  // 点 (x,y) のまわりの展開。範囲は、実際に円周上で比べて確かめる。
  function expand(x, y, out) {
    out.fill(0)
    out[RANGE] = out[FIRM] = Infinity
    if (free) return
    const value = measure(x, y), h = STEP
    let radius = 2 ** -5
    if (value === null) {
      while (radius > NARROW && DIRECTIONS.some(([u, v]) => measure(x + radius * u, y + radius * v) !== null)) radius /= 2
      out[FIRM] = radius > NARROW ? SHRINK * radius : 0
      return
    }
    const at = (u, v) => measure(x + u * h, y + v * h) ?? NaN
    const e = at(1, 0), w = at(-1, 0), n = at(0, 1), s = at(0, -1)
    const gx = (e - w) / (2 * h), gy = (n - s) / (2 * h)
    const xx = (e + w - 2 * value) / (2 * h * h), yy = (n + s - 2 * value) / (2 * h * h)
    const xy = (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (4 * h * h)
    if (!Number.isFinite(gx + gy + xx + xy + yy)) {
      out[RANGE] = out[FIRM] = 0
      return
    }
    let firm = 0
    for (; radius > NARROW; radius /= 2) {
      let worst = 0, same = true
      for (const [u, v] of DIRECTIONS) {
        const p = radius * u, q = radius * v, there = measure(x + p, y + q)
        if (there === null) {
          same = false
          break
        }
        worst = Math.max(worst, Math.abs(there - (value + gx * p + gy * q + xx * p * p + xy * p * q + yy * q * q)))
      }
      if (same && !firm) firm = SHRINK * radius
      if (same && worst <= TOLERANCE) break
    }
    out[V] = out[LAST] = value
    out[COUNT] = 1
    out[FIRM] = firm
    if (radius > NARROW) {
      out[G] = gx
      out[G + 1] = gy
      out[H] = xx
      out[H + 1] = xy
      out[H + 2] = yy
      out[RANGE] = SHRINK * radius
    } else out[RANGE] = 0
    // 折れ目の近くでも、変化率は両側の大きい方で押さえる。
    out[SLOPE] = 1.25 * Math.max(Math.abs(e - value), Math.abs(w - value), Math.abs(n - value), Math.abs(s - value)) / h * Math.SQRT2
  }

  // 写像 s(A d + Q(d,d)) を通した先の集計を、写像に入る前の差分で書き直す。
  function pull(from, at, map, out) {
    const { m, x, cubic, first, scale: s, inner, spent, steep } = map
    const [a, b, c, d] = [m[x], m[x + 1], m[x + 2], m[x + 3]], gx = s * from[at + G], gy = s * from[at + G + 1]
    const xx = s * s * from[at + H], xy = s * s * from[at + H + 1], yy = s * s * from[at + H + 2]
    out[V] = from[at + V]
    out[G] = gx * a + gy * c
    out[G + 1] = gx * b + gy * d
    out[H] = gx * cubic[first] + gy * cubic[first + 1] + xx * a * a + xy * a * c + yy * c * c
    out[H + 1] = gx * cubic[first + 2] + gy * cubic[first + 3] + 2 * xx * a * b + xy * (a * d + b * c) + 2 * yy * c * d
    out[H + 2] = gx * cubic[first + 4] + gy * cubic[first + 5] + xx * b * b + xy * b * d + yy * d * d
    const line = Math.hypot(gx, gy) * map.t, bend = Math.hypot(xx, xy, yy), size = TOLERANCE * Math.max(1, sums ? from[at + COUNT] : 1)
    // 省いた三次以上の項を、差分を r 以下に限ったときの大きさで押さえる。
    const within = (r) => {
      const third = line + bend * (2 * map.a * map.q + r * (map.q * map.q + 2 * map.a * map.t + r * map.t * (2 * map.q + r * map.t)))
      return Math.min(r, third > 0 ? Math.cbrt(size / third) : Infinity)
    }
    const allowed = (range) => (range === Infinity ? Infinity : Math.max(0, (range - spent) / inner))
    const most = Math.min(map.top, allowed(from[at + RANGE])), least = within(most)
    out[RANGE] = Math.max(least, within(Math.min(most, 4 * least)))
    out[FIRM] = allowed(from[at + FIRM])
    out[SLOPE] = from[at + SLOPE] * steep
    out[COUNT] = from[at + COUNT]
    out[DRIFT] = from[at + DRIFT] + from[at + SLOPE] * spent
    out[LAST] = from[at + LAST]
  }

  const copy = (from, out, at) => {
    for (let k = 0; k < SERIES_VALUES; k++) out[at + k] = from[k]
  }
  // 前半 s[from…] と、前半の入力で書き直した後半 b を合わせる。
  const a = new Float64Array(SERIES_VALUES)
  function combine(s, from, b, out, at, half) {
    for (let k = 0; k < SERIES_VALUES; k++) a[k] = s[from + k]
    if (free) return copy(a, out, at)
    if (sums) {
      for (let k = 0; k < SERIES_VALUES; k++) out[at + k] = a[k] + b[k]
      out[at + RANGE] = Math.min(a[RANGE], b[RANGE])
      out[at + LAST] = b[LAST]
    } else {
      const first = mode === TRAP_MODE.CAPTURE_FIRST
      const later = !a[COUNT] || (!first && !!b[COUNT] && (mode === TRAP_MODE.DISTANCE_CLOSEST ? b[V] < a[V] : b[V] > a[V]))
      const best = later ? b : a
      copy(best, out, at)
      // 選ばれる点が画素によって入れ替わらない幅に抑える。先着順では順番だけで決まる。
      if (first) {
        if (later && b[COUNT]) out[at + COUNT] = b[COUNT] + half
      } else if (a[COUNT] && b[COUNT])
        out[at + RANGE] = Math.min(best[RANGE], (Math.abs(a[V] - b[V]) + TOLERANCE) / (a[SLOPE] + b[SLOPE] + 1e-300))
      out[at + SLOPE] = Math.max(a[SLOPE], b[SLOPE])
      out[at + DRIFT] = Math.max(a[DRIFT], b[DRIFT])
    }
    out[at + FIRM] = Math.min(a[FIRM], b[FIRM])
  }

  // 二次式と判定のどちらも使える差分の上限。
  const range = (s, at) => {
    const own = sums || s[at + COUNT] ? s[at + RANGE] : Infinity
    return s[at + DRIFT] <= TOLERANCE * Math.max(1, sums ? s[at + COUNT] : 1) ? Math.min(own, s[at + FIRM]) : 0
  }
  const write = (s, at, table, o, unit) => {
    const scale = 2 ** unit
    table[o] = s[at + V]
    table[o + 1] = s[at + G] * scale
    table[o + 2] = s[at + G + 1] * scale
    table[o + 3] = s[at + COUNT]
    table[o + 4] = s[at + H] * scale * scale
    table[o + 5] = s[at + H + 1] * scale * scale
    table[o + 6] = s[at + H + 2] * scale * scale
    table[o + 7] = s[at + LAST]
  }
  return { expand, pull, combine, range, write }
}

// 飛ばした区間の集計を足す。D は区間の先頭での差分を、区間の単位で表した値。
export const seriesShader = (mode) => `
fn visitSeries(at:u32,D:vec2f,n:u32,count:u32){
  let line=table[at];let bend=table[at+1u];
  let value=line.x+(dot(line.yz,D)+dot(bend.xyz,vec3f(D.x*D.x,D.x*D.y,D.y*D.y)));
  ${{
    [TRAP_MODE.TIA]: 'tia.x+=value;tia.y=bend.w;tia.z+=f32(count);',
    [TRAP_MODE.DISTANCE_CLOSEST]: 'trap.x=min(trap.x,max(value,0.0));',
    [TRAP_MODE.DISTANCE_FARTHEST]: 'if(line.w>0.0){trap.x=max(trap.x,value);}',
    [TRAP_MODE.DISTANCE_AVERAGE]: 'trap.x+=value;trap.y+=line.w;',
    [TRAP_MODE.CAPTURE_FIRST]: 'if(trap.x==0.0 && line.w>0.0){trap.x=f32(n)+line.w+clamp(value,0.0,0.9999);}',
  }[mode] ?? ''}
}`
