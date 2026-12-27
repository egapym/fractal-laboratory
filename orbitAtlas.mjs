// 一画素の長い軌道を、通った場所ごとに覚えた「2^k 区間先の写像」でまとめて進める。
// 平面をマスに分け、何度も通るマスの上で写像を多項式に直す。二つ続けた写像から倍の長さの写像を作るので、
// 周期を探さなくても、ほぼ閉じた曲線の上を回る軌道や、狭い隙間を抜ける軌道の手順が桁違いに減る。
// 写像を作る手間が大きいので、直接進めると秒単位になる軌道だけに使う。
// 使うのは式の値だけで、多項式に直せるかどうかは円周上の値から確かめる。どの式でも同じ手順になる。
import { ESCAPED, ORBIT } from './orbitWasm.mjs'

// 円周上の標本の数と、多項式の次数。高い次数の係数が丸めと同じ大きさまで小さくなる円板だけを使う。
const SAMPLES = 32, DEGREE = 15, WIDTH = 2 * (DEGREE + 1)
const TOLERANCE = 4e-15
// 円板の半径とマスの幅の比。マスの角（0.707）を含む。
const COVER = 1 / 1.3
// この回数だけ通ったマスで写像を作る。作る手間が、覚えずに進む手間とほぼ等しくなる回数にする。
const WORTH = 32
const MAX_DEPTH = 30, MAX_LEVEL = 60
const TABLE = 2 ** 18, FILL = 0.7 * TABLE
const SPLIT = -1e6, CLOSED = -2e6
// 倍精度の丸めが積もり、これより長い軌道の位置には意味がない。
const LONGEST = 2 ** 46

const cos = Float64Array.from({ length: SAMPLES }, (_, i) => Math.cos(2 * Math.PI * i / SAMPLES))
const sin = Float64Array.from({ length: SAMPLES }, (_, i) => Math.sin(2 * Math.PI * i / SAMPLES))
const REVERSED = Uint8Array.from({ length: SAMPLES }, (_, i) => [1, 2, 4, 8, 16].reduce((r, bit) => (r << 1) | (i & bit ? 1 : 0), 0))
const POWER = Float64Array.from({ length: MAX_DEPTH + 2 }, (_, g) => 2 ** g)

// 円周上の値を、中心からの冪の係数に直す。
function spectrum(re, im) {
  for (let i = 0; i < SAMPLES; i++) {
    const j = REVERSED[i]
    if (j <= i) continue
    const x = re[i], y = im[i]
    re[i] = re[j]
    im[i] = im[j]
    re[j] = x
    im[j] = y
  }
  for (let half = 1; half < SAMPLES; half *= 2) {
    const turn = SAMPLES / 2 / half
    for (let k = 0; k < half; k++) {
      const c = cos[k * turn], s = -sin[k * turn]
      for (let i = k; i < SAMPLES; i += 2 * half) {
        const j = i + half, x = re[j] * c - im[j] * s, y = re[j] * s + im[j] * c
        re[j] = re[i] - x
        im[j] = im[i] - y
        re[i] += x
        im[i] += y
      }
    }
  }
}

// 写像は軌道の長さによらず一秒ほどで揃う。先の長さは分からないので、直接進める時間が同じほどになってから切り替える。
export const worthwhile = ({ weight }) => 2 ** Math.round(29 - Math.log2(weight))

// kernel は compileOrbit の結果。
export function makeAtlas(kernel) {
  const { words, run } = kernel, mask = TABLE - 1, heavy = kernel.weight
  // 最も短い写像の反復数。写像を一回当てる時間に見合う長さにする。折り返しや共役の向きが元へ戻りやすいよう、2 の冪にする。
  const block = 2 ** Math.max(2, Math.min(6, Math.round(6 - Math.log2(heavy))))
  const columns = new Int32Array(TABLE), rows = new Int32Array(TABLE), kinds = new Int32Array(TABLE), stamps = new Int32Array(TABLE), states = new Int32Array(TABLE)
  let maps = new Float64Array(2 ** 10 * WIDTH), mirrored = new Uint8Array(2 ** 10)
  const values = Array.from({ length: MAX_LEVEL + 1 }, () => [new Float64Array(SAMPLES), new Float64Array(SAMPLES)])
  // 各段で最初に試すマスの細かさ。続けて失敗した場所から学ぶ。
  const coarsest = new Int32Array(MAX_LEVEL + 1)
  let round = 0, used = 0, count = 0, re = 0, im = 0, bailout = 0, x = 0, y = 0, left = 0, depth = 0, column = 0, row = 0, cost = 0, most = 0, wins = 0, losses = 0

  const stuck = () => !wins && losses > 512

  function step(px, py, steps) {
    words[ORBIT.X] = px
    words[ORBIT.Y] = py
    words[ORBIT.CLOSEST] = 0
    const done = run(steps)
    x = words[ORBIT.X]
    y = words[ORBIT.Y]
    cost += heavy * done + 16
    if (words[ORBIT.STATE] !== ESCAPED) return true
    left = done
    return false
  }

  // いまの点を含むマス。前に細かく分けた場所では、分けた後のマスを返す。
  function find(level, px, py) {
    for (let g = coarsest[level]; g <= MAX_DEPTH; g++) {
      const i = Math.floor(px * POWER[g]), j = Math.floor(py * POWER[g]), kind = level * 64 + g
      let h = Math.imul(i, 0x9e3779b1) ^ Math.imul(j, 0x85ebca6b) ^ Math.imul(kind, 0xc2b2ae35)
      h = (h ^ (h >>> 15)) & mask
      while (stamps[h] === round && !(columns[h] === i && rows[h] === j && kinds[h] === kind)) h = (h + 1) & mask
      if (stamps[h] !== round) {
        stamps[h] = round
        columns[h] = i
        rows[h] = j
        kinds[h] = kind
        states[h] = 0
        used++
      }
      if (states[h] === SPLIT) continue
      depth = g
      column = i
      row = j
      return h
    }
    return -1
  }

  function apply(id, g, i, j, px, py) {
    const scale = POWER[g] / COVER, u = (px - (i + 0.5) / POWER[g]) * scale, v = (mirrored[id] ? (j + 0.5) / POWER[g] - py : py - (j + 0.5) / POWER[g]) * scale
    const at = id * WIDTH
    let p = maps[at + WIDTH - 2], q = maps[at + WIDTH - 1]
    for (let k = at + WIDTH - 4; k >= at; k -= 2) {
      const t = p * u - q * v + maps[k]
      q = p * v + q * u + maps[k + 1]
      p = t
    }
    x = p
    y = q
    cost += 20
  }

  // 円周上の点を進めるときに使う。途中のマスも、通った回数に応じて写像にする。
  function advance(level, px, py) {
    if (level < 0) return step(px, py, block)
    const h = find(level, px, py)
    if (h >= 0) {
      const state = states[h]
      if (state > 0) {
        apply(state, depth, column, row, px, py)
        return true
      }
      if (state > SPLIT) {
        const g = depth, i = column, j = row
        states[h] = state - 1
        if (1 - state >= WORTH && build(level, h, g, i, j)) {
          apply(states[h], g, i, j, px, py)
          return true
        }
      }
    }
    if (!level) return step(px, py, block)
    return advance(level - 1, px, py) && advance(level - 1, x, y)
  }

  function build(level, h, g, i, j) {
    if (used > FILL || cost > most) return false
    const [us, vs] = values[level], radius = COVER / POWER[g], px = (i + 0.5) / POWER[g], py = (j + 0.5) / POWER[g]
    let fine = true, size = 1
    for (let k = 0; k < SAMPLES && fine; k++) {
      const a = px + radius * cos[k], b = py + radius * sin[k]
      fine = level ? advance(level - 1, a, b) && advance(level - 1, x, y) : step(a, b, block)
      us[k] = x
      vs[k] = y
      size = Math.max(size, Math.abs(x), Math.abs(y))
    }
    if (fine) {
      spectrum(us, vs)
      cost += 300
      // 負の冪は、共役を含む写像か、円板の中の折り目や極を表す。写像全体が共役なら、向きを逆にして使う。
      const limit = TOLERANCE * size * SAMPLES, large = (k) => Math.abs(us[k]) > limit || Math.abs(vs[k]) > limit
      const flip = large(SAMPLES - 1), at = flip ? (k) => (SAMPLES - k) % SAMPLES : (k) => k
      fine = ![DEGREE - 1, DEGREE, DEGREE + 1, DEGREE + 2, SAMPLES - 2, SAMPLES - 1].some((k) => large(at(k)))
      if (fine) {
        const id = ++count
        if ((id + 1) * WIDTH > maps.length) {
          const wider = new Float64Array(2 * maps.length), flags = new Uint8Array(2 * mirrored.length)
          wider.set(maps)
          flags.set(mirrored)
          maps = wider
          mirrored = flags
        }
        for (let k = 0; k <= DEGREE; k++) {
          maps[id * WIDTH + 2 * k] = us[at(k)] / SAMPLES
          maps[id * WIDTH + 2 * k + 1] = vs[at(k)] / SAMPLES
        }
        mirrored[id] = flip ? 1 : 0
        states[h] = id
        wins++
        return true
      }
    }
    losses++
    states[h] = g < MAX_DEPTH ? SPLIT : CLOSED
    return false
  }

  // 点 (px, py) から最大 limit 反復進める。budget は手間の上限で、四則だけの式の一反復を 1 とする。
  // 戻り値の escaped は脱出したかどうか、steps は進んだ反復数。同じパラメーターで続けて呼べば、覚えた写像を使い続ける。
  // stuck は、写像を多項式に直せない式で、直接進めるしかないことを表す。
  function travel(px, py, parameter, area, limit, budget) {
    if (re !== parameter[0] || im !== parameter[1] || bailout !== area || !round || used > FILL) {
      ;[re, im] = parameter
      bailout = area
      round++
      used = count = wins = losses = 0
      coarsest.fill(1)
    }
    words.fill(0)
    words[ORBIT.RE] = re
    words[ORBIT.IM] = im
    words[ORBIT.BAILOUT] = bailout
    words[ORBIT.MARK_X] = 1e10
    cost = 0
    most = budget
    let steps = 0, level = -1, position = [px, py]
    const reach = Math.min(limit, LONGEST)
    while (cost < budget && used <= FILL && steps < reach) {
      const length = block * 2 ** Math.max(0, level)
      if (steps + length > reach) {
        if (level > 0) {
          level--
          continue
        }
        if (!step(position[0], position[1], reach - steps)) return { escaped: true, steps: steps + left, x, y }
        position = [x, y]
        steps = reach
        break
      }
      if (level < 0) {
        if (!step(position[0], position[1], block)) return { escaped: true, steps: steps + left, x, y }
        position = [x, y]
        steps += block
        level = 0
        // 正則でも反正則でもない式は、どのマスも多項式にならない。
        if (stuck()) break
        continue
      }
      const h = find(level, position[0], position[1]), g = depth, i = column, j = row, state = h < 0 ? CLOSED : states[h]
      if (state > 0) {
        apply(state, g, i, j, position[0], position[1])
        position = [x, y]
        steps += length
        if (level < MAX_LEVEL) level++
        continue
      }
      if (state > SPLIT) {
        states[h] = state - 1
        if (1 - state >= WORTH && build(level, h, g, i, j)) continue
      }
      level--
    }
    return { escaped: false, steps, x: position[0], y: position[1], stuck: stuck() }
  }
  return travel
}
