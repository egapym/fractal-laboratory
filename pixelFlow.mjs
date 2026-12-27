// 長い反復の画素を、決められる計算へ切れ目なく流す。
// 画面全体を単精度の摂動（coarse）で始め、決められなかった画素はすぐに組の精度（fine）の列へ、そこでも短い上限までに
// 決まらない画素はすぐに Worker へ送る。段の終わりを待たないので、GPU が段 1 と段 2 を終える前から Worker も働く。
// どの段も画素を正しい初期座標から計算し直す。精度の違う計算の間で、途中の状態は引き継がない。
// 上限を越えた画素を GPU で続けることもしない。軌道が長いほど丸めの誤差が伸び、組の精度では Worker の倍精度より内外を誤りやすい。
import { APART_RUN, dispatchPool, POOL_BYTES, POOL_LANES, tiledGroups, TURN_BUDGET, TURN_LIMIT } from './rebasedPerturbationGpu.mjs'

// 途中の結果を読む描画で、まだ始めていない画素（0）と区別するために、決められなかった画素へ書く値。
// 反復数の欄が 0 になるので、決まった画素の値とは重ならない。
export const FAILED = 2 ** 24
// 手順の上限に着いた画素へ書く値。
const UNFINISHED = 1
// 一回の投入で各レーンが回る回数と、目標の時間（ms）。
export const FIRST_TURNS = 2 ** 11, MAX_TURNS = 2 ** 20, TURN_TIME = 250

// 画素の列を一つのカーネルで進める。動いている間も列の後ろへ画素を足せて、終わった画素は投入のたびに取り出せる。
// buffers は pipeline・group・settings・output・retry・pool。size は列の長さの上限。
function openLine(device, allocate, buffers, size) {
  const { pipeline, group, settings, output, retry, pool } = buffers, readable = GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
  const reports = [0, 1].map(() => allocate(POOL_BYTES, readable)), reads = [0, 1].map(() => allocate(4 * size, readable))
  const settled = new Uint8Array(size)
  let low = 0, turn = 0, epoch = 0, order = 0
  return {
    count: 0, goal: 0, started: 0, parked: 0, waiting: 0, turns: FIRST_TURNS, open: false,
    // 列を空にして始め直す。goal は、画素の番号が終わるまでに数える数。
    begin(count, goal = count) {
      settled.fill(0)
      low = turn = 0
      epoch++
      Object.assign(this, { count, goal, waiting: count, started: 0, parked: 0, turns: FIRST_TURNS, open: count > 0 })
    },
    add(entries) {
      device.queue.writeBuffer(retry, 4 * this.count, entries)
      this.count = this.goal += entries.length
      this.waiting += entries.length
      this.open = true
    },
    submit() {
      const side = turn & 1, spare = order++ & 1, report = reports[spare], read = reads[spare], from = low, count = this.count, used = this.turns, at = epoch
      const encoder = device.createCommandEncoder(), bytes = 4 * (count - from)
      device.queue.writeBuffer(settings, 0, new Float32Array([count]))
      device.queue.writeBuffer(settings, TURN_BUDGET * 4, new Float32Array([used]))
      if (!turn) encoder.clearBuffer(output, 0, 4 * size)
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      dispatchPool(device, pass, pool, this.started < this.goal ? Infinity : this.parked, turn++)
      pass.end()
      encoder.copyBufferToBuffer(pool, 0, report, 0, POOL_BYTES)
      if (bytes) encoder.copyBufferToBuffer(output, 4 * from, read, 0, bytes)
      device.queue.submit([encoder.finish()])
      const arrived = Promise.all([report.mapAsync(GPUMapMode.READ), bytes && read.mapAsync(GPUMapMode.READ, 0, bytes)]).then(() => {
        const [started, ...parked] = new Uint32Array(report.getMappedRange()), result = bytes ? new Uint32Array(read.getMappedRange(0, bytes)).slice() : []
        report.unmap()
        if (bytes) read.unmap()
        return { line: this, epoch: at, from, count, used, started, parked: parked[1 - side], result }
      })
      // 途中でやめたときに残る待ちは、バッファの破棄で失敗する。
      arrived.catch(() => {})
      return arrived
    },
    // 届いた結果のうち、新しく終わった画素を each(列の中の位置, 値) に渡す。
    collect(state, time, each) {
      if (state.epoch !== epoch) return
      this.started = state.started
      this.parked = state.parked
      // 一回の投入がおよそ決まった時間で終わるように、回数を合わせる。画素を使い切って早く終わった投入からは伸ばさない。
      // 伸ばしたままにすると、次に来た少数の長い画素が GPU を長く占有する。
      const ratio = Math.min(state.parked ? 4 : 1, Math.max(0.25, TURN_TIME / Math.max(1, time)))
      this.turns = Math.round(Math.min(MAX_TURNS, Math.max(FIRST_TURNS / 16, state.used * ratio)))
      const ended = state.count === this.count && state.started >= this.goal && !state.parked
      const { from, result } = state
      for (let i = 0; i < result.length; i++) {
        const value = result[i], at = from + i
        if (settled[at] || (!value && !ended)) continue
        settled[at] = 1
        this.waiting--
        each(at, value || FAILED)
      }
      while (low < this.count && settled[low]) low++
      if (ended) this.open = false
    },
  }
}

// coarse と fine は openLine に渡す buffers。size は段 2 の列の長さ、limit は段 2 が一つの標本に使う手順の上限。
// 上限に着いた画素は onOpen に、どちらの段でも決められなかった画素は、二つの段がすべて終わった後の戻り値で渡す。中断したら null を返す。
export async function flowPixels({ device, allocate, w, h, rows, samples, coarse, fine: preparing, size, limit, stopped, onDecided, onOpen }, { values, smooth, signs, bits, levels }) {
  const first = openLine(device, allocate, coarse, rows * w)
  const strip = (y) => {
    const count = Math.min(rows, h - y) * w
    device.queue.writeBuffer(coarse.settings, 0, new Float32Array([count, samples, w, y]))
    first.begin(count, 64 * tiledGroups(w, count))
  }
  // fresh は段 1 で決まらなかった画素。head までを段 2 の列へ入れた。slots は、段 2 の列の位置に入れた画素。
  const sent = [], fresh = new Uint32Array(w * h), slots = new Uint32Array(size), failed = []
  let y = 0, head = 0, tail = 0, fine = null, latest = null, last = performance.now()
  strip(y)
  // 準備の失敗は、段 1 が終わって段 2 を待つときに呼び出し側へ伝わる。
  preparing.then((buffers) => {
    if (stopped()) return
    device.queue.writeBuffer(buffers.settings, 0, new Float32Array([0, samples, w, 0]))
    device.queue.writeBuffer(buffers.settings, 31 * 4, new Float32Array([1]))
    device.queue.writeBuffer(buffers.settings, TURN_LIMIT * 4, new Float32Array([limit / APART_RUN]))
    fine = openLine(device, allocate, buffers, size)
  }, () => {})
  const spread = () => first.open || y + rows < h
  const feed = () => {
    if (!fine) return
    if (!fine.open && fine.count) fine.begin(0)
    const ready = Math.min(tail - head, size - fine.count)
    if (!ready) return
    const entries = fresh.subarray(head, head += ready)
    slots.set(entries, fine.count)
    fine.add(entries)
  }
  const pick = () => {
    // 段 2 は、レーンを満たせるだけ溜まるか、段 1 が終わってから動かす。
    const both = [first, fine].filter((line) => line?.open && (line === first || !spread() || line.waiting >= POOL_LANES / 2))
    return both.find((line) => line !== latest) ?? both[0]
  }
  for (;;) {
    if (stopped()) return null
    if (!first.open && y + rows < h) strip(y += rows)
    feed()
    while (sent.length < 2 && (latest = pick())) sent.push(latest.submit())
    if (!sent.length) {
      if (fine && head === tail) return Uint32Array.from(failed).sort()
      await preparing
      continue
    }
    const state = await sent.shift()
    if (stopped()) return null
    const { line } = state, now = performance.now(), open = []
    let decided = 0
    const write = (pixel, value) => {
      values[pixel] = value & ((1 << bits) - 1)
      signs[pixel] = (value >>> bits) & 3
      if (smooth) smooth[pixel] = (value >>> (bits + 2)) * (255 / levels)
      decided++
    }
    line.collect(state, now - last, line === first ? (at, value) => {
      if (value === FAILED) fresh[tail++] = y * w + at
      else write(y * w + at, value)
    } : (at, value) => {
      if (value === FAILED) failed.push(slots[at])
      else if (value === UNFINISHED) open.push(slots[at])
      else write(slots[at], value)
    })
    last = now
    if (decided) onDecided(decided)
    if (open.length) onOpen(Uint32Array.from(open))
  }
}
