// 長い軌道の内外を CPU で決める処理の検査。確かめた結果は、軌道を直接進めた結果と照合する。
import assert from 'node:assert/strict'
import test from 'node:test'
import { deltaProgram, kernelProgram } from '../customPerturbation.mjs'
import { FxP } from '../fxp.mjs'
import { followOrbits, isCaptured, isTrapped, makeOutlook, UNFINISHED } from '../orbitCapture.mjs'
import { makeAtlas, worthwhile } from '../orbitAtlas.mjs'
import { compileLanes, LANES } from '../orbitLanes.mjs'
import { compileOrbit, ESCAPED, ORBIT, RESTED } from '../orbitWasm.mjs'
import { finishPixels, handoffSteps, longSampler } from '../rebasedCpu.mjs'
import { finishOnWorkers } from '../longPixels.mjs'
import { decodeCount } from '../rebasedPerturbationGpu.mjs'

const program = (formula) => kernelProgram(deltaProgram(formula))
const go = (kernel, x, y, c, steps, bailout = 16) => {
  const { words } = kernel
  words.fill(0)
  words.set([x, y, ...c, bailout])
  words[ORBIT.MARK_X] = 1e10
  const n = kernel.run(steps)
  return { n, x: words[ORBIT.X], y: words[ORBIT.Y], state: words[ORBIT.STATE] }
}
// 中立に近い点。z²+c の主な円の縁を、微分の偏角 2πt と内側への距離で表す。
const nearCircle = (t, inward) => {
  const angle = 2 * Math.PI * t, r = 1 - inward, x = r * Math.cos(angle) / 2, y = r * Math.sin(angle) / 2
  return [x - x * x + y * y, y - 2 * x * y]
}
const GOLDEN = (Math.sqrt(5) - 1) / 2
const never = () => false

test('orbits advanced side by side equal orbits advanced one at a time', () => {
  for (const formula of ['z^2+c', 'z^3+c', 'cos(z)+c', 'c*exp(z)', 'sinh(z)+c', 'conj(z)^2+c', 'z^2/(1+z^3)+c']) {
    const ops = program(formula), kernel = compileOrbit(ops)
    for (const single of [false, true]) {
      const lanes = compileLanes(ops, single), count = single ? 2 : LANES
      const starts = Array.from({ length: count }, (_, i) => [0.01 * i, 0.02 * i, 0.05 + 0.01 * i, 0.03 * i])
      starts.forEach(([x, y, re, im], i) => {
        lanes.x[i] = x
        lanes.y[i] = y
        lanes.re[i] = re
        lanes.im[i] = im
      })
      lanes.doubt.fill(0)
      lanes.bailout[0] = 1e4
      lanes.run(500)
      starts.forEach(([x, y, ...c], i) => {
        const alone = go(kernel, x, y, c, 500, 1e4)
        assert.equal(!!lanes.doubt[2 * i], alone.state === ESCAPED, `${formula} ${i}`)
        if (alone.state === ESCAPED) return
        assert.equal(lanes.x[i], alone.x, `${formula} ${i}`)
        assert.equal(lanes.y[i], alone.y, `${formula} ${i}`)
      })
    }
  }
})

test('the built-in elementary functions stay within a few rounding errors', () => {
  const found = { ...compileOrbit(program('cos(z)+c')).functions, ...compileOrbit(program('exp(z)+c')).functions, ...compileOrbit(program('sinh(z)+c')).functions }
  assert.ok(found.sin && found.cos && found.exp)
  for (const [name, own] of Object.entries(found)) {
    for (let i = -4000; i <= 4000; i++) {
      const v = i * 0.00517 + 1e-4, exact = Math[name](v)
      // 値が 0 に近い所の相対誤差は、引数の丸めで決まる。
      const scale = Math.max(Math.abs(exact), name === 'sin' || name === 'cos' ? 1e-3 : 0)
      assert.ok(Math.abs(own(v) - exact) <= 2e-15 * scale, `${name}(${v})`)
    }
  }
})

test('a weakly attracted orbit is proved to stay, and an escaping one is not', () => {
  const ops = program('z^2+c'), kernel = compileOrbit(ops), n = 2 ** 18
  for (const [t, inward] of [[GOLDEN, 1e-5], [GOLDEN, 1e-6], [0.38, 1e-5], [Math.SQRT2 - 1, 1e-6]]) {
    const c = nearCircle(t, inward), at = go(kernel, 0, 0, c, n)
    assert.equal(at.state, 0)
    assert.equal(isTrapped(kernel, [at.x, at.y], c, 16, n, true, new Set()), true, `${t} ${inward}`)
    assert.notEqual(go(kernel, at.x, at.y, c, 2e7).state, ESCAPED)
  }
  // 縁のすぐ外側。周期点は反発的で、そのそばから始めた軌道もいずれ外へ出る。
  for (const [t, inward] of [[GOLDEN, -1e-5], [GOLDEN, -1e-6]]) {
    const c = nearCircle(t, inward), angle = 2 * Math.PI * t, at = go(kernel, (1 - inward) * Math.cos(angle) / 2 + 0.02, (1 - inward) * Math.sin(angle) / 2, c, 2 ** 12)
    assert.equal(at.state, 0, 'The orbit is still inside when it is examined')
    assert.equal(isCaptured(kernel, [at.x, at.y], c, 16, 1), false)
  }
})

test('following an orbit classifies it like plain iteration', () => {
  for (const [formula, center, width] of [['z^2+c', [-0.7436, 0.1318], 1e-3], ['z^3+c', [0.4, 0.6], 0.2], ['cos(z)+c', [0.6, 1.2], 0.3], ['conj(z)^2+c', [-1.1, 0.3], 0.2]]) {
    const ops = program(formula), kernel = compileOrbit(ops), max = 3e5, orbits = []
    for (let i = 0; i < 144; i++) orbits.push({ x: 0, y: 0, n: 0, c: [center[0] + width * (i % 12 - 6) / 12, center[1] + width * (Math.floor(i / 12) - 6) / 12] })
    followOrbits(ops, orbits, { bailout: 16, max, limit: 2 ** 30, analytic: !formula.includes('conj') }, never)
    for (const orbit of orbits) {
      const direct = go(kernel, 0, 0, orbit.c, max)
      assert.equal(orbit.state, direct.state === ESCAPED ? ESCAPED : RESTED, `${formula} ${orbit.c}`)
      if (direct.state === ESCAPED) assert.equal(orbit.n, direct.n)
    }
  }
})

test('an orbit resumed after its patience ends like an uninterrupted one', () => {
  const ops = program('z^2+c'), options = { bailout: 16, max: 3e6, limit: 2 ** 30, analytic: false }
  const list = () => [[GOLDEN, -2e-6], [GOLDEN, -4e-6], [0.38, -3e-6], [0.38, 1e-7]].map(([t, inward]) => ({ x: 0, y: 0, n: 0, c: nearCircle(t, inward) }))
  const whole = list(), parts = list()
  followOrbits(ops, whole, options, never)
  let rounds = 0
  for (let patience = 2 ** 17; ; patience *= 4, rounds++) {
    const left = parts.filter((orbit) => !orbit.state || orbit.state === UNFINISHED)
    if (!left.length) break
    followOrbits(ops, left, { ...options, patience }, never)
  }
  assert.ok(rounds > 1)
  assert.deepEqual(parts.map(({ state, n, x, y }) => [state, n, x, y]), whole.map(({ state, n, x, y }) => [state, n, x, y]))
})

test('an orbit nothing can decide is reported as undecided, not inside', () => {
  const orbit = { x: 0, y: 0, n: 0, c: nearCircle(GOLDEN, 1e-9) }
  followOrbits(program('z^2+c'), [orbit], { bailout: 16, max: 1e9, limit: 2 ** 18, analytic: false }, never)
  assert.equal(orbit.state, 0)
  const reached = { ...orbit, x: 0, y: 0, n: 0, state: undefined, check: undefined }
  followOrbits(program('z^2+c'), [reached], { bailout: 16, max: 2 ** 18, limit: 2 ** 30, analytic: false }, never)
  assert.equal(reached.state, RESTED)
})

test('following orbits stops within a short time', () => {
  const orbits = Array.from({ length: 9 }, (_, i) => ({ x: 0, y: 0, n: 0, c: nearCircle(GOLDEN, 1e-9 * (i + 1)) })), begun = performance.now()
  followOrbits(program('cos(z)-cos(z)+z^2+c'), orbits, { bailout: 16, max: 1e10, limit: 1e10, analytic: false }, () => performance.now() - begun > 50)
  assert.ok(performance.now() - begun < 2000)
})

const view = (formula, x, y, width, extra) => {
  const bits = 120, fixed = (v) => new FxP(BigInt(Math.round(v * 2 ** 50)) << BigInt(bits - 50), bits)
  return {
    w: 24, h: 16, frameWidth: 24, frameHeight: 16, xOffset: 0, yOffset: 0, frameTopLeft: [fixed(x - width / 2), fixed(y - width / 3)], frameBottomRight: [fixed(x + width / 2), fixed(y + width / 3)],
    precision: bits, requiredPrecision: 50, iterationFunction: formula, fractalType: 'custom', z0: [0, 0], z0Real: 0, z0Imag: 0, juliaRe: 0, juliaIm: 0,
    maxIter: 1e6, escapeRadius: 4, smooth: false, supersampling: 0, skipTopLeft: false, readEscapeZ: false, finalOnly: true, ...extra,
  }
}

test('pixels handed to the CPU agree with plain iteration', () => {
  const task = view('z^2+c', -0.7436, 0.1318, 1e-3), pixels = Uint32Array.from({ length: task.w * task.h }, (_, i) => i)
  const { values, undecided, left } = finishPixels(task, pixels, never, { shouldStop: never }, Infinity)
  const again = finishPixels({ ...task, supersampling: 0 }, pixels.slice().reverse(), never, { shouldStop: never }, Infinity)
  assert.deepEqual([...again.values].reverse(), [...values])
  assert.equal(undecided, 0)
  assert.equal(left.length, 0)
  assert.ok(new Set(values).size > 20)
})

test('only formulas the CPU can follow are handed over', () => {
  assert.ok(handoffSteps(view('z^2+c', 0, 0, 1)))
  assert.ok(handoffSteps(view('cos(z)+c', 0, 0, 1)))
  assert.equal(handoffSteps(view('z^2+c', 0, 0, 1, { maxIter: 1000 })), null)
  assert.equal(handoffSteps(view('z^2+c', 0, 0, 1, { trapSpec: {} })), null)
})

test('a remembered map carries a long orbit to the same outcome as plain iteration', () => {
  for (const [formula, cases] of [['z^2+c', [nearCircle(GOLDEN, 1e-5), nearCircle(Math.SQRT2 - 1, -1e-6), nearCircle(0.38, -2e-7)]], ['cos(z)+c', [[1.2, 0.1], [0.62, 0.05]]], ['conj(z)^2+c', [[-0.3, 0.1]]]]) {
    const kernel = compileOrbit(program(formula)), travel = makeAtlas(kernel)
    let compared = 0
    for (const c of cases) {
      const from = go(kernel, 0, 0, c, 1000)
      if (from.state) continue
      const steps = 2 ** 24, direct = go(kernel, from.x, from.y, c, steps)
      let { x, y } = from, n = 0, found
      do {
        found = travel(x, y, c, 16, steps - n, 2 ** 26)
        ;({ x, y } = found)
        n += found.steps
      } while (!found.escaped && !found.stuck && n < steps)
      // 写像を作れない軌道は、呼び出し側が直接進める。
      if (found.stuck) continue
      compared++
      assert.equal(found.escaped, direct.state === ESCAPED, `${formula} ${c}`)
      // 丸めの積もり方が違うので、脱出の反復数は同じ桁になることだけを確かめる。
      if (found.escaped) assert.ok(Math.abs(Math.log2(n / direct.n)) < 0.5, `${formula} ${c} ${n} ${direct.n}`)
    }
    assert.ok(compared, formula)
  }
})

test('maps are remembered later for formulas whose iterations are cheap', () => {
  const after = (formula) => worthwhile(compileOrbit(program(formula)))
  assert.ok(after('z^2+c') > after('z^2/(1+z^3)+c') && after('z^2/(1+z^3)+c') > after('cos(z)+c'))
})

test('the pixel at the reference itself passes every gap of its orbit', () => {
  // 尖点のすぐ外側。参照と同じ点では差が 0 のまま、約 134 万反復の隙間を三度通る。
  const bits = 160, fixed = (v) => new FxP(v, bits), re = -(1749999999999n << BigInt(bits)) / 10n ** 12n, half = (1n << BigInt(bits)) / 10n ** 19n
  const task = view('conj(z)^2+c', 0, 0, 1, { precision: bits, requiredPrecision: 75, maxIter: 1e9, w: 32, h: 20, frameWidth: 32, frameHeight: 20,
    frameTopLeft: [fixed(re - half), fixed(-half * 20n / 32n - half / 14n)], frameBottomRight: [fixed(re + half), fixed(half * 20n / 32n - half / 14n)] })
  const sample = longSampler(task, never), [here, beside] = [16, 15].map((x) => decodeCount(sample(x, 10)[0]))
  assert.ok(here > 1.3e6 && beside > 1.3e6, `${here} ${beside}`)
  assert.ok(Math.abs(here / beside - Math.round(here / beside)) < 0.05 || Math.abs(beside / here - Math.round(beside / here)) < 0.05, `${here} ${beside}`)
})

test('a stage is given up only when most of its orbits stay unsettled', () => {
  const ordinary = makeOutlook(() => 32)
  // 通常の境界では、半分近くが残る段があっても続ける。
  ordinary.note(2 ** 20, 1000, 420)
  assert.ok(ordinary.worth(2 ** 22))
  const chaotic = makeOutlook((stage) => (stage > 2 ** 20 ? 32 : 1024))
  // 始めの段は、見た数が足りない間は判断しない。打ち切った段より手前の段は続ける。
  chaotic.note(2 ** 20, 379, 379)
  chaotic.note(2 ** 22, 31, 31)
  assert.ok(chaotic.worth(2 ** 22))
  chaotic.note(2 ** 22, 1, 1)
  assert.deepEqual([20, 22, 24].map((k) => chaotic.worth(2 ** k)), [true, false, false])
  // 古い結果の重みを減らす場合は、決まる領域へ移れば続けるようになる。
  const local = makeOutlook(() => 32, 128)
  for (let i = 0; i < 100; i++) local.note(1, 1, 1)
  assert.ok(!local.worth(1))
  for (let i = 0; i < 100; i++) local.note(1, 1, 0)
  assert.ok(local.worth(1))
})

test('an unproven orbit is reported as undecided, and one that reaches the limit is inside', () => {
  // 折り目のある式の、周期に近づかず脱出もしない軌道。
  const c = [-1.3658, -0.0557], options = { bailout: 16, max: 1e9, limit: 2 ** 18, analytic: false }, folded = program('|Re(z^2)| + i*Im(z^2) + c')
  const open = { x: 0, y: 0, n: 0, c }, closed = { x: 0, y: 0, n: 0, c }
  followOrbits(folded, [open], options, never)
  followOrbits(folded, [closed], { ...options, max: 2 ** 18 }, never)
  assert.deepEqual([open.state, open.spent, closed.state], [0, true, RESTED])
})

test('the hand-off does not depend on WebAssembly in the page', async () => {
  // 公開ページの本体では CSP が WebAssembly を止める。Worker に渡すかどうかの判断まで止めてはならない。
  const { Module } = WebAssembly, task = view('z^3+0.9*z+c', 0, 0, 1e-2, { maxIter: 1e9, w: 16, h: 10, frameWidth: 16, frameHeight: 10 })
  WebAssembly.Module = class { constructor() { throw new Error('blocked') } }
  try {
    assert.ok(handoffSteps(task))
    const pixels = Uint32Array.from({ length: 160 }, (_, i) => i), { values } = finishPixels({ ...task, maxIter: 2e5 }, pixels, never, { shouldStop: never })
    assert.ok(values.every((value) => value > 1))
  } finally {
    WebAssembly.Module = Module
  }
})

// 決まり方だけを真似た Worker。decided(x, y) は、その画素が決まる反復数を返す。決して決まらなければ Infinity。
function pretend(decided, width, asked) {
  const worker = {
    postMessage({ pixels, patience }) {
      const left = [], values = Int32Array.from(pixels, (pixel, i) => {
        const steps = decided(pixel % width, Math.floor(pixel / width))
        asked.count++
        asked.steps += Math.min(steps, patience, 2 ** 30)
        if (steps <= patience) return 7
        if (patience < 2 ** 40) left.push({ pixel, orbits: [{ x: 0, y: 0, c: [0, 0], n: patience, state: UNFINISHED, lone: patience >= 2 ** 24, pixel: i }] })
        return 2
      })
      const spent = patience < 2 ** 40 ? 0 : values.filter((v) => v === 2).length
      const data = { type: 'pixels-answer', values, signs: new Int8Array(pixels.length), smooth: null, undecided: spent, spent, left }
      setTimeout(() => worker.onmessage({ data }))
    },
  }
  return { worker, release() {} }
}

async function spread(decided, width, height) {
  const pixels = Uint32Array.from({ length: width * height }, (_, i) => i), asked = { count: 0, steps: 0 }
  const corner = Array.from({ length: 2 }, () => ({ toJSON: () => null })), target = { values: new Int32Array(pixels.length), signs: new Int8Array(pixels.length) }
  const before = globalThis.Worker
  globalThis.Worker = class {}
  try {
    const task = { w: width, h: height, requiredPrecision: 30, frameTopLeft: corner, frameBottomRight: corner }
    const { undecided } = await finishOnWorkers(task, pixels, target, never, () => pretend(decided, width, asked))
    return { values: target.values, undecided, asked }
  } finally {
    globalThis.Worker = before
  }
}

test('pixels that can be decided survive next to a region that never settles', async () => {
  const width = 640, height = 256
  // 右の四分の一だけが決まる。見込みのない割合は、画面全体を打ち切る基準に達する。
  const mixed = await spread((x) => (x < 0.8 * width ? Infinity : 2 ** 18), width, height)
  let lost = 0
  for (let y = 0; y < height; y++) for (let x = 0.8 * width; x < width; x++) if (mixed.values[y * width + x] !== 7) lost++
  assert.equal(lost, 0)
  assert.equal(mixed.undecided, 0.8 * width * height)
  // 決まらない領域は、区画ごとの少数を試すだけで終える。
  assert.ok(mixed.asked.count < 0.5 * width * height, `${mixed.asked.count} pixels were tried`)

  const chaotic = await spread(() => Infinity, width, height)
  assert.equal(chaotic.undecided, width * height)
  assert.ok(chaotic.asked.count < 0.2 * width * height)

  // 始めの段で決まらなくても、もう少し進めれば決まる画面は打ち切らない。
  const slow = await spread(() => 2 ** 21, width, height)
  assert.equal(slow.undecided, 0)
  assert.ok(slow.values.every((v) => v === 7))
  // 通常の境界のように、反復を倍にするたびに残りの半分が決まる画面も、すべてが決まる。
  const tail = await spread((x, y) => 2 ** (16 + Math.min(20, Math.clz32(Math.imul(y * width + x + 1, 0x9e3779b1)))), width, height)
  assert.equal(tail.undecided, 0)
})

test('pixels that arrive while the Workers are running are all decided', async () => {
  const width = 320, height = 128, size = width * height, corner = Array.from({ length: 2 }, () => ({ toJSON: () => null }))
  const task = { w: width, h: height, requiredPrecision: 30, frameTopLeft: corner, frameBottomRight: corner }
  // parts に分けた画素を、一つずつ間を空けて渡す。
  const feed = async (parts, decided) => {
    const target = { values: new Int32Array(size), signs: new Int8Array(size) }, asked = { count: 0, steps: 0 }, before = globalThis.Worker, seen = []
    globalThis.Worker = class {}
    try {
      const answer = await finishOnWorkers(task, size, target, never, () => pretend(decided, width, asked), (done) => seen.push(done), 1, async (queue) => {
        for (const part of parts) {
          queue.push(Uint32Array.from(part))
          await new Promise((resolve) => setTimeout(resolve, 2))
        }
        queue.close()
      })
      return { ...answer, values: target.values, asked, seen }
    } finally {
      globalThis.Worker = before
    }
  }
  const every = Array.from({ length: size / 2 }, (_, i) => 2 * i), parts = Array.from({ length: 8 }, (_, i) => every.slice(i * every.length / 8, (i + 1) * every.length / 8))
  const tail = await feed(parts, (x, y) => 2 ** (16 + Math.min(20, Math.clz32(Math.imul(y * width + x + 1, 0x9e3779b1)))))
  assert.deepEqual([tail.undecided, tail.total, tail.seen.at(-1)], [0, every.length, every.length])
  // 渡していない画素には触れない。
  assert.ok(tail.values.every((value, i) => value === (i % 2 ? 0 : 7)))
  // 見込みがないと分かった後に届いた画素も、少数を試すだけで終える。
  const chaotic = await feed(parts, () => Infinity)
  assert.deepEqual([chaotic.undecided, chaotic.total], [every.length, every.length])
  assert.ok(chaotic.asked.count < 0.6 * every.length, `${chaotic.asked.count} pixels were tried`)
  // 一つも届かなければ、Worker を使わずに終える。
  const nothing = await feed([], () => Infinity)
  assert.deepEqual([nothing.undecided, nothing.total, nothing.asked.count], [0, 0, 0])
})
