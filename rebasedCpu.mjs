// WebGPU を使えない環境で、長い反復を CPU で描く。GPU の共通カーネルと同じ参照・区間の表・はしごを倍精度で読み、
// 参照に沿う間はまとめて進め、離れた後は絶対座標で進めながら、画素自身の吸引的な周期を確かめる。
import { compileIterationFunction } from './customFunctionParser.mjs'
import { CustomDeepZoom, isLight, iterationLimit, MAX_ITERATIONS } from './customDeepZoom.mjs'
import { deltaProgram, kernelProgram } from './customPerturbation.mjs'
import { followOrbits, growth, isTrapped, makeOutlook, over, settles, times, UNFINISHED } from './orbitCapture.mjs'
import { canCompileOrbit, compileOrbit, ESCAPED, ORBIT, RESTED, RETURNED } from './orbitWasm.mjs'
import { FIRST_LEVEL, isAnalytic, makeLinearizer, NEVER, prepareRebase } from './rebasedPerturbation.mjs'
import { CAPTURED, encodeCount, GAP_REACH, isVast } from './rebasedPerturbationGpu.mjs'
import { MandelbrotCustom } from './mandelbrotCustom.mjs'
import { BAILOUT_SMOOTH } from './sharedCalculations.mjs'

const inside = [2, 0, 0, 0]
// 上限まで進めても決まらなかった標本。内側と同じ色で描くが、確かめた結果とは区別して数える。
const unsettled = [2, 0, 0, 0]
const LARGE = 1e20
// 差分の二乗と三乗が倍精度の範囲に収まる倍率。これより深い画角には指数を分けた計算が要る。
const MAX_PRECISION = 320
// 桁落ちを補う点がある式では、倍精度の差分が桁を保てる倍率に限る。
const MAX_PLAIN_PRECISION = 48
// 参照との差が free より大きくなった画素は、絶対座標で進める。始点までの距離が home より短くなれば、参照の先頭に戻す。
// 絶対座標でまとめて進める方が一反復はずっと速い。倍精度の桁が画素の間隔より十分に細かい画角では、早めに離れて遅めに戻る。
const NEARBY = { free: 2 ** -4, home: 2 ** -6 }, SHALLOW = { free: 2 ** -8, home: 2 ** -12 }
const SHALLOW_PRECISION = 44
// 一標本に使う手順の上限。周期に捕まったことを確かめられず、脱出もしない画素は、集合の境界のすぐそばにある。
const STEP_LIMIT = 2 ** 22
// 浅い画角で参照から離れたままこの手順に達した画素は、参照に戻ることを待たずに最後まで進める。
const FOLLOW_AFTER = 2 ** 17
// 一つの標本を直接進める反復数の上限。ここまでに決まらない標本は未確定とする。
const FOLLOW_LIMIT = 2 ** 30
// 正則でない写像を CPU だけで描くときに、一つの標本を進める段。脱出も周期への収束もしない軌道が画面の広い範囲を占めることがある。
const FOLDED_STAGES = [2 ** 20, STEP_LIMIT]
// 合流点へ戻った回数がこの値の 2 の冪倍になるたびに、吸引的な周期に捕まったかどうかを調べる。
const FIRST_LAP = 8
const MAX_TRIAL = 2 ** 17
// 折り目の反対側へ分かれた画素のために、画素自身の軌道から足す参照の上限。
const MAX_REFERENCES = 12
// GPU から引き受けた画素に使う参照の数。長い参照は一本で数十 MB になり、すべての Worker が何本も持つとメモリーが足りなくなる。
// 引き受けた画素が多いときは、参照を加えない。
const FEW_REFERENCES = 4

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
export function longSampler(task, asked, references = MAX_REFERENCES) {
  // 停止の問い合わせは、続けて呼ぶと次から false に戻る。途中で止めた参照を残さないよう、一度止まったら止まったままにする。
  let halted = false
  const stopped = () => (halted ||= asked())
  const key = JSON.stringify([references, formulaOf(task), task.maxIter, task.escapeRadius, task.frameWidth, task.frameHeight, task.precision,
    task.z0Real, task.z0Imag, task.juliaRe, task.juliaIm, task.fractalType, task.z0Components, task.juliaComponents,
    ...[...task.frameTopLeft, ...task.frameBottomRight].map((v) => String(v.bigInt))])
  if (saved?.key !== key) {
    const whole = { ...task, iterationFunction: formulaOf(task), xOffset: 0, yOffset: 0, w: task.frameWidth, h: task.frameHeight, supersampling: 0, finalOnly: false }
    const deep = new CustomDeepZoom(whole, stopped, true, undefined, true)
    const sample = stopped() ? null : sampleAll(deep, references)
    if (stopped()) return null
    saved = { key, sample }
  }
  const { sample } = saved
  return sample && ((x, y) => sample(x + task.xOffset, y + task.yOffset, stopped))
}

// 脱出した点の結果。並びは反復の結果の約束に合わせる。
const escaped = (code, { n, x, y }) => (Math.abs(x) < LARGE && Math.abs(y) < LARGE
  ? [code(n + 3), Math.min(x * x + y * y, 1e30), x || Number.MIN_VALUE, -(y || Number.MIN_VALUE), false]
  : [code(n + 3), 1e30, LARGE, 0])

export const isShallow = (task) => task.requiredPrecision <= SHALLOW_PRECISION
// 決められない画素を CPU へ引き渡すまでに、GPU が一つの標本に使う手順の数。null なら引き渡さない。
// 深い画角の CPU 計算には参照と区間の表の準備が要るので、GPU の手順の上限まで任せる（Infinity）。
export function handoffSteps(task) {
  // 判断するのはページ本体、進めるのは Worker なので、ここでは作れるかどうかを試さない。
  if (!canRenderLong(task)) return null
  if (!canCompileOrbit(kernelProgram(deltaProgram(formulaOf(task))))) return null
  // 長く残る画素は、CPU の倍精度の計算の方が少ない反復で正しく決まる。
  return isShallow(task) ? 2 ** 14 : Infinity
}

// 画面の c を含む円板。c が画素によらない画面では null を返す。
function viewOf(deep) {
  if (deep.mask & 3) return null
  const [a, b] = [deep.frame(0, 0), deep.frame(deep.task.w, deep.task.h)].map(({ c }) => c.map((v) => deep.number(v)))
  return { start: deep.frame(0, 0).z.map((v) => deep.number(v)), center: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], reach: Math.hypot(a[0] - b[0], a[1] - b[1]) / 2 }
}

// 画素の番号の並びを受け取り、同じ順に結果を返す。patience 反復より長い軌道が残る画素は、
// その画素の軌道の状態とともに left に入れて返す。saved にその状態を渡すと、続きから進める。
export function finishPixels(task, pixels, asked, ctx, patience, saved, { few = true, together = false, gather = false } = {}) {
  let halted = false
  const stopped = () => (halted ||= asked())
  const count = pixels.length, scratch = new Float32Array(1), renderer = new MandelbrotCustom(ctx), left = []
  const values = new Int32Array(count), signs = new Int8Array(count), smooth = task.smooth ? new Uint8ClampedArray(count) : null
  const each = (sample, before) => {
    renderer.iterate = sample
    for (let i = 0; i < count && !stopped(); i++) {
      before?.(i)
      renderer.calculatePixel(0, 1, 0, pixels[i] % task.w, 1, 1, Math.floor(pixels[i] / task.w),
        values.subarray(i), smooth?.subarray(i), signs.subarray(i), scratch, scratch, task.supersampling)
    }
  }
  // spent は、最後まで進めても、脱出するとも捕まったとも確かめられなかった画素の数。
  let undecided = 0, spent = 0
  // WebAssembly を使えない環境では、浅い画角も参照に沿って JavaScript で進める。
  if (!isShallow(task) || !compileOrbit(kernelProgram(deltaProgram(task.iterationFunction)))) {
    const sample = longSampler(task, stopped, few ? FEW_REFERENCES : 1)
    each((x, y) => {
      const found = sample ? sample(x, y) : unsettled
      if (found === unsettled) undecided++
      return found
    })
    spent = undecided
  } else {
    // 浅い画角では参照を使わず、画素の軌道を始めから倍精度で進める。先に標本の位置を集め、すべての軌道を並べて進める。
    const deep = new CustomDeepZoom({ ...task, directOnly: true }, stopped), program = kernelProgram(deltaProgram(task.iterationFunction))
    const orbits = saved ?? [], code = isVast(task) ? encodeCount : (n) => n
    const view = viewOf(deep)
    let pixel = 0, next = 0
    if (!saved) each((px, py) => {
      const { z, c } = deep.frame(px, py), [x, y, re, im] = [...z, ...c].map((v) => deep.number(v))
      orbits.push({ pixel, x, y, n: 0, c: [re, im] })
      return inside
    }, (i) => {
      pixel = i
    })
    followOrbits(program, orbits.filter((orbit) => !orbit.state || orbit.state === UNFINISHED), { bailout: deep.bailout, max: task.maxIter, limit: FOLLOW_LIMIT, analytic: isAnalytic(program), view, patience, together, gather }, stopped)
    each(() => {
      const orbit = orbits[next++]
      if (orbit.state === ESCAPED) return escaped(code, orbit)
      if (orbit.spent) spent++
      if (orbit.state === UNFINISHED && left.at(-1)?.pixel !== pixels[orbit.pixel]) {
        left.push({ pixel: pixels[orbit.pixel], orbits: orbits.filter(({ pixel }) => pixel === orbit.pixel) })
      }
      if (orbit.state) return inside
      undecided++
      return unsettled
    })
  }
  return { values, signs, smooth, undecided, spent, left }
}

// 同じ画面のタイルを続けて描く間は、どの段まで進める価値があるかの見通しを引き継ぐ。
let outlooks = { token: null, outlook: null }, skipped = 0
function outlookOf({ jobToken = null }) {
  if (!outlooks.outlook || jobToken === null || outlooks.token !== jobToken) outlooks = { token: jobToken, outlook: makeOutlook(() => 32, 128) }
  return outlooks.outlook
}

// 参照を順に試す。どの参照でも決まらない画素は、その画素の軌道を参照に加える。
function sampleAll(deep, limit) {
  const first = makeSampler(deep, deep.references[0])
  if (!first) return null
  const samplers = [first], added = []
  const few = limit < MAX_REFERENCES
  const discard = (ref) => {
    const at = deep.references.indexOf(ref)
    if (at > 0) deep.references.splice(at, 1)
  }
  return (x, y, stopped) => {
    for (const sampler of samplers) {
      const found = sampler(x, y, stopped)
      // 手順の上限に達した画素も、自分の参照を加えれば決まることがある。
      if (found === unsettled && few && limit > 1) break
      if (found) return found
    }
    if (stopped()) return inside
    if (few && limit > 1 && samplers.length === limit) {
      // 枠が埋まれば、最も古い追加の参照と入れ替える。
      samplers.pop()
      discard(added.shift())
    }
    if (samplers.length < limit) {
      deep.addReference(x, y, true)
      const ref = deep.references[1], sampler = makeSampler(deep, ref), found = sampler?.(x, y, stopped)
      // 引き受けた画素では、自分の画素も決められない参照は残さない。
      if (few && (!found || found === unsettled)) discard(ref)
      else if (sampler) {
        added.push(ref)
        // 決まらない画素は続けて現れるので、新しい参照から試す。
        samplers.splice(1, 0, sampler)
      }
      if (found) return found
    }
    return few ? unsettled : deep.direct(x, y)
  }
}

function makeSampler(deep, ref) {
  const { task, bailout, mask, step, delta } = deep
  if (!ref || !deep.rebasable || !(bailout < Infinity)) return null
  const { c, result } = ref
  let { orbit } = ref
  if (result[0] === 2 && !orbit.period && !orbit.junction && orbit.length <= task.maxIter) return null
  const data = prepareRebase(deep, ref)
  if (!data || (data.records && !isLight(deep.program) && task.requiredPrecision > MAX_PLAIN_PRECISION)) return null
  // 脱出した参照は、画素が離れるまで延ばした点を続けて持つ。
  if (orbit.tail) orbit = Object.assign([...orbit, ...orbit.tail], { fixed: orbit.fixed })
  const { table, bases, last, loop, cubic } = data, stride = 4 * data.stride, max = task.maxIter
  const advance = compileIterationFunction(task.iterationFunction), linearize = makeLinearizer(kernelProgram(deep.program))
  const { free, home } = task.requiredPrecision > SHALLOW_PRECISION ? NEARBY : SHALLOW
  // 離れた後の反復をまとめて進める。使えない環境では一反復ずつ進める。
  const program = kernelProgram(deep.program), kernel = compileOrbit(program)
  const analytic = kernel && isAnalytic(program), shallow = task.requiredPrecision <= SHALLOW_PRECISION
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
  const gaps = new Map((orbit.gaps ?? []).map((gap) => [gap.at, gap])), gate = orbit.gaps?.[0]
  const near = gate ? Math.min(GAP_REACH, 0.6 * gate.reach) * Math.hypot(...gate.start.m) * 2 ** gate.start.e : 0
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

  // 周期点の間を抜けるまでの反復をまとめて進める。GPU の passGap と同じ計算を倍精度で行う。
  // 0 は入口から離れすぎている、1 は抜けた、2 は脱出しない、3 は折り目をまたぐので、この参照では決まらない。
  let passed = 0
  const passGap = (gap, cx, cy, state) => {
    const { start, exit, count, exact, period, pace, reach, phase, delay, series: terms, linear, square, half, guards } = gap
    const [rx, ry] = over([dx, dy], start.m).map((v) => v * 2 ** -start.e)
    if (Math.max(Math.abs(rx), Math.abs(ry)) >= 0.5) return 0
    const at = [Math.log1p(2 * rx + rx * rx + ry * ry) / 2, Math.atan2(ry, 1 + rx)]
    if (Math.hypot(...at) > reach) return 0
    const sum = (list, v) => list.reduceRight((total, term) => times([term[0] + total[0], term[1] + total[1]], v), [0, 0])
    const ahead = sum(pairs(delay), at)
    const [X, Y] = [cx, cy].map((v, i) => v * 2 ** -half[i][1] / half[i][0])
    if (!state.strayed) for (const { values: [margin, a, b], slope, exponent } of guards) {
      const side = a * X + b * Y, across = ahead[1] ? slope * ahead[1] * 2 ** Math.max(-1000, Math.min(1000, exponent)) : 0
      if (!(margin + side + across >= 1e-5 * (Math.abs(margin) + Math.abs(side) + Math.abs(across)))) return 3
    }
    const turned = phase + ahead[1]
    if (Math.abs(turned) > CAPTURED && turned * state.drift > 0 && Math.abs(state.drift) > CAPTURED / 2 && Math.abs(turned) > Math.abs(state.drift)) return 2
    state.drift = turned
    if (dx === state.x && dy === state.y && gap === state.gap) return 2
    if (!(++state.entries & (state.entries - 1))) Object.assign(state, { x: dx, y: dy, gap })
    const { m: l } = linear, { m: s } = square, a = 2 ** linear.e, b = 2 ** square.e
    const late = [
      ahead[0] + a * (l[0] * X + l[2] * Y) + b * (s[0] * X * X + s[2] * X * Y + s[4] * Y * Y),
      ahead[1] + a * (l[1] * X + l[3] * Y) + b * (s[1] * X * X + s[3] * X * Y + s[5] * Y * Y),
    ]
    // 虚数方向の遅れが大きい画素は、周期点の間を抜けずにその周りを回り続ける。
    if (!(Math.abs(late[1]) < 0.5 * pace)) return 2
    const turns = Math.floor(late[0] + 0.5)
    ;[dx, dy] = times(sum(pairs(terms), [(late[0] - turns) / pace, late[1] / pace]), exit.m).map((v) => v * 2 ** exit.e)
    passed = Math.max(0, (exact || count[0] * 2 ** count[1]) - turns * period)
    return 1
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
    const reject = new Set()
    const state = { strayed: false, drift: 0, entries: 0, x: NaN, y: NaN, gap: null }
    // 同じ所へ戻るまでの反復数を測り、手順の数が 2 の冪に達するたびに、その周期に捕まったかどうかを確かめる。
    // 参照に沿う間も調べる。周期ごとに参照の先頭へ戻る画素は、離れている時間がほとんどない。
    const caught = () => {
      const size = Math.max(Math.abs(x - markX), Math.abs(y - markY))
      if (size < closest && n > markN) {
        closest = size / 2
        closestAt = n - markN
      }
      return work >= next && trapped()
    }
    const trapped = () => {
      next = 2 * work
      if (closest < 1e-3 && closestAt <= MAX_TRIAL && 40 * closestAt <= work && settles(kernel, x, y, re, im, closestAt, bailout, advance, linearize)) return true
      if (kernel && work >= FOLLOW_AFTER && isTrapped(kernel, [x, y], [re, im], bailout, work, analytic, reject)) return true
      markX = x
      markY = y
      markN = n
      closest = 1e30
      closestAt = 0
      return false
    }
    // 離れた画素が隙間の入口か参照の先頭へ戻れば、参照との差に直す。
    const back = () => {
      for (const [at, reach] of gate ? [[gate.at, near], [0, home]] : [[0, home]]) {
        const ax = x - orbit[at][0], ay = y - orbit[at][1]
        if (!(Math.abs(ax) < reach && Math.abs(ay) < reach)) continue
        dx = ax
        dy = ay
        m = at
        apart = false
        state.strayed = true
        return
      }
    }
    for (;;) {
      if ((++work & 4095) === 0 && stopped()) return inside
      if (work > FOLLOW_AFTER && apart && kernel && shallow) {
        const orbit = { x, y, n, c: [re, im] }, outlook = outlookOf(task)
        // タイルの中では難しい画素が固まるので、近くの結果から見通しを立てると、決まる画素まで打ち切ってしまう。
        // 決まらない軌道が面積を持つのは正則でない写像だけなので、その場合に限って見通しを使う。
        for (const stage of analytic ? [FOLLOW_LIMIT] : FOLDED_STAGES) {
          if (orbit.state || orbit.n >= stage) continue
          // 打ち切った後もときどき試し、決まる領域へ移れば元に戻す。
          if (!outlook.worth(stage) && ++skipped & 7) break
          followOrbits(program, [orbit], { bailout, max, limit: stage, analytic }, stopped)
          if (stopped()) break
          outlook.note(stage, 1, Number(!orbit.state || !!orbit.spent))
        }
        return orbit.state === ESCAPED ? escaped(code, orbit) : orbit.state === RESTED ? inside : unsettled
      }
      if (work > STEP_LIMIT) return unsettled
      if (apart && kernel) {
        const { words, run } = kernel
        words.set([x, y, re, im, bailout, start[0], start[1], home, markX, markY, closest, closestAt, n - markN])
        if (gate) words.set([...orbit[gate.at], near], ORBIT.GATE_X)
        else words[ORBIT.GATE] = 0
        const done = run(Math.min(4096 - (work & 4095), Math.max(1, next - work), max - n)), end = words[ORBIT.STATE]
        if (end === RESTED) return inside
        x = words[ORBIT.X]
        y = words[ORBIT.Y]
        closest = words[ORBIT.CLOSEST]
        closestAt = words[ORBIT.CLOSEST_AT]
        n += done
        work += done - 1
        if (end === ESCAPED) return Math.abs(x) < LARGE && Math.abs(y) < LARGE ? escape(n, x, y) : [code(n + 3), 1e30, LARGE, 0]
        if (n >= max) return inside
        if (end === RETURNED) back()
        if (work >= next && trapped()) return inside
        continue
      }
      if (apart) {
        const point = advance(x, y, re, im, n)
        if (point[0] === x && point[1] === y) return inside
        x = point[0]
        y = point[1]
        n++
        const q = x * x + y * y
        if (!(q <= bailout)) return Math.abs(x) < LARGE && Math.abs(y) < LARGE ? escape(n, x, y) : [code(n + 3), 1e30, LARGE, 0]
        if (n >= max) return inside
        back()
        if (caught()) return inside
        continue
      }
      const gap = gaps.get(m)
      if (gap) {
        const done = passGap(gap, cx, cy, state)
        if (done === 2) return inside
        if (done === 3) return null
        if (done) {
          n += passed
          if (n >= max) return inside
          m++
        } else {
          x = orbit[m][0] + dx
          y = orbit[m][1] + dy
          apart = true
        }
        continue
      }
      // 差が 0 の画素でも、隙間をまたぐ区間など、使えない区間の印より大きくする。
      const size = Math.max(NEVER, Math.log2(Math.max(Math.abs(dx), Math.abs(dy))) + 0.5)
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
      if (far >= free) {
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
          state.strayed = true
        } else if (m >= last) apart = true
      }
    }
  }
}

// 複素係数の並びを、一つずつの組にそろえる。
const pairs = (list) => (Array.isArray(list[0]) && list[0].length === 2 ? list : Array.from({ length: list.flat().length / 2 }, (_, k) => list.flat().slice(2 * k, 2 * k + 2)))
