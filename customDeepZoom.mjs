import { fixedFormula } from './customFixedFormula.mjs'
import { fixedEscapeCheck } from './customFixedMath.mjs'
import { getQuadraticOrbitVariant, isAutonomousIteration, MAX_DYNAMIC_HISTORY } from './customFunctionParser.mjs'
import { buildLocalModel, canUseLocalModel, localProgram } from './customLocalModel.mjs'
import { buildBla, canShareTrajectory, deltaProgram, kernelProgram, makeDelta, orbitStaysInside, perturbationProgram, transform } from './customPerturbation.mjs'
import { coiledReference, coilFor, LEAST_BITS } from './coiledOrbit.mjs'
import { closedCycle } from './cycleProbe.mjs'
import { closeRepeated, makeCycleFinder } from './cycleReference.mjs'
import { canTaper, finishTrace, makeSpread, rescale, traceAhead, traceReference } from './deepReference.mjs'
import { MAX_ITERATIONS, needsDeepZoom } from './deepZoomRules.mjs'
import { FxP, toNumber } from './fxp.mjs'
import { BUDGET, canFollow, coreOf, followFrom, followReturn, pathFrom, pixelLog, restateOrbit, roundingOf, senseOf, START, withinReach } from './orbitFollow.mjs'
import { makePeriodFinder, servesView } from './periodicReference.mjs'
import { canRebase, canShareKernel, extended, makeLinearizer } from './rebasedPerturbation.mjs'
import { makeRoughStep } from './referenceSeries.mjs'
import { reuseSteps } from './repeatedPoints.mjs'
import { coordinateMask } from './sharedCalculations.mjs'

export { MAX_ITERATIONS, repeatOrbit } from './deepZoomRules.mjs'

// 差分と画素間隔を CPU の倍精度で表現できる範囲。GPU は指数を別に保持する。
const CPU_DELTA_BITS = 949
// 周期軌道にちょうど乗るかどうかを、先に確かめる桁数（ビット）。
const CYCLE_BITS = 2048
// GPU は f32 に指数を整数で格納する。実際に使える範囲は参照の計算量とメモリにも依存する。
export const MAX_DELTA_BITS = 2 ** 24 - 1
// 参照の先頭へ戻せる式を、深い画角で描く場合の上限。周期を 2^k 回まとめて進めるので、倍精度で表せる回数まで扱える。
export const MAX_LONG_ITERATIONS = 1e300
// 軌道の点を集計する配色で、軽い多項式に使う上限。集計は反復ごとに要るので、シェーダーの f32 で整数を表せる範囲に収める。
const MAX_ORBIT_ITERATIONS = 2 ** 24 - 256
// 周期軌道を長く回る部分をまとめた参照があれば、点の数は反復の数によらない。反復を u32 で数えられる範囲まで扱う。
const MAX_COILED_ITERATIONS = 2 ** 31
// 閉じない参照を GPU へ送れる長さ。指数関数などの重い式は、参照の計算が終わる長さに抑える。
export const MAX_REFERENCE_LENGTH = 2 ** 20
const MAX_HEAVY_LENGTH = 2 ** 17
const lightOperations = new Set(['const', '+', '-', '*', 'abs'])
export const isLight = ({ ops, converge }) => !converge && ops.every(({ kind }) => lightOperations.has(kind))
export function iterationLimit(formula, program, orbits = false, coiled = false) {
  if (!program?.ops || !canRebase(program, formula)) return MAX_ITERATIONS
  // 収束式は、参照が途中で終わっても絶対座標で続けられる。
  if (program.converge) return orbits ? MAX_ITERATIONS : MAX_LONG_ITERATIONS
  if (!isAutonomousIteration(formula)) return MAX_ITERATIONS
  if (orbits && coiled) return MAX_COILED_ITERATIONS
  if (orbits) return isLight(program) ? MAX_ORBIT_ITERATIONS : MAX_ITERATIONS
  return MAX_LONG_ITERATIONS
}

export function needsCustomDeepZoom(task, gpu = false) {
  if (!gpu) return needsDeepZoom(task)
  return (
    !task.trapSpec && task.periodRotation == null && needsDeepZoom(task, 27) &&
    // 画素間隔がまだ f32 の分解能を超えるときは、特殊関数も含め直接シェーダーを使う。
    (task.requiredPrecision > 30 || !!deltaProgram(task.iterationFunction))
  )
}

// 軌道を使う配色では、通常の専用シェーダーで扱える範囲を超えたら全点を読み戻す。
export function canUseDeepOrbits(view) {
  const palette = view.paletteComponent?.palette
  const period = palette?.colorsOrbitPeriod || view.periodRotation != null
  const trap = palette?.trapSpec ?? view.trapSpec
  if (!period && !trap) return false
  // TIA は共通カーネルが軌道を最後まで集計するので、倍率の下限を設けない。使えない式は厳密計算の経路に任せる。
  if (!period && trap.mode === 'tia') {
    const program = deltaProgram(view.iterationFunction)
    return !!program && canShareKernel(program, view.iterationFunction) &&
      view.requiredPrecision <= MAX_DELTA_BITS && Number.isFinite(view.escapeRadius ?? 4) &&
      // 10 万回を超える反復は、参照を一周期で閉じられる深い画角だけで扱う。
      (view.max_iter ?? view.maxIter) <= (view.requiredPrecision > 27 ? iterationLimit(view.iterationFunction, program, true, view.requiredPrecision > LEAST_BITS) : MAX_ITERATIONS)
  }
  if (!(view.requiredPrecision > (period ? 48 : 27))) return false
  return supportsDeepFormula(view, true)
}

function supportsDeepFormula(view, orbits = false) {
  const limit = view.max_iter ?? view.maxIter
  const program = deltaProgram(view.iterationFunction)
  return (
    view.requiredPrecision <= MAX_DELTA_BITS &&
    limit <= iterationLimit(view.iterationFunction, program, orbits, view.requiredPrecision > LEAST_BITS) &&
    (!!program || canUseLocalModel(view.iterationFunction, view.requiredPrecision, limit))
  )
}

export function canPerturbOnGpu(view) {
  return !needsCustomDeepZoom(view, true) || supportsDeepFormula(view)
}

let cachedFormula
// Worker ごとに保持する参照準備の上限。分岐情報や局所行列も件数に数える。
const preparationLimit = 32768
// 画面の中で別の枝に分かれる演算。除算で 0 を避けるための、ごく小さい定数との max は枝とみなさない。
const branches = ({ kind, b }, k, ops) =>
  ['abs', 'fract', 'test', 'choose', 'merge'].includes(kind) || (kind === 'max' && !(Math.abs(ops[b - 4]?.a) < 1e-9 && ops[b - 4].kind === 'const'))
const equalPreparation = (a, b) => a.every((v, i) => Object.is(v, b[i]))
const zero = [0, 0]
// ゼータ関数を展開する項数の上限。虚部がおよそ 1000 の点まで足りる。
const MAX_ZETA_TERMS = 768
// 展開した級数と固定小数点の軌道の、許す相対的なずれ。画素ごとの反復も同じ級数で進めるので、隣の画素との差より十分に小さくする。
const EXPANSION_ERROR = 1e-8
// 級数が有効範囲に収まると確かめた軌道と、その項数。タイルごとに同じ軌道を調べ直さない。
const expansions = new WeakMap()
const inside = [2, 0, 0, 0]
const overflow = (iteration) => [iteration + 4, 1e30, 1e20, 0]
const limit = 1e20

// 前に描いた画角の参照。次の画角の軌道を、これとの差で求める。新しい順に並べる。
const keptReferences = []
const MAX_KEPT = 4
// 長い参照は、使い回す数よりメモリーの量が問題になる。
const MAX_KEPT_POINTS = 2 ** 18
// 軌道の差が倍精度に現れない深さより、さらに余分に取る桁。
const UNSEEN = 64
// 浅い画角で求めて試す価値がある、深さの比。外れたときの無駄を小さくする。
const SHALLOWER = 0.7
// 芯を求め直すときに余分に取る桁の、画角の桁数に対する比と上限。
const DEEPER = 0.25, DEEPER_BITS = 256
// 画素の間隔（log2）がこれより広い画角では、長い桁の一反復の方が、差で進める一反復より軽い。
const KEPT_PIXEL = -128

const repeatFixedOrbit = (evaluate, [start, end]) => (frame) => {
  const { n, history } = frame
  if (n < end) history[n] ??= frame.z
  return n >= end - 1 ? history[start + ((n + 1 - start) % (end - start))] : evaluate(frame)
}

// 終点が座標軸に極端に近い場合も、固定小数点の符号を象限判定まで残す。
const terminal = (number, fixed) =>
  number === 0 && fixed ? (fixed < 0n ? -Number.MIN_VALUE : Number.MIN_VALUE) : number
const escaped = (iteration, x, y, point) => [
  iteration + 4,
  x * x + y * y,
  terminal(x, point?.[0]),
  -terminal(y, point?.[1]),
]

// 参照の軌道に並ぶ点の数へ、写像でまとめて抜けた反復数を足す。抜けた一歩は、点の数に一つ含まれている。
function addPassages([value, ...rest], gaps, maxIter) {
  const total = gaps.reduce((sum, { exact, count: [m, e] }) => sum + (exact || m * 2 ** e) - 1, value)
  return value === inside[0] || total - 4 >= maxIter ? inside : [total, ...rest]
}

export class CustomDeepZoom {
  constructor(task, stopped, gpu = false, recordReference, allowNearby = false) {
    this.task = task
    // Worker の停止通知は次の確認時に false を返し得る。中断済みの軌道は完了として扱わない。
    let cancelled = false
    this.stopped = () => (cancelled ||= stopped())
    this.precision = Math.max(
      128,
      (task.precision ?? task.frameTopLeft[0].scale) + 64,
      ...(task.juliaFixed ?? []).map((v) => v.scale + 32),
    )
    this.inverseUnit = this.precision <= 1022 ? 2 ** -this.precision : 0
    if (
      !cachedFormula ||
      cachedFormula.source !== task.iterationFunction ||
      cachedFormula.precision !== this.precision
    ) {
      cachedFormula = {
        source: task.iterationFunction,
        precision: this.precision,
        ...fixedFormula(task.iterationFunction, this.precision, null, true),
        ...(task.closed && { evaluate: repeatFixedOrbit(fixedFormula(task.closed.formula, this.precision, null, true).evaluate, task.closed.cycle) }),
        preparations: [],
      }
    }
    const { math, evaluate, convergence, historyIndex } = cachedFormula
    this.autonomous = isAutonomousIteration(task.iterationFunction)
    this.quadratic = getQuadraticOrbitVariant(task.iterationFunction)
    this.evaluate = evaluate
    this.historyIndex = historyIndex
    this.bailout = convergence ? Infinity : (task.escapeRadius ?? 4) ** 2
    const fixedRadius = convergence ? null : math.abs(math.literal(task.escapeRadius ?? 4))
    this.fixedRadius = fixedRadius
    this.fixedEscapes = fixedEscapeCheck(fixedRadius)
    // 変換なしで有限とみなすのは、倍精度側の打ち切り値から十分に離れた点だけ。
    this.finiteLimit = math.integer(limit) >> 1n
    this.finiteWhenBounded = fixedRadius !== null && fixedRadius <= this.finiteLimit
    this.mask = coordinateMask(task.fractalType === 'julia' || task.fractalType === 'julia-custom', task)
    this.parameter = task.juliaFixed
      ? task.juliaFixed.map(
          (v, i) => new FxP(BigInt(v.bigInt), v.scale).withScale(this.precision).bigInt * (i ? -1n : 1n),
        )
      : [task.juliaRe ?? 0, task.juliaIm ?? 0].map(math.literal)
    this.initial = [task.z0Real ?? task.z0?.[0] ?? 0, task.z0Imag ?? task.z0?.[1] ?? 0].map(math.literal)
    this.origin = task.frameTopLeft.map((v) => v.withScale(this.precision).bigInt)
    this.span = task.frameBottomRight.map((v, i) => v.withScale(this.precision).bigInt - this.origin[i])
    this.origin[1] *= -1n
    this.span[1] *= -1n
    this.size = [task.frameWidth, task.frameHeight]
    this.step = this.span.map((v, i) => this.number(v) / this.size[i])
    this.bound = Math.hypot(...this.span.map((v) => this.number(v)))
    this.references = []
    this.preparations = cachedFormula.preparations
    this.extended = task.requiredPrecision > CPU_DELTA_BITS
    if (this.extended) {
      this.coordinateReads = 0
      this.coordinate = this.reusableCoordinate
    }
    if (task.directOnly || (this.extended && !gpu)) return
    if (gpu) {
      // 固定小数点の段階で小数点を移してから仮数を取り出す。極小値と巨大な倍率の積を作らない。
      // 収束域の境界では f32 の絶対座標へ戻すと、丸めで別の根に収束することがある。
      this.allowResume = !task.recordOrbit && !convergence
      this.exponent = Math.max(0, task.requiredPrecision - 100)
      this.scaledStep = this.span.map((v, i) => toNumber(v, this.precision - this.exponent) / this.size[i])
    }
    this.program =
      task.periodRotation == null &&
      !task.trapSpec &&
      task.requiredPrecision <= MAX_DELTA_BITS &&
      // 長い反復は、閉じた参照を使える GPU 描画だけが扱う。
      task.maxIter <= (gpu && (allowNearby || task.closeOrbit) ? iterationLimit(task.iterationFunction, deltaProgram(task.iterationFunction), !!task.closeOrbit, !!task.coiled) : MAX_ITERATIONS)
        ? this.selectProgram(gpu)
        : null
    // 特殊関数の級数は、参照の各点で固定小数点の軌道と合うまで項数を増やす。
    for (let terms; this.program; terms = 2 * this.program.terms) {
      if (terms) {
        this.program = terms <= MAX_ZETA_TERMS ? this.selectProgram(gpu, terms) : null
        if (!this.program) break
      }
      // 長い履歴はシェーダーの private 配列から共有バッファへ切り替える。
      this.bufferedHistory = gpu && this.program.dynamic && task.maxIter > MAX_DYNAMIC_HISTORY
      this.historySize = this.program.dynamic && !this.bufferedHistory ? 2 ** Math.ceil(Math.log2(task.maxIter)) : 0
      this.delta = makeDelta(this.program)
      this.rebasable = gpu && canShareKernel(this.program, task.iterationFunction)
      this.findPeriod = allowNearby || task.closeOrbit ? makePeriodFinder(this) : null
      this.findCycle = allowNearby ? makeCycleFinder(this) : null
      if (!terms) {
        // 周期軌道を長く回る核のまわりでは、その部分をまとめた軌道が先に求まっている。
        const coil = (allowNearby || task.closeOrbit) && !task.sharedReference ? coilFor(this) : null
        this.coiled = !!coil
        if (coil) this.references.push(coiledReference(this, coil))
        else if (task.sharedReference) this.adoptReference(task.sharedReference)
        else this.prepareReference(Math.floor(task.w / 2), Math.floor(task.h / 2), recordReference, allowNearby)
      }
      if (this.program.special && !this.expansionHolds()) continue
      // 項数を変える前の係数で作った区間は使えない。
      if (terms) for (const ref of this.references) ref.bla &&= buildBla(this.program, ref.orbit, ref.c, this.blaBound(), this.bailout)
      break
    }
    if (!this.program) {
      // 有効範囲の外に出た級数では、差分の係数も使えない。級数を使わない局所モデルか、画素ごとの計算に任せる。
      this.delta = null
      this.rebasable = false
      this.references = []
    }
    if (
      !this.program &&
      !task.trapSpec &&
      task.periodRotation == null &&
      task.requiredPrecision <= MAX_DELTA_BITS &&
      canUseLocalModel(task.iterationFunction, task.requiredPrecision, task.maxIter)
    ) {
      const x = Math.floor(task.w / 2), y = Math.floor(task.h / 2)
      // 局所モデルは探査幅と初回の変数マスクにも依存する。不完全なモデルは再開できる場合だけ再利用する。
      const key = this.preparationKey(x, y, 'model').concat(this.bound, this.mask)
      const cached = this.findPreparation(key)
      const stable = cached?.ref
      const usable = stable && (this.allowResume || stable.steps.length === task.maxIter ||
        stable.converged || stable.result[0] !== 2)
      const model = usable ? stable : buildLocalModel(this, x, y)
      if (model) {
        if (!usable) this.savePreparation(key, model)
        this.references.push({ ...model, x, y })
        this.program = localProgram
      }
    }
  }

  // 特殊関数の級数は項数を固定しているので、参照の各点で固定小数点の軌道と同じ値になるかを確かめる。
  expansionHolds() {
    const { orbit, c } = this.insideReference ?? this.references[0] ?? {}
    if (!orbit || expansions.get(orbit) === this.program.terms) return true
    // 収束式の最初の一回は別の式で求める。
    for (let n = this.program.converge ? 1 : 0; n + 1 < orbit.length; n++) {
      this.delta(orbit[n], c, zero, zero, n, orbit)
      const [re, im] = this.delta.value(), next = orbit[n + 1], size = Math.hypot(...next)
      if (size < 1e6 && !(Math.hypot(re - next[0], im - next[1]) < EXPANSION_ERROR * (1 + size + Math.hypot(...orbit[n])))) return false
    }
    expansions.set(orbit, this.program.terms)
    return true
  }

  // 対数・べき・収束式の演算列は、参照の先頭へ戻せる場合だけ使う。それ以外は局所モデルに任せる。
  selectProgram(gpu, terms) {
    const formula = this.task.iterationFunction
    const program = deltaProgram(formula, terms)
    if (!program?.rich) return program
    if (this.task.localOnly || (program.converge && !gpu)) return null
    return canShareKernel(program, formula) ? program : null
  }

  preparationKey(x, y, kind) {
    const { c, z } = this.frame(x, y)
    // 近似した中心ではなく実際に式へ渡す固定小数点値を照合する。式と精度は別キャッシュ。
    return [kind, ...c, ...z, this.task.maxIter, this.fixedRadius, this.bailout, this.exponent != null]
  }

  findPreparation(key) {
    // 一周期で閉じた参照は、最大反復までの全点を読む経路では使えない。
    // 倍精度で進めた参照は、作った時より深い画角では使えない。核で閉じた参照も、画面から離れすぎれば使えない。
    const spacing = 1.001 * Math.max(...this.step.map(Math.abs))
    const i = this.preparations.findIndex((entry) => equalPreparation(entry.key, key) && !(entry.ref.orbit?.rough?.spacing > spacing) && servesView(this, entry.ref.orbit, key.slice(1, 3)) && (this.findPeriod || !(entry.ref.orbit?.period || entry.ref.orbit?.junction || entry.ref.orbit?.gaps)))
    if (i < 0 || this.stopped()) return null
    const entry = this.preparations[i]
    if (i) this.preparations.unshift(this.preparations.splice(i, 1)[0])
    return entry
  }

  savePreparation(key, ref, bound) {
    if (this.stopped()) return
    const weight = ref.orbit.length * (ref.orbit.fixed ? 1 + Math.ceil(this.precision / 512) : 1) + (ref.steps?.length ?? 0) +
      (ref.orbit.tests?.length ?? 0) + (ref.orbit.testParts?.length ?? 0) + Math.ceil(this.precision / 16)
    if (weight > preparationLimit) return
    const { preparations } = this
    let total = weight + preparations.reduce((size, entry) => size + entry.weight, 0)
    while (preparations.length >= 4 || total > preparationLimit) total -= preparations.pop().weight
    preparations.unshift({ key, ref, weight, bound, blaReady: !this.task.recordOrbit })
  }

  blaBound() {
    return this.extended ? Math.max(this.bound, 1e-240) : this.bound
  }

  // 移動前の中心は非脱出の判定専用。補正・軌道・終点には新しい中心の参照が必要になる。
  nearbyInside(key, bound) {
    const { task, program } = this
    if (
      this.exponent == null || this.mask || program.converge || task.recordOrbit || task.readEscapeZ || task.convergenceSupersampling ||
      task.requiredPrecision < 48 || task.maxIter < 128 || program.history || program.comparisons ||
      program.ops.some((op) => op.kind === 'const' && Math.abs(op.a) > 64)
    ) return null
    for (const { key: other, ref } of this.preparations) {
      // c 以外の初期条件・精度区分をすべて照合し、差を取ってから倍精度に変換する。
      if (other[0] !== 'orbit' || !equalPreparation(other.slice(3), key.slice(3))) continue
      const shift = Math.hypot(this.number(key[1] - other[1]), this.number(key[2] - other[2]))
      const span = Math.max(bound + shift, 1e-30)
      if (!(span < 0.0002)) continue
      return orbitStaysInside(this, ref, 0.001, span) && !this.stopped() ? ref : null
    }
    return null
  }

  prepareReference(x, y, record, allowNearby) {
    // 高精度の各点を要求する場合、倍精度のキャッシュから復元してはいけない。
    const key = !record && this.preparationKey(x, y, 'orbit')
    const cached = key && this.findPreparation(key)
    const bound = this.blaBound()
    if (!cached) {
      const nearby = allowNearby && key && this.nearbyInside(key, bound)
      if (nearby) {
        this.insideReference = { x, y, orbit: nearby.orbit, c: nearby.c }
        return
      }
      if (allowNearby && key && this.shallowReference(x, y)) {
        this.savePreparation(key, this.references[0], bound)
        return
      }
      this.addReference(x, y, false, record, allowNearby && !!key)
      if (key && !this.task.traceLater) {
        this.savePreparation(key, this.references[0], bound)
        if (allowNearby) this.keepReference(this.references[0])
      }
      return
    }
    const { orbit, c, result } = cached.ref
    if (orbit.period) [x, y] = this.locate(orbit.fixedC)
    let bla = null
    if (!this.task.recordOrbit && !this.stopped()) {
      // 画角が変われば許容幅だけは再計算する。軌道自体は同じ固定小数点の初期値から始まる。
      if (!cached.blaReady || !Object.is(cached.bound, bound)) {
        cached.ref = { orbit, c, result, bla: buildBla(this.program, orbit, c, bound, this.bailout) }
        cached.bound = bound
        cached.blaReady = true
      }
      bla = cached.ref.bla
    }
    this.references.push({ x, y, orbit, c, result, bla })
  }

  // 画角の位置と倍率を除いた、参照を決める条件。
  referenceKey() {
    const { task, program, bailout } = this
    return JSON.stringify([task.iterationFunction, program.terms, bailout, task.maxIter, !!task.closeOrbit, task.z0Real, task.z0Imag, task.z0])
  }

  keepReference({ orbit, result }) {
    // 隙間の写像や合流で閉じた参照は、画角の大きさに合わせて作るので、ほかの画角では使えない。
    // 短い軌道は、長い桁のまま求めても一瞬で終わる。
    const pixel = pixelLog(this)
    if (this.stopped() || pixel > KEPT_PIXEL || !canFollow(this) || orbit.length < START || orbit.length > MAX_KEPT_POINTS || orbit.gaps || orbit.junction || orbit.rough) return
    keptReferences.unshift({ key: this.referenceKey(), pixel, precision: this.precision, program: kernelProgram(this.program), orbit, result })
    keptReferences.length = Math.min(keptReferences.length, MAX_KEPT)
  }

  // 画面のどの点の軌道も倍精度では区別できないほど深ければ、同じ中心の、区別できる限りの深さの画角で参照を求める。
  // 必要な桁は、画角の深さではなく軌道の感度で決まるので、どれほど拡大しても計算は増えない。
  shallowReference(x, y) {
    const pixel = pixelLog(this), { task } = this
    if (!keptReferences.length || pixel > KEPT_PIXEL || task.recordOrbit || task.traceLater || task.traced || !canFollow(this) || this.stopped()) return false
    const key = this.referenceKey(), c = this.frame(x, y).c
    let nearest = Infinity, near = null
    for (const entry of keptReferences) {
      if (entry.key !== key) continue
      const size = this.distanceTo(c, entry.orbit.fixedC, entry.precision)
      if (size < nearest) {
        nearest = size
        near = entry
      }
    }
    // 前の画角とあまり変わらない深さでは、差で求める方が軽い。
    if (!near || pixel > near.pixel - 2 * UNSEEN) return false
    const depth = Math.ceil(senseOf(near.orbit, near.program, near.precision) + 2 * UNSEEN)
    if (!(depth < -pixel * SHALLOWER)) return false
    const by = BigInt(Math.floor(-pixel) - depth), scale = depth + 2 * UNSEEN, half = this.span.map((v) => (v << by) / 2n)
    // 虚部は下向きが正の画面座標に直す。
    const corner = (side) => c.map((v, i) => new FxP(rescale(v + side * half[i], this.precision, scale) * (i ? -1n : 1n), scale))
    const view = new CustomDeepZoom({ ...task, xOffset: 0, yOffset: 0, precision: scale, requiredPrecision: depth, frameTopLeft: corner(-1n), frameBottomRight: corner(1n) }, this.stopped, true, undefined, true)
    const [found] = view.references
    if (!found || this.stopped()) return false
    const { orbit, result } = found
    // 周期で閉じた参照の感度は一周期ぶんしか分からない。周期を重ねると、ずれは一次式より速く育つ。
    if (orbit.period || orbit.gaps || orbit.junction || orbit.rough) return false
    // 参照の位置のずれ、軌道に積もった誤差、画面の広さのどれも、軌道の点に現れないことを、できた軌道で確かめる。
    // 誤差は浅い画角の画素を基準に許してあるので、c の丸めよりずっと大きい。
    const program = kernelProgram(view.program), error = orbit.error ?? roundingOf(orbit, program, view.precision)
    const off = Math.max(this.distanceTo(c, orbit.fixedC, view.precision), error, pixel + Math.log2(Math.hypot(...this.size)))
    if (!(off + senseOf(orbit, program, view.precision) < -UNSEEN)) return false
    const same = Object.assign(restateOrbit(Object.assign(orbit, { precision: view.precision }), this.precision), { fixedC: c })
    this.references.push({ x, y, orbit: same, c: c.map((v) => this.number(v)), result, bla: null })
    return true
  }

  // 桁数の違う二点の距離（log2）。
  distanceTo(c, other, precision) {
    const scale = Math.max(this.precision, precision)
    return Math.max(...c.map((v, i) => extended(rescale(v, this.precision, scale) - rescale(other[i], precision, scale), scale)[1]))
  }

  // 前の画角の参照のうち、今の中心の軌道を差で求めるための芯に最も向くもの。
  nearestCore(c) {
    if (!keptReferences.length || !canFollow(this) || this.stopped()) return null
    const key = this.referenceKey(), pixel = pixelLog(this)
    if (pixel > KEPT_PIXEL) return null
    let nearest = Infinity, found = null, shallow = null
    for (const { key: other, orbit, precision, program } of keptReferences) {
      if (other !== key) continue
      const from = orbit.fixed.core ?? orbit.source ?? { fixedC: orbit.fixedC, precision }, scale = Math.max(this.precision, from.precision)
      const size = Math.max(...c.map((v, i) => extended(rescale(v, this.precision, scale) - rescale(from.fixedC[i], from.precision, scale), scale)[1]))
      if (!(size < nearest) || !withinReach(this, size - pixel)) continue
      const core = coreOf(orbit, program, precision)
      if (core.error < pixel + BUDGET) {
        nearest = size
        found = core
      } else if (orbit.period || 2 * core.length < orbit.length) shallow ??= core
    }
    // 桁だけが足りない芯は、点を長い桁で求め直して使う。続けて拡大しても当分は足りるように、余分に取る。
    // 参照と同じ長さの芯を求め直す時間があれば、今の中心の参照をじかに求められる。
    if (!found && shallow?.deepen(Math.ceil(this.precision + Math.min(this.precision * DEEPER, DEEPER_BITS)), this.task.iterationFunction, this.stopped)) return shallow
    return found
  }

  // 同じ芯に沿った参照のうち、道筋をそのままたどれるほど今の中心に近いもの。
  nearestPath(c, core) {
    const key = this.referenceKey()
    for (const { key: other, orbit, precision } of keptReferences) {
      const path = other === key && orbit.fixed.wide ? pathFrom(this, core, c, orbit, precision) : null
      if (path) return path
    }
    return null
  }

  // 同じ精度で求めた別の画角の参照を、この画角の画素の位置に直して使う。
  adoptReference({ c, orbit, result }) {
    const [x, y] = this.locate(orbit.fixedC)
    this.references.push({ x, y, c, orbit, result, bla: null })
  }

  // 境界の通過や角度に敏感なトラップは画素ごとに扱う。
  canReuseColor(task) {
    const trap = task.trapSpec
    return (
      this.bound < 1e-16 &&
      !task.skipTopLeft &&
      Number.isFinite(this.bailout) &&
      (task.periodRotation != null || (trap?.mode === 'distance_closest' && trap.shape === 'ring' && trap.size >= 1e-3))
    )
  }

  sharedOrbit() {
    if (!this.canReuseColor(this.task) || this.task.maxIter > MAX_ITERATIONS || this.task.directOnly) return null
    const program = perturbationProgram(this.task.iterationFunction)
    if (!program || program.history) return null
    const orbit = []
    const result = this.direct(0, 0, orbit)
    if (result[0] !== 2 || orbit.length !== this.task.maxIter + 1) return null
    const c = this.frame(0, 0).c.map((v) => this.number(v))
    return canShareTrajectory(program, orbit, c, this.bound, this.bailout) ? orbit : null
  }

  number(value) {
    // 有限な範囲は BigInt のビット長を反復ごとに数えず、2 の冪で変換する。
    if (this.inverseUnit) {
      const n = Number(value)
      if (Number.isFinite(n)) return n * this.inverseUnit
    }
    return toNumber(value, this.precision)
  }

  coordinate(x, y) {
    // 採用しているサブピクセル中心を整数比で復元し、絶対座標を浮動小数点に丸めない。
    const denominator = 2 * (this.task.supersampling || 1)
    return [x + this.task.xOffset, y + this.task.yOffset].map(
      (p, i) =>
        this.origin[i] + (this.span[i] * BigInt(Math.round(p * denominator))) / BigInt(this.size[i] * denominator),
    )
  }

  // 固定小数点の座標を、画素の位置に直す。
  locate(point) {
    return point.map((v, i) =>
      toNumber((((v - this.origin[i]) * BigInt(this.size[i])) << 64n) / this.span[i], 64) - (i ? this.task.yOffset : this.task.xOffset))
  }

  reusableCoordinate(x, y) {
    const cache = this.coordinateCache
    if (cache) return [
      this.coordinateAxis(cache[0], 0, x + this.task.xOffset),
      this.coordinateAxis(cache[1], 1, y + this.task.yOffset),
    ]
    // 倍精度の差分が使えない倍率で画素を繰り返し直接計算する場合だけ表を確保する。
    if (++this.coordinateReads === 8) {
      this.coordinateCacheLimit = Math.min(4096, Math.floor(2 ** 21 / this.precision))
      if (this.coordinateCacheLimit > 0) {
        this.coordinateScale = 2 * (this.task.supersampling || 1)
        this.coordinateDivisors = this.size.map((value) => BigInt(value * this.coordinateScale))
        this.coordinateCache = [new Map(), new Map()]
      }
    }
    return CustomDeepZoom.prototype.coordinate.call(this, x, y)
  }

  coordinateAxis(cache, axis, pixel) {
    const index = Math.round(pixel * this.coordinateScale)
    const previous = cache.get(index)
    if (previous !== undefined) return previous
    // 絶対座標の丸めと符号付きの整数除算は従来と同じ。深い精度では保持点数も絞る。
    const value = this.origin[axis] + (this.span[axis] * BigInt(index)) / this.coordinateDivisors[axis]
    if (cache.size < this.coordinateCacheLimit) cache.set(index, value)
    return value
  }

  frame(x, y) {
    const point = this.coordinate(x, y)
    const c = [this.mask & 1 ? this.parameter[0] : point[0], this.mask & 2 ? this.parameter[1] : point[1]]
    const z = [this.mask & 4 ? point[0] : this.initial[0], this.mask & 8 ? point[1] : this.initial[1]]
    return { c, z, n: 0, history: [] }
  }

  direct(x, y, orbit, record, findPeriod = null, allowNearby = false) {
    const frame = this.frame(x, y)
    if (orbit && this.program?.comparisons) {
      // 分岐の左右が f32 で同じ数になる場合も、差を先に固定小数点で求めれば向きが残る。
      orbit.tests = []
      orbit.testParts = []
      // 展開した演算列の比較は番号が評価器と異なるので、参照値から求める。
      if (!this.program.rich) frame.recordTest = (slot, value) => {
        orbit.tests[frame.n] ??= []
        orbit.tests[frame.n][slot] = this.number(value)
        if (this.exponent == null) return
        const index = (frame.n * this.program.comparisons + slot) * 2
        const bits = value === 0n ? 0 : (value < 0n ? -value : value).toString(2).length
        orbit.testParts[index] = toNumber(value, bits)
        orbit.testParts[index + 1] = bits - this.precision
      }
    }
    const initial = frame.z
    const unrecorded = !orbit && !record
    const { fixedEscapes, finiteLimit, finiteWhenBounded } = this
    const finiteMin = -finiteLimit
    let checkpoint = initial, checkpointIndex = 0
    // 参照点の固定小数点状態だけで次の点が決まる場合に限る。軌道配色や比較値は省略しない。
    const reuseCycle = orbit && !record && !this.task.recordOrbit && this.autonomous &&
      this.program && !this.program.local && !this.program.history && !this.program.comparisons
    let real = this.number(initial[0]),
      imag = this.number(initial[1])
    orbit?.push([real, imag])
    record?.(0, real, imag, initial)
    // 始点との差と臨界点付近の中間値は、倍精度へ丸める前の軌道から求める。
    const precise = orbit && this.rebasable ? [initial] : null
    if (precise) {
      orbit.fixed = precise
      orbit.fixedC = frame.c
    }
    if (fixedEscapes(initial[0], initial[1]))
      return escaped(0, real, imag, initial)
    const last = precise ? Math.min(this.task.maxIter, this.referenceLimit)
      // GPU が残した画素を一点ずつ補う計算も、有限の長さで打ち切る。
      : this.exponent != null && this.task.maxIter > MAX_ORBIT_ITERATIONS ? MAX_REFERENCE_LENGTH : this.task.maxIter
    // 前の画角の参照があれば、長い桁を使わずに、それとの差で進める。
    const core = allowNearby && precise && !record && !this.task.traceLater ? this.nearestCore(frame.c) : null
    if (core) {
      const end = followFrom(this, core, frame, orbit, makeSpread(this.mask), last, () => this.visitor(findPeriod && makePeriodFinder(this), this.findCycle && makeCycleFinder(this)), this.nearestPath(frame.c, core))
      if (end && end.kind !== 'gap') return this.endOf(end)
      orbit.length = 1
      orbit.fixed = precise
      orbit.fixedC = frame.c
      delete orbit.gaps
    }
    // 深い画角の参照は、画素の間の差が育った分だけ桁を減らして進める。
    if (precise && !record && canTaper(this)) return this.traceDeep(frame, orbit, last, findPeriod)
    const rough = precise && !record && !orbit.exact ? makeRoughStep(this) : null
    if (rough) orbit.rough = rough
    // 周期を探す処理が微分を使うので、長い軌道では一緒に進める。
    const spread = precise && !record && findPeriod && this.findCycle ? makeSpread(this.mask) : null
    const linearize = spread && reuseSteps(makeLinearizer(kernelProgram(this.program))), center = spread && frame.c.map((v) => this.number(v))
    // 始点の近くへ戻った後の反復は、長い桁を使わずに、自分の先頭との差で進める。
    const follow = spread && !rough ? followReturn(this, spread) : null, visit = follow && this.visitor(findPeriod)
    for (; frame.n < last; frame.n++) {
      if ((frame.n & 127) === 0 && this.stopped()) return inside
      if (spread) {
        const { a, b } = linearize(real, imag, center[0], center[1], 0, frame.n)
        spread.advance(a, b)
      }
      const previous = frame.z
      const next = rough?.advance(frame, real, imag) ?? this.evaluate(frame)
      if (rough?.wrong) {
        // 倍精度では桁の足りない式だったので、始めから固定小数点で進める。
        orbit.length = 0
        return this.direct(x, y, Object.assign(orbit, { exact: true, rough: null }), record, findPeriod)
      }
      if (!next) {
        if (unrecorded) {
          real = this.number(previous[0])
          imag = this.number(previous[1])
        }
        return [frame.n + 4, 0, real, -imag, true]
      }
      if (unrecorded && this.autonomous) {
        if (next[0] === checkpoint[0] && next[1] === checkpoint[1]) return inside
        if ((frame.n & (frame.n + 1)) === 0) checkpoint = next
      }
      frame.z = next
      let escapedPoint
      if (unrecorded) {
        const [x, y] = next
        escapedPoint = fixedEscapes(x, y)
        // 途中点を使わない画素では、脱出または非有限の判定に必要なときだけ倍精度へ戻す。
        if (!escapedPoint && (finiteWhenBounded || (x >= finiteMin && x <= finiteLimit && y >= finiteMin && y <= finiteLimit)))
          continue
      }
      real = this.number(next[0])
      imag = this.number(next[1])
      orbit?.push([real, imag])
      if (precise) orbit.fixed.push(next)
      record?.(frame.n + 1, real, imag, next)
      if (Math.abs(real) >= limit || Math.abs(imag) >= limit) return overflow(frame.n)
      if (escapedPoint ?? fixedEscapes(next[0], next[1]))
        return escaped(frame.n, real, imag, next)
      const closed = precise && !orbit.gaps && findPeriod?.(orbit, frame.n + 1, spread)
      if (closed) {
        orbit.length = 0
        for (const point of closed) orbit.push(point)
        const { fixed, fixedC, period, precision, source, nearness } = closed
        Object.assign(orbit, { fixed, fixedC, period, precision, source, nearness })
        return inside
      }
      const found = spread && this.findCycle(orbit, frame.n + 1, spread)
      if (found?.gap) {
        const { gap } = found
        spread.advance(gap.across, gap.shear.m, gap.shear.e)
        frame.n++
        frame.z = gap.point
        ;[real, imag] = orbit[frame.n + 1]
        checkpoint = frame.z
        checkpointIndex = frame.n + 1
        continue
      }
      if (found) return inside
      const end = follow?.(orbit, frame.n + 1, last, visit)
      if (end) {
        if (end.kind !== 'gap') return this.endOf(end)
        const { gap } = end
        spread.advance(gap.across, gap.shear.m, gap.shear.e)
        frame.n = end.n
        frame.z = gap.point
        ;[real, imag] = orbit[frame.n + 1]
        checkpoint = frame.z
        checkpointIndex = frame.n + 1
        continue
      }
      if (reuseCycle) {
        // 脱出・非有限の判定は先に行う。丸めた参照点ではなく、元の BigInt の完全一致を調べる。
        const n = frame.n + 1
        const fixed = next[0] === previous[0] && next[1] === previous[1]
        if (fixed || (next[0] === checkpoint[0] && next[1] === checkpoint[1])) {
          const period = fixed ? 1 : n - checkpointIndex
          // 反復の上限まで点を並べられない長さなら、一周期で閉じる。
          if (last < this.task.maxIter && spread && closeRepeated(this, orbit, n, period)) return inside
          for (let i = n; i < last; i++) {
            if (!(i & 127) && this.stopped()) return inside
            orbit.push(orbit[i + 1 - period])
            if (precise) orbit.fixed.push(orbit.fixed.at(i + 1 - period))
          }
          return inside
        }
        if ((frame.n & (frame.n + 1)) === 0) {
          checkpoint = next
          checkpointIndex = n
        }
      }
    }
    return inside
  }

  // 閉じない参照を計算する長さの上限。
  get referenceLimit() {
    return this.program.ops && isLight(this.program) ? MAX_REFERENCE_LENGTH : MAX_HEAVY_LENGTH
  }

  // 参照の点を調べ、閉じられるところで軌道を閉じる関数を返す。
  visitor(findPeriod, findCycle = this.findCycle) {
    return (points, n, spread) => {
      if (!findPeriod) return false
      const closed = !points.gaps && findPeriod(points, n, spread)
      if (closed) {
        const { fixed, fixedC, period, precision, source, nearness } = closed
        points.length = 0
        for (const point of closed) points.push(point)
        Object.assign(points, { fixed, fixedC, period, precision, source, nearness })
        return true
      }
      return findCycle?.(points, n, spread) ?? false
    }
  }

  // 参照の終わり方を、direct と同じ形の結果に直す。
  endOf(end) {
    if (end.kind === 'escaped') return escaped(end.n, end.x, end.y, end.point)
    if (end.kind === 'overflow') return overflow(end.n)
    if (end.kind === 'pole') return [end.n + 4, 0, end.x, -end.y, true]
    return inside
  }

  // 桁を減らしながら参照を進め、direct と同じ形の結果を返す。
  traceDeep(frame, orbit, last, findPeriod) {
    const steps = traceReference(this, orbit, frame, last, this.visitor(findPeriod)), { traceLater, traced } = this.task
    // 後で少しずつ進める場合は、計算を始めずに渡す。
    if (traceLater) {
      Object.assign(traceLater, { steps, orbit, last, c: frame.c })
      return inside
    }
    let end
    // 軌道が近くの核で閉じると fixedC は核の座標になるので、計算を始めた点で照合する。
    if (traced && !traced.used && traced.last === last && traced.c.every((v, i) => v === frame.c[i])) {
      // 計算済みの軌道は、点を写さずに置き換える。
      traced.used = true
      orbit.ready = traced.orbit
      orbit = traced.orbit
      end = traced.end
    } else end = finishTrace(steps)
    if (end.kind === 'repeated') {
      const { n, period } = end
      if (findPeriod && this.findCycle && closeRepeated(this, orbit, n, period)) return inside
      for (let i = n; i < last; i++) {
        if (!(i & 127) && this.stopped()) return inside
        orbit.push(orbit[i + 1 - period])
      }
      orbit.fixed.repeat(period, orbit.length)
    }
    return this.endOf(end)
  }

  // 脱出した参照を一反復だけ延ばす。脱出円のすぐ内側に残る画素が参照から離れるまで使う。
  extendReference(orbit) {
    const { fixed, fixedC } = orbit
    if (fixed.length > Math.min(this.task.maxIter, this.referenceLimit)) return false
    // 落ち着いた周期は、式を計算せずに同じ点を並べる。
    const next = orbit.turn ? fixed.at(fixed.length - orbit.turn) : this.evaluate({ z: fixed.at(-1), c: fixedC, n: fixed.length - 1, history: fixed })
    const pair = next?.map((v) => this.number(v))
    if (!pair || !(Math.hypot(...pair) < limit)) return false
    // 円の外から戻って周期に落ち着いた軌道は、先へ延ばしても同じ点を繰り返す。
    // 全部の点を画素へ加える描画では、参照に沿ったまま最後まで進めるように、その点も並べる。
    if (this.autonomous && !orbit.turn) {
      if (orbit.rest?.every((v, i) => v === next[i])) {
        if (!this.task.recordOrbit) return false
        orbit.turn = fixed.length - orbit.restAt
      }
      if (!(fixed.length & (fixed.length - 1))) {
        orbit.rest = next
        orbit.restAt = fixed.length
      }
    }
    orbit.tail ??= []
    orbit.tail.push(pair)
    fixed.push(next)
    return true
  }

  // 選ばれなかった条件式は参照側の比較値がないので、通常の差分から計算する。
  comparisonData(orbit) {
    if (!orbit.testParts) return null
    const data = new Float32Array(Math.max(0, orbit.length - 1) * this.program.comparisons * 2)
    for (let i = 0; i < data.length; i += 2) {
      data[i] = orbit.testParts[i] ?? 2
      data[i + 1] = orbit.testParts[i + 1] ?? 0
    }
    return data
  }

  addReference(x, y, supplemental = false, record, allowNearby = false) {
    let orbit = []
    // 補助の参照も、反復の上限まで点を並べられない長さでは、周期で閉じないと使えない。
    const closes = !record && (!supplemental || (this.rebasable && this.task.maxIter > this.referenceLimit))
    const result = this.direct(x, y, orbit, record, closes ? this.findPeriod : null, allowNearby)
    orbit = orbit.ready ?? orbit
    if (orbit.period) [x, y] = this.locate(orbit.fixedC)
    const c = (orbit.period ? orbit.fixedC : this.frame(x, y).c).map((v) => this.number(v))
    const bla =
      this.task.recordOrbit || supplemental || this.program.converge || orbit.junction || orbit.gaps
        ? null
        : buildBla(this.program, orbit, c, this.blaBound(), this.bailout)
    const reference = { x, y, c, orbit, bla, result }
    if (supplemental) this.references.splice(1, 0, reference)
    else this.references.unshift(reference)
    if (this.references.length > 8) this.references.pop()
    return orbit.gaps ? addPassages(result, orbit.gaps, this.task.maxIter) : result
  }

  // どの画素の軌道も、有限回で同じ周期にちょうど乗る式を調べる（z0=1 の z²、c → 1 → c を繰り返す c/z^(c/z) など）。
  // 周期が反発的なら、参照との差分でも直接計算でも丸め誤差だけが育ち、脱出しないはずの画素が脱出する。
  // 画面の四隅と内部のすべてで、固定小数点の丸めの範囲まで一致して戻る場合だけ、座標によらない等式とみなす。
  staysOnCycle() {
    // 周回してから離れる軌道を参照に使う画角は、周期軌道に留まらない。
    if (this.coiled) return false
    return !!this.program?.ops && !!(this.insideReference ?? this.references[0]) && this.exactCycle() > 0
  }

  // 画面の中央の軌道の、先頭の点。脱出したところで終える。
  firstPoints(count) {
    const frame = this.frame(this.task.w >> 1, this.task.h >> 1), points = []
    for (; points.length < count; frame.n++) {
      points.push(frame.z.map((v) => this.number(v)))
      const next = Math.hypot(...points.at(-1)) ** 2 <= this.bailout && this.evaluate(frame)
      if (!next) break
      frame.z = next
    }
    return points
  }

  // その周期の長さ。ちょうど乗る周期がなければ 0 を返す。
  exactCycle() {
    if (this.onCycle !== undefined) return this.onCycle
    this.onCycle = 0
    if (!this.autonomous || this.bailout === Infinity) return 0
    const found = closedCycle((this.insideReference ?? this.references[0])?.orbit ?? this.firstPoints(16))
    // 一画素だけを求めるタイルでも調べる点が重ならないよう、画面全体から選ぶ。
    const { frameWidth: w, frameHeight: h } = this.task
    const pixels = [[0, 0], [w - 1, h - 1], [w - 1, 0], [0, h - 1], [w >> 1, h >> 1], [w / 3 | 0, h / 5 | 0]]
    return (this.onCycle = found && this.cycleCloses(found, pixels) ? found[1] - found[0] : 0)
  }

  // 画面全体の座標で渡した画素のすべてで、軌道が固定小数点の丸めの範囲まで一致して戻るかどうか。
  // wide は、途中で脱出する画素と、式の値が定まらない画素を含む広い画角。その画素は除き、残りがすべて戻ることを確かめる。
  cycleCloses([start, end], pixels, wide = false) {
    // 折り返しや分岐のある式では、調べた点の間に別の枝が隠れていることがある。CPU の周期表示は演算列も参照も持たない。
    const program = this.program ?? deltaProgram(this.task.iterationFunction)
    if (!program?.ops || program.ops.some(branches)) return false
    const { xOffset = 0, yOffset = 0 } = this.task, near = 1n << 24n, abs = (v) => (v < 0n ? -v : v)
    let closed = 0
    if (!this.mayClose(start, end, pixels.map(([x, y]) => [x - xOffset, y - yOffset]))) return false
    for (const [x, y] of pixels) {
      const frame = this.frame(x - xOffset, y - yOffset), points = [frame.z]
      for (; frame.n < end; frame.n++) {
        const next = this.evaluate(frame)
        if (!next || Math.hypot(...next.map((v) => this.number(v))) > 0.999 * Math.sqrt(this.bailout)) break
        points.push((frame.z = next))
      }
      if (points.length <= end) {
        if (!wide) return false
      } else if (points[end].every((v, i) => abs(v - points[start][i]) <= near)) closed++
      else return false
    }
    return closed >= Math.min(4, pixels.length)
  }

  // 桁が多いときは、少ない桁で先に確かめる。そこで離れて戻る点は、全桁でも戻らない。
  mayClose(start, end, pixels) {
    if (this.precision < 8 * CYCLE_BITS || this.task.closed) return true
    const { evaluate } = fixedFormula(this.task.iterationFunction, CYCLE_BITS, null, true),
      by = BigInt(this.precision - CYCLE_BITS), few = (z) => z.map((v) => v >> by), far = 1n << BigInt(CYCLE_BITS / 2)
    return pixels.every(([x, y]) => {
      const full = this.frame(x, y), frame = { ...full, z: few(full.z), c: few(full.c) }, points = [frame.z]
      for (; frame.n < end; frame.n++) {
        const next = evaluate(frame)
        if (!next || Math.hypot(...next.map((v) => Number(v >> BigInt(CYCLE_BITS - 32)))) > 2 ** 32 * Math.sqrt(this.bailout)) return true
        points.push((frame.z = next))
      }
      return points[end].every((v, i) => v - points[start][i] <= far && points[start][i] - v <= far)
    })
  }

  // 先頭 BLA または変位の上限が全反復を覆えば、タイル内で他の画素の差分を展開する必要がない。
  allInside() {
    const ref = this.references[0]
    return (
      (ref?.bla?.length === this.task.maxIter && Math.hypot(...ref.orbit[0]) + 2 * this.bound < Math.sqrt(this.bailout)) ||
      (!!ref && !this.task.recordOrbit && !this.task.readEscapeZ && orbitStaysInside(this, ref)) ||
      this.staysOnCycle()
    )
  }

  sample(x, y) {
    if (!this.program || this.extended || this.program.converge) return this.direct(x, y)
    for (const reference of this.references) {
      // 写像でまとめて抜けた区間は、一反復ずつの差分ではたどれない。
      if (reference.orbit?.gaps) continue
      const result = this.perturb(reference, x, y)
      if (result) return result
    }
    if (this.program.local) return this.direct(x, y)
    // 主参照の BLA を先に試す。少数の補完用参照には前処理をかけない。
    return this.addReference(x, y, this.program.parameterQuadratic && this.task.maxIter <= 1024)
  }

  perturb({ x, y, c, orbit, bla, steps, converged, radius }, px, py) {
    const dc = [(px - x) * this.step[0], (py - y) * this.step[1]]
    let dz = [this.mask & 4 ? dc[0] : 0, this.mask & 8 ? dc[1] : 0]
    if (this.mask & 1) dc[0] = 0
    if (this.mask & 2) dc[1] = 0
    const initialX = orbit[0][0] + dz[0],
      initialY = orbit[0][1] + dz[1]
    if (initialX * initialX + initialY * initialY >= this.bailout * (1 - 1e-13)) return this.direct(px, py)
    if (bla?.length) dz = transform(bla.matrix, dz, dc)
    if (this.quadratic || this.program.parameterQuadratic) {
      // 二次項をゼロにして定数項の差分だけを評価する。BLA は元の座標差を使う。
      const offset = this.quadratic ? dc : this.delta(zero, c, zero, dc, 0, orbit)
      return this.quadraticSample(orbit, bla, dz, dc, px, py, offset)
    }
    let separated = 0
    for (let i = bla?.length ?? 0; i < this.task.maxIter; i++) {
      if (steps && Math.max(Math.abs(dz[0]), Math.abs(dz[1])) > radius) return null
      if (i + 1 >= orbit.length) {
        if (!converged) return null
        const re = orbit[i][0] + dz[0],
          im = orbit[i][1] + dz[1]
        if (Math.min(Math.abs(re), Math.abs(im)) < 1e-14) return null
        return [i + 4, 0, re, -im, true]
      }
      if ((i & 1023) === 0 && this.stopped()) return inside
      if (bla && !(i & 7)) {
        const block = bla.blocks[i / 8]
        if (block && Math.max(Math.abs(dz[0]), Math.abs(dz[1])) <= block.radius) {
          dz = transform(block.matrix, dz, dc)
          i += block.length - 1
          continue
        }
      }
      dz = steps ? transform(steps[i], dz, dc) : this.delta(orbit[i], c, dz, dc, i, orbit)
      if (steps && Math.max(Math.abs(dz[0]), Math.abs(dz[1])) > radius) return null
      if (Math.max(Math.abs(dz[0]), Math.abs(dz[1])) > 0.01 && ++separated > 24) return null
      const [rx, ry] = orbit[i + 1]
      const real = rx + dz[0],
        imag = ry + dz[1]
      const q = real * real + imag * imag
      if (!Number.isFinite(q) || q < 1e-6 * (rx * rx + ry * ry) || Math.abs(q - this.bailout) < 1e-13 * this.bailout)
        return null
      if (Math.abs(real) >= limit || Math.abs(imag) >= limit) return overflow(i)
      if (q > this.bailout) {
        if (Math.min(Math.abs(real), Math.abs(imag)) < 1e-12) return this.direct(px, py)
        return escaped(i, real, imag)
      }
    }
    return inside
  }

  // 頻出する二次式は差分の演算列を直接展開し、反復中の配列確保を避ける。
  quadraticSample(orbit, bla, [x, y], dc, px, py, offset) {
    const folded = this.quadratic?.startsWith('burning_ship')
    const foldImag = this.quadratic === 'fold_imag_conjugate'
    const sign = foldImag || this.quadratic === 'tricorn' || this.quadratic === 'burning_ship_conjugate' ? -2 : 2
    // 実軸上の z0=0 は -2 ≦ c ≦ 1/4 の範囲で発散しない。端点も固定小数点で比較する。
    const realAxis = this.quadratic && !this.mask && !this.initial[0] && !this.initial[1] && !dc[1] && !orbit[1]?.[1]
    if (realAxis && this.bailout >= 4) {
      const [cr, ci] = this.coordinate(px, py)
      const unit = 1n << BigInt(this.precision)
      if (!ci && cr >= -2n * unit && cr <= unit / 4n) return inside
    }
    let separated = 0
    for (let i = bla?.length ?? 0; i < this.task.maxIter; i++) {
      if (i + 1 >= orbit.length) return null
      if (!(i & 1023) && this.stopped()) return inside
      const block = !(i & 7) && bla?.blocks[i / 8]
      if (block && Math.max(Math.abs(x), Math.abs(y)) <= block.radius) {
        ;[x, y] = transform(block.matrix, [x, y], dc)
        i += block.length - 1
        continue
      }
      const a = orbit[i][0],
        b = orbit[i][1]
      const dx = x * (2 * a + x) - y * (2 * b + y)
      let dy = a * y + (b + y) * x
      if (foldImag) {
        // 虚部だけ折り返す式では実部の符号を残し、軸をまたぐときだけ差分を補正する。
        const delta = b < 0 ? (b + y < 0 ? -y : 2 * b + y) : b + y < 0 ? -2 * b - y : y
        dy = a * delta + Math.abs(b + y) * x
      } else if (folded) {
        const product = a * b
        dy = product < 0 ? (product + dy < 0 ? -dy : 2 * product + dy) : product + dy < 0 ? -2 * product - dy : dy
      }
      x = dx + offset[0]
      y = sign * dy + offset[1]
      if (Math.max(Math.abs(x), Math.abs(y)) > 0.01 && ++separated > 24) return null
      const rx = orbit[i + 1][0],
        ry = orbit[i + 1][1]
      const re = rx + x,
        im = ry + y
      const q = re * re + im * im
      if (!(q >= 1e-6 * (rx * rx + ry * ry)) || Math.abs(q - this.bailout) < 1e-13 * this.bailout) return null
      if (Math.max(Math.abs(re), Math.abs(im)) >= limit) return overflow(i)
      if (q > this.bailout) {
        return escaped(i, re, im)
      }
    }
    return inside
  }
}

// この桁数を超える参照は、一反復に数ミリ秒以上かかる。
const SLOW_PRECISION = 2 ** 15

/**
 * 極端に深い画角の参照を、画面の更新と操作を止めずに計算しておく。
 * 戻り値の設定で作った CustomDeepZoom は、計算済みの軌道をそのまま使う。途中で止まったら null を返す。
 */
export async function prepareSlowReference(task, stopped, options = {}) {
  if (!(task.requiredPrecision > SLOW_PRECISION) || task.requiredPrecision > MAX_DELTA_BITS || task.sharedReference) return task
  const later = {}
  new CustomDeepZoom({ ...task, ...options, traceLater: later }, stopped, true, undefined, true)
  if (stopped()) return null
  if (!later.steps) return task
  const end = await traceAhead(later.steps, stopped)
  if (!end || end.kind === 'stopped' || stopped()) return null
  return { ...task, traced: { orbit: later.orbit, last: later.last, c: later.c, end } }
}

/** 計算に時間のかかる深さで、画面の中にある計算済みの参照。別のスレッドへ渡して adoptKept で確かめる。なければ null を返す。 */
export function keptReferenceIn({ requiredPrecision, frameTopLeft, frameBottomRight }) {
  if (!(requiredPrecision > SLOW_PRECISION)) return null
  const inside = ({ orbit, precision }) => orbit.fixedC.every((v, i) => {
    // 虚部は下向きが正の画面座標に直す。
    const [a, b] = [frameTopLeft[i], frameBottomRight[i]], scale = Math.max(precision, a.scale, b.scale), at = rescale(i ? -v : v, precision, scale)
    return rescale(a.bigInt, a.scale, scale) <= at && at <= rescale(b.bigInt, b.scale, scale)
  })
  return keptReferences.find(inside) ?? null
}

// 脱出しない参照は、脱出の半径によらない。滑らかな配色の有無で半径が変わっても使える。
const withoutBailout = (key) => JSON.stringify(JSON.parse(key).with(2, 0))

/** keptReferenceIn で見つけた参照を、この画角でも使えるときだけ返す。 */
export function adoptKept(task, { key, pixel, precision, orbit, result }, stopped) {
  const later = {}, deep = new CustomDeepZoom({ ...task, traceLater: later }, stopped, true, undefined, true)
  // 式や反復の上限が違う参照と、もっと浅い画角のために求めた参照は使えない。
  const own = deep.referenceKey(), same = own === key || (result[0] === inside[0] && withoutBailout(own) === withoutBailout(key))
  if (!later.steps || deep.mask || !same || pixelLog(deep) < pixel - 0.5) return null
  const restated = precision === deep.precision ? orbit : restateOrbit(Object.assign(orbit, { precision }), deep.precision)
  return { c: restated.fixedC.map((v) => deep.number(v)), orbit: restated, result, bla: null }
}
