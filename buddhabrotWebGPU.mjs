/**
 * Based on bertbaron/mandelbrot by Bert Baron
 * Fractal Laboratory プロジェクトの一部。
 * Licensed under GPL-3.0.
 */

import { BUDDHA_DEFAULT_BRIGHTNESS, BUDDHA_DEFAULT_GAMMA, BUDDHA_REFERENCE_BRIGHTNESS, getDensityExposure } from './buddhabrotExposure.mjs'

import { historyDiskTest } from './customDeltaShader.mjs'
import { closeSamples } from './exactCycle.mjs'
import { MAIN_BULBS_WGSL, coordinateMask } from './sharedCalculations.mjs'
import { createGpuSamplingPipelines, planBuddhabrotGpuBatches } from './buddhabrotGpuSampling.mjs'
import { createLanePipelines, getLaneCapacity, laneClassifyWgsl, laneDensityWgsl, laneShader, planLaneGroup, SHORT_ORBIT_STEPS } from './buddhabrotLaneGpu.mjs'
import { BUDDHA_HISTOGRAM_WGSL, BUDDHA_WIDE_DENSITY_WGSL, createGpuDensityReadback } from './buddhabrotGpuDensity.mjs'
import { advanceRecordedTrajectories, createGpuOrbitPlayback, MAX_DEPOSIT_VISITS, ORBIT_VISIT_WORDS } from './buddhabrotGpuPlayback.mjs'
import { BUDDHABROT_GPU_PREVIEW_INTERVAL_MS, DEFAULT_RENDER_POINT_BATCH_SIZE, getRenderPointBatchLimit, MAX_SAMPLE_ITERATIONS, normalizeRenderPointBatchSize } from './buddhabrotRenderConfig.mjs'
import { prepareOrbitIteration, orbitHistoryShader, compileIterationToWGSL, CONVERGENCE_WGSL, getCustomFunctionWgslHelpers, wgslIterationStep } from './wgslCompiler.mjs'
import { getBuddhabrotProjection, getBuddhabrotProjectionWGSL } from './buddhabrotProjection.mjs'
import { canExtendBuddhabrot, deltaBuddhabrotShader, deltaIteration, prepareDeltaBuddhabrot } from './buddhabrotDeltaGpu.mjs'
import { PAIRED_UNIFORM_OFFSET, PAIRED_UNIFORMS, pairedBuddhabrotProgram, pairedBuddhabrotShader, pairedHistoryPlan, pairedIteration, pairedUniformData } from './buddhabrotPairedGpu.mjs'

let preparedDevice

function randomSampleSeed() {
  try {
    if (globalThis.crypto?.getRandomValues) return crypto.getRandomValues(new Uint32Array(1))[0]
  } catch {
    // 乱数 API が利用できない環境でも描画できるようにする。
  }
  return Math.floor(Math.random() * 0xffffffff)
}

export function prepareBuddhabrotGpu() {
  if (preparedDevice) return
  const preparation = requestBuddhabrotDevice()
  preparedDevice = preparation
  void preparation.then(async (device) => {
    if (device) await device.lost
    if (preparedDevice === preparation) preparedDevice = undefined
  })
}

async function requestBuddhabrotDevice() {
  if (!navigator.gpu) {
    console.warn('buddhabrotWebGPU: navigator.gpu not available')
    return null
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) {
      console.warn('buddhabrotWebGPU: no GPU adapter available')
      return null
    }
    return await adapter.requestDevice()
  } catch (e) {
    console.warn('buddhabrotWebGPU: WebGPU init failed:', e?.message ? e.message : e)
    return null
  }
}

export class BuddhabrotWebGPU {
  constructor(options = {}) {
    this.devicePromise = options.devicePromise || this.initGpu()
    this.width = options.width || 800
    this.height = options.height || 600
    this.samples = options.samples || 100000
    this.maxIter = Math.min(MAX_SAMPLE_ITERATIONS, options.maxIter || 1000)
    this.onProgress = options.onProgress || (() => {})
    this.onChunk = options.onChunk || (() => {})
    this.onComplete = options.onComplete || (() => {})
    this.running = false
    this.setRenderSpeed(options.renderDelay)
    this.setRenderPointBatchSize(options.renderPointBatchSize ?? DEFAULT_RENDER_POINT_BATCH_SIZE)

    // BuddhabrotRunner と同様に、密度チャンネルはメインスレッド側に持つ
    const total = Math.max(0, this.width * this.height)
    this.densityR = new Float32Array(total)
    this.densityG = new Float32Array(total)
    this.densityB = new Float32Array(total)

    this.brightness = options.brightness ?? BUDDHA_DEFAULT_BRIGHTNESS
    // GPU カーネル未対応の種別向けに CPU ランナーを内部で使えるようにしておく
    this._cpuRunner = null
    this.gamma = options.gamma ?? BUDDHA_DEFAULT_GAMMA
  }

  get maxRenderPointBatchSize() {
    return getRenderPointBatchLimit(this.samples)
  }

  setRenderPointBatchSize(size) {
    this.renderPointBatchSize = normalizeRenderPointBatchSize(size, this.maxRenderPointBatchSize)
    this._cpuRunner?.setRenderPointBatchSize(this.renderPointBatchSize)
  }

  setRenderSpeed(delay) {
    this.renderDelay = Number.isFinite(delay) ? Math.max(0, delay) : 0
    this._cpuRunner?.setRenderSpeed(this.renderDelay)
    this._wakePlayback?.()
  }

  // 参照軌道や履歴の表。大きさは画角ごとに変わるので、足りる間は同じバッファを使い、パイプラインも作り直さない。
  _referenceBuffers(device, values) {
    const bindings = { orbit: 2, table: 3, settings: 9 }, cached = (this._cachedBuffers ||= {})
    return Object.fromEntries(Object.entries(values ?? {}).map(([name, data]) => {
      const key = `reference-${name}`
      if (!(cached[key]?.size >= data.byteLength)) {
        cached[key]?.destroy()
        cached[key] = device.createBuffer({ label: `Buddhabrot reference ${name}`, size: 2 ** Math.ceil(Math.log2(Math.max(1024, data.byteLength))),
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      }
      device.queue.writeBuffer(cached[key], 0, data)
      return [bindings[name], cached[key]]
    }))
  }

  // GPU 上だけで乱択サンプリングと軌道加算を行う。
  // 実装は実用寄りの簡略版で、u32 atomic add を使って密度を積み上げる。

  async _startGpu(params, deviceParam) {
    const request = this._abortPromise
    const live = () => this.running && this._abortPromise === request
    let device = deviceParam
    const fractalType = params.fractalType || params.type || 'mandelbrot'
    const projection = getBuddhabrotProjection(params.iterationFunction, fractalType)
    const displayCoordinates = getBuddhabrotProjectionWGSL(projection)
    const width = this.width
    const height = this.height
    const len = width * height
    // float の加算量を atomic add 用の整数へ変換する量子化スケール
    const QUANT_SCALE = 1024 // 調整可能。大きいほど精度は上がるがオーバーフローしやすい

    // params.palette から band 情報を取り出す
    let bands = []
    if (params.palette?.bands && Array.isArray(params.palette.bands)) {
      bands = params.palette.bands.map((b) => ({
        // 色が 0..255 のときは 0..1 に正規化する
        color: b.color ? b.color.slice(0, 3).map((c) => c / 255) : [0, 0, 0],
        // cum は number のときだけ採用する。0 などの偽値を安易に有効扱いしない
        cum: typeof b.cum === 'number' ? b.cum : null,
        ratio: typeof b.ratio === 'number' ? b.ratio : null,
      }))
    }
    // band が無ければ既定の 3 band に戻す
    if (bands.length === 0) {
      bands = [
        { color: [1, 0, 0], cum: 0.01 }, // 赤
        { color: [0, 1, 0], cum: 0.1 }, // 緑
        { color: [0, 0, 1], cum: 1.0 }, // 青
      ]
    }
    let bandCount = bands.length
    const MAX_BANDS = 16
    if (bandCount > MAX_BANDS) {
      console.warn(`buddhabrotWebGPU: bandCount=${bandCount} exceeds MAX_BANDS=${MAX_BANDS}, truncating`)
      bandCount = MAX_BANDS
      bands = bands.slice(0, MAX_BANDS)
    }
    // 画素ごとに R/G/B を並べる。1点の3加算が同じキャッシュラインに入り、大きな画面で速い。
    const bufSize = len * 12
    // このサイズの buffer を束縛できるか確認する。
    // 足りなければ requiredLimits を付けて device の再取得を試みる。
    try {
      const curMax = device.limits?.maxStorageBufferBindingSize || 0
      if (bufSize > curMax) {
        console.warn(
          `buddhabrotWebGPU: required bufSize=${bufSize} > device limit=${curMax}, attempting to request device with higher limit`,
        )
        // adapter を取り直し、必要な上限付きで device を再取得する
        try {
          const adapter = await navigator.gpu.requestAdapter({
            powerPreference: 'high-performance',
          })
          if (adapter) {
            // adapter が示す上限内で必要サイズを要求する
            const requested = bufSize
            const newDevice = await adapter.requestDevice({
              requiredLimits: { maxStorageBufferBindingSize: requested, maxBufferSize: Math.max(requested, device.limits?.maxBufferSize || 0) },
            })
            if (newDevice) {
              device = newDevice
            }
          }
        } catch (e) {
          console.warn(
            'buddhabrotWebGPU: failed to request device with larger storage buffer limit',
            e?.message ? e.message : e,
          )
        }
      }
    } catch (e) {
      console.warn('buddhabrotWebGPU: storage buffer size check failed', e?.message ? e.message : e)
    }
    // 可能なら GPU buffer を使い回し、毎回の再確保を避ける
    this._cachedBuffers = this._cachedBuffers || {}
    let histogram
    if (
      this._cachedBuffers.bufSize === bufSize &&
      this._cachedBuffers.width === width &&
      this._cachedBuffers.height === height
    ) {
      histogram = this._cachedBuffers.histogram
    } else {
      this._cachedBuffers.densityReadback?.destroy()
      this._cachedBuffers.densityReadback = null
      for (const buffer of this._cachedBuffers.histogram || []) buffer.destroy()
      // 上位ワードで整数の寄与を正確に保ち、長い軌道を数百本描くたびに全画像を CPU へ読み戻すのを避ける。
      histogram = Array.from({ length: 2 }, () => device.createBuffer({
        size: bufSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      }))
      Object.assign(this._cachedBuffers, { bufSize, width, height, histogram })
    }
    this._cachedBuffers.densityReadback ||= createGpuDensityReadback(device, histogram, bufSize, QUANT_SCALE)
    const densityReadback = this._cachedBuffers.densityReadback

    // band 用の uniform buffer。小さな配列なので storage より uniform が向いている
    const bandBufSize = MAX_BANDS * 16 // vec4 境界に合わせて MAX_BANDS 分を確保する
    let bandBuf = this._cachedBuffers?.bandBuf
    if (!bandBuf) {
      bandBuf = device.createBuffer({
        size: bandBufSize,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      })
      this._cachedBuffers.bandBuf = bandBuf
    }

    // band ごとの整数寄与量を持つ小さな uniform buffer
    const bandContribBufSize = MAX_BANDS * 16 // vec4<u32> 境界に合わせて確保する
    let bandContribBuf = this._cachedBuffers?.bandContribBuf
    if (!bandContribBuf) {
      bandContribBuf = device.createBuffer({
        size: bandContribBufSize,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      })
      this._cachedBuffers.bandContribBuf = bandContribBuf
    }

    // Uniforms: width, height, maxIter, samplesPerThread などをまとめて保持する
    let uniformBuf = this._cachedBuffers?.uniformBuf
    if (!uniformBuf) {
      uniformBuf = device.createBuffer({
        size: 256,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      })
      this._cachedBuffers.uniformBuf = uniformBuf
    }

    // 簡易 WGSL カーネルを組み立てる。
    // CPU 版と完全一致ではないが、GPU 側での加算処理を行える。
    let quadratic = true
    let autonomous = true
    let customWGSLIteration = null
    let historyRequirements = { zAt: [], zDelay: [], supportedOnGpu: true }
    let customIterationSupported =
      fractalType === 'mandelbrot' || fractalType === 'julia' || fractalType === 'julia-custom'
    // 単精度で画素を区別できない画角は、座標だけを単精度 2 個の組に替える。
    const settings = { ...params, maxIter: this.maxIter }
    const pairedProgram = pairedBuddhabrotProgram(settings, width)
    // 組でも足りない画角は、一本の参照軌道との差分で描く。
    const delta = pairedProgram ? null : prepareDeltaBuddhabrot(settings, { width, height }, () => !live())
    if (!live()) return
    if ((params.fixedView || params.fixedSampling) && !pairedProgram && !delta) throw new Error('The view needs fixed-point trajectories')
    // どちらの方式も、標本と軌道の状態を 4 成分で持つ。
    const extended = !!(pairedProgram || delta)
    const historyPlan = pairedProgram?.reads?.length ? pairedHistoryPlan(pairedProgram, settings) : null
    const slots = historyPlan?.slots ?? delta?.slots ?? 0
    const extraBuffers = this._referenceBuffers(device, delta?.buffers ?? (historyPlan && { table: historyPlan.table }))
    if (params.iterationFunction) {
      try {
        const parser = await import('./customFunctionParser.mjs')
        quadratic = parser.isQuadraticIteration(params.iterationFunction)
        autonomous = parser.isAutonomousIteration(params.iterationFunction)
        historyRequirements = parser.getIterationHistoryRequirements(params.iterationFunction, this.maxIter)
        if (!historyRequirements.supportedOnGpu && !extended) {
          throw new Error('GPU history exceeds the supported iteration count')
        }
        if (!extended) customWGSLIteration = compileIterationToWGSL(params.iterationFunction, { orbitHistory: !!historyRequirements.historySize })
        customIterationSupported = true
      } catch (e) {
        console.warn('buddhabrotWebGPU: custom iteration -> WGSL compile failed:', e?.message ? e.message : e)
        customWGSLIteration = null
        customIterationSupported = false
      }
    }
    if (extended) {
      // 組の精度と差分の一反復は、必要な過去の点も自分で持つ。
      customWGSLIteration = delta ? deltaIteration(delta) : pairedIteration(params, pairedProgram)
      historyRequirements = { zAt: [], zDelay: [], supportedOnGpu: true }
    }
    // カスタム式が無ければ既定の Mandelbrot 式を使う。
    // これで標準とカスタムの両方を同じカーネル生成経路で扱える。
    if (!customWGSLIteration) {
      // 現在の z と c から次の z を求める式
      customWGSLIteration = { step: 'vec2<f32>(z.x * z.x - z.y * z.y + c.x, 2.0 * z.x * z.y + c.y)' }
    }
    // 収束式では一時的に遠くへ飛ぶ軌道も集計し、数値として扱えない点だけを打ち切る。
    const convergence = !!customWGSLIteration.seed
    const checkComponentLimit = Math.fround(Math.abs(params.escapeRadius ?? 4.0)) >= Math.fround(1e20)
    const outsideOrbit = delta ? (point) => {
      const invalid = '!(max(abs(whereabouts.x), abs(whereabouts.y)) < 1e20)'
      return convergence ? invalid : `${invalid} || deltaOutside(${point})`
    } : pairedProgram ? (point) => {
      const invalid = `!(max(abs(${point}.x), abs(${point}.z)) < 1e20)`
      return convergence ? invalid : `${invalid} || !(dot(${point}.xz, ${point}.xz) <= escapeRadiusSquared)`
    } : (point) => {
      const invalid = `!(abs(${point}.x) < 1e20 && abs(${point}.y) < 1e20)`
      if (convergence) return invalid
      const outsideRadius = `!(dot(${point}, ${point}) <= escapeRadiusSquared)`
      return checkComponentLimit ? `${outsideRadius} || ${invalid}` : outsideRadius
    }

    const pairedPreparation = extended && { iteration: customWGSLIteration, setup: delta ? '' : 'pairAdvanceHold(c);', declarations: '' }
    const prepared = pairedPreparation || prepareOrbitIteration(customWGSLIteration)
    const lanePrepared = pairedPreparation || prepareOrbitIteration(customWGSLIteration, { privateScope: true })
    const historyDeclarations = [
      ...historyRequirements.zAt.map((index) => `    var historyZAt_${index}: vec2<f32> = vec2<f32>(0.0, 0.0);`),
      ...historyRequirements.zDelay
        .filter((index) => index > 0)
        .map((index) => `    var historyZDelayStorage_${index}: array<vec2<f32>, ${index}>;`),
    ].join('\n')
    const clearDelayHistory = (prefix) =>
      historyRequirements.zDelay
        .filter((index) => index > 0)
        .map(
          (index) =>
            `    for (var ${prefix}_${index}: u32 = 0u; ${prefix}_${index} < ${index}u; ${prefix}_${index} = ${prefix}_${index} + 1u) { historyZDelayStorage_${index}[${prefix}_${index}] = vec2<f32>(0.0, 0.0); }`,
        )
        .join('\n')
    const historyInitialize = clearDelayHistory('historyInit')
    const historyBefore = (counter) => delta ? '' : pairedProgram ? pairedProgram.history ? `pairKeep(${counter}, z);` : '' : historyRequirements.historySize ? `storeOrbitPoint(${counter}, z);` :
      [
        ...historyRequirements.zAt.map((index) => `      if (${counter} == ${index}u) { historyZAt_${index} = z; }`),
        ...historyRequirements.zDelay.map((index) =>
          index === 0
            ? `      let historyZDelay_0 = z;`
            : `      let historyZDelay_${index} = select(vec2<f32>(0.0, 0.0), historyZDelayStorage_${index}[${counter} % ${index}u], ${counter} >= ${index}u);`,
        ),
      ].join('\n')
    const historyAfter = (counter) =>
      historyRequirements.zDelay
        .filter((index) => index > 0)
        .map((index) => `      historyZDelayStorage_${index}[${counter} % ${index}u] = z;`)
        .join('\n')
    const historyReset = [
      ...historyRequirements.zAt.map((index) => `    historyZAt_${index} = vec2<f32>(0.0, 0.0);`),
      clearDelayHistory('historyReset'),
    ].join('\n')

    const maxGroups = device.limits?.maxComputeWorkgroupsPerDimension || 65535
    const continuous = !!params.continuous
    const cacheOrbitDensity = params.mode === 'antibuddha' || params.mode === 'anti'
    const manySamples = (params.samples || this.samples) >= 32768
    const perTrajectory = params.buddhaBandMode === 'perTrajectory'
    // 軌道が閉じる式は、閉じる番号で反復を止める。Anti の周期の点には、残りの反復で通る回数分の色を一度に加える。
    // 色の合計が 32 bit に収まらない反復数では、従来どおり最後まで進める。
    const { cycle } = params.closed ?? {}
    const closedAt = cycle && cycle[1] <= 32 && (!cacheOrbitDensity || this.maxIter <= 3e6) ? cycle[1] : 0
    const folded = closedAt > 0 && cacheOrbitDensity
    const loopIterations = closedAt || this.maxIter
    const maxBindingBytes = device.limits?.maxStorageBufferBindingSize || 134217728
    // 少数の標本では、列とシェーダーを増やす準備の方が高くつく。
    // 組の精度は一反復が重いので、少数でも反復が多ければ、投入を分けられる方式を使う。
    const longPaired = extended && (params.samples || this.samples) * loopIterations > 1e8
    const useLanes = !!delta || (loopIterations > 32 && (manySamples || longPaired))
    const totalSamples = continuous ? Infinity : Math.max(0, Math.floor(params.samples || this.samples))
    const laneCapacity = getLaneCapacity(len, totalSamples, maxGroups, maxBindingBytes, extended)
    // 1群で終わる描画には、先に投入しておく次の群がない。
    const laneFlights = totalSamples > laneCapacity ? 2 : 1
    const { invocations, completionBatches: completionBatchCount } = planBuddhabrotGpuBatches({
      pixels: len, samples: totalSamples, maxIter: loopIterations, maxGroups, maxBindingBytes,
      interactive: params.interactive,
    })
    const testMainBulbs = quadratic && !delta && !coordinateMask(false, params) && !cacheOrbitDensity && fractalType !== 'julia' && fractalType !== 'julia-custom' &&
      (params.z0Real ?? 0) === 0 && (params.z0Imag ?? 0) === 0 && Math.abs(params.escapeRadius ?? 4) >= 2
    // 色は軌道上のステップだけで決まる。多数のサンプルが共有する先頭部分を GPU 自身の丸めで求める。
    const colorCount = manySamples || folded ? Math.min(1024, maxGroups * 64,
      Math.floor(device.limits.maxUniformBufferBindingSize / 16),
      Math.floor(device.limits.maxStorageBufferBindingSize / 16)) : 0
    const samplingRadius = Number.isFinite(params.samplingRadius) && params.samplingRadius > 0 ? params.samplingRadius : 0
    // 座標の型と、標本から c と z0 を選ぶ部分だけが精度によって変わる。
    const points = delta ? {
      type: 'vec4<f32>', high: () => 'samplePlace(sample)', pixel: (point) => `deltaPixel(${point})`, enter: 'pairGuard = u.padding;',
      leaps: delta.leaps, parameter: 'sample', initial: 'deltaStart(sample)', sample: 'deltaSample', samplePixel: () => 'samplePixel(sample)',
      settle: `
    if (blurred && !reported) { reported = true; atomicAdd(&counts[7], 1u); }`,
    } : pairedProgram ? {
      sample: 'pairSample', type: 'vec4<f32>', high: (point) => point + '.xz', pixel: (point) => `pairToIndex(${point})`, enter: 'pairGuard = u.padding;',
      parameter: 'select(sample, u.pairJulia, (vec4u(u.coordinateMask) & vec4u(1u, 1u, 2u, 2u)) != vec4u(0u))',
      initial: 'select(u.pairInitial, sample, (vec4u(u.coordinateMask) & vec4u(4u, 4u, 8u, 8u)) != vec4u(0u))',
    } : {
      type: 'vec2<f32>', high: (point) => point, pixel: (point) => `coordToIndex(${point}.x, ${point}.y)`, enter: '',
      parameter: 'select(sample, vec2<f32>(u.juliaCr, u.juliaCi), (vec2u(u.coordinateMask) & vec2u(1u, 2u)) != vec2u(0u))',
      initial: 'select(vec2<f32>(u.z0x, u.z0y), sample, (vec2u(u.coordinateMask) & vec2u(4u, 8u)) != vec2u(0u))',
    }
    // GPU は常に1レーンにつき1標本を投入するので、標本番号をそのまま使う。
    const sampleCoordinates = (limit = 'u.maxIter') => extended ? `
  ${points.enter}
  let iterationLimit = ${limit};
  ${convergence ? '' : 'let escapeRadiusSquared = u.escapeRadius * u.escapeRadius;'}
  let sample = ${points.sample}(id);
  let c = ${points.parameter};
  var z = ${points.initial};
  if (${outsideOrbit('z')}) { return; }
  ${prepared.setup}
` : `
  // ユニフォームだけで決まる値はサンプリング中に変化しない。
  let iterationLimit = ${limit};
  ${convergence ? '' : 'let escapeRadiusSquared = u.escapeRadius * u.escapeRadius;'}
  // サンプリングで繰り返し使う不変値を先に計算しておく
  let scale_local = u.samplingZoom * f32(u.width);
  let invDenom_local = 4.0 / scale_local;
  let halfW = f32(u.width) / 2.0;
  let halfH = u.samplingHeight / 2.0;
    let random = samplePair(id);
${samplingRadius ? `    let radius = ${samplingRadius.toExponential(16)} * sqrt(random.x);
    let angle = 6.283185307179586 * random.y;
    let sample = vec2<f32>(u.samplingCenterX + radius * cos(angle), u.samplingCenterY - radius * sin(angle));` : `	    let rpx = random.x * f32(u.width);
	    let rpy = random.y * u.samplingHeight;
	  let rx = (rpx - halfW) * invDenom_local + u.samplingCenterX;
	  let ry = u.samplingCenterY - (rpy - halfH) * invDenom_local;
	    let sample = vec2<f32>(rx, ry);`}

	    let c = ${points.parameter};
	    var z = ${points.initial};
	    // 初期点がすでに脱出していれば、どちらのモードでも密度に加算しない。
    if (${outsideOrbit('z')}) { return; }
    ${prepared.setup}
`
    // 非脱出を確定できる標本は通常なら棄却し、Anti なら全反復の密度を計算する。
    const diskTest = (action) => historyDiskTest(params.iterationFunction, historyRequirements, 'z', 'escapeRadiusSquared', action)
    const escapePass = (limit) => {
      return `	    var escaped = false;
	    var iter: u32 = 0u;
${historyDeclarations}
${historyInitialize}
${limit === 'iterationLimit' || !cacheOrbitDensity ? diskTest(cacheOrbitDensity ? 'iter = iterationLimit;' : 'return;') : ''}
    // カスタム式で反復する。式は vec2<f32> を返す必要がある
    loop {
      if (iter >= ${limit}) { break; }
      // 一度一時変数へ入れてから妥当性を確認する
      let n = f32(iter);
${historyBefore('iter')}
      ${wgslIterationStep(prepared.iteration, '_tmp_iter')}
      ${customWGSLIteration.seed ? 'if (converged) { escaped = true; break; }' : ''}
${historyAfter('iter')}
      if (${outsideOrbit('_tmp_iter')}) {
        escaped = true;
        break;
      }
      z = _tmp_iter;
      iter = iter + 1u;
    }
`
    }

    const replay = (record = false, sum = false) => `	  // 採用した軌道を z0 からたどり直す。
    z = ${points.initial};
${historyReset}
    ${record ? 'var replayLength = 0u;' : ''}
    ${perTrajectory && !sum ? `let trajectoryColor = ${record ? 'colorAtStep' : 'sampleColor'}(iter);` : ''}
    if ((u.coordinateMask & 3u) != 0u${convergence ? '' : ` && dot(${points.high('sample')}, ${points.high('sample')}) <= escapeRadiusSquared`}) {
      let pcoords0 = ${(points.samplePixel ?? points.pixel)('sample')};
      let fx0 = pcoords0.x;
      let fy0 = pcoords0.y;
      if (!(fx0 < 0.0 || fy0 < 0.0 || fx0 >= f32(u.width) || fy0 >= f32(u.height))) {
        let px0 = u32(fx0);
        let py0 = u32(fy0);
        let idx0 = py0 * u.width + px0;
        ${record ? `writeRecordedVisit(recordBase, replayLength, idx0, ${perTrajectory ? 'trajectoryColor' : 'colorAtStep(0u)'}.xyz);`
          : `addDensity(idx0, ${sum ? `colorAtStep(${perTrajectory ? 'u.maxIter' : '0u'})` : perTrajectory ? 'trajectoryColor' : 'sampleColor(0u)'}.xyz);`}
      }${record ? ' else { writeRecordedVisit(recordBase, replayLength, 0xffffffffu, vec3<u32>(0u)); }' : ''}
      ${record ? 'replayLength += 1u;' : ''}
    }
    // CPU と同様に採用した全点を再計算する。画素が重なっていても倍率によって動きが見えるため、後続の色を捨てない。
    ${cacheOrbitDensity && !record ? `
    // 直近の2画素をローカルに保持する。静止・2画素間を移動する軌道でも量子化した色をすべて蓄積し、追い出し時と終了時だけアトミック加算する。
    var cachedPixel0 = 0xffffffffu;
    var cachedPixel1 = 0xffffffffu;
    var cachedColor0 = vec3<u32>(0u);
    var cachedColor1 = vec3<u32>(0u);
    ` : ''}
    for (var oi: u32 = 0u; oi < iter; oi = oi + 1u) {
      // 一時変数へ評価してから妥当性を確認する
      let n = f32(oi);
${historyBefore('oi')}
      ${wgslIterationStep(prepared.iteration, '_tmp_iter')}
${historyAfter('oi')}
      if (${outsideOrbit('_tmp_iter')}) {
        // 脱出点は密度の累積対象から除く。
        break;
      }
      z = _tmp_iter;
      let pcoords = ${points.pixel('z')};
      let fx_px = pcoords.x;
      let fy_py = pcoords.y;
      if (!(fx_px < 0.0 || fy_py < 0.0 || fx_px >= f32(u.width) || fy_py >= f32(u.height))) {
        let px = u32(fx_px);
        let py = u32(fy_py);
        let idx = py * u.width + px;
        let contribVec = ${perTrajectory && !sum ? 'trajectoryColor' : record ? 'colorAtStep(oi)' : 'sampleColor(oi)'};
        ${record ? 'writeRecordedVisit(recordBase, replayLength, idx, contribVec.xyz);' : cacheOrbitDensity ? `
        if (idx == cachedPixel0) {
          accumulateLocal(idx, &cachedColor0, contribVec.xyz);
        } else if (idx == cachedPixel1) {
          accumulateLocal(idx, &cachedColor1, contribVec.xyz);
        } else {
          if (cachedPixel1 != 0xffffffffu) { addDensity(cachedPixel1, cachedColor1); }
          cachedPixel1 = cachedPixel0;
          cachedColor1 = cachedColor0;
          cachedPixel0 = idx;
          cachedColor0 = contribVec.xyz;
        }
        ` : 'addDensity(idx, contribVec.xyz);'}
      }${record ? ' else { writeRecordedVisit(recordBase, replayLength, 0xffffffffu, vec3<u32>(0u)); }' : ''}
      ${record ? 'replayLength += 1u;' : ''}
    }
    ${cacheOrbitDensity && !record ? `
    if (cachedPixel0 != 0xffffffffu) { addDensity(cachedPixel0, cachedColor0); }
    if (cachedPixel1 != 0xffffffffu) { addDensity(cachedPixel1, cachedColor1); }
    ` : ''}
    ${record ? 'trajectoryWords[recordBase] = replayLength;' : ''}`

    // customWGSLIteration を使って統一形式の WGSL カーネルを作る
    let wgsl
    let laneCode
    // 加算ごとに桁上がりを確かめる。上位ワードは 2^31 単位なので、32 bit の一周は 2 になる。
    const checkedDensity = `
fn addSum(idx: u32, sum: vec3<u32>) { addDensity(idx, sum); }
fn addDensity(idx: u32, contribution: vec3<u32>) {
  let r = atomicAdd(&acc[3u * idx], contribution.x);
  let g = atomicAdd(&acc[3u * idx + 1u], contribution.y);
  let b = atomicAdd(&acc[3u * idx + 2u], contribution.z);
  if (r > 0xffffffffu - contribution.x) { atomicAdd(&accHigh[3u * idx], 2u); }
  if (g > 0xffffffffu - contribution.y) { atomicAdd(&accHigh[3u * idx + 1u], 2u); }
  if (b > 0xffffffffu - contribution.z) { atomicAdd(&accHigh[3u * idx + 2u], 2u); }
}
`
    const laneBody = delta?.leaps ? `
${sampleCoordinates()}
  // 区間を飛ばす描画では、短い軌道を先に描き切るより、全部を同じ方法で進める方が速い。
  _ = &orbit; _ = &table; _ = &params;
  enqueue(sample);` : `
${sampleCoordinates()}
  ${testMainBulbs ? `if (insideMainBulbs(${points.high('c')})) { return; }` : ''}
${escapePass(`min(${SHORT_ORBIT_STEPS}u, iterationLimit)`)}
  // 短い軌道は脱出の選別と同じパスで投影する。未確定の軌道だけを列へ渡す。
  // Anti でも同じコードを残す。省くと標本座標の丸めがほかの経路と変わる。
  if (!escaped) { enqueue(sample); return; }
  if (u.mode != 0u) { return; }
${replay()}`

    // カスタム式が用意できたら、それを使うカーネルを組み立てる
    if (customWGSLIteration) {
      try {
        const createCode = (entryPoints, density = '') => `
struct Band { color: vec4<f32>, };
const MAX_BANDS: u32 = 16u;
struct Uniforms {
  width: u32, height: u32, maxIter: u32, samplesPerThread: u32, contrib: u32,
  bandCount: u32, invocations: u32, invocationOffset: u32, seed: u32, mode: u32,
  padding: u32,
  centerX: f32, centerY: f32, zoom: f32,
  z0x: f32, z0y: f32,
  escapeRadius: f32,
  coordinateMask: u32,
  juliaCr: f32,
  juliaCi: f32,
  samplingCenterX: f32, samplingCenterY: f32, samplingZoom: f32, samplingHeight: f32,
  invocationEnd: u32,
  sampleOffsetLow: u32, sampleOffsetHigh: u32,${pairedProgram ? PAIRED_UNIFORMS : ''}
};
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(4) var<uniform> bands: array<Band, MAX_BANDS>;
@group(0) @binding(5) var<uniform> bandContribs: array<vec4<u32>, MAX_BANDS>;
${BUDDHA_HISTOGRAM_WGSL}
${density}

${cacheOrbitDensity ? `
fn accumulateLocal(idx: u32, sum: ptr<function, vec3<u32>>, contribution: vec3<u32>) {
  if (any((*sum) > vec3<u32>(0xffffffffu) - contribution)) {
    addSum(idx, *sum);
    *sum = vec3<u32>(0u);
  }
  *sum = (*sum) + contribution;
}
` : ''}

${params.palette?.gradient === true ? `
fn gradientContribution(bi: u32, frac: f32) -> vec4<u32> {
  if (all(bands[bi].color.rgb == vec3<f32>(0.0))) { return vec4<u32>(0u); }
  var start = 0.0;
  if (bi > 0u) { start = bands[bi - 1u].color.a; }
  let end = bands[bi].color.a;
  var t = 0.0;
  if (end > start) { t = clamp((frac - start) / (end - start), 0.0, 1.0); }
  let next = min(bi + 1u, u.bandCount - 1u);
  if (next == bi) { return bandContribs[bi]; }
  let color = mix(bands[bi].color.rgb, bands[next].color.rgb, t);
  return vec4<u32>(vec3<u32>(floor(color * f32(u.contrib) + vec3<f32>(0.5))), 0u);
}
` : ''}

fn colorAtStep(step: u32) -> vec4<u32> {
  let frac = f32(step) / f32(max(1u, u.maxIter));
  var bi = 0u;
  while (bi < u.bandCount && frac >= bands[bi].color.a) { bi++; }
  bi = min(bi, u.bandCount - 1u);
  return ${params.palette?.gradient === true ? 'gradientContribution(bi, frac)' : 'bandContribs[bi]'};
}

${colorCount ? `
@group(0) @binding(11) var<storage, read_write> colorOutput: array<vec4<u32>>;
@group(0) @binding(12) var<uniform> stepColors: array<vec4<u32>, ${colorCount}>;
@compute @workgroup_size(64)
fn prepareColors(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < ${colorCount}u) { colorOutput[gid.x] = ${folded ? 'closedColor' : 'colorAtStep'}(gid.x); }
}
${folded ? `
// 閉じた軌道の点が、残りの反復で通るたびに加える色の合計。
fn closedColor(step: u32) -> vec4<u32> {
  if (step >= ${closedAt}u) { return vec4<u32>(0u); }
  let repeats = select(0u, (u.maxIter - 1u - step) / ${cycle[1] - cycle[0]}u, step >= ${cycle[0]}u);
  ${perTrajectory ? 'return colorAtStep(u.maxIter) * (repeats + 1u);' : `var sum = colorAtStep(step);
  for (var k = 1u; k <= repeats; k++) { sum += colorAtStep(step + k * ${cycle[1] - cycle[0]}u); }
  return sum;`}
}` : ''}

fn sampleColor(step: u32) -> vec4<u32> {
  if (step < ${colorCount}u) { return stepColors[step]; }
  return colorAtStep(step);
}` : 'fn sampleColor(step: u32) -> vec4<u32> { return colorAtStep(step); }'}

${historyRequirements.historySize ? orbitHistoryShader(historyRequirements.historySize, params.iterationFunction) : ''}
${extended ? '' : getCustomFunctionWgslHelpers(customWGSLIteration)}
${customWGSLIteration.seed && !extended ? CONVERGENCE_WGSL : ''}

fn mixSampleWord(input: u32) -> u32 {
  var value = (input ^ (input >> 16u)) * 0x21f0aaadu;
  value = (value ^ (value >> 15u)) * 0x735a2d97u;
  return value ^ (value >> 15u);
}

fn ${extended ? 'sampleWords(offset: u32) -> vec2<u32>' : 'samplePair(offset: u32) -> vec2<f32>'} {
  // CPU と同じ可逆な混合を使い、バッチ途中の下位語の桁上がりも反映する。
  let low = u.sampleOffsetLow + offset;
  let high = u.sampleOffsetHigh + select(0u, 1u, low < u.sampleOffsetLow);
  let streamKey = mixSampleWord(high ^ u.seed);
  let x = mixSampleWord(low ^ streamKey);
  let y = mixSampleWord(streamKey ^ x ^ 0x9e3779b9u);
  return ${extended ? 'vec2<u32>(x, y)' : 'vec2<f32>(f32(x), f32(y)) * (1.0 / 4294967296.0)'};
}

${testMainBulbs ? MAIN_BULBS_WGSL : ''}
${delta ? deltaBuddhabrotShader(delta, projection, { samplingRadius }) : pairedProgram ? pairedBuddhabrotShader(pairedProgram, projection, { samplingRadius, slots }) : `fn coordToIndex(x: f32, y: f32) -> vec2<f32> {
  let scale = u.zoom * f32(u.width);
  // CPU レンダラーと同じ座標変換を使う。横方向の表示幅は 4 / zoom
  let fx = ((${displayCoordinates.real}) - u.centerX) * scale / 4.0 + f32(u.width) / 2.0;
  let fy = (u.centerY - (${displayCoordinates.imag})) * scale / 4.0 + f32(u.height) / 2.0;
  return vec2<f32>(fx, fy);
}`}

${entryPoints}
`
        // 連続する描画の先頭では桁上がりを後から照合し、桁があふれる条件だけ加算ごとの確認へ切り替える。
        laneCode = (checked) => createCode(laneClassifyWgsl({ checked, capacity: laneCapacity, body: laneBody, points }) + laneShader({
          points,
          iteration: lanePrepared.iteration, setup: lanePrepared.setup, declarations: lanePrepared.declarations,
          convergence, seeded: !!customWGSLIteration.seed, anti: cacheOrbitDensity, perTrajectory, checked, capacity: laneCapacity,
          lockstep: !!(historyRequirements.historySize || slots),
          cycles: autonomous && !convergence && !customWGSLIteration.helpers && !historyRequirements.historySize &&
            !historyRequirements.zAt.length && !historyRequirements.zDelay.length,
          outsideOrbit, historyDeclarations, historyInitialize, historyBefore, historyAfter, historyReset, diskTest,
        }), laneDensityWgsl(checked) + (checked ? checkedDensity : ''))
        wgsl = createCode(`
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x + u.invocationOffset;
  if (id >= min(u.invocations, u.invocationEnd)) { return; }
${sampleCoordinates(closedAt ? `${closedAt}u` : undefined)}
    ${testMainBulbs ? `if (insideMainBulbs(${points.high('c')})) { return; }` : ''}
${escapePass('iterationLimit')}
	    if (!((escaped && u.mode == 0u) || (!escaped && u.mode == 1u))) { return; }
${replay(false, folded)}
}
`, checkedDensity)
      } catch (e) {
        console.warn('buddhabrotWebGPU: failed to assemble custom WGSL kernel', e)
        // 必要な binding だけ定義した安全なフォールバックカーネルを使う。
        // これで `wgsl` が未定義にならず、安全にパイプラインを作成できる。
        wgsl = `struct Band { color: vec4<f32>, };
struct Uniforms { width: u32, height: u32, maxIter: u32, samplesPerThread: u32, contrib: u32, bandCount: u32, invocations: u32, invocationOffset: u32, seed: u32, mode: u32, padding: u32, centerX: f32, centerY: f32, zoom: f32, z0x: f32, z0y: f32, escapeRadius: f32 };
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(4) var<uniform> bands: array<Band>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  return;
}
`
      }
    }

    // 減速時だけ別のエントリーポイントをコンパイルする。脱出、反復、色、座標は通常の高速描画と共用する。
    const createPlaybackCode = () => `${wgsl}
@group(0) @binding(13) var<storage, read_write> trajectoryWords: array<u32>;
@group(0) @binding(14) var<storage, read> playbackVisits: array<vec4<u32>>;
@group(0) @binding(15) var<storage, read_write> presentedDensity: array<vec4<f32>>;
${BUDDHA_WIDE_DENSITY_WGSL}

fn writeRecordedVisit(base: u32, step: u32, pixel: u32, color: vec3<u32>) {
  let start = base + 1u + 4u * step;
  trajectoryWords[start] = pixel;
  trajectoryWords[start + 1u] = color.x;
  trajectoryWords[start + 2u] = color.y;
  trajectoryWords[start + 3u] = color.z;
}

@compute @workgroup_size(64)
fn recordTrajectory(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= u.invocations) { return; }
  let recordBase = id * (1u + 4u * (u.maxIter + 1u));
  trajectoryWords[recordBase] = 0u;
${sampleCoordinates()}
    ${testMainBulbs ? `if (insideMainBulbs(${points.high('c')})) { return; }` : ''}
${escapePass('iterationLimit')}
    if (!((escaped && u.mode == 0u) || (!escaped && u.mode == 1u))) { return; }
${replay(true)}
}

@compute @workgroup_size(64)
fn depositTrajectoryVisits(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= u.invocations) { return; }
  let visit = playbackVisits[gid.x];
  addDensity(visit.x, visit.yzw);
}

@compute @workgroup_size(64)
fn readTrajectoryDensity(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= u.invocations) { return; }
  let pixel = playbackVisits[gid.x].x;
  presentedDensity[gid.x] = vec4<f32>(
    histogramToFloat(atomicLoad(&acc[3u * pixel + 0u]), atomicLoad(&accHigh[3u * pixel + 0u])) / ${QUANT_SCALE}.0,
    histogramToFloat(atomicLoad(&acc[3u * pixel + 1u]), atomicLoad(&accHigh[3u * pixel + 1u])) / ${QUANT_SCALE}.0,
    histogramToFloat(atomicLoad(&acc[3u * pixel + 2u]), atomicLoad(&accHigh[3u * pixel + 2u])) / ${QUANT_SCALE}.0, 0.0);
}
`

    // CPU 側の寄与量を量子化する
    const cpuContrib = 1.2
    const contribInt = Math.max(1, Math.round(cpuContrib * QUANT_SCALE))

    // 再利用可能な u32 の uniform view を作る。
    // samplesPerThread と invocationOffset はバッチごとに更新する。
    const modeVal = params.mode === 'antibuddha' || params.mode === 'anti' ? 1 : 0
    const u32view = new Uint32Array(10)
    u32view[0] = width
    u32view[1] = height
    u32view[2] = this.maxIter
    // u32view[3] = samplesPerThread（バッチごとに設定）
    u32view[4] = contribInt
    u32view[5] = bandCount
    u32view[6] = invocations
    // u32view[7] = invocationOffset（チャンクごとに設定）
    u32view[8] = params.sampleSeed ?? randomSampleSeed()
    u32view[9] = modeVal
    // まず固定部分の u32 を書き込む
    device.queue.writeBuffer(uniformBuf, 0, u32view.buffer, 0, u32view.byteLength)
    const f32view = new Float32Array([params.center?.x ?? 0.0, 0 - (params.center?.y ?? 0), Math.min(params.zoom ?? 1.0, 1e30)])
    // centerX, centerY, zoom を byte offset 44 から書き込む
    device.queue.writeBuffer(uniformBuf, 44, f32view.buffer, 0, f32view.byteLength)
    // 必要なら z0 を center/zoom の後ろへ書き込む
    const z0x = params.z0Real !== undefined ? params.z0Real : 0.0
    const z0y = params.z0Imag ?? 0
    const z0view = new Float32Array([z0x, z0y])
    device.queue.writeBuffer(uniformBuf, 56, z0view.buffer, 0, z0view.byteLength)
    // escapeRadius を offset 64 に書き込む
    const erView = new Float32Array([params.escapeRadius !== undefined ? params.escapeRadius : 4.0])
    device.queue.writeBuffer(uniformBuf, 64, erView.buffer, 0, erView.byteLength)
    const isJulia = fractalType === 'julia' || fractalType === 'julia-custom'
    const coordinateMaskView = new Uint32Array([coordinateMask(isJulia, params)])
    device.queue.writeBuffer(uniformBuf, 68, coordinateMaskView.buffer, 0, coordinateMaskView.byteLength)
    const juliaView = new Float32Array([params.juliaRe ?? 0, params.juliaIm ?? 0])
    device.queue.writeBuffer(uniformBuf, 72, juliaView.buffer, 0, juliaView.byteLength)
    // サンプル座標はオフセット44の表示変換とは独立している。
    const samplingCenter = params.samplingCenter || params.center
    const samplingView = new Float32Array([
      samplingCenter?.x ?? 0.0,
      0 - (samplingCenter?.y ?? 0),
      params.samplingZoom || params.zoom || 1.0,
      params.samplingAspect === undefined ? height : params.samplingAspect * width,
    ])
    device.queue.writeBuffer(uniformBuf, 80, samplingView.buffer, 0, samplingView.byteLength)
    if (pairedProgram) device.queue.writeBuffer(uniformBuf, PAIRED_UNIFORM_OFFSET, pairedUniformData(params, { width, height }))

    // Mandelbrot 以外でも反復式を WGSL 化できるなら GPU 経路を使う。
    // 変換できない式だけは、上位で CPU フォールバックできるよう例外にする。
    if (!customIterationSupported) {
      throw new Error(`GPU iteration kernel is not available for fractalType='${fractalType}'`)
    }

    // band 情報を書き込む前に、重みと累積値を JS 側で正規化する。
    // 黒 band も CPU 側の挙動に合わせて残し、空白帯の表現を維持する。
    let normalizedBands = bands.map((b) => ({
      r: b.color?.[0] || 0,
      g: b.color?.[1] || 0,
      b: b.color?.[2] || 0,
      weight: typeof b.weight === 'number' ? b.weight : typeof b.ratio === 'number' ? b.ratio : null,
      cum: typeof b.cum === 'number' ? b.cum : null,
    }))

    // 結果が空になった場合は元の band 一覧へ戻す
    if (normalizedBands.length === 0) {
      normalizedBands = bands.map((b) => ({
        r: b.color?.[0] || 0,
        g: b.color?.[1] || 0,
        b: b.color?.[2] || 0,
        weight: typeof b.weight === 'number' ? b.weight : typeof b.ratio === 'number' ? b.ratio : null,
        cum: typeof b.cum === 'number' ? b.cum : null,
      }))
    }

    // 重み配列を決める。weight を優先し、無ければ cum 差分、それも無ければ均等配分にする
    const weights = new Array(normalizedBands.length).fill(0)
    let haveWeights = false
    for (let i = 0; i < normalizedBands.length; ++i) {
      if (typeof normalizedBands[i].weight === 'number') {
        weights[i] = Math.max(0, normalizedBands[i].weight)
        haveWeights = true
      }
    }
    if (!haveWeights) {
      // cum から導けるか試す
      let haveCum = true
      for (let i = 0; i < normalizedBands.length; ++i) {
        if (normalizedBands[i].cum == null) {
          haveCum = false
          break
        }
      }
      if (haveCum) {
        // 差分を重みに変換する
        let prev = 0
        for (let i = 0; i < normalizedBands.length; ++i) {
          const cur = Math.max(0, normalizedBands[i].cum || 0)
          weights[i] = Math.max(0, cur - prev)
          prev = cur
        }
      } else {
        // 均等配分
        for (let i = 0; i < normalizedBands.length; ++i) weights[i] = 1
      }
    }

    // 累積比率へ正規化する
    let totalW = 0
    for (const w of weights) totalW += Math.max(0, w)
    if (totalW <= 0) totalW = normalizedBands.length
    const cums = new Array(weights.length)
    let acc = 0
    for (let i = 0; i < weights.length; ++i) {
      acc += Math.max(0, weights[i])
      cums[i] = acc / totalW
    }

    // 常に MAX_BANDS 分を確保し、未使用分は 0 で埋める
    const bandData = new Float32Array(MAX_BANDS * 4)
    for (let i = 0; i < MAX_BANDS; ++i) {
      if (i < normalizedBands.length) {
        bandData[i * 4 + 0] = Number(normalizedBands[i].r) || 0.0
        bandData[i * 4 + 1] = Number(normalizedBands[i].g) || 0.0
        bandData[i * 4 + 2] = Number(normalizedBands[i].b) || 0.0
        bandData[i * 4 + 3] = Number(cums[i]) || 0.0
      } else {
        bandData[i * 4 + 0] = 0.0
        bandData[i * 4 + 1] = 0.0
        bandData[i * 4 + 2] = 0.0
        bandData[i * 4 + 3] = 0.0
      }
    }
    device.queue.writeBuffer(bandBuf, 0, bandData.buffer, 0, bandData.byteLength)

    // シェーダー内で float→u32 変換しないよう、band ごとの整数寄与量を先に作る
    const bandContribs = new Uint32Array(MAX_BANDS * 4)
    for (let i = 0; i < MAX_BANDS; ++i) {
      if (i < normalizedBands.length) {
        const r = Math.round((bandData[i * 4 + 0] || 0.0) * contribInt)
        const g = Math.round((bandData[i * 4 + 1] || 0.0) * contribInt)
        const b = Math.round((bandData[i * 4 + 2] || 0.0) * contribInt)
        bandContribs[i * 4 + 0] = r
        bandContribs[i * 4 + 1] = g
        bandContribs[i * 4 + 2] = b
        bandContribs[i * 4 + 3] = 0
      } else {
        bandContribs[i * 4 + 0] = 0
        bandContribs[i * 4 + 1] = 0
        bandContribs[i * 4 + 2] = 0
        bandContribs[i * 4 + 3] = 0
      }
    }
    device.queue.writeBuffer(bandContribBuf, 0, bandContribs.buffer, 0, bandContribs.byteLength)

    // CPU で画像大のゼロ配列を確保・転送せず、GPU 上でクリアする。
    const zeroEncoder = device.createCommandEncoder()
    for (const buffer of histogram) zeroEncoder.clearBuffer(buffer)
    device.queue.submit([zeroEncoder.finish()])

    // 次元ごとの最大 compute workgroup 数を取得する
    const maxPerDim = device.limits?.maxComputeWorkgroupsPerDimension || 65535
    const maxPerDimSafe = Math.max(1, maxPerDim)

    // iOS の WebGPU 実装では、1 invocation で複数 sample を連続処理すると
    // maxIter が大きい場合に GPU の実行時間上限を超え、結果が全 0 のまま
    // 完了扱いになることがある。各 invocation は常に 1 sample に限定し、
    // sample 数が多いときはホスト側で複数 batch に分ける。
    // 各 batch の総 sample 数を invocation 数以下にして、GPU 実行時間を
    // 抑える。最後の batch も余分な sample を実行しない。
    const MAX_SAMPLES_PER_THREAD = 1
    const MAX_SAMPLES_PER_BATCH = Math.max(1, invocations)

    // 連続描画と対話描画ではヒストグラムを CPU の密度に移してクリアする。
    // 有限描画のプレビューでは読み取りだけを行う。整数の累計を保ち、Float32 の加算回数によって最終密度が変化するのを防ぐ。
    const accumulateDensity = continuous || params.interactive
    let hasReadDensity = false
    let lanes = null
    // 照合に失敗したときは、最後にヒストグラムを消した時点の標本番号からやり直す。
    let epoch = { offset: 0, remaining: totalSamples }
    const clearHistogram = (encoder) => {
      for (const buffer of histogram) encoder.clearBuffer(buffer)
      lanes?.clear(encoder)
      epoch = { offset: sampleOffset, remaining: samplesRemaining }
    }
    const readDensity = async ({ keep = false, playback = false, base = null } = {}) => {
      const clear = accumulateDensity && !keep
      const replace = playback || !accumulateDensity || !hasReadDensity
      if (densityReadback) {
        let buffer = params.reusePipelines && this._animationReadback?.device === device &&
          this._animationReadback.size === bufSize ? this._animationReadback.buffer : null
        if (!buffer) {
          if (params.reusePipelines) this._animationReadback?.buffer.destroy()
          buffer = device.createBuffer({ size: bufSize,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
          if (params.reusePipelines) this._animationReadback = { device, size: bufSize, buffer }
        }
        try {
          const encoder = device.createCommandEncoder()
          densityReadback.encode(encoder)
          encoder.copyBufferToBuffer(densityReadback.output, 0, buffer, 0, bufSize)
          if (clear) clearHistogram(encoder)
          device.queue.submit([encoder.finish()])
          await buffer.mapAsync(GPUMapMode.READ)
          if (this._abortPromise !== request) return
          const values = new Float32Array(buffer.getMappedRange())
          for (const [ch, density] of [this.densityR, this.densityG, this.densityB].entries()) {
            const channel = values.subarray(ch * len, (ch + 1) * len)
            if (base) for (let i = 0; i < len; i++) density[i] = base[ch][i] + channel[i]
            else if (replace) density.set(channel)
            else for (let i = 0; i < len; i++) density[i] += channel[i]
          }
          hasReadDensity = true
          buffer.unmap()
        } finally {
          if (buffer.mapState === 'mapped') buffer.unmap()
          if (!params.reusePipelines) buffer.destroy()
        }
        return
      }
      const buffers = Array.from({ length: 2 }, () => device.createBuffer({ size: bufSize,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }))
      try {
        const encoder = device.createCommandEncoder()
        histogram.forEach((source, word) => encoder.copyBufferToBuffer(source, 0, buffers[word], 0, bufSize))
        if (clear) clearHistogram(encoder)
        device.queue.submit([encoder.finish()])
        await Promise.all(buffers.map(buffer => buffer.mapAsync(GPUMapMode.READ)))
        if (this._abortPromise !== request) return
        const values = new Uint32Array(buffers[0].getMappedRange())
        const highs = new Uint32Array(buffers[1].getMappedRange())
        for (const [channel, density] of [this.densityR, this.densityG, this.densityB].entries()) {
          for (let i = 0; i < len; i++) {
            const offset = 3 * i + channel
            const value = (values[offset] + highs[offset] * 2147483648) / QUANT_SCALE
            density[i] = value + (base ? base[channel][i] : replace ? 0 : density[i])
          }
        }
        hasReadDensity = true
        for (const buffer of buffers) buffer.unmap()
      } finally { for (const buffer of buffers) buffer.destroy() }
    }
    const displayInterval = params.interactive ? 16 : BUDDHABROT_GPU_PREVIEW_INTERVAL_MS
    let lastDisplay = performance.now()
    let sampleOffset = 0
    const invocationEndAndOffset = new Uint32Array(3)
    let samplesRemaining = totalSamples
    let pendingSamples = 0
    let queuedBatches = 0
    let playback
    const completeAbortedPlayback = () => {
      if (this._abortPromise === request) this.onComplete({ densityMap: null, width, height, aborted: true })
    }
    // 待ち時間はCPUと同じく、前の同期描画が終わった時刻から数える。
    const waitPlayback = async last => {
      while (live() && this.renderDelay > 0) {
        const remaining = last + this.renderDelay - Date.now()
        if (remaining <= 0) return
        await new Promise(resolve => {
          const useFrame = this.renderDelay >= 16 && typeof requestAnimationFrame === 'function' && remaining < 30
          let handle
          const wake = () => {
            if (this._wakePlayback === wake) this._wakePlayback = null
            if (useFrame) cancelAnimationFrame(handle)
            else clearTimeout(handle)
            resolve()
          }
          this._wakePlayback = wake
          handle = useFrame ? requestAnimationFrame(wake) : setTimeout(wake, remaining)
        })
      }
    }
    const playSlowly = async () => {
      if (!playback) {
        device.pushErrorScope('validation')
        let error
        try {
          playback = createGpuOrbitPlayback(device, createPlaybackCode(), {
            uniforms: uniformBuf, uniformOffset: 24,
            histogramBindings: histogram.map((buffer, i) => ({ binding: i ? 8 : 1, resource: { buffer } })),
            bandBindings: [[4, bandBuf], [5, bandContribBuf], ...Object.entries(extraBuffers)]
              .map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } })),
            maxIter: u32view[2],
          })
        } finally {
          error = await device.popErrorScope()
        }
        if (error) throw new Error(error.message)
      }
      if (!live()) return
      // 連続描画の整数ヒストグラムは、減速中はクリアせず読み取る。過去の高速描画分だけを足す。
      let base = null
      let fullPresentation = sampleOffset > 0
      if (fullPresentation) {
        await readDensity()
        if (!live()) return
        if (accumulateDensity) base = [this.densityR.slice(), this.densityG.slice(), this.densityB.slice()]
      }
      const active = []
      const work = new Uint32Array(MAX_DEPOSIT_VISITS * ORBIT_VISIT_WORDS)
      const density = [this.densityR, this.densityG, this.densityB]
      let used = 0, last = 0, invisiblePasses = 0
      const visits = (pixel, r, g, b) => {
        work[used++] = pixel
        work[used++] = r
        work[used++] = g
        work[used++] = b
        if (used === work.length) {
          playback.deposit(work)
          used = 0
        }
      }
      const report = completed => {
        if (completed && live()) this.onProgress({ delta: completed, total: totalSamples })
      }
      while (live() && (samplesRemaining > 0 || active.length > 0)) {
        if (this.renderDelay === 0) {
          // 0へ戻しても未表示の点を失わない。登録済みの軌道を残り全部進めてから、高速サンプリングへ戻す。
          let completed = 0
          for (let steps = 0; active.length && live() && this.renderDelay === 0; steps++) {
            completed += advanceRecordedTrajectories(active, active.length, visits)
            if (steps % 64 === 63) {
              await Promise.race([device.queue.onSubmittedWorkDone(), request])
              await new Promise(resolve => setTimeout(resolve, 0))
            }
          }
          if (!live()) return
          if (used) playback.deposit(work.subarray(0, used))
          used = 0
          if (this.renderDelay !== 0) {
            // 途中で減速を戻した場合は同じ整数累計と軌道を保持して続行する。
            // 次の表示の前に全体を同期する。再び減速が続くので、GPUの整数累計は消さない。
            fullPresentation = true
            await readDensity({ playback: true, base, keep: true })
            report(completed)
            continue
          }
          await readDensity({ playback: true, base })
          report(completed)
          if (live() && completed) this.onChunk({ continuous })
          lastDisplay = performance.now()
          return
        }
        while (live() && this.renderDelay > 0 && active.length < this.renderPointBatchSize && samplesRemaining > 0) {
          const count = Math.min(samplesRemaining, playback.capacity, this.renderPointBatchSize - active.length)
          const tracks = await playback.record(count, sampleOffset)
          if (!live()) return
          samplesRemaining -= count
          sampleOffset += count
          active.push(...tracks)
          // 数十万反復などでは全軌道を保持すると巨大になる。描画を失敗させず既存のCPU経路へ戻す。
          const bytes = active.reduce((total, track) => total + track.words.byteLength, 0)
          if (bytes > 64 * 1024 * 1024) throw new Error('Buddhabrot active trajectories exceed the GPU playback memory budget')
          report(count - tracks.length)
        }
        if (!live()) return
        if (this.renderDelay === 0) continue
        if (!active.length) break
        const completed = advanceRecordedTrajectories(active, this.renderPointBatchSize, visits)
        if (used) {
          await waitPlayback(last)
          if (!live()) return
          const submitted = work.subarray(0, used)
          const updated = await playback.present(submitted)
          if (!live()) return
          // 画面全体ではなく、このステップで触れた画素だけ読み戻す。各画素の値はGPU上で先に合算済み。
          const indices = new Uint32Array(used / ORBIT_VISIT_WORDS)
          for (let i = 0; i < indices.length; i++) {
            const offset = i * ORBIT_VISIT_WORDS
            const pixel = submitted[offset]
            indices[i] = pixel
            for (let ch = 0; ch < density.length; ch++) density[ch][pixel] = updated[offset + ch] + (base?.[ch][pixel] ?? 0)
          }
          used = 0
          const chunk = { x: 0, y: 0, indices, presentationId: true, continuous }
          this.onChunk(chunk, fullPresentation ? undefined : [chunk])
          fullPresentation = false
          last = Date.now()
          invisiblePasses = 0
        } else if (++invisiblePasses % 64 === 0) {
          // 画面外の点には待ち時間を入れない。長い軌道でも入力・停止を受け付ける。
          await new Promise(resolve => setTimeout(resolve, 0))
        }
        report(completed)
      }
      if (live() && accumulateDensity) await readDensity({ playback: true, base })
    }

    // アニメーションのユニフォームは毎フレーム変わるが、シェーダー、ヒストグラム配置、キュー容量は通常共通。パイプラインとキューを再利用してフレームごとのコンパイルと確保を避ける。
    const samplingBuffers = [uniformBuf, bandBuf, bandContribBuf, ...histogram, ...Object.values(extraBuffers)]
    // 桁があふれると分かった条件では、次のフレームも最初から確認付きで描く。
    const createSampling = async (checked) => {
      const code = useLanes ? laneCode(checked) : wgsl
      device.pushErrorScope('validation')
      let created, validationError
      try {
        created = useLanes
          ? await createLanePipelines(device, code, { uniforms: uniformBuf, bands: [bandBuf, bandContribBuf], histogram,
              pixels: len, capacity: laneCapacity, paired: extended, flights: laneFlights, checked, colorCount, lockstep: !!(historyRequirements.historySize || slots), leaps: !!delta?.leaps, extra: extraBuffers })
          : createGpuSamplingPipelines(device, code, samplingBuffers, colorCount, extraBuffers)
      } finally {
        validationError = await device.popErrorScope()
      }
      if (validationError) {
        created.destroy()
        throw new Error(validationError.message)
      }
      return Object.assign(created, { device, code, buffers: samplingBuffers })
    }
    let sampling = this._animationSampling
    const matches = sampling?.device === device &&
      sampling.code === (useLanes ? laneCode(sampling.checked) : wgsl) &&
      (!useLanes || sampling.slots.length >= laneFlights) &&
      samplingBuffers.every((buffer, i) => buffer === sampling.buffers[i])
    if (!params.reusePipelines || !matches) {
      sampling?.destroy()
      this._animationSampling = null
      // 1軌道だけで桁の上限に近づく Anti では、やり直しがほぼ避けられない。初めから確認付きにし、すぐ停止しても画像を残す。
      const overflowsSoon = cacheOrbitDensity && this.maxIter * QUANT_SCALE * 4 >= 2 ** 31
      sampling = await createSampling(overflowsSoon)
      if (!this.running || this._abortPromise !== request) {
        sampling.destroy()
        return
      }
      if (params.reusePipelines) this._animationSampling = sampling
    }
    const prepareColors = () => {
      if (sampling.prepareColors) {
        const encoder = device.createCommandEncoder()
        const pass = encoder.beginComputePass()
        pass.setPipeline(sampling.prepareColors.pipeline)
        pass.setBindGroup(0, sampling.prepareColors.group)
        pass.dispatchWorkgroups(Math.ceil(colorCount / 64))
        pass.end()
        device.queue.submit([encoder.finish()])
      }
    }
    let measured = null
    let overflowed = false
    let blurred = 0, accepted = 0, settledSamples = 0
    // 2群まで先に投入し、完了の通知を待つ間も GPU を空けない。戻り値は、描けたら 'drawn'、最初からやり直すなら 'restart'、中断されたら 'stopped'。
    const runLanes = async () => {
      let done = 0
      const flights = []
      const free = [...lanes.slots]
      const submit = () => {
        const planned = planLaneGroup({ pixels: len, capacity: lanes.capacity, maxGroups, interactive: params.interactive, measured })
        const size = Math.min(samplesRemaining, planned)
        const slot = free.pop()
        u32view[6] = size
        device.queue.writeBuffer(uniformBuf, 0, u32view)
        invocationEndAndOffset[0] = size
        invocationEndAndOffset[1] = sampleOffset
        invocationEndAndOffset[2] = Math.floor(sampleOffset / 0x100000000)
        device.queue.writeBuffer(uniformBuf, 96, invocationEndAndOffset)
        const flight = { slot, size, result: lanes.start(slot, size) }
        // 停止後に読まないまま捨てる結果の失敗を、未処理の例外にしない。
        flight.result.catch(() => {})
        flights.push(flight)
        sampleOffset += size
        samplesRemaining -= size
      }
      const settle = async (stopping) => {
        // 停止時は残りの軌道を続けず、描けた標本だけを完了として数える。
        const flight = flights[0]
        let words = await (stopping ? flight.result : Promise.race([flight.result, request]))
        if (words === 'abort') return null
        const failed = words.invalid || words.overflow
        if (!failed && words.remaining && !stopping) {
          flight.result = lanes.resume(flight.slot, words)
          return settle(stopping)
        }
        flights.shift()
        free.push(flight.slot)
        return { size: flight.size - (stopping ? words.remaining : 0), queued: words.queued, failed, invalid: words.invalid, blurred: words.blurred, accepted: words.accepted + words.settled }
      }
      const restart = async (group) => {
        const unsettled = group.size + flights.reduce((sum, { size }) => sum + size, 0)
        while (flights.length) await flights.shift().result
        const reported = sampleOffset - epoch.offset - unsettled
        if (reported > 0) this.onProgress({ delta: -reported, total: totalSamples })
        sampleOffset = epoch.offset
        samplesRemaining = epoch.remaining
        const encoder = device.createCommandEncoder()
        clearHistogram(encoder)
        device.queue.submit([encoder.finish()])
        if (group.invalid) {
          sampling.destroy()
          sampling = null
          sampling = await createSampling(true)
          if (params.reusePipelines) this._animationSampling = sampling
          prepareColors()
          lanes = sampling
        } else {
          // 以後は全標本が長い軌道でも収まる大きさに固定し、やり直しを繰り返さない。
          measured = null
          overflowed = true
        }
      }
      while (live()) {
        const due = (continuous || params.interactive || !params.reusePipelines) && done &&
          performance.now() - lastDisplay >= displayInterval
        while (free.length && samplesRemaining > 0 && !due && this.renderDelay === 0 && (!params.interactive || !flights.length)) submit()
        if (!flights.length) return 'drawn'
        const group = await settle(false)
        if (!group || !live()) break
        if (group.failed) {
          await restart(group)
          return 'restart'
        }
        blurred += group.blurred
        accepted += group.accepted
        // 桁が足りずに位置を決められない軌道がごく一部なら、混沌とした軌道の丸めと見分けがつかない。
        if (blurred > 8 && blurred * 64 > accepted) {
          while (flights.length) await flights.shift().result
          this.onProgress({ delta: -settledSamples, total: totalSamples })
          throw new Error('Too many trajectories lost their distance to the reference orbit')
        }
        settledSamples += group.size
        if (!overflowed) measured = { samples: group.size, queued: group.queued }
        done += group.size
        this.onProgress({ delta: group.size, total: totalSamples })
      }
      if (this._abortPromise !== request) {
        // 次の描画が始まっている。この描画の列を読み終えてから手放す。
        await Promise.allSettled(flights.map(({ result }) => result))
        return 'stopped'
      }
      this.running = false
      let finished = 0
      try {
        let failed = false
        while (flights.length) {
          const group = await settle(true)
          failed ||= group.failed
          finished += group.size
        }
        if (failed) finished = 0
        else await readDensity()
        this.onProgress({ delta: finished, total: totalSamples })
      } catch (error) {
        console.warn('buddhabrotWebGPU: failed to read back density on abort:', error?.message ?? error)
      }
      return 'stopped'
    }
    try {
      prepareColors()
      if (useLanes) lanes = sampling
      while (samplesRemaining > 0 && live()) {
        if (this.renderDelay > 0 && !pendingSamples) {
          await playSlowly()
          if (!live()) {
            completeAbortedPlayback()
            return
          }
          lanes?.rebase()
          continue
        }
        if (lanes) {
          const outcome = await runLanes()
          if (outcome === 'stopped') {
            if (this._abortPromise === request) this.onComplete({ densityMap: null, width, height, aborted: true })
            return
          }
          if (outcome === 'drawn' && samplesRemaining > 0 && this.renderDelay === 0 && live()) {
            await readDensity()
            this.onChunk({ continuous })
            lastDisplay = performance.now()
          }
          continue
        }
        // このバッチで処理するサンプル数を決める
        const samplesThisBatch = Math.min(samplesRemaining, invocations * MAX_SAMPLES_PER_THREAD, MAX_SAMPLES_PER_BATCH)
        const invocationsThisBatch = Math.min(invocations, samplesThisBatch)
        const samplesPerThreadThis = Math.max(1, Math.ceil(samplesThisBatch / invocationsThisBatch))

        // このバッチ用の samplesPerThread とサンプル番号を設定する
        u32view[3] = samplesPerThreadThis
        u32view[6] = invocationsThisBatch
        invocationEndAndOffset[1] = sampleOffset
        invocationEndAndOffset[2] = Math.floor(sampleOffset / 0x100000000)
        // 更新分だけ uniform に反映する
        device.queue.writeBuffer(uniformBuf, 0, u32view.buffer, 0, u32view.byteLength)

        // workgroup が上限を超える場合は分割して dispatch する
        let remaining = invocationsThisBatch
        let invocationOffset = 0
        while (remaining > 0) {
          const thisChunk = Math.min(remaining, maxPerDimSafe * 64)
          const encoder = device.createCommandEncoder()
          const offView = new Uint32Array([invocationOffset])
          device.queue.writeBuffer(uniformBuf, 4 * 7, offView.buffer, 0, 4)
          invocationEndAndOffset[0] = invocationOffset + thisChunk
          device.queue.writeBuffer(uniformBuf, 96, invocationEndAndOffset)
          const pass = encoder.beginComputePass()
          pass.setPipeline(sampling.main.pipeline)
          pass.setBindGroup(0, sampling.main.group)
          pass.dispatchWorkgroups(Math.ceil(thisChunk / 64))
          pass.end()
          device.queue.submit([encoder.finish()])

          remaining -= thisChunk
          invocationOffset += thisChunk
        }

        pendingSamples += samplesThisBatch
        sampleOffset += samplesThisBatch
        queuedBatches++
        // writeBuffer と submit はキューの順で実行される。待機量に上限を設け、投入ごとの応答待ちを避けながら停止操作に応じる。
        if (queuedBatches < completionBatchCount && samplesRemaining > samplesThisBatch) {
          samplesRemaining -= samplesThisBatch
          continue
        }

        // このグループの完了後に進捗を通知する。バッチ間のユニフォーム書き込みと投入の順序はキューが保証する。
        if (device.queue && typeof device.queue.onSubmittedWorkDone === 'function') {
          // GPU 完了待ちと abort を競合させ、stop() で中断できるようにする
          const waitRes = await Promise.race([device.queue.onSubmittedWorkDone(), this._abortPromise])
          if (waitRes === 'abort' || !this.running) {
            this.running = false
            // ここまでにたまった密度だけでも読み戻し、画面が空白にならないようにする
            try {
              await readDensity()
              // バッチの全投入後に読み戻しを予約するため、マッピングの成功時には対象サンプルの処理が終わっている。
              this.onProgress({ delta: pendingSamples, total: totalSamples })
            } catch (abortReadErr) {
              console.warn(
                'buddhabrotWebGPU: failed to read back density on abort:',
                abortReadErr?.message ? abortReadErr.message : abortReadErr,
              )
            }
            this.onComplete({
              densityMap: null,
              width: this.width,
              height: this.height,
              aborted: true,
            })
            return
          }
        }

        // このバッチで実際に処理したサンプル数を反映する
        samplesRemaining -= samplesThisBatch
        this.onProgress({ delta: pendingSamples, total: totalSamples })
        pendingSamples = 0
        queuedBatches = 0
        if ((continuous || params.interactive || !params.reusePipelines) &&
          performance.now() - lastDisplay >= displayInterval) {
          await readDensity()
          this.onChunk({ continuous })
          lastDisplay = performance.now()
        }
      }
      await readDensity()
    } finally {
      // 停止・読み戻しのエラーも対象。取り消した描画や次世代の描画に GPU のキュー ID を引き継がない。
      playback?.destroy()
      if (!params.reusePipelines) sampling?.destroy()
    }

    return
  }

  initGpu() {
    // 準備したデバイスは一つの描画処理に渡す。停止後も投入済みの命令が残り得るため、次のジョブには別のデバイスとキューを使う。
    const device = preparedDevice
    preparedDevice = undefined
    return device || requestBuddhabrotDevice()
  }

  // start は BuddhabrotRunner.start とほぼ同じ引数を受け取る
  async start(params = {}) {
    if (this.running) return
    this.running = true
    // stop() で待機中バッチを中断できるよう abort Promise を初期化する
    this._abortPromise = new Promise((resolve) => {
      this._abortResolve = resolve
    })
    this.maxIter = Math.min(MAX_SAMPLE_ITERATIONS, params.maxIter ?? this.maxIter)
    this.samples = params.samples ?? this.samples
    this.setRenderSpeed(params.renderDelay ?? this.renderDelay)
    this.setRenderPointBatchSize(params.renderPointBatchSize ?? this.renderPointBatchSize)
    this.width = params.width || this.width
    this.height = params.height || this.height
    params = closeSamples({ ...params, maxIter: this.maxIter, width: this.width, height: this.height })

    const total = Math.max(0, this.width * this.height)
    for (const key of ['densityR', 'densityG', 'densityB']) {
      if (this[key]?.length === total) this[key].fill(0)
      else this[key] = new Float32Array(total)
    }

    // ここではまず最小構成の GPU 経路を用意し、
    // 必要に応じて CPU フォールバックも扱えるようにしている。

    // brightness / gamma を反映し、後段の描画で正しい値を使えるようにする
    if (typeof params.brightness === 'number') this.brightness = params.brightness
    if (typeof params.gamma === 'number') this.gamma = params.gamma

    const request = this._abortPromise
    const isCurrent = () => this.running && this._abortPromise === request
    try {
      // 組の精度でも差分でも計算できない式は、固定小数点で確かめる Worker に任せる。
      const settings = { ...params, maxIter: this.maxIter }
      // 軌道が閉じる式も、深い画角では数反復で済む Worker の方がずっと速い。
      const supported = !(params.fixedView || params.fixedSampling) || (!params.closed && canExtendBuddhabrot(settings, this.width))
      let device = params.gpu && supported ? await this.devicePromise : null
      if (!isCurrent()) return
      if (device) {
        // 必要な storage buffer をこの device が束縛できるか確認する
        const bufSize = this.width * this.height * 12
        const curMax = device.limits?.maxStorageBufferBindingSize || 0
        if (bufSize > curMax) {
          console.warn(
            `buddhabrotWebGPU.start: required bufSize=${bufSize} > device limit=${curMax}, attempting to request device with higher limit`,
          )
          try {
            const adapter = await navigator.gpu.requestAdapter({
              powerPreference: 'high-performance',
            })
            if (adapter) {
              const requested = bufSize
              const newDevice = await adapter.requestDevice({
                requiredLimits: { maxStorageBufferBindingSize: requested, maxBufferSize: Math.max(requested, device.limits?.maxBufferSize || 0) },
              })
              if (newDevice) {
                device = newDevice
                // 次回以降も再利用できるよう devicePromise を更新する
                this.devicePromise = Promise.resolve(device)
              }
            }
          } catch (e) {
            console.warn(
              'buddhabrotWebGPU.start: failed to request device with larger storage buffer limit',
              e?.message ? e.message : e,
            )
          }
        }

        if (!isCurrent()) return
        this.onProgress({ delta: 0, total: this.samples })
        try {
          await this._startGpu(params, device)
          if (isCurrent()) {
            this.running = false
            this.onComplete({ densityMap: null, width: this.width, height: this.height })
          }
          return
        } catch (error) {
          console.warn('Buddhabrot WebGPU failed; retrying on the CPU:', error)
        }
      }

      const { BuddhabrotRunner } = await import('./buddhabrot.mjs')
      if (!isCurrent()) return
      const syncDensity = () => {
        this.densityR = cpu.densityR
        this.densityG = cpu.densityG
        this.densityB = cpu.densityB
      }
      const cpu = new BuddhabrotRunner({
        workerCount: Math.max(1, navigator.hardwareConcurrency || 4),
        width: this.width,
        height: this.height,
        maxIter: this.maxIter,
        samples: this.samples,
        onProgress: (progress) => {
          if (isCurrent()) this.onProgress(progress)
        },
        onChunk: (chunk, chunks) => {
          if (!isCurrent()) return
          syncDensity()
          this.onChunk?.(chunk, chunks)
        },
        onComplete: (result) => {
          if (!isCurrent()) return
          syncDensity()
          cpu.terminate()
          this._cpuRunner = null
          this.running = false
          this.onComplete({ ...result, densityMap: null })
        },
      })
      this._cpuRunner = cpu
      this.onProgress({ delta: 0, total: this.samples, cpuFallback: true })
      // CPU ランナーは表示に使う密度をすでに合算している。
      const started = cpu.start({ ...params, renderDelay: this.renderDelay, renderPointBatchSize: this.renderPointBatchSize })
      syncDensity()
      await started
    } catch (error) {
      if (!isCurrent()) return
      this.stop()
      const message = error?.message ?? String(error)
      console.warn('Buddhabrot rendering failed:', message)
      this.onComplete({ densityMap: null, width: this.width, height: this.height, error: message })
    }
  }

  // アニメーション専用の描画処理。start() と読み戻しが終わってから呼ぶ。
  dispose() {
    this.stop()
    this._animationSampling?.destroy()
    this._animationSampling = null
    this._animationReadback?.buffer.destroy()
    this._animationReadback = null
    for (const value of Object.values(this._cachedBuffers || {})) {
      if (Array.isArray(value)) for (const buffer of value) buffer?.destroy?.()
      else value?.destroy?.()
    }
    this._cachedBuffers = null
  }

  stop() {
    // running=false にし、待機中バッチがすぐ中断できるよう abort を解決する
    this.running = false
    this._wakePlayback?.()
    this._cpuRunner?.terminate()
    this._cpuRunner = null
    try {
      if (this._abortResolve) {
        this._abortResolve('abort')
        // 二重呼び出しを避ける
        this._abortResolve = null
      }
    } catch (e) {
      console.warn('buddhabrotWebGPU.stop: failed to resolve abort promise', e)
    }
  }
}

// GPU で色変換を行い、3 本の float32 密度バッファを RGBA の ImageBitmap に変換する。
// 主にハイブリッド経路向けで、CPU 側で作った densityR/G/B を GPU で着色する。
export async function colorMapDensity({ rBuf, gBuf, bBuf, width, height, brightness = BUDDHA_DEFAULT_BRIGHTNESS, gamma = BUDDHA_DEFAULT_GAMMA }) {
  if (!navigator.gpu) {
    throw new Error('WebGPU not available')
  }
  const adapter = await navigator.gpu.requestAdapter()
  if (!adapter) throw new Error('No GPU adapter')
  const device = await adapter.requestDevice()

  const len = width * height
  // 入力バッファ: float32 を 3 * len 個並べる
  const inputSize = len * 3 * 4
  const inputBuffer = device.createBuffer({
    size: inputSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  })

  // 出力バッファ: RGBA8 を len ピクセル分
  const outputSize = len * 4
  const outputBuffer = device.createBuffer({
    size: outputSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  })

  // 入力を書き込むための staging buffer を作る
  const staging = device.createBuffer({
    size: inputSize,
    usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC,
  })
  await staging.mapAsync(GPUMapMode.WRITE)
  const map = staging.getMappedRange()
  const f32 = new Float32Array(map)
  // r, g, b を交互に並べてコピーする
  for (let i = 0; i < len; i++) {
    f32[i * 3] = rBuf[i] || 0
    f32[i * 3 + 1] = gBuf[i] || 0
    f32[i * 3 + 2] = bBuf[i] || 0
  }
  staging.unmap()

  // compute shader: float 3 要素を読み、u32 に詰めた RGBA8 を書く
  const shader = `
  struct Params { densityScale: f32, brightness: f32, gamma: f32, padding: f32, width: u32, height: u32 };
    @group(0) @binding(0) var<storage, read> inBuf: array<f32>;
    @group(0) @binding(1) var<storage, read_write> outBuf: array<u32>;
    @group(0) @binding(2) var<uniform> params: Params;

    fn toU32(r: f32, g: f32, b: f32) -> u32 {
      let ri = u32(clamp(r * 255.0, 0.0, 255.0));
      let gi = u32(clamp(g * 255.0, 0.0, 255.0));
      let bi = u32(clamp(b * 255.0, 0.0, 255.0));
      let ai = u32(255);
      return (ai << 24) | (bi << 16) | (gi << 8) | ri;
    }

    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      let idx = gid.x;
      let total = params.width * params.height;
      if (idx >= total) { return; }
      let base = idx * 3u;
      let rv = inBuf[base + 0u];
      let gv = inBuf[base + 1u];
      let bv = inBuf[base + 2u];
      let values = max(vec3<f32>(rv, gv, bv), vec3<f32>(0.0)) * params.densityScale * (params.brightness / ${BUDDHA_REFERENCE_BRIGHTNESS});
      // ゼロ付近を CPU の expm1 に合わせ、低ガンマ時の減算で淡い模様が失われるのを防ぐ。
      let shoulder = select(vec3<f32>(1.0) - exp(-values),
        values * (vec3<f32>(1.0) - values * 0.5 + values * values / 6.0),
        values < vec3<f32>(0.001));
      let mapped = pow(shoulder, vec3<f32>(params.gamma));
      let rn = mapped.r;
      let gn = mapped.g;
      let bn = mapped.b;
      outBuf[idx] = toU32(rn, gn, bn);
    }
  `

  const module = device.createShaderModule({ code: shader })
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  })

  // GPU、CPU、停止時に保持したフレームで同じ測光条件を使う。
  const densityScale = getDensityExposure(rBuf, gBuf, bBuf)
  const uniformData = new Float32Array([densityScale, brightness, gamma, 0])
  // 16 byte 境界に合わせつつ width / height も入れる
  const uniformBuffer = device.createBuffer({
    // Params は uniform address space で 16-byte alignment を持つ。
    // float 4 個に続く width / height も格納できるよう 32 bytes を確保する。
    size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  })
  device.queue.writeBuffer(uniformBuffer, 0, uniformData.buffer, 0, 16)
  // float 4 個の後ろへ width / height を u32 で書く
  const wh = new Uint32Array([width, height])
  device.queue.writeBuffer(uniformBuffer, 16, wh.buffer, 0, 8)

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: inputBuffer } },
      { binding: 1, resource: { buffer: outputBuffer } },
      { binding: 2, resource: { buffer: uniformBuffer } },
    ],
  })

  // staging から input へコピーし、compute pass を実行する
  const encoder = device.createCommandEncoder()
  encoder.copyBufferToBuffer(staging, 0, inputBuffer, 0, inputSize)
  const pass = encoder.beginComputePass()
  pass.setPipeline(pipeline)
  pass.setBindGroup(0, bindGroup)
  const workgroups = Math.ceil(len / 64)
  pass.dispatchWorkgroups(workgroups)
  pass.end()

  // 出力を読み出し用 buffer へコピーする
  const readBuffer = device.createBuffer({
    size: outputSize,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  })
  encoder.copyBufferToBuffer(outputBuffer, 0, readBuffer, 0, outputSize)
  device.queue.submit([encoder.finish()])

  await readBuffer.mapAsync(GPUMapMode.READ)
  const mapped = readBuffer.getMappedRange()
  // 読み出した byte 配列から ImageData を作る
  const rgba = new Uint8ClampedArray(mapped.slice(0))
  readBuffer.unmap()

  // ImageData から ImageBitmap を作る
  const imageData = new ImageData(rgba, width, height)
  const bitmap = await createImageBitmap(imageData)
  return bitmap
}
