/**
 * Based on bertbaron/mandelbrot by Bert Baron
 * Fractal Laboratory プロジェクトの一部。
 * Licensed under GPL-3.0.
 */

import { compileIterationFunction, isConvergenceIteration, usesIterationHistory } from './customFunctionParser.mjs'
import { needsDeepZoom, repeatOrbit } from './deepZoomRules.mjs'
import { periodSharingRadius, renderOrbitPeriod, uniformPeriod } from './orbitPeriod.mjs'
import { calculatePixelOrbitTrap, TRAP_MODE } from './orbitTrap.mjs'
import { OrbitReplay } from './orbitReplay.mjs'
import { convergenceLight, convergenceRgb, createOrbitTrapSupersampler } from './palette.js'
import { CONVERGED_FLAG, insideMainBulbs, coordinateMask } from './sharedCalculations.mjs'
import { WorkerContext } from './workerContext.mjs'

// ============================================================================
// 定数
// ============================================================================

// CPU 側のセンチネル値を WGSL 側とそろえる
const SAFE_SENTINEL = 1e20

const ITERATION_CONFIG = {
  IN_SET_INDEX: 2,
  ESCAPE_OFFSET: 4,
  MIN_ITER_FOR_SMOOTH: 3,
  SMOOTH_SCALE: 255,
  // signs[] 値: 0 = 未脱出, 1 = 同一象限で脱出, 2 = 異なる象限で脱出
  SIGN_NOT_ESCAPED: 0,
  SIGN_SAME_QUADRANT: 1,
  SIGN_DIFF_QUADRANT: 2,
}

function terminalSign(iter, real, imaginary, converged) {
  if (iter < ITERATION_CONFIG.ESCAPE_OFFSET) return ITERATION_CONFIG.SIGN_NOT_ESCAPED
  const quadrant = (real >= 0) === (imaginary >= 0)
    ? ITERATION_CONFIG.SIGN_SAME_QUADRANT
    : ITERATION_CONFIG.SIGN_DIFF_QUADRANT
  return quadrant | (converged ? CONVERGED_FLAG : 0)
}

const DEFAULT_FUNCTION = 'z^2 + c'
const DEFAULT_ESCAPE_RADIUS = 4.0
const DEFAULT_JULIA_PARAM = 0.0
const DEFAULT_Z0_COMPONENT = 0.0

// ============================================================================
// エラー処理ユーティリティ
// ============================================================================

const ErrorHelpers = {
  /**
   * エラーメッセージを文字列に整える
   */
  format(error) {
    return error?.message ? error.message : String(error)
  },

  /**
   * コンパイルエラーを記録する
   */
  logCompileError(error) {
    console.error('Failed to compile custom function:', this.format(error))
  },

  /**
   * エラーをメインスレッドへ通知する
   */
  sendError(message) {
    self.postMessage({ type: 'error', message })
  },
}

/**
 * 既定の Mandelbrot 反復関数を作る
 */
function createDefaultIterationFunction() {
  return (zReal, zImag, cReal, cImag) => {
    const zReal2 = zReal * zReal - zImag * zImag + cReal
    const zImag2 = 2 * zReal * zImag + cImag
    return [zReal2, zImag2]
  }
}

/**
 * ユーザー定義の反復関数を使うカスタムフラクタルレンダラー
 *
 * 任意の数式をコンパイルし、フラクタル描画に使います。
 */
export class MandelbrotCustom {
  /**
   * @param {WorkerContext} ctx - worker の実行コンテキスト
   */
  constructor(ctx) {
    this.ctx = ctx
    this.z0Real = DEFAULT_Z0_COMPONENT
    this.z0Imag = DEFAULT_Z0_COMPONENT
    this.coordinateMask = 3
    this.compiledFunction = null
    this.currentFunctionStr = null
  }

  /**
   * 描画タスクを処理する
   * @param {Object} task - 描画タスク
   * @returns {Promise<Object>} 描画結果
   */

  async process(task) {
    // 描画の状態を書き換える前に読み込み、待つ間に別のタスクが割り込んでも混ざらないようにする。
    const { CustomDeepZoom } = !task.longSample && needsDeepZoom(task) ? await import('./customDeepZoom.mjs') : {}
    this.tiaGpuUncertain = task.tiaGpuUncertain ?? null
    this.tiaGpuColorOnly = !!task.tiaGpuColorOnly
    this.max_iter = task.maxIter
    this.fractalType = task.fractalType || 'custom'
    this.coordinateMask = coordinateMask(task.fractalType === 'julia-custom', task)
    // 未固定成分だけを null にし、反復開始時に各サンプルの座標で補う。
    this.z0Real = this.coordinateMask & 4 ? null : (task.z0Real ?? DEFAULT_Z0_COMPONENT)
    this.z0Imag = this.coordinateMask & 8 ? null : (task.z0Imag ?? DEFAULT_Z0_COMPONENT)
    if (this.coordinateMask & 3) {
      this.juliaRe = task.juliaRe !== undefined ? task.juliaRe : DEFAULT_JULIA_PARAM
      this.juliaIm = task.juliaIm ?? DEFAULT_JULIA_PARAM
    }
    const w = task.w
    const h = task.h

    // 必要なら反復関数をコンパイルする
    const functionStr = task.iterationFunction || DEFAULT_FUNCTION
    const convergence = isConvergenceIteration(functionStr)
    // ニュートン写像では遠くに飛んだ点も根へ戻り得る。
    this.escapeRadius = convergence ? Infinity : (task.escapeRadius ?? DEFAULT_ESCAPE_RADIUS)
    if (functionStr !== this.currentFunctionStr) {
      this.currentFunctionStr = functionStr
      try {
        // 閉じた軌道を繰り返す式は、点を覚えて返せば写像を計算し直さずに済む。
        this.compiledFunction = task.closed
          ? repeatOrbit(compileIterationFunction(task.closed.formula), task.closed.cycle)
          : compileIterationFunction(functionStr)
        this.deepFormula = functionStr
      } catch (e) {
        ErrorHelpers.logCompileError(e)
        ErrorHelpers.sendError(ErrorHelpers.format(e))
        // 失敗時は既定の Mandelbrot 関数へ戻す
        this.compiledFunction = createDefaultIterationFunction()
        this.deepFormula = DEFAULT_FUNCTION
      }
    }

    // 長い反復は、参照に沿ってまとめて進める。
    if (task.longSample) return this.renderDeepSamples(task, task.longSample)

    const deep = CustomDeepZoom
      ? new CustomDeepZoom({ ...task, iterationFunction: this.deepFormula }, () => this.ctx.shouldStop(task.jobToken))
      : null
    // 反発的な周期にちょうど乗る式は、画素ごとに求めると丸めで周期から外れる。
    const cycle = task.periodRotation != null && !task.skipTopLeft && !task.periodGpuRgba && deep?.exactCycle()
    if (cycle) return { type: 'answer', task, ...uniformPeriod(task, cycle) }
    const shared = deep?.sharedOrbit()
    // 軌道が近くても周期の比較閾値をまたぐ可能性があるときは、画素ごとに判定する。
    if (shared && (task.periodRotation == null || periodSharingRadius(shared, task) > 1e-14))
      return this.uniformOrbit(task, deep, shared)
    if (task.periodRotation != null) return renderOrbitPeriod(task, this.ctx, this.compiledFunction, SAFE_SENTINEL, deep)
    if (deep) {
      if (!task.skipTopLeft && !task.convergenceSupersampling && deep.allInside()) return this.insideTile(task)
      const result = this.renderDeepSamples(task, (x, y) => deep.sample(x, y))
      if (task.tiaGpuColorOnly && this.tiaGpuUncertain) this.tiaGpuUncertain = this.tiaGpuUncertain.map((v, i) => v && result.values[i] > 3 ? 1 : 0)
      if (task.trapSpec) result.otData = this.deepTraps(task, deep)
      return result
    }

    // フレーム境界を虚数軸に変換し、反復と履歴はそのまま複素平面で扱う。
    const [left, screenTop] = task.frameTopLeft
    const [right, screenBottom] = task.frameBottomRight
    const frameTopLeftFloat = [left.toNumber(), 0 - screenTop.toNumber()]
    const frameBottomRightFloat = [right.toNumber(), 0 - screenBottom.toNumber()]
    const topLeftFloat = [
      frameTopLeftFloat[0] + (task.xOffset * (frameBottomRightFloat[0] - frameTopLeftFloat[0])) / task.frameWidth,
      frameTopLeftFloat[1] + (task.yOffset * (frameBottomRightFloat[1] - frameTopLeftFloat[1])) / task.frameHeight,
    ]
    const bottomRightFloat = [
      frameTopLeftFloat[0] + ((task.xOffset + w) * (frameBottomRightFloat[0] - frameTopLeftFloat[0])) / task.frameWidth,
      frameTopLeftFloat[1] +
        ((task.yOffset + h) * (frameBottomRightFloat[1] - frameTopLeftFloat[1])) / task.frameHeight,
    ]

    if (task.supersampling && task.convergenceSupersampling) {
      const rgba = this.calculateConvergenceColors(task, topLeftFloat, bottomRightFloat)
      return { type: 'answer', task, rgba }
    }

    const values = new Int32Array(w * h)
    const smooth = task.smooth ? new Uint8ClampedArray(w * h) : null
    const signs = new Int8Array(w * h)
    const zreal = new Float32Array(w * h)
    const zimag = new Float32Array(w * h)
    this._trapData = task.trapSpec ? new Float32Array(w * h) : null
    this._trapSpec = task.trapSpec
    // 単純な算術は記録する方が高コスト。スーパーサンプリングが無効なときだけ、高価な超越関数や履歴式の結果を再利用する。
    const replayWorthwhile =
      /\b(?:sin|cos|tan|sinh|cosh|tanh|exp|log|log10|sqrt|atanSqrt|zAt|zDelay|delayZ)\s*\(/i.test(functionStr)
    this._trapReplay =
      task.trapSpec && !task.supersampling && replayWorthwhile && !convergence
        ? new OrbitReplay(this.compiledFunction, task.maxIter, usesIterationHistory(functionStr))
        : null
    this._trapSkipTopLeft = task.skipTopLeft
    this.calculate(
      values,
      smooth,
      signs,
      zreal,
      zimag,
      w,
      h,
      topLeftFloat,
      bottomRightFloat,
      task.skipTopLeft,
      task.supersampling,
      task.jobToken,
    )

    // trapSpec を持つパレットのときだけ Orbit trap を計算する
    if (task.tiaGpuColorOnly && this.tiaGpuUncertain) {
      // TIA の非発散色は軌道平均に依存しない。GPU補正で必要な色だけ計算する。
      this.tiaGpuUncertain = this.tiaGpuUncertain.map((v, i) => v && values[i] > 3 ? 1 : 0)
    }
    let otData = null
    if (task.trapSpec) {
      otData = this._trapData
      this.calculateOrbitTraps(
        otData,
        w,
        h,
        topLeftFloat,
        bottomRightFloat,
        task.trapSpec,
        task.supersampling,
        task.jobToken,
      )
    }

    return {
      type: 'answer',
      task: task,
      values: values,
      smooth: smooth,
      signs: signs,
      zreal: zreal,
      zimag: zimag,
      otData: otData,
    }
  }

  // 全サンプルの軌道が配色の分解能内に収まる場合、軌道の集計を一度で済ませる。
  uniformOrbit(task, deep, orbit) {
    const count = task.w * task.h
    const one = { ...task, w: 1, h: 1, supersampling: 0 }
    if (task.periodRotation != null) {
      const sample = renderOrbitPeriod(one, this.ctx, null, Infinity, {
        direct(_x, _y, _unused, record) {
          for (let n = 0; n < orbit.length; n++) record(n, orbit[n][0], orbit[n][1])
          return [2]
        },
      })
      const rgba = new Uint8ClampedArray(count * 4)
      new Uint32Array(rgba.buffer).fill(new Uint32Array(sample.rgba.buffer)[0])
      const orbitPeriods = sample.orbitPeriods ? new Uint32Array(count).fill(sample.orbitPeriods[0]) : null
      return { type: 'answer', task, rgba, orbitPeriods }
    }
    let n = 0
    const trap = this.deepTraps(one, deep, () => () => orbit[++n] ?? [0, 0, true])
    return { ...this.insideTile(task), otData: new Float32Array(count).fill(trap[0]) }
  }

  insideTile(task) {
    const count = task.w * task.h
    return {
      type: 'answer', task, values: new Int32Array(count).fill(2), signs: new Int8Array(count),
      smooth: task.smooth ? new Uint8ClampedArray(count) : null,
      zreal: new Float32Array(count), zimag: new Float32Array(count),
    }
  }

  // 軌道トラップは途中の点が必要なので、BLA で区間を飛ばさず全点を評価する。
  deepTraps(task, deep, replay = null, rowOffset = 0, columnOffset = 0) {
    const { w, h, trapSpec, maxIter, supersampling: samples } = task
    const captureStep = trapSpec.captureStep ?? 1
    const singleCapture = trapSpec.mode === TRAP_MODE.CAPTURE_STEP && Number.isFinite(this.escapeRadius) &&
      Number.isInteger(captureStep) && captureStep > 0 && captureStep <= maxIter
    const captureSpec = singleCapture ? { ...trapSpec, captureStep: 1 } : null
    const bailout = this.escapeRadius * this.escapeRadius
    const data = new Float32Array(w * h)
    const sampleTrap = (x, y) => {
      const frame = deep.frame(x + columnOffset, y + rowOffset)
      const next = replay?.(x, y) ?? (() => {
        if (!(frame.n & 127) && deep.stopped()) return [0, 0, true]
        const z = deep.evaluate(frame)
        if (!z) return [0, 0, true]
        frame.z = z
        frame.n++
        return [deep.number(z[0]), deep.number(z[1])]
      })
      if (captureSpec) {
        const cr = deep.number(frame.c[0]), ci = deep.number(frame.c[1])
        const initialRe = deep.number(frame.z[0]), initialIm = deep.number(frame.z[1])
        // 捕捉点より前で必要なのは脱出判定だけ。距離・UV は捕捉点で従来と同じ処理を使う。
        let zr = initialRe, zi = initialIm
        const history = { z: [] }
        for (let i = 0; i < captureStep; i++) {
          const point = next(zr, zi, cr, ci, i, history)
          if (point[2]) return 0
          zr = point[0]
          zi = point[1]
          if (!Number.isFinite(zr) || !Number.isFinite(zi)) {
            zr = SAFE_SENTINEL
            zi = 0
          }
          if (i + 1 === captureStep)
            return calculatePixelOrbitTrap(cr, ci, initialRe, initialIm, () => [zr, zi], 1, captureSpec, this.escapeRadius, -1)
          if (zr * zr + zi * zi > bailout) return 0
        }
      }
      return calculatePixelOrbitTrap(deep.number(frame.c[0]), deep.number(frame.c[1]),
        deep.number(frame.z[0]), deep.number(frame.z[1]), next, maxIter, trapSpec, this.escapeRadius, -1)
    }
    const sample = samples > 1
      ? createOrbitTrapSupersampler(trapSpec, { samples, dr: 1, di: 1, sampleTrap })
      : sampleTrap
    for (let y = 0; y < h && !deep.stopped(); y++) {
      for (let x = 0; x < w; x++) if (!this.tiaGpuUncertain || this.tiaGpuUncertain[y*w+x]) data[y*w+x] = sample(x, y)
    }
    return data
  }

  // 深いズームでは画素番号のままサンプルを渡し、既存の補間・符号・色の丸めを共有する。
  renderDeepSamples(task, sample) {
    const { w, h, skipTopLeft, supersampling, jobToken } = task
    const renderer = Object.create(this)
    renderer.iterate = sample
    renderer._trapReplay = null
    renderer.fractalType = 'custom'
    if (supersampling && task.convergenceSupersampling) {
      const rgba = renderer.calculateConvergenceColors(task, [0, 0], [w, h])
      return { type: 'answer', task, rgba }
    }
    const values = new Int32Array(w * h)
    const signs = new Int8Array(w * h)
    const smooth = task.smooth ? new Uint8ClampedArray(w * h) : null
    const zreal = new Float32Array(w * h)
    const zimag = new Float32Array(w * h)
    renderer.calculate(values, smooth, signs, zreal, zimag, w, h, [0, 0], [w, h], skipTopLeft, supersampling, jobToken)
    return { type: 'answer', task, values, signs, smooth, zreal, zimag }
  }

  calculateConvergenceColors(task, topLeft, bottomRight) {
    const { w, h, supersampling, jobToken, smooth, convergenceSupersampling } = task
    const rgba = new Uint8ClampedArray(w * h * 4)
    const [left, top] = topLeft
    const dx = (bottomRight[0] - left) / w
    const dy = (bottomRight[1] - top) / h
    const samples = supersampling * supersampling
    const bailout = this.escapeRadius ** 2
    const iterate = this.fractalType === 'julia-custom' ? this.juliaIterate.bind(this) : this.iterate.bind(this)
    const density = 2 ** (convergenceSupersampling.density / 10)
    const rotate = convergenceSupersampling.rotate

    for (let y = 0; y < h; y++) {
      if (this.ctx.shouldStop(jobToken)) break
      for (let x = 0; x < w; x++) {
        let red = 0, green = 0, blue = 0
        for (let sy = 0; sy < supersampling; sy++) {
          for (let sx = 0; sx < supersampling; sx++) {
            const re = left + (x + (sx + 0.5) / supersampling - 0.5) * dx
            const im = top + (y + (sy + 0.5) / supersampling - 0.5) * dy
            let [iter, zq, zr, zi, converged] = iterate(re, im, this.max_iter, bailout)
            if (smooth && iter >= ITERATION_CONFIG.ESCAPE_OFFSET && zq > 1) {
              const nu = Math.log2(Math.log2(zq)) - 1
              iter = Math.max(ITERATION_CONFIG.ESCAPE_OFFSET, Math.floor(iter + 1 - nu))
            }
            const count = iter - ITERATION_CONFIG.ESCAPE_OFFSET
            const light = count < 0 ? 0 : Math.round(convergenceLight(density * count))
            const [r, g, b] = convergenceRgb(converged, zr, zi, light, rotate, convergenceSupersampling.saturation)
            red += r
            green += g
            blue += b
          }
        }
        const offset = (y * w + x) * 4
        rgba[offset] = Math.round(red / samples)
        rgba[offset + 1] = Math.round(green / samples)
        rgba[offset + 2] = Math.round(blue / samples)
        rgba[offset + 3] = 255
      }
    }
    return rgba
  }

  /**
   * カスタム反復関数を使ってOrbit trapデータを計算する。
   * trapSpec によって形状・モードが決まるため、パレット設定に応じた計算を行う。
   * 'julia-custom': z0=ピクセル座標, c=指定成分を固定 / 'custom': z0=(z0Real, z0Imag), c=ピクセル座標
   *
   * @param {Float32Array} otData
   * @param {number} w
   * @param {number} h
   * @param {[number,number]} topleft
   * @param {[number,number]} bottomright
   * @param {import('./orbitTrap.mjs').TrapSpec} trapSpec
   * @param {string} jobToken
   */
  calculateOrbitTraps(otData, w, h, topleft, bottomright, trapSpec, supersampling, jobToken) {
    if (this._trapReplay && !this._trapSkipTopLeft) return
    const rmin = topleft[0]
    const rmax = bottomright[0]
    const imin = topleft[1]
    const imax = bottomright[1]
    const dr = (rmax - rmin) / w
    const di = (imax - imin) / h
    const isJulia = this.fractalType === 'julia-custom'
    const jRe = isJulia ? (this.juliaRe ?? 0) : 0
    const jIm = isJulia ? (this.juliaIm ?? 0) : 0
    const escapeRadius = this.escapeRadius ?? DEFAULT_ESCAPE_RADIUS
    // コンパイル済み関数を反復ステップとして使う
    const fn = this.compiledFunction
    // supersampling=0 は OFF、1 以上なら samples×samples 個のサブサンプルを使う
    const samples = supersampling > 0 ? supersampling : 1
    const supersample = samples > 1 ? createOrbitTrapSupersampler(trapSpec, {
      samples, dr, di, coordinateMask: this.coordinateMask,
      fixedRe: isJulia ? jRe : (this.z0Real ?? 0),
      fixedIm: isJulia ? jIm : (this.z0Imag ?? 0),
      iterate: fn, maxIter: this.max_iter, escapeRadius, imaginaryAxis: -1,
    }) : null
    for (let y = 0; y < h; y++) {
      if (this.ctx.shouldStop(jobToken)) return
      const im = imin + di * y
      for (let x = 0; x < w; x++) {
        if (this.tiaGpuUncertain && !this.tiaGpuUncertain[y * w + x]) continue
        if (this._trapReplay && !(this._trapSkipTopLeft && y % 2 === 0 && x % 2 === 0)) continue
        const re = rmin + dr * x
        if (supersample) {
          otData[y * w + x] = supersample(re, im)
        } else {
          const cr = this.coordinateMask & 1 ? jRe : re
          const ci = this.coordinateMask & 2 ? jIm : im
          const z0r = this.z0Real ?? re
          const z0i = this.z0Imag ?? im
          otData[y * w + x] = calculatePixelOrbitTrap(cr, ci, z0r, z0i, fn, this.max_iter, trapSpec, escapeRadius, -1)
        }
      }
    }
  }

  /**
   * @param {Int32Array} values
   * @param {number} h
   * @param {[number, number]} topleft
   * @param {[number, number]} bottomright
   * @param {boolean} skipTopLeft
   * @param {number} supersampling
   * @param {string} jobToken
   */
  calculate(values, smooth, signs, zreal, zimag, w, h, topleft, bottomright, skipTopLeft, supersampling, jobToken) {
    const rmin = topleft[0]
    const rmax = bottomright[0]
    const imin = topleft[1]
    const imax = bottomright[1]
    const dr = (rmax - rmin) / w
    const di = (imax - imin) / h
    for (let y = 0; y < h; y++) {
      if (this.ctx.shouldStop(jobToken)) {
        return
      }
      const im = imin + di * y
      if (skipTopLeft && y % 2 === 0) {
        for (let x = 1; x < w; x += 2) {
          if (this.tiaGpuUncertain && !this.tiaGpuUncertain[y * w + x]) continue
          this.calculatePixel(y, w, x, rmin, dr, di, im, values, smooth, signs, zreal, zimag, supersampling)
        }
      } else {
        for (let x = 0; x < w; x++) {
          if (this.tiaGpuUncertain && !this.tiaGpuUncertain[y * w + x]) continue
          this.calculatePixel(y, w, x, rmin, dr, di, im, values, smooth, signs, zreal, zimag, supersampling)
        }
      }
    }
  }

  /**
   * @param {number} y
   * @param {number} w
   * @param {number} x
   * @param {number} rmin
   * @param {number} dr
   * @param {number} di
   * @param {number} im
   * @param {Int32Array} values
   * @param {Uint8ClampedArray|null} smooth
   * @param {number} supersampling - 0=OFF, 2=2x2, 3=3x3, 4=4x4
   */
  calculatePixel(y, w, x, rmin, dr, di, im, values, smooth, signs, zreal, zimag, supersampling) {
    const offset = y * w + x
    const re = rmin + dr * x
    const fn = this.compiledFunction
    const replay = this._trapReplay
    if (replay) {
      replay.reset()
      this.compiledFunction = replay.record
    }
    try {
      // Julia 集合ではピクセル座標を z0 とし、c の未固定成分も同じ座標から取る
      if (this.fractalType === 'julia-custom') {
        if (supersampling > 0) {
          const samples = supersampling
          let totalIter = 0
          let totalNu = 0
          let sampleCount = 0
          let capturedSign = 0
          for (let sy = 0; sy < samples; sy++) {
            for (let sx = 0; sx < samples; sx++) {
              const sampleRe = re + (dr * (sx + 0.5)) / samples
              const sampleIm = im + (di * (sy + 0.5)) / samples
              if (smooth) {
                let [iter, zq, zrE, ziE, converged] = this.juliaIterate(
                  sampleRe,
                  sampleIm,
                  this.max_iter,
                  this.escapeRadius * this.escapeRadius,
                )
                let nu = 1
                if (iter > ITERATION_CONFIG.MIN_ITER_FOR_SMOOTH && zq > 1) {
                  const log_zn = Math.log(zq) / 2
                  nu = Math.log(log_zn / Math.log(2)) / Math.log(2)
                  iter = Math.max(ITERATION_CONFIG.ESCAPE_OFFSET, Math.ceil(iter - nu))
                  nu = nu - Math.floor(nu)
                }
                totalIter += iter
                totalNu += nu
                if (sy === 0 && sx === 0) {
                  capturedSign = terminalSign(iter, zrE, ziE, converged)
                  if (converged) {
                    zreal[offset] = zrE
                    zimag[offset] = ziE
                  }
                }
              } else {
                const [si, , sr, si2, converged] = this.juliaIterate(
                  sampleRe,
                  sampleIm,
                  this.max_iter,
                  this.escapeRadius * this.escapeRadius,
                )
                totalIter += si
                if (sy === 0 && sx === 0) {
                  capturedSign = terminalSign(si, sr, si2, converged)
                  if (converged) {
                    zreal[offset] = sr
                    zimag[offset] = si2
                  }
                }
              }
              sampleCount++
            }
          }
          values[offset] = Math.floor(totalIter / sampleCount)
          signs[offset] = capturedSign
          if (smooth)
            smooth[offset] = Math.floor(
              ITERATION_CONFIG.SMOOTH_SCALE - ITERATION_CONFIG.SMOOTH_SCALE * (totalNu / sampleCount),
            )
        } else {
          if (smooth) {
            let [iter, zq, zrE, ziE, converged] = this.juliaIterate(re, im, this.max_iter, this.escapeRadius * this.escapeRadius)
            let nu = 1
            if (iter > ITERATION_CONFIG.MIN_ITER_FOR_SMOOTH && zq > 1) {
              const log_zn = Math.log(zq) / 2
              nu = Math.log(log_zn / Math.log(2)) / Math.log(2)
              iter = Math.max(ITERATION_CONFIG.ESCAPE_OFFSET, Math.ceil(iter - nu))
              nu = nu - Math.floor(nu)
            }
            smooth[offset] = Math.floor(ITERATION_CONFIG.SMOOTH_SCALE - ITERATION_CONFIG.SMOOTH_SCALE * nu)
            values[offset] = iter
            signs[offset] = terminalSign(iter, zrE, ziE, converged)
            zreal[offset] = zrE
            zimag[offset] = ziE
          } else {
            const [rawIter, _zqE, zrE, ziE, converged] = this.juliaIterate(
              re,
              im,
              this.max_iter,
              this.escapeRadius * this.escapeRadius,
            )
            values[offset] = rawIter
            signs[offset] = terminalSign(rawIter, zrE, ziE, converged)
            zreal[offset] = zrE
            zimag[offset] = ziE
          }
        }
        return
      }

      if (supersampling > 0) {
        const samples = supersampling
        let totalIter = 0
        let totalNu = 0
        let sampleCount = 0
        let capturedSign = 0

        for (let sy = 0; sy < samples; sy++) {
          for (let sx = 0; sx < samples; sx++) {
            const offsetX = (sx + 0.5) / samples
            const offsetY = (sy + 0.5) / samples
            const sampleRe = re + dr * offsetX
            const sampleIm = im + di * offsetY

            if (smooth) {
              let [iter, zq, zrE, ziE, converged] = this.iterate(
                sampleRe,
                sampleIm,
                this.max_iter,
                this.escapeRadius * this.escapeRadius,
              )
              let nu = 1
              if (iter > ITERATION_CONFIG.MIN_ITER_FOR_SMOOTH && zq > 1) {
                const log_zn = Math.log(zq) / 2
                nu = Math.log(log_zn / Math.log(2)) / Math.log(2)
                iter = Math.max(ITERATION_CONFIG.ESCAPE_OFFSET, Math.ceil(iter - nu))
                nu = nu - Math.floor(nu)
              }
              totalIter += iter
              totalNu += nu
              if (sy === 0 && sx === 0) {
                capturedSign = terminalSign(iter, zrE, ziE, converged)
                if (converged) {
                  zreal[offset] = zrE
                  zimag[offset] = ziE
                }
              }
            } else {
              const [si, , sr, si2, converged] = this.iterate(
                sampleRe,
                sampleIm,
                this.max_iter,
                this.escapeRadius * this.escapeRadius,
              )
              totalIter += si
              if (sy === 0 && sx === 0) {
                capturedSign = terminalSign(si, sr, si2, converged)
                if (converged) {
                  zreal[offset] = sr
                  zimag[offset] = si2
                }
              }
            }
            sampleCount++
          }
        }

        values[offset] = Math.floor(totalIter / sampleCount)
        signs[offset] = capturedSign
        if (smooth) {
          smooth[offset] = Math.floor(
            ITERATION_CONFIG.SMOOTH_SCALE - ITERATION_CONFIG.SMOOTH_SCALE * (totalNu / sampleCount),
          )
        }
      } else {
        // 通常の単一サンプル
        if (smooth) {
          let [iter, zq, zrE, ziE, converged] = this.iterate(re, im, this.max_iter, this.escapeRadius * this.escapeRadius)
          let nu = 1
          if (iter > ITERATION_CONFIG.MIN_ITER_FOR_SMOOTH && zq > 1) {
            const log_zn = Math.log(zq) / 2
            nu = Math.log(log_zn / Math.log(2)) / Math.log(2)
            iter = Math.max(ITERATION_CONFIG.ESCAPE_OFFSET, Math.ceil(iter - nu))
            nu = nu - Math.floor(nu)
          }
          smooth[offset] = Math.floor(ITERATION_CONFIG.SMOOTH_SCALE - ITERATION_CONFIG.SMOOTH_SCALE * nu)
          values[offset] = iter
          signs[offset] = terminalSign(iter, zrE, ziE, converged)
          zreal[offset] = zrE
          zimag[offset] = ziE
        } else {
          const [rawIter, _zqE, zrE, ziE, converged] = this.iterate(re, im, this.max_iter, this.escapeRadius * this.escapeRadius)
          values[offset] = rawIter
          signs[offset] = terminalSign(rawIter, zrE, ziE, converged)
          zreal[offset] = zrE
          zimag[offset] = ziE
        }
      }
    } finally {
      this.compiledFunction = fn
      if (replay && (!this.tiaGpuColorOnly || values[offset] > 3)) {
        this._trapData[offset] = calculatePixelOrbitTrap(
          this.coordinateMask & 1 ? this.juliaRe : re,
          this.coordinateMask & 2 ? this.juliaIm : im,
          this.z0Real ?? re,
          this.z0Imag ?? im,
          replay.play,
          this.max_iter,
          this._trapSpec,
          this.escapeRadius,
          -1,
        )
      }
    }
  }

  /**
   * コンパイル済みのカスタム式で Julia を反復する。
   * 画素座標を初期値 z0 とし、c の指定成分だけを固定する。
   * @param {number} z0re - 初期値の実部
   * @param {number} z0im - 初期値の虚部
   * @param {number} max_iter
   * @param {number} bailout - 脱出半径の二乗
   * @returns {[number, number]} - [反復回数, |z|^2]
   */
  juliaIterate(z0re, z0im, max_iter, bailout) {
    return this.iterateOrbit(z0re, z0im,
      this.coordinateMask & 1 ? this.juliaRe : z0re, this.coordinateMask & 2 ? this.juliaIm : z0im, max_iter, bailout)
  }

  /**
   * カスタム式を反復する。
   * @param {number} cReal - c の実部
   * @param {number} cImag - c の虚部
   * @param {number} max_iter - 最大反復回数
   * @param {number} bailout - 脱出半径の二乗
   * @returns {[number, number]} - [反復回数, |z|^2]
   */
  iterate(cReal, cImag, max_iter, bailout) {
    return this.iterateOrbit(
      this.z0Real ?? cReal,
      this.z0Imag ?? cImag,
      cReal, cImag, max_iter, bailout,
    )
  }

  iterateOrbit(zReal, zImag, cReal, cImag, max_iter, bailout) {
    if (this.compiledFunction.isQuadratic && zReal === 0 && zImag === 0 && bailout >= 4 && insideMainBulbs(cReal, cImag)) {
      return [ITERATION_CONFIG.IN_SET_INDEX, 0, 0, 0]
    }
    const detectCycle = this.compiledFunction.autonomous
    let checkpointRe = zReal
    let checkpointIm = zImag
    let iter = -1
    let zq = zReal * zReal + zImag * zImag
    const history = { z: [] }

    while (zq <= bailout) {
      if (++iter === max_iter) {
        return [ITERATION_CONFIG.IN_SET_INDEX, 0, 0, 0]
      }

      // カスタム反復式を適用する。
      const result = this.compiledFunction(zReal, zImag, cReal, cImag, iter, history)
      if (result[2]) return [iter + ITERATION_CONFIG.ESCAPE_OFFSET, 0, zReal, 0 - zImag, true]

      // GPU が大きな有限値を番兵に使う場合は、結果も有限の番兵値にそろえる。
      let r0 = result[0]
      let r1 = result[1]
      if (
        !Number.isFinite(r0) ||
        !Number.isFinite(r1) ||
        Math.abs(r0) >= SAFE_SENTINEL ||
        Math.abs(r1) >= SAFE_SENTINEL
      ) {
        // WGSL と合わせて Infinity と NaN を大きな有限の番兵値に置き換える。
        r0 = SAFE_SENTINEL
        r1 = 0.0
        return [iter + ITERATION_CONFIG.ESCAPE_OFFSET, 1e30, r0, r1]
      }

      if (detectCycle && (iter & 15) === 15) {
        if (Object.is(r0, checkpointRe) && Object.is(r1, checkpointIm)) return [ITERATION_CONFIG.IN_SET_INDEX, 0, 0, 0]
        if ((iter & (iter + 1)) === 0) {
          checkpointRe = r0
          checkpointIm = r1
        }
      }
      zReal = r0
      zImag = r1

      // 脱出判定用の絶対値が有限になるようにする。
      zq = zReal * zReal + zImag * zImag
      if (!Number.isFinite(zq) || Number.isNaN(zq)) {
        // 大きな有限値に変換する。
        zq = SAFE_SENTINEL * SAFE_SENTINEL
      }
    }
    return [Math.max(0, iter) + ITERATION_CONFIG.ESCAPE_OFFSET, zq, zReal, 0 - zImag]
  }
}
