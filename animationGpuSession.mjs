import { ANALYSIS_LONG_EDGE, checkSignal, IMAGE_BUDGET, logZoom } from './animation.mjs'
import { borrowAnimationWorkers, returnAnimationWorkers } from './animationFramePool.mjs'
import { AnimationFrameRenderer } from './animationFrameRenderer.mjs'
import { packKept } from './animationReference.mjs'
import { coilShown, LEAST_KNOWN } from './coiledOrbit.mjs'
import { keptReferenceIn } from './customDeepZoom.mjs'
import { getConvergenceSupersampling, initPallet, isFixedPalette, pixelSettings, usesColorTable } from './palette.js'

// 参照を共有するフレームの、倍率の幅（2 の冪）と枚数の上限。幅が広いほど、深い側のフレームで飛ばせる反復が減る。
const GROUP_BITS = 8
const GROUP_FRAMES = 16
// 一つの Worker につき先に受け付ける群の数。書き込みは順番どおりなので、少ないと手の空いた Worker に渡す群が残らない。
const GROUPS_PER_WORKER = 3
// 浅い画角は参照の準備が軽く、共有しても速くならない。
const GROUP_PRECISION = 100

const sameCenter = (a, b) => a.center.every((v, i) => v.scale === b.center[i].scale && v.bigInt === b.center[i].bigInt)
const depthOf = ({ zoom }) => logZoom(zoom) / Math.LN2

// デバイスを共有し、バッファとコールバックは分ける。準備途中の画像の表示や CPU への切り替えをメインの描画処理に任せない。
export class AnimationGpuSession {
  constructor({ view, sources, select, createScreen, z0, z0Components, colorPatternId, workerCount = 0, path = null }) {
    Object.assign(this, { view, sources, select, createScreen, z0, z0Components, colorPatternId, route: path })
    view.paletteComponent = { ...view.paletteComponent }
    this.targetMaxIter = view.max_iter
    this.targetDensity = Number(view.paletteComponent.density)
    this.paletteKey = `${view.max_iter}:${this.targetDensity}`
    this.colors = view.palette
    this.local = new AnimationFrameRenderer(sources)
    this.localTurn = Promise.resolve()
    this.pool = workerCount > 0 ? borrowAnimationWorkers(workerCount, view.paletteComponent.palette.trapSpec ?? null) : null
  }

  // メインスレッドの描画器。Worker を使えない環境ではすべてのフレームを計算する。
  rendererFor(kind) {
    return this.local.rendererFor(kind)
  }

  // 同時に計算できるフレーム数。
  get concurrency() {
    const workers = this.pool?.members.length
    if (!workers) return 1
    // 参照を共有する群が各 Worker に行き渡る枚数を先に受け付ける。待つ間に持つのは圧縮した画像なので、復号画像の上限より多くしてよい。
    const images = Math.floor(IMAGE_BUDGET / (this.view.width * this.view.height * 4))
    return Math.max(2 * workers, Math.min(GROUP_FRAMES * GROUPS_PER_WORKER * workers, 8 * images))
  }

  show(frame) {
    const { view } = this
    view.setZoom(frame.zoom)
    view.setCenter([...frame.center])
    return {
      frameTopLeft: view.canvas2complex(0, 0),
      frameBottomRight: view.canvas2complex(view.width, view.height),
      requiredPrecision: view.requiredPrecision,
    }
  }

  // 中心が同じで倍率の近い連続フレームをまとめる。
  groupFor({ path, index }) {
    if (this.groupedPath !== path) {
      this.groupedPath = path
      this.groups = []
      for (let i = 0, open = null; i < path.count; i++) {
        const frame = path.at(i)
        if (!open || open.count >= GROUP_FRAMES || !sameCenter(open.first, frame) || Math.abs(depthOf(frame) - depthOf(open.first)) > GROUP_BITS)
          open = { first: frame, count: 0, maxIter: 0 }
        open.last = frame
        open.count++
        open.maxIter = Math.max(open.maxIter, frame.maxIter ?? this.targetMaxIter)
        this.groups.push(open)
      }
    }
    const group = this.groups[index]
    if (group.count < 2) return this.singleGroup(group.first)
    if (group.shared === undefined) {
      const { first, last } = group
      const [wide, deep] = logZoom(first.zoom) <= logZoom(last.zoom) ? [first, last] : [last, first]
      const widest = this.show(wide), deepest = this.show(deep)
      group.shared = widest.requiredPrecision < GROUP_PRECISION ? null : {
        id: crypto.randomUUID(), widest, deepest, precision: this.view.precision,
        maxIter: group.maxIter, path: this.pathFor(first),
      }
      if (group.shared?.path) group.shared.precision = group.shared.path.precision
    }
    return group.shared
  }

  // 倍率の近いフレームがなくても、中心が同じ区間の参照は使える。
  singleGroup(frame) {
    const path = this.pathFor(frame)
    return path && depthOf(frame) >= GROUP_PRECISION
      ? { id: crypto.randomUUID(), single: true, path, precision: path.precision, maxIter: frame.maxIter ?? this.targetMaxIter } : null
  }

  // 中心が動かない区間の先に、軌道を短くまとめられる核があるか。どの倍率でも同じ短い軌道を参照に使えるので、フレームごとに描く方が速い。
  coilAt(frame) {
    const { route } = this
    if (!route) return false
    if (this.coiled === undefined) {
      const target = route.at(route.count - 1), start = route.at(0),
        { center, zoom } = sameCenter(start, target) && depthOf(start) > depthOf(target) ? start : target,
        [x, y] = center.map(({ bigInt }) => bigInt)
      const coil = coilShown({
        formula: this.view.iterationFunction, start: this.z0, center: [x, -y], bits: center[0].scale, zoom,
      })
      this.coiled = coil && { center }
      if (coil) this.pool?.share(coil)
    }
    return !!this.coiled && sameCenter(this.coiled, frame)
  }

  // 中心が動かない区間の全体で使う参照。深いフレームが Worker の数より少なければ、別々に作る方が早く始められる。
  pathFor(frame) {
    const { route } = this
    if (!route || this.coilAt(frame)) return null
    if (this.path === undefined) {
      this.path = null
      const target = route.at(route.count - 1)
      let first = route.count - 1
      while (first > 0 && sameCenter(route.at(first - 1), target)) first--
      const start = route.at(first), deepest = depthOf(start) > depthOf(target) ? start : target
      const view = this.show(deepest), { width: w, height: h, precision } = this.view
      const range = Math.min(view.requiredPrecision - GROUP_PRECISION, Math.abs(depthOf(target) - depthOf(start)))
      if (Math.min(route.count - first, range / GROUP_BITS) > this.pool.members.length) {
        this.path = { id: crypto.randomUUID(), precision }
        this.pathCenter = target
        // 画角は長いので、計算する Worker だけに渡す。同じ画角を表示してあれば、その参照も渡して計算を省く。
        this.pool.path = { id: this.path.id, kept: packKept(keptReferenceIn(view)), view: { ...view, precision, maxIter: this.targetMaxIter, w, h, frameWidth: w, frameHeight: h } }
      }
    }
    return this.path && sameCenter(this.pathCenter, frame) ? this.path : null
  }

  async compute(frame, signal, { analysis = false, position = null, color = null } = {}) {
    checkSignal(signal)
    const view = this.view
    const knownCoil = this.coilAt(frame) && depthOf(frame) > LEAST_KNOWN
    const group = !this.pool || knownCoil ? null : position ? this.groupFor(position) : this.singleGroup(frame)
    const coordinates = this.show(frame)
    view.max_iter = analysis ? this.targetMaxIter : frame.maxIter ?? this.targetMaxIter
    const kind = this.select(view, { analysis })
    if (!kind) throw new Error('This frame cannot be rendered with WebGPU')
    const trapSpec = analysis ? null : view.paletteComponent.palette.trapSpec ?? null
    const scale = analysis ? Math.min(1, ANALYSIS_LONG_EDGE / Math.max(view.width, view.height)) : 1
    const width = Math.max(1, Math.round(view.width * scale))
    const height = Math.max(1, Math.round(view.height * scale))
    const task = {
      viewRevision: 0,
      w: width,
      h: height,
      frameWidth: width,
      frameHeight: height,
      xOffset: 0,
      yOffset: 0,
      pixelSize: 1,
      skipTopLeft: false,
      ...coordinates,
      maxIter: view.max_iter,
      smooth: analysis ? false : view.smooth,
      supersampling: analysis ? 0 : view.supersampling,
      precision: view.precision,
      fractalType: view.fractalType,
      iterationFunction: view.iterationFunction,
      escapeRadius: view.escapeRadius,
      z0Components: this.z0Components,
      z0: this.z0,
      z0Real: this.z0[0],
      z0Imag: this.z0[1],
      trapSpec,
      colorPatternId: this.colorPatternId,
      patternColors: view.paletteComponent.palette.patternColors,
      patternCycles: view.paletteComponent.palette.patternCycles,
      inSetColor: view.paletteComponent.palette.inSetColor,
      animationQuick: false,
      finalOnly: true,
      // 解析の間に、続くフレームの大きさに合ったカーネルを作っておく。
      framesFollow: analysis && this.pool && !view.paletteComponent.palette.trapSpec && usesColorTable(view.paletteComponent.palette)
        ? { w: view.width, h: view.height, supersampling: view.supersampling } : null,
      readEscapeZ: !analysis && !!view.paletteComponent.palette.convergence,
      convergenceSupersampling: analysis ? null : getConvergenceSupersampling(
        view.paletteComponent, view.iterationFunction, view.supersampling, frame.paletteDensity ?? this.targetDensity,
      ),
      group,
      knownCoil,
    }
    if (this.pool && position) this.pool.ending = position.index === position.path.count - 1
    const pooled = await this.pool?.run(kind, task, signal, color)
    checkSignal(signal)
    if (pooled) return pooled
    // 描画器は新しい計算を受け取ると前の計算を中断するため、メインスレッドでは一つずつ進める。
    const turn = this.localTurn.then(() => this.local.run(kind, task, signal))
    this.localTurn = turn.catch(() => {})
    return turn
  }

  async probe(frame, signal) {
    const result = await this.compute(frame, signal, { analysis: true })
    if (!result.values) throw new Error('GPU did not return animation analysis data')
    return result
  }

  // 計算を待つ間に view は別のフレームへ進むので、配色に使う値はフレームから求める。
  colorsFor(frame) {
    const { view } = this
    const density = frame.paletteDensity ?? this.targetDensity
    const maxIter = frame.maxIter ?? this.targetMaxIter
    const paletteKey = `${maxIter}:${density}`
    if (paletteKey !== this.paletteKey) {
      view.paletteComponent.density = String(density)
      this.colors = initPallet(
        view.paletteComponent.palette, density, view.paletteComponent.rotate, view.paletteComponent.exp, maxIter,
      )
      this.paletteKey = paletteKey
    }
    return this.colors
  }

  // 既定の配色は、フレームで使う色だけを Worker が求める。編集できる配色は、ここで作った表を渡す。
  workerColors(frame) {
    const { palette, rotate } = this.view.paletteComponent
    const settings = { rotate, density: frame.paletteDensity ?? this.targetDensity, maxIter: frame.maxIter ?? this.targetMaxIter }
    if (!usesColorTable(palette)) return { ...settings, pixels: pixelSettings(palette) }
    if (!isFixedPalette(palette)) {
      const table = this.colorsFor(frame)
      // Worker へは関数を渡せないので、長い表も全部の色を求めてから渡す。
      table.whole?.()
      return { table }
    }
    return { ...settings, palette: palette.id }
  }

  async render(frame, signal) {
    return (await this.prepareFrame(frame, signal)).blob
  }

  /** position は準備中の経路とフレーム番号。渡すと、近い倍率のフレームと参照を共有する。 */
  async prepareFrame(frame, signal, position = null) {
    const view = this.view, { palette } = view.paletteComponent
    // 画像への変換まで Worker に任せる。
    const color = this.pool
      ? { ...this.workerColors(frame), smooth: view.smooth && palette.supportsSmooth } : null
    const result = await this.compute(frame, signal, { position, color })
    if (result.blob) return result
    const maxIter = frame.maxIter ?? this.targetMaxIter
    view.palette = this.colorsFor(frame)
    if (!this.screen) this.screen = this.createScreen()
    const screen = this.screen
    if (result.rgba) screen.renderRgba(result.rgba)
    else {
      for (const key of ['values', 'smooth', 'signs', 'zreal', 'zimag', 'otData']) {
        if (result[key]) screen[key].set(result[key])
      }
      screen.render(view.palette, maxIter, view.smooth, view.paletteComponent.palette, view.paletteComponent.rotate)
    }
    return { blob: new Promise((resolve, reject) =>
      screen.canvas.toBlob((blob) => {
        if (blob) resolve(blob)
        else reject(new Error('Could not encode animation frame'))
      }, 'image/png'),
    ) }
  }

  dispose() {
    // prepare の終了後、バッファの処理が完了してから呼ぶ。
    if (this.pool) returnAnimationWorkers(this.pool)
    this.pool = null
    this.local.dispose()
    if (this.screen) {
      for (const canvas of [this.screen.canvas, this.screen.offscreen, this.screen.smoothscreen])
        canvas.width = canvas.height = 1
    }
    this.screen = null
  }
}
