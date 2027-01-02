import { hasSignOfChange, judge, saltShader } from './renderPerformanceAnalysis.mjs'

const QUADRATIC = 'z*z+c'
const SEED = 0x1badb002
const QUERY_CAPACITY = 2048

// UI の倍率は入力文字列のまま保持する。Infinity は JSON で null になり、
// 既定倍率に置き換わっても完了してしまうため、直列化前と Worker の実値で検証する。
function benchmarkZoomFraction(value, signed = false) {
  if ((typeof value !== 'string' && typeof value !== 'number') ||
      (typeof value === 'number' && !Number.isFinite(value))) throw new RangeError('Invalid benchmark zoom')
  const text = String(value).trim()
  const match = /^([+-]?)(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?$/.exec(text)
  if (!match) throw new RangeError('Invalid benchmark zoom: ' + text)
  const fraction = match[3] ?? match[4] ?? ''
  const mantissa = BigInt((match[2] ?? '0') + fraction) * (match[1] === '-' ? -1n : 1n)
  const exponent = Number(match[5] ?? 0) - fraction.length
  // 検査用の整数構築が無制限にならないようにする。製品側の倍率制限ではない。
  if ((!signed && mantissa <= 0n) || !Number.isSafeInteger(exponent) || Math.abs(exponent) > 100000) {
    throw new RangeError('Invalid benchmark zoom: ' + text)
  }
  return { text, numerator: mantissa * 10n ** BigInt(Math.max(0, exponent)), denominator: 10n ** BigInt(Math.max(0, -exponent)) }
}

export function benchmarkZoomText(value) {
  return benchmarkZoomFraction(value).text
}

export function assertBenchmarkFixedZoom(fixed, requested) {
  const { text, numerator, denominator } = benchmarkZoomFraction(requested)
  const scale = fixed?.scale
  if (!Number.isSafeInteger(scale) || scale < 0 || scale > 100000 || fixed?.bigInt == null) {
    throw new RangeError('Missing or invalid Worker fixed zoom for ' + text)
  }
  const actual = BigInt(fixed.bigInt)
  const error = actual * denominator - (numerator << BigInt(scale))
  // 固定点の最小単位までの丸め誤差だけを許す。整数倍率は整数として一致する。
  const tolerance = numerator % denominator === 0n ? 0n : denominator
  if (actual <= 0n || error < -tolerance || error > tolerance) throw new Error('Worker fixed zoom differs from requested zoom ' + text)
  return text
}

// 画角の中心も倍率と同様に実Workerの固定点整数で照合する。UIのYは内部の虚部と符号が逆。
export function assertBenchmarkFixedCenter(fixedCenter, requestedX, requestedY) {
  if (!Array.isArray(fixedCenter) || fixedCenter.length !== 2) throw new RangeError('Missing Worker fixed center')
  for (const [i, requested] of [requestedX, requestedY].entries()) {
    const { numerator, denominator } = benchmarkZoomFraction(requested, true)
    const { bigInt, scale } = fixedCenter[i] ?? {}
    if (!Number.isSafeInteger(scale) || scale < 0 || scale > 100000 || bigInt == null) throw new RangeError('Invalid Worker fixed center')
    const expected = (i ? -numerator : numerator) << BigInt(scale)
    const actual = BigInt(bigInt) * denominator
    if (actual - expected > denominator || expected - actual > denominator) throw new Error('Worker fixed center differs from requested center ' + requested)
  }
}

// Permalinkの既存整数を直接比較する。スケールが違っても同じ有理数であることを確認する。
export function assertBenchmarkFixedView(actual, expected) {
  for (const [a,b] of [[actual?.zoom,expected?.zoom],...[0,1].map(i => [actual?.center?.[i],expected?.center?.[i]])]) {
    if (!Number.isSafeInteger(a?.scale) || !Number.isSafeInteger(b?.scale) || a.scale < 0 || b.scale < 0 || a.scale > 100000 || b.scale > 100000 || a.bigInt == null || b.bigInt == null) throw new Error('Missing Worker fixed view')
    if ((BigInt(a.bigInt) << BigInt(b.scale)) !== (BigInt(b.bigInt) << BigInt(a.scale))) throw new Error('Worker fixed view differs from permalink')
  }
}

// 1174×936 のビューで Canvas Scale 50% にしたとき、UI が生成する原寸タスク。
// 集合の境界にある小さい相似形を写す画角。画素ごとに反復数が大きく違い、軌道は何度も始点の近くへ戻る。
// 毎回 1/32 画素ずつ中心をずらし、参照軌道の計算も時間に含める。
const BOUNDARY = { deep: true, optIn: true, viewportSize: [640, 360], movingCenter: true }
// 参照から離れた後の反復が画素ごとに 10 倍以上違う画角。待ち時間の多い処理は、短い条件では差が出ない。
const UNEVEN = { ...BOUNDARY, viewportSize: [377, 440], type: 'custom', maxIter: 5000 }
const UNEVEN_TANGENT = { ...UNEVEN, expression: 'tan(z)^2 + c', shiftBits: 37,
    fixedCenter: ['-250514458366510374118752256', '-4698008853862895217229842725'], fixedScale: 92, fixedZoom: '166153499473114484112975882535043072' }
const FOLD_PERMALINK = {
  deep: true, optIn: true, viewportSize: [377, 440],
  fixedCenter: ['-2483089053600670858024081753640618445518', '7695794010052624730880538919912972066542'],
  fixedScale: 133, fixedZoom: '18653753129858154942295601459465689474366708899711693744903609',
  viewportFrame: {
    precision: 132, requiredPrecision: 84,
    topLeft: ["-1241544526800335429018397297351533086497","3847897005026312365432850825914739348802"],
    bottomRight: ["-1241544526800335429005684456289085359021","3847897005026312365447688093998232717740"],
  },
}

// 新しい 2,000 反復のパーマリンク。中心・端点とも実アプリと同じ整数を使う。
const EXTREME_FOLD_PERMALINK = {
  deep: true, optIn: true, viewportSize: [377, 440], maxIter: 2000,
  fixedCenter: ["-178925422984379821522264757624559529830198453090649673918","554540400575889534174530292559352535009952973721183653414"],
  fixedScale: 189, fixedZoom: '104258131989192085195514079636755878648679384396547321063203628577798072029135973653195539131508',
  viewportFrame: {
    precision: 188, requiredPrecision: 140,
    topLeft: ["-89462711492189910761132378812279764921004342386864043959","277270200287944767087265146279676267498084574472588508193"],
    bottomRight: ["-89462711492189910761132378812279764909194110703785629959","277270200287944767087265146279676267511868399248595145221"],
  },
}

// 2150×936 のビューを Canvas Scale 50% にしたときの隣接パーマリンク。必要精度 156 と 157 ビット。
const FOLD_PRECISION_EDGE = [
  { deep: true, optIn: true, viewportSize: [835, 440], maxIter: 1000,
    fixedCenter: ["-6411593477123883095759470000202319016948114629201986913568701", "18829294611821759839001465540558733222892509715702877405280744"],
    fixedScale: 204, fixedZoom: '115253101305506253874476820787731949997538418168044435745982573662443533714667372681075071427938212097597',
    viewportFrame: {
      precision: 204, requiredPrecision: 156,
      topLeft: ["-6411593477123883095759470000202319016948126100580393260477789", "18829294611821759839001465540558733222892503670904675258406494"],
      bottomRight: ["-6411593477123883095759470000202319016948103157823580566659613", "18829294611821759839001465540558733222892515760501079552154994"],
    },
  },
  { deep: true, optIn: true, viewportSize: [835, 440], maxIter: 1000,
    fixedCenter: ["-12823186954247766191518940000404638033896228521446223792072653", "37658589223643519678002931081117466445785019336923991985553211"],
    fixedScale: 205, fixedZoom: '395214688963350222186292200007203273025074024251313712358139244726894136661565956009506060354390008648866',
    viewportFrame: {
      precision: 205, requiredPrecision: 157,
      topLeft: ["-12823186954247766191518940000404638033896241902648638595047972", "37658589223643519678002931081117466445785012285751462029494361"],
      bottomRight: ["-12823186954247766191518940000404638033896215140243808989097334", "37658589223643519678002931081117466445785026388096521941612061"],
    },
  },
]

// 軌道トラップと同じ中心・倍率・画面サイズの通常描画。
const DEEP_TRAP_CONTROL = { route: 'mandelbrot', deep: true, optIn: true,
  fixedCenter: ['30948500982134506872478106', '-123794003928538027489912422'],
  fixedScale: 88, fixedZoom: '3094850098213450687247810560000000000000' }

// 小数の中心座標と極端な倍率でも、Number を経由せず画角を再現する。
function fixedBenchView(x, y, power) {
  const fixedScale = Math.ceil(power * Math.log2(10)) + 64
  const unit = 1n << BigInt(fixedScale)
  return {
    deep: true, optIn: true, zoomPower: power, center: { x: x / 100, y: y / 100 },
    fixedCenter: [String(BigInt(x) * unit / 100n), String(-BigInt(y) * unit / 100n)],
    fixedScale, fixedZoom: String(10n ** BigInt(power) * unit),
  }
}

// 同じ 0 の画角を 2 倍ずらし、変位が旧軌道共有幅の内側と外側になるようにする。
function orbitRadiusEdge(bits) {
  const fixedScale = bits + 60
  return {
    deep: true, optIn: true, viewportSize: [192, 112], maxIter: 1000, center: { x: 0, y: 0 },
    fixedCenter: ['0', '0'], fixedScale, fixedZoom: String(1n << BigInt(fixedScale + bits)),
    type: 'custom', expression: '1.02*z+c',
  }
}

const insideSine = { type: 'custom', expression: '0.65*sin(z)+c', maxIter: 1000 }
const panView = (power) => ({
  ...fixedBenchView(10, 12, power), maxIter: 1000, movingCenter: true, shiftBits: Math.ceil(power * Math.log2(10)),
})

// 共有リンクを Mac の1174×936、Canvas 50%で開いたときの整数の端点も残す。
const burningShipPeriodPermalink = {
  type: 'custom', route: 'period', optIn: true,
  expression: '(|Re(z)| - i*|Im(z)|)^2 + c', viewportSize: [377, 440],
  fixedCenter: ['-139883221880557648', '-176832817885782342'], fixedZoom: '12875759435275052041', fixedScale: 58,
  viewportFrame: {
    precision: 58, requiredPrecision: 19,
    topLeft: ['-152787586885849090', '-191893615239438136'], bottomRight: ['-126978856875266206', '-161772020532126548'],
  },
}

const genericPeriod = { type: 'custom', route: 'period', optIn: true, viewportSize: [384, 288], maxIter: 1000,
  center: { x: -0.1, y: 0.08 } }
const genericPolynomial = { ...genericPeriod, expression: '0.36*z*z*z+c+0.15*(c*c+c)' }
const genericSine = { ...genericPeriod, expression: '0.72*sin(z)+0.4*sin(6*c)+0.1*exp(c)+c' }
const genericBranch = { ...genericPeriod, expression: 'iflt(Re(z),0,0.48*z+0.2*sin(8*c)+c,-0.48*z+0.2*sin(8*c)+c)' }
const genericHistory = { ...genericPeriod, viewportSize: [192, 144], maxIter: 384,
  expression: '0.61*z+0.13*zDelay(n/2)+0.25*cos(8*c)+c' }

export const renderCases = {
  mandelbrot: { route: 'mandelbrot' },
  'mandelbrot-direct': {},
  'orbit-period': { route: 'period', labels: false },
  'orbit-period-labels': { route: 'period' },
  'orbit-period-supersampled': { route: 'period', supersampling: 2 },
  'julia-period-labels': { route: 'period', type: 'julia' },
  'julia-period-supersampled': { route: 'period', type: 'julia', supersampling: 2 },
  'julia-period-complex-c': { route: 'period', type: 'julia', juliaIm: 0.23 },
  'julia-custom-period-labels': { route: 'period', type: 'julia-custom', preset: 'Sine', juliaRe: -0.5 },
  'burning-ship-period-labels': { route: 'period', type: 'custom', preset: 'Burning Ship', center: { x: -0.5, y: -0.5 } },
  'burning-ship-period-supersampled': { route: 'period', type: 'custom', preset: 'Burning Ship', center: { x: -0.5, y: -0.5 }, supersampling: 2 },
  'tricorn-period-labels': { route: 'period', type: 'custom', preset: 'Tricorn' },
  'tricorn-period-supersampled': { route: 'period', type: 'custom', preset: 'Tricorn', supersampling: 2, optIn: true },
  'julia-tricorn-period-labels': { route: 'period', type: 'julia-custom', preset: 'Tricorn', optIn: true },
  'period-size-mandelbrot': { periodSize: true, route: 'mandelbrot', optIn: true },
  'period-size-direct': { periodSize: true, optIn: true },
  'period-size-sine': { periodSize: true, type: 'custom', expression: 'sin(z)+c', optIn: true },
  'sine-period': { route: 'period', type: 'custom', preset: 'Sine', labels: false, optIn: true },
  'sine-trap': { route: 'trap', type: 'custom', preset: 'Sine', optIn: true },
  'sine-buddhabrot': { route: 'buddha', type: 'custom', preset: 'Sine', optIn: true },
  'sine-anti-buddhabrot': { route: 'buddha', type: 'custom', preset: 'Sine', mode: 'antibuddha', optIn: true },
  'exponential-direct': { periodSize: true, type: 'custom', preset: 'Exponential', optIn: true },
  'sine-direct': { type: 'custom', expression: 'sin(z)+c', optIn: true },
  'custom-period-labels': { route: 'period', type: 'custom', preset: 'Sine' },
  'cosine-period-labels': { route: 'period', type: 'custom', preset: 'Cosine' },
  'tangent-period-labels': { route: 'period', type: 'custom', preset: 'Tangent' },
  'exponential-period-labels': { route: 'period', type: 'custom', preset: 'Exponential' },
  'newton-period-labels': { route: 'period', type: 'custom', preset: 'Newton · Cube Roots of Unity' },
  julia: { type: 'julia' },
  'burning-ship': { type: 'custom', expression: '(|Re(z)| - i*|Im(z)|)^2 + c' },
  custom: { type: 'custom', expression: 'z*z + c + 0.1*sin(z)' },
  'medium-branch': { type: 'custom', expression: 'iflt(Re(z),0,z*z+c,z*z-c)', center: { x: 0.4, y: 0.1 }, deep: true, medium: true, optIn: true },
  'history-lag-direct': { type: 'custom', expression: 'z*z+c+0.1*zDelay(n/2)', optIn: true },
  'history-at-direct': { type: 'custom', expression: 'z*z+c+0.1*zAt(n/2)', optIn: true },
  'history-lag-trap': { type: 'custom', expression: 'z*z+c+0.1*zDelay(n/2)', route: 'trap', optIn: true },
  'history-linear-trap-ss2': { type: 'custom', expression: '0.5*z+0.125*zDelay(n/2)+c', route: 'trap', supersampling: 2, optIn: true },
  'history-julia-trap-ss2': { type: 'julia-custom', expression: '0.5*z+0.125*zAt(n/2)+c', route: 'trap', bitmap: true, supersampling: 2, optIn: true },
  'history-linear-trap': { type: 'custom', expression: '0.5*z+0.125*zAt(n/2)+c', route: 'trap', optIn: true },
  'history-direct': { type: 'custom', expression: '0.5*z+0.125*zDelay(n/2)+c', optIn: true },
  'history-direct-julia': { type: 'julia-custom', expression: '0.5*z+0.125*zAt(n/2)+c', juliaRe: 0.2, juliaIm: 0.1, optIn: true },
  'history-feedback': { type: 'custom', expression: 'z*z+c+0.2*zDelay(5)', optIn: true },
  'medium-history': { type: 'custom', expression: 'z*z+c+0.1*zDelay(n/2)', center: { x: 0.1, y: 0.4 }, deep: true, medium: true, optIn: true },
  'medium-zeta': { type: 'custom', expression: 'zeta(c)+z', center: { x: 0.1, y: 0.4 }, deep: true, medium: true, optIn: true },
  'medium-long-history': { type: 'custom', expression: '0.5*z+0.125*zDelay(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, medium: true, optIn: true },
  'deep-long-history': { type: 'custom', expression: '0.5*z+0.125*zDelay(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, optIn: true },
  'deep-long-history-ss2': { type: 'custom', expression: '0.5*z+0.125*zDelay(n/2)+c', center: { x: 0.1, y: 0.4 },
    deep: true, supersampling: 2, optIn: true },
  'deep-julia-history-ss2': { type: 'julia-custom', expression: '0.5*z+0.125*zAt(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true,
    supersampling: 2, juliaRe: 0.2, juliaIm: 0.1, optIn: true },
  'deep-history-branch': { type: 'custom', expression: 'iflt(Re(z),0,z*z+c,z*z-c)+0.1*zDelay(n/2)', center: { x: 0.3, y: 0.4 },
    deep: true, optIn: true },
  'deep-inside-sine': { ...fixedBenchView(10, 12, 6), ...insideSine },
  'deep-inside-rotation': { ...fixedBenchView(10, 12, 13), type: 'custom', expression: '(0.65+0.6i)*z+c', maxIter: 1000 },
  'deep-inside-ship': { ...fixedBenchView(10, 12, 13), type: 'custom', expression: '(|Re(z)| - i*|Im(z)|)^2 + c', maxIter: 1000 },
  'deep-inside-control': { ...fixedBenchView(10, 12, 13), route: 'mandelbrot', maxIter: 1000 },
  'deep-inside-julia': { ...fixedBenchView(10, 12, 13), ...insideSine, type: 'julia-custom',
    juliaRe: 0.1, juliaIm: 0.12, supersampling: 2 },
  'deep-inside-trap': { ...fixedBenchView(10, 12, 21), ...insideSine, route: 'trap', trapMode: 'distance_average' },
  'deep-inside-period': { ...fixedBenchView(10, 12, 21), ...insideSine, route: 'period' },
  'deep-pan-sine': { ...panView(350), ...insideSine },
  'deep-pan-control': { ...panView(350), route: 'mandelbrot' },
  'extreme-pan-sine': { ...panView(500), ...insideSine },
  'extreme-pan-control': { ...panView(500), route: 'mandelbrot' },
  'deep-integer-cancellation': { ...fixedBenchView(0, 0, 100), type: 'custom',
    expression: '((64^10+4)-64^10)*z+c', maxIter: 256 },
  'deep-ad-sine-no-bla': { ...fixedBenchView(10, 40, 13), type: 'custom', expression: '0.5*sin(z)+c', maxIter: 1000 },
  'deep-ad-sine': { ...fixedBenchView(10, 40, 21), type: 'custom', expression: '0.5*sin(z)+c', maxIter: 1000 },
  'deep-ad-sine-long': { ...fixedBenchView(10, 40, 21), type: 'custom', expression: '0.5*sin(z)+c',
    viewportSize: [377, 440], maxIter: 10000 },
  'deep-ad-tricorn': { ...fixedBenchView(10, 12, 21), type: 'custom', expression: 'conj(z)^2+c', maxIter: 1000 },
  'deep-ad-tail-escape': { ...fixedBenchView(10, 2, 100), type: 'custom', expression: 'Re(z)+i*|Im(z)|+0.04397*c',
    viewportSize: [377, 440], maxIter: 1000 },
  'deep-ad-tail-normal-exp': { ...fixedBenchView(0, 0, 45), type: 'custom', expression: '2*z-(0.3+0.2i)+c+0*|n|',
    z0: [0.3, 0.2], supersampling: 2, maxIter: 1000 },
  'deep-ad-tail-mixed': { ...fixedBenchView(0, 0, 100), type: 'custom', expression: '2*z-(0.3+0.2i)+c+0*|n|',
    z0: [0.3, 0.2], supersampling: 2, maxIter: 1000 },
  'deep-ad-tail-extreme': { ...fixedBenchView(0, 0, 350), type: 'custom', expression: '2*z-(0.3+0.2i)+c+0*|n|',
    z0: [0.3, 0.2], maxIter: 1400 },
  'deep-ad-tail-control': { ...fixedBenchView(10, 2, 100), route: 'mandelbrot', viewportSize: [377, 440], maxIter: 1000 },
  'deep-ad-history-control': { ...fixedBenchView(10, 40, 21), type: 'custom', expression: '0.5*z+0.125*zDelay(n/2)+c', maxIter: 1000 },
  'deep-ad-branch-control': { ...fixedBenchView(10, 40, 21), type: 'custom', expression: 'iflt(Re(z),0,0.5*z+c,0.4*z+c)', maxIter: 1000 },
  'deep-core-sine': { ...fixedBenchView(10, 40, 100), type: 'custom',
    expression: '0.5*sin(z)+c+0.00001*n', maxIter: 1000 },
  'deep-core-sine-extreme': { ...fixedBenchView(10, 40, 350), type: 'custom',
    expression: '0.5*sin(z)+c+0.00001*n', maxIter: 1000 },
  'deep-core-exponential': { ...fixedBenchView(10, 40, 45), type: 'custom',
    expression: '0.15*exp(z)+c+0.00001*n', maxIter: 1000 },
  'deep-core-tangent': { ...fixedBenchView(10, 40, 45), type: 'custom',
    expression: '0.1*tan(z)+c+0.00001*n', maxIter: 1000 },
  'deep-core-zeta': { ...fixedBenchView(-30, 10, 21), type: 'custom',
    expression: '0.3*zeta(z+2)+c', maxIter: 1000 },
  'deep-core-history': { ...fixedBenchView(10, 40, 100), type: 'custom',
    expression: '0.5*z+0.125*zDelay(n/2)+c', maxIter: 3000 },
  'deep-branch-trap': { ...fixedBenchView(10, 40, 100), type: 'custom', route: 'trap', trapMode: 'distance_average',
    expression: 'iflt(Re(z),0,0.2*sin(z)+c,0.4*sin(z)+c)', maxIter: 1000 },
  'deep-branch-period': { ...fixedBenchView(10, 40, 13), type: 'custom', route: 'period',
    expression: 'iflt(Re(z),0,0.2*sin(z)+c,0.4*sin(z)+c)', maxIter: 1000 },
  'deep-branch-ss2': { ...fixedBenchView(10, 40, 350), type: 'custom', supersampling: 2,
    expression: 'iflt(Re(z),0,0.2*sin(z)+c,0.4*sin(z)+c)', maxIter: 1000 },
  'deep-core-branch': { ...fixedBenchView(10, 40, 100), type: 'custom',
    expression: 'iflt(Re(z),0,0.2*sin(z)+c,0.4*sin(z)+c)', maxIter: 1000 },
  'deep-core-fold': { ...fixedBenchView(10, 12, 100), type: 'custom',
    expression: '(Re(z) - i*|Im(z)|)^2 + c', maxIter: 1000 },
  'deep-special-magnitude-cold': { ...fixedBenchView(10, 40, 350), type: 'custom', movingCenter: true,
    expression: '0.5*z+0.01*|z|*(1+i)+c+0.00001*n', maxIter: 1000 },
  'deep-special-sqrt-julia-cold': { ...fixedBenchView(10, 40, 100), type: 'julia-custom', movingCenter: true,
    expression: '0.1*sqrt(z+2)+c+0.00001*n', juliaRe: 0.1, juliaIm: 0.2, maxIter: 240 },
  'deep-special-zeta-precision': { ...fixedBenchView(10, 10, 350), type: 'custom', coldPrecision: true,
    expression: '0.1*zeta(c+2)+2*z+c', maxIter: 48 },
  'deep-special-zeta-julia-precision': { ...fixedBenchView(10, 10, 350), type: 'julia-custom', coldPrecision: true,
    expression: '0.1*zeta(c+2)+2*z+c', juliaRe: 0.1, juliaIm: 0.2, maxIter: 48 },
  'deep-special-gamma-precision': { ...fixedBenchView(10, 10, 500), type: 'custom', coldPrecision: true,
    expression: '0.02*(c+2)!+2*z+c', maxIter: 48 },
  'deep-special-mandelbrot-control': { ...fixedBenchView(10, 10, 350), route: 'mandelbrot', maxIter: 48 },
  'deep-coordinate-core': { ...fixedBenchView(10, 12, 350), type: 'custom', movingCenter: true,
    expression: '0.45*z+c+0.00001*n', maxIter: 2500 },
  'deep-coordinate-core-cold': { ...fixedBenchView(10, 12, 350), type: 'custom', movingCenter: true, shiftBits: 10,
    expression: '0.45*z+c+0.00001*n', maxIter: 2500 },
  'deep-coordinate-full-trap': { ...fixedBenchView(10, 12, 13), type: 'custom', route: 'trap', fullOrbit: true,
    expression: '0.45*z+c+0.00001*n', trapMode: 'distance_average', viewportSize: [160, 90], maxIter: 768 },
  'deep-coordinate-full-period': { ...fixedBenchView(10, 12, 13), type: 'custom', route: 'period', fullOrbit: true,
    expression: '0.45*z+c+0.00001*n', viewportSize: [320, 180], supersampling: 2, maxIter: 768 },
  'deep-coordinate-core-julia': { ...fixedBenchView(10, 12, 350), type: 'julia-custom', movingCenter: true,
    expression: '0.45*z+c+0.00001*n', juliaRe: 0.1, juliaIm: 0.12, maxIter: 2500 },
  'deep-coordinate-core-period': { ...fixedBenchView(10, 12, 350), type: 'custom', route: 'period', movingCenter: true,
    expression: '0.45*z+c+0.00001*n', maxIter: 2500 },
  'deep-coordinate-core-trap': { ...fixedBenchView(10, 12, 350), type: 'custom', route: 'trap', movingCenter: true,
    expression: '0.45*z+c+0.00001*n', trapMode: 'distance_closest', maxIter: 2500 },
  'deep-coordinate-core-buddha': { ...fixedBenchView(10, 12, 350), type: 'custom', route: 'buddha', coldTrajectory: true,
    expression: '0.45*z+c+0.00001*n', maxIter: 2500, rejected: true },
  'deep-coordinate-core-anti': { ...fixedBenchView(10, 12, 350), type: 'custom', route: 'buddha', coldTrajectory: true,
    expression: '0.45*(z-c)+c', z0: [0.1, 0.12], maxIter: 384, mode: 'antibuddha' },
  'deep-coordinate-nonuniform': { ...fixedBenchView(0, 0, 100), type: 'custom',
    expression: 'iflt(Re(c),0,0,5)+0.01*z', maxIter: 128 },
  'deep-coordinate-core-short': { ...fixedBenchView(10, 12, 13), type: 'custom', movingCenter: true,
    expression: '0.45*z+c+0.00001*n', maxIter: 2500 },
  'deep-coordinate-core-mandelbrot': { ...fixedBenchView(10, 12, 350), route: 'mandelbrot', movingCenter: true, shiftBits: 10, maxIter: 2500 },
  'deep-coordinate-core-cpu': { ...fixedBenchView(50, 12, 350), type: 'custom', directOnly: true,
    expression: '8*c+0.3+z', supersampling: 2, viewportSize: [384, 216], maxIter: 32 },
  'deep-core-mandelbrot-control': { ...fixedBenchView(10, 40, 100), route: 'mandelbrot', maxIter: 1000 },
  'deep-core-direct-history': { ...fixedBenchView(10, 40, 350), type: 'custom', directOnly: true,
    expression: '0.5*z+c+0.125*zDelay(n/2)', viewportSize: [25, 14], maxIter: 112 },
  'deep-core-direct-branch': { ...fixedBenchView(10, 40, 350), type: 'custom', directOnly: true,
    expression: 'iflt(Re(z),0,0.5*z+c,0.3*z+c)', viewportSize: [25, 14], maxIter: 112 },
  'deep-core-direct-sine': { ...fixedBenchView(10, 40, 45), type: 'custom', directOnly: true,
    expression: '0.5*sin(z)+c+0.0002*n', viewportSize: [15, 9], maxIter: 250 },
  'deep-prep-parameter-sine-cold': { ...fixedBenchView(10, 40, 350), type: 'custom', movingCenter: true,
    expression: '0.5*z+0.5*c+0.01*sin(2*c)+0.000001*n', maxIter: 1600 },
  'deep-prep-parameter-julia-cold': { ...fixedBenchView(12, 0, 100), type: 'julia-custom', movingCenter: true,
    juliaRe: 0.13, juliaIm: 0.04, expression: '0.5*z+0.08*cos(c)+0.01*exp(c)+0.001*tan(c)+c+0.000001*n', maxIter: 2000 },
  'deep-prep-branch-trap-cold': { ...fixedBenchView(10, 40, 100), type: 'custom', route: 'trap', movingCenter: true,
    trapMode: 'distance_average', expression: 'iflt(Re(z),0,0.4*z+c+0.03*cos(c),0.5*z+c+0.01*tan(c))+0.000001*n', maxIter: 1000 },
  'deep-prep-branch-period-cold': { ...fixedBenchView(10, 40, 100), type: 'custom', route: 'period', movingCenter: true,
    expression: 'iflt(Re(z),0,0.4*z+c+0.03*cos(c),0.5*z+c+0.01*tan(c))+0.000001*n', maxIter: 1000 },
  'deep-prep-dependent-zeta-cold': { ...fixedBenchView(-30, 10, 21), type: 'custom', movingCenter: true,
    expression: '0.3*zeta(z+2)+c', maxIter: 1000 },
  'deep-prep-dependent-tan-cold': { ...fixedBenchView(10, 40, 45), type: 'custom', movingCenter: true,
    expression: '0.1*tan(z)+c+0.00001*n', maxIter: 1000 },
  'deep-prep-dependent-sine-cold': { ...fixedBenchView(10, 40, 350), type: 'custom', movingCenter: true,
    expression: '0.5*sin(z)+c+0.00001*n', maxIter: 1000 },
  'deep-fold-precision-edge-a': { ...FOLD_PRECISION_EDGE[0], type: 'custom', expression: '(Re(z) - i*|Im(z)|)^2 + c' },
  'deep-fold-precision-edge-b': { ...FOLD_PRECISION_EDGE[1], type: 'custom', expression: '(Re(z) - i*|Im(z)|)^2 + c' },
  'deep-fold-precision-edge-a-mandelbrot': { ...FOLD_PRECISION_EDGE[0], route: 'mandelbrot' },
  'deep-fold-precision-edge-b-mandelbrot': { ...FOLD_PRECISION_EDGE[1], route: 'mandelbrot' },
  'deep-fold-imag': { type: 'custom', expression: '(Re(z) - i*|Im(z)|)^2 + c', deep: true, optIn: true,
    fixedCenter: ['-37925802726909515151922587', '113173847219368349693697288'], fixedScale: 87,
    fixedZoom: '3662778792569409234897085146163170' },
  'deep-fold-inside': { type: 'custom', expression: '(Re(z) - i*|Im(z)|)^2 + c', deep: true, optIn: true,
    fixedCenter: ['-303406421815276121215380696', '905390769672494241204208111'], fixedScale: 90,
    fixedZoom: '263065934005544714012537121814993432' },
  'deep-fold-permalink': { ...FOLD_PERMALINK, type: 'custom', expression: '(Re(z) - i*|Im(z)|)^2 + c' },
  'extreme-fold-permalink': { ...EXTREME_FOLD_PERMALINK, type: 'custom', expression: '(Re(z) - i*|Im(z)|)^2 + c' },
  'extreme-fold-permalink-mandelbrot': { ...EXTREME_FOLD_PERMALINK, route: 'mandelbrot' },
  'deep-fold-permalink-mandelbrot': { ...FOLD_PERMALINK, route: 'mandelbrot' },
  'period-user-polynomial': genericPolynomial,
  'period-user-polynomial-plain': { ...genericPolynomial, labels: false },
  'period-user-polynomial-dynamic': { ...genericPeriod, expression: 'z*z*z-0.36*z+c' },
  'period-user-sine': genericSine,
  'period-user-sine-plain': { ...genericSine, labels: false },
  'period-user-sine-julia': { ...genericSine, type: 'julia-custom', juliaRe: -0.14, juliaIm: 0.004, supersampling: 2 },
  'period-user-branch': genericBranch,
  'period-user-history': genericHistory,
  'period-user-mandelbrot': { ...genericPeriod, type: 'mandelbrot', expression: 'z^2+c' },
  'burning-ship-period-permalink': burningShipPeriodPermalink,
  'burning-ship-period-195': {
    type: 'custom', route: 'period', optIn: true, maxIter: 2000,
    periodStyle: { saturation: 0.78, lightness: 0.55 },
    expression: '(|Re(z)| - i*|Im(z)|)^2 + c', viewportSize: [1012, 606],
    fixedCenter: ['-8208836872336496908831922', '-13168654975709061288615087'],
    fixedZoom: '63550350559196687417813193824851', fixedScale: 84,
  },
  // 画面全体が周期 160 へゆっくり近づき、反復の上限までに 18 周しか回らない。
  'burning-ship-period-160': {
    type: 'custom', route: 'period', optIn: true, maxIter: 3000,
    expression: '(|Re(z)| - i*|Im(z)|)^2 + c', viewportSize: [754, 880],
    fixedCenter: ['-464361689726745555952068', '-810506848976306112800232'],
    fixedZoom: '1012712020406370159830195552960', fixedScale: 80,
  },
  // 画面全体が狭い帯を巡るカオス的な軌道で、周期を持つ画素がない。
  'burning-ship-chaotic-period': {
    type: 'custom', route: 'period', optIn: true, maxIter: 4000,
    expression: '(|Re(z)| - i*|Im(z)|)^2 + c', viewportSize: [1012, 636],
    fixedCenter: ['-8077876838365530915509892', '-12530379180792390551843156'],
    fixedZoom: '42522339043221377718378991745186', fixedScale: 84,
  },
  // 収束式の中に現れる小さい Mandelbrot 集合。縮みの遅い周期が多く、根へ収束する画素と隣り合う。
  'newton-copy-period': {
    type: 'custom', route: 'period', optIn: true, preset: 'Newton · Mandelbrot Copy', viewportSize: [754, 880],
    fixedCenter: ['103762935414616224', '0'], fixedZoom: '54763771468825231360', fixedScale: 58,
  },
  'burning-ship-period-permalink-plain': { ...burningShipPeriodPermalink, labels: false },
  'burning-ship-period-permalink-ss2': { ...burningShipPeriodPermalink, supersampling: 2 },
  'burning-ship-period-permalink-mandelbrot': { ...burningShipPeriodPermalink, type: 'mandelbrot', expression: 'z^2+c' },
  'burning-ship-period-permalink-normal': { ...burningShipPeriodPermalink, type: 'mandelbrot', route: 'mandelbrot', expression: 'z^2+c' },
  'uneven-tangent': UNEVEN_TANGENT,
  'uneven-tangent-period': { ...UNEVEN_TANGENT, route: 'period' },
  'uneven-power-period': { ...UNEVEN, route: 'period', expression: 'z^2.5 + c', shiftBits: 27,
    fixedCenter: ['-3965775909935601341244563', '-510352892041555229165861'], fixedScale: 82, fixedZoom: '158456325028528675187087900672' },
  'uneven-tanh-trap': { ...UNEVEN, route: 'trap', trapMode: 'distance_closest', expression: 'tanh(z*z) + c', shiftBits: 27,
    fixedCenter: ['-3809937816000903049192595', '-3699299515545099932757431'], fixedScale: 82, fixedZoom: '158456325028528675187087900672' },
  'uneven-tanh-tia': { ...UNEVEN, route: 'trap', trapMode: 'tia', expression: 'tanh(z*z) + c', shiftBits: 57,
    fixedCenter: ['-4091072435480983252461172938656037', '-3972152265715343676840315827631836'], fixedScale: 112, fixedZoom: '182687704666362864775460604089535377456991567872' },
  'boundary-mandel-6': { ...BOUNDARY, route: 'mandelbrot', maxIter: 5000, shiftBits: 59,
    fixedCenter: ['26720787776915035150976345353842', '-102272283845004836435964752570457'], fixedScale: 107,
    fixedZoom: '4051614142425457683887702916894556160000000000' },
  'boundary-mandel-50': { ...BOUNDARY, route: 'mandelbrot', maxIter: 10000, shiftBits: 344,
    fixedCenter: ['1661110424886047933798958596057897223243151585055881787604949321131263716560998933466778668470813343557818466466040455', '-6357800115404178697697857152629073134025013303297836340721227230633373405317864035198823849395662498461712196345104549'], fixedScale: 392,
    fixedZoom: '10631606919935943958973979715981150451341835568914068681732480319507197631272463356014242977958067477865007590856546320384000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000' },
  // 離れた画素が参照の先頭の近くへ何度も戻る Julia。定数 c を境界の点に取り、最初の点のまわりを描く。
  'boundary-julia-fold-7': { deep: true, optIn: true, viewportSize: [640, 360], type: 'julia-custom', preset: 'Quartic Fold Mirror', maxIter: 1000,
    fixedCenter: ['1140670148941214384128000', '-806104186925497595199488'], fixedScale: 80, fixedZoom: '12089258196146291747061760000000', juliaRe: 0.943540232522147, juliaIm: 0.6667937551225934 },
  'boundary-cubic-6': { ...BOUNDARY, type: 'custom', expression: 'z^3 + c', maxIter: 5000, shiftBits: 51,
    fixedCenter: ['-165961518438912513417276657683', '-619187504178057012494281421087'], fixedScale: 99,
    fixedZoom: '51878600814340288256252578680012800000000' },
  'boundary-cubic-15': { ...BOUNDARY, type: 'custom', expression: 'z^3 + c', maxIter: 5000, shiftBits: 97,
    fixedCenter: ['-11678519107527746116510883374697102508458751', '-43571463126673075480237871550499393068845827'], fixedScale: 145,
    fixedZoom: '323762218792267586768815557882308912343823679488000000000000000000000' },
  'boundary-ship-15': { ...BOUNDARY, type: 'custom', expression: '(|Re(z)| - i*|Im(z)|)^2 + c', maxIter: 5000, shiftBits: 129,
    fixedCenter: ['163157939830210236642179370268840613162024508259177167', '-235859258111464913131655655415935521454689040921899040'], fixedScale: 177,
    fixedZoom: '4875251439379608930652491480121921090387113832446584422400000000000000000000000000000000' },
  'boundary-cosine-15': { ...BOUNDARY, type: 'custom', expression: 'cos(z) + c', maxIter: 5000, shiftBits: 114,
    fixedCenter: ['4001647549270626015275007259385156022717195604213', '-7778994631687158054398921111101326969008313969488'], fixedScale: 162,
    fixedZoom: '4435949769626756537331824204260462221259686454440755200000000000000000000000000' },
  'boundary-tangent-15': { ...BOUNDARY, type: 'custom', expression: 'tan(z)^2 + c', maxIter: 5000, shiftBits: 116,
    fixedCenter: ['19041890987677777266071026707688027557391153475627', '8060009219855245270961328788608160900333552665085'], fixedScale: 164,
    fixedZoom: '50275656324183060386206758245440135876164079478374400000000000000000000000000000' },
  'boundary-sinh2-15': { ...BOUNDARY, type: 'custom', expression: 'sinh(z*z) + c', maxIter: 5000, shiftBits: 149,
    fixedCenter: ['-211225073347962656440577988069750358088892371098958304356763', '251168794103891613985945673537719229033354654890950016130103'], fixedScale: 197,
    fixedZoom: '6783287219328262700631507482295132635896849387505614256015933440000000000000000000000000000000000000' },
  'boundary-quartic-50': { ...BOUNDARY, type: 'custom', expression: 'z^4 + 0.3*z^2 + c', maxIter: 10000, shiftBits: 357,
    fixedCenter: ['53588634870891889988211384744960494027685346399289217497700961545888343115151172964571112420513422205204921537644833155450', '-63369990068602453696583818209366051407560861102284740187983131381952596732665520171271967109197480281267308616900575235464'], fixedScale: 405,
    fixedZoom: '736333717236238158157564663735002841988864266236838743130688176836278750713346300331032631778537862909610661294372893231153152000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000' },
  'boundary-power-13': { ...BOUNDARY, type: 'custom', expression: 'z^2.5 + c', maxIter: 1110, shiftBits: 58,
    fixedCenter: ['-2129194735103095514695582928975580', '-273997629084847016521517160426935'], fixedScale: 111,
    fixedZoom: '91343852333181432387730302044767688728495783936' },
  // 画面の一部だけが負の実軸をまたぐ。安定した画素が多く、CPU との照合に向く。
  'boundary-power-20': { ...BOUNDARY, shiftBits: 81, type: 'custom', expression: 'z^2.5 + c', maxIter: 1000, fixedCenter: ['2071200015262299045428328641548089054064', '-7416990302989767174607745487689420237756'], fixedScale: 133, fixedZoom: '1088903574147003083082798743781658276659200000000000000000000' },
  'boundary-logarithm-13': { ...BOUNDARY, type: 'custom', expression: 'ln(z^2+1) + c*z^2', maxIter: 1110, shiftBits: 58, z0: [1,0],
    fixedCenter: ['-1412467245014068705521786985082295', '-2868744413273242109373480820090003'], fixedScale: 111,
    fixedZoom: '91343852333181432387730302044767688728495783936' },
  'boundary-newton-13': { ...BOUNDARY, type: 'custom', preset: 'Newton · Cube Roots of Unity', maxIter: 1110, shiftBits: 58,
    fixedCenter: ['-3404836726334404500720288348878556', '134195289544052351378526621475986'], fixedScale: 111,
    fixedZoom: '91343852333181432387730302044767688728495783936' },
  'boundary-bessel-13': { ...BOUNDARY, type: 'custom', preset: 'Newton · Bessel Zeros', maxIter: 1110, shiftBits: 58,
    fixedCenter: ['10829616041923940277195276102551844', '-212801999035580212448478498764508'], fixedScale: 111,
    fixedZoom: '91343852333181432387730302044767688728495783936' },
  'boundary-cubic-6-period': { ...BOUNDARY, type: 'custom', route: 'period', expression: 'z^3 + c', maxIter: 5000, shiftBits: 51,
    fixedCenter: ['-165961518438912513417276657683', '-619187504178057012494281421087'], fixedScale: 99,
    fixedZoom: '51878600814340288256252578680012800000000' },
  'boundary-cosine-15-period': { ...BOUNDARY, type: 'custom', route: 'period', expression: 'cos(z) + c', maxIter: 5000, shiftBits: 114,
    fixedCenter: ['4001647549270626015275007259385156022717195604213', '-7778994631687158054398921111101326969008313969488'], fixedScale: 162,
    fixedZoom: '4435949769626756537331824204260462221259686454440755200000000000000000000000000' },
  'boundary-cubic-15-trap': { ...BOUNDARY, type: 'custom', route: 'trap', expression: 'z^3 + c', trapMode: 'distance_average', maxIter: 5000, shiftBits: 97,
    fixedCenter: ['-11678519107527746116510883374697102508458751', '-43571463126673075480237871550499393068845827'], fixedScale: 145,
    fixedZoom: '323762218792267586768815557882308912343823679488000000000000000000000' },
  'boundary-mandel-15-trap': { ...BOUNDARY, type: 'custom', route: 'trap', expression: 'z^2 + c', trapMode: 'tia', maxIter: 5000, shiftBits: 122,
    fixedCenter: ['246456040198332669909228725629214461355198638802611', '-943295651715935373998519633717745838634871634146223'], fixedScale: 170,
    fixedZoom: '297968615416404757518698137798463435994620077369878118400000000000000000000000000000' },
  'deep-burning-ship': { type: 'custom', expression: '(|Re(z)| - i*|Im(z)|)^2 + c', deep: true, optIn: true,
    fixedCenter: ['-4707305793869401297105611545301504986', '-93804078832300246994209757403861620'], fixedScale: 121,
    fixedZoom: '813082245154623842945682061024066273280000000000000000' },
  'deep-tricorn': { type: 'custom', expression: 'conj(z)^2+c', center: { x: -2, y: 0 }, deep: true, optIn: true },
  'deep-sine': { type: 'custom', expression: 'z*z+c+0.1*sin(z)', center: { x: 0.1, y: 0.4 }, deep: true, optIn: true },
  'deep-smooth-ss': { type: 'custom', expression: 'z^2+2*c', center: { x: 0, y: 0.5 }, deep: true, supersampling: 2, optIn: true },
  'deep-trap': { type: 'custom', route: 'trap', center: { x: 0.1, y: 0.4 }, deep: true, optIn: true },
  'deep-history-trap': { type: 'custom', route: 'trap', expression: '0.5*z+0.125*zDelay(n/2)+c',
    center: { x: 0.1, y: 0.4 }, deep: true, optIn: true },
  'deep-tail-period-history': { type: 'custom', route: 'period', expression: '0.5*z+0.125*zDelay(n/2)+c',
    center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-tail-period-julia-ss2': { type: 'julia-custom', route: 'period', expression: '0.5*z+0.125*zAt(n/2)+c',
    center: { x: 0.1, y: 0.4 }, juliaRe: -0.5, juliaIm: 0.2, supersampling: 2, deep: true, zoomPower: 13, optIn: true },
  'deep-tail-period-sine': { type: 'custom', route: 'period', preset: 'Sine', center: { x: 0.1, y: 0.1 },
    deep: true, zoomPower: 13, optIn: true },
  'deep-tail-period-escaped': { type: 'custom', route: 'period', expression: 'z+c+0.01*zDelay(n/2)',
    center: { x: 1, y: 0 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-average-history': { type: 'custom', route: 'trap', trapMode: 'distance_average', trapThreshold: 0.9,
    expression: '0.5*z+0.125*zDelay(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-average-julia-ss2': { type: 'julia-custom', route: 'trap', trapMode: 'distance_average', trapShape: 'point',
    expression: '0.5*z+0.125*zAt(n/2)+c', center: { x: 0.1, y: 0.4 }, juliaRe: -0.5, juliaIm: 0.2,
    supersampling: 2, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-farthest-history': { type: 'custom', route: 'trap', trapMode: 'distance_farthest', trapShape: 'point', trapThreshold: 1.2,
    expression: '0.5*z+0.125*zDelay(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-average-bitmap': { type: 'custom', route: 'trap', trapMode: 'distance_average', bitmap: true, trapSize: 2.5, trapThreshold: 0.95,
    expression: '0.5*z+0.125*zAt(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-nearest-point': { type: 'custom', route: 'trap', trapMode: 'distance_closest', trapShape: 'point',
    expression: '0.5*z+0.125*zDelay(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-capture-first': { type: 'custom', route: 'trap', trapMode: 'capture_first', trapShape: 'point', trapThreshold: 0.6,
    expression: '0.5*z+0.125*zAt(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-average-rotated-line': { type: 'custom', route: 'trap', trapMode: 'distance_average', trapShape: 'line', trapAngle: 0.37,
    expression: '0.5*z+0.125*zDelay(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-triangle': { type: 'custom', route: 'trap', trapMode: 'distance_average', trapShape: 'triangle', trapAngle: 0.37,
    expression: '0.5*z+0.125*zDelay(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-parabola': { type: 'custom', route: 'trap', trapMode: 'distance_farthest', trapShape: 'parabola', trapAngle: 0.37,
    expression: '0.5*z+0.125*zDelay(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-escaped-average': { type: 'custom', route: 'trap', trapMode: 'distance_average', bitmap: true, trapSize: 2.5,
    expression: 'z+0.04991*c', ...fixedBenchView(10, 1, 13), supersampling: 0 },
  'deep-trap-escaped-point': { type: 'custom', route: 'trap', trapMode: 'distance_average', trapShape: 'point',
    expression: 'z+0.04991*c', ...fixedBenchView(10, 1, 13) },
  'deep-trap-tia-history': { type: 'custom', route: 'trap', trapMode: 'tia',
    expression: '0.5*z+0.125*zDelay(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-bitmap-nearest': { type: 'custom', route: 'trap', bitmap: true, trapMode: 'distance_closest', trapSize: 2.5,
    expression: '0.5*z+0.125*zDelay(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-bitmap-farthest': { type: 'custom', route: 'trap', bitmap: true, trapMode: 'distance_farthest', trapSize: 2.5, trapThreshold: 0.95,
    expression: '0.5*z+0.125*zAt(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-bitmap-capture-first': { type: 'julia-custom', route: 'trap', bitmap: true, trapMode: 'capture_first', trapSize: 2.5,
    trapThreshold: 0.95, juliaRe: -0.5, juliaIm: 0.2, trapStart: 151,
    expression: '0.5*z+0.125*zAt(n/2)+c', center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-trap-bitmap-quantization-edge': { type: 'custom', route: 'trap', bitmap: true, trapMode: 'distance_closest', trapSize: 2.5,
    bitmapEdge: 'quantization', supersampling: 0, expression: 'c', center: { x: 0.1, y: 0.4 },
    deep: true, zoomPower: 13, optIn: true },
  'deep-trap-bitmap-alpha-edge': { type: 'custom', route: 'trap', bitmap: true, trapMode: 'distance_closest', trapSize: 2.5,
    bitmapEdge: 'same-alpha', supersampling: 0, expression: 'c', center: { x: 0.1, y: 0.4 },
    deep: true, zoomPower: 13, optIn: true },
  'deep-trap-bitmap-fallback-edge': { type: 'custom', route: 'trap', bitmap: true, trapMode: 'capture_first', trapSize: 2.5,
    trapThreshold: 0.4,
    bitmapEdge: 'different-alpha', supersampling: 0, expression: 'c', center: { x: 0.1, y: 0.4 },
    deep: true, zoomPower: 13, optIn: true },
  'deep-trap-bitmap-escaped-uv': { type: 'custom', route: 'trap', bitmap: true, trapMode: 'distance_closest', trapSize: 2.5,
    bitmapEdge: 'escaped-uv', supersampling: 0, expression: 'z+0.04991*c', center: { x: 0.1, y: 0 },
    deep: true, zoomPower: 13, optIn: true },
  'deep-trap-bitmap-escaped-first-ss2': { type: 'custom', route: 'trap', bitmap: true, trapMode: 'capture_first', trapSize: 2.5,
    trapThreshold: 0.4, trapStart: 150, trapTx: 0.85, trapTy: 0.15, expression: 'z+0.04991*c', center: { x: 0.1, y: 0 },
    deep: true, zoomPower: 13, optIn: true },
  'deep-orbit-radius-period-85': { ...orbitRadiusEdge(85), route: 'period' },
  'deep-orbit-radius-period-86': { ...orbitRadiusEdge(86), route: 'period' },
  'deep-orbit-radius-ring-85': { ...orbitRadiusEdge(85), route: 'trap', trapMode: 'distance_closest', trapThreshold: 2 },
  'deep-orbit-radius-ring-86': { ...orbitRadiusEdge(86), route: 'trap', trapMode: 'distance_closest', trapThreshold: 2 },
  'deep-orbit-radius-ring-ss2': { ...orbitRadiusEdge(85), route: 'trap', trapMode: 'distance_closest', trapThreshold: 2, supersampling: 2 },
  'deep-orbit-radius-period-ss2': { ...orbitRadiusEdge(85), route: 'period', supersampling: 2 },
  'deep-trap-standard-control': DEEP_TRAP_CONTROL,
  'deep-trap-standard-control-ss2': { ...DEEP_TRAP_CONTROL, supersampling: 2 },
  'deep-trap-standard-zero-im': { ...DEEP_TRAP_CONTROL, fixedCenter: [DEEP_TRAP_CONTROL.fixedCenter[0], '0'] },
  'deep-trap-standard-zero-im-ss2': { ...DEEP_TRAP_CONTROL, fixedCenter: [DEEP_TRAP_CONTROL.fixedCenter[0], '0'], supersampling: 2 },
  'deep-capture-history': { type: 'custom', route: 'trap', captureStep: 5, expression: '0.5*z+0.125*zDelay(n/2)+c',
    center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-capture-history-bitmap': { type: 'custom', route: 'trap', captureStep: 5, bitmap: true, expression: '0.5*z+0.125*zDelay(n/2)+c',
    center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-capture-julia-ss2': { type: 'julia-custom', route: 'trap', captureStep: 8, bitmap: true, expression: '0.5*z+0.125*zAt(n/2)+c',
    center: { x: 0.1, y: 0.4 }, juliaRe: -0.5, juliaIm: 0.2, supersampling: 2, deep: true, zoomPower: 13, optIn: true },
  'deep-capture-last': { type: 'custom', route: 'trap', captureStep: 1000, expression: '0.5*z+0.125*zDelay(n/2)+c',
    center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, optIn: true },
  'deep-tail-period-transfer-only': { type: 'custom', route: 'period', expression: '0.5*z+0.125*zDelay(n/2)+c',
    center: { x: 0.1, y: 0.4 }, deep: true, zoomPower: 13, fullOrbit: true, optIn: true },
  'deep-history-period': { type: 'custom', route: 'period', expression: '0.5*z+0.125*zDelay(n/2)+c',
    center: { x: 0.1, y: 0.4 }, deep: true, optIn: true },
  'deep-history-buddhabrot': { type: 'custom', expression: '0.5*z+0.125*zDelay(n/2)+c', route: 'buddha', center: { x: 1, y: 0 }, deep: true, optIn: true, rejected: true },
  'history-buddhabrot': { type: 'custom', expression: '0.5*z+0.125*zDelay(n/2)+c', route: 'buddha', optIn: true },
  'history-at-anti': { type: 'custom', expression: '0.5*z+0.125*zAt(n/2)+c', route: 'buddha', mode: 'antibuddha', optIn: true },
  'history-lag-anti': { type: 'custom', expression: 'z*z+c+0.1*zDelay(n/2)', route: 'buddha', mode: 'antibuddha', optIn: true },
  'history-fixed-anti': { type: 'custom', expression: '0.5*z+0.125*zDelay(5)+c', route: 'buddha', mode: 'antibuddha', optIn: true },
  'history-anti-buddhabrot': { type: 'custom', expression: '0.5*z+0.125*zDelay(n/2)+c', route: 'buddha', mode: 'antibuddha', optIn: true },
  // Continuous の比較に使った境界画角。有限の同じ乱数列で軌道・投影を個別計測する。
  'deep-buddha-sample-boundary': { type: 'mandelbrot', route: 'buddha', deep: true, optIn: true,
    viewportSize: [377, 440], maxIter: 1000, fixedScale: 80,
    center: { x: -0.743643887037151, y: -0.13182590420533 },
    fixedCenter: [-899010295637796494245888n, -159367739287868157198336n],
    fixedZoom: 32000n << 80n, mixedTrajectories: true },
  'deep-buddha-quadratic-permalink': { type: 'mandelbrot', route: 'buddha', deep: true, optIn: true,
    viewportSize: [377, 440], maxIter: 1000, fixedScale: 64,
    fixedCenter: [1999622954866232969n, -11757899915840301658n],
    fixedZoom: 36824378704135490510405163n, mixedTrajectories: true },
  // 中心軌道は非脱出だが、ほとんどの標本はそれぞれの反復で脱出する。
  'deep-buddha-expanding-linear': { ...fixedBenchView(0, 0, 100), type: 'custom',
    route: 'buddha', expression: '4*z+c', viewportSize: [377, 440], maxIter: 640, mixedTrajectories: true },
  'deep-buddha-rotated-linear': { ...fixedBenchView(0, 0, 100), type: 'custom',
    route: 'buddha', expression: '(2+i)*z+0.75*c', viewportSize: [377, 440], maxIter: 640, mixedTrajectories: true },
  'deep-buddha-driven-sine': { ...fixedBenchView(0, 0, 100), type: 'custom', route: 'buddha',
    expression: '2*z+sin(c)', viewportSize: [377, 440], maxIter: 640, mixedTrajectories: true },
  'deep-buddha-driven-exponential': { ...fixedBenchView(0, 0, 100), type: 'custom', route: 'buddha',
    expression: '(2+i)*z+(exp(c)-1)', viewportSize: [377, 440], maxIter: 640, mixedTrajectories: true },
  'deep-buddha-analytic-sine': { ...fixedBenchView(0, 0, 100), type: 'custom', route: 'buddha',
    expression: '2*z+sin(z)+c', viewportSize: [377, 440], maxIter: 640, mixedTrajectories: true },
  'deep-buddha-analytic-cubic': { ...fixedBenchView(0, 0, 100), type: 'custom', route: 'buddha',
    expression: '(2+i)*z+0.25*z^3+c', viewportSize: [377, 440], maxIter: 640, mixedTrajectories: true },
  'deep-buddha-analytic-sine-350': { ...fixedBenchView(0, 0, 350), type: 'custom', route: 'buddha',
    expression: '2*z+sin(z)+c', viewportSize: [377, 440], maxIter: 1600, mixedTrajectories: true },
  'deep-buddha-mixed-sine': { ...fixedBenchView(0, 0, 100), type: 'custom', route: 'buddha',
    expression: '2*z+sin(z+c)', viewportSize: [377, 440], maxIter: 640, mixedTrajectories: true },
  'deep-buddha-centered-sine': { ...fixedBenchView(25, 0, 100), type: 'custom', route: 'buddha',
    expression: '2*z+sin(z+c-0.5)-0.25', z0: [0.25, 0], viewportSize: [377, 440], maxIter: 640, mixedTrajectories: true },
  'deep-buddha-high-order-linear': { ...fixedBenchView(0, 0, 20), type: 'custom', route: 'buddha',
    expression: '4*z+c^2', viewportSize: [377, 440], maxIter: 320, mixedTrajectories: true },
  'deep-buddha-high-order-cubic': { ...fixedBenchView(25, 0, 15), type: 'custom', route: 'buddha',
    expression: '2*z+(z+c-0.5)^3-0.25', z0: [0.25, 0], viewportSize: [377, 440], maxIter: 256, mixedTrajectories: true },
  'deep-buddha-nonfixed-polynomial': { ...fixedBenchView(0, 0, 100),
    fixedCenter: [String((1n << BigInt(Math.ceil(100*Math.log2(10))+64))/(3n*10n**100n)),
      String(-(1n << BigInt(Math.ceil(100*Math.log2(10))+64))/(7n*10n**100n))],
    type: 'custom', route: 'buddha', expression: '2*z+z*c+c', viewportSize: [377, 440], maxIter: 640, mixedTrajectories: true },
  'deep-buddha-nonfixed-sine': { ...fixedBenchView(0, 0, 100),
    fixedCenter: [String((1n << BigInt(Math.ceil(100*Math.log2(10))+64))/(3n*10n**100n)),
      String(-(1n << BigInt(Math.ceil(100*Math.log2(10))+64))/(7n*10n**100n))],
    type: 'custom', route: 'buddha', expression: '2*z+sin(z+c)', viewportSize: [377, 440], maxIter: 640, mixedTrajectories: true },
  'deep-buddha-nonfixed-exp': { ...fixedBenchView(0, 0, 100),
    fixedCenter: [String((1n << BigInt(Math.ceil(100*Math.log2(10))+64))/(3n*10n**100n)),
      String(-(1n << BigInt(Math.ceil(100*Math.log2(10))+64))/(7n*10n**100n))],
    type: 'custom', route: 'buddha', expression: '2*z+exp(z+c)-1', viewportSize: [377, 440], maxIter: 640, mixedTrajectories: true },
  'deep-buddha-moving-polynomial': { ...fixedBenchView(70,21,350), type:'custom', route:'buddha',
    expression:'z^3+c', viewportSize:[377,440], maxIter:256, mixedTrajectories:true },
  'deep-buddha-moving-division': { ...fixedBenchView(30,12,350), type:'custom', route:'buddha',
    expression:'2*z+sin(z/(2+z))+c', viewportSize:[377,440], maxIter:256, mixedTrajectories:true },
  'deep-buddha-history-expanding': { ...fixedBenchView(0,0,100), type:'custom', route:'buddha',
    fixedCenter:[String((1n<<BigInt(Math.ceil(100*Math.log2(10))+64))/(3n*10n**100n)),
      String(-(1n<<BigInt(Math.ceil(100*Math.log2(10))+64))/(7n*10n**100n))],
    expression:'2*z+c+0.25*zDelay(2)', viewportSize:[377,440], maxIter:640, mixedTrajectories:true },
  'deep-buddha-high-order-exp': { ...fixedBenchView(0,0,15), type:'custom', route:'buddha',
    expression:'2*z+(exp(z+c)-1-(z+c))', viewportSize:[377,440], maxIter:256, mixedTrajectories:true },
  'deep-buddha-moving-zeta': { ...fixedBenchView(0,0,350), type:'julia-custom', route:'buddha',
    fixedCenter:[String((1n<<BigInt(Math.ceil(350*Math.log2(10))+64))/10000n),'0'], center:{x:0.0001,y:0},
    juliaRe:0.0001, juliaIm:0, expression:'2*z+z^2+0.00001*zeta(c+2)', viewportSize:[377,440], maxIter:64, mixedTrajectories:true },
  'deep-buddha-rotating-high-order': { ...fixedBenchView(0, 0, 15), type: 'custom', route: 'buddha',
    expression: '(2+i)*z+0.5*(z+c)^3', viewportSize: [377, 440], maxIter: 256, mixedTrajectories: true },
  'deep-anti-buddhabrot': { type: 'custom', expression: 'c', route: 'buddha', mode: 'antibuddha', center: { x: 1, y: 0 }, deep: true, optIn: true },
  'deep-period': { type: 'custom', route: 'period', center: { x: -1, y: 0 }, deep: true, optIn: true },
  newton: { type: 'custom', preset: 'Newton · Cube Roots of Unity' },
  'newton-orbit-trap': { route: 'trap', type: 'custom', preset: 'Newton · Cube Roots of Unity' },
  'newton-buddhabrot': { route: 'buddha', type: 'custom', preset: 'Newton · Cube Roots of Unity' },
  'formula-zeta-origin': { type: 'custom', preset: 'Newton · Zeta Zeros', optIn: true },
  'formula-bessel-far': { type: 'custom', preset: 'Newton · Bessel Zeros', center: { x: 10, y: -2 }, optIn: true },
  'formula-bessel-newton': { type: 'custom', preset: 'Newton · Bessel Zeros', optIn: true },
  'formula-zeta': { type: 'custom', preset: 'Riemann zeta', center: { x: -3, y: 0 }, optIn: true },
  'formula-zeta-high': { type: 'custom', preset: 'Riemann zeta', center: { x: 0.5, y: -79 }, optIn: true },
  'formula-invariant-zeta': { type: 'custom', expression: 'zeta(c+2)+0.8*z', center: { x: -4, y: 0 }, optIn: true },
  'medium-invariant-zeta': { type: 'custom', expression: 'zeta(c+2)+0.8*z', center: { x: -4, y: -0.1 }, deep: true, medium: true, optIn: true },
  'deep-invariant-zeta': { type: 'custom', expression: 'zeta(c+2)+0.8*z', center: { x: -4, y: -0.1 }, deep: true, optIn: true },
  'formula-invariant-zeta-ss2': { type: 'custom', expression: 'zeta(c+2)+0.8*z', center: { x: -4, y: 0 }, supersampling: 2, optIn: true },
  'julia-invariant-zeta': { type: 'julia-custom', expression: 'zeta(c*c-3)+0.8*z', juliaRe: 0.3, juliaIm: 0.2, optIn: true },
  'formula-invariant-zeta-buddha': { route: 'buddha', type: 'custom', expression: 'zeta(c+2)+0.8*z', center: { x: -4, y: 0 }, optIn: true },
  'formula-invariant-zeta-anti-buddha': { route: 'buddha', mode: 'antibuddha', type: 'custom', expression: 'zeta(c+2)+0.8*z', center: { x: -4, y: 0 }, optIn: true },
  'formula-invariant-zeta-trap': { route: 'trap', type: 'custom', expression: 'zeta(c+2)+0.8*z', center: { x: -4, y: 0 }, bitmap: true, optIn: true },
  'formula-invariant-zeta-period': { route: 'period', type: 'custom', expression: 'zeta(c*c-3)+z', center: { x: -5, y: 0 }, optIn: true },
  'formula-zeta-newton': { type: 'custom', preset: 'Newton · Zeta Zeros', center: { x: 0.5, y: -17.5 }, optIn: true },
  'rotate-quarter': { type: 'custom', expression: 'rotate(z*z, -pi/2) + c', rotateView: true },
  'rotate-variable': { type: 'custom', expression: 'rotate(z*z, Re(z)) + c', rotateView: true },
  'orbit-trap': { route: 'trap', type: 'custom', expression: 'z*z + c + 0.1*sin(z)' },
  'tia-certified-shallow': { route: 'trap', trapMode: 'tia', certifiedTia: true, viewportSize: [377,440], maxIter: 128 },
  'tia-certified-deep': { ...fixedBenchView(150,25,100), route: 'trap', trapMode: 'tia', certifiedTia: true, type: 'custom', expression: 'z^3+c', viewportSize: [377,440], maxIter: 64 },
  'orbit-trap-bitmap': { route: 'trap', bitmap: true },
  'sine-trap-bitmap': { route: 'trap', type: 'custom', preset: 'Sine', bitmap: true, optIn: true },
  'sine-trap-bitmap-ss4': { route: 'trap', type: 'custom', preset: 'Sine', bitmap: true, supersampling: 4, optIn: true },
  'julia-sine-trap-bitmap': { route: 'trap', type: 'julia-custom', preset: 'Sine', bitmap: true, juliaRe: -0.5, juliaIm: 0.23, optIn: true },
  'exponential-trap-bitmap': { route: 'trap', type: 'custom', preset: 'Exponential', bitmap: true, optIn: true },
  'orbit-trap-bitmap-no-ss': { route: 'trap', bitmap: true, supersampling: 0, optIn: true },
  buddhabrot: { route: 'buddha' },
  'anti-buddhabrot': { route: 'buddha', mode: 'antibuddha' },
  'julia-buddhabrot': { route: 'buddha', type: 'julia' },
  'rotate-buddhabrot': { route: 'buddha', type: 'custom', expression: 'rotate(z*z, Re(z)) + c', rotateView: true },
}

// 4096列の画像なら量子化の境界で最終 RGB も変わる。中間の行境界は避ける。
function bitmapEdgeTexture(edge) {
  const bitmapWidth = 4096
  const u = edge === 'quantization' || edge === 'escaped-uv' ? 1000.5 / 4095 : 1001 / bitmapWidth
  const bitmapData = new Uint8ClampedArray(bitmapWidth * 2 * 4)
  for (let i = 0; i < bitmapWidth * 2; i++) {
    const column = i % bitmapWidth
    bitmapData.set([column < 1001 ? 12 : 248, 80, 191, edge === 'different-alpha' && column < 1001 ? 127 : 255], 4 * i)
  }
  return { bitmapWidth, bitmapHeight: 2, bitmapData, tx: (edge === 'escaped-uv' ? 0.04991 * 0.1 : 0.1) + (0.5 - u) * 2.5, ty: edge === 'escaped-uv' ? 0.0001 : -0.3999 }
}

function settingsFor(spec, cpu, workload, maxIter) {
  const buddha = spec.route === 'buddha'
  const standardSize = !cpu && (!spec.route || spec.route === 'mandelbrot')
  const period = spec.route === 'period'
  const periodSize = period || spec.periodSize
  // 画角を変えずに画素数を増やすため、ケースごとに縦横比を保つ。
  const size = Math.round((spec.deep ? 10 : periodSize ? 50 : standardSize ? 60 : 40) * (buddha ? 1 : Math.sqrt(workload)))
  return {
    width: spec.viewportSize ? Math.round(spec.viewportSize[0] * Math.sqrt(workload)) : 16 * size,
    height: spec.viewportSize ? Math.round(spec.viewportSize[1] * Math.sqrt(workload)) : (periodSize ? 12 : 9) * size,
    maxIter: maxIter ?? spec.maxIter ?? (spec.fixedCenter ? 1000 : spec.deep ? 256 : periodSize ? 1000 : standardSize ? 384 : 256),
    center: spec.fixedCenter
      ? spec.center ?? { x: Number(spec.fixedCenter[0]) / 2**spec.fixedScale, y: -Number(spec.fixedCenter[1]) / 2**spec.fixedScale }
      : spec.center ?? { x: spec.rotateView || (period && spec.type?.startsWith('julia')) ? 0 : -0.5, y: spec.rotateView ? -0.5 : 0 },
    zoom: spec.zoomPower != null ? 10 ** spec.zoomPower : spec.fixedZoom ? Number(spec.fixedZoom) / 2**spec.fixedScale :
      spec.deep ? 10 ** (spec.medium ? 6 : 45) : 1,
    ...(spec.zoomPower == null ? {} : { zoomPower: spec.zoomPower, zoomText: benchmarkZoomText(`1e${spec.zoomPower}`) }),
    escapeRadius: 4,
    fractalType: spec.type ?? 'mandelbrot',
    iterationFunction: spec.expression ?? QUADRATIC,
    z0Real: spec.z0?.[0] ?? 0,
    z0Imag: spec.z0?.[1] ?? 0,
    // リビジョン間で内部座標の規約が異なっても、同じ Julia 集合を描画する。
    juliaRe: spec.juliaRe ?? -0.7,
    juliaIm: spec.juliaIm ?? 0,
    smooth: true,
    supersampling: spec.supersampling ?? (spec.bitmap ? 2 : 0),
    ...(spec.bitmap ? {
      trapSpec: {
        mode: spec.trapMode ?? (spec.captureStep ? 'capture_step' : 'distance_closest'), captureStep: spec.captureStep,
        shape: 'bitmap', size: spec.trapSize ?? 1, threshold: spec.trapThreshold, startIter: spec.trapStart,
        ...(spec.bitmapEdge ? bitmapEdgeTexture(spec.bitmapEdge) : {
          bitmapWidth: 2, bitmapHeight: 2, tx: spec.trapTx, ty: spec.trapTy,
          bitmapData: Uint8ClampedArray.of(255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 255, 0, 0, 0, 0),
        }),
      },
    } : spec.route === 'trap' ? { trapSpec: {
      mode: spec.trapMode ?? (spec.captureStep ? 'capture_step' : 'distance_closest'), captureStep: spec.captureStep,
      shape: spec.trapShape ?? 'ring', size: spec.trapSize ?? 0.5, threshold: spec.trapThreshold, angle: spec.trapAngle,
    } } : {}),
    ...(buddha ? {
      samples: (spec.deep ? 1024 : 100_000) * workload, sampleSeed: SEED, mode: spec.mode ?? 'buddha', buddhaBandMode: 'perPoint',
      paletteName: 'Preset-05', samplingRange: 'current',
    } : {}),
  }
}

async function createGpu(backend) {
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) throw new Error('WebGPU adapter unavailable for ' + backend)
  const { vendor, architecture, device: adapterDevice, description, isFallbackAdapter } = adapter.info
  const swift = architecture.toLowerCase().includes('swiftshader')
  if (backend === 'swift' && !swift) throw new Error('Expected SwiftShader, got ' + vendor + ' ' + architecture)
  if (backend === 'native' && (swift || isFallbackAdapter)) {
    throw new Error('Expected a hardware adapter, got ' + vendor + ' ' + architecture)
  }
  const timestamps = adapter.features.has('timestamp-query')
  const device = await adapter.requestDevice({ requiredFeatures: timestamps ? ['timestamp-query'] : [] })
  return { adapter: { vendor, architecture, device: adapterDevice, description, isFallbackAdapter }, device, timestamps }
}

// 1 回の描画がこれを超えたら、その版の失敗として次の条件へ進む。
const STALL_MS = 60_000

/**
 * WebGPU の検証エラーは例外にならないため、どちらの版の処理で起きたかをここで確かめる。
 * WGSL が不正な場合は描画の完了を待つ処理が終わらないことがあるので、コンパイル結果も同時に見張る。
 */
async function guardGpu(state, action) {
  const { device } = state
  device?.pushErrorScope('validation')
  let timeout
  const watch = Promise.withResolvers()
  state.onShaderError = message => watch.reject(new Error('WGSL: ' + message))
  let failure
  let result
  try {
    timeout = setTimeout(() => watch.reject(new Error('Did not finish within ' + STALL_MS / 1000 + ' s')), STALL_MS)
    const work = action()
    // 見張り側が先に失敗した後の例外は、未処理の拒否にしない。
    work.catch(() => {})
    result = await Promise.race([work.finally(() => { state.pending = false }), watch.promise])
  } catch (error) {
    failure = error
    // 終わらない処理が残るデバイスは、以降の条件に使わない。
    if (state.pending) state.abandoned = true
  } finally {
    clearTimeout(timeout)
    state.onShaderError = null
  }
  const validation = await device?.popErrorScope()
  if (failure) throw failure
  if (validation) throw new Error(validation.message)
  return result
}

function createTimer(gpu) {
  const state = { device: gpu?.device, pending: false, abandoned: false, onShaderError: null, shaders: null }
  const guard = (action) => {
    state.pending = true
    return guardGpu(state, action)
  }
  if (!gpu?.timestamps) {
    return {
      device: gpu?.device,
      state,
      guard,
      measure: (render) => guard(async () => {
        const start = performance.now()
        const output = await render()
        return { wallMs: performance.now() - start, gpuMs: null, output }
      }),
      close() {},
    }
  }
  const { device } = gpu
  const byteSize = QUERY_CAPACITY * BigUint64Array.BYTES_PER_ELEMENT
  const querySet = device.createQuerySet({ type: 'timestamp', count: QUERY_CAPACITY })
  const resolved = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const staging = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
  let count = 0
  const codes = new WeakMap()

  function getMethod(target, property) {
    const value = Reflect.get(target, property, target)
    return typeof value === 'function' ? value.bind(target) : value
  }

  const instrumented = new Proxy(device, {
    get(target, property) {
      if (property === 'createShaderModule') {
        return (descriptor) => {
          const module = target.createShaderModule(descriptor)
          codes.set(module, descriptor.code)
          // 製品の計時に影響しないよう、結果は待たずに受け取る。
          module.getCompilationInfo().then(({ messages }) => {
            const error = messages.find(({ type }) => type === 'error')
            if (!error) return
            const line = descriptor.code.split('\n')[error.lineNum - 1]?.trim().slice(0, 160)
            state.onShaderError?.(error.message + (line ? ' — ' + line : ''))
          }, () => {})
          return module
        }
      }
      if (property === 'createComputePipelineAsync' || property === 'createComputePipeline') {
        return (descriptor) => {
          const code = codes.get(descriptor.compute.module)
          if (code) state.shaders?.set(code + '\0' + (descriptor.compute.entryPoint ?? ''), { code, descriptor })
          return target[property](descriptor)
        }
      }
      if (property !== 'createCommandEncoder') return getMethod(target, property)
      return (...args) => new Proxy(target.createCommandEncoder(...args), {
        get(encoder, name) {
          if (name !== 'beginComputePass') return getMethod(encoder, name)
          return (descriptor = {}) => {
            if (count + 2 > QUERY_CAPACITY) throw new Error('Too many compute passes for timestamp buffer')
            const begin = count
            count += 2
            return encoder.beginComputePass({
              ...descriptor,
              timestampWrites: { querySet, beginningOfPassWriteIndex: begin, endOfPassWriteIndex: begin + 1 },
            })
          }
        },
      })
    },
  })

  return {
    device: instrumented,
    state,
    guard,
    measure: (render, usesGpu) => guard(async () => {
      count = 0
      const start = performance.now()
      const output = await render()
      const wallMs = performance.now() - start
      if (!usesGpu) return { wallMs, gpuMs: null, output }
      // 画面全体の値が参照だけで決まったと製品が示した場合に限り、GPU を使わない結果を認める。
      if (count === 0 && output?.uniform) return { wallMs, gpuMs: 0, output }
      if (count === 0) throw new Error('No WebGPU compute pass was submitted')

      // タイムスタンプの読み戻しは測定対象の完了時間に含めない。
      const size = count * BigUint64Array.BYTES_PER_ELEMENT
      const encoder = device.createCommandEncoder()
      encoder.resolveQuerySet(querySet, 0, count, resolved, 0)
      encoder.copyBufferToBuffer(resolved, 0, staging, 0, size)
      device.queue.submit([encoder.finish()])
      await staging.mapAsync(GPUMapMode.READ, 0, size)
      try {
        const values = new BigUint64Array(staging.getMappedRange(0, size))
        let nanoseconds = 0n
        for (let i = 0; i < values.length; i += 2) nanoseconds += values[i + 1] - values[i]
        return { wallMs, gpuMs: Number(nanoseconds) / 1e6, output }
      } finally {
        staging.unmap()
      }
    }),
    close() {
      querySet.destroy()
      resolved.destroy()
      staging.destroy()
    },
  }
}

async function createBuddhabrot(path, settings, device) {
  const { getBuddhaPalette } = await import(path('buddhaPalettes.mjs'))
  const palette = getBuddhaPalette(settings.paletteName)
  if (!device) {
    const worker = new Worker(path('buddhabrotWorker.mjs'), { type: 'module' })
    let serial = 0
    return {
      render: () => new Promise((resolve, reject) => {
        const jobId = 'benchmark-' + ++serial
        const chunks = []
        let completedSamples = 0
        worker.onerror = (event) => reject(new Error(event.message))
        worker.onmessage = ({ data }) => {
          if (data.type === 'error' || (data.type === 'compile' && !data.ok)) {
            reject(new Error(data.message ?? 'Buddhabrot worker failed to compile the formula'))
            return
          }
          if (data.jobId !== jobId) return
          if (data.type === 'chunk') chunks.push(data.chunk)
          if (data.type === 'progress') completedSamples = data.done
          if (data.type === 'done') {
            if (chunks.length && completedSamples === settings.samples) resolve({ chunks })
            else reject(new Error('Buddhabrot worker completed without the requested density/sample count'))
          }
        }
        worker.postMessage({ ...settings, paletteStops: palette, renderDelay: 0, cmd: 'start', jobId })
      }),
      close: () => worker.terminate(),
    }
  }
  const { BuddhabrotWebGPU } = await import(path('buddhabrotWebGPU.mjs'))
  const renderer = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(device) })
  let completion, processedSamples
  renderer.onComplete = (result) => { completion = result }
  renderer.onProgress = ({ delta }) => { processedSamples += delta }
  return {
    async render() {
      completion = undefined
      processedSamples = 0
      await renderer.start({ ...settings, palette, gpu: true })
      if (!completion || completion.error || renderer._cpuRunner) {
        throw new Error(completion?.error ?? 'Buddhabrot did not complete on WebGPU')
      }
      if (processedSamples !== settings.samples) throw new Error('WebGPU did not process the requested sample count')
      if (!renderer.densityR?.length) throw new Error('Buddhabrot did not return a density buffer')
      return { densityR: renderer.densityR, densityG: renderer.densityG, densityB: renderer.densityB }
    },
    close() {
      if (renderer.dispose) renderer.dispose()
      else renderer.stop()
    },
  }
}

// 深い取得領域の軌道計算・投影だけを比較する。乱数列は Worker と同一にする。
async function createDeepBuddhabrot(path, settings, device, spec) {
  const { createDeepTrajectory } = await import(path('buddhabrotDeepZoom.mjs'))
  const { getBuddhabrotProjection } = await import(path('buddhabrotProjection.mjs'))
  const { mixBuddhabrotSampleWord: mix } = await import(path('buddhabrotSampling.mjs'))
  const scale = spec.fixedScale ?? 216, unit = 1n << BigInt(scale)
  const value = bigInt => ({ bigInt: String(bigInt), scale })
  const fixedView = { center: (spec.fixedCenter ?? [unit, 0n]).map(value), zoom: value(spec.fixedZoom ?? 10n ** 45n * unit) }
  const prepare = async () => {
    const trace = createDeepTrajectory({ ...settings, fixedView }, getBuddhabrotProjection(settings.iterationFunction, settings.fractalType))
    const batch = device && await trace.prepareGpu(device, () => false)
    if (device && !batch) throw new Error('Missing WebGPU trajectory batch')
    return [trace, batch]
  }
  const key = mix(settings.sampleSeed)
  const random = i => {
    const x = mix(i ^ key)
    return [x / 2**32, mix(key ^ x ^ 0x9e3779b9) / 2**32]
  }
  const points = new Int32Array(2 * (settings.maxIter + 1))
  const shared = spec.coldTrajectory ? null : await prepare()
  const render = async (verify = false) => {
    const [trace, batch] = shared ?? await prepare()
    const chunk = verify ? new Int32Array(65536) : null
    let used = 0
    const hashes = []
    async function flush() {
      hashes.push(await digest(chunk.subarray(0, used)))
      used = 0
    }
    try {
      let hits = 0, accepted = 0
      for (let start = 0; start < settings.samples;) {
        const count = Math.min(settings.samples - start, batch?.capacity ?? settings.samples)
        const project = batch && await batch.compute(count, i => random(start + i))
        for (let i = 0; i < count; i++) {
          let length = project?.(points, i)
          if (length == null) length = trace(points, ...random(start + i))
          else accepted++
          hits += length
          if (verify) {
            if (!Number.isSafeInteger(length) || length < 0 || 2 * length > points.length) {
              throw new Error('Invalid projected orbit length')
            }
            // 標本番号順に訪問数・座標を含める。全軌道を一度に保存せず一定容量に分割する。
            if (used === chunk.length) await flush()
            chunk[used++] = length
            for (let offset = 0; offset < 2 * length;) {
              if (used === chunk.length) await flush()
              const take = Math.min(chunk.length - used, 2 * length - offset)
              chunk.set(points.subarray(offset, offset + take), used)
              used += take
              offset += take
            }
          }
        }
        start += count
      }
      if (spec.mixedTrajectories ? hits <= 0 : hits !== (spec.rejected ? 0 : settings.samples * settings.maxIter) || (device && !accepted))
        throw new Error('Missing projected samples')
      if (verify) {
        if (used) await flush()
        return { orbitFingerprint: await digestText(hashes) }
      }
    } finally {
      if (!shared) batch?.dispose()
    }
  }
  return {
    render: () => render(),
    verify: () => render(true),
    close: () => shared?.[1]?.dispose(),
  }
}

// 計測と原寸の画素検査で同じ固定小数点座標を使う。縮小時も元の精度と 48 ビットの余裕を保つ。
export function fixedZoomFrame(spec, width, height, FxP) {
  if (spec.viewportFrame && spec.viewportSize?.[0] === width && spec.viewportSize?.[1] === height) {
    const { precision, requiredPrecision, topLeft, bottomRight } = spec.viewportFrame
    const corner = (point) => point.map((v) => new FxP(BigInt(v), precision))
    return { frameTopLeft: corner(topLeft), frameBottomRight: corner(bottomRight), precision, requiredPrecision }
  }
  const precision = spec.fixedScale
  const span = (2n << BigInt(2 * precision)) / BigInt(spec.fixedZoom)
  const corner = sign => spec.fixedCenter.map((v, i) =>
    new FxP(BigInt(v) + sign * (i ? span * BigInt(height) / BigInt(width) : span), precision))
  return { frameTopLeft: corner(-1n), frameBottomRight: corner(1n), precision, requiredPrecision: precision - 48 }
}

async function createRenderer(variant, spec, settings, device, context) {
  // 条件が使う入口を記録し、変更の影響を受けない条件を計測から外す。
  const path = (name) => {
    context.entries.add(name)
    return '/' + variant + '/' + name
  }
  if (spec.route === 'buddha' && spec.deep) return createDeepBuddhabrot(path, settings, device, spec)
  if (spec.route === 'buddha') return createBuddhabrot(path, settings, device)

  const fxp = await import(path('fxp.mjs'))
  const { width, height, center, zoom } = settings
  const halfWidth = 2 / zoom
  const halfHeight = halfWidth * height / width
  const framePoint = (x, y) => [fxp.fromNumber(x, 80), fxp.fromNumber(y, 80)]
  const task = {
    ...settings,
    w: width, h: height, frameWidth: width, frameHeight: height,
    xOffset: 0, yOffset: 0,
    frameTopLeft: framePoint(center.x - halfWidth, center.y - halfHeight),
    frameBottomRight: framePoint(center.x + halfWidth, center.y + halfHeight),
    precision: 80, skipTopLeft: false,
    finalOnly: true, resetCaches: false, paramHash: 'benchmark', readEscapeZ: Boolean(spec.preset && /\bconverge\s*\(/i.test(settings.iterationFunction)), z0: spec.z0 ?? [0, 0],
  }
  if (spec.fixedCenter) Object.assign(task, fixedZoomFrame(spec, width, height, fxp.FxP))
  // 変わった画素を同じ画角の CPU 計算と照合するために残す。
  context.task = task
  // 対ごとに同じ量だけ中心をずらす。極小の移動量は Number を経由しない。
  function frameAt(trial) {
    if (!trial) return task
    if (spec.coldPrecision) {
      // 同じ画角で必要な桁だけを変え、式の高精度前計算をキャッシュなしで計る。
      const precision = task.precision + trial
      return { ...task, precision,
        frameTopLeft: task.frameTopLeft.map(coord => coord.withScale(precision)),
        frameBottomRight: task.frameBottomRight.map(coord => coord.withScale(precision)) }
    }
    if (!spec.movingCenter) return task
    const offset = BigInt(trial) << BigInt(task.precision - (spec.shiftBits ?? 16))
    const shift = ([x, y]) => [new fxp.FxP(x.bigInt + offset, x.scale), y]
    return { ...task, frameTopLeft: shift(task.frameTopLeft), frameBottomRight: shift(task.frameBottomRight) }
  }
  // TIAは旧製品ではGPU非対応。旧リビジョンについてGPU試作の近似値を計時せず、元のCPUタイル・配色を使う。
  if (spec.certifiedTia) {
    Object.assign(task,{trapSpec:{mode:'tia'},colorPatternId:'tia_triangle',patternCycles:4,inSetColor:[0,0,0],requiredPrecision:task.requiredPrecision??20})
    const url=path('orbitTiaWebGPU.mjs'),module=device&&(await fetch(url,{method:'HEAD'})).ok?await import(url):null
    const usesGpu=!!module?.canRenderTiaGpu(task)
    const custom=settings.fractalType==='custom'||settings.fractalType==='julia-custom'||spec.deep
    const Cpu=custom?(await import(path('mandelbrotCustom.mjs'))).MandelbrotCustom:(await import(path('mandelbrotFloat.mjs'))).MandelbrotFloat
    const cpu=new Cpu({shouldStop:()=>false}),{OrbitTrapPalette,makeOrbitTrapColorFn}=await import(path('palette.js'))
    const palette=new OrbitTrapPalette('tia','TIA',task.trapSpec,makeOrbitTrapColorFn('tia_triangle'),{inSetColor:task.inSetColor})
    return {usesGpu,async render(){
      if(usesGpu){const result=await module.renderTiaWebGPU(device,task);if(result.rgba.length!==width*height*4||!result.tiaDiagnostics.gpuColored)throw Error('TIA GPU not used');return result}
      const rgba=new Uint8ClampedArray(width*height*4)
      for(let y=0;y<height;y+=16)for(let x=0;x<width;x+=16){
        const w=Math.min(16,width-x),h=Math.min(16,height-y),r=await cpu.process({...task,w,h,xOffset:x,yOffset:y}),tile=new Uint8ClampedArray(w*h*4)
        palette.renderPixels(tile,null,r.values,r.smooth,r.signs,null,false,r.zreal,r.zimag,r.otData)
        for(let j=0;j<h;j++)rgba.set(tile.subarray(j*w*4,(j+1)*w*4),4*((y+j)*width+x))
      }
      return { rgba }
    },close(){}}
  }
  if (spec.deep && spec.route !== 'mandelbrot') {
    // 角の座標を先に Number へ丸めると表示範囲が消えるため、固定小数点で加減する。
    if (!spec.fixedCenter) {
      const precision = 216
      const unit = 1n << BigInt(precision)
      const half = 2n * unit / 10n ** BigInt(spec.zoomPower ?? (spec.medium ? 6 : 45))
      const edge = sign => [
        new fxp.FxP(BigInt(center.x * 10) * unit / 10n + sign * half, precision),
        new fxp.FxP(-BigInt(center.y * 10) * unit / 10n + sign * half * BigInt(height) / BigInt(width), precision),
      ]
      Object.assign(task, { frameTopLeft: edge(-1n), frameBottomRight: edge(1n), precision, requiredPrecision: spec.zoomPower ? Math.ceil(spec.zoomPower * Math.log2(10)) + 16 : spec.medium ? 32 : 162 })
    }
    if (spec.route === 'period') Object.assign(task, { periodRotation: 0, showPeriodLabels: true })
    // 旧版で未対応の式はその版の CPU 描画を計測し、GPU 時間と混同しない。
    const usesGpu = !!device && !spec.directOnly && (!spec.medium || (await import(path('customDeepZoom.mjs'))).canPerturbOnGpu(task))
    const cpu = usesGpu ? null : new (await import(path('mandelbrotCustom.mjs'))).MandelbrotCustom({ shouldStop: () => false })
    const gpu = usesGpu && (spec.route
      ? (await import(path('customOrbitGpu.mjs'))).renderDeepOrbits
      : (await import(path('customDeepWebGPU.mjs'))).renderCustomDeepGpu)
    let trial = 0
    return {
      usesGpu,
      async render() {
        const frame = frameAt(trial++)
        const result = usesGpu
          ? spec.route
            ? await gpu(device, frame, () => false, !spec.fullOrbit)
            : await gpu(device, frame, () => false)
          : await cpu.process(spec.directOnly ? { ...frame, directOnly: true } : frame)
        const channel = spec.route === 'period' ? 'orbitPeriods' : spec.route === 'trap' ? 'otData' : 'values'
        if (result?.[channel]?.length !== width * height) throw new Error('Missing deep render channel: ' + channel)
        return result
      },
      close() {},
    }
  }
  if (spec.route === 'period') {
    const url = path('orbitPeriodWebGPU.mjs')
    const gpuModule = device && (await fetch(url, { method: 'HEAD' })).ok ? await import(url) : null
    const usesGpu = !!gpuModule && (settings.fractalType === 'mandelbrot' || !!gpuModule.canRenderOrbitPeriodWebGPU)
    const showPeriodLabels = spec.labels !== false
    const periodTask = {
      ...task, requiredPrecision: task.requiredPrecision ?? 20, periodRotation: 0, showPeriodLabels,
      periodStyle: spec.periodStyle,
    }
    // 製品と同じく、共通カーネルで判定できる式は先にそちらを使う。関数がない旧版は従来の判定だけを計測する。
    const orbitModule = usesGpu ? await import(path('rebasedOrbitGpu.mjs')).catch(() => null) : null
    const shared = orbitModule?.canClassifyPeriod?.(periodTask) ? orbitModule : null
    const ctx = { shouldStop: () => false }
    const cpu = usesGpu ? null : settings.fractalType.includes('custom')
      ? new (await import(path('mandelbrotCustom.mjs'))).MandelbrotCustom(ctx)
      : new (await import(path('mandelbrotFloat.mjs'))).MandelbrotFloat(ctx)
    return {
      usesGpu,
      async render() {
        const result = usesGpu
          ? await shared?.renderRebasedPeriod(device, periodTask, () => false) ?? await gpuModule.renderOrbitPeriodWebGPU(device, periodTask)
          : await cpu.process(periodTask)
        const expectedPeriods = showPeriodLabels ? width * height : undefined
        if (result?.rgba?.length !== width * height * 4 || result.orbitPeriods?.length !== expectedPeriods) {
          throw new Error('Orbit Period did not return the requested frame')
        }
        return result
      },
      close() {},
    }
  }
  if (!device) {
    const ctx = { shouldStop: () => false }
    const renderer = settings.fractalType.includes('custom')
      ? new (await import(path('mandelbrotCustom.mjs'))).MandelbrotCustom(ctx)
      : new (await import(path('mandelbrotFloat.mjs'))).MandelbrotFloat(ctx)
    return {
      async render() {
        const result = await renderer.process(task)
        if (result?.values?.length !== width * height || (task.trapSpec && !result.otData)) {
          throw new Error('CPU renderer did not return the requested frame')
        }
        return result
      },
      close() {},
    }
  }

  const options = { devicePromise: Promise.resolve(device) }
  if (spec.route === 'trap') {
    const { OrbitTrapWebGPU } = await import(path('orbitTrapBitmapWebGPU.mjs'))
    const renderer = new OrbitTrapWebGPU(null, options)
    return {
      async render() {
        const result = await renderer.render(task)
        if (result.rgba?.length !== width * height * 4) {
          throw new Error('Orbit Trap did not return the requested frame')
        }
        return result
      },
      close() {
        renderer._destroyOutputResources()
        renderer._destroyBitmapBuffer()
      },
    }
  }

  const { WorkerContext } = await import(path('workerContext.mjs'))
  const ctx = new WorkerContext()
  if (spec.route === 'mandelbrot') {
    const { MandelbrotWebGPU } = await import(path('mandelbrotWebGPU.mjs'))
    let result
    let serial = 0
    const renderer = new MandelbrotWebGPU({
      onGpuUpdate(answer) { if (answer.isFinished) result = answer },
    }, ctx, (error) => { throw new Error(error) }, options)
    return {
      async render() {
        result = undefined
        const jobId = 'benchmark-' + ++serial
        await renderer.process({ ...frameAt(serial - 1), jobToken: jobId, jobId })
        if (result?.error || result?.values?.length !== width * height) {
          throw new Error(result?.error ?? 'Mandelbrot did not return the requested WebGPU frame')
        }
        return result
      },
      close: () => renderer.mandelbrotPipeline.dispose(),
    }
  }

  const { MandelbrotCustomWebGPU } = await import(path('mandelbrotCustomWebGPU.mjs'))
  const renderer = new MandelbrotCustomWebGPU({ onGpuUpdate() {} }, ctx, null, options)
  renderer.iterationFunction = settings.iterationFunction
  return {
    async render() {
      const result = await renderer.calculate(width, height, task)
      if (result?.error || result?.values?.length !== width * height || !renderer.pipeline.pipeline) {
        throw new Error(result?.error ?? 'Custom renderer did not return the requested WebGPU frame')
      }
      return result
    },
    close: () => renderer.pipeline.dispose(),
  }
}

// 計時外で最終RGBAまたは配色に必要な出力を比較する。許容誤差で画質の退行を隠さない。
// 中間データの表現が変わっても色が同じ場合はあり得るが、厳密一致を確認できなければ記録対象外。
async function digest(data) {
  const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', data))
  return Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('')
}
const digestText = value => digest(new TextEncoder().encode(JSON.stringify(value)))

function workerDensity(chunks, { width, height }) {
  const channels = ['r', 'g', 'b']
  const density = channels.map(() => new Float32Array(width * height))
  for (const chunk of chunks) {
    const { x, y, w, h, indices } = chunk
    if (![x, y, w, h].every(Number.isSafeInteger) || x < 0 || y < 0 || w <= 0 || h <= 0 ||
        x + w > width || y + h > height) throw new Error('Invalid density chunk bounds')
    if (indices?.some(i => !Number.isSafeInteger(i) || i < 0 || i >= w * h ||
        y * width + x + i >= width * height)) throw new Error('Invalid sparse density index')
    for (const [c, key] of channels.entries()) {
      const data = chunk[key]
      if (!data || data.length !== (indices?.length || w * h)) throw new Error('Invalid density chunk')
      if (indices?.length) {
        for (let i = 0; i < indices.length; i++) density[c][y * width + x + indices[i]] += data[i]
      } else {
        for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
          density[c][(y + j) * width + x + i] += data[j * w + i]
        }
      }
    }
  }
  return { densityR: density[0], densityG: density[1], densityB: density[2] }
}

// 比較する出力を、配列の型の違いに左右されない形で取り出す。取り出せなければ null。
function outputChannels(output, settings) {
  if (!output) return null
  if (output.chunks) output = workerDensity(output.chunks, settings)
  const size = settings.width * settings.height
  if (settings.samples && !['densityR', 'densityG', 'densityB'].every(key => output[key]?.length === size)) return null
  const keys = output.rgba
    ? ['rgba', 'orbitPeriods']
    : ['values', 'smooth', 'signs', 'zreal', 'zimag', 'otData', 'orbitPeriods', 'densityR', 'densityG', 'densityB']
  const channels = new Map()
  for (const key of keys) {
    let data = output[key]
    if (data == null) continue
    // 周期の番号は、配列の型ではなく値を比べる。1 バイトに収まる結果は、以前の記録と同じ形にそろえる。
    if (key === 'orbitPeriods') data = (data.every((period) => period < 256) ? Uint8Array : Uint32Array).from(data)
    if (!ArrayBuffer.isView(data) || data.length !== (key === 'rgba' ? size * 4 : size)) return null
    channels.set(key, data)
  }
  return channels.size ? channels : null
}

async function outputFingerprint(output, settings) {
  if (output?.orbitFingerprint) return output.orbitFingerprint
  const channels = outputChannels(output, settings)
  if (!channels) return null
  const digests = []
  for (const [key, data] of channels) digests.push([key, data.constructor.name, data.length, await digest(data)])
  return digestText(digests)
}

// 不一致の規模と場所を示す。境界の数画素か、画面全体かを計測し直さずに見分ける。
function outputDifference(before, after, settings) {
  const [a, b] = [outputChannels(before, settings), outputChannels(after, settings)]
  if (!a || !b) return null
  const { width, height } = settings
  const changed = new Uint8Array(width * height)
  const channels = {}
  for (const key of new Set([...a.keys(), ...b.keys()])) {
    const [left, right] = [a.get(key), b.get(key)]
    if (!left || !right) {
      channels[key] = { onlyIn: left ? 'before' : 'after' }
      continue
    }
    const stride = left.length / changed.length
    const different = []
    let maxDifference = 0
    for (let pixel = 0; pixel < changed.length; pixel++) {
      let same = true
      for (let i = pixel * stride; i < (pixel + 1) * stride; i++) {
        if (Object.is(left[i], right[i])) continue
        same = false
        const difference = Math.abs(left[i] - right[i])
        if (difference > maxDifference) maxDifference = difference
      }
      if (same) continue
      changed[pixel] = 1
      different.push(pixel)
    }
    if (!different.length) continue
    // 左上に偏らないよう、変わった画素の並びから等間隔に選ぶ。
    const examples = [...new Set([0.25, 0.5, 0.75].map(at => different[Math.floor(at * different.length)]))].map(pixel => ({
      x: pixel % width, y: Math.floor(pixel / width),
      before: Array.from(left.subarray(pixel * stride, (pixel + 1) * stride)),
      after: Array.from(right.subarray(pixel * stride, (pixel + 1) * stride)),
    }))
    channels[key] = { pixels: different.length, maxDifference, examples }
  }
  return { pixels: changed.reduce((sum, value) => sum + value, 0), total: changed.length, channels, changed }
}

const CHECK_PIXELS = 64
const CHECK_MS = 5000
const PERIOD_CHECK_FACTOR = 10
const NUDGES = [[1, 1], [-1, -1], [1, -1], [-1, 1], [1, 0], [-1, 0], [0, 1], [0, -1]]

// 画面全体を 1/1000 画素ずらす。固定小数点のまま動かし、深い倍率でも移動量を失わない。
function nudged(task, direction) {
  const move = (corner) => corner.map((v, i) => {
    const span = task.frameBottomRight[i].bigInt - task.frameTopLeft[i].bigInt
    return new v.constructor(v.bigInt + span * BigInt(direction[i]) / BigInt(1000 * (i ? task.frameHeight : task.frameWidth)), v.scale)
  })
  return { ...task, frameTopLeft: move(task.frameTopLeft), frameBottomRight: move(task.frameBottomRight) }
}

/**
 * 画素を 1 つずつ、近似や周囲の画素の再利用をしない CPU の計算と比べ、版ごとに一致した数を返す。
 * 位置を 1/1000 画素ずらすだけで CPU の答えも変わる画素には、比べるべき値がない。unstable に数えて除く。
 * differing に版の間で変わった値の名前を渡すと、変わっていない値ではなくその値で比べる。
 * outputs は { 名前: 描画結果 }。比べられる値を CPU が返さない経路（画像を使う Orbit Trap の色など）では null。
 */
async function checkWithCpu(spec, settings, task, outputs, pixels, differing = null) {
  if (!task || spec.route === 'buddha' || (spec.route === 'trap' && (!spec.deep || spec.bitmap)) || !pixels.length) return null
  const custom = settings.fractalType.includes('custom') || spec.deep
  const cpu = custom
    ? new (await import('/check/mandelbrotCustom.mjs')).MandelbrotCustom({ shouldStop: () => false })
    : new (await import('/check/mandelbrotFloat.mjs')).MandelbrotFloat({ shouldStop: () => false })
  const tile = {
    ...task, w: 1, h: 1, directOnly: true, skipTopLeft: false, requiredPrecision: task.requiredPrecision ?? 20,
    // 倍精度の CPU 経路は、z0 ではなく成分ごとの初期値を読む。
    z0Real: task.z0Real ?? task.z0?.[0] ?? 0, z0Imag: task.z0Imag ?? task.z0?.[1] ?? 0,
    // 深い倍率の高精度計算はカスタム式の経路だけにあるため、標準の式も同じ式のカスタム式として計算する。
    ...(spec.deep && settings.fractalType === 'mandelbrot' ? { fractalType: 'custom', iterationFunction: QUADRATIC } : {}),
    ...(spec.route === 'period' ? { periodRotation: 0, showPeriodLabels: true, periodStyle: spec.periodStyle } : {}),
  }
  const channels = Object.entries(outputs).map(([name, output]) => [name, outputChannels(output, settings)])
  if (channels.some(([, map]) => !map)) return null
  const step = Math.max(1, pixels.length / CHECK_PIXELS)
  const matches = Object.fromEntries(channels.map(([name]) => [name, 0]))
  const mismatches = []
  const started = performance.now()
  let checked = 0
  let unstable = 0
  let channel
  for (let at = step / 2; at < pixels.length && performance.now() - started < CHECK_MS; at += step) {
    const pixel = pixels[Math.floor(at)]
    const x = pixel % settings.width
    const y = Math.floor(pixel / settings.width)
    const answer = await cpu.process({ ...tile, xOffset: x, yOffset: y })
    const comparable = ['orbitPeriods', 'rgba', ...(spec.route === 'trap' ? ['otData'] : []), 'values'].filter((key) => answer?.[key] && channels.every(([, map]) => map.has(key)))
    channel ??= comparable.find((key) => differing?.[key]) ?? comparable[0]
    if (!channel) return null
    const stride = channel === 'rgba' ? 4 : 1
    // 滑らかな色の端数は、繰り上げ方が描画経路で違う。反復回数と合わせた値で比べる。
    const fractional = channel === 'values' && answer.smooth && channels.every(([, map]) => map.has('smooth'))
    const read = (get, at) => fractional
      ? [get('values')[at] + get('smooth')[at] / 255] : Array.from(get(channel).slice(at * stride, (at + 1) * stride))
    let expected = read((key) => answer[key], 0)
    // 反復が足りずに CPU が周期を決められない画素（0）は、反復を増やした答えと比べる。番号を付けた版を誤りとしない。
    let reference = tile
    if (channel === 'orbitPeriods' && !expected[0] && channels.some(([, map]) => map.get(channel)[pixel])) {
      reference = { ...tile, maxIter: settings.maxIter * PERIOD_CHECK_FACTOR }
      expected = Array.from((await cpu.process({ ...reference, xOffset: x, yOffset: y })).orbitPeriods)
    }
    // 色と端数は最後の丸めだけの差を許す。整数の反復回数と周期は一致を求める。
    const tolerance = channel === 'rgba' ? 1 : fractional ? 0.05 : channel === 'otData' ? 1e-3 * Math.max(1, Math.abs(expected[0])) : 0
    const agrees = (actual) => actual.every((value, i) => Math.abs(value - expected[i]) <= tolerance)
    const results = channels.map(([name, map]) => {
      const actual = read((key) => map.get(key), pixel)
      return { name, actual, same: agrees(actual) }
    })
    if (results.some(({ same }) => !same)) {
      let stable = true
      // 内側と外側が入り混じる場所では、数回のずれなら偶然同じ答えになるため、向きを変えて確かめる。
      for (const direction of NUDGES) {
        if (!stable) break
        const near = await cpu.process({ ...nudged(reference, direction), xOffset: x, yOffset: y })
        stable = agrees(read((key) => near[key], 0))
      }
      if (!stable) {
        unstable++
        continue
      }
    }
    checked++
    for (const { name, actual, same } of results) {
      if (same) matches[name]++
      else if (mismatches.length < 3) mismatches.push({ version: name, x, y, actual, cpu: expected })
    }
  }
  return { channel, checked, unstable, matches, mismatches }
}

const changedPixels = (difference) => {
  const pixels = []
  for (let i = 0; i < difference.changed.length; i++) if (difference.changed[i]) pixels.push(i)
  return pixels
}

const VARIANTS = ['before', 'after']

// 照合だけの失敗で、計測結果を捨てない。
const safeCheck = (...args) => checkWithCpu(...args).catch((error) => ({ error: error?.message ?? String(error) }))
const publicDifference = (difference) => difference && { ...difference, changed: undefined }

function prepareCase(name, config) {
  const spec = renderCases[name]
  const settings = settingsFor(spec, config.backend === 'cpu', config.workload, config.maxIter)
  if (spec.coldPrecision) settings.precisionStepBits = 1
  if (spec.movingCenter) {
    settings.centerRealStepBits = spec.shiftBits ?? 16
    settings.centerRealStep = 2 ** -settings.centerRealStepBits || null
  }
  return { spec, settings }
}

async function presetFormula(variant, spec, entries) {
  entries.add('functionPresets.mjs')
  const { functionPresets } = await import('/' + variant + '/functionPresets.mjs')
  const preset = functionPresets.find(({ label }) => label === spec.preset)
  if (!preset) throw new Error('Missing preset: ' + spec.preset)
  return preset.expr
}

/**
 * 1 条件を計測する。片方の版だけが描けない場合も、もう片方の結果と合わせて返す。
 * plan.affected があれば、その入口を使わない条件は描画せずに返す。
 */
async function compareCase(name, config, timer, plan) {
  const { spec, settings } = prepareCase(name, plan.workload ? { ...config, workload: plan.workload } : config)
  const context = { entries: new Set(), task: null }
  const { entries } = context
  const renderers = {}
  const failures = {}
  const samples = []
  const qualityPairs = []
  let first
  let difference = null
  let check = null
  let audit = null
  const shaders = { before: new Map(), after: new Map() }
  const attempt = async (variant, action) => {
    timer.state.shaders = shaders[variant]
    try {
      return await action()
    } catch (error) {
      failures[variant] = error?.message ?? String(error)
    } finally {
      timer.state.shaders = null
    }
  }
  const failed = () => Object.keys(failures).length > 0
  try {
    // プリセットも実際に使った式を計測結果に残す。版によって異なる場合は両方を記録する。
    for (const variant of VARIANTS) {
      await attempt(variant, async () => {
        if (spec.preset) {
          const expr = await presetFormula(variant, spec, entries)
          if (variant === 'after' && settings.iterationFunction !== expr) {
            settings.beforeIterationFunction = settings.iterationFunction
          }
          settings.iterationFunction = expr
        }
        renderers[variant] = await timer.guard(() =>
          createRenderer(variant, spec, { ...settings }, timer.device, context))
      })
    }
    if (!failed() && plan.affected && !plan.affected.some(entry => entries.has(entry))) {
      return { name, entries: [...entries], unaffected: true }
    }
    const startWithAfter = Object.keys(renderCases).indexOf(name) % 2
    const started = performance.now()
    // 最低限の往復を終えたら、時間の上限か、判定が付いた時点か、差の兆候が消えた時点で終える。
    // 途中で何度も判定すると偶然の差を拾いやすいため、6 往復ごとに確かめる。
    const enough = () => samples.length >= plan.maxRounds || (samples.length >= plan.minRounds && (
      performance.now() - started >= plan.budgetMs ||
      (plan.untilClear && (samples.length - plan.minRounds) % 6 === 0 &&
        (judge(samples).verdict !== 'unclear' || (!plan.precise && !hasSignOfChange(samples))))))
    for (let trial = 0; !failed() && !enough(); trial++) {
      const pair = {}
      const outputs = {}
      const quality = {}
      const firstIndex = (trial + startWithAfter) % 2
      for (const index of [firstIndex, 1 - firstIndex]) {
        const variant = VARIANTS[index]
        const renderer = renderers[variant]
        await attempt(variant, async () => {
          const { output, ...timing } = await timer.measure(renderer.render, renderer.usesGpu ?? true)
          pair[variant] = timing
          if (renderer.verify) return
          outputs[variant] = output
          quality[variant] = await outputFingerprint(output, settings)
        })
      }
      if (failed()) break
      if (trial === 0) first = pair
      if (trial >= plan.warmup) samples.push(pair)
      if (Object.keys(quality).length) {
        qualityPairs.push(quality)
        if (!difference && quality.before !== quality.after) {
          difference = outputDifference(outputs.before, outputs.after, settings)
          // 中心をずらした往復では、残した画角と一致しないので照合しない。
          if (difference && (trial === 0 || !(spec.movingCenter || spec.coldPrecision))) {
            check = await safeCheck(spec, settings, context.task,
              { before: outputs.before, after: outputs.after }, changedPixels(difference), difference.channels)
          }
        }
        if (plan.checkAll && trial === 0 && !audit && outputs.after) {
          const pixels = Array.from({ length: settings.width * settings.height }, (_, i) => i)
          audit = await safeCheck(spec, settings, context.task, { after: outputs.after }, pixels)
        }
      }
    }
    if (failed()) {
      // 新しい式への対応など、片方だけが描ける変更でも結果と時間を確認できるようにする。
      const alone = {}
      for (const variant of VARIANTS) {
        if (failures[variant] || !renderers[variant]) continue
        await attempt(variant, async () => {
          const { output: _, ...timing } = await timer.measure(renderers[variant].render, renderers[variant].usesGpu ?? true)
          alone[variant] = timing
        })
      }
      return { name, settings, entries: [...entries], failures, alone, samples: [], quality: { status: 'unverified' } }
    }
    // 深部Buddhabrotは軌道列の記録で距離計算の計時を変えないよう、同じ固定乱数列で検証だけを追加実行。
    if (VARIANTS.every(variant => renderers[variant].verify)) {
      const quality = {}
      for (const variant of VARIANTS) {
        const { output } = await timer.measure(renderers[variant].verify, renderers[variant].usesGpu ?? true)
        quality[variant] = await outputFingerprint(output, settings)
      }
      qualityPairs.push(quality)
    }
    const missing = !qualityPairs.length || qualityPairs.some(pair => !pair.before || !pair.after)
    const mismatch = settings.beforeIterationFunction !== undefined || qualityPairs.some(pair => pair.before !== pair.after)
    const status = missing ? 'unverified' : mismatch ? 'mismatch' : 'match'
    const quality = {
      status,
      compared: qualityPairs.length,
      fingerprint: status === 'match' ? await digestText(qualityPairs.map(pair => pair.before)) : null,
      ...(status === 'match' ? {} : { pairs: qualityPairs, difference: publicDifference(difference), check }),
    }
    // GPU の計測でも、式や精度によって CPU で描く条件がある。経路が変わった場合も見分けられるようにする。
    const routes = Object.fromEntries(VARIANTS.map(variant =>
      [variant, timer.device && (renderers[variant].usesGpu ?? true) ? 'gpu' : 'cpu']))
    return { name, settings, entries: [...entries], routes, first, samples, quality, ...await keepChangedShaders(shaders), ...(plan.checkAll ? { audit } : {}) }
  } finally {
    for (const renderer of Object.values(renderers)) renderer?.close()
  }
}

// 版の間で違うシェーダーだけを残し、コンパイル時間の比較に使う。同じ組を使う条件は同じ shaderKey になる。
async function keepChangedShaders({ before, after }) {
  const only = (own, other) => [...own.keys()].filter((key) => !other.has(key)).sort()
  const keys = [only(before, after), only(after, before)]
  if (!keys.every((list) => list.length)) return {}
  const shaderKey = await digestText(keys)
  session.shaders.set(shaderKey, { before: keys[0].map((key) => before.get(key)), after: keys[1].map((key) => after.get(key)) })
  return { shaderKey, shaderBytes: [before, after].map((own, i) => keys[i].reduce((sum, key) => sum + own.get(key).code.length, 0)) }
}

/** OS のキャッシュに当たらない状態で、違うシェーダーのパイプラインを作る時間（ms）を版ごとに交互に測る。 */
export async function measureCompile(shaderKey, rounds) {
  const { shaders, gpu: { device }, warmed } = session
  const build = async (list) => {
    let total = 0
    for (const { code, descriptor } of list) {
      const salted = saltShader(code, descriptor.compute.entryPoint, crypto.getRandomValues(new Uint32Array(1))[0])
      if (!salted) return null
      const started = performance.now()
      const module = device.createShaderModule({ code: salted })
      await device.createComputePipelineAsync({ ...descriptor, compute: { ...descriptor.compute, module } })
      total += performance.now() - started
    }
    return total
  }
  const lists = shaders.get(shaderKey)
  // デバイスを作り直すと、前のデバイスで集めたシェーダーは残らない。
  if (!lists) return null
  // 最初の 1 回には、コンパイラーの起動が含まれる。
  if (!warmed) await build(lists.before.slice(0, 1))
  session.warmed = true
  const samples = []
  for (let round = 0; round < rounds; round++) {
    const pair = {}
    for (const variant of round % 2 ? VARIANTS.toReversed() : VARIANTS) pair[variant] = await build(lists[variant])
    if (pair.before === null || pair.after === null) return null
    samples.push(pair)
  }
  return samples
}

/**
 * 1 条件を多数の版で計測する。plan.closures は、版と入口ごとの依存先を含む内容のハッシュ。
 * 直前の版と同じコードを実行する版は描画しない。
 */
async function sweepCase(name, config, timer, plan) {
  const { spec, settings } = prepareCase(name, config)
  const context = { entries: new Set(), task: null }
  const revisions = []
  try {
    let previousKey
    for (const label of plan.revisions) {
      const revision = { label, samples: [] }
      let renderer
      try {
        const own = { ...settings }
        if (spec.preset) own.iterationFunction = await presetFormula(label, spec, context.entries)
        revision.formula = own.iterationFunction
        renderer = await timer.guard(() => createRenderer(label, spec, own, timer.device, context))
      } catch (error) {
        revision.failure = error?.message ?? String(error)
      }
      const key = [...context.entries].map((entry) => plan.closures[label][entry]).join()
      if (key === previousKey) {
        renderer?.close()
        continue
      }
      previousKey = key
      revisions.push(Object.assign(revision, { renderer }))
    }
    let previous
    for (let trial = 0; trial < plan.warmup + plan.rounds; trial++) {
      // 往復ごとに順番を逆にし、温度やキャッシュの偏りを特定の版に寄せない。最初は差を調べるため古い順。
      for (const revision of trial % 2 ? revisions.toReversed() : revisions) {
        if (revision.failure) continue
        try {
          const { output, ...timing } = await timer.measure(revision.renderer.render, revision.renderer.usesGpu ?? true)
          if (trial >= plan.warmup) revision.samples.push(timing)
          if (trial) continue
          revision.route = timer.device && (revision.renderer.usesGpu ?? true) ? 'gpu' : 'cpu'
          revision.fingerprint = revision.renderer.verify
            ? await outputFingerprint((await timer.measure(revision.renderer.verify, revision.renderer.usesGpu ?? true)).output, settings)
            : await outputFingerprint(output, settings)
          if (previous && previous.fingerprint !== revision.fingerprint) {
            revision.outputChanged = true
            if (!revision.renderer.verify) {
              const difference = outputDifference(previous.output, output, settings)
              revision.difference = publicDifference(difference)
              if (difference) {
                revision.check = await safeCheck(spec, settings, context.task,
                  { before: previous.output, after: output }, changedPixels(difference), difference.channels)
              }
            }
          }
          previous = { fingerprint: revision.fingerprint, output }
        } catch (error) {
          revision.failure = error?.message ?? String(error)
        }
      }
    }
    return { name, settings, revisions: revisions.map(({ renderer: _, ...rest }) => rest) }
  } finally {
    for (const { renderer } of revisions) renderer?.close()
  }
}

let session

async function openSession(config) {
  const gpu = config.backend === 'cpu' ? null : await createGpu(config.backend)
  const opened = { config, gpu, timer: createTimer(gpu), lost: null, shaders: new Map() }
  gpu?.device.lost.then(({ message }) => { opened.lost = message || 'unknown reason' })
  return opened
}

export async function openBenchmark(config) {
  session = await openSession(config)
  const { gpu } = session
  return { backend: config.backend, adapter: gpu?.adapter ?? null, timestamps: Boolean(gpu?.timestamps) }
}

export async function measureCase(name, plan) {
  let result
  try {
    result = await (plan.revisions ? sweepCase : compareCase)(name, session.config, session.timer, plan)
  } catch (error) {
    result = { name, entries: [], failures: { harness: error?.message ?? String(error) }, alone: {}, samples: [],
      quality: { status: 'unverified' } }
  }
  // デバイスを失った条件だけを失敗にし、残りの条件は新しいデバイスで続ける。
  if (session.lost) {
    result = { ...result, failures: { ...result.failures, device: 'GPU device lost: ' + session.lost }, alone: {} }
  }
  if (session.lost || session.timer.state.abandoned) session = await openSession(session.config)
  return result
}

export function closeBenchmark() {
  session?.timer.close()
  session?.gpu?.device.destroy()
  session = undefined
}

/**
 * 開いている実アプリの描画完了を待ち、時間と画像を返す。配信時に index.js の末尾へ加えた __benchmark を使う。
 * 描画は設定の復元やサイズ変更で始まり直すことがあるため、完了した状態がしばらく続くことを確かめる。
 */
export async function measureView({ limitMs, redraws, image }) {
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
  const { fractal, isBuddhabrotPending } = globalThis.__benchmark
  const { progress } = fractal
  const status = () => [progress.stage, progress.tasks ? progress.done + '/' + progress.tasks : '', progress.backend].filter(Boolean).join(' ')
  const settle = async () => {
    const started = performance.now()
    let settledAt = null
    let finishedAt
    while (performance.now() - started < limitMs) {
      const done = progress.completed && !isBuddhabrotPending()
      if (!done || progress.finishedAt !== finishedAt) settledAt = done ? performance.now() : null
      finishedAt = progress.finishedAt
      if (settledAt !== null && performance.now() - settledAt >= 200) return true
      await wait(10)
    }
    return false
  }
  if (!await settle()) return { unfinished: 'did not finish within ' + limitMs / 1000 + ' s: ' + status() }
  const { canvas } = fractal
  const result = {
    // 旧版には完了時刻を残さないものがある。その場合は再描画の時間だけを使う。
    firstMs: Number.isFinite(progress.finishedAt - progress.startTime) && progress.finishedAt
      ? progress.finishedAt - progress.startTime : null,
    backend: progress.backend, width: canvas.width, height: canvas.height, maxIter: fractal.max_iter, redrawMs: [],
  }
  if (image) result.png = canvas.toDataURL('image/png').split(',')[1]
  // 参照軌道の再計算も含めるため、毎回 1/32 画素ずつ中心をずらして描き直す。
  const { zoom, center } = fractal
  const scale = fractal.precision
  const unit = zoom.withScale(scale)
  const Fixed = unit.constructor
  const step = (4n << BigInt(2 * scale)) / unit.bigInt / BigInt(fractal.width * 32)
  for (let i = 1; i <= redraws; i++) {
    const finish = progress.finish
    const done = new Promise((resolve) => {
      progress.finish = function (...args) {
        const answer = finish.apply(this, args)
        progress.finish = finish
        resolve(performance.now())
        return answer
      }
    })
    const started = performance.now()
    fractal.setCenter([new Fixed(center[0].withScale(scale).bigInt + step * BigInt(i), scale), center[1]])
    fractal.render(true)
    const finished = await Promise.race([done, wait(limitMs)])
    if (!finished) {
      result.unfinished = 'redraw did not finish within ' + limitMs / 1000 + ' s: ' + status()
      break
    }
    result.redrawMs.push(finished - started)
    await wait(5)
  }
  return result
}

/** 2 枚の PNG を比べ、変わった画素を赤で示す画像を作る。before がなければ after の色数だけを調べる。 */
export async function compareImages(beforeUrl, afterUrl) {
  const load = async (url) => {
    const bitmap = await createImageBitmap(await (await fetch(url)).blob())
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height)
    const context = canvas.getContext('2d', { willReadFrequently: true })
    context.drawImage(bitmap, 0, 0)
    return { canvas, context, image: context.getImageData(0, 0, bitmap.width, bitmap.height) }
  }
  const after = await load(afterUrl)
  // 真っ黒など、1 色だけの画像を見分ける。
  const colors = new Set(new Uint32Array(after.image.data.buffer)).size
  if (!beforeUrl) return { colors }
  const before = await load(beforeUrl)
  const { width, height } = after.image
  if (before.image.width !== width || before.image.height !== height) return { colors, resized: true }
  const settings = { width, height }
  const difference = outputDifference({ rgba: before.image.data }, { rgba: after.image.data }, settings)
  if (!difference.pixels) return { colors, difference: null }
  const marked = after.image
  for (let i = 0; i < difference.changed.length; i++) {
    marked.data.set(difference.changed[i] ? [255, 0, 0, 255] : [...marked.data.subarray(4 * i, 4 * i + 3)].map((v) => v / 3).concat(255), 4 * i)
  }
  after.context.putImageData(marked, 0, 0)
  const bytes = new Uint8Array(await (await after.canvas.convertToBlob({ type: 'image/png' })).arrayBuffer())
  let png = ''
  for (let i = 0; i < bytes.length; i += 8192) png += String.fromCharCode(...bytes.subarray(i, i + 8192))
  return { colors, difference: publicDifference(difference), png: btoa(png) }
}
