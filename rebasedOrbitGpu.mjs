// Orbit Trap と Orbit Period を、通常配色と同じ再基準化カーネルで最後まで GPU 上で求める。
// 全反復の点を読み戻さず、画素ごとに集計した値だけを転送する。
import { borrowDeepGpuScratch } from './customDeepGpuScratch.mjs'
import { CustomDeepZoom, isLight, iterationLimit, MAX_DELTA_BITS, MAX_ITERATIONS, needsCustomDeepZoom } from './customDeepZoom.mjs'
import { hasCoil } from './coilFinder.mjs'
import { LEAST_BITS, PLAIN_PRECISION } from './coiledOrbit.mjs'
import { convergingPeriod } from './convergingPeriod.mjs'
import { compileIterationFunction, getQuadraticOrbitVariant, isAutonomousStep } from './customFunctionParser.mjs'
import { deltaProgram, kernelProgram } from './customPerturbation.mjs'
import { MandelbrotCustom } from './mandelbrotCustom.mjs'
import { closeCycle, viewCycle } from './exactCycle.mjs'
import { returnsHome } from './homePeriod.mjs'
import { findsConverging, homeRange, ORBIT_PERIOD_CPU_PIXEL, periodSharingRadius, referencePeriod, REPEATS, SHORT_ORBIT_PERIOD, shortPeriodLimit, uniformPeriod } from './orbitPeriod.mjs'
import { canRenderOrbitPeriodWebGPU, LONG_PERIOD_PIXEL, orbitPeriodColors, refineOnCpu } from './orbitPeriodWebGPU.mjs'
import { staysPaired } from './pairedFloatWgsl.mjs'
import { hexColorToRgb, ORBIT_PERIOD_COLORS } from './palette.js'
import { MAX_TAIL_PERIOD, UNKNOWN_PERIOD } from './rebasedPeriod.mjs'
import { canShareKernel, prepareRebase, staysInside, staysNear } from './rebasedPerturbation.mjs'
import { COLOR_PARAMETERS, dispatchPool, dispatchSamples, escapeLog, FORMULA_LANES, FREE_EXPONENT, isVast, isWide, mapSampler, MAX_DISPATCH_SAMPLES, packing, POOL_BYTES, PROLONGED, rebasedShader, repairCost, uploadRebased } from './rebasedPerturbationGpu.mjs'
import { isBitmapTrap, trapBitmap, trapParameters, trapShaderKey } from './rebasedTrap.mjs'

// 残った標本を CPU の固定小数点で補う上限。反復数との積で決める。
const REPAIR_ITERATIONS = 2 ** 20
const MAX_REFERENCES = 32
// 組の精度で求め直す画素の上限。演算数の見積もりで、通常の投入の約 1/8 に抑える。
const EXACT_OPERATIONS = 4e11
// 画面のおおよその様子を倍精度で調べる標本の数と、演算数の上限。
const PROBES = 32
const PROBE_OPERATIONS = 2 ** 23
// 組の精度（48 bit）の絶対座標でも、画素の間隔に 8 bit の余裕が残る倍率。
const MAX_ABSOLUTE_BITS = 40

// 周期の配色は、色 24 bit と番号 8 bit を 32 bit に詰める。番号の欄には、確定できない画素と長い周期の印も入れる。
// 長い周期では色の欄に周期を入れ、読み戻した後に色の表から色を求める。
const UNKNOWN_PIXEL = 255

const trapPixel = (image, { bits, levels }) => `${escapeLog}
${image ? `
// 画像の色は標本ごとに背景へ重ねてから平均する。
fn imageColor(value:f32)->vec3f{
  let shade=u32(params[${COLOR_PARAMETERS + 12}]);
  let back=vec3f(f32(shade>>16u),f32((shade>>8u)&255u),f32(shade&255u));
  if(!(value< -0.5)){return back;}
  let code=u32(-value-1.0);
  let uv=vec2f(f32(code/4096u),f32(code%4096u))/4095.0;
  let size=vec2u(u32(params[${COLOR_PARAMETERS + 8}]),u32(params[${COLOR_PARAMETERS + 9}]));
  let cell=min(vec2u(uv*vec2f(size)),size-1u);
  let color=bitmap[cell.y*size.x+cell.x];
  let alpha=color>>24u;
  if(alpha<10u){return back;}
  let front=vec3f(f32(color&255u),f32((color>>8u)&255u),f32((color>>16u)&255u));
  return select(floor(mix(back,front,f32(alpha)/255.0)+0.5),front,alpha==255u);
}` : ''}
var<private> iterations:u32;
var<private> shades:f32;
var<private> quadrant:u32;
var<private> gathered:${image ? 'vec3f' : 'f32'};
fn pixelStart(){
  iterations=0u;
  shades=0.0;
  quadrant=0u;
  gathered=${image ? 'vec3f(0.0)' : '0.0'};
}
fn pixelAdd(thread:u32,sub:u32,hit:vec4f)->bool{
    if(hit.x<0.0){results[2u*thread]=0u;return false;}
    var iter=u32(hit.x);
    if(sub==0u && iter>=4u){quadrant=select(2u,1u,(hit.y>=0.0)==(hit.z<=0.0));}
    if(params[32]>0.0 && iter>=4u && hit.w>1.0){
      let nu=log2(escapeLog(hit))-1.0;
      // 円のすぐ外の点は nu が整数に丸まる。ceil では補間色と合わず、色が 1 段ずれる。
      iter=u32(max(4.0,f32(iter)-floor(nu)));
      shades+=1.0-fract(nu);
    }
    iterations+=iter;
    gathered+=${image ? 'imageColor(trapResult())' : 'trapResult()'};
    return true;
}
fn pixelEnd(thread:u32,count:u32){
  results[2u*thread]=(iterations/count)|(quadrant<<${bits}u)|(u32(${levels}.0*shades/f32(count))<<${bits + 2}u);
  ${image ? `
  let color=vec3u(floor(gathered/f32(count)+0.5));
  let mean=(f32((color.r<<16u)|(color.g<<8u)|color.b)-16777216.0)/33554432.0;` : 'let mean=gathered/f32(count);'}
  results[2u*thread+1u]=bitcast<u32>(mean);
}`

const periodPixel = `
@group(0) @binding(5) var<storage,read> colors:array<u32>;
fn roundedMean(sum:vec3u,count:u32)->vec3u{
  // CPU の Uint8ClampedArray と同じく、ちょうど中間なら偶数へ丸める。
  let whole=sum/count;
  let rest=2u*(sum%vec3u(count));
  return whole+select(vec3u(0u),vec3u(1u),(rest>vec3u(count)) | ((rest==vec3u(count)) & ((whole&vec3u(1u))==vec3u(1u))));
}
var<private> gathered:vec3u;
var<private> firstCode:u32;
fn pixelStart(){
  gathered=vec3u(0u);
  firstCode=0u;
}
fn pixelAdd(thread:u32,sub:u32,hit:vec4f)->bool{
    // 0 は脱出、1 は周期なし、それ以降は周期に 1 を足した値。
    // 24 bit に収まらない周期は、番号も色も正しく表せないので、周期なしとする。
    let code=select(select(select(1u,u32(hit.y),hit.y<=${UNKNOWN_PERIOD}.0),0u,hit.x>2.0),${UNKNOWN_PERIOD}u,hit.x<0.0);
    if(code==${UNKNOWN_PERIOD}u){results[thread]=${UNKNOWN_PIXEL << 24 >>> 0}u;return false;}
    let color=colors[select(code,(code-2u)%${ORBIT_PERIOD_COLORS}u+2u,code>1u)];
    gathered+=vec3u(color&255u,(color>>8u)&255u,(color>>16u)&255u);
    if(sub==0u){firstCode=code;}
    if(code!=firstCode){firstCode=0u;}
    return true;
}
fn pixelEnd(thread:u32,count:u32){
  let period=max(firstCode,1u)-1u;
  if(period>=${LONG_PERIOD_PIXEL}u){results[thread]=${LONG_PERIOD_PIXEL << 24 >>> 0}u|period;return;}
  let mean=roundedMean(gathered,count);
  results[thread]=mean.r|(mean.g<<8u)|(mean.b<<16u)|(period<<24u);
}`

const entryPoint = `
@group(0) @binding(1) var<storage,read_write> results:array<u32>;
@group(0) @binding(2) var<storage,read> params:array<f32>;
`

const pipelines = new WeakMap()
// 覚えた写像の表を広げる回数の上限と、広げる手間に見合う標本の数。外れる画素が減らなくなったら打ち切る。
const GROWTHS = 4, GROWTH_LEAST = 4096, GROWTH_WORTH = 0.7

async function pipelineFor(device, deep, { bases, cubic, distant, atlas, shifted, sealed, lean, precise, valued, slots, degree, leap, rimWidth, thrown, coil }, trap, period, homing, converging, image, exact, absolute, limit) {
  let cache = pipelines.get(device)
  if (!cache) pipelines.set(device, (cache = new Map()))
  const { cycle } = deep.task
  const prolonged = period > 0 && !homing && !converging && limit > PROLONGED
  const wide = isWide(deep.task), coded = isVast(deep.task), bounded = staysPaired(kernelProgram(deep.program), deep.task)
  const key = JSON.stringify([deep.task.iterationFunction, deep.program.terms, !!bases.length, cubic, distant, !!atlas, shifted, !!sealed, lean, precise, !!valued, slots, trap ? trapShaderKey(trap) : period, homing, converging, image, exact, absolute, bounded, prolonged, degree, leap, rimWidth > 0, thrown, !!coil, !!trap && wide, coded, cycle && [...cycle, limit]])
  let pipeline = cache.get(key)
  cache.delete(key)
  // 作っている途中でも同じカーネルを二度作らないよう、完成を待つ Promise のまま残す。
  if (!pipeline) {
    const code = rebasedShader(deep.program, { hasTable: !cycle && bases.length > 0, cycle: cycle && { start: cycle[0], end: cycle[1], limit }, cubic, distant, atlas: !!atlas, shifted, sealed: !!sealed, lean, precise, valued: !!valued, trap, period, homing, converging, exact, absolute, slots, prefix: degree, leap, rim: rimWidth > 0, thrown, coil: !!coil, coded, prolonged, bounded }) +
      (trap ? trapPixel(image, packing(wide)) : periodPixel) + entryPoint
    pipeline = device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
    })
    pipeline.catch(() => cache.delete(key))
    if (cache.size >= 6) cache.delete(cache.keys().next().value)
  }
  cache.set(key, pipeline)
  return pipeline
}

// 画面のどの点も参照の近くに留まり、同じ周期になると分かる場合に、その周期を返す。決められなければ -1。
function sharedPeriod(deep, reference, task) {
  const { orbit } = reference
  if (orbit.length <= task.maxIter) return -1
  const reach = periodSharingRadius(orbit, task)
  if (!(reach > 0) || !staysNear(deep, reference, reach)) return -1
  const period = referencePeriod(orbit, Math.floor(orbit.length / REPEATS))
  // 同じ写像を繰り返す式では、縮み方からも周期を求める。遅い収束の途中では答えが食い違うので、画素ごとの判定に任せる。
  if (isAutonomousStep(deep.task.iterationFunction) &&
      !(period && convergingPeriod(...[0, 1].map((axis) => Float64Array.from(orbit, (point) => point[axis])), orbit.length) === period)) return -1
  return period
}

// 周期判定は倍率によらず同じカーネルで行える。浅い画角では参照からすぐ離れ、単精度の反復と
// 縮小写像の外挿で判定する。確かめられない画素だけを CPU の倍精度へ回す。
export function canClassifyPeriod(view) {
  const formula = view.fractalType === 'mandelbrot' || view.fractalType === 'julia' ? 'z^2 + c' : view.iterationFunction
  // 拡大していない通常の二次式は、48 bit 整数の専用計算が全画素を GPU だけで確定できる。
  const julia = view.fractalType === 'julia' || view.fractalType === 'julia-custom'
  if (!julia && !findsConverging(view) && getQuadraticOrbitVariant(formula) === 'mandelbrot' && canRenderOrbitPeriodWebGPU({ max_iter: view.maxIter, ...view })) return false
  const program = deltaProgram(formula)
  return !!program && canShareKernel(program, formula) && view.requiredPrecision <= MAX_DELTA_BITS &&
    // 10 万回を超える反復は、参照を一周期で閉じられる深い画角だけで扱う。
    (view.max_iter ?? view.maxIter) <= (view.requiredPrecision > 48 ? iterationLimit(formula, program, true, view.requiredPrecision > LEAST_BITS) : MAX_ITERATIONS) && (view.escapeRadius ?? 4) > 0
}

export async function renderRebasedPeriod(device, task, stopped, borrowWorker, onProgress) {
  const quadratic = task.fractalType === 'mandelbrot' || task.fractalType === 'julia'
  // 始点の近くへ戻った点だけで判定するので、始点から離れて周期軌道を回る部分は、まとめた参照で飛ばせる。
  const plain = { ...task, ...(quadratic && { iterationFunction: 'z^2 + c' }), periodRotation: null, trapSpec: null }
  const coiled = task.coiled !== false && homeRange(task) < 0 && (await hasCoil({ ...plain, coiled: true }, stopped))
  if (stopped()) return null
  const deep = new CustomDeepZoom({ ...plain, coiled, recordOrbit: true, closeOrbit: true }, stopped, true)
  // 参照を一反復ずつ計算する画角では、反復の上限を超えると参照を持たない。
  if (stopped() || !deep.references[0]) return null
  // 反発的な周期にちょうど乗る式は、画素ごとに求めると丸めで周期から外れる。通常の配色が全画素を内側とする画角に合わせる。
  const cycle = needsCustomDeepZoom({ ...task, periodRotation: null, trapSpec: null }, true) ? deep.exactCycle() : 0
  if (cycle) return { ...uniformPeriod(task, cycle), repaired: 0, uniform: true }
  const closed = viewCycle(task)?.cycle
  const settled = closed ? new CustomDeepZoom({ ...deep.task, maxIter: closed[1], closeOrbit: false, sharedReference: null, cycle: closed }, stopped, true) : deep
  if (stopped()) return null
  const result = await renderRebasedOrbits(device, settled, task, stopped, onProgress, borrowWorker)
  return !result && !stopped() && deep.references[0]?.orbit.coil
    ? renderRebasedPeriod(device, { ...task, coiled: false }, stopped, borrowWorker, onProgress) : result
}

// 単精度の軌道だけでは脱出しない画素の周期を決められず、組の精度で最初から求め直す。そうなる画素が半分を超える画角かどうかを、
// 少数の標本で見積もる。超えるなら、はじめから組の精度で描く方が速く、脱出の判定も二つの計算の片方に偏らない。
export function staysUndecided({ task, step, mask, program }, { x, y, c, orbit }) {
  if (program.converge || PROBES * task.maxIter * program.ops.length > PROBE_OPERATIONS) return false
  // 参照が周期へ収束する画角では、参照に沿ったままの画素が多く、求め直しは少ない。
  if (convergingPeriod(...[0, 1].map((axis) => Float64Array.from(orbit, (point) => point[axis])), orbit.length)) return false
  const formula = compileIterationFunction(task.iterationFunction), next = formula.orbitPeriodEvaluator?.() ?? formula
  const bailout = (task.escapeRadius ?? 4) ** 2, far = 2 ** FREE_EXPONENT
  // 標本は、格子や座標軸に重ならないように散らす。
  let points = Array.from({ length: PROBES }, (_, k) => {
    const place = [(((k + 0.5) * 0.7548776662466927) % 1) * task.w - x, (((k + 0.5) * 0.5698402909980532) % 1) * task.h - y].map((v, axis) => v * step[axis])
    return { c: c.map((v, axis) => (mask & (1 << axis) ? v : v + place[axis])), z: orbit[0].slice(0, 2).map((v, axis) => (mask & (4 << axis) ? v + place[axis] : v)), apart: false }
  })
  for (let n = 0; n < task.maxIter && points.length > PROBES / 2; n++) {
    const reference = orbit[n + 1]
    points = points.filter((point) => {
      // 式によっては、返す配列を次の呼び出しで使い回す。
      const [re, im] = next(point.z[0], point.z[1], point.c[0], point.c[1], n)
      point.z = [re, im]
      point.apart ||= !reference || Math.max(Math.abs(re - reference[0]), Math.abs(im - reference[1])) > far
      return re * re + im * im <= bailout
    })
  }
  return points.filter(({ apart }) => apart).length > PROBES / 2
}

// GPU の結果を画素ごとの配列へ分け、決まらなかった画素の番号を missing に並べて、その数を返す。
// 非同期の長い関数の中に置くと最適化されにくいので、独立した関数にする。
function unpackTraps(data, request, missing, offset, { values, signs, smooth, otData, bits, levels }) {
  const result = new Uint32Array(data), numbers = new Float32Array(data)
  const mask = (1 << bits) - 1, shift = bits + 2, scale = 255 / levels
  let count = 0
  for (let i = 0; i < missing.length; i++) {
    const value = result[2 * i] | 0, pixel = request ? request[i] : i
    if (!value) {
      missing[count++] = pixel
      continue
    }
    const dest = offset + pixel
    values[dest] = value & mask
    signs[dest] = (value >>> bits) & 3
    if (smooth) smooth[dest] = (value >>> shift) * scale
    otData[dest] = numbers[2 * i + 1]
  }
  return count
}

function unpackPeriods(data, request, missing, offset, { packed, orbitPeriods, colors }) {
  const result = new Uint32Array(data)
  let count = 0
  for (let i = 0; i < missing.length; i++) {
    const value = result[i], pixel = request ? request[i] : i, kind = value >>> 24
    if (kind === UNKNOWN_PIXEL) {
      missing[count++] = pixel
      continue
    }
    const long = kind === LONG_PERIOD_PIXEL, found = long ? value & 0xffffff : kind
    packed[offset + pixel] = (long ? colors[((found - 1) % ORBIT_PERIOD_COLORS) + 2] : value) | 0xff000000
    if (orbitPeriods) orbitPeriods[offset + pixel] = found
  }
  return count
}

// 対応しない条件と、確定できない画素が多い場合は null を返し、従来の経路に任せる。ready は、呼び出し側で用意した最初の参照の表。
export async function renderRebasedOrbits(device, deep, task, stopped, onProgress, borrowWorker, ready = null) {
  const { w, h, trapSpec: trap } = task
  const samples = task.supersampling || 1, count = samples * samples
  let period = task.periodRotation != null ? shortPeriodLimit(task.maxIter) : 0
  // 軌道が閉じるまでの点だけを求める画面。周期の長さは、判定しなくても決まっている。
  const { cycle } = deep.task
  const bitmap = trap ? trapBitmap(trap) : null
  if (!deep.rebasable || !deep.references[0] || (deep.bailout === Infinity && !deep.program.converge) || (!period && (!trap || task.periodRotation != null)))
    return null
  // 画像が未設定の Bitmap は、標本の合成だけが特別な値になる。
  if (trap && isBitmapTrap(trap) && !bitmap) return null
  const image = !!bitmap && samples > 1
  const { orbit, result: [reached] } = deep.references[0]
  // 途中で打ち切った参照では、最大反復まで進められない。
  if (reached === 2 && !orbit.period && orbit.length <= deep.task.maxIter) return null
  // 参照が始点の近くへ戻る深い画角では、画素の軌道も戻る。周期の長さによらず、戻った点だけで判定できる。
  const range = period && !cycle ? homeRange(task) : 0
  const homing = range < 0 && (!!orbit.period || returnsHome(orbit, 2 ** range))
  // 拡大した画角では、収束の途中の軌道からも周期を求める。周期の長さは問わない。
  const converging = period > 0 && !homing && !cycle && findsConverging(task)
  // 画面全体が参照と同じ周期になる画角は、参照の軌道だけで決まる。
  const uniform = period && !cycle && reached === 2 && !orbit.period ? sharedPeriod(deep, deep.references[0], task) : -1
  if (uniform >= 0) return { ...uniformPeriod(task, uniform), repaired: 0, uniform: true }
  // 内側の画素は軌道の値によらず集合の色で塗る。色だけが要り、画面全体が内側なら、軌道を集計しなくてよい。
  if (trap && task.colorOnly && !cycle && staysInside(deep)) return { ...new MandelbrotCustom().insideTile(task), otData: new Float32Array(w * h), repaired: 0, uniform: true }
  // 参照が長い周期に収束する画角では、画面の大半が同じ周期になる。CPU へ回さずに済むよう、その周期まで GPU で調べる。
  if (period && !homing && !converging && !cycle && reached === 2) {
    const longest = Math.min(MAX_TAIL_PERIOD, Math.floor((task.maxIter + 1) / REPEATS))
    period = Math.max(period, referencePeriod(orbit, longest))
  }
  // 倍精度で足りる画角の長い周期は、許容差の近くだけを組の精度の絶対座標で求め直す。
  // 周期の点が c とちょうど重なる式では、単精度の丸めだけで TIA の項が変わる。
  const absolute = (cycle || ((converging || period > SHORT_ORBIT_PERIOD) && !homing && isLight(deep.program))) && task.requiredPrecision <= MAX_ABSOLUTE_BITS
  const colors = trap ? trapParameters(trap) : null
  if (bitmap) {
    const [r, g, b] = hexColorToRgb(trap.bitmapBackgroundColor)
    colors[12] = r * 65536 + g * 256 + b
  }
  const words = trap ? 2 : 1
  const rows = Math.max(1, Math.min(h, Math.floor(Math.min(MAX_DISPATCH_SAMPLES, dispatchSamples({ task, program: deep.program })) / (w * count))))
  if (w * rows > 64 * device.limits.maxComputeWorkgroupsPerDimension) return null
  const { allocate, finish } = borrowDeepGpuScratch(device)
  let completed = false
  deep.mapped = true
  let sampler = null
  const prepare = async (reference, exact = false, sealed = false, made = null) => {
    const base = made ?? (homing ? prepareRebase(deep, reference, trap, 0, range)
      : prepareRebase(deep, reference, trap, cycle ? 0 : converging ? task.maxIter + 1 : REPEATS * period, undefined, converging))
    if (!base || stopped()) return null
    // 覚えた写像だけで進めるカーネル。表を外れた画素だけを、式も計算するカーネルで求め直す。
    const data = sealed && base.atlas ? { ...base, sealed: true } : base
    const compile = (fine, data = base) => pipelineFor(device, deep, data, trap, cycle ? 0 : period, homing, converging, image, fine, fine && absolute, task.maxIter)
    // 収束の途中から周期を求める画角では、内側の画素の多くを組の精度で求め直す。2 本目のカーネルも並行して作り始める。
    if (converging && !exact) compile(true).catch(() => {})
    if (data.sealed) {
      // 残りを描くカーネルと、収束式の遠方のマスを作るカーネルも、ほぼ必ず要るので並行して作る。
      compile(true).catch(() => {})
      if (deep.program.converge && !base.settled()) sampler ??= mapSampler(device, deep, reference)
    }
    const pipeline = await compile(exact, data)
    if (stopped()) return null
    // 始点の近くとみなす範囲（log2）。戻る点を使わない場合は、閉じた参照を何周もたどる標本だけ、短い周期との見かけの一致を除く。
    const setting = homing ? range : Number(!!reference.orbit.period)
    return { pipeline, data: base, sealed: !!data.sealed, reference, ...uploadRebased(device, allocate, deep, reference, data, colors ?? [setting]) }
  }
  try {
    const affordable = w * rows * count * task.maxIter * deep.program.ops.length <= EXACT_OPERATIONS
    const straight = !!cycle || (converging && affordable && staysUndecided(deep, deep.references[0]))
    let primary = await prepare(deep.references[0], straight, true, ready)
    if (!primary) return null
    const input = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    const output = allocate(w * rows * words * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const read = allocate(output.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    const retry = allocate(w * rows * 4, input)
    const pool = allocate(POOL_BYTES, input)
    const shared = [[1, output], [3, retry]]
    shared.push([7, pool])
    const source = bitmap ?? (period ? orbitPeriodColors(task, homing || converging ? task.maxIter : undefined) : null)
    if (source) {
      const buffer = allocate(source.byteLength, input)
      device.queue.writeBuffer(buffer, 0, source)
      shared.push([bitmap ? 6 : 5, buffer])
    }
    const bind = (kernel) => {
      kernel.group = device.createBindGroup({
        layout: kernel.pipeline.getBindGroupLayout(0),
        entries: [...kernel.entries, ...shared.map(([binding, buffer]) => ({ binding, resource: { buffer } }))],
      })
      return kernel
    }
    bind(primary)
    async function compute({ pipeline, group, settings, sealed, data }, y, size, indices, encodeFrame = null) {
      device.queue.writeBuffer(settings, 0, new Float32Array([size, samples, w, y]))
      device.queue.writeBuffer(settings, 31 * 4, new Float32Array([indices ? 1 : 0]))
      if (indices) device.queue.writeBuffer(retry, 0, indices)
      let encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      dispatchPool(device, pass, pool, size, 0, indices && data.atlas && !sealed ? FORMULA_LANES : undefined)
      pass.end()
      if (encodeFrame) {
        device.queue.submit([encoder.finish()])
        // 全画素が決まっていれば、読み戻さずに配色と圧縮まで済ませる。
        const blob = await encodeFrame(output, { bits })
        if (blob || stopped()) return { blob }
        encoder = device.createCommandEncoder()
      }
      encoder.copyBufferToBuffer(output, 0, read, 0, size * words * 4)
      device.queue.submit([encoder.finish()])
      await read.mapAsync(GPUMapMode.READ, 0, size * words * 4)
      return read.getMappedRange(0, size * words * 4)
    }
    const values = trap && new Int32Array(w * h), signs = trap && new Int8Array(w * h)
    const smooth = trap && task.smooth ? new Uint8ClampedArray(w * h) : null
    const otData = trap && new Float32Array(w * h)
    const rgba = period ? new Uint8ClampedArray(w * h * 4) : null, packed = period && new Uint32Array(rgba.buffer)
    const orbitPeriods = period && task.showPeriodLabels ? new Uint32Array(w * h) : null
    const renderer = new MandelbrotCustom({ shouldStop: stopped })
    renderer.escapeRadius = task.escapeRadius ?? 4
    renderer.iterate = (x, y) => deep.direct(x, y)
    const scratch = new Float32Array(1)
    const { bits, levels } = packing(isWide(deep.task))
    const closed = cycle && trap && new CustomDeepZoom({ ...closeCycle(task), periodRotation: null, trapSpec: null, directOnly: true }, stopped)
    const one = { ...task, w: 1, h: 1, skipTopLeft: false }
    function repair(x, y) {
      const i = y * w + x
      renderer.calculatePixel(0, 1, 0, x, 1, 1, y, values.subarray(i), smooth?.subarray(i), signs.subarray(i), scratch, scratch, task.supersampling)
      otData[i] = renderer.deepTraps(one, closed || deep, null, y, x)[0]
    }
    let repaired = 0, growths = primary.sealed && !primary.data.settled() ? GROWTHS : 0, before = 0
    // 倍精度で足りる画角の未確定画素は、参照を替えても判定の余裕が変わらない。
    const shallow = period > 0 && !needsCustomDeepZoom(task)
    const marks = period ? new Uint32Array(h) : null
    for (let y = 0; y < h; y += rows) {
      let kernel = primary, indices = null, size = w * Math.min(rows, h - y), missing = 0
      for (let used = 1; ; used++) {
        const data = await compute(kernel, y, size, indices, used === 1 && !indices && trap && size === w * h ? task.encodeFrame : null)
        if (stopped()) return null
        if (data.blob) {
          completed = true
          return { blob: data.blob, repaired: 0 }
        }
        const request = indices
        indices = new Uint32Array(size)
        missing = trap
          ? unpackTraps(data, request, indices, y * w, { values, signs, smooth, otData, bits, levels })
          : unpackPeriods(data, request, indices, y * w, { packed, orbitPeriods, colors: source })
        read.unmap()
        if (!missing) break
        indices = indices.subarray(0, missing)
        // 参照の追加で未確定画素が減らなくなったら、残りは画素ごとに求める方が速い。
        const stalled = period > 0 && used > 3 && missing > 0.8 * size
        size = missing
        if (kernel.sealed) {
          if (growths > 0 && missing * count > GROWTH_LEAST) {
            growths = growths < GROWTHS && !(missing < GROWTH_WORTH * before) ? 0 : growths - 1
            before = missing
            if (!growths) kernel.data.settle()
            else {
              const table = await kernel.data.atlas(indices, (i) => [i % w, y + Math.floor(i / w)], sampler)
              if (stopped()) return null
              if (table) {
                used--
                kernel.data.table = table
                primary = kernel = bind(await prepare(kernel.reference, straight, true, kernel.data))
                continue
              }
            }
          }
          kernel = await prepare(kernel.reference, true, false, kernel.data)
          if (stopped()) return null
          bind(kernel)
          continue
        }
        // まず同じ参照のまま、離れた後を組の精度で求め直す。以降の参照もこのカーネルで進める。
        if (used === 1 && !straight && (orbit.coil || (missing * count * repairCost(deep) > 2 && missing * count * task.maxIter * deep.program.ops.length <= EXACT_OPERATIONS))) {
          kernel = await prepare(deep.references[0], true, false, ready)
          if (stopped()) return null
          if (!kernel) break
          bind(kernel)
          continue
        }
        // 周期軌道を長く回る軌道は、画素ごとにも別の参照としても、一反復ずつ計算すると終わらない。
        // 届く深さなら一反復ずつの参照で描き直し、それより深ければ、決まらない画素があることを知らせる。
        if (orbit.coil) return task.requiredPrecision <= PLAIN_PRECISION ? null : { error: `${missing} pixels could not be decided at this depth` }
        if (shallow || stalled || used >= MAX_REFERENCES || missing * count * repairCost(deep) < 8) break
        const pixel = indices[Math.floor(missing / 2)], x = pixel % w, py = y + Math.floor(pixel / w)
        deep.addReference(x, py, true)
        const reference = deep.references.find((ref) => ref.x === x && ref.y === py)
        kernel = !stopped() && reference && (await prepare(reference, true))
        if (stopped()) return null
        if (!kernel) break
        bind(kernel)
      }
      repaired += missing * count
      if (period) {
        if (repaired > w * h * count / 4) return null
        for (let i = 0; i < missing; i++) {
          const pixel = y * w + indices[i]
          packed[pixel] = ORBIT_PERIOD_CPU_PIXEL << 24
          marks[Math.floor(pixel / w)]++
        }
      } else {
        if (repaired * task.maxIter > REPAIR_ITERATIONS && repaired > 64 && !task.finalOnly) return null
        for (let i = 0; i < missing; i++) {
          if (stopped()) return null
          repair(indices[i] % w, y + Math.floor(indices[i] / w))
        }
      }
      onProgress?.('pixels', Math.min(h, y + rows) * w, w * h)
    }
    if (period && repaired) {
      const { onUpdate, borrowTiaWorker, ...plain } = closeCycle(task)
      // 残るのは反復の長い画素なので、一つの Worker に数十ミリ秒分以上は割り当てない。
      const batch = shallow ? Math.max(32, 2 ** 18 / task.maxIter) : 8
      // ごく少数なら、Worker とのやり取りより、その場で求める方が速い。
      if (repaired * task.maxIter <= (absolute ? 2 ** 20 : shallow ? 2 ** 16 : 2 ** 12)) {
        await new MandelbrotCustom({ shouldStop: stopped }).process({ ...plain, periodGpuRgba: rgba, periodGpuLabels: orbitPeriods })
        if (stopped()) return null
      } else if (!(await refineOnCpu(plain, rgba, orbitPeriods, marks, repaired / count, stopped, borrowWorker, undefined, null, batch))) return null
    }
    completed = true
    return period ? { rgba, orbitPeriods, repaired } : { values, signs, smooth, otData, repaired }
  } finally {
    finish(completed)
  }
}
