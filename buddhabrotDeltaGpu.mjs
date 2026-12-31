/** Fractal Laboratory プロジェクトの一部。ライセンスは GPL-3.0。 */
// 単精度 2 個の組でも画素を区別できない倍率の Buddhabrot を、参照軌道との差分で描く WGSL の部品。
// 参照は CPU の固定小数点で一本だけ求める。標本は参照の番号・差分・指数を持って進み、参照から大きく離れた後は
// 組の精度の座標で続ける。標本列、色、加算、空いたレーンに次の標本を渡す仕組みは、浅い画角の描画と共用する。
import { deltaShader, isRichKind, parameterOnly, referenceValues, richFunctions } from './customDeltaShader.mjs'
import { CustomDeepZoom, MAX_DELTA_BITS } from './customDeepZoom.mjs'
import { deltaProgram, kernelProgram } from './customPerturbation.mjs'
import { FxP, fromJSON, fromNumber, toNumber } from './fxp.mjs'
import { getBuddhabrotProjection } from './buddhabrotProjection.mjs'
import { formulaOf, MAX_PAIRED_BITS, pairedBuddhabrotProgram, pairedProjection, samplingBits, viewBits } from './buddhabrotPairedGpu.mjs'
import { splitPair } from './pairedFloatWgsl.mjs'
import { historyShader } from './rebasedHistory.mjs'
import { coordinateMask } from './sharedCalculations.mjs'
import { ATLAS_EXPONENT, canShareKernel, extended, FIRST_LEVEL, isLocked, NEVER, powerVanishes, prepareRebase, UNRECORDED } from './rebasedPerturbation.mjs'
import { cubicShader } from './rebasedCubic.mjs'
import { atlasShader } from './formulaAtlas.mjs'
import { COLOR_PARAMETERS, extendedDelta, extendedHelpers, fineFunctions, FREE_EXPONENT, HOME_LIMIT, pairedAdvance, rebasedParameters, richExtended, rimShader } from './rebasedPerturbationGpu.mjs'

// 差分が 2^-28 より小さいうちに参照を離れると、標本どうしの差が組の精度の座標に残らない。
const PAIRED_EXPONENT = 28
// 参照から離れた軌道が始点のこの近さまで戻ったら、始点からの差分に置き換える。
const HOME_REACH = 2 ** -6
// 参照は、描画のたびに画面を止めて計算する。これより多い反復は従来の経路に任せる。
const MAX_REFERENCE_ITERATIONS = 2 ** 20
// 重い式を多く反復する参照は、この時間で打ち切る。同じ式と反復回数では、次から計算を始めない。
const REFERENCE_TIME_LIMIT = 5000
let slowReference

const isJulia = ({ fractalType }) => fractalType === 'julia' || fractalType === 'julia-custom'
// どの標本も同じ c を使う描画。標本域が広くても、始点からの差分だけで参照を共有できる。
const sharesParameter = (params) => (coordinateMask(isJulia(params), params) & 3) === 3

/** 参照との差分で描ける画角と式かどうか。参照の計算前に決まる条件だけを調べる。 */
export function canDeltaBuddhabrot(params, width = params.width, maxIter = params.maxIter ?? 0) {
  const { fixedView } = params, sampling = samplingBits(params, width)
  if (!fixedView || viewBits(fixedView.zoom, width) > MAX_DELTA_BITS || sampling > MAX_DELTA_BITS || maxIter > MAX_REFERENCE_ITERATIONS) return false
  // 標本域が広いと、c が標本ごとに大きく変わり、一本の参照を共有できない。
  if (sampling <= 27 && !sharesParameter(params)) return false
  try {
    const formula = formulaOf(params)
    return canShareKernel(deltaProgram(formula), formula)
  } catch {
    return false
  }
}

/** 単精度では画素を区別できない描画を、標本の取得から加算まで GPU だけで行えるかどうか。 */
export const canExtendBuddhabrot = (params, width = params.width) =>
  !!pairedBuddhabrotProgram(params, width) || canDeltaBuddhabrot(params, width)

// 倍率と中心を同じ桁の固定小数点に直す。虚部は、画面の座標ではなく複素平面の向きで持つ。
function placeSamples(params, { width, height }) {
  const { fixedView, fixedSampling, juliaFixed } = params
  const precision = Math.max(128, ...[fixedView, fixedSampling].map((view) => view?.zoom.scale ?? 0), juliaFixed?.[0].scale ?? 0) + 64
  const literal = (value) => fromNumber(value, precision).bigInt
  const fixed = (value) => fromJSON(value).withScale(precision).bigInt
  const flip = ([x, y]) => [x, -y]
  const view = flip(fixedView.center.map(fixed)), zoom = fixed(fixedView.zoom)
  const sampling = fixedSampling ?? (params.samplingCenter ? null : fixedView)
  const source = sampling ? flip(sampling.center.map(fixed)) : [params.samplingCenter.x, -params.samplingCenter.y].map(literal)
  const sampleZoom = sampling ? fixed(sampling.zoom) : literal(params.samplingZoom ?? params.zoom)
  const unit = 1n << BigInt(precision)
  const half = params.samplingRadius > 0 ? literal(params.samplingRadius) : (2n * unit * unit) / sampleZoom
  const vertical = params.samplingRadius > 0 ? half :
    params.samplingAspect === undefined ? (half * BigInt(height)) / BigInt(width) : (half * literal(params.samplingAspect)) >> BigInt(precision)
  return { precision, view, zoom, source, sampleZoom, extent: [half, vertical] }
}

// シェーダーへ渡す、描画ごとの値の数。区間の表の位置はこの後に続く。
const SETTINGS = 36

const absolute = (value) => (value < 0n ? -value : value)

// z^2+z/c を -1 から始めた軌道のように、どの標本もちょうど反発的な周期点に乗る式がある。浮動小数点では丸めの分だけ
// 外れて離れていくので、固定小数点の計算に任せる。
const SETTLED_STEPS = 12
function staysOnUnstableCycle(deep, { orbit }, exponent) {
  const { evaluate, precision, mask, span, program } = deep
  if (program.converge || isLocked(kernelProgram(program)) || orbit.length <= SETTLED_STEPS) return false
  const near = 1n << BigInt(Math.max(0, precision - exponent - 32))
  const same = (a, b) => a.every((v, i) => absolute(v - b[i]) < near)
  const end = orbit.fixed.at(SETTLED_STEPS)
  const cycle = [1, 2, 3, 4].find((k) => same(end, orbit.fixed.at(SETTLED_STEPS - k)))
  if (!cycle) return false
  const next = (z, c) => evaluate({ z, c, n: 1, history: [] })
  const shift = span.map((v, i) => v / BigInt(3 + i)), c = orbit.fixedC.map((v, i) => (mask & (1 << i) ? v : v + shift[i]))
  const points = [orbit.fixed.at(0).map((v, i) => (mask & (4 << i) ? v + shift[i] : v))]
  while (points.length <= SETTLED_STEPS) {
    const point = next(points.at(-1), c)
    if (!point) return false
    points.push(point)
  }
  if (!same(points[SETTLED_STEPS], points[SETTLED_STEPS - cycle])) return false
  const step = near << 8n
  return [[step, 0n], [0n, step]].some((move) => {
    let a = points[SETTLED_STEPS], b = a.map((v, i) => v + move[i])
    for (let k = 0; k < cycle && a && b; k++) [a, b] = [next(a, c), next(b, c)]
    return !a || !b || a.some((v, i) => absolute(v - b[i]) * 16n > step * 17n)
  })
}

// 参照の点は、始点との差の上位の桁だけが残っている。画面のすぐ近くを通る点では、中心との差に要る桁が足りなくなるので、
// 一つ前の点から求め直す。それも始点から遠ければ、先頭から全桁で計算する。
const KEPT_DIGITS = 192
const PASSING_DIGITS = 150
function exactPoints(deep, { orbit: { fixed, fixedC } }, passes) {
  const { precision, task } = deep, stored = (n) => fixed.at(n)
  if (Array.isArray(fixed) || task.requiredPrecision < PASSING_DIGITS) return stored
  const near = 1n << BigInt(precision - PASSING_DIGITS), home = 1n << BigInt(precision - KEPT_DIGITS / 3), start = fixed.at(0)
  const points = new Map(), locked = isLocked(kernelProgram(deep.program)), history = [], full = [start]
  const advance = (z, n, past) => deep.evaluate({ z, c: fixedC, n: n - 1, history: past }) ?? fixed.at(n)
  return (n) => {
    if (!n || !passes(n, near)) return stored(n)
    if (!points.has(n)) {
      const z = fixed.at(n - 1), rough = locked || z.some((v, i) => absolute(v - start[i]) >= home)
      while (rough && full.length <= n) full.push(advance(full.at(-1), full.length, history))
      points.set(n, rough ? full[n] : advance(z, n, []))
    }
    return points.get(n)
  }
}

/** 参照軌道と、シェーダーが読む表を作る。描けない条件では null を返す。 */
export function prepareDeltaBuddhabrot(params, size, stopped = () => false) {
  const { width, height } = size, maxIter = params.maxIter
  const pace = `${maxIter} ${formulaOf(params)}`, deadline = performance.now() + REFERENCE_TIME_LIMIT
  if (slowReference === pace || !canDeltaBuddhabrot(params, width, maxIter)) return null
  const halted = () => {
    if (performance.now() > deadline) slowReference = pace
    return slowReference === pace || stopped()
  }
  const formula = formulaOf(params), julia = isJulia(params)
  const { precision, view, zoom, source, sampleZoom, extent } = placeSamples(params, size)
  // 組の精度で標本を区別できる広さの標本域では、標本の座標も軌道も、浅い画角と同じ組の精度の計算から始める。
  const detached = samplingBits(params, width) <= MAX_PAIRED_BITS && sharesParameter(params)
  // 標本域の中を拡大した画面では、画面の中心に参照を置く。画面の近くを通る点の桁が最も多く残る。
  const inside = view.every((v, i) => absolute(v - source[i]) <= extent[i])
  const center = detached || (inside && sampleZoom < zoom) ? view : source
  const reach = extent.map((v, i) => (detached ? (2n << BigInt(2 * precision)) / zoom : v + absolute(source[i] - center[i])))
  const edge = (sign) => center.map((v, i) => new FxP(i ? -v + sign * reach[i] : v + sign * reach[i], precision))
  const deep = new CustomDeepZoom({
    iterationFunction: formula, fractalType: julia ? 'julia-custom' : 'custom', maxIter, escapeRadius: params.escapeRadius,
    juliaRe: params.juliaRe, juliaIm: params.juliaIm, juliaFixed: params.juliaFixed, juliaComponents: params.juliaComponents,
    z0Real: params.z0Real, z0Imag: params.z0Imag, z0Components: params.z0Components,
    precision: precision - 64, requiredPrecision: Math.max(samplingBits(params, width), viewBits(params.fixedView.zoom, width)),
    w: 2, h: 2, frameWidth: 2, frameHeight: 2, xOffset: 0, yOffset: 0, frameTopLeft: edge(-1n), frameBottomRight: edge(1n),
    recordOrbit: true, closeOrbit: true,
  }, halted, true)
  const reference = deep.references[0]
  if (!deep.rebasable || !reference || halted()) return null
  if (reference.result[0] === 2 && !reference.orbit.period && reference.orbit.length <= maxIter) return null
  // 演算の多い式では、参照から離れた標本を、平面のマスごとに覚えた写像で進める。標本域に散らした点の軌道から、通るマスを作る。
  deep.mapped = true
  const [middle, spread] = [source, extent].map((list) => list.map((v) => toNumber(v, precision)))
  deep.scatter = (x, y) => {
    const at = [middle[0] + (x - 1) * spread[0], middle[1] + (y - 1) * spread[1]], { orbit, c } = reference
    return [orbit[0].map((v, k) => (deep.mask & (4 << k) ? at[k] : v)), c.map((v, k) => (deep.mask & (1 << k) ? v : at[k]))]
  }
  const program = kernelProgram(deep.program), { fixed, fixedC } = reference.orbit
  const shift = deep.precision - precision, wide = (value) => value << BigInt(shift)

  // 参照の各点の、画面上の位置。画面の外でも、近くの標本が画面に入ることがある。
  const { xx, xy, yx, yy, tx, ty } = getBuddhabrotProjection(params.iterationFunction, params.fractalType)
  const unit = BigInt(deep.precision), constant = (value) => fromNumber(value, deep.precision).bigInt
  const [mxx, mxy, myx, myy, mtx, mty] = [xx, xy, yx, yy, tx, ty].map(constant), target = view.map(wide)
  const identity = xx === 1 && yy === 1 && !xy && !yx && !tx && !ty
  const project = ([x, y]) => identity ? [x, y] : [((mxx * x + mxy * y) >> unit) + mtx, ((myx * x + myy * y) >> unit) + mty]
  // 画素の間隔の逆数を、仮数と 2 の指数に分ける。
  const magnification = zoom * BigInt(width), lift = magnification.toString(2).length - 1 - precision - 2
  const mantissa = toNumber(magnification, precision + 2 + lift)
  const pixel = (point) => {
    const [x, y] = project(point), clip = (value) => Math.max(-1e30, Math.min(1e30, value))
    return [clip(toNumber(x - target[0], deep.precision - lift) * mantissa + width / 2), clip(toNumber(target[1] - y, deep.precision - lift) * mantissa + height / 2)]
  }
  // 画面から遠い点は、倍精度の差で足りる。深い画角では画素の位置が必ず打ち切り値になるので、桁の多い変換を省く。
  const [aimX, aimY] = view.map((v) => toNumber(v, precision)), swift = lift > 130
  const rough = (n) => {
    const [x, y] = reference.orbit[n] ?? [NaN, NaN]
    return [xx * x + xy * y + tx - aimX, yx * x + yy * y + ty - aimY]
  }
  const remote = (value) => swift && Math.abs(value) > 2 ** -20
  const beside = (point) => project(point).map((v, i) => v - target[i])
  const points = exactPoints(deep, reference, (n, near) => !rough(n).some(remote) && beside(fixed.at(n)).every((v) => absolute(v) < near))
  // 参照の n 番目の点から画面までの距離（log2）。差分がこれより小さい標本の点は、画面に入らない。
  const turn = Math.log2(Math.hypot(xx, xy, yx, yy)) + 2 ** -8
  const distance = (n) => {
    const far = Math.max(...rough(n).map(Math.abs))
    if (remote(far)) return Math.log2(far) - turn
    const gap = beside(points(n)), [x, y] = gap.map((v) => Math.abs(toNumber(v, deep.precision - lift) * mantissa))
    // 画面からはみ出した長さを、画素の間隔を単位に求める。
    const beyond = Math.hypot(Math.max(0, x - width / 2), Math.max(0, y - height / 2))
    if (beyond < 2 ** -4) return NEVER
    if (Number.isFinite(beyond)) return Math.log2(beyond) - Math.log2(mantissa) - lift - turn
    return Math.max(...gap.map((v) => extended(v, deep.precision)).map(([m, e]) => (m ? Math.log2(Math.abs(m)) + e : NEVER))) - turn
  }
  deep.sight = { distance, key: [...target, magnification, width, height, xx, xy, yx, yy, tx, ty].join() }
  const data = prepareRebase(deep, reference, null, maxIter + 1)
  if (!data || halted() || data.loop || data.gap || staysOnUnstableCycle(deep, reference, data.exponent)) return null
  const scaled = (value) => splitPair(toNumber(value, deep.precision - data.exponent))
  const plain = (value) => splitPair(toNumber(value, deep.precision))
  const count = data.last + 1, rows = new Float32Array(4 * (count + Math.ceil(count / 2)))
  rows.set(data.points.subarray(0, 4 * count))
  for (let n = 0; n < count; n++) {
    const [x, y] = rough(n)
    rows.set(remote(x) && remote(y) ? [Math.sign(x) * 1e30, -Math.sign(y) * 1e30] : pixel(points(n)), 4 * count + 2 * n)
  }

  const step = [0, 0], origin = fixed.at(0), sampled = source.map(wide)
  const settings = rebasedParameters(deep, reference, data, step, [
    count, mantissa, lift, Number(viewBits(params.fixedView.zoom, width) > MAX_PAIRED_BITS),
    ...target.flatMap(plain),
    ...sampled.flatMap((v, i) => scaled(v - fixedC[i])),
    ...sampled.flatMap((v, i) => scaled(v - origin[i])),
    ...(detached ? extent.flatMap((v) => plain(wide(v))) : extent.flatMap((v) => scaled(wide(v)))),
    ...sampled.flatMap(plain),
    ...pixel(sampled), 0, 0,
    ...(data.seed ?? Array(8).fill(0)),
  ])
  return {
    program, detached, precise: data.precise, valued: !!data.valued, slots: data.slots, locked: isLocked(program), rimmed: data.rimWidth > 0,
    atlas: !!data.atlas, shifted: data.shifted, lean: data.lean, leaps: data.bases.length > 0, cubic: data.cubic, stride: data.stride,
    buffers: { orbit: rows, table: data.table, settings },
  }
}

/** 差分で進める反復・標本座標・投影の WGSL。状態は、差分なら (差分, 指数, 参照の番号)、離れた後は組の精度の座標。 */
export function deltaBuddhabrotShader({ program, detached, precise, valued, slots, locked, rimmed, atlas, shifted, lean, leaps, cubic, stride }, projection, { samplingRadius }) {
  const { converge } = program, home = converge ? 1 : 0
  const parts = [program, converge?.residual], rich = parts.some((part) => part?.ops.some(({ kind }) => isRichKind(kind)))
  const held = parameterOnly(program)
  const at = (k) => `params[${COLOR_PARAMETERS + k}]`
  const pair = (k) => `vec4f(${[0, 1, 2, 3].map((i) => at(k + i)).join(',')})`
  const seed = (k) => at(28 + k)
  const axis = (real, imag, name) => [[real, 'x'], [imag, 'y']].filter(([k]) => k !== 0)
    .map(([k, part]) => `${k === 1 ? '' : `${k.toExponential()}*`}${name}.${part}`).join('+') || '0.0'
  return `
${lean ? '' : deltaShader(program, 0, false, false, 0, true, '', valued ? referenceValues(program) : null)}
${rich && (lean || !program.ops.some(({ kind }) => isRichKind(kind))) ? richFunctions : ''}
${converge && !lean ? deltaShader(converge.residual, 0, false, false, 0, true, 'Residual') : ''}
${pairedAdvance(program, converge, locked, false, atlas)}
${atlas ? atlasShader('u32(table[u32(params[33])].w)') : ''}
@group(0) @binding(2) var<storage,read> orbit:array<vec4f>;
@group(0) @binding(3) var<storage,read> table:array<vec4f>;
@group(0) @binding(9) var<storage,read> params:array<f32>;
var<private> uncertain:bool;
// 複数の反復をまとめて進めてよいかどうかと、実際に進めた反復数。
var<private> leaping:bool;
var<private> leapt:u32;
fn power(k:i32)->f32{return bitcast<f32>(u32(clamp(k,-127,127)+127)<<23u);}
${historyShader(program, slots)}
${fineFunctions}
${extendedHelpers}
${rich ? richExtended : ''}
${precise && !lean ? extendedDelta(program) : ''}
fn lowDigits(m:u32)->vec2f{
  let pair=table[u32(params[17])+(m>>1u)];
  return select(pair.xy,pair.zw,(m&1u)==1u);
}
fn overflowed(d:vec2f)->bool{
  let bits=bitcast<vec2u>(d)&vec2u(0x7f800000u);
  return bits.x==0x7f800000u || bits.y==0x7f800000u;
}
fn peakExponent(d:vec2f)->i32{
  return i32((bitcast<u32>(max(abs(d.x),abs(d.y)))>>23u)&255u)-127;
}
${rimmed ? rimShader : ''}
${leaps && cubic ? cubicShader : ''}
// apart は参照から離れたかどうか。whereabouts は単精度の現在地で、脱出の判定に使う。
var<private> apart:bool;
var<private> whereabouts:vec2f;
var<private> sampleOffset:vec2f;
var<private> sampleConverged:bool;
// 標本どうしの差か画素の位置が、組の精度の座標に残らなかった軌道。
var<private> blurred:bool;
var<private> reported:bool;

fn sampleUnit(word:u32)->vec2f{return pQuick(f32(word>>16u)*0x1p-16,f32(word&0xffffu)*0x1p-32);}
// 標本域の中心からの距離。差分から始める場合は 2^-ec を単位とする。
fn deltaSample(id:u32)->vec4f{
  let words=sampleWords(id);
  let x=sampleUnit(words.x);
  let y=sampleUnit(words.y);
  let extent=${pair(16)};
  ${samplingRadius ? `let radius=pMul(extent.xy,pSqrt(x));
  let turn=pSinCos(pMul(vec2f(${splitPair(2 * Math.PI).map((v) => v.toExponential()).join(',')}),y));
  let offset=vec4f(pMul(radius,turn.zw),-pMul(radius,turn.xy));` : `let offset=vec4f(pMul(extent.xy,pAdd(2.0*x,vec2f(-1.0,0.0))),pMul(extent.zw,pAdd(-2.0*y,vec2f(1.0,0.0))));`}
  ${detached ? `let middle=${pair(20)};
  return vec4f(pAdd(middle.xy,offset.xy),pAdd(middle.zw,offset.zw));` : 'return offset;'}
}
fn samplePlace(sample:vec4f)->vec2f{
  return ${detached ? 'sample.xz' : `${pair(20)}.xz+sample.xz*power(-i32(params[8]))`};
}
fn toPixels(d:vec2f,k:i32)->vec2f{
  let scale=${at(1)}*power(k);
  return vec2f(${axis(projection.xx, projection.xy, 'd')},-(${axis(projection.yx, projection.yy, 'd')}))*scale;
}
fn pairPixel(z:vec4f)->vec2f{
  let middle=${pair(4)};
  ${pairedProjection(projection, 'z', 'middle')}
  return vec2f(x.x,y.x)*(${at(1)}*power(i32(${at(2)})))+vec2f(f32(u.width),f32(u.height))*0.5;
}
fn samplePixel(sample:vec4f)->vec2f{
  return ${detached ? 'pairPixel(sample)' : `vec2f(${at(24)},${at(25)})+toPixels(sample.xz,i32(${at(2)})-i32(params[8]))`};
}
fn deltaPixel(z:vec4f)->vec2f{
  if(apart){
    let place=pairPixel(z);
    // 画素の間隔が組の精度の刻みより狭い画角では、離れた軌道の位置を決められない。
    if(${at(3)}>0.0 && all(place>=vec2f(0.0)) && place.x<f32(u.width) && place.y<f32(u.height)){blurred=true;}
    return place;
  }
  let m=u32(z.w);
  let row=orbit[u32(${at(0)})+(m>>1u)];
  return select(row.xy,row.zw,(m&1u)==1u)+toPixels(z.xy,i32(${at(2)})-i32(z.z));
}

fn deltaOutside(z:vec4f)->bool{
  let size=dot(whereabouts,whereabouts);
  ${rimmed ? `// 脱出円のすぐ近くでは、単精度の大きさから標本ごとの内外が決まらない。
  if(!apart && abs(size-params[11])<params[30]){let m=u32(z.w);return beyondRim(m,orbit[m].xy,z.xy,i32(z.z));}
  ` : ''}return !(size<=u.escapeRadius*u.escapeRadius);
}
fn deltaStart(sample:vec4f)->vec4f{
  uncertain=false;
  blurred=false;
  reported=false;
  sampleConverged=false;
  pairWide=false;
  parameterHeld=false;
  ${program.reads?.length ? 'separatedAt=0u;' : ''}
  let ec=i32(params[8]);
  let c=vec2f(params[9],params[10]);
  whereabouts=samplePlace(sample);
  ${detached ? `sampleOffset=vec2f(0.0);
  parameterPair=widened(c,vec2f(params[18],params[19]));
  apart=true;
  ${held ? 'holdParameter(c,vec2f(parameterPair.x,parameterPair.z),vec2f(0.0),1.0,0.0);' : ''}
  holdPair();
  let middle=orbit[0].xy;
  let low=lowDigits(0u);
  let first=vec4f(select(vec2f(middle.x,low.x),sample.xy,params[14]>0.0),select(vec2f(middle.y,low.y),sample.zw,params[15]>0.0));
  whereabouts=first.xz;
  return first;` : `apart=false;
  let fromC=${pair(8)};
  let fromStart=${pair(12)};
  sampleOffset=vec2f(pAdd(fromC.xy,sample.xy).x,pAdd(fromC.zw,sample.zw).x)*vec2f(params[24],params[25]);
  let d=vec2f(pAdd(fromStart.xy,sample.xy).x,pAdd(fromStart.zw,sample.zw).x)*vec2f(params[14],params[15]);
  parameterPair=widened(c,vec2f(params[18],params[19])+sampleOffset*power(-ec));
  ${held ? 'holdParameter(c,c+sampleOffset*power(-ec),sampleOffset,power(min(ec,100)),select(power(-ec),0.0,ec>126));' : ''}
  whereabouts=orbit[0].xy+d*power(-ec);
  return vec4f(d,f32(ec),0.0);`}
}

fn deltaOrbit(state:vec4f,n:f32)->vec4f{
  sampleConverged=false;
  leapt=1u;
  let ec=i32(params[8]);
  let c=vec2f(params[9],params[10]);
  var z=state;
  var d=state.xy;
  var e=i32(state.z);
  var m=u32(state.w);
  ${converge ? `if(n==0.0){
    // 初回だけ別の式を使う。参照の先頭は、その式を通した 1 点目になる。
    if(apart || params[21]>0.0){
      var begin=z;
      if(!apart){begin=widened(orbit[0].xy,lowDigits(0u)+d*power(-e));}
      begin=pairSeed(begin,parameterPair,0.0);
      whereabouts=begin.xz;
      if(pOverflowed(begin)){whereabouts=vec2f(1e20);}
      apart=true;
      return begin;
    }
    d=vec2f(${seed(0)},${seed(2)})*d.x+vec2f(${seed(1)},${seed(3)})*d.y+vec2f(${seed(4)},${seed(6)})*sampleOffset.x+vec2f(${seed(5)},${seed(7)})*sampleOffset.y;
    whereabouts=orbit[1].xy+d*power(-e);
    return vec4f(d,f32(e),1.0);
  }` : ''}
  if(!apart){
    let shift=peakExponent(d);
    let still=all(sampleOffset==vec2f(0.0));
    if(shift== -127){
      d=vec2f(0.0);
      e=ec;
    }else{
      // δc より極端に小さい差分は、δc の桁を失わない範囲で止める。
      let next=select(min(e-shift,ec+60),e-shift,still);
      d*=power(next-e);
      e=next;
    }
    ${converge && !lean ? `let pair=table[u32(params[23])+(m>>1u)];
    let rest=select(pair.xy,pair.zw,(m&1u)==1u)+
      deltaResidual(orbit[m].xy,c,d,sampleOffset*power(e-ec),power(min(e,100)),select(power(-e),0.0,e>126),m,0.0)*power(-e);
    if(dot(rest,rest)<=${(converge.tolerance ** 2).toExponential()}){sampleConverged=true;return z;}` : ''}
    // 参照が尽きた点からは、組の精度の座標で続ける。
    var leaves=m>=u32(params[13]);
    var skipped=false;
    ${leaps ? `if(leaping && m>0u && ((m-1u)&${(1 << FIRST_LEVEL) - 1}u)==0u){
      // 参照の点が画面に近づかず、差分も範囲に収まる最も長い区間を選ぶ。
      let size=select(log2(max(abs(d.x),abs(d.y)))+0.5-f32(e),NEVER,shift== -127);
      var length=0u;
      var at=0u;
      var scales=vec4f(0.0);
      var curved=false;
      for(var l=0u;l<u32(params[16]);l++){
        let bits=l+${FIRST_LEVEL}u;
        let k=(m-1u)>>bits;
        let step=1u<<bits;
        if((k<<bits)!=m-1u || m+step>u32(params[13])){break;}
        let base=u32(params[${COLOR_PARAMETERS + SETTINGS}u+l])+${stride}u*k;
        let info=table[base+2u];
        ${cubic ? `let within=info.z>size;
        if(!within){
          let range=table[base+8u];
          if(!(range.z>size && range.w<size)){break;}
        }
        curved=!within;` : 'if(!(info.z>size)){break;}'}
        length=step;
        at=base;
        scales=info;
      }
      if(length>0u){
        let a=table[at];let b=table[at+1u];
        let ka=select(scales.x-f32(e),NEVER,shift== -127);
        let kb=select(scales.y-f32(ec),NEVER,still);
        let top=max(ka,kb);
        var moved=vec2f(dot(a.xy,d),dot(a.zw,d));
        ${cubic ? 'if(curved){moved=cubicMap(a,at+3u,d,sampleOffset,power(-e-i32(scales.w)));}' : ''}
        d=weigh(moved,ka,top)+weigh(vec2f(dot(b.xy,sampleOffset),dot(b.zw,sampleOffset)),kb,top);
        e=select(-i32(top),ec,top<=NEVER);
        leapt=length;
        skipped=true;
      }
    }` : ''}
    if(!leaves && !skipped){
      let here=orbit[m];
      let previous=d;
      let before=e;
      ${program.history ? 'keepDelta(d,f32(e),m);' : ''}
      let at=u32(abs(here.w));
      // 表へ移る点の記録は省いてある。係数しか使わないカーネルでは、係数のない点からも表へ移る。
      if(here.w==${UNRECORDED.toExponential()}${lean ? ' || !(here.w<0.0 && f32(1-e)<table[at+9u].y)' : ''}){
        uncertain=true;
      }else ${lean ? '{' : `if(here.w==0.0 || (here.w<0.0 && f32(1-e)>=table[at+9u].y)){
        ${held ? 'heldShift=power(e-ec);' : ''}
        d=delta(here.xy,c,d,sampleOffset*power(e-ec),power(min(e,100)),select(power(-e),0.0,e>126),m,f32(e));
      }else{`}
        var pair:vec4f;
        ${precise && !lean ? `if(here.w>0.0){pair=preciseDelta(at,d,sampleOffset,e,ec,m);}
        else{pair=expandedDelta(at,d,sampleOffset,e,ec);}` : 'pair=expandedDelta(at,d,sampleOffset,e,ec);'}
        let top=max(pair.y,pair.w);
        if(top<=NEVER){
          d=vec2f(0.0);
          e=ec;
        }else{
          d=vec2f(pair.x*power(i32(max(pair.y-top,-127.0))),pair.z*power(i32(max(pair.w-top,-127.0))));
          e=-i32(top);
        }
      }
      if(uncertain || overflowed(d)){
        // その反復を絶対座標で行えば、標本ごとに正しい枝を選べる。
        uncertain=false;
        d=previous;
        e=before;
        leaves=true;
      }
    }
    if(!leaves){
      m+=leapt;
      let reach=orbit[m].xy;
      whereabouts=reach+d*power(-e);
      ${locked ? 'leaves=dot(whereabouts,whereabouts)<1e-6*dot(reach,reach);' : ''}
      leaves=leaves || peakExponent(d)-e>=${atlas ? ATLAS_EXPONENT : FREE_EXPONENT};
      ${locked ? '' : `if(!leaves){
        // 始点からの距離が参照との差より短くなったら、参照の先頭からの差分に置き換える。
        let gap=i32(orbit[m].z)+e;
        let ended=${converge ? 'false' : 'm>=u32(params[13])'};
        if(gap<3+peakExponent(d) || ended){
          let pair=table[m>>1u];
          let near=select(pair.xy,pair.zw,(m&1u)==1u);
          if(gap<=100){
            let moved=d+near*power(gap);
            if(ended || dot(moved,moved)<dot(d,d) || ${powerVanishes(`i32(params[${HOME_LIMIT}])`, 'peakExponent(d)')}){
              // 参照が尽きた時点で差分がまだ小さいと、始点からの距離に足した桁が残らない。
              if(gap<=8+peakExponent(d)){
                d=moved;
                m=${home}u;
              }
            }
          }
        }
      }`}
      if(!leaves){return vec4f(d,f32(e),f32(m));}
      if(e-peakExponent(d)>${PAIRED_EXPONENT}){blurred=true;}
      apart=true;
      let high=separate(m,d,e);
      return vec4f(high.x,zLow.x,high.y,zLow.y);
    }
    if(e-peakExponent(d)>${PAIRED_EXPONENT}){blurred=true;}
    apart=true;
    let high=separate(m,d,e);
    z=vec4f(high.x,zLow.x,high.y,zLow.y);
  }
  ${atlas ? `var moved:vec4f;
  ${converge ? 'var left=vec2f(1e10);' : ''}
  let leaf=atlasLeaf(z.xz);
  if(leaf!=0u){
    moved=atlasStep(leaf,z);
    ${shifted ? 'moved=vec4f(pAdd(moved.xy,parameterPair.xy),pAdd(moved.zw,parameterPair.zw));' : ''}
    ${converge ? '// 収束しないと確かめてあるマスでは、残差を求めない。\n    if(table[leaf].w<0.0){left=atlasLeft;}' : ''}
  }else{
    moved=pairAdvanceWide(z,parameterPair,n);
    ${converge ? `left=${program.bound ? 'pairBound' : 'pairResidual(z,parameterPair,n).xz'};` : ''}
  }
  ${converge ? `if(dot(left,left)<=${(converge.tolerance ** 2).toExponential()}){sampleConverged=true;return z;}` : ''}` : `${converge ? `let left=pairResidual(z,parameterPair,n).xz;
  if(dot(left,left)<=${(converge.tolerance ** 2).toExponential()}){sampleConverged=true;return z;}` : ''}
  ${program.history ? 'pairKeep(u32(n),z);' : ''}
  var moved:vec4f;
  if(!pairWide){
    moved=pairAdvance(z,parameterPair,n);
    pairWide=pairWide || pOverflowed(moved);
  }
  if(pairWide){moved=pairAdvanceWide(z,parameterPair,n);}`}
  if(pOverflowed(moved)){moved=vec4f(1e20,0.0,0.0,0.0);}
  whereabouts=moved.xz;
  ${locked ? '' : `let away=(moved.xz-orbit[${home}].xy)+(moved.yw-lowDigits(${home}u));
  if(max(abs(away.x),abs(away.y))<${atlas ? 2 ** (ATLAS_EXPONENT - 2) : HOME_REACH}){
    apart=false;
    return vec4f(away,0.0,${home}.0);
  }`}
  return moved;
}
`
}

/** 式を WGSL へ変換した結果の代わりに渡す、差分の一反復。 */
export const deltaIteration = ({ program }) => ({
  seed: program.converge ? 'delta' : undefined,
  paired: true,
  code: (name) => `let ${name} = deltaOrbit(z, n);${program.converge ? ' let converged = sampleConverged;' : ''}`,
})
