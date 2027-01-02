import { prepareCoil } from './coilFinder.mjs'
import { PLAIN_PRECISION } from './coiledOrbit.mjs'
import { borrowDeepGpuScratch } from './customDeepGpuScratch.mjs'
import { adoptKept, CustomDeepZoom, MAX_DELTA_BITS, MAX_ITERATIONS, MAX_REFERENCE_LENGTH, prepareSlowReference } from './customDeepZoom.mjs'
import { boundedIteration, deltaShader } from './customDeltaShader.mjs'
import { boundedInputLimit, kernelProgram, orbitStaysInside } from './customPerturbation.mjs'
import { checkedQuadraticDigits, fixedQuadratic, foldedPrefix, quadraticAxes, quadraticShader } from './customQuadraticGpu.mjs'
import { FixedOrbit } from './deepReference.mjs'
import { toNumber } from './fxp.mjs'
import { basinValues, findBasins } from './gpuBasin.mjs'
import { finishOnWorkers } from './longPixels.mjs'
import { MandelbrotCustom } from './mandelbrotCustom.mjs'
import { canRenderPaired, renderPairedDirect } from './pairedDirectGpu.mjs'
import { staysPaired } from './pairedFloatWgsl.mjs'
import { FAILED, FIRST_TURNS, flowPixels, MAX_TURNS, TURN_TIME } from './pixelFlow.mjs'
import { canRebase, directLosesPixels, fitSharedRebase, isAnalytic, prepareRebase, prepareSharedRebase, RebaseCarry, staysInside } from './rebasedPerturbation.mjs'
import { handoffSteps } from './rebasedCpu.mjs'
import { buildPassage, passageValues } from './slowPassage.mjs'
import { APART_RUN, dispatchPool, dispatchSamples, encodeCount, escapeLog, EXACT_COUNT, FORMULA_LANES, isResumable, isVast, isWide, mapSampler, MAX_DISPATCH_SAMPLES, packing, PARKED_BYTES, POOL_BYTES, rebasedShader, repairCost, startsByTile, stepLimit, STRICT_START, tileBytes, tiledGroups, tiledPixel, tileGroups, TURN_BUDGET, TURN_LIMIT, uploadRebased } from './rebasedPerturbationGpu.mjs'
import {
  CONVERGENCE_WGSL,
  compileIterationToWGSL,
  getCustomFunctionWgslHelpers,
  prepareOrbitIteration,
  wgslIterationStep,
} from './wgslCompiler.mjs'

// 差分が十分成長すると GPU 上で絶対座標に戻せる。ここまでの反復を捨てずに続行する。
function continuation(formula) {
  const { iteration, setup } = prepareOrbitIteration(compileIterationToWGSL(formula))
  return `
${getCustomFunctionWgslHelpers(iteration)}
${iteration.seed ? CONVERGENCE_WGSL : ''}
fn resumeOrbit(start:vec2f,c:vec2f,first:u32,limit:u32,bailout:f32,inv:f32)->vec4f {
  ${setup}
  var z=start;
  for(var j=first;j<limit;j++){
    let n=f32(j);
    ${wgslIterationStep(iteration, 'nextZ')}
    ${iteration.seed ? 'if(converged){return vec4f(f32(j+4u),z,-2.0);}' : ''}
    z=nextZ;
    let q=dot(z,z);
    if(!(q<1e30)){return vec4f(-1);}
    ${iteration.seed ? '' : 'if(q>bailout){return vec4f(f32(j+4u),z,q);}'}
  }
  return vec4f(2,0,0,0);
}`
}
const shader = (program, extended, resume) => `
${resume && program.local ? continuation(resume) : ''}
@group(0) @binding(0) var<storage,read> orbit:array<vec2f>;
var<private> uncertain:bool;
${extended ? `
fn withinBla(d:vec2f,radius:f32,exponent:f32)->bool {
  // 負の半径は安全側に丸めた2の指数。差分を再正規化した後もその時点の指数で比較する。
  let power=radius+exponent;
  if(power < -125.0){return false;}
  return all(abs(d)<=vec2f(exp2(min(power,120.0))));
}` : ''}
fn trace(index:u32, subIndex:u32)->vec4f{
  let samples=u32(params[1]);
  let width=u32(params[2]);
  let sub=vec2f(f32(subIndex%samples),f32(subIndex/samples));
  let xy=vec2f(f32(index%width),f32(index/width)+params[3]);
  let offset=select(vec2f(0), (sub+0.5)/f32(samples)-params[28],params[29]>0.0);
  let pixelDelta=(xy-vec2f(params[4],params[5])+offset)*vec2f(params[6],params[7]);
  var dc=pixelDelta*vec2f(params[24],params[25]);
  var exponent=params[8];
  var scale=exp2(min(exponent,120.0));
  var inv=select(exp2(-exponent),0.0,exponent>120.0);
  let c=vec2f(params[9],params[10]);
  let bailout=params[11];
  let limit=u32(params[12]);
  var n=u32(params[13]);
  var d=pixelDelta*vec2f(params[14],params[15]);
  let initial=orbit[0]+d*inv;
  // 参照が尽きた点、桁落ちや脱出判定が不確かな点は CPU で再計算する。
  let failed=vec4f(-1.0);
  if(dot(initial,initial)>=bailout*0.99999){return failed;}
  ${boundedIteration(program)}
  if(n>0u){
    let vec=vec4f(d,dc);
    dc*=params[30];
    d=vec2f(dot(vec,vec4f(params[16],params[17],params[18],params[19])),
            dot(vec,vec4f(params[20],params[21],params[22],params[23])));
  }
  // 差分が大きくなった後も長く滞留する軌道では、丸め誤差の増幅を避ける。
  var separated=0u;
  for(;n<limit;n++){
    if(n+1u>=arrayLength(&orbit)){
      if(params[27]>0.0){return vec4f(f32(n+4u),d*inv,-1.0);}
      ${resume ? 'return resumeOrbit(orbit[n]+d*inv,c+dc*inv,n,limit,bailout,inv);' : 'return failed;'}
    }
    if(${!program.comparisons} && params[26]==0.0 && n%8u==0u){
      let k=34u+(n/8u)*10u;
      if(k<arrayLength(&params) && params[k]>0.0){
        ${extended ? 'let accepted=withinBla(d,params[k+1u],exponent);' : 'let accepted=max(abs(d.x),abs(d.y))<=params[k+1u];'}
        if(accepted){
          let vec=vec4f(d,dc);
          let next=vec2f(dot(vec,vec4f(params[k+2u],params[k+3u],params[k+4u],params[k+5u])),
                         dot(vec,vec4f(params[k+6u],params[k+7u],params[k+8u],params[k+9u])));
          ${extended ? 'if(all(abs(next)<=vec2f(0x1.fffffep127))){' : ''}
            d=next;
            n+=u32(params[k])-1u;
            continue;
          ${extended ? '}' : ''}
        }
      }
    }
    // 大きな指数を直接 f32 に変換せず、差分が成長した段階で仮数を揃え直す。
    if(${extended} && exponent>100.0 && max(abs(d.x),abs(d.y))>0x1p48){
      exponent-=48.0;
      d*=0x1p-48;
      dc*=0x1p-48;
      scale=exp2(min(exponent,120.0));
      inv=select(exp2(-exponent),0.0,exponent>120.0);
    }
    d=delta(orbit[n],c,d,dc,scale,inv,n,exponent);
    if(uncertain){return failed;}
    let referencePoint=orbit[n+1u];
    let offsetZ=d*inv;
    if(dot(offsetZ,offsetZ)>0.0001){separated++;}
    // z² + 定数項は反復ごとの演算が少ないので、再計算に移るまでの区間を延ばす。
    let outsideModel=params[26]>0.0 && !(max(abs(d.x),abs(d.y))*inv<=params[26]);
    let detached=separated>${program.parameterQuadratic ? 16 : 8}u || outsideModel;
    ${resume ? '' : 'if(detached){return failed;}'}
    let point=referencePoint+offsetZ;
    let q=dot(point,point);
    if(!(q>=1e-6*dot(referencePoint,referencePoint) && q<1e30) || abs(q-bailout)<0.00001*bailout){return failed;}
    if(q>bailout){
      // 終点が軸に近いと差分の丸めで象限が変わる。桁演算で補正できる場合は符号も再評価する。
      ${program.parameterMultiple ? 'if(params[33]>0.0 && min(abs(point.x),abs(point.y)) < 1e-5*sqrt(q)){return failed;}' : ''}
      // 差分の実数値が f32 の範囲を下回っても、参照が軸上なら仮数で象限を決められる。
      let terminal=select(point,sign(d)*1e-30,(referencePoint==vec2f(0.0)) & (point==vec2f(0.0)));
      return vec4f(f32(n+4u),terminal,q);
    }
    ${resume ? 'if(detached){return resumeOrbit(point,c+dc*inv,n+1u,limit,bailout,inv);}' : ''}
  }
  return vec4f(2,0,0,0);
}
`
const HISTORY_TILE_SIZE = 64
// カーネルへ渡す反復の上限。f32 と u32 のどちらでも正確に表せる値にする。
const iterationCap = ({ maxIter }) => Math.fround(Math.min(maxIter, 2 ** 31))

// 標本の結果を画素ごとに集める。確定できない標本があれば、その画素は 0 とする。
const pixelShader = (packed, wide, vast = false, failed = 0) => (packed ? `${escapeLog}
var<private> iterations:u32;
var<private> shades:f32;
var<private> quadrant:u32;
fn pixelStart(){
  iterations=0u;
  shades=0.0;
  quadrant=0u;
}
// 途中の画素の集計を、次の投入へ引き継ぐ。
fn pixelKeep()->vec4u{return vec4u(iterations,bitcast<u32>(shades),quadrant,0u);}
fn pixelRestore(kept:vec4u){
  iterations=kept.x;
  shades=bitcast<f32>(kept.y);
  quadrant=kept.z;
}
fn pixelAdd(thread:u32,sub:u32,hit:vec4f)->bool{
  // 長い軌道の途中で手順の上限に達した標本を含む画素は、ほかの失敗と区別して 1 とする。
  if(hit.x<0.0){results[thread]=select(${failed}u,1u,hit.x==-2.0);return false;}
  var iter=u32(hit.x);
  if(sub==0u && iter>=4u){quadrant=select(2u,1u,(hit.y>=0.0)==(hit.z<=0.0));}
  // 対数で表した反復数には、一反復より細かい補間を付けない。
  if(params[32]>0.0 && iter>=4u && hit.w>1.0${vast ? ` && iter<${EXACT_COUNT}u` : ''}){
    let nu=log2(escapeLog(hit))-1.0;
    // 円のすぐ外の点は nu が整数に丸まる。ceil では補間色と合わず、色が 1 段ずれる。
    iter=u32(max(4.0,f32(iter)-floor(nu)));
    shades+=1.0-fract(nu);
  }
  iterations+=iter;
  return true;
}
fn pixelEnd(thread:u32,count:u32){
  results[thread]=(iterations/count)|(quadrant<<${packing(wide).bits}u)|(u32(${packing(wide).levels}.0*shades/f32(count))<<${packing(wide).bits + 2}u);
}` : `
fn pixelStart(){}
fn pixelAdd(thread:u32,sub:u32,hit:vec4f)->bool{results[thread]=hit;return true;}
fn pixelEnd(thread:u32,count:u32){}`)

// 再基準化のカーネルは、終わったレーンで次の画素を始める。
const pooledPoint = (packed, wide, vast, failed) => `
@group(0) @binding(1) var<storage,read_write> results:array<${packed ? 'u32' : 'vec4f'}>;
@group(0) @binding(2) var<storage,read> params:array<f32>;
${pixelShader(packed, wide, vast, failed)}`

const entryPoint = (packed, buffered, parallelSamples = false, tiledHistory = false, wide = false) => `
@group(0) @binding(1) var<storage,read_write> results:array<${packed ? 'u32' : 'vec4f'}>;
@group(0) @binding(2) var<storage,read> params:array<f32>;
@group(0) @binding(3) var<storage,read> retry:array<u32>;
${pixelShader(packed, wide)}
${parallelSamples ? 'var<workgroup> subgroupHits:array<vec4f,64>;' : ''}
fn pixel(thread:u32, firstLane:u32){
  let count=u32(params[1])*u32(params[1]);
  ${
    packed
      ? `
  var index=thread;
  if(params[31]>0.0){index=retry[thread];}
  pixelStart();
  for(var sub=0u;sub<count;sub++){
    if(!pixelAdd(thread,sub,${parallelSamples ? 'subgroupHits[firstLane+sub]' : 'trace(index,sub)'})){return;}
  }
  pixelEnd(thread,count);`
      : `
  results[thread]=trace(thread/count,thread%count);`
  }
}
${buffered || parallelSamples ? '' : tiledPixel}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u, @builtin(local_invocation_index) laneIndex:u32){
  ${parallelSamples ? `
  // 未確定画素が少ない固定小数点補正では、2×2 の標本を別々のレーンで計算する。
  // バリアには無効な端のレーンも到達させ、合成は従来と同じ標本順序で行う。
  let thread=id.x/4u;
  let sub=id.x&3u;
  if(thread<u32(params[0])){
    var index=thread;
    if(params[31]>0.0){index=retry[thread];}
    subgroupHits[laneIndex]=trace(index,sub);
  }
  workgroupBarrier();
  if(sub!=0u || thread>=u32(params[0])){return;}
  pixel(thread,laneIndex);` : `
  ${
    buffered
      ? `
    if(id.x>=u32(params[0])){return;}
    lanes=arrayLength(&dynamicPast)/u32(params[12]);
    lane=id.x;
    if(lane>=lanes){return;}
    ${tiledHistory ? `
    // 末尾のグループが短くても、履歴ストレージの割り当てを越えない。
    let block=lane&~${HISTORY_TILE_SIZE - 1}u;
    historyBase=block*u32(params[12])+(lane&${HISTORY_TILE_SIZE - 1}u);
    historyPitch=min(${HISTORY_TILE_SIZE}u,lanes-block);` : ''}
    for(var index=lane;index<u32(params[0]);index+=lanes){
      uncertain=false;
      pixel(index,0u);
    }`
      : `let tiled=params[31]==0.0${packed ? '' : ' && params[1]==1.0'};
  let thread=select(id.x,tiledPixel(id.x,u32(params[2])),tiled);
  if(thread>=u32(params[0])){return;}
  pixel(thread,0u);`
  }`}
}`

const pipelines = new WeakMap()
// pipelineFor の handoff に渡す値。決められなかった画素に、まだ始めていない画素と区別できる印を付ける。
const FLOWING = 'flowing'
// 覚えた写像の表を広げる回数の上限と、広げる手間に見合う画素数、軌道を追う画素数。画素が減らなくなったら打ち切る。
const GROWTHS = 3, GROWTH_LEAST = 4096, GROWTH_WORTH = 0.7
// 段 1・段 2 と Worker を同時に動かし始める。flowed は、二つの段で決められなかった画素の並び。queue を閉じると、finishing が結果を返す。
// 描画の関数の中でこの処理を書くと、長い反復を使わない描画でも読み戻しのループが遅くなる。
function startFlow({ task, stopped, borrowWorker, onProgress, points, ...rest }, target) {
  const total = rest.w * rest.h, flow = { abandoned: false }, halted = () => flow.abandoned || stopped()
  let decided = 0, finished = 0
  const report = () => onProgress?.('pixels', decided + finished, total)
  flow.onDecided = (n) => {
    decided += n
    report()
  }
  flow.finishing = finishOnWorkers(task, total, target, halted, borrowWorker, (done) => {
    finished = done
    report()
  }, points, (queue) => {
    flow.queue = queue
  })
  flow.flowed = Promise.race([flowPixels({ ...rest, stopped: halted, onDecided: flow.onDecided, onOpen: flow.queue.push }, target), flow.finishing])
  // 中断した後に届く失敗は、描画の失敗として扱わない。
  flow.finishing.catch(() => {})
  return flow
}
// 途中の状態を残せるカーネルに一度に渡す標本の上限。結果の置き場所の大きさだけで決まる。
const MAX_RESUMABLE_SAMPLES = 2 ** 22
// 丸めの積もり方と、脱出も収束もしない画素を調べる反復数。収束式は一反復ごとの手間が大きいので、上限が長い場合だけ調べる。
const isStrict = (task, program) => task.maxIter > (program.converge ? MAX_ITERATIONS : STRICT_START)

// 画素の開始点を区画ごとに求めるカーネル。それを使う描画のカーネルから引く。
const nodePipelines = new WeakMap()

async function pipelineFor(device, deep, packed, resume, fixed, tiledHistory = false, rebased = null, exact = false, handoff = false) {
  const { program, historySize, task } = deep
  const extended = task.requiredPrecision > 200
  let cache = pipelines.get(device)
  if (!cache) {
    cache = new Map()
    pipelines.set(device, cache)
  }
  const parallelSamples = !!fixed && fixed.multiple !== 1 && packed && task.supersampling === 2
  const fixedPooled = !!fixed && packed && !parallelSamples
  const bounded = !!rebased && staysPaired(kernelProgram(program), task)
  // 画像まで GPU で作る描画は、区画ごとに進めた点から始める。
  const tiled = !!rebased && !!task.encodeFrame && packed && !exact && !handoff && startsByTile(program, task, rebased)
  const key = JSON.stringify(
    rebased ? [tiled, task.iterationFunction, program.terms, 'rebased', packed, !!rebased.bases.length, rebased.cubic, rebased.distant, !!rebased.atlas, !!rebased.sealed, rebased.shifted, rebased.lean, rebased.precise, !!rebased.valued, !!rebased.late, exact, exact && !!rebased.passage, exact && !!rebased.basin, rebased.slots, rebased.degree, rebased.leap, rebased.rimWidth > 0, rebased.thrown, !!rebased.loop, !!rebased.gap, rebased.coil?.degree ?? -1, isWide(task), isVast(task), isStrict(task, program), bounded, handoff] : fixed
      ? [fixed, packed, parallelSamples, isWide(task)]
      : [program.local && !resume ? null : task.iterationFunction, packed, extended, historySize, !!resume, tiledHistory, isWide(task)],
  )
  const cached = cache.get(key)
  if (cached) {
    cache.delete(key)
    cache.set(key, cached)
    return cached
  }
  const rebasedCode = (parts) => rebasedShader(program, { hasTable: rebased.bases.length > 0 && !rebased.late, cubic: rebased.cubic, distant: rebased.distant, atlas: !!rebased.atlas, sealed: !!rebased.sealed, shifted: rebased.shifted, lean: rebased.lean, precise: rebased.precise, valued: !!rebased.valued, late: rebased.late, exact, passage: exact && !!rebased.passage, basin: exact && !!rebased.basin, slots: rebased.slots, prefix: rebased.degree, leap: rebased.leap, rim: rebased.rimWidth > 0, thrown: rebased.thrown, loop: !!rebased.loop, gap: !!rebased.gap, coil: !!rebased.coil, turn: rebased.coil?.degree, vast: isVast(task), lengthy: isWide(task), strict: isStrict(task, program), packed, handoff, bounded, ...parts })
  const compile = (code) => device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } })
  const [pipeline, nodes] = await Promise.all([
    compile((rebased ? rebasedCode({ tiled }) : fixed
      ? quadraticShader(fixed, false, fixedPooled)
      : deltaShader(program, historySize, extended, !!resume, tiledHistory) + shader(program, extended, resume)) +
      (rebased || fixedPooled ? pooledPoint(packed, isWide(task), isVast(task), handoff === FLOWING ? FAILED : 0) : entryPoint(packed, deep.bufferedHistory, parallelSamples, tiledHistory, isWide(task)))),
    // 点を進めるカーネルはコンパイルが長いので、表の有無と、桁落ちを補う点の有無では分けない。
    tiled && compile(`${rebasedCode({ nodes: true, hasTable: !rebased.late, precise: true })}\n@group(0) @binding(2) var<storage,read> params:array<f32>;`),
  ])
  if (nodes) nodePipelines.set(pipeline, nodes)
  if (cache.size >= 6 && !cache.has(key)) cache.delete(cache.keys().next().value)
  cache.set(key, pipeline)
  return pipeline
}

// 続くフレームは、倍率が進むにつれて表の形の違うカーネルを順に使う。解析の間に作り、切り替わるたびに全部の Worker が待つのを避ける。
// 一つのカーネルは一つの Worker だけが作り、ほかの Worker はブラウザーに残った結果を使う。
const TABLE_SHAPES = [{ bases: [], cubic: false, precise: false }, { cubic: false, precise: false }, { cubic: true, precise: false }, { cubic: true, precise: true }]
function compileAhead(device, { program, historySize, task }, rebased) {
  if (rebased.atlas || rebased.lean || !rebased.bases.length || !globalThis.navigator?.locks) return
  // フレームの反復の上限は、解析で使う最後の上限より小さい。
  const deep = { program, historySize, task: { ...task, ...task.framesFollow, maxIter: Math.min(task.maxIter, STRICT_START), encodeFrame: true } }
  TABLE_SHAPES.forEach((shape, k) => {
    navigator.locks.request(`fractal-compile:${k}:${task.iterationFunction}`, { ifAvailable: true }, (lock) => {
      if (!lock) return null
      // 使われないかもしれないカーネルの失敗は、描画の失敗として扱わない。
      device.pushErrorScope('validation')
      const compiling = pipelineFor(device, deep, true, null, null, false, { ...rebased, ...shape })
      device.popErrorScope().catch(() => {})
      return compiling
    }).catch(() => {})
  })
}

// アニメーションの連続するフレームは中心が同じなので、参照軌道と区間の表を一度だけ作って使い回す。
// 群が替わっても、値の変わらない計算は carried に残して持ち越す。
let sharedGroup = null, carried = null
function sharedRebase(task, stopped) {
  const { group } = task
  if (sharedGroup?.id !== group.id) {
    // 倍率の近いフレームが一枚だけなら、共有する表は作らない。
    const built = group.single ? null : buildShared(task, stopped)
    if (stopped()) return null
    sharedGroup = { id: group.id, ...built }
  }
  if (sharedGroup.data) return sharedGroup
  // 表を共有できない画角でも、別の Worker が計算した参照は使える。
  const reference = group.path?.obtain ? pathReference(task, stopped) : null
  return reference && { data: null, reference }
}

// 中心が動かない間は、最も深いフレームで求めた一本の参照軌道をすべての群で使う。
// 小さい相似形の核へ寄せて閉じた軌道が見つかれば、浅いフレームの表もその一周期の長さで済む。
let sharedPath = null
function deepestReference(task, stopped) {
  const deep = new CustomDeepZoom(task, stopped, true, undefined, true)
  return stopped() || deep.insideReference || deep.mask ? null : deep.references[0]
}
// obtain があれば、参照はどれか一つの Worker だけが計算する。
async function preparePath(task, stopped) {
  const { path } = task.group
  if (!path?.obtain || sharedPath?.id === path.id) return
  const reference = await path.obtain(async (view, kept) => {
    const target = { ...task, ...view, group: null, trapSpec: null, periodRotation: null }, known = kept && adoptKept(target, kept, stopped)
    if (known) return known
    const ready = await prepareSlowReference(target, stopped)
    return ready && deepestReference(ready, stopped)
  })
  if (!stopped()) sharedPath = { id: path.id, reference }
}
function pathReference(task, stopped) {
  const { path, precision, maxIter } = task.group
  if (sharedPath?.id !== path.id || sharedPath.reference === undefined) {
    if (!path.deepest || path.maxIter > MAX_ITERATIONS) return null
    const reference = deepestReference({ ...task, ...path.deepest, maxIter: path.maxIter, precision }, stopped)
    if (stopped()) return null
    sharedPath = { id: path.id, reference }
  }
  const { reference } = sharedPath, orbit = reference?.orbit
  if (!orbit || orbit.length <= maxIter + 1) return reference
  // 反復の上限までの点だけを使う。その先の脱出や周期は、この群の画素には現れない。上限が同じ間は、次の群でも同じ点を使う。
  if (sharedPath.start?.orbit.length === maxIter + 1) return sharedPath.start
  const { fixed, fixedC, tests, testParts } = orbit
  const kept = fixed instanceof FixedOrbit ? fixed.copy(maxIter + 1) : fixed.slice(0, maxIter + 1)
  const start = Object.assign(orbit.slice(0, maxIter + 1), { fixed: kept, fixedC, tests, testParts })
  return (sharedPath.start = { ...reference, orbit: start, result: [2, 0, 0, 0] })
}
/** 軌道で色分けするフレームも、別の Worker が計算した参照で描けるようにする。使えなければ、そのままの設定を返す。 */
export async function usePathReference(task, stopped) {
  const { group } = task
  if (!group?.path?.obtain) return task
  await preparePath(task, stopped)
  const sharedReference = stopped() ? null : pathReference(task, stopped)
  return sharedReference ? { ...task, precision: group.precision, sharedReference } : task
}
// 閉じた軌道を、反復の上限まで繰り返した並びに直す。
const unrolled = (orbit, maxIter) => Array.from({ length: maxIter + 1 }, (_, n) => orbit[n % orbit.period])

function buildShared(task, stopped) {
  const { deepest, widest, maxIter, precision } = task.group
  if (maxIter > MAX_ITERATIONS) return null
  const sharedReference = task.group.path ? pathReference(task, stopped) : null
  if (stopped()) return null
  const deep = new CustomDeepZoom({ ...task, ...deepest, maxIter, precision, sharedReference }, stopped, true, undefined, true)
  const reference = deep.references[0]
  if (stopped() || !reference || !deep.rebasable || deep.mask || deep.insideReference || deep.program.converge) return null
  // 全画素が内側の画角と、固定小数点の方が速い画角は、フレームごとの判定に任せる。閉じた参照は一周期しか持たないので、広げて調べる。
  if (parameters(deep, reference)[13] === maxIter || fixedQuadratic(deep)?.digits === 9 ||
    (reference.orbit.period && orbitStaysInside(deep, { ...reference, orbit: unrolled(reference.orbit, maxIter) }))) return null
  const wide = new CustomDeepZoom({ ...task, ...widest, maxIter, precision, sharedReference: reference }, stopped, true, undefined, true)
  carried ??= new RebaseCarry()
  const data = prepareSharedRebase(wide, wide.references[0], deep, carried)
  // 途中で止まった計算は、続きに使えない。
  if (!data || stopped()) carried = null
  return data && { data, reference }
}

// GPU の結果を画素ごとの配列へ分け、決まらなかった画素の番号を missing に並べて、その数を返す。
// 非同期の長い関数の中に置くと最適化されにくいので、独立した関数にする。
function unpack(result, request, missing, offset, { values, signs, smooth, bits, levels }) {
  const mask = (1 << bits) - 1, shift = bits + 2, scale = 255 / levels
  let count = 0
  for (let i = 0; i < result.length; i++) {
    const value = result[i] | 0, pixel = request ? request[i] : i
    if (!value) {
      missing[count++] = pixel
      continue
    }
    const dest = offset + pixel
    values[dest] = value & mask
    signs[dest] = (value >>> bits) & 3
    if (smooth) smooth[dest] = (value >>> shift) * scale
  }
  return count
}

export async function renderCustomDeepGpu(device, task, stopped, onProgress, borrowWorker) {
  // 参照の先頭へ戻れない式は、組の精度に収まる倍率なら参照なしで直接描く。
  const paired = !task.readEscapeZ && canRenderPaired(task)
  const direct = paired && !canRebase(paired, task.iterationFunction)
  if (direct && !directLosesPixels(task, paired)) return renderPairedDirect(device, task, paired, stopped, onProgress)
  if (task.group && !direct) await preparePath(task, stopped)
  if (stopped()) return null
  const shared = task.group && !direct ? sharedRebase(task, stopped) : null
  if (stopped()) return null
  if (shared) task = { ...task, precision: task.group.precision, sharedReference: shared.reference }
  else {
    if (!task.group) task = await prepareCoil({ coiled: true, ...task }, stopped)
    task = task && await prepareSlowReference(task, stopped)
    if (!task) return null
  }
  const deep = new CustomDeepZoom(task, stopped, true, undefined, true)
  const reference = deep.insideReference ?? deep.references[0]
  if (stopped()) return null
  if (!reference || task.requiredPrecision > MAX_DELTA_BITS) {
    if (!task.finalOnly) return { customCpuFallback: true }
    throw new Error('Custom deep zoom requires CPU precision')
  }
  const { w, h } = task
  // 画面のどの点も参照の近くに留まり、最後まで脱出しない画角では、終点の座標を求める場合を除き、画素ごとの計算が要らない。
  if (!task.convergenceSupersampling && (deep.staysOnCycle() || (!task.readEscapeZ && staysInside(deep, shared?.data)))) {
    const { values, smooth, signs } = new MandelbrotCustom().insideTile(task)
    return { values, smooth, signs, zreal: null, zimag: null, uniform: true }
  }
  const samples = task.supersampling || 1
  const packed = deep.bailout !== Infinity && !task.convergenceSupersampling && !task.readEscapeZ
  const stride = packed ? 1 : samples * samples
  const rowSize = w * stride
  // 長い履歴の GPU メモリはスレッド間で分割し、標本間で再利用する。分割描画の間で中断できるようにする。
  const historyBytes = task.maxIter * (task.requiredPrecision > 200 ? 16 : 8)
  const available = deep.bufferedHistory
    ? Math.floor(
        Math.min(64 * 1024 ** 2, device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize) / historyBytes,
      )
    : Infinity
  if (!available) throw new RangeError('Orbit history exceeds GPU buffer limit')
  const bytes = packed ? 4 : 16
  const info = device.adapterInfo
  const hardware = !info?.isFallbackAdapter && !/swiftshader/i.test(info?.architecture ?? '')
  // 大画面の実 GPU では近接する複数の反復も同じレーン群に集める。小画面や
  // ソフトウェア GPU は従来の反復優先の配置を使う。
  const tiledHistory = deep.bufferedHistory && hardware && w * h >= 32768 && available >= 1024
  const selectPipeline = (resume) => pipelineFor(device, deep, packed, resume, null, tiledHistory)
  const fixed = fixedQuadratic(deep, hardware && packed && samples === 2)
  const compactFixed = fixed?.digits === 9
  // 折り返し帯で通常の摂動が多数失敗し、長い桁演算に切り替わる場合だけ使う。
  // 必要精度に応じた桁数で先に GPU 判定し、不確かな画素は元の桁数で再計算する。
  const checkedDigits = checkedQuadraticDigits(task.requiredPrecision)
  const checkedCandidate =
    packed && samples === 1 && fixed?.variant === 'fold_imag_conjugate' &&
    task.fractalType === 'custom' && !deep.mask && !deep.initial.some(Boolean) &&
    deep.bailout >= 4 && checkedDigits && fixed.digits > checkedDigits && task.maxIter >= 128
      ? { ...fixed, digits: checkedDigits, checked: true }
      : null
  let prefix
  function checkedFormat() {
    if (!checkedCandidate) return null
    // 二次近似から再開できる場合だけ一桁減らし、残余と桁の丸めを合わせて追跡する。
    const short = { ...checkedCandidate, digits: checkedDigits - 1 }
    if (prefix === undefined) prefix = foldedPrefix(deep, reference, fixed, short)
    if (prefix) return { ...short, prefix: true }
    return task.requiredPrecision <= 95 ? checkedCandidate : null
  }
  const primaryParameters = parameters(deep, reference)
  deep.mapped = true
  // 全画素が同じ区間に収まる場合を除き、参照の先頭へ戻せる式は一本の軌道で最後まで進める。
  const prepared = deep.rebasable && !deep.insideReference && primaryParameters[13] !== iterationCap(task)
    ? shared?.data ? fitSharedRebase(shared.data, deep, reference) : prepareRebase(deep, reference)
    : null
  // 折り返しのある二次式の浅い画角は、わずかな丸めでも多くの画素の値が変わる。参照から大きく離れるまで差分のまま進め、桁を保つ。
  // この条件では区間の表で飛ばせる反復が少なく、表を引く手間の方が大きいので使わない。
  const rebased = prepared && { ...prepared, late: compactFixed && task.maxIter <= MAX_ITERATIONS && /fold|ship/.test(fixed.variant) }
  if (stopped()) return null
  // 長い反復は一本の参照で進める場合だけ現実的な時間で終わる。画素ごとの補正が前提の経路には進まない。
  const long = task.maxIter > MAX_ITERATIONS && !deep.insideReference && primaryParameters[13] !== iterationCap(task)
  const cut = long && !deep.program.converge && reference.result[0] === 2 && !reference.orbit.period && !reference.orbit.junction && reference.orbit.length <= task.maxIter
  if (long && (cut || !rebased)) {
    if (!task.finalOnly) return { customCpuFallback: true }
    throw new Error('Custom deep zoom requires a shorter orbit')
  }
  if (direct && !rebased?.prefix) return renderPairedDirect(device, task, paired, stopped, onProgress)
  // 収束式の演算列は共通カーネルだけで使う。前計算できない画角は局所モデルで描く。
  if (deep.program?.converge && !rebased) return renderCustomDeepGpu(device, { ...task, localOnly: true }, stopped, onProgress, borrowWorker)
  // 途中の状態を残せるカーネルは投入の長さを別に決められるので、画面を分けない。
  const resumable = !!rebased && isResumable(task, deep.program, isStrict(task, deep.program), packed)
  // 残った長い軌道は、幅のある GPU より一本ずつが速い CPU に向く。
  const handoff = long && resumable ? handoffSteps(task) : null
  const unfinished = []
  // 反復の上限まで一反復ずつ進めても手順が足りる長さなら、上限に着くまで GPU で進める。
  const steps = handoff && Math.max(stepLimit(kernelProgram(deep.program), !!rebased.gap), task.maxIter <= MAX_REFERENCE_LENGTH ? 2 * task.maxIter : 0)
  const allowed = handoff && Math.min(handoff, steps)
  const longest = resumable ? Infinity : deep.rebasable ? Math.max(rowSize, dispatchSamples(deep) * stride / samples ** 2) : Infinity
  const rows = Math.min(
    h,
    Math.floor(
      Math.min(resumable ? MAX_RESUMABLE_SAMPLES : deep.rebasable ? MAX_DISPATCH_SAMPLES : 524288, 64 * device.limits.maxComputeWorkgroupsPerDimension, rebased ? Infinity : Math.max(rowSize, available * 16), longest) /
        rowSize,
    ),
  )
  if (!rows) throw new Error('Too many samples in a row')
  const continueFirst = deep.program.local || deep.bufferedHistory || (!packed && !fixed)
  const selectPrimary = () => selectPipeline(deep.allowResume && continueFirst ? task.iterationFunction : null)
  const flowing = !!handoff && handoff < Infinity
  // 二つの段を使う画角では、どちらのカーネルも必ず要るので、並行して作る。
  let fineRebased = flowing && rebased ? addPassage(deep, reference, rebased, w * h * samples ** 2, (k) => Math.floor(((k + 0.5) * GOLDEN) % 1 * w * h), stopped) : null
  const finePipeline = fineRebased && pipelineFor(device, deep, packed, null, null, false, fineRebased, true, FLOWING)
  // 1 本目の途中で描画をやめると、2 本目の失敗を受け取る処理がない。
  finePipeline?.catch(() => {})
  // 覚えた写像だけで進めるカーネル。表を外れた画素は、表を広げてやり直し、残りだけを式から計算する。
  // 一つの組の中で一画素でも式を計算すると、ほかの画素が待つので、初めは混ぜない。
  const sealed = rebased?.atlas && !handoff ? { ...rebased, sealed: true } : null
  let growths = sealed && !rebased.settled() ? GROWTHS : 0
  // 収束式の遠方のマスは、GPU でまとめて作る。
  const sampler = growths > 0 && deep.program.converge ? mapSampler(device, deep, reference) : null
  // 残りを描くカーネルも、ほぼ必ず要るので並行して作る。
  const mixedPipeline = sealed && pipelineFor(device, deep, packed, null, null, false, rebased, true, false)
  mixedPipeline?.catch(() => {})
  const rebasePipeline = rebased && await pipelineFor(device, deep, packed, null, null, false, sealed ?? rebased, false, flowing ? FLOWING : !!handoff)
  // この画像のカーネルのコンパイルを遅らせないように、できてから始める。
  if (rebased && task.framesFollow) compileAhead(device, deep, rebased)
  let primary = rebased ? null : await selectPrimary()
  let pipeline = rebasePipeline ?? primary, mixed = null
  const renderer = new MandelbrotCustom({ shouldStop: stopped })
  // 不連続な枝を選んだ後の差分には画素の間隔が残らないので、分岐を含む式は固定小数点で補う。
  const jumps = deep.program?.ops?.some(({ kind }) => kind === 'choose' || kind === 'fract' || kind === 'angle')
  const repair = (x, y) => {
    const result = jumps ? deep.direct(x, y) : deep.sample(x, y)
    return isVast(task) && result[0] > EXACT_COUNT ? [encodeCount(result[0]), ...result.slice(1)] : result
  }
  renderer.iterate = repair
  const { bits, levels } = packing(isWide(task))
  const values = new Int32Array(w * h),
    signs = new Int8Array(w * h)
  const smooth = task.smooth ? new Uint8ClampedArray(w * h) : null
  const zreal = packed ? null : new Float32Array(w * h)
  const zimag = packed ? null : new Float32Array(w * h)
  const rgba = task.convergenceSupersampling ? new Uint8ClampedArray(4 * w * h) : null
  const input = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  const { allocate, finish } = borrowDeepGpuScratch(device)
  let completed = false, flow = null
  try {
    const capacity = rows * rowSize
    const output = allocate(capacity * bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | (handoff ? GPUBufferUsage.COPY_DST : 0))
    const read = allocate(output.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    const retry = allocate(packed || rebased ? capacity * 4 : 4, input)
    const lanes = Math.min(capacity, available)
    const history = deep.bufferedHistory ? allocate(historyBytes * lanes, GPUBufferUsage.STORAGE) : null
    let refs, settings, pool, parked, turns = FIRST_TURNS
    function upload(ref, axes, seed) {
      const params = withBlocks(deep, ref, ref === reference && !seed ? primaryParameters : parameters(deep, ref))
      if (seed) {
        params[13] = seed.first
        params[26] = seed.error
      }
      params[33] = Number(!!fixed && fixed.multiple !== 1)
      const orbit = axes ?? new Float32Array(ref.orbit.length * 2)
      if (!axes) for (let i = 0; i < ref.orbit.length; i++) orbit.set(ref.orbit[i], 2 * i)
      if (!refs || refs.size < orbit.byteLength) refs = allocate(orbit.byteLength, input)
      if (!settings || settings.size < params.byteLength) settings = allocate(params.byteLength, input)
      device.queue.writeBuffer(refs, 0, orbit)
      device.queue.writeBuffer(settings, 0, params)
      const entries = [
        { binding: 0, resource: { buffer: refs, size: orbit.byteLength } },
        { binding: 1, resource: { buffer: output } },
        { binding: 2, resource: { buffer: settings, size: params.byteLength } },
      ]
      if (packed) entries.push({ binding: 3, resource: { buffer: retry } })
      if (history) entries.push({ binding: 4, resource: { buffer: history } })
      if (axes && isPooled()) {
        pool ??= allocate(POOL_BYTES, input | GPUBufferUsage.COPY_SRC)
        entries.push({ binding: 7, resource: { buffer: pool } })
      }
      return device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries })
    }
    // 固定小数点の二次式は、2×2 の標本を並列に計算する場合を除き、空いたレーンが次の画素を引き受ける。
    const isPooled = () => !!fixed && packed && !(fixed.multiple !== 1 && samples === 2)
    let tiles = null
    function bindRebased(ref, data, own) {
      const upload = uploadRebased(device, allocate, deep, ref, data)
      if (own) own.settings = upload.settings
      else settings = upload.settings
      const entries = [...upload.entries, { binding: 1, resource: { buffer: own?.output ?? output } }]
      entries.push({ binding: 3, resource: { buffer: own?.retry ?? retry } })
      pool ??= allocate(POOL_BYTES, input | GPUBufferUsage.COPY_SRC)
      entries.push({ binding: 7, resource: { buffer: own?.pool ?? pool } })
      const kernel = own?.pipeline ?? pipeline, nodes = nodePipelines.get(kernel)
      if (nodes) {
        const shared = { binding: 9, resource: { buffer: allocate(tileBytes(w, h), GPUBufferUsage.STORAGE) } }
        entries.push(shared)
        tiles = { pipeline: nodes, group: device.createBindGroup({ layout: nodes.getBindGroupLayout(0), entries: [...upload.entries, shared] }) }
      }
      if (resumable) {
        parked ??= allocate(PARKED_BYTES, GPUBufferUsage.STORAGE)
        entries.push({ binding: 8, resource: { buffer: own?.parked ?? parked } })
      }
      return device.createBindGroup({ layout: kernel.getBindGroupLayout(0), entries })
    }
    async function bindLater(compiling, own, ref, data) {
      own.pipeline = await compiling
      return { ...own, group: bindRebased(ref, data, own), settings: own.settings }
    }
    const rebaseGroup = rebased && bindRebased(reference, rebased)
    const rebaseSettings = settings
    let rebasing = rebased ? 1 : 0
    let group = rebaseGroup ?? upload(reference)
    let activeFixed = null
    async function switchToFixed(format = fixed) {
      pipeline = await pipelineFor(device, deep, packed, null, format)
      if (stopped()) return
      const seed = format.prefix ? prefix : null
      group = upload(reference, quadraticAxes(deep, format, seed), seed)
      activeFixed = format
    }
    // 計算の命令を積んだところで返す。
    async function start(y, count, indices) {
      device.queue.writeBuffer(settings, 0, new Float32Array([count, samples, w, y]))
      if (indices) {
        device.queue.writeBuffer(retry, 0, indices)
        device.queue.writeBuffer(settings, 31 * 4, new Float32Array([1]))
      }
      let encoder = device.createCommandEncoder()
      // 区画の点は、画面全体の分を最初の投入でまとめて進める。
      if (tiles && !y && !indices) {
        const pass = encoder.beginComputePass()
        pass.setPipeline(tiles.pipeline)
        pass.setBindGroup(0, tiles.group)
        pass.dispatchWorkgroups(tileGroups(w, h))
        pass.end()
      }
      if (rebasing && resumable) {
        device.queue.submit([encoder.finish()])
        await advance(count)
        encoder = device.createCommandEncoder()
      }
      if (stopped()) return null
      if (!(rebasing && resumable)) dispatch(encoder, count, indices)
      return encoder
    }
    async function compute(y, count, indices) {
      const encoder = await start(y, count, indices)
      return encoder && readBack(encoder, output, 0, count)
    }
    async function readBack(encoder, source, offset, count) {
      encoder.copyBufferToBuffer(source, offset * bytes, read, 0, count * bytes)
      device.queue.submit([encoder.finish()])
      await read.mapAsync(GPUMapMode.READ, 0, count * bytes)
      const data = read.getMappedRange(0, count * bytes)
      return packed ? new Uint32Array(data) : new Float32Array(data)
    }
    // 全レーンが同じ回数で中断する投入を繰り返し、すべての画素を終える。長い軌道の画素だけが残って他のレーンが空くことも、
    // GPU を長く占有することもない。結果を待つ間に GPU が止まらないよう、次の投入を先に積んでおく。
    async function advance(count) {
      const reports = Array.from({ length: 2 }, () => allocate(POOL_BYTES, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)), sent = []
      // 残りの画素の数は一つ前の投入までしか分からない。多めのレーンを動かしても結果は変わらない。
      let left = count, last = performance.now()
      if (handoff) device.queue.writeBuffer(settings, TURN_LIMIT * 4, new Float32Array([allowed / APART_RUN]))
      const submit = (k) => {
        const report = reports[k & 1], used = turns
        device.queue.writeBuffer(settings, TURN_BUDGET * 4, new Float32Array([used]))
        const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass()
        pass.setPipeline(pipeline)
        pass.setBindGroup(0, group)
        dispatchPool(device, pass, pool, left, k)
        pass.end()
        encoder.copyBufferToBuffer(pool, 0, report, 0, POOL_BYTES)
        device.queue.submit([encoder.finish()])
        const arrived = report.mapAsync(GPUMapMode.READ).then(() => {
          const [started, ...parked] = new Uint32Array(report.getMappedRange())
          report.unmap()
          return { fresh: Math.max(0, count - started), parked: parked[~k & 1], used }
        })
        // 途中でやめたときに残る待ちは、バッファの破棄で失敗する。
        arrived.catch(() => {})
        sent.push(arrived)
      }
      for (let k = 0; ; k++) {
        submit(k)
        if (!k) continue
        const { fresh, parked, used } = await sent.shift()
        const now = performance.now(), ratio = TURN_TIME / Math.max(1, now - last)
        last = now
        if (stopped()) return
        if (!(fresh + parked)) {
          await sent.shift()
          return
        }
        left = fresh ? Infinity : parked
        // 一回の投入がおよそ決まった時間で終わるように、回数を合わせる。
        turns = Math.round(Math.min(MAX_TURNS, Math.max(FIRST_TURNS / 16, used * Math.min(4, Math.max(0.25, ratio)))))
      }
    }
    function dispatch(encoder, count, indices) {
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      const parallel = activeFixed && fixed.multiple !== 1 && packed && samples === 2 ? 4 : 1
      const tiled = !indices && parallel === 1 && !deep.bufferedHistory && (packed || samples === 1)
      if (rebasing || (activeFixed && isPooled())) dispatchPool(device, pass, pool, count, 0, pipeline === mixed ? FORMULA_LANES : undefined)
      else pass.dispatchWorkgroups(tiled ? tiledGroups(w, count) : Math.ceil(Math.min(count, lanes) * parallel / 64))
      pass.end()
    }
    const scratch = new Float32Array(1)
    // 浅い画角では、段 1 と段 2 と Worker へ画素を切れ目なく流す。二つの段のどちらでも決められなかった画素だけが戻るので、
    // 別の参照へ移して続ける。
    if (flowing) {
      const own = { output: allocate(output.size, output.usage), retry: allocate(retry.size, input), pool: allocate(POOL_BYTES, input | GPUBufferUsage.COPY_SRC), parked: allocate(PARKED_BYTES, GPUBufferUsage.STORAGE) }
      const fine = bindLater(finePipeline, own, reference, fineRebased)
      flow = startFlow({
        device, allocate, task, w, h, rows, samples, size: capacity, limit: allowed, stopped, borrowWorker, onProgress, points: reference.orbit.length,
        coarse: { pipeline, group, settings, output, retry, pool }, fine,
      }, { values, smooth, signs, bits, levels })
      flow.failed = await flow.flowed
      if (stopped()) return null
    }
    // 表を外れた画素の軌道が通るマスを加える。list は画素か標本の番号。
    async function growAtlas(list, y, unit) {
      const table = await rebased.atlas(list, (i) => [Math.floor(i / unit) % w, y + Math.floor(Math.floor(i / unit) / w)], sampler)
      if (table) {
        rebased.table = prepared.table = table
        group = bindRebased(reference, rebased)
      }
      return !!table
    }
    // 標本ごとに結果を分ける描画で、表を外れた標本だけを描き直す。
    async function completeSamples(y, count, first) {
      const result = first.slice()
      read.unmap()
      let list = Uint32Array.from({ length: count }, (_, i) => i).filter((i) => result[4 * i] < 0)
      for (let stage = growths ? 0 : 1; list.length && stage < 2; ) {
        const before = list.length
        if (stage || list.length <= GROWTH_LEAST || !growths || !(await growAtlas(list, y, samples * samples))) {
          if (stopped()) return null
          stage = 2
          pipeline = mixed = await mixedPipeline
          if (stopped()) return null
          group = bindRebased(reference, rebased)
        }
        const values = await compute(y, list.length, list)
        if (stopped()) return null
        list.forEach((i, k) => result.set(values.subarray(4 * k, 4 * k + 4), 4 * i))
        read.unmap()
        list = list.filter((i) => result[4 * i] < 0)
        growths = list.length < GROWTH_WORTH * before ? Math.max(0, growths - 1) : 0
        if (!growths) rebased.settle()
      }
      pipeline = rebasePipeline
      group = bindRebased(reference, rebased)
      return result
    }
    // 画像まで GPU で作る場合は、画面全体の結果を一つのバッファに集めて渡す。決まらない画素が残れば、同じ結果を読み戻して続ける。
    let gathered = null
    if (task.encodeFrame && rebased && packed && !handoff) {
      gathered = rows < h ? allocate(w * h * bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST) : output
      for (let y = 0; y < h; y += rows) {
        const count = Math.min(rows, h - y) * w, encoder = await start(y, count)
        if (!encoder) return null
        if (gathered !== output) encoder.copyBufferToBuffer(output, 0, gathered, y * w * bytes, count * bytes)
        device.queue.submit([encoder.finish()])
      }
      const blob = await task.encodeFrame(gathered, { bits, levels })
      if (stopped()) return null
      if (blob) {
        completed = true
        return { blob }
      }
    }
    const total = flow ? flow.failed.length : h
    for (let part = 0; part < total; part += flow ? capacity : rows) {
      if (stopped()) return null
      const y = flow ? 0 : part, height = flow ? h : Math.min(rows, h - y)
      let count = height * rowSize
      if (!packed) {
        let result = await compute(y, count)
        if (stopped()) return null
        if (!rebased && fixed && !activeFixed && result.some((v, i) => i % 4 === 0 && v < 0)) {
          read.unmap()
          await switchToFixed()
          if (stopped()) return null
          result = await compute(y, count)
          if (stopped()) return null
        }
        if (sealed) {
          result = await completeSamples(y, count, result)
          if (stopped()) return null
        }
        let cursor = 0,
          repairs = 0
        if (!task.finalOnly) {
          for (let j = 0; j < count * 4; j += 4)
            if (result[j] < 0 && ++repairs > Math.max(4096, count / 4)) return { customCpuFallback: true }
        }
        const tile = renderer.renderDeepSamples({ ...task, h: height, skipTopLeft: false }, (x, py) => {
          const i = cursor
          cursor += 4
          const iter = result[i],
            re = result[i + 1],
            im = result[i + 2]
          if (iter < 0) return repair(x, py + y)
          if (result[i + 3] === -2) return [iter, 0, re, -im, true]
          if (result[i + 3] === -1) {
            const point = reference.orbit[iter - 4]
            return [iter, 0, point[0] + re, -(point[1] + im), true]
          }
          return [iter, result[i + 3] < 3e38 ? result[i + 3] : re * re + im * im, re, -im]
        })
        if (!sealed) read.unmap()
        if (rgba) rgba.set(tile.rgba, 4 * w * y)
        else {
          zreal.set(tile.zreal, w * y)
          zimag.set(tile.zimag, w * y)
          values.set(tile.values, w * y)
          signs.set(tile.signs, w * y)
          if (smooth) smooth.set(tile.smooth, w * y)
        }
        onProgress?.('pixels', (y + height) * w, w * h)
        continue
      }
      // 未確定画素だけ別の参照軌道で再投入する。既に確定した画素は保持する。
      let indices = null
      // 中心付近の長い軌道が画面を代表しないときだけ、小さい投入で再計算の必要性を調べる。
      if (!rebased && checkedCandidate && count >= 32768 && reference.orbit.length >= task.maxIter / 2) {
        const pilot = Uint32Array.from({ length: 64 }, (_, i) =>
          Math.floor((Math.floor(i / 8) + 0.5) * height / 8) * w + Math.floor((i % 8 + 0.5) * w / 8))
        const probe = await compute(y, pilot.length, pilot)
        if (stopped()) return null
        const uncertain = probe.every((value) => !value)
        read.unmap()
        const format = uncertain ? checkedFormat() : null
        if (stopped()) return null
        if (format) {
          await switchToFixed(format)
          if (stopped()) return null
        } else device.queue.writeBuffer(settings, 31 * 4, new Float32Array([0]))
      }
      let resumed = false,
        missing = 0
      // 流れから戻った画素は、段 2 まで終えたものとして、別の参照から始める。
      let handed = flow?.failed.slice(part, part + capacity)
      if (handed) {
        rebasing = 2
        indices = handed
        count = handed.length
      }
      for (let attempt = 0; ; attempt++) {
        const result = handed ? new Uint32Array(count)
          : gathered && !indices ? await readBack(device.createCommandEncoder(), gathered, y * w, count)
          : await compute(y, count, indices)
        if (stopped()) return null
        // 一度の投入ですべての画素が決まれば、画素ごとの配列へ分けずに返し、配色と一緒に展開する。
        if (task.keepWords && !handed && !handoff && !indices && count === w * h && !result.includes(0)) {
          const words = result.slice()
          read.unmap()
          completed = true
          return { words, bits, levels }
        }
        missing = 0
        // 全画面の結果から補正リストを作る場合も、入力の並びを途中で変えない。
        const request = indices
        if (!indices && result.includes(0)) indices = new Uint32Array(count)
        missing = unpack(result, request, indices, y * w, { values, signs, smooth, bits, levels })
        if (handoff) for (let i = 0; i < count; i++) if (result[i] === 1) unfinished.push(y * w + (request ? request[i] : i))
        if (handed) handed = null
        else read.unmap()
        if (!missing) break
        if (rebasing) {
          const previous = count
          indices = indices.subarray(0, missing)
          count = missing
          attempt--
          if (rebasing === 1 && growths > 0 && missing * samples * samples > GROWTH_LEAST) {
            growths = missing < GROWTH_WORTH * previous ? growths - 1 : 0
            if (!growths) rebased.settle()
            const grown = await growAtlas(indices, y, 1)
            if (stopped()) return null
            if (grown) continue
          }
          // 桁が足りなかった画素は、同じ参照のまま組の精度で求め直す。
          if (rebasing === 1 && (reference.orbit.coil || missing * samples * samples * repairCost(deep) > 2)) {
            rebasing++
            // 画面を分けて描くときは、先に作った写像を使い続ける。
            if (fineRebased === rebased || !fineRebased) fineRebased = addPassage(deep, reference, rebased, missing * samples ** 2, (k, count) => y * w + indices[Math.floor((k + 0.5) * missing / count)], stopped)
            pipeline = await (mixedPipeline || pipelineFor(device, deep, packed, null, null, false, fineRebased, true, !!handoff))
            if (mixedPipeline) mixed = pipeline
            if (stopped()) return null
            group = bindRebased(reference, fineRebased)
            continue
          }
          // 周期軌道を長く回る軌道は、画素ごとにも別の参照としても、一反復ずつ計算すると終わらない。
          // 届く深さなら一反復ずつの参照で描き直し、それより深ければ、決まらない画素があることを知らせる。
          if (reference.orbit.coil) {
            if (task.requiredPrecision <= PLAIN_PRECISION) return renderCustomDeepGpu(device, { ...task, coiled: false }, stopped, onProgress, borrowWorker)
            throw new Error(`${missing} pixels could not be decided at this depth`)
          }
          // 不連続な枝へ移る領域は、その領域の軌道を参照にすると同じカーネルで続けられる。
          if (rebasing < 12 && missing * samples * samples * repairCost(deep) > 8 && (rebasing === 2 || missing < previous)) {
            rebasing++
            const pixel = indices[Math.floor(missing / 2)]
            const x = pixel % w, py = y + Math.floor(pixel / w)
            deep.addReference(x, py, true)
            // 追加した参照は 2 番目に入る。周期で閉じた軌道では位置が周期点へ移るので、座標では探せない。
            const other = deep.references[1]
            const data = stopped() ? null : prepareRebase(deep, other)
            if (stopped()) return null
            if (data) {
              pipeline = await pipelineFor(device, deep, packed, null, null, false, data, true, !!handoff)
              if (stopped()) return null
              group = bindRebased(other, data)
              continue
            }
          }
          rebasing = 0
          if (missing * samples * samples < 4096) break
          // ほかの経路は、反復の上限まで一反復ずつ進める。
          if (task.maxIter > MAX_REFERENCE_LENGTH) return { customCpuFallback: true }
          // 長い履歴を共有バッファに置く経路は、全画面を一度に投入できない。
          if (deep.bufferedHistory) {
            if (missing > (height * w) / 4 && !task.finalOnly) return { customCpuFallback: true }
            break
          }
          pipeline = primary ??= await selectPrimary()
          if (stopped()) return null
          settings = null
          group = upload(reference)
          continue
        }
        // 省桁で保証できなかった画素は元の桁数へ戻す。
        if (activeFixed?.checked) {
          await switchToFixed()
          if (stopped()) return null
          indices = indices.subarray(0, missing)
          count = missing
          continue
        }
        // 104 ビット版は少数でも GPU で補正する。桁数が多い場合は転送と乗算のコストを考慮する。
        if (fixed && !activeFixed && (compactFixed || missing * samples * samples >= 1024 || missing > count / 4)) {
          const format = missing >= 4096 ? checkedFormat() ?? fixed : fixed
          if (stopped()) return null
          await switchToFixed(format)
          if (stopped()) return null
          if (fixed.multiple === 1 && missing > count / (compactFixed ? 2 : 16)) {
            indices = null
            count = height * rowSize
          } else {
            indices = indices.subarray(0, missing)
            count = missing
          }
          continue
        }
        // 同じ領域で失敗が続く場合は、残った画素だけ通常の反復へつなぐ。
        if (
          deep.allowResume &&
          !continueFirst &&
          !fixed &&
          !resumed &&
          missing * samples * samples >= 256 &&
          (attempt >= 1 || missing > count / 4)
        ) {
          resumed = true
          pipeline = await selectPipeline(task.iterationFunction)
          if (stopped()) return null
          group = upload(deep.references[0])
          indices = indices.subarray(0, missing)
          count = missing
          continue
        }
        // 少数のサンプルなら参照の準備と GPU の再起動より CPU の補完が速い。
        if (
          !resumed &&
          !activeFixed &&
          attempt < 3 &&
          missing * samples * samples >= 4096 &&
          (attempt === 0 || missing < count * 0.9) &&
          !deep.program.local
        ) {
          const pixel = indices[Math.floor(missing / 2)]
          deep.addReference(pixel % w, y + Math.floor(pixel / w))
          if (stopped()) return null
          group = upload(deep.references[0])
          indices = indices.subarray(0, missing)
          count = missing
          continue
        }
        if (missing > Math.max(4096 / (samples * samples), (height * w) / 4) && !task.finalOnly)
          return { customCpuFallback: true }
        break
      }
      if (stopped()) return null
      for (let i = 0; i < missing; i++) {
        if (!(i & 127) && stopped()) return null
        const pixel = indices[i]
        const x = pixel % w,
          py = y + Math.floor(pixel / w)
        renderer.calculatePixel(
          0,
          1,
          0,
          x,
          1,
          1,
          py,
          values.subarray(y * w + pixel),
          smooth?.subarray(y * w + pixel),
          signs.subarray(y * w + pixel),
          scratch,
          scratch,
          task.supersampling,
        )
      }
      // 未確定画素は再投入または CPU 補完まで数えない。
      if (flow) {
        flow.queue.push(Uint32Array.from(unfinished))
        flow.onDecided(Math.min(capacity, total - part) - unfinished.length)
        unfinished.length = 0
        continue
      }
      onProgress?.('pixels', (y + height) * w - unfinished.length, w * h)
      if ((indices || activeFixed?.checked) && y + rows < h) {
        activeFixed = null
        rebasing = rebased ? 1 : 0
        pipeline = rebasePipeline ?? primary
        if (rebased) {
          group = rebaseGroup
          settings = rebaseSettings
          device.queue.writeBuffer(settings, 31 * 4, new Float32Array([0]))
        } else group = upload(reference)
      }
    }
    let undecided = 0, finishedOnCpu = unfinished.length
    if (flow) {
      flow.queue.close()
      const left = await flow.finishing
      if (!left) return null
      ;({ undecided, total: finishedOnCpu } = left)
    } else if (finishedOnCpu) {
      const left = await finishOnWorkers(task, Uint32Array.from(unfinished), { values, smooth, signs, bits, levels }, stopped, borrowWorker,
        (done) => onProgress?.('pixels', w * h - unfinished.length + done, w * h), reference.orbit.length)
      if (!left) return null
      undecided = left.undecided
    }
    completed = true
    return rgba ? { rgba } : { values, smooth, signs, zreal, zimag, ...(finishedOnCpu && { finishedOnCpu, undecided }) }
  } finally {
    if (flow) flow.abandoned = !completed
    finish(completed)
  }
}

// 画面に散らした点を選ぶための、黄金比の逆数。
const GOLDEN = (Math.sqrt(5) - 1) / 2

// 参照を離れた画素が何度も通る、ゆっくり進む区間の写像を、表の末尾に加える。pick は、これから計算する画素の番号を返す。
function addPassage(deep, { x, y, orbit, c }, rebased, pixels, pick, stopped) {
  const { task, program, mask, size, precision } = deep, { gap, atlas, coil, table } = rebased
  if (!deep.autonomous || gap || atlas || coil || task.group || !isStrict(task, program) || deep.bailout === Infinity || program.converge || program.history || !isAnalytic(kernelProgram(program))) return rebased
  const view = Math.hypot(...[x, y].map((v, i) => (mask & (1 << i) ? 0 : Math.max(v, size[i] - v) * Math.abs(toNumber(deep.span[i], precision)) / size[i])))
  const place = (k, count) => {
    const at = pick(k, count), { c, z } = deep.frame(at % task.w, Math.floor(at / task.w))
    return { c: c.map((v) => toNumber(v, precision)), z: z.map((v) => toNumber(v, precision)) }
  }
  const passage = buildPassage(task.iterationFunction, { start: orbit[0], c, view, bailout: deep.bailout, limit: task.maxIter, place, pixels, stopped })
  const center = [0, 1].map((i) => c[i] + toNumber(deep.span[i], precision) * (0.5 - [x, y][i] / size[i]))
  const basins = mask & 3 ? [] : findBasins(task.iterationFunction, kernelProgram(program), { view: { center, reach: Math.max(view, 2 ** -40) }, bailout: deep.bailout, limit: task.maxIter, place, stopped })
  if (!passage && !basins.length) return rebased
  // 位置 0 は、表がないことを表す。
  const parts = [table.length ? table : new Float32Array(4)], add = (values) => {
    const at = parts.reduce((sum, part) => sum + part.length, 0) / 4
    parts.push(values)
    return at
  }
  const places = { passage: passage && add(passageValues(passage)), basin: basins.length && add(basinValues(basins, c)) }, wider = new Float32Array(parts.reduce((sum, part) => sum + part.length, 0))
  let at = 0
  for (const part of parts) {
    wider.set(part, at)
    at += part.length
  }
  return { ...rebased, ...places, table: wider }
}

function parameters(deep, reference) {
  const task = deep.task
  const { bla, c, steps } = reference
  const exponent = deep.exponent
  // 巨大な先頭 BLA の係数も、入力と出力の指数を分けて有限に保つ。
  const matrix = bla?.matrix ?? []
  const shift = Math.min(exponent, Math.max(0, Math.ceil(Math.log2(Math.max(1, ...matrix.map(Math.abs)))) - 64))
  const comparisons = deep.comparisonData(reference.orbit)
  const params = new Float32Array(
    34 + (comparisons?.length ?? 0) + (steps?.length ?? 0) * 8,
  )
  params.set([
    0,
    task.supersampling || 1,
    task.w,
    0,
    reference.x,
    reference.y,
    deep.scaledStep[0],
    deep.scaledStep[1],
    exponent - shift,
    ...c,
    deep.bailout === Infinity ? 1e30 : deep.bailout,
    iterationCap(task),
    bla?.length ?? 0,
    Number(!!(deep.mask & 4)),
    Number(!!(deep.mask & 8)),
    ...matrix.map((v) => v * 2 ** -shift),
  ])
  params.set(
    [
      Number(!(deep.mask & 1)),
      Number(!(deep.mask & 2)),
      reference.radius ?? 0,
      Number(!!reference.converged),
      task.convergenceSupersampling ? 0.5 : 0,
      Number(!!task.supersampling),
      2 ** -shift,
      0,
      Number(!!task.smooth),
    ],
    24,
  )
  // 履歴式・分岐式と局所モデルに先頭 BLA はない。行列の先頭に許容できる入力差分を置く。
  if ((deep.program.disk || deep.program.branchBound || steps) && !bla) params[16] = boundedInputLimit(deep, reference, 0.001)
  // 内側だと証明できた入力差分の範囲に画面全体が入れば、どの画素も反復しなくてよい。
  const covered = !bla && params[16] > 0 && [task.w, task.h].every((size, i) =>
    Math.max(params[4 + i], size - params[4 + i]) * Math.abs(params[6 + i]) <= params[16])
  if (reference === deep.insideReference || covered || (
    reference === deep.references[0] && !task.readEscapeZ && !task.convergenceSupersampling && !task.recordOrbit &&
    bla?.length !== task.maxIter && orbitStaysInside(deep, reference)
  )) params[13] = iterationCap(task)
  if (comparisons) params.set(comparisons, 34)
  steps?.forEach((m, i) => {
    params.set(m, 34 + 8 * i)
  })
  return checked(params)
}

// 途中の BLA は、参照の先頭へ戻さずに進めるカーネルだけが読む。
function withBlocks({ exponent }, { bla }, base) {
  const blocks = bla?.blocks
  if (!blocks?.length) return base.slice()
  const params = new Float32Array(base.length + blocks.length * 10)
  params.set(base)
  blocks.forEach((b, i) => {
    let radius
    if (exponent > 100) {
      // 2の冪に切り下げ、f32 の丸めでも実際の許容半径を越えないようさらに1ビット余裕を取る。
      radius = Math.floor(Math.log2(b.radius)) - 1
      if (!(Number.isFinite(radius) && radius < 0) || !b.matrix.every((v) => Number.isFinite(Math.fround(v)))) return
    } else radius = b.radius * 2 ** params[8]
    params.set([b.length, radius, ...b.matrix], 34 + i * 10)
  })
  return checked(params)
}

function checked(params) {
  if (!params.every(Number.isFinite) || !params[6] || !params[7]) throw new Error('Custom offsets outside GPU range')
  return params
}
