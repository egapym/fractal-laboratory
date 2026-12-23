import { BUDDHA_ANALYTIC_WGSL } from './buddhabrotDeepAnalyticGpu.mjs'
import { getParsedIteration } from './customFunctionParser.mjs'
import { BUDDHA_GPU_VISITS as VISITS, BUDDHA_GPU_PATTERN_START as PATTERN, buddhabrotSparseCapacity, prepareBuddhabrotSparseGpu } from './buddhabrotSparseGpu.mjs'
import { parseExprFromString } from './wgslCompiler.mjs'

const constant = value => [0, 0, 0, 0, value]
const variable = i => constant(0).map((v, j) => i === j ? 1 : v)
const quantization = new WeakMap()
const loss = row => quantization.get(row) ?? 0
function withLoss(row, ulps) {
  quantization.set(row, ulps)
  return row
}
const add = (a, b, sign = 1) => withLoss(a.map((v, i) => v + sign * b[i]), loss(a) + loss(b))
const scale = (a, k) => withLoss(a.map(v => v * k), loss(a) * Math.abs(k))
const constantOnly = a => loss(a) === 0 && a.slice(0, 4).every(x => x === 0)
function multiply(a, b) {
  const [k, v] = constantOnly(a) ? [a[4], b] : [b[4], a]
  const row = scale(v, k)
  // 定数だけの積は最小でも 2^-32 の倍数であり、CPU 側の桁数で正確。
  return constantOnly(v) || k === 0 || Number.isInteger(k) ? row : withLoss(row, loss(row) + 1)
}

// Number で同じ値に丸まっても、元の10進数に残る微小な定数は深い画角を変える。
function dyadicLiteral(text) {
  const number = Number(text)
  if (!(Math.abs(number) <= 16 && Number.isInteger(number * 65536))) return null
  const [mantissa, exponent = '0'] = text.toLowerCase().split('e')
  const power = (mantissa.split('.')[1]?.length ?? 0) - Number(exponent)
  if (!Number.isSafeInteger(power) || Math.abs(power) > 256 || mantissa.length > 256) return null
  const numerator = BigInt(mantissa.replace('.', '')) * 65536n
  const units = BigInt(number * 65536)
  const exact = power >= 0 ? numerator === units * 10n ** BigInt(power) :
    numerator * 10n ** BigInt(-power) === units
  return exact ? number : null
}

// 係数を正確に扱える範囲だけ採用し、原点を保つ実2×4の行列へ落とす。
function homogeneousRows(expression, allowConstant = false) {
  const zero = constant(0)
  let nodes = 0
  function visit(node) {
    if (!node || ++nodes > 32) return null
    const result = evaluate(node)
    return result?.every(row => loss(row) <= 512 &&
      row.every(x => Math.abs(x) <= 16 && Number.isInteger(x * 65536))) ? result : null
  }
  function evaluate(node) {
    if (node.type === 'number') {
      const value = dyadicLiteral(node.value)
      return value === null ? null : [constant(value), zero]
    }
    if (node.type === 'ident') {
      if (node.name === 'z') return [variable(0), variable(1)]
      if (node.name === 'c') return [variable(2), variable(3)]
      const field = ['zReal', 'zImag', 'cReal', 'cImag'].indexOf(node.name)
      return field < 0 ? null : [variable(field), zero]
    }
    if (node.type === 'tuple' && node.items.length === 2) {
      const a = visit(node.items[0]), b = visit(node.items[1])
      return a && b && a[1].every(x => x === 0) && b[1].every(x => x === 0) ? [a[0], b[0]] : null
    }
    if (node.type === 'unary' && (node.op === '-' || node.op === '+')) {
      const a = visit(node.arg)
      return a && a.map(row => scale(row, node.op === '-' ? -1 : 1))
    }
    if (node.type !== 'call') return null
    const [a, b] = node.args.map(visit)
    if (!a) return null
    if (node.name === 'complexConj') return [a[0], scale(a[1], -1)]
    if (node.name === 'complexRe') return [a[0], zero]
    if (node.name === 'complexIm') return [a[1], zero]
    if (!b) return null
    if (node.name === 'complexAdd' || node.name === 'complexSubtract') {
      return a.map((row, i) => add(row, b[i], node.name === 'complexAdd' ? 1 : -1))
    }
    if (node.name === 'complexMultiply') {
      // 定数×線形式だけ。変数×変数の項を打ち消す代数変形はしない。
      if (!(a.every(constantOnly) || b.every(constantOnly))) return null
      return [add(multiply(a[0], b[0]), multiply(a[1], b[1]), -1),
        add(multiply(a[0], b[1]), multiply(a[1], b[0]))]
    }
    return null
  }
  const rows = visit(expression)
  if (!rows || !allowConstant && rows.some(row => row[4] !== 0)) return null
  return rows.map(row => row.slice(0, 4))
}

export function getBuddhabrotLinearModel(formula) {
  const { seed, step } = getParsedIteration(formula)
  return seed === undefined ? homogeneousRows(parseExprFromString(step)) : null
}

export function getBuddhabrotDrivenModel(formula) {
  const { seed, step } = getParsedIteration(formula)
  if (seed !== undefined) return null
  const expression = parseExprFromString(step)
  const rows = homogeneousRows(expression, true)
  if (rows) return rows.map((row, i) => [row[0], row[1], Number(i === 0), Number(i === 1)])
  // z と混ざらない加減算の一辺だけを不変項として扱う。反復番号と履歴・束縛式は不可。
  if (expression?.type !== 'call' || !['complexAdd', 'complexSubtract'].includes(expression.name)) return null
  let budget = 256
  function onlyC(node) {
    if (!node || --budget < 0) return false
    switch (node.type) {
      case 'number': return true
      case 'ident': return ['c', 'cReal', 'cImag', 'Math.PI', 'Math.E'].includes(node.name)
      case 'tuple': return node.items.every(onlyC)
      case 'unary': return onlyC(node.arg)
      case 'binary': return onlyC(node.left) && onlyC(node.right)
      case 'call': return !/^(?:form|complexZAt$|complexZDelay$)/.test(node.name) && node.args.every(onlyC)
      default: return false
    }
  }
  for (let i = 0; i < 2; i++) {
    budget = 256
    const linear = homogeneousRows(expression.args[i], true)
    if (!linear || !onlyC(expression.args[1 - i])) continue
    const sign = i === 1 && expression.name === 'complexSubtract' ? -1 : 1
    return linear.map(([x, y], k) => [sign * x, sign * y, Number(k === 0), Number(k === 1)])
  }
  return null
}

const pipelineCache = new WeakMap()
const drivenPipelineCache = new WeakMap()
const analyticPipelineCache = new WeakMap()
const shader = (driven, analytic, slots) => /* wgsl */ `
struct Params {
  row0:vec4f, row1:vec4f, aNorm:f32, bNorm:f32, radius:f32, projection:f32,
  inputExponent:i32, pixelExponent:i32, width:u32, height:u32,
  maxIter:u32, mask:u32, julia:u32, anti:u32,
  view:vec4f,
${driven ? '  anchor:vec4f,' : ''}
${(analytic?.polynomial || analytic?.shiftedAnalytic) ? '  coefficients:array<vec4f,' + analytic.coefficients.length + '>,' : ''}
}
@group(0) @binding(0) var<storage,read> inputs:array<${driven ? 'u32' : 'vec2f'}>;
@group(0) @binding(1) var<storage,read> p:Params;
@group(0) @binding(2) var<storage,read_write> result:array<u32>;
fn bound(v:vec2f)->f32 { return max(abs(v.x),abs(v.y)); }
fn pow2(n:i32)->f32 { return bitcast<f32>(u32(n+127)<<23u); }
${slots>VISITS ? `
fn centralCode(index:u32)->u32 {
  let x=index%p.width;let y=index/p.width;
  let cx=(p.width-1u)/2u;let cy=(p.height-1u)/2u;
  if(x<cx||x>cx+1u||y<cy||y>cy+1u){return 4u;}
  return x-cx+2u*(y-cy);
}
` : ''}

${analytic ? BUDDHA_ANALYTIC_WGSL + (analytic.shiftedAnalytic ?
  'fn bcoef(i:u32)->Ball{return Ball(p.coefficients[i].xy,p.coefficients[i].z);}' : '') + (analytic.code ?? '') : ''}
${driven ? `
fn escape(z:vec2f,error:f32,e:i32)->u32 {
  let anchor=p.anchor.xy;
  if(e < -24){
    let m=length(anchor);
    let guard=(length(z)+error)*pow2(max(e,-64))*1.00001+4e-6*(1.0+m+p.radius);
    if(abs(m-p.radius)<=guard){return 2u;}
    return u32(m>p.radius);
  }
  let inv=pow2(-min(e,64));
  let base=anchor*inv;
  let r=p.radius*inv;
  if(e>64){
    return select(2u,1u,length(z)>(error+length(base)+r+2e-6*length(z))*1.00001);
  }
  let m=length(z+base);
  let guard=(error+4e-6*(length(z)+length(base)+r+inv))*1.00001+1e-25;
  if(abs(m-r)<=guard){return 2u;}
  return u32(m>r);
}
` : ''}

fn pixel(x:f32,error:f32,size:u32,e:i32)->i32 {
  let s=f32(size);
  if(e>24){
    if(abs(x)>error*1.00001+1e-25+s*pow2(-min(e,64))){return -1;}
    return -2;
  }
  let factor=p.projection*pow2(max(e,-64));
  // 深部の偶数サイズでは中心が画素境界。加算で微小な変位が消えても、符号と片側1画素内を証明できる。
  let extent=(abs(x)+error)*factor*1.00002;
  if((size&1u)==0u && extent < 0.9999 && abs(x)>error*1.00002){
    return i32(size/2u)-i32(x<0.0);
  }
  let distance=x*factor;
  let addGuard=select(0.0,abs(distance),e < -64);
  let u=s*0.5+distance;
  let margin=error*factor*1.00001+1e-6*(1.0+s+abs(distance))+addGuard;
  let low=u-margin;let high=u+margin;
  if(high<0.0||low>=s){return -1;}
  let cell=floor(low);
  if(low<0.0||high>=s||floor(high)!=cell){return -2;}
  return i32(cell);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u) {
  if(id.x>=arrayLength(&inputs)/${driven ? analytic?.highOrder ? 9 : 6 : 1}u){return;}
  let base=id.x*${2 + 2 * slots}u;
  result[base]=0xffffffffu;
  ${driven ? `
  let field=id.x*${analytic?.highOrder ? 9 : 6}u;
  var e=bitcast<i32>(inputs[field+4u]);
  if(e==2147483647){return;}
  var z=vec2f(bitcast<f32>(inputs[field]),bitcast<f32>(inputs[field+1u]));
  var c=vec2f(bitcast<f32>(inputs[field+2u]),bitcast<f32>(inputs[field+3u]));
  ${analytic?.highOrder ? `
  let originalParameter=Ball(vec2f(bitcast<f32>(inputs[field+6u]),bitcast<f32>(inputs[field+7u])),bitcast<f32>(inputs[field+8u]));
  let parameterExtent=(length(originalParameter.z)+originalParameter.r)*1.00002;
  ` : ''}
  ` : `
  let picked=inputs[id.x];
  let mask=p.mask;
  var z=select(vec2f(0),picked,vec2<bool>((mask&4u)!=0u,(mask&8u)!=0u));
  var c=select(picked,vec2f(0),vec2<bool>((mask&1u)!=0u,(mask&2u)!=0u));
  var e=p.inputExponent;
  `}
  var error=8e-7;
  var inputError=8e-7;
  var shown=0u;
  var runStart=0u;
  var runCount=0u;
  var runPixel=0xffffffffu;
  ${slots>VISITS ? 'var patterned=false;var pattern=0u;' : ''}
  var count=0u;
  ${driven ? `
  count=p.mask;
  let first=inputs[field+5u];
  if(first!=0xffffffffu){
    result[base+2u]=0u;
    result[base+3u]=first;
    runPixel=first;
    runCount=1u;
    shown=1u;
  }
  ` : ''}
  var uncertain=false;
  // 物理座標は z * 2^e。拡大しても同じ f32 の仮数範囲で一歩ずつ評価する。
  for(var n=0u;n<=p.maxIter;n++){
    if(!(error<=0.125)){return;}
    ${driven ? `let decision=escape(z,error,e); if(decision==2u){return;} let escaped=decision==1u;` : `
    var escaped=false;
    if(e>=-24){
      let m=length(z);
      let guard=(error+2e-6*m)*1.00001+1e-25;
      let r=p.radius*pow2(-min(e,64));
      if(e>64){
        if(!(m>guard+r)){return;}
        escaped=true;
      }else {
        if(abs(m-r)<=guard+r*1e-6){return;}
        escaped=m>r;
      }
    }
    `}
    if(escaped){
      if(p.anti!=0u){result[base]=0u;}
      else if(!uncertain){result[base+1u]=shown;result[base]=count;}
      return;
    }
    if((n!=0u||p.julia!=0u)&&!uncertain){
      let u=dot(z,p.view.xy);
      let v=dot(z,p.view.zw);
      let viewNorm=max(length(p.view.xy),length(p.view.zw));
      let pointError=(viewNorm*(error+4e-6*bound(z))+2e-9)*1.00001;
      let x=pixel(u,pointError,p.width,e+p.pixelExponent);
      let y=pixel(-v,pointError,p.height,e+p.pixelExponent);
      if(x!=-1&&y!=-1){
        if(x==-2||y==-2){uncertain=true;}
        else{
          let index=u32(y)*p.width+u32(x);
          // 同じ画素に連続する反復だけを圧縮し、転送後に元の反復番号で全訪問を復元する。
          let contiguous=shown>0u&&count==runStart+runCount;
          if(contiguous&&runPixel==index&&runCount<${PATTERN}u${slots>VISITS ? '&&!patterned' : ''}){
            runCount++;
            result[base+2u+2u*(shown-1u)]=runStart|((runCount-1u)<<17u);
          }${slots>VISITS ? `else if(contiguous&&runCount<16u&&centralCode(index)<4u&&(patterned||centralCode(runPixel)<4u)){
            // 回転中の中心4画素について、既存の連続点も2bitずつの並びに変換できる。
            if(!patterned){
              pattern=(0x55555555u*centralCode(runPixel))&(0xffffffffu>>(32u-2u*runCount));
            }
            pattern|=centralCode(index)<<(2u*runCount);
            runCount++;
            patterned=true;
            result[base+2u+2u*(shown-1u)]=runStart|((${PATTERN}u+runCount-1u)<<17u);
            result[base+3u+2u*(shown-1u)]=pattern;
          }` : ''}else if(shown==${slots}u){uncertain=true;}
          else{
            runStart=count;
            runCount=1u;
            runPixel=index;
            ${slots>VISITS ? 'patterned=false;' : ''}
            result[base+2u+2u*shown]=count;
            result[base+3u+2u*shown]=index;
            shown++;
          }
        }
      }
    }
    if(n!=0u||p.julia!=0u){count++;}
    if(n==p.maxIter){break;}
    ${analytic?.polynomial || analytic?.shiftedAnalytic ? `
    let extent=length(z)+error;
    let magnitudeScale=pow2(clamp(e,-64,32));
    if(e<=0 && extent*magnitudeScale<=0.001){
      let extra=p.anchor.z*extent*extent*magnitudeScale;
      let cpu=pow2(clamp(i32(p.anchor.w)-e,-90,64));
      let rounding=1.2e-6*(p.aNorm*length(z)+length(c))+2e-9;
      error=(p.aNorm*error+inputError+p.coefficients[0].z*extent+extra+rounding+cpu)*1.00002;
      let terms=vec4f(z,c);
      z=vec2f(dot(p.row0,terms),dot(p.row1,terms));
    }else{
      if(e>32||e< -24){return;}
      let state=Ball(z*magnitudeScale,error*magnitudeScale);
      ${analytic.shiftedAnalytic ? 'let delta=model(state);' : `
      // F(B+d,c)-F(B,c) = d*(a1+d*(a2+...))。係数は c の標本域全体を覆う。
      let last=${analytic.coefficients.length-1}u;
      var value=Ball(p.coefficients[last].xy,p.coefficients[last].z);
      for(var i=last;i>0u;i--){
        let coefficient=p.coefficients[i-1u];
        value=bcadd(bcmul(value,state),Ball(coefficient.xy,coefficient.z),1.0);
      }
      let delta=bcmul(value,state);
      `}
      let next=bcadd(delta,Ball(c*magnitudeScale,inputError*magnitudeScale),1.0);
      if(!safeBall(next)){return;}
      let normalizer=pow2(-e);
      z=next.z*normalizer;
      // 大域の固定演算誤差は 2^80 * 2^-192 未満。1e-25 の物理幅に含める。
      error=(next.r+1e-25)*normalizer;
    }
    ` : analytic ? `
    let extent=${analytic.centered && !analytic.highOrder ? 'max(length(z)+error,length(c)+inputError)' : 'length(z)+error'};
    let magnitudeScale=pow2(clamp(e,-64,32));
    if(e<=0 && extent*magnitudeScale<=${analytic.highOrder && analytic.stableResidual ? 'min(0.001,max(0.00003,0.0003/max(p.anchor.z,1.0)))' : '0.001'}){
      // 捨てる非線形部分の絶対幅を仮数へ変換し、丸め・固定小数点側の誤差と合成する。
      let terms=vec4f(z,c);
      let extra=p.anchor.z*extent*${analytic.highOrder ? '(extent*magnitudeScale+parameterExtent)' : 'extent*magnitudeScale'}${analytic.cubicRemainder ? analytic.highOrder ? '*(extent*magnitudeScale+parameterExtent)' : '*extent*magnitudeScale' : ''};
      let cpu=pow2(clamp(i32(p.anchor.w)-e,-90,${analytic.highOrder ? '64' : '-18'}));
      let rounding=1.2e-6*(p.aNorm*length(z)+${analytic.centered ? 'p.bNorm*' : ''}length(c))+2e-9;
      error=(p.aNorm*error+${analytic.centered ? 'p.bNorm*' : ''}inputError+rounding+extra+cpu)*1.00002;
      z=vec2f(dot(p.row0,terms),dot(p.row1,terms));
    }else{
      if(e>32||e< -24){return;}
      let state=Ball(z*magnitudeScale,error*magnitudeScale);
      let parameter=${analytic.highOrder ? 'originalParameter' : 'Ball(c*magnitudeScale,inputError*magnitudeScale)'};
      let next=${analytic.centered ? 'model(state,parameter)' : 'badd(model(state),parameter,1.0)'};
      ${analytic.centered ? 'if(!safeBall(next)){return;}' : ''}
      let normalizer=pow2(-e);
      z=next.z*normalizer;
      error=(next.r+1e-25)*normalizer;
    }
    ` : `
    let terms=vec4f(z,c);
    // 両方の入力誤差、係数や演算の丸め、および CPU 固定小数点の切り捨てを覆う。
    let rounding=4e-6*(p.aNorm*bound(z)+p.bNorm*bound(c))+2e-9;
    error=(p.aNorm*error+p.bNorm*inputError+rounding)*1.00001;
    z=vec2f(dot(p.row0,terms),dot(p.row1,terms));
    `}
    if(bound(z)>16.0){
      z=z*0.00390625;
      c=c*0.00390625;
      error=error*0.00390625;
      inputError=max(inputError*0.00390625,1e-30);
      e+=8;
    }
  }
  if(p.anti==0u){result[base]=0u;}
  else if(!uncertain){result[base+1u]=shown;result[base]=count;}
}`

export async function prepareBuddhabrotDeepLinearGpu(device, opts, scene, stopped) {
  const { rows, inputExponent, pixelExponent, projection, radius, mask, isJulia, sample, view, drivenInput, anchor, leading = false, preferExisting, analytic, precision } = scene
  const { width, height, maxIter, mode } = opts
  if (stopped() || !rows || !(radius >= 1 / 256 && radius <= 64) || maxIter > 100000 ||
    width > 32768 || height > 32768 || Math.abs(inputExponent) > 16777216 || Math.abs(pixelExponent) > 16777216) return null
  // A A^T の最大固有値を使う。回転を含む線形写像でも、実際以上に誤差を増幅し続けない。
  const norm = i => {
    const [a, b] = rows[0].slice(i, i + 2), [c, d] = rows[1].slice(i, i + 2)
    const u = a * a + b * b, v = c * c + d * d
    return Math.sqrt((u + v + Math.hypot(u - v, 2 * (a * c + b * d))) / 2) * 1.000002
  }
  // 非増幅・定数式では既存の摂動と軌道短縮が速い。
  const aNorm = norm(0)
  if (aNorm <= 1.0001 || preferExisting?.()) return null
  const slots = analytic?.highOrder || analytic?.polynomial || analytic?.shiftedAnalytic ? 16 : VISITS
  const capacity = buddhabrotSparseCapacity(device, slots)
  if (!(capacity > 0)) return null
  let cache = drivenInput ? drivenPipelineCache : pipelineCache
  let key = device
  if (analytic) {
    if (!analyticPipelineCache.has(device)) analyticPipelineCache.set(device, new Map())
    cache = analyticPipelineCache.get(device)
    key = analytic.polynomial ? 'polynomial:' + analytic.coefficients.length :
      analytic.shiftedAnalytic ? 'shifted:' + analytic.coefficients.length + ':' + analytic.code :
      analytic.code + ':' + Number(analytic.cubicRemainder) + ':' + Number(!!analytic.highOrder)
  }
  if (!cache.has(key)) {
    if (analytic && cache.size >= 24) cache.delete(cache.keys().next().value)
    const label = analytic ? 'Buddhabrot verified analytic trajectories' : 'Buddhabrot verified linear trajectories'
    const module = device.createShaderModule({ code: shader(!!drivenInput, analytic, slots), label })
    cache.set(key, device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } }))
  }
  const pipeline = await cache.get(key)
  if (stopped()) return null
  const uniforms = new Uint32Array((drivenInput ? 28 : 24) + ((analytic?.polynomial || analytic?.shiftedAnalytic) ? 4 * analytic.coefficients.length : 0))
  new Float32Array(uniforms.buffer).set([...rows[0], ...rows[1], aNorm, norm(2), radius, projection])
  new Float32Array(uniforms.buffer).set(view, 20)
  uniforms.set([inputExponent, pixelExponent, width, height, maxIter - Number(leading), drivenInput ? Number(leading) : mask, Number(isJulia), Number(mode === 'antibuddha')], 12)
  if (drivenInput) {
    const fields = new Float32Array(uniforms.buffer)
    fields.set(anchor, 24)
    if (analytic) fields.set([analytic.remainder, analytic.roundingBits - precision], 26)
    if (analytic?.polynomial || analytic?.shiftedAnalytic) fields.set(analytic.coefficients.flat(), 28)
    const inputWords = analytic?.highOrder ? 9 : 6
    const coordinates = new Uint32Array(capacity * inputWords)
    const floats = new Float32Array(coordinates.buffer)
    return prepareBuddhabrotSparseGpu(device, {
      pipeline, uniforms, capacity, width, height, coordinates, inputWords, inputStop: stopped, runLimit: maxIter + 1, slots,
      writeSample(target, offset, rx, ry) {
        const values = drivenInput(rx, ry)
        if (values) {
          for (let i = 0; i < 4; i++) floats[offset + i] = values[i]
          target[offset + 4] = values[4]
          target[offset + 5] = values[5]
          if (analytic?.highOrder)
            for (let i = 6; i < 9; i++) floats[offset + i] = values[i]
        } else target[offset + 4] = 0x7fffffff
      },
    })
  }
  return prepareBuddhabrotSparseGpu(device, {
    pipeline, uniforms, capacity, width, height, inputWords: 2, runLimit: maxIter + 1, slots,
    coordinates: new Float32Array(capacity * 2),
    writeSample: (target, offset, rx, ry) => target.set(sample(rx, ry), offset),
  })
}
