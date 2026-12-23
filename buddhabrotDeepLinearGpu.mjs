import { getParsedIteration } from './customFunctionParser.mjs'
import { BUDDHA_GPU_STRIDE as STRIDE, BUDDHA_GPU_VISITS as VISITS, buddhabrotSparseCapacity, prepareBuddhabrotSparseGpu } from './buddhabrotSparseGpu.mjs'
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
export function getBuddhabrotLinearModel(formula) {
  const step = getParsedIteration(formula)
  if (step.seed !== undefined) return null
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
  const rows = visit(parseExprFromString(step.step))
  if (!rows || rows.some(row => row[4] !== 0)) return null
  return rows.map(row => row.slice(0, 4))
}

const pipelineCache = new WeakMap()
const source = /* wgsl */ `
struct Params {
  row0:vec4f, row1:vec4f, aNorm:f32, bNorm:f32, radius:f32, projection:f32,
  inputExponent:i32, pixelExponent:i32, width:u32, height:u32,
  maxIter:u32, mask:u32, julia:u32, anti:u32,
  view:vec4f,
}
@group(0) @binding(0) var<storage,read> inputs:array<vec2f>;
@group(0) @binding(1) var<storage,read> p:Params;
@group(0) @binding(2) var<storage,read_write> result:array<u32>;
fn bound(v:vec2f)->f32 { return max(abs(v.x),abs(v.y)); }
fn pow2(n:i32)->f32 { return bitcast<f32>(u32(n+127)<<23u); }

fn pixel(x:f32,error:f32,size:u32,e:i32)->i32 {
  let s=f32(size);
  if(e>24){
    if(abs(x)>error*1.00001+1e-25+s*pow2(-min(e,64))){return -1;}
    return -2;
  }
  let factor=p.projection*pow2(max(e,-64));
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
  if(id.x>=arrayLength(&inputs)){return;}
  let base=id.x*${STRIDE}u;
  result[base]=0xffffffffu;
  let picked=inputs[id.x];
  let mask=p.mask;
  var z=select(vec2f(0),picked,vec2<bool>((mask&4u)!=0u,(mask&8u)!=0u));
  var c=select(picked,vec2f(0),vec2<bool>((mask&1u)!=0u,(mask&2u)!=0u));
  var error=8e-7;
  var inputError=8e-7;
  var e=p.inputExponent;
  var shown=0u;
  var count=0u;
  var uncertain=false;
  // 物理座標は z * 2^e。拡大しても同じ f32 の仮数範囲で一歩ずつ評価する。
  for(var n=0u;n<=p.maxIter;n++){
    if(!(error<=0.125)){return;}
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
        if(x==-2||y==-2||shown==${VISITS}u){uncertain=true;}
        else{
          result[base+2u+2u*shown]=count;
          result[base+3u+2u*shown]=u32(y)*p.width+u32(x);
          shown++;
        }
      }
    }
    if(n!=0u||p.julia!=0u){count++;}
    if(n==p.maxIter){break;}
    let terms=vec4f(z,c);
    // 両方の入力誤差、係数や演算の丸め、および CPU 固定小数点の切り捨てを覆う。
    let rounding=4e-6*(p.aNorm*bound(z)+p.bNorm*bound(c))+2e-9;
    error=(p.aNorm*error+p.bNorm*inputError+rounding)*1.00001;
    z=vec2f(dot(p.row0,terms),dot(p.row1,terms));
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
  const { rows, inputExponent, pixelExponent, projection, radius, mask, isJulia, sample, view } = scene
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
  if (aNorm <= 1.0001) return null
  const capacity = buddhabrotSparseCapacity(device)
  if (!(capacity > 0)) return null
  if (!pipelineCache.has(device)) {
    const module = device.createShaderModule({ code: source, label: 'Buddhabrot verified linear trajectories' })
    pipelineCache.set(device, device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } }))
  }
  const pipeline = await pipelineCache.get(device)
  if (stopped()) return null
  const uniforms = new Uint32Array(24)
  new Float32Array(uniforms.buffer).set([...rows[0], ...rows[1], aNorm, norm(2), radius, projection])
  new Float32Array(uniforms.buffer).set(view, 20)
  uniforms.set([inputExponent, pixelExponent, width, height, maxIter, mask, Number(isJulia), Number(mode === 'antibuddha')], 12)
  return prepareBuddhabrotSparseGpu(device, {
    pipeline, uniforms, capacity, width, inputWords: 2,
    coordinates: new Float32Array(capacity * 2),
    writeSample: (target, offset, rx, ry) => target.set(sample(rx, ry), offset),
  })
}
