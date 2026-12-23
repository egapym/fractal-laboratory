import { BUDDHA_GPU_STRIDE as STRIDE, BUDDHA_GPU_VISITS as VISITS, BUDDHA_GPU_VISITS_OVERFLOW as TOO_MANY_VISITS, buddhabrotSparseCapacity, prepareBuddhabrotSparseGpu } from './buddhabrotSparseGpu.mjs'

const BITS = 13
const BASE = 1 << BITS
const HALF = BASE >> 1
const HEADER = 10
const TIERS = [9, 11, 14] // 小数部 104、130、169 ビット。曖昧な標本だけ、次の桁数で計算し直す。
const devices = new WeakMap()

// 符号付き 13bit の各桁を i32 で畳み込み、下位から桁上げする。脱出半径の上限内なら
// 積和は i32 に収まる。CPU の切り捨て、下位桁の省略、c と初期値の量子化は誤差に含める。
function limbShader(digits, variant, firstIsParameter) {
  const n = digits, keys = Array.from({ length: n }, (_, k) => k)
  const builder = []
  const fold = variant.startsWith('burning_ship')
  const negative = variant === 'tricorn' || variant === 'burning_ship_conjugate'
  for (const k of keys) builder.push(
    'let c'+k+'=select(positions[lane+'+k+'u],pair('+2*n+'u,'+k+'u),cMask);',
    'var z'+k+'=select(pair('+4*n+'u,'+k+'u),positions[lane+'+k+'u],zMask);',
  )
  const initialise = builder.join('\n')
  builder.length = 0
  if (fold) {
    builder.push('var leading=z0;')
    for (const k of keys.slice(1)) builder.push('leading=select(leading,z'+k+',leading==vec2i(0));')
  }
  const sign = (negative ? -1 : 1)
  builder.push(fold ? 'let sign=select('+sign+','+(-sign)+',(leading.x^leading.y)<0);' : 'let sign='+sign+';')
  for (const k of keys) builder.push('let a'+k+'=vec2i(z'+k+'.x-z'+k+'.y,2*z'+k+'.x); let b'+k+'=vec2i(z'+k+'.x+z'+k+'.y,z'+k+'.y);')
  builder.push('var carry=vec2i(0);')
  for (let k=n;k>=0;k--) {
    const terms=keys.filter(i=>i<=k&&k-i<n).map(i=>'a'+i+'*b'+(k-i))
    builder.push('let pr'+k+'='+terms.join('+')+';')
    builder.push('let s'+k+'=carry'+(k<n?'+c'+k:'')+'+vec2i(pr'+k+'.x,pr'+k+'.y*sign);')
    if(k>0)builder.push('carry=(s'+k+'+vec2i('+HALF+'))>>vec2u('+BITS+');')
    if(k<n)builder.push('z'+k+'=s'+k+(k?'-carry*'+BASE:'')+';')
  }
  const advance = builder.join('\n')
  const limbs = keys.map(i=>'z'+i).join(',')
  const fraction = BITS * (digits - 1)
  // 169bit の誤差は f32 の正規範囲より小さい。反復中は 2^48 倍で持ち、
  // 物理座標と照合する時点で、アンダーフローしない保守的な下限を適用する。
  const errorShift = fraction > 134 ? 48 : 0
  const qEps = `0x1p-${fraction - 10 - errorShift}`
  return /* wgsl */ `
const L:u32=${n}u;
const ROUND:f32=${qEps};
const ROUND_RAW:f32=${errorShift ? '0x1p-120' : qEps};
fn physical(v:f32)->f32{return ${errorShift ? 'max(0x1p-120,v*0x1p-48*1.00001)' : 'v'};}
alias Limbs=array<vec2i,${n}>;
@group(0) @binding(0) var<storage,read> positions:array<vec2i>;
@group(0) @binding(1) var<storage,read> settings:array<u32>;
@group(0) @binding(2) var<storage,read_write> result:array<u32>;

fn pair(start:u32,k:u32)->vec2i{
  return vec2i(bitcast<i32>(settings[${HEADER}u+start+k]),bitcast<i32>(settings[${HEADER}u+start+L+k]));
}
fn difference(z:Limbs,start:vec2u)->vec2f{
  var carry=vec2i(0);
  var seen=vec2f(0);
  for(var k=L;k>0u;){
    k--;
    let edge=vec2i(bitcast<i32>(settings[start.x+k]),bitcast<i32>(settings[start.y+k]));
    let step=vec2i(z[k].x,-z[k].y)-edge+carry;
    carry=(step+vec2i(${HALF}))>>vec2u(${BITS});
    let limb=select(step-carry*${BASE},step,k==0u);
    seen=vec2f(limb)+seen*0x1p-13;
  }
  return seen;
}
// 脱出境界と画素境界では、f32 化する前に整数として差をとる。
fn normGap(z:Limbs)->f32{
  var carry=0;
  var seen=0.0;
  for(var k=L+1u;k>0u;){
    k--;
    var total=0;
    for(var i=0u;i<L&&i<=k;i++){
      if(k-i<L){
        let p=z[i]*z[k-i];
        total+=p.x+p.y;
      }
    }
    let s=carry+total-select(0,pair(6u*L,min(k,L-1u)).x,k<L);
    carry=(s+${HALF})>>${BITS}u;
    if(k<L){seen=f32(select(s-carry*${BASE},s,k==0u))+seen*0x1p-13;}
  }
  return seen;
}
fn pixel(z:Limbs,d:vec2f,error:f32,shape:vec2i)->vec2i{
  let scale=bitcast<f32>(settings[6]);
  let estimate=vec2f(shape)*0.5+d*scale;
  let quick=error*scale*1.00001+1e-6*(vec2f(1.0)+vec2f(shape)+abs(d*scale));
  if(any(estimate+quick<vec2f(0.0))||any(estimate-quick>=vec2f(shape))){return vec2i(-1);}
  let grids=vec2u(${HEADER}u+8u*L,${HEADER}u+(9u+u32(shape.x))*L);
  var cell=clamp(vec2i(floor(estimate)),vec2i(0),shape-1);
  var low=difference(z,grids+vec2u(cell)*L);
  var high=difference(z,grids+vec2u(cell+1)*L);
  let guard=error*1.00002+ROUND_RAW*0.02;
  let fix=select(select(vec2i(0),vec2i(1),high>vec2f(guard)),vec2i(-1),low<vec2f(-guard));
  if(any(cell+fix<vec2i(0))||any(cell+fix>=shape)){return vec2i(-1);}
  if(any(fix!=vec2i(0))){
    cell+=fix;
    low=difference(z,grids+vec2u(cell)*L);
    high=difference(z,grids+vec2u(cell+1)*L);
  }
  if(!all(low>vec2f(guard))||!all(high<vec2f(-guard))){return vec2i(-2);}
  return cell;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=arrayLength(&positions)/L){return;}
  let base=id.x*${STRIDE}u;
  result[base]=0xffffffffu;
  result[base+1u]=0u;
  let lane=id.x*L;
  let mask=settings[2];
  let cMask=vec2<bool>((mask&1u)!=0u,(mask&2u)!=0u);
  let zMask=vec2<bool>((mask&4u)!=0u,(mask&8u)!=0u);
  ${initialise}
  let radius=bitcast<f32>(settings[7]);
  let shape=vec2i(i32(settings[0]),i32(settings[1]));
  let julia=settings[3]!=0u;
  let anti=settings[4]!=0u;
  var error=ROUND;
  var count=0u;
  var shown=0u;
  var uncertain=false;
  for(var j=0u;j<=settings[5];j++){
    if(!(error<${0.025 * 2 ** errorShift})){return;}
    let p=vec2f(z0)+(vec2f(z1)+vec2f(z2)*0x1p-13)*0x1p-13;
    let q=dot(p,p);
    let magnitude=sqrt(q)*1.00001+3e-8;
    let orbitError=physical(error);
    let drift=(2.0*magnitude+orbitError)*error*1.00001;
    let orbitDrift=physical(drift);
    let approximate=q-radius;
    var escaped=approximate>0.0;
    if(abs(approximate)<=orbitDrift+1e-5*max(1.0,q)){
      let delta=normGap(Limbs(${limbs}));
      if(abs(delta)<=orbitDrift+2.0*ROUND_RAW){return;}
      escaped=delta>0.0;
    }
    if(escaped){
      if(anti){result[base]=0u;}
      else if(!uncertain){result[base+1u]=shown;result[base]=count;}
      return;
    }
    if(j!=0u||julia){
      if(!uncertain${firstIsParameter ? '&&j!=1u' : ''}){
        let z=Limbs(${limbs});
        let center=difference(z,vec2u(${HEADER}u,${HEADER}u+L));
        let px=pixel(z,center,orbitError,shape);
        if(px.x!=-1){
          if(px.x==-2||shown==${VISITS}u){
            if(px.x!=-2){result[base+1u]=${TOO_MANY_VISITS}u;}
            uncertain=true;
          }
          else {
            result[base+2u+2u*shown]=count;
            result[base+3u+2u*shown]=u32(px.y*shape.x+px.x);
            shown++;
          }
        }
      }
      count++;
    }
    if(j==settings[5]){break;}
    ${advance}
    error=(drift+ROUND)*1.00001;
  }
  if(!anti){result[base]=0u;}
  else if(!uncertain){result[base+1u]=shown;result[base]=count;}
}`
}

function pack(target, offset, stride, value, shift, digits) {
  let v = value >> shift
  for (let j = digits - 1; j > 0; j--) {
    const digit = BigInt.asIntN(BITS, v)
    target[offset + j * stride] = Number(digit)
    v = (v - digit) >> BigInt(BITS)
  }
  target[offset] = Number(v)
}

export async function prepareBuddhabrotLimbGpu(device, opts, scene, stopped) {
  const { width, height, mode, maxIter } = opts
  const { variant, precision, display, c, z0, mask, isJulia, radius, squareRadius, zoomScale, span,
    pixelScale, sample, firstPixel, digits } = scene
  const frac = BITS * (digits - 1)
  const inputLimit = 8n << BigInt(precision)
  if (stopped() || frac > precision || !(radius > 0 && radius <= 64) || zoomScale <= 0n ||
    ![...display, ...c, ...z0].every(v => v >= -inputLimit && v <= inputLimit)) return null
  const capacity = Math.min(buddhabrotSparseCapacity(device), Math.floor(device.limits.maxStorageBufferBindingSize / (8 * digits)),
    Math.floor(device.limits.maxBufferSize / (8 * digits)))
  if (!(capacity > 0)) return null
  const shift = BigInt(precision - frac)
  let cache = devices.get(device)
  if (!cache) devices.set(device, cache = new Map())
  const key = [digits, variant, Number(!!firstPixel)].join(':')
  if (!cache.has(key)) {
    const module = device.createShaderModule({ code: limbShader(digits, variant, !!firstPixel), label: 'Buddhabrot multi-limb certification' })
    cache.set(key,device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } }))
  }
  const pipeline = await cache.get(key)
  if (stopped()) return null
  const uniforms = new Int32Array(HEADER + (10 + width + height) * digits)
  uniforms.set([width, height, mask, Number(isJulia), Number(mode === 'antibuddha'), maxIter])
  new Float32Array(uniforms.buffer).set([pixelScale, radius * radius], 6)
  const radiusAtPrecision = squareRadius >> BigInt(precision)
  ;[...display, ...c, ...z0, radiusAtPrecision, 0n].forEach((v, j) =>
    pack(uniforms, HEADER + j * digits, 1, v, shift, digits))
  const denom = 2n * zoomScale
  // CPU と同じ矩形投影から、各画素境界を先に固定小数点化する。
  for (let axis = 0; axis < 2; axis++) {
    const size = axis ? height : width
    const start = HEADER + (axis ? 9 + width : 8) * digits
    for (let j = 0; j <= size; j++) {
      const num = BigInt(2 * j - size) * span
      const edge = display[axis] + num / denom - (num < 0n && num % denom !== 0n ? 1n : 0n)
      pack(uniforms, start + j * digits, 1, edge, shift, digits)
    }
  }
  return prepareBuddhabrotSparseGpu(device,{
    pipeline, uniforms, capacity, width, inputWords: 2 * digits,
    coordinates: new Int32Array(2 * digits * capacity),
    writeSample(target, offset, rx, ry) {
      const [x, y] = sample(rx, ry)
      pack(target, offset, 2, x, shift, digits)
      pack(target, offset + 1, 2, y, shift, digits)
    },
    leadingPixel: firstPixel,
    inputStop: stopped,
    capacityTag: TOO_MANY_VISITS,
  })
}

// 未確定の標本だけを同じ乱数・標本順で高い桁数へ渡す。最終の履歴には確定済みの結果を一度だけ返す。
export function refineBuddhabrotLimbGpu(primary, allocate, stopped, primaryDigits = 0) {
  const tiers = new Map()
  let disposed = false
  async function tier(digits) {
    if (!tiers.has(digits)) tiers.set(digits, allocate(digits).catch(error => {
      if (!stopped()) console.warn('Buddhabrot multi-limb WebGPU:', error)
      return null
    }))
    return tiers.get(digits)
  }
  return {
    capacity: primary.capacity,
    sparse: Math.max(primary.sparse, VISITS + 1),
    dispose() {
      if (disposed) return
      disposed = true
      primary.dispose()
      for (const item of tiers.values()) void item.then(batch => batch?.dispose())
    },
    async compute(count, random) {
      const first = await primary.compute(count, random)
      if (disposed || stopped()) return first
      let pending = []
      // 確定済みの可視点だけで転送容量を超えた軌道は、桁数を増やしても返せない。
      for (let i = 0; i < count; i++)
        if (first.needsFallback(i) && !first.exceedsCapacity(i)) pending.push(i)
      if (!pending.length) return first
      const route = new Int32Array(count)
      const at = new Int32Array(count)
      const reads = [first]
      for (const digits of TIERS) {
        if (digits <= primaryDigits) continue
        if (!pending.length || disposed || stopped()) break
        const batch = await tier(digits)
        if (!batch || disposed || stopped()) break
        const next = []
        for (let start = 0; start < pending.length && !disposed && !stopped();) {
          const size = Math.min(pending.length - start, batch.capacity)
          const block = pending.slice(start, start + size)
          let read
          try {
            read = await batch.compute(size, j => random(block[j]))
          } catch (error) {
            // 上位段が失敗しても、下位段がすでに確定した軌道は捨てない。
            if (!stopped()) console.warn('Buddhabrot multi-limb WebGPU:', error)
            break
          }
          if (disposed || stopped()) break
          reads.push(read)
          for (let j = 0; j < size; j++) {
            const sample = block[j]
            if (read.needsFallback(j)) {
              if (!read.exceedsCapacity(j)) next.push(sample)
            } else {
              route[sample] = reads.length - 1
              at[sample] = j
            }
          }
          start += size
        }
        pending = next
      }
      return (points, i, visible) => route[i] ? reads[route[i]](points, at[i], visible) : first(points, i, visible)
    },
  }
}
