import { BUDDHA_GPU_STRIDE as STRIDE, BUDDHA_GPU_VISITS as VISITS, BUDDHA_GPU_VISITS_OVERFLOW as TOO_MANY_VISITS, buddhabrotSparseCapacity, prepareBuddhabrotSparseGpu } from './buddhabrotSparseGpu.mjs'
import { FIXED48_WGSL } from './fixed48Wgsl.mjs'

const pipelines = new WeakMap()

function shader(variant, firstRaster) {
  const imagProduct = variant.startsWith('burning_ship') ? 'mul(magnitude(x),magnitude(y))' : 'mul(x,y)'
  const negativeImag = variant === 'tricorn' || variant === 'burning_ship_conjugate'
  return FIXED48_WGSL + `
@group(0) @binding(0) var<storage,read> positions:array<vec4u>;
@group(0) @binding(1) var<storage,read> settings:array<u32>;
@group(0) @binding(2) var<storage,read_write> result:array<u32>;

fn signedFloat(x: vec2u) -> f32 {
  let m=magnitude(x);
  let f=f32(m.y)*0x1p-16 + f32(m.x)*0x1p-48;
  return select(f,-f,negative(x));
}
fn pixel(delta:vec2u, size:u32, scale:f32, error:f32) -> i32 {
  let distance=signedFloat(delta)*scale;
  let u=f32(size)*0.5+distance;
  let margin=(error+2e-14)*scale*1.00001+1e-6*(1.0+abs(distance)+f32(size));
  let left=u-margin;
  let right=u+margin;
  if(right<0.0||left>=f32(size)){return -1;}
  let cell=floor(left);
  if(left<0.0||right>=f32(size)||floor(right)!=cell){return -2;}
  return i32(cell);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u) {
  if(id.x>=arrayLength(&positions)){return;}
  let base=id.x*${STRIDE}u;
  result[base]=0xffffffffu;
  result[base+1u]=0u;
  let xy=positions[id.x];
  if(xy.w==0x7fffffffu){return;}
  let components=settings[15];
  let anti=settings[16]!=0u;
  let julia=settings[17]!=0u;
  let maxIter=settings[18];
  let width=settings[12];let height=settings[13];
  let scale=bitcast<f32>(settings[14]);
  let escapeMargin=bitcast<f32>(settings[21]);
  let cr=select(xy.xy,vec2u(settings[4],settings[5]),(components&1u)!=0u);
  let ci=select(xy.zw,vec2u(settings[6],settings[7]),(components&2u)!=0u);
  var x=select(vec2u(settings[8],settings[9]),xy.xy,(components&4u)!=0u);
  var y=select(vec2u(settings[10],settings[11]),xy.zw,(components&8u)!=0u);
  var error=2e-14;
  var count=0u;
  var shown=0u;
  var uncertainPixel=false;
  for(var n=0u;n<=maxIter;n++){
    if(error>0.025){return;}
    // 脱出直後の大きな座標を二乗し、48ビット固定小数点の整数部をあふれさせない。
    if(max(abs(signedFloat(x)),abs(signedFloat(y)))>65.0){
      if(anti){result[base]=0u;}
      else if(!uncertainPixel){result[base+1u]=shown;result[base]=count;}
      return;
    }
    let xx=mul(x,x);let yy=mul(y,y);
    let q=add(xx,yy);
    // 近似軌道全体の誤差半径。二乗・折り返し、整数部の丸め、CPUの切り捨ても覆う。
    let z=sqrt(max(0.0,signedFloat(q))+1e-13)*1.00001;
    let drift=(2.0*z+error)*error*1.00001;
    let diff=signedFloat(add(q,neg(vec2u(settings[19],settings[20]))));
    if(abs(diff)<=drift+escapeMargin){return;}
    if(diff>0.0){
      if(anti){result[base]=0u;}
      else if(!uncertainPixel){result[base+1u]=shown;result[base]=count;}
      return;
    }
    if(n!=0u||julia){
      if(!uncertainPixel${firstRaster ? '&&n!=1u' : ''}){
        let u=pixel(add(x,neg(vec2u(settings[0],settings[1]))),width,scale,error);
        let v=pixel(neg(add(y,vec2u(settings[2],settings[3]))),height,scale,error);
        if(u!=-1&&v!=-1){
          if(u==-2||v==-2||shown==${VISITS}u){
            if(u>=0&&v>=0){result[base+1u]=${TOO_MANY_VISITS}u;}
            uncertainPixel=true;
          }
          else {
            // 画面外の点は転送せず、バンド用の元のステップ番号だけを残す。
            result[base+2u+shown*2u]=count;
            result[base+3u+shown*2u]=u32(v)*width+u32(u);
            shown++;
          }
        }
      }
      count++;
    }
    if(n==maxIter){break;}
    let cross=${imagProduct};
    let twice=add(cross,cross);
    y=add(${negativeImag ? 'neg(twice)' : 'twice'},ci);
    x=add(add(xx,neg(yy)),cr);
    error=(drift+5e-14)*1.00001;
  }
  if(!anti){result[base]=0u;}
  else if(!uncertainPixel){result[base+1u]=shown;result[base]=count;}
}`
}

function fixed(input, offset, value) {
  const bits = Math.round(value * 2 ** 48)
  input[offset] = bits >>> 0
  input[offset + 1] = Math.floor(bits / 2 ** 32)
}

export async function prepareBuddhabrotDeepQuadraticGpu(device, opts, scene, shouldStop) {
  const { variant, display, c, z0, mask, pixelScale, radius, isJulia, sample, firstRaster } = scene
  const { mode, width, height, maxIter } = opts
  if (shouldStop() || !variant || radius > 64 || !(radius > 0) ||
    !(pixelScale > 0 && pixelScale <= (firstRaster ? 2 ** 90 : 2 ** 38)) || maxIter > 100000 ||
    width > 32768 || height > 32768 || ![...display, ...c, ...z0].every(x => Number.isFinite(x) && Math.abs(x) <= 8)) return null
  const capacity = buddhabrotSparseCapacity(device)
  if (!(capacity > 0)) return null
  let cache = pipelines.get(device)
  if (!cache) pipelines.set(device, cache = new Map())
  const key = firstRaster ? variant + '-first-raster' : variant
  if (!cache.has(key)) {
    const module = device.createShaderModule({ code: shader(variant, firstRaster), label: 'Buddhabrot verified fixed-point trajectories' })
    cache.set(key, device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } }))
  }
  const pipeline = await cache.get(key)
  if (shouldStop()) return null

  const uniforms = new Uint32Array(22)
  ;[...display, ...c, ...z0].forEach((v, i) => fixed(uniforms, i * 2, v))
  uniforms.set([width, height, 0, mask, Number(mode === 'antibuddha'), Number(isJulia), maxIter], 12)
  const floats = new Float32Array(uniforms.buffer)
  floats[14] = pixelScale
  // 2^48 の整数化、半径値の変換・二乗、および途中の丸めを考慮する。
  floats[21] = 1e-13 + 8 * Number.EPSILON * radius * radius
  fixed(uniforms, 19, radius * radius)
  return prepareBuddhabrotSparseGpu(device, {
    pipeline, uniforms, capacity, width, inputWords: 4, capacityTag: TOO_MANY_VISITS,
    coordinates: new Uint32Array(capacity * 4),
    writeSample(target, offset, rx, ry) {
      const [x, y] = sample(rx, ry)
      if (!(Math.abs(x) <= 8 && Math.abs(y) <= 8)) {
        target[offset + 3] = 0x7fffffff
        return
      }
      fixed(target, offset, x)
      fixed(target, offset + 2, y)
    },
    leadingPixel: firstRaster ? (rx, ry) => {
      const u = rx * width, v = ry * height
      const x = Math.floor(u), y = Math.floor(v)
      // 32 ビット標本で整数でない位置は、192 ビット以上の座標丸めでは隣の画素に移らない。
      return x === u || y === v ? null : y * width + x
    } : null,
  })
}
