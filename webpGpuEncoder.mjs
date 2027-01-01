// 反復の計算結果の配色と可逆 WebP の符号化を GPU で行い、完成したビット列だけを読み戻す。
// 画像の形式は webpEncoder.mjs と同じ。画素を BAND 個ずつの帯に分けて並列に書き、最後に一本へつなぐ。
// 色のキャッシュは前の画素に依存するので、各帯は直前の PRIMED 画素を先に読み、それより前に入った色は使わない。
// 接頭符号は、直前に作った画像の出現回数から CPU で作る。絵が変わって符号が合わなくなったら、その画像の出現回数で書き直す。
import { FIRST_CACHED, frameWebp, HASH, LITERALS, prefixTables } from './webpEncoder.mjs'

const CACHE_BITS = 8, BAND = 64, PRIMED = 256
// 予測方式と符号の組を決める区画の幅（2 の冪）。
const TILE_BITS = 4
// 1 画素の残差の大きさ（ビット）が順にこれを超えた区画で、符号の組を替える。最後を超える荒い区画では、隣から予測しても
// 縮まないので、色をそのまま書く。同じ色が繰り返し現れる分だけ、キャッシュで短くなる。
const LEVELS = [3, 7, 10], GROUPS = LEVELS.length + 1
// 符号が合わないために、これより長くなった画像は書き直す。
const SLACK = 1.03
// 前の画像に合わせた符号は、長さが理論上の最短のこの倍率に収まる間は使い続ける。
const FITTED = 1.01
// 出現回数を数える帯の間隔。
const COUNTED = 8
// これより短い連続は、画素ごとに書く。
const LEAST_RUN = 8
const REDS = FIRST_CACHED + (1 << CACHE_BITS), BLUES = REDS + LITERALS, CODES = BLUES + LITERALS
// 出力の先頭に、総ビット数、決まっていない画素の数、反復の番号の最小の反転、最大を置く。続きは出現回数、区画、ビット列。
const HEAD = 4, TILES = HEAD + GROUPS * CODES
// 1 画素は最長でも 45 ビット。
const STRIDE = Math.ceil((45 * BAND) / 32) + 1
// 配色で一つのレーンが受け持つ、続いた画素の数。
const SPAN = 16
// 帯の位置の累積和を分担するレーンの数。
const SUMS = 256
const LANES = 64, ROW_LANES = 65535 * LANES
// 作る色の範囲の初めの値と、直前の画像の範囲に足す余裕、一度に作る上限。
const FIRST_RANGE = 4096, RANGE_MARGIN = 256, MAX_RANGE = 2 ** 16
// 決まらない画素のある画像が続くときに、GPU での符号化を休む枚数の上限。
const MAX_REST = 16

const SHADER = `
struct Params{w:u32,h:u32,columns:u32,bands:u32,tiles:u32,residuals:u32,sizes:u32,body:u32,bits:u32,scale:f32,blend:u32,first:u32,last:u32}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> source:array<u32>;
@group(0) @binding(2) var<storage,read> colors:array<u32>;
@group(0) @binding(3) var<storage,read> codes:array<u32>;
@group(0) @binding(4) var<storage,read_write> work:array<u32>;
@group(0) @binding(5) var<storage,read_write> result:array<atomic<u32>>;

// 不透明な色 base に、over を不透明度 alpha で重ねる。palette.js の blendColor と同じ丸めにする。
fn blendColor(base:u32,over:u32,alpha:u32)->u32{
  let rest=255u-alpha; let m=0xff00ffu;
  let a=(over&m)*alpha+0x800080u; let b=(base&m)*rest+0x800080u;
  let c=((over>>8u)&m)*alpha+0x800080u; let d=((base>>8u)&m)*rest+0x800080u;
  return (((a+((a>>8u)&m))>>8u)&m)+(((b+((b>>8u)&m))>>8u)&m)+((c+((c>>8u)&m))&0xff00ff00u)+((d+((d>>8u)&m))&0xff00ff00u);
}

// colors は、集合の内側の 2 色の後に、番号 first から last までの色を並べた表。
@compute @workgroup_size(${LANES}) fn paint(@builtin(global_invocation_id) id:vec3u){
  let start=(id.x+id.y*${ROW_LANES}u)*${SPAN}u; let end=min(p.w*p.h,start+${SPAN}u);
  var missing=0u; var flipped=0u; var highest=0u;
  for(var i=start;i<end;i++){
    let word=source[i]; let value=word&((1u<<p.bits)-1u);
    if(value<4u){missing+=u32(word==0u);work[i]=colors[max(value,2u)-2u];continue;}
    flipped=max(flipped,~value); highest=max(highest,value);
    if(value<p.first||value>=p.last){continue;}
    let base=colors[2u+value-p.first];
    if(p.blend==0u){work[i]=base;continue;}
    work[i]=blendColor(base,colors[3u+value-p.first],u32(round(f32(word>>(p.bits+2u))*p.scale)));
  }
  if(missing>0u){atomicAdd(&result[1],missing);}
  if(highest>0u){atomicMax(&result[2],flipped);atomicMax(&result[3],highest);}
}

// 軌道の集計値から色を求める。colors は palette.js の trapColorTable が作る設定。式は makeOrbitTrapColorFn と同じ。
fn setting(i:u32)->f32{return bitcast<f32>(colors[i]);}
fn mixed(at0:u32,amount:f32)->vec3f{
  let a=vec3f(setting(at0),setting(at0+1u),setting(at0+2u)); let b=vec3f(setting(at0+3u),setting(at0+4u),setting(at0+5u));
  return a+(b-a)*amount;
}
// 積の端数を補って、周回の小数部を求める。
fn turned(value:f32,rest:f32,cycles:f32)->f32{let t=value*cycles;return fract(fract(t)+(fma(value,cycles,-t)+rest*cycles));}
fn trapColor(value:f32)->vec3f{
  let cycles=setting(2u);
  if(colors[0]<2u){
    let d=max(value,0.0); let root=sqrt(d);
    let turn=6.283185307179586*turned(root,select(0.0,fma(-root,root,d)/(2.0*root),root>0.0),cycles);
    if(colors[0]==1u){return mixed(6u,(1.0-cos(turn))*0.5);}
    return (vec3f(-cos(turn),cos(turn-2.356194490192345),sin(turn))+1.0)*127.5;
  }
  if(colors[0]==2u){
    let count=floor(value); let hue=fract((count-6.0*floor(count/6.0))/6.0+setting(3u)); let light=(value-count)*setting(5u)*1.5;
    let wave=clamp(abs((vec3f(0,4,2)+6.0*hue)%vec3f(6)-3.0)-1.0,vec3f(0),vec3f(1));
    return (light+setting(4u)*(wave-0.5)*(1.0-abs(2.0*light-1.0)))*255.0;
  }
  let light=1.0-2.0*abs(turned(value,0.0,cycles)-0.5);
  if(light<0.5){return mixed(6u,light*2.0);}
  return mixed(9u,light*2.0-1.0);
}
@compute @workgroup_size(${LANES}) fn paintTrap(@builtin(global_invocation_id) id:vec3u){
  let start=(id.x+id.y*${ROW_LANES}u)*${SPAN}u; let end=min(p.w*p.h,start+${SPAN}u);
  var missing=0u;
  for(var i=start;i<end;i++){
    let word=source[2u*i]; let value=bitcast<f32>(source[2u*i+1u]);
    if((word&((1u<<p.bits)-1u))<4u||(colors[0]==2u&&value==0.0)){missing+=u32(word==0u);work[i]=colors[1];continue;}
    // 何周もした値は、単精度では小数部が決まらない。
    if(!(abs(value)<${2 ** 20}.0)){missing++;continue;}
    let color=vec3u(clamp(floor(trapColor(value)+0.5),vec3f(0),vec3f(255)));
    work[i]=0xff000000u|color.r|(color.g<<8u)|(color.b<<16u);
  }
  if(missing>0u){atomicAdd(&result[1],missing);}
}

fn subtract(a:u32,b:u32)->u32{return ((a|0x80808080u)-(b&0x7f7f7f7fu))^((a^~b)&0x80808080u);}
fn average(a:u32,b:u32)->u32{return (a&b)+(((a^b)&0xfefefefeu)>>1u);}
fn signed(v:u32,at:u32)->i32{return extractBits(i32(v),at,8u);}
fn weight(v:u32)->f32{
  let l=log2(1.0+vec3f(abs(vec3i(signed(v,0u),signed(v,8u),signed(v,16u)))));
  return l.x+l.y+l.z;
}
fn guess(mode:u32,l:u32,t:u32)->u32{if(mode==0u){return 0xff000000u;}if(mode==1u){return l;}if(mode==2u){return t;}return average(l,t);}

// 区画の一部の行から、予測方式と、緑の残差に比例して赤と青から引く係数を選ぶ。一つの区画を一組のレーンで分担する。
var<workgroup> costs:array<vec4f,${LANES}>;
var<workgroup> slopes:array<vec3i,${LANES}>;
var<workgroup> picked:u32;
// 4 行おきに調べるので、区画の画素はレーンの数と同じになる。
@compute @workgroup_size(${LANES}) fn choose(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
  let tile=id.x+id.y*65535u; if(tile>=p.residuals-p.tiles){return;}
  let x=((tile%p.columns)<<${TILE_BITS}u)+(lane&${(1 << TILE_BITS) - 1}u); let y=((tile/p.columns)<<${TILE_BITS}u)+2u+(lane>>${TILE_BITS}u)*4u;
  let inside=x>0u&&x<p.w&&y<p.h; let i=select(p.w,y*p.w+x,inside);
  let v=work[i]; let l=work[i-1u]; let t=work[i-p.w];
  costs[lane]=select(vec4f(),vec4f(weight(subtract(v,l)),weight(subtract(v,t)),weight(subtract(v,average(l,t))),1.0),inside);
  workgroupBarrier();
  if(lane==0u){
    var cost=vec4f();
    for(var k=0u;k<${LANES}u;k++){cost+=costs[k];}
    let least=min(cost.x,min(cost.y,cost.z))/max(cost.w,1.0);
    let group=${LEVELS.map((level) => `u32(least>${level}.0)`).join('+')};
    picked=(group<<24u)|select(select(select(2u,1u,cost.x<cost.y),7u,cost.z<=cost.x&&cost.z<=cost.y),0u,group==${GROUPS - 1}u);
  }
  let mode=workgroupUniformLoad(&picked);
  let d=subtract(v,guess(mode&255u,l,t)); let g=signed(d,8u);
  slopes[lane]=select(vec3i(),g*vec3i(g,signed(d,0u),signed(d,16u)),inside&&(mode&255u)>0u);
  workgroupBarrier();
  if(lane>0u){return;}
  var slope=vec3i();
  for(var k=0u;k<${LANES}u;k++){slope+=slopes[k];}
  let fit=vec2i(clamp(round(32.0*vec2f(slope.yz)/f32(max(slope.x,1))),vec2f(-128),vec2f(127)));
  let chosen=mode|((u32(fit.x)&255u)<<8u)|((u32(fit.y)&255u)<<16u);
  work[p.tiles+tile]=chosen;
  atomicStore(&result[${TILES}u+tile],chosen);
}

@compute @workgroup_size(${LANES}) fn predict(@builtin(global_invocation_id) id:vec3u){
  let i=id.x+id.y*${ROW_LANES}u; if(i>=p.w*p.h){return;}
  let x=i%p.w; let y=i/p.w; let tile=work[p.tiles+(y>>${TILE_BITS}u)*p.columns+(x>>${TILE_BITS}u)];
  // 上端は左、左端は上から予測する。左上だけは黒とする。
  var guessed=0xff000000u;
  if(y==0u){if(x>0u){guessed=work[i-1u];}}else if(x==0u){guessed=work[i-p.w];}else{guessed=guess(tile&255u,work[i-1u],work[i-p.w]);}
  let v=subtract(work[i],guessed); let g=signed(v,8u);
  // 残差の空いた上位 8 ビットに、符号の組の番号を入れておく。
  work[p.residuals+i]=(tile&0xff000000u)|(((v-u32((signed(tile,8u)*g)>>5u))&255u)<<16u)|(v&0xff00u)|(((v>>16u)-u32((signed(tile,16u)*g)>>5u))&255u);
}

// 残差は 24 ビットなので、上位に印を付ければ、初めの 0 とは一致しない。
const FULL=0x1000000u;
const COLOR=0xffffffu;
var<private> cache:array<u32,${1 << CACHE_BITS}>;
var<private> pending:u32;
var<private> filled:u32;
var<private> at:u32;
fn put(code:u32,size:u32){
  if(size==0u){return;}
  pending|=code<<filled; filled+=size;
  if(filled>=32u){work[at]=pending;at++;filled-=32u;pending=select(code>>(size-filled),0u,filled==0u);}
}
fn slotsOf(v:vec4u)->vec4u{return (v*${HASH}u)>>vec4u(${32 - CACHE_BITS}u);}
@compute @workgroup_size(${LANES / 2}) fn write(@builtin(global_invocation_id) id:vec3u){
  // 出現回数を数える帯は手間が多いので、同じレーン群に集める。
  let groups=(p.bands+${COUNTED - 1}u)/${COUNTED}u; let band=(id.x%groups)*${COUNTED}u+id.x/groups;
  if(id.x>=groups*${COUNTED}u||band>=p.bands){return;}
  let counted=id.x<groups; let start=band*${BAND}u; let end=min(p.w*p.h,start+${BAND}u);
  let begin=p.body+band*${STRIDE}u;
  pending=0u; filled=0u; at=begin;
  var last=0xffffffffu;
  if(start>0u){
    // 帯の長さは 4 の倍数なので、4 画素ずつ読める。
    for(var i=start-min(start,${PRIMED}u);i<start;i+=4u){
      let base=p.residuals+i; let v=vec4u(work[base],work[base+1u],work[base+2u],work[base+3u])&vec4u(COLOR); let slot=slotsOf(v); let marked=v|vec4u(FULL);
      cache[slot.x]=marked.x;cache[slot.y]=marked.y;cache[slot.z]=marked.z;cache[slot.w]=marked.w;
    }
    last=work[p.residuals+start-1u]&COLOR;
  }
  var i=start;
  loop{
    if(i>=end){break;}
    let base=p.residuals+i; let count=min(4u,end-i);
    let word=vec4u(work[base],work[base+1u],work[base+2u],work[base+3u]); let v=word&vec4u(COLOR); let group=(word>>vec4u(24u))*${CODES}u;
    if(v.x==last&&i+${LEAST_RUN}u<=end){
      var run=1u; while(i+run<end&&(work[base+run]&COLOR)==v.x){run++;}
      if(run>=${LEAST_RUN}u){
        i+=run;
        let high=firstLeadingBit(run-1u); let extra=high-1u; let symbol=group.x+${LITERALS}u+2u*high+(((run-1u)>>extra)&1u); let code=codes[symbol]; let size=code&15u;
        put((code>>4u)|(((run-1u)&((1u<<extra)-1u))<<size),size+extra);
        if(counted){atomicAdd(&result[${HEAD}u+symbol],1u);}
        continue;
      }
    }
    let slot=slotsOf(v); let marked=v|vec4u(FULL);
    let known=vec4u(cache[slot.x],cache[slot.y],cache[slot.z],cache[slot.w]);
    // まとめて読んだ 4 画素の間で同じ場所に入る色は、後の画素が前の画素の色を見る。
    var hit=known==marked;
    hit.y=select(hit.y,v.y==v.x,slot.y==slot.x);
    hit.z=select(select(hit.z,v.z==v.x,slot.z==slot.x),v.z==v.y,slot.z==slot.y);
    hit.w=select(select(select(hit.w,v.w==v.x,slot.w==slot.x),v.w==v.y,slot.w==slot.y),v.w==v.z,slot.w==slot.z);
    if(count==4u){cache[slot.x]=marked.x;cache[slot.y]=marked.y;cache[slot.z]=marked.z;cache[slot.w]=marked.w;}
    let symbol=group+select((v>>vec4u(8u))&vec4u(255u),vec4u(${FIRST_CACHED}u)+slot,hit);
    let green=vec4u(codes[symbol.x],codes[symbol.y],codes[symbol.z],codes[symbol.w]);
    var red=vec4u(); var blue=vec4u();
    let r=group+${REDS}u+(v>>vec4u(16u)); let b=group+${BLUES}u+(v&vec4u(255u));
    if(!all(hit)){
      red=select(vec4u(codes[r.x],codes[r.y],codes[r.z],codes[r.w]),vec4u(),hit);
      blue=select(vec4u(codes[b.x],codes[b.y],codes[b.z],codes[b.w]),vec4u(),hit);
    }
    let size=green&vec4u(15u); let pair=(green>>vec4u(4u))|((red>>vec4u(4u))<<size); let width=size+(red&vec4u(15u));
    for(var k=0u;k<count;k++){
      put(pair[k],width[k]); put(blue[k]>>4u,blue[k]&15u);
      if(counted){
        atomicAdd(&result[${HEAD}u+symbol[k]],1u);
        if(!hit[k]){atomicAdd(&result[${HEAD}u+r[k]],1u);atomicAdd(&result[${HEAD}u+b[k]],1u);}
      }
    }
    i+=count; last=v[count-1u];
  }
  work[p.sizes+band]=(at-begin)*32u+filled;
  if(filled>0u){work[at]=pending;}
}

// 各帯の書き始めのビットの位置を、長さの累積和で求める。
var<workgroup> sums:array<u32,${SUMS}>;
@compute @workgroup_size(${SUMS}) fn place(@builtin(local_invocation_index) lane:u32){
  let share=(p.bands+${SUMS - 1}u)/${SUMS}u; let start=p.sizes+min(p.bands,lane*share); let end=p.sizes+min(p.bands,(lane+1u)*share);
  var total=0u;
  for(var i=start;i<end;i++){total+=work[i];}
  sums[lane]=total;
  workgroupBarrier();
  if(lane==0u){var before=0u;for(var i=0u;i<${SUMS}u;i++){let own=sums[i];sums[i]=before;before+=own;}atomicStore(&result[0],before);}
  workgroupBarrier();
  total=sums[lane];
  for(var i=start;i<end;i++){work[p.bands+i]=total;total+=work[i];}
}

@compute @workgroup_size(${LANES / 2}) fn connect(@builtin(global_invocation_id) id:vec3u){
  let band=id.x; if(band>=p.bands){return;}
  let count=(work[p.sizes+band]+31u)/32u; let position=work[p.sizes+p.bands+band]; let shift=position&31u;
  let start=p.body+band*${STRIDE}u; let to=${TILES}u+p.residuals-p.tiles+(position>>5u);
  for(var i=0u;i<count;i++){
    let v=work[start+i];
    atomicOr(&result[to+i],v<<shift);
    if(shift>0u){let rest=v>>(32u-shift);if(rest!=0u){atomicOr(&result[to+i+1u],rest);}}
  }
}`
const STAGES = ['paint', 'choose', 'predict', 'write', 'place', 'connect', 'paintTrap'], WRITE = STAGES.indexOf('write')

const NO_COLORS = new Uint32Array(4)

// 出現回数 counts の記号を表の符号で書いた長さ size と、それが理論上の最短の何倍かを表す ratio。
function excess(counts, { packed }) {
  let size = 0, bound = 0
  for (const [start, end] of [[0, REDS], [REDS, BLUES], [BLUES, CODES]]) {
    let total = 0, sum = 0
    for (let i = start; i < end; i++) {
      const count = counts[i]
      if (!count) continue
      total += count
      sum += count * Math.log2(count)
      size += count * (packed[i] & 15)
    }
    // どの記号にも 1 ビットは要る。含めないと、ほぼ一色の画像で比べられない。
    if (total) bound += Math.max(total, total * Math.log2(total) - sum)
  }
  return { size, ratio: size / Math.max(bound, 1) }
}

const kernels = new WeakMap()
function kernelFor(device) {
  if (!kernels.has(device)) {
    const types = ['uniform', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'storage']
    const layout = device.createBindGroupLayout({
      entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
    })
    const module = device.createShaderModule({ code: SHADER }), whole = device.createPipelineLayout({ bindGroupLayouts: [layout] })
    const compiling = Promise.all(STAGES.map((entryPoint) => device.createComputePipelineAsync({ layout: whole, compute: { module, entryPoint } })))
    kernels.set(device, compiling.then((pipelines) => ({ layout, pipelines })))
  }
  return kernels.get(device)
}

/** 最初の画像を待たせないように、コンパイルを先に始める。 */
export const warmWebpEncoder = (device) => void kernelFor(device).catch(() => {})

/** 同じ大きさの画像を続けて符号化する。 */
export class WebpGpuEncoder {
  constructor(device, width, height) {
    Object.assign(this, { device, width, height })
    const count = width * height, size = 1 << TILE_BITS
    this.columns = Math.ceil(width / size)
    this.tiles = this.columns * Math.ceil(height / size)
    this.bands = Math.ceil(count / BAND)
    // 作業領域は、色、区画、残差、帯の長さと位置、帯ごとのビット列の順に並べる。
    this.residuals = count + this.tiles
    this.sizes = this.residuals + count
    this.body = this.sizes + 2 * this.bands
    this.head = TILES + this.tiles
    this.lengths = { work: 4 * (this.body + STRIDE * this.bands), result: 4 * (this.head + STRIDE * this.bands + 1) }
    this.usable = this.lengths.work <= Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize)
    this.first = 4
    this.last = FIRST_RANGE
    this.rest = 0
    this.pause = 1
    this.expected = count
    // 初回のコンパイルを、画像の計算と並行して進める。
    this.kernel = this.usable ? kernelFor(device) : null
    this.kernel?.catch(() => {})
  }

  allocate() {
    const { UNIFORM, STORAGE, COPY_DST, COPY_SRC } = GPUBufferUsage, make = (size, usage) => this.device.createBuffer({ size, usage })
    this.params = make(64, UNIFORM | COPY_DST)
    this.codes = make(4 * GROUPS * CODES, STORAGE | COPY_DST)
    this.work = make(this.lengths.work, STORAGE | COPY_DST | COPY_SRC)
    this.result = make(this.lengths.result, STORAGE | COPY_SRC | COPY_DST)
    // 配色を省くときに、計算結果の代わりにつなぐ。
    this.unused = make(16, STORAGE)
    this.setCodes(null)
  }

  // 出現回数に合わせて符号の組を作り直す。前の符号で書いた長さが、合わせた符号の何倍になるかを返す。
  setCodes(counts) {
    const { tables } = this
    let used = 0, least = 0
    this.tables = Array.from({ length: GROUPS }, (_, k) => {
      const own = counts?.subarray(k * CODES, (k + 1) * CODES), before = tables?.[k]
      const now = before && excess(own, before)
      // 使わなかった組と、まだよく合う組は、作り直さない。
      if (now && !(now.ratio > FITTED)) {
        used += now.size
        least += now.size
        return before
      }
      const table = prefixTables(own ?? null, CACHE_BITS)
      if (now) {
        used += now.size
        least += excess(own, table).size
      }
      this.device.queue.writeBuffer(this.codes, 4 * k * CODES, table.packed)
      return table
    })
    return least ? used / least : 1
  }

  // 足りないときだけ、余裕を付けて作り直す。
  grow(name, size, usage) {
    if (!(this[name]?.size >= size)) {
      this[name]?.destroy()
      this[name] = this.device.createBuffer({ size: 4 * Math.ceil((1.25 * size) / 4), usage })
    }
    return this[name]
  }

  /**
   * 反復の番号（bits ビット）、象限（2 ビット）、滑らかさ（0〜levels）を詰めた画素の並びを画像にする。
   * colorsFor は、番号の範囲を受け取り、集合の内側の 2 色と範囲の色を並べた RGBA を返す。
   * @returns {Promise<Blob | null>} 値の決まっていない画素が残る場合と、GPU で扱えない場合は null
   */
  async encode(source, { bits, levels, smooth }, colorsFor) {
    if (!this.usable || this.rest-- > 0) return null
    const { layout, pipelines } = await this.kernel
    if (!this.result) this.allocate()
    for (;;) {
      const { first, last } = this
      if (last - first > MAX_RANGE) return null
      const { missing, lowest, highest, blob } = await this.run(layout, pipelines, source, { bits, levels, smooth, first, last }, colorsFor(first, last))
      if (highest) {
        const margin = Math.max(RANGE_MARGIN, (highest - lowest) >> 1)
        this.first = Math.max(4, lowest - margin)
        this.last = highest + margin
      }
      if (missing) {
        this.rest = this.pause
        this.pause = Math.min(MAX_REST, 2 * this.pause)
        return null
      }
      this.pause = 1
      // 色の範囲を外れた画素があるか、ビット列が見込みより長いか、符号が合わなければ、分かった範囲と長さと符号でやり直す。
      if (blob && (!highest || (lowest >= first && highest < last))) return blob
    }
  }

  /** 軌道の集計結果（反復の番号などの語と、集計値の組）の並びを画像にする。colors は配色の設定。 */
  async encodeTraps(source, { bits }, colors) {
    if (!this.usable || this.rest-- > 0) return null
    const { layout, pipelines } = await this.kernel
    if (!this.result) this.allocate()
    for (;;) {
      const { missing, blob } = await this.run(layout, [pipelines[6], ...pipelines.slice(1, 6)], source, { bits, levels: 1, smooth: false, first: 0, last: 0 }, colors)
      if (missing) {
        this.rest = this.pause
        this.pause = Math.min(MAX_REST, 2 * this.pause)
        return null
      }
      this.pause = 1
      if (blob) return blob
    }
  }

  /** 配色の済んだ不透明な RGBA の画素を画像にする。GPU で扱えない場合は null。 */
  async encodePixels(pixels) {
    if (!this.usable) return null
    const { layout, pipelines } = await this.kernel
    if (!this.result) this.allocate()
    for (;;) {
      this.device.queue.writeBuffer(this.work, 0, pixels)
      const { blob } = await this.run(layout, pipelines, this.unused, { bits: 0, levels: 1, smooth: false, first: 0, last: 0 }, NO_COLORS, 1)
      if (blob) return blob
    }
  }

  async run(layout, pipelines, source, { bits, levels, smooth, first, last }, colors, skipped = 0) {
    const { device, width, height, result } = this, { STORAGE, COPY_DST, MAP_READ } = GPUBufferUsage
    const table = this.grow('table', colors.byteLength, STORAGE | COPY_DST), { tables } = this
    const read = this.grow('read', Math.min(4 * (this.head + this.expected), this.lengths.result), COPY_DST | MAP_READ)
    const params = new Uint32Array([width, height, this.columns, this.bands, width * height, this.residuals, this.sizes, this.body, bits, 0, +smooth, first, last, 0, 0, 0])
    new Float32Array(params.buffer)[9] = 255 / levels
    device.queue.writeBuffer(this.params, 0, params)
    device.queue.writeBuffer(table, 0, colors)
    const size = Math.min(read.size, result.size)
    const encoder = device.createCommandEncoder()
    // 読み戻す長さを越えたら、長くしてやり直すので、その先は消さなくてよい。
    if (skipped === WRITE) {
      // 区画ごとの方式は残す。
      encoder.clearBuffer(result, 0, 4 * TILES)
      encoder.clearBuffer(result, 4 * this.head, size - 4 * this.head)
    } else encoder.clearBuffer(result, 0, size)
    const pass = encoder.beginComputePass(), entries = [this.params, source, table, this.codes, this.work, result]
    pass.setBindGroup(0, device.createBindGroup({ layout, entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })) }))
    const spread = (count) => {
      const groups = Math.ceil(count / LANES)
      return [Math.min(65535, groups), Math.ceil(groups / 65535)]
    }
    const pixels = spread(width * height)
    const sizes = [spread(Math.ceil((width * height) / SPAN)), [Math.min(65535, this.tiles), Math.ceil(this.tiles / 65535)], pixels, [Math.ceil(Math.ceil(this.bands / COUNTED) * COUNTED / (LANES / 2))], [1], [Math.ceil(this.bands / (LANES / 2))]]
    pipelines.slice(0, 6).forEach((pipeline, k) => {
      if (k < skipped) return
      pass.setPipeline(pipeline)
      pass.dispatchWorkgroups(...sizes[k])
    })
    pass.end()
    encoder.copyBufferToBuffer(result, 0, read, 0, size)
    device.queue.submit([encoder.finish()])
    await read.mapAsync(GPUMapMode.READ, 0, size)
    const data = new Uint32Array(read.getMappedRange(0, size)), [total, missing, flipped, highest] = data, { head } = this
    const words = Math.ceil(total / 32), fits = head + words <= data.length
    this.expected = words
    const lowest = ~flipped >>> 0, colored = !missing && (!highest || (lowest >= first && highest < last))
    const loose = !missing && this.setCodes(data.slice(HEAD, TILES)) > SLACK
    // 残差は作業領域に残っているので、符号だけが合わない画像は、ビット列を書くところからやり直す。
    if (loose && colored && skipped < WRITE) {
      read.unmap()
      const { blob } = await this.run(layout, pipelines, source, { bits, levels, smooth, first, last }, colors, WRITE)
      return { missing, lowest, highest, blob }
    }
    const blob = !missing && fits ? frameWebp(width, height, data.subarray(TILES, head), TILE_BITS, CACHE_BITS, tables, data.subarray(head, head + words), total) : null
    read.unmap()
    return { missing, lowest, highest, blob }
  }

  // 符号化後も作業領域の先頭に配色済みの画素が残っている。
  async readPixels(use) {
    const size = 4 * this.width * this.height
    const read = this.grow('read', size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    const encoder = this.device.createCommandEncoder()
    encoder.copyBufferToBuffer(this.work, 0, read, 0, size)
    this.device.queue.submit([encoder.finish()])
    await read.mapAsync(GPUMapMode.READ, 0, size)
    try {
      return use(new Uint32Array(read.getMappedRange(0, size)))
    } finally { read.unmap() }
  }

  dispose() {
    for (const name of ['params', 'codes', 'work', 'result', 'table', 'read', 'unused']) this[name]?.destroy()
  }
}
