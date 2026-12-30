// 反復の計算結果の配色と可逆 WebP の符号化を GPU で行い、完成したビット列だけを読み戻す。
// 画像の形式と縮め方は webpEncoder.mjs と同じ。画素を BAND 個ずつの帯に分けて並列に書き、最後に一本へつなぐ。
// 色のキャッシュは前の画素に依存するので、各帯は直前の PRIMED 画素を先に読み、それより前に入った色は使わない。
// 接頭符号は、直前に作った画像の出現回数から CPU で作る。
import { FIRST_CACHED, frameWebp, HASH, LITERALS, prefixTables, TILE_BITS } from './webpEncoder.mjs'

const CACHE_BITS = 8, BAND = 128, PRIMED = 256
// 出現回数を数える帯の間隔。
const COUNTED = 8
// これより短い連続は、画素ごとに書く。
const LEAST_RUN = 8
const REDS = FIRST_CACHED + (1 << CACHE_BITS), BLUES = REDS + LITERALS, CODES = BLUES + LITERALS
// 出力の先頭に、総ビット数、決まっていない画素の数、反復の番号の最小の反転、最大を置く。続きは出現回数、区画、ビット列。
const HEAD = 4, TILES = HEAD + CODES
// 1 画素は最長でも 45 ビット。
const STRIDE = Math.ceil((45 * BAND) / 32) + 1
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
  let i=id.x+id.y*${ROW_LANES}u; if(i>=p.w*p.h){return;}
  let word=source[i]; let value=word&((1u<<p.bits)-1u);
  if(word==0u){atomicAdd(&result[1],1u);return;}
  if(value<4u){work[i]=colors[max(value,2u)-2u];return;}
  if(atomicLoad(&result[2])<~value){atomicMax(&result[2],~value);}
  if(atomicLoad(&result[3])<value){atomicMax(&result[3],value);}
  if(value<p.first||value>=p.last){return;}
  let base=colors[2u+value-p.first];
  if(p.blend==0u){work[i]=base;return;}
  work[i]=blendColor(base,colors[3u+value-p.first],u32(round(f32(word>>(p.bits+2u))*p.scale)));
}

fn subtract(a:u32,b:u32)->u32{return ((a|0x80808080u)-(b&0x7f7f7f7fu))^((a^~b)&0x80808080u);}
fn average(a:u32,b:u32)->u32{return (a&b)+(((a^b)&0xfefefefeu)>>1u);}
fn signed(v:u32,at:u32)->i32{return extractBits(i32(v),at,8u);}
fn weight(v:u32)->f32{
  let l=log2(1.0+vec3f(abs(vec3i(signed(v,0u),signed(v,8u),signed(v,16u)))));
  return l.x+l.y+l.z;
}
fn guess(mode:u32,l:u32,t:u32)->u32{if(mode==1u){return l;}if(mode==2u){return t;}return average(l,t);}

// 区画の一部の行から、予測方式と、緑の残差に比例して赤と青から引く係数を選ぶ。
@compute @workgroup_size(${LANES}) fn choose(@builtin(global_invocation_id) id:vec3u){
  let tile=id.x; let left=(tile%p.columns)<<${TILE_BITS}u; let top=(tile/p.columns)<<${TILE_BITS}u;
  if(top>=p.h){return;}
  let right=min(p.w,left+${1 << TILE_BITS}u); let bottom=min(p.h,top+${1 << TILE_BITS}u);
  var cost=vec3f(0);
  for(var y=top+4u;y<bottom;y+=8u){for(var x=max(1u,left);x<right;x++){
    let i=y*p.w+x; let v=work[i]; let l=work[i-1u]; let t=work[i-p.w];
    if(v==l&&v==t){continue;}
    cost+=vec3f(weight(subtract(v,l)),weight(subtract(v,t)),weight(subtract(v,average(l,t))));
  }}
  let mode=select(select(2u,1u,cost.x<cost.y),7u,cost.z<=cost.x&&cost.z<=cost.y);
  var gg=0; var rg=0; var bg=0;
  for(var y=top+4u;y<bottom;y+=8u){for(var x=max(1u,left);x<right;x++){
    let i=y*p.w+x; let v=subtract(work[i],guess(mode,work[i-1u],work[i-p.w])); let g=signed(v,8u);
    gg+=g*g; rg+=signed(v,0u)*g; bg+=signed(v,16u)*g;
  }}
  let fit=vec2i(clamp(round(32.0*vec2f(f32(rg),f32(bg))/f32(max(gg,1))),vec2f(-128),vec2f(127)));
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
  work[p.residuals+i]=(((v-u32((signed(tile,8u)*g)>>5u))&255u)<<16u)|(v&0xff00u)|(((v>>16u)-u32((signed(tile,16u)*g)>>5u))&255u);
}

var<private> cache:array<u32,${1 << CACHE_BITS}>;
var<private> pending:u32;
var<private> filled:u32;
var<private> at:u32;
fn put(code:u32,size:u32){
  if(size==0u){return;}
  pending|=code<<filled; filled+=size;
  if(filled>=32u){work[at]=pending;at++;filled-=32u;pending=select(code>>(size-filled),0u,filled==0u);}
}
fn slotOf(v:u32)->u32{return (v*${HASH}u)>>${32 - CACHE_BITS}u;}
@compute @workgroup_size(${LANES / 2}) fn write(@builtin(global_invocation_id) id:vec3u){
  // 出現回数を数える帯は手間が多いので、同じレーン群に集める。
  let groups=(p.bands+${COUNTED - 1}u)/${COUNTED}u; let band=(id.x%groups)*${COUNTED}u+id.x/groups;
  if(id.x>=groups*${COUNTED}u||band>=p.bands){return;}
  let counted=id.x<groups; let start=band*${BAND}u; let end=min(p.w*p.h,start+${BAND}u);
  // 残差の上位 8 ビットは 0 なので、この値はどの画素とも一致しない。
  for(var i=0u;i<${1 << CACHE_BITS}u;i++){cache[i]=0xffffffffu;}
  let begin=p.body+band*${STRIDE}u;
  pending=0u; filled=0u; at=begin;
  var last=0xffffffffu;
  for(var i=start-min(start,${PRIMED}u);i<start;i++){last=work[p.residuals+i];cache[slotOf(last)]=last;}
  var i=start;
  loop{
    if(i>=end){break;}
    let v=work[p.residuals+i];
    if(v==last&&i+${LEAST_RUN}u<=end){
      var run=1u; while(i+run<end&&work[p.residuals+i+run]==v){run++;}
      if(run>=${LEAST_RUN}u){
        i+=run;
        let high=firstLeadingBit(run-1u); let extra=high-1u; let symbol=${LITERALS}u+2u*high+(((run-1u)>>extra)&1u); let code=codes[symbol]; let size=code&15u;
        put((code>>4u)|(((run-1u)&((1u<<extra)-1u))<<size),size+extra);
        if(counted){atomicAdd(&result[${HEAD}u+symbol],1u);}
        continue;
      }
    }
    i++; last=v;
    let slot=slotOf(v); let hit=cache[slot]==v; cache[slot]=v;
    let symbol=select((v>>8u)&255u,${FIRST_CACHED}u+slot,hit); let green=codes[symbol];
    if(counted){atomicAdd(&result[${HEAD}u+symbol],1u);}
    if(hit){put(green>>4u,green&15u);continue;}
    let red=codes[${REDS}u+(v>>16u)]; let blue=codes[${BLUES}u+(v&255u)];
    put((green>>4u)|((red>>4u)<<(green&15u)),(green&15u)+(red&15u)); put(blue>>4u,blue&15u);
    if(counted){atomicAdd(&result[${HEAD + REDS}u+(v>>16u)],1u);atomicAdd(&result[${HEAD + BLUES}u+(v&255u)],1u);}
  }
  work[p.sizes+band]=(at-begin)*32u+filled;
  if(filled>0u){work[at]=pending;}
}

// 各帯の書き始めのビットの位置を、長さの累積和で求める。
var<workgroup> sums:array<u32,${LANES}>;
@compute @workgroup_size(${LANES}) fn place(@builtin(local_invocation_index) lane:u32){
  let share=(p.bands+${LANES - 1}u)/${LANES}u; let start=p.sizes+min(p.bands,lane*share); let end=p.sizes+min(p.bands,(lane+1u)*share);
  var total=0u;
  for(var i=start;i<end;i++){total+=work[i];}
  sums[lane]=total;
  workgroupBarrier();
  if(lane==0u){var before=0u;for(var i=0u;i<${LANES}u;i++){let own=sums[i];sums[i]=before;before+=own;}atomicStore(&result[0],before);}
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
const STAGES = ['paint', 'choose', 'predict', 'write', 'place', 'connect']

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
    this.codes = make(4 * CODES, STORAGE | COPY_DST)
    this.work = make(this.lengths.work, STORAGE)
    this.result = make(this.lengths.result, STORAGE | COPY_SRC | COPY_DST)
    this.setCodes(null)
  }

  setCodes(counts) {
    this.tables = prefixTables(counts, CACHE_BITS)
    this.device.queue.writeBuffer(this.codes, 0, this.tables.packed)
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
      // 色の範囲を外れた画素があるか、ビット列が見込みより長ければ、分かった範囲と長さでやり直す。
      if (blob && (!highest || (lowest >= first && highest < last))) return blob
    }
  }

  async run(layout, pipelines, source, { bits, levels, smooth, first, last }, colors) {
    const { device, width, height, result } = this, { STORAGE, COPY_DST, MAP_READ } = GPUBufferUsage
    const table = this.grow('table', colors.byteLength, STORAGE | COPY_DST), { tables } = this
    const read = this.grow('read', Math.min(4 * (this.head + this.expected), this.lengths.result), COPY_DST | MAP_READ)
    const params = new Uint32Array([width, height, this.columns, this.bands, width * height, this.residuals, this.sizes, this.body, bits, 0, +smooth, first, last, 0, 0, 0])
    new Float32Array(params.buffer)[9] = 255 / levels
    device.queue.writeBuffer(this.params, 0, params)
    device.queue.writeBuffer(table, 0, colors)
    const encoder = device.createCommandEncoder()
    encoder.clearBuffer(result)
    const pass = encoder.beginComputePass(), entries = [this.params, source, table, this.codes, this.work, result]
    pass.setBindGroup(0, device.createBindGroup({ layout, entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })) }))
    const groups = Math.ceil((width * height) / LANES), pixels = [Math.min(65535, groups), Math.ceil(groups / 65535)]
    const sizes = [pixels, [Math.ceil(this.tiles / LANES)], pixels, [Math.ceil(Math.ceil(this.bands / COUNTED) * COUNTED / (LANES / 2))], [1], [Math.ceil(this.bands / (LANES / 2))]]
    pipelines.forEach((pipeline, k) => {
      pass.setPipeline(pipeline)
      pass.dispatchWorkgroups(...sizes[k])
    })
    pass.end()
    const size = Math.min(read.size, result.size)
    encoder.copyBufferToBuffer(result, 0, read, 0, size)
    device.queue.submit([encoder.finish()])
    await read.mapAsync(GPUMapMode.READ, 0, size)
    const data = new Uint32Array(read.getMappedRange(0, size)), [total, missing, flipped, highest] = data, { head } = this
    const words = Math.ceil(total / 32)
    const blob = !missing && head + words <= data.length ? frameWebp(width, height, data.subarray(TILES, head), tables, data.subarray(head, head + words), total) : null
    this.expected = words
    if (!missing) this.setCodes(data.slice(HEAD, TILES))
    read.unmap()
    return { missing, lowest: ~flipped >>> 0, highest, blob }
  }

  dispose() {
    for (const name of ['params', 'codes', 'work', 'result', 'table', 'read']) this[name]?.destroy()
  }
}
