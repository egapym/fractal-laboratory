// 再基準化カーネルで Orbit Trap を求めるための、参照側の集計と WGSL。
// 参照との差が配色に現れない区間は、参照軌道の集計を足すだけで画素側の反復を省ける。
import { encodeTrapUV, prepareTrap, TRAP_MODE, TRAP_SHAPE } from './orbitTrap.mjs'

// 区間を飛ばしてよい差分の上限。f32 で求める距離の丸めと同程度に抑える。
export const TRAP_TOLERANCE = 2 ** -23
// 距離を f32 で比べるときの無限大。
const FAR = 3e38
// 画像の不透明度一段分の距離。GPU の割り算は丸めが決まっておらず、不透明な点の距離が 0 からずれる。
// 飛ばした区間と一反復ずつの点で同じ距離になるよう、どちらも丸めの決まった f32 の掛け算で求める。
const ALPHA_STEP = Math.fround(1 / 255)

export const isBitmapTrap = (trap) => trap.shape === TRAP_SHAPE.BITMAP && trap.mode !== TRAP_MODE.TIA

function hasBitmap(trap) {
  const { bitmapTrapWidth, bitmapTrapHeight, width, height } = prepareTrap(trap)
  return isBitmapTrap(trap) && !!trap.bitmapData && width > 0 && height > 0 && bitmapTrapWidth > 0 && bitmapTrapHeight > 0
}

// 軌道座標の虚数軸は上向き。設定された形状は画面座標なので、縦方向だけ反転する。
function makeDistance(trap) {
  const { cosA, sinA, bitmapTrapWidth, bitmapTrapHeight, width, height } = prepareTrap(trap)
  const tx = trap.tx ?? 0, ty = -(trap.ty ?? 0), size = trap.size ?? 1
  const bitmap = hasBitmap(trap)
  return (x, y) => {
    const dx = x - tx, dy = y - ty
    const px = dx * cosA - dy * sinA, py = -dx * sinA - dy * cosA
    if (bitmap) {
      const u = px / bitmapTrapWidth + 0.5, v = -(py / bitmapTrapHeight) + 0.5
      if (!(u >= 0 && u <= 1 && v >= 0 && v <= 1)) return { d: 1 }
      const column = Math.min(Math.floor(u * width), width - 1), row = Math.min(Math.floor(v * height), height - 1)
      const alpha = trap.bitmapData[(row * width + column) * 4 + 3]
      return { d: Math.fround((255 - alpha) * ALPHA_STEP), u, v, visible: alpha >= 10 }
    }
    switch (trap.shape) {
      case TRAP_SHAPE.CROSS:
        return { d: Math.min(Math.abs(dx), Math.abs(dy)) / (size || 1) }
      case TRAP_SHAPE.RING:
      case TRAP_SHAPE.CIRCLE:
        return { d: Math.abs(Math.hypot(dx, dy) - size) }
      case TRAP_SHAPE.LINE:
        return { d: Math.hypot(px - (size ? Math.max(-size, Math.min(size, px)) : 0), py) }
      case TRAP_SHAPE.PARABOLA:
        return { d: Math.abs(py - (px * px) / (size || 1)) }
      case TRAP_SHAPE.TRIANGLE: {
        if (!size) break
        const k = Math.sqrt(3)
        let a = Math.abs(px / size) - 1, b = py / size + 1 / k
        if (a + k * b > 0) [a, b] = [0.5 * (a - k * b), 0.5 * (k * a - b)]
        a -= Math.max(-2, Math.min(0, a))
        return { d: b === 0 ? 0 : Math.abs(Math.hypot(a, b) * size) }
      }
      case TRAP_SHAPE.SQUARE: {
        const a = Math.abs(px) - size, b = Math.abs(py) - size
        return { d: Math.abs(Math.hypot(Math.max(a, 0), Math.max(b, 0)) + Math.min(Math.max(a, b), 0)) }
      }
    }
    return { d: Math.hypot(dx, dy) }
  }
}

function tiaTerm(x, y, [re, im]) {
  const distance = Math.hypot(x - re, y - im), radius = Math.hypot(re, im)
  const low = Math.abs(distance - radius), width = distance + radius - low
  return width > 1e-10 ? (Math.hypot(x, y) - low) / width : 0
}

// 一点での値。集計の対象にならない点では null を返す。
export function trapMeasure(trap, c) {
  if (trap.mode === TRAP_MODE.TIA) return (x, y) => tiaTerm(x, y, c)
  const measure = makeDistance(trap), threshold = trap.threshold ?? Infinity
  if (trap.mode === TRAP_MODE.DISTANCE_CLOSEST) return (x, y) => measure(x, y).d
  if (trap.mode === TRAP_MODE.CAPTURE_FIRST)
    return (x, y) => {
      const { d } = measure(x, y)
      return d <= threshold ? Math.min(1 - d / threshold, 0.9999) : null
    }
  return (x, y) => {
    const { d } = measure(x, y)
    return d < threshold ? d : null
  }
}

// 反復ごとの値と、連続する二区間の合成を同じ五つの数で表す。
//   closest: [距離, UV]  farthest: [距離, 可視点の距離, UV]  average: [和, 個数, u の和, v の和, 画像内の個数]
//   first: [区間内の順番, 強さ, UV]  tia: [和, 最後の項]
function trapRows(trap, count, point, c) {
  const { mode } = trap
  // 画像の距離は f32 なので、しきい値も GPU と同じ f32 で比べる。
  const threshold = hasBitmap(trap) ? Math.fround(trap.threshold ?? Infinity) : trap.threshold ?? Infinity
  const measure = mode === TRAP_MODE.TIA ? null : makeDistance(trap)
  const level = new Float64Array(count * 5)
  for (let k = 0; k < count; k++) {
    const [x, y] = point(k), o = k * 5
    if (!measure) {
      level[o] = level[o + 1] = tiaTerm(x, y, c)
      continue
    }
    const { d, u, v, visible } = measure(x, y)
    const mark = u === undefined ? 0 : encodeTrapUV(u, v)
    if (mode === TRAP_MODE.DISTANCE_CLOSEST) level.set([d, mark], o)
    else if (mode === TRAP_MODE.DISTANCE_FARTHEST) level.set([d < threshold ? d : -1, visible && d < threshold ? d : -1, mark], o)
    else if (mode === TRAP_MODE.DISTANCE_AVERAGE) {
      if (d < threshold) level.set([d, 1, u ?? 0, v ?? 0, u === undefined ? 0 : 1], o)
    } else if (mode === TRAP_MODE.CAPTURE_FIRST && d <= threshold) level.set([1, Math.min(1 - d / threshold, 0.9999), mark], o)
  }
  return level
}

// s の a と b から始まる五つの数を反復順に合わせて、t の o から書く。half は前の区間の長さ。
const COMBINE = {
  [TRAP_MODE.DISTANCE_CLOSEST]: (s, a, b, o, t) => {
    const from = s[b] < s[a] ? b : a
    t[o] = s[from]
    t[o + 1] = s[from + 1]
  },
  [TRAP_MODE.DISTANCE_FARTHEST]: (s, a, b, o, t) => {
    const from = s[b + 1] >= s[a + 1] ? b : a
    t[o] = Math.max(s[a], s[b])
    t[o + 1] = s[from + 1]
    t[o + 2] = s[from + 2]
  },
  [TRAP_MODE.DISTANCE_AVERAGE]: (s, a, b, o, t) => {
    for (let k = 0; k < 5; k++) t[o + k] = s[a + k] + s[b + k]
  },
  [TRAP_MODE.CAPTURE_FIRST]: (s, a, b, o, t, half) => {
    const from = s[a] ? a : b
    t[o] = s[from] && s[from] + (from === b ? half : 0)
    t[o + 1] = s[from + 1]
    t[o + 2] = s[from + 2]
  },
  [TRAP_MODE.TIA]: (s, a, b, o, t) => {
    t[o] = s[a] + s[b]
    t[o + 1] = s[b + 1]
  },
}

export function summarizeTrap(trap, count, point, c, levels) {
  const combine = COMBINE[trap.mode], result = []
  let level = trapRows(trap, count, point, c)
  for (let l = 1, length = count >> 1; result.length < levels; l++, length >>= 1) {
    const next = new Float64Array(length * 5)
    if (combine) for (let i = 0; i < length; i++) combine(level, i * 10, i * 10 + 5, i * 5, next, 1 << (l - 1))
    level = next
    if (l >= 2) result.push(level)
  }
  return result
}

// 同じ点を何周もする部分の、一周分の集計。visitLaps が読む順に並べる。
export function summarizeLap(trap, count, point, c) {
  const rows = trapRows(trap, count, point, c), all = rows.slice(0, 5)
  for (let k = 1; k < count; k++) {
    const pair = Float64Array.from([...all, ...rows.subarray(5 * k, 5 * k + 5)])
    COMBINE[trap.mode]?.(pair, 0, 5, 0, all, k)
  }
  return [...all.subarray(1), all[0], 0, 0, 0]
}

// 先頭の反復をまとめて飛ばすとき、画面に散らした点ごとの集計を反復順に進める。
// add は、しきい値の内外が点によって分かれ得る反復で false を返す。same なら、どの点も最初の点と同じとみなす。count は個数か、選んだ反復の番号。
export function trapAggregate(trap, c, lanes) {
  if (isBitmapTrap(trap)) return null
  const { mode } = trap, tia = mode === TRAP_MODE.TIA, measure = tia ? null : makeDistance(trap), threshold = trap.threshold ?? Infinity
  const values = new Float64Array(lanes), d = new Float64Array(lanes)
  const state = { values, count: 0, sums: tia || mode === TRAP_MODE.DISTANCE_AVERAGE, add }
  function add(n, xs, ys, same = false) {
    if (tia) {
      if (n < 2) return true
      if (same) {
        const term = tiaTerm(xs[0], ys[0], [c[0][0], c[1][0]])
        for (let k = 0; k < lanes; k++) values[k] += term
      } else for (let k = 0; k < lanes; k++) values[k] += tiaTerm(xs[k], ys[k], [c[0][k], c[1][k]])
      state.count++
      return true
    }
    if (mode === TRAP_MODE.CAPTURE_STEP ? n !== (trap.captureStep ?? 1) : mode === TRAP_MODE.CAPTURE_FIRST && (state.count || n <= (trap.startIter ?? 0))) return true
    let low = Infinity, high = -Infinity
    if (same) d.fill((low = high = measure(xs[0], ys[0]).d))
    else for (let k = 0; k < lanes; k++) {
      const v = (d[k] = measure(xs[k], ys[k]).d)
      if (v < low) low = v
      if (v > high) high = v
    }
    if (mode === TRAP_MODE.DISTANCE_CLOSEST) for (let k = 0; k < lanes; k++) values[k] = state.count ? Math.min(values[k], d[k]) : d[k]
    else if (mode === TRAP_MODE.CAPTURE_STEP) values.set(d)
    else {
      // 調べた点の間でも、しきい値をまたがない余裕を見込む。
      const margin = high - low + 2 ** -22 * (1 + high)
      if (low - margin <= threshold && threshold <= high + margin) return false
      if (low > threshold) return true
      if (mode === TRAP_MODE.CAPTURE_FIRST) for (let k = 0; k < lanes; k++) values[k] = Math.min(1 - d[k] / threshold, 0.9999)
      else if (state.sums) for (let k = 0; k < lanes; k++) values[k] += d[k]
      else for (let k = 0; k < lanes; k++) values[k] = state.count ? Math.max(values[k], d[k]) : d[k]
    }
    state.count = state.sums ? state.count + 1 : n
    return true
  }
  return state
}

// 飛ばした反復の集計を、画素ごとの多項式の値から始める。
export const trapLeadShader = (mode) => ({
  [TRAP_MODE.TIA]: 'tia.x=value;tia.z=count;',
  [TRAP_MODE.DISTANCE_CLOSEST]: 'trap.x=max(value,0.0);',
  [TRAP_MODE.DISTANCE_FARTHEST]: 'trap.x=value;',
  [TRAP_MODE.DISTANCE_AVERAGE]: 'trap.x=value;trap.y=count;',
  [TRAP_MODE.CAPTURE_FIRST]: 'trap.x=count+clamp(value,0.0,0.9999);',
  [TRAP_MODE.CAPTURE_STEP]: 'trap.x=value;',
})[mode]

// 三角形の距離は中心で不連続になる。中心を通る参照の区間は、画素ごとに左右が分かれるため飛ばさない。
export function trapMargin(trap, x, y) {
  if (trap.shape !== TRAP_SHAPE.TRIANGLE || trap.mode === TRAP_MODE.TIA) return Infinity
  const { cosA, sinA } = prepareTrap(trap)
  const dx = x - (trap.tx ?? 0), dy = y + (trap.ty ?? 0)
  return Math.abs(Math.abs(dx * cosA - dy * sinA) - Math.sqrt(3) * Math.sign(trap.size ?? 1) * (dx * sinA + dy * cosA)) / 2
}

export function trapParameters(trap) {
  const { cosA, sinA, bitmapTrapWidth, bitmapTrapHeight, width, height } = prepareTrap(trap)
  return [
    trap.tx ?? 0,
    -(trap.ty ?? 0),
    trap.size ?? 1,
    cosA,
    sinA,
    Math.min(FAR, trap.threshold ?? FAR),
    trap.startIter ?? 0,
    trap.captureStep ?? 1,
    width,
    height,
    bitmapTrapWidth,
    bitmapTrapHeight,
    // Bitmap の背景色。
    0,
    // 中心からの隔たりがこの値を越えると、倍精度の距離が閾値を下回る。
    // GPU では引き算の順序が変わって桁落ちするため、ここで求めておく。
    (trap.size ?? 1) - Math.min(FAR, trap.threshold ?? FAR) + 2 ** -54 * (trap.size ?? 1),
  ]
}

export function trapBitmap(trap) {
  if (!hasBitmap(trap)) return null
  const { buffer, byteOffset, byteLength } = trap.bitmapData
  return new Uint8Array(buffer, byteOffset, byteLength)
}

// 同じ点を繰り返す軌道の残りを、まとめて集計できるかどうか。反復番号で決まる集計は除く。
export const canRepeatTrap = ({ mode }) => mode !== TRAP_MODE.CAPTURE_FIRST && mode !== TRAP_MODE.CAPTURE_STEP
export const trapShaderKey = (trap) => `${trap.mode}|${trap.mode === TRAP_MODE.TIA ? '' : hasBitmap(trap) ? 'image' : trap.shape}`

const DISTANCE_WGSL = {
  [TRAP_SHAPE.CROSS]: 'min(abs(p.x),abs(p.y))/select(size,1.0,size==0.0)',
  [TRAP_SHAPE.RING]: 'abs(reach(p)-size)',
  [TRAP_SHAPE.CIRCLE]: 'abs(reach(p)-size)',
  [TRAP_SHAPE.LINE]: 'reach(vec2f(r.x-select(clamp(r.x,-abs(size),abs(size)),0.0,size==0.0),r.y))',
  [TRAP_SHAPE.PARABOLA]: 'abs(r.y-r.x*r.x/select(size,1.0,size==0.0))',
  [TRAP_SHAPE.TRIANGLE]: 'triangle(p,r,size)',
  [TRAP_SHAPE.SQUARE]: 'square(abs(r)-size)',
}

// 中心からの隔たり。形の大きさと閾値が等しいと、中心の近くの点は閾値のわずかに内側に来る。
const CENTER_WGSL = {
  [TRAP_SHAPE.RING]: 'reach(p)',
  [TRAP_SHAPE.CIRCLE]: 'reach(p)',
  [TRAP_SHAPE.SQUARE]: 'max(abs(r.x),abs(r.y))',
}

// visit は一反復、visitBlock は飛ばした区間を集計に加える。どちらも反復順に呼ぶ。
export function trapShader(trap, base) {
  const { mode } = trap
  const P = (i) => `params[${base + i}u]`
  if (mode === TRAP_MODE.TIA)
    return `
var<private> tia:vec4f;
// 直前の点と、c からの差。点が c に重なる反復でも差の向きを失わないよう、差は別に求める。
var<private> before:vec2f;
var<private> fromC:vec2f;
fn trapStart(){tia=vec4f(0.0);}
// 常に 0 の設定値との XOR で、式の並べ替えを止める。
fn fenced(v:vec2f)->vec2f{return bitcast<vec2f>(bitcast<vec2u>(v)^vec2u(bitcast<u32>(params[22])));}
fn counted(sum:vec4f,fromC:vec2f,z:vec2f,c:vec2f,n:u32)->vec4f{
  var tia=sum;
  // 脱出後の大きな z でも桁が落ちないよう、長さの差は二乗の差から求める。
  let size=length(z);let distance=length(fromC);let radius=length(c);
  var term=0.0;
  if(distance>=radius){
    if(radius>5e-11){term=0.5+0.5*(dot(fromC+z,c)/(size+distance))/radius;}
  }else if(distance>5e-11){
    term=0.5+0.5*(dot(fromC+2.0*c,fromC/distance)/(size+radius));
  }
  tia.w+=term;
  tia.y=term;
  tia.z+=1.0;
  // 長い軌道の和で下位の桁を失わないよう、短い小計に分けて足す。
  if((n&63u)==0u){tia.x+=tia.w;tia.w=0.0;}
  return tia;
}
fn visit(z:vec2f,c:vec2f,n:u32){if(n>=2u){tia=counted(tia,fromC,z,c,n);}}
fn blockAllowed(n:u32,count:u32)->bool{return true;}
fn visitBlock(at:u32,extra:f32,n:u32,count:u32){
  tia.x+=extra;
  tia.y=table[at].x;
  tia.z+=f32(count);
}
fn visitLaps(at:u32,n:u32,laps:u32,cycle:u32){
  if(laps==0u){return;}
  tia.x+=f32(laps)*table[at+1u].x;
  tia.y=table[at].x;
  tia.z+=f32(laps*cycle);
}
fn trapResult()->f32{return select(0.0,(tia.x+tia.w)/tia.z,tia.z>0.0);}
// 軌道が印の点へ戻ったら、印からの和を残りの周回数だけまとめて足す。
var<private> tiaMark:vec3f;
fn trapMark(){tiaMark=tia.xwz;}
fn trapRepeat(rounds:f32){
  tia.x+=rounds*((tia.x-tiaMark.x)+(tia.w-tiaMark.y));
  tia.z+=rounds*(tia.z-tiaMark.z);
}
// 脱出円より先まで続け、最後の二つの平均を補間する。
// 脱出後の集計は、式によっては反復の上限まで続く。数を区切って進め、終えたら true を返す。
var<private> tailZ:vec2f;
var<private> tailN:u32;
fn trapFollow(c:vec2f,first:u32,limit:u32)->bool{
  var z=tailZ;
  var n=tailN;
  var sum=tia;
  var last=before;
  var gap=select(fromC,z-c,n>first);
  // 終わりの大きさ（1e10）に届かず、反復も残っている間は、終わりの判定を省いて続ける。
  for(var run=0u;run<128u;run++){
    if(!((max(abs(z.x),abs(z.y))<5e9) & (n<limit))){break;}
    if(n>=2u){sum=counted(sum,gap,z,c,n);}
    last=z;
    z=advance(z,c);
    gap=z-c;
    n++;
  }
  tia=sum;
  before=last;
  fromC=gap;
    var size=max(abs(z.x),abs(z.y));
    var exponent=0.0;
    // 途中で f32 の範囲を越えた式は、指数を分けて求め直す。最後の値が小さければそのまま続ける。
    if(!(size<1e18)){
      let next=advanceWide(before,c);
      z=vec2f(plain(next.xy),plain(next.zw));
      size=max(abs(z.x),abs(z.y));
      let length=rootDelta(vec2f(0.0,NEVER),vec2f(0.0,NEVER),next.xy,next.zw,vec2f(0.0,NEVER));
      exponent=length.y+log2(max(length.x,1e-30));
    }else if(size>0.0){exponent=log2(size*length(z/size));}
    if(exponent>${Math.log2(1e10)}){
      // 倍精度の範囲を越えた値は 1e20 とみなし、二乗だけが越える長さでは補間しない。
      if(tia.z<=1.0 || (exponent>=512.0 && exponent<1024.0)){return true;}
      let height=select(${2 * Math.LN2}*exponent,${Math.log(1e40)},exponent>=1024.0);
      let sum=tia.x+tia.w;
      let average=sum/tia.z;
      let earlier=(sum-tia.y)/(tia.z-1.0);
      let f=(${Math.log(Math.log(1e20))}-log(height))/${Math.LN2};
      tia=vec4f(average+(average-earlier)*f,0.0,1.0,0.0);
      return true;
    }
    if(n>first){fromC=z-c;}
    visit(z,c,n);
    if(n>=limit){return true;}
    before=z;
    tailZ=advance(z,c);
    tailN=n+1u;
    return false;
}
fn trapEscape(start:vec2f,c:vec2f,first:u32,limit:u32){
  tailZ=start;
  tailN=first;
  loop{if(trapFollow(c,first,limit)){return;}}
}`

  const image = hasBitmap(trap)
  const point = image ? `
  let uv=vec2f(r.x/${P(10)},-r.y/${P(11)})+0.5;
  let inside=all(uv>=vec2f(0.0)) && all(uv<=vec2f(1.0));
  var alpha=0u;
  if(inside){
    let size=vec2u(u32(${P(8)}),u32(${P(9)}));
    let cell=min(vec2u(uv*vec2f(size)),size-1u);
    alpha=bitmap[cell.y*size.x+cell.x]>>24u;
  }
  let d=f32(255u-alpha)*${ALPHA_STEP};
  let mark=select(0.0,encodeUv(uv),inside);
  let visible=alpha>=10u;` : `
  let d=${DISTANCE_WGSL[trap.shape] ?? 'reach(p)'};
  let mark=0.0;`
  // f32 の距離が閾値と等しくなる点は、中心からの隔たりを比べて、倍精度の距離と同じ側に決める。
  const center = image ? null : CENTER_WGSL[trap.shape]
  const within = center ? `(d<${P(5)} || (d==${P(5)} && ${center}<size && ${center}>${P(13)}))` : `d<${P(5)}`
  const step = {
    [TRAP_MODE.DISTANCE_CLOSEST]: 'if(d<trap.x){trap.x=d;trap.y=mark;}',
    [TRAP_MODE.DISTANCE_FARTHEST]: `if(${within}){
      trap.x=max(trap.x,d);
      ${image ? 'if(visible && d>=trap.y){trap.y=d;trap.z=mark;}' : ''}
    }`,
    [TRAP_MODE.DISTANCE_AVERAGE]: `if(${within}){
      trapPart+=d;
      trap.y+=1.0;
      ${image ? 'if(inside){trapUv+=uv;trap.z+=1.0;}' : ''}
      if((n&63u)==0u){trap.x+=trapPart;trapPart=0.0;}
    }`,
    [TRAP_MODE.CAPTURE_FIRST]: `if(trap.x==0.0 && f32(n)>${P(6)} && d<=${P(5)}){
      trap.x=f32(n)+min(1.0-d/${P(5)},0.9999);
      trap.y=mark;
    }`,
    [TRAP_MODE.CAPTURE_STEP]: `if(f32(n)==${P(7)}){trap.x=d;trap.y=mark;}`,
  }[mode]
  const block = {
    [TRAP_MODE.DISTANCE_CLOSEST]: 'if(extra<trap.x){trap.x=extra;trap.y=data.x;}',
    [TRAP_MODE.DISTANCE_FARTHEST]: `trap.x=max(trap.x,extra);
      if(data.x>=0.0 && data.x>=trap.y){trap.y=data.x;trap.z=data.y;}`,
    [TRAP_MODE.DISTANCE_AVERAGE]: 'trap.x+=extra;trap.y+=data.x;trapUv+=data.yz;trap.z+=data.w;',
    [TRAP_MODE.CAPTURE_FIRST]: `if(trap.x==0.0 && extra>0.0){
      trap.x=f32(n)+extra+data.x;
      trap.y=data.y;
    }`,
    [TRAP_MODE.CAPTURE_STEP]: '',
  }[mode]
  const allowed = {
    [TRAP_MODE.CAPTURE_FIRST]: `trap.x>0.0 || f32(n)>=${P(6)}`,
    [TRAP_MODE.CAPTURE_STEP]: `f32(n)>=${P(7)} || f32(n+count)<${P(7)}`,
  }[mode] ?? 'true'
  const result = {
    [TRAP_MODE.DISTANCE_CLOSEST]: 'if(trap.y!=0.0){return trap.y;} return select(trap.x,0.0,trap.x>=3e38);',
    [TRAP_MODE.DISTANCE_FARTHEST]: 'if(trap.z!=0.0){return trap.z;} return trap.x;',
    [TRAP_MODE.DISTANCE_AVERAGE]: `if(trap.z>0.0){return encodeUv(trapUv/trap.z);}
      return select(0.0,(trap.x+trapPart)/trap.y,trap.y>0.0);`,
  }[mode] ?? 'if(trap.y!=0.0){return trap.y;} return trap.x;'
  return `
${image ? '@group(0) @binding(6) var<storage,read> bitmap:array<u32>;' : ''}
var<private> trap:vec4f;
var<private> trapPart:f32;
var<private> trapUv:vec2f;
fn trapStart(){
  trap=vec4f(${mode === TRAP_MODE.DISTANCE_CLOSEST ? '3e38,0.0,0.0,0.0' : mode === TRAP_MODE.DISTANCE_FARTHEST ? '0.0,-1.0,0.0,0.0' : '0.0'});
  trapPart=0.0;
  trapUv=vec2f(0.0);
}
fn encodeUv(uv:vec2f)->f32{
  let cell=clamp(floor(uv*4095.0+0.5),vec2f(0.0),vec2f(4095.0));
  return -(cell.x*4096.0+cell.y+1.0);
}
// 脱出した点は、二乗が f32 の範囲を越えることがある。
fn reach(v:vec2f)->f32{
  let scale=select(1.0,0x1p-32,max(abs(v.x),abs(v.y))>1e18);
  return length(v*scale)/scale;
}
fn triangle(p:vec2f,r:vec2f,size:f32)->f32{
  if(size==0.0){return reach(p);}
  let k=1.7320508075688772;
  var q=vec2f(abs(r.x/size)-1.0,r.y/size+1.0/k);
  // q.x+k*q.y と等しいが、1 どうしの引き算を除いて桁落ちを防ぐ。倍精度で 0 になる幅は同じ側に含める。
  if(abs(r.x)+k*sign(size)*r.y>1.2e-16*abs(size)){q=0.5*vec2f(q.x-k*q.y,k*q.x-q.y);}
  q.x-=clamp(q.x,-2.0,0.0);
  return select(abs(reach(q)*size),0.0,q.y==0.0);
}
fn square(q:vec2f)->f32{return abs(reach(max(q,vec2f(0.0)))+min(max(q.x,q.y),0.0));}
fn visit(z:vec2f,c:vec2f,n:u32){
  let p=z-vec2f(${P(0)},${P(1)});
  let size=${P(2)};
  let r=vec2f(p.x*${P(3)}-p.y*${P(4)},-p.x*${P(4)}-p.y*${P(3)});
  ${point}
  ${step}
}
fn blockAllowed(n:u32,count:u32)->bool{return ${allowed};}
fn visitBlock(at:u32,extra:f32,n:u32,count:u32){
  let data=table[at];
  ${block}
}
// 同じ cycle 個の点を laps 周した分を加える。和のほかは、一周分と変わらない。
fn visitLaps(at:u32,n:u32,laps:u32,cycle:u32){
  if(laps==0u){return;}
  ${mode === TRAP_MODE.DISTANCE_AVERAGE ? 'let data=f32(laps)*table[at];let extra=f32(laps)*table[at+1u].x;\n  trap.x+=extra;trap.y+=data.x;trapUv+=data.yz;trap.z+=data.w;' : 'visitBlock(at,table[at+1u].x,n,cycle);'}
}
fn trapEscape(z:vec2f,c:vec2f,n:u32,limit:u32){if(max(abs(z.x),abs(z.y))<1e20){visit(z,c,n);}}
fn trapResult()->f32{${result}}
${mode === TRAP_MODE.DISTANCE_AVERAGE ? `var<private> trapMarked:vec4f;
var<private> uvMarked:vec2f;
fn trapMark(){trapMarked=vec4f(trap.xyz,trapPart);uvMarked=trapUv;}
fn trapRepeat(rounds:f32){
  trap.x+=rounds*((trap.x-trapMarked.x)+(trapPart-trapMarked.w));
  trap.y+=rounds*(trap.y-trapMarked.y);
  trap.z+=rounds*(trap.z-trapMarked.z);
  trapUv+=rounds*(trapUv-uvMarked);
}` : `fn trapMark(){}
fn trapRepeat(rounds:f32){}`}`
}
