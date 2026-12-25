import { perturbationProgram } from './customPerturbation.mjs'
import { historyReads } from './rebasedHistory.mjs'
import { emitRepeats, findRepeats } from './repeatedOps.mjs'

// 対数・偏角・べきの単精度版。組み込み関数は 1 や軸の近くで相対的な桁が落ちるため、級数を直接使う。
// 係数は Cephes の単精度版。
export const richFunctions = `
fn rich_log1p(t:f32)->f32{
  // -0.3 < t < 0.42 では引数の縮約をせず、t の相対的な桁をそのまま残す。
  let p=fma(fma(fma(fma(fma(fma(fma(fma(7.0376836292e-2,t,-1.1514610310e-1),t,1.1676998740e-1),t,-1.2420140846e-1),t,1.4249322787e-1),t,-1.6668057665e-1),t,2.0000714765e-1),t,-2.4999993993e-1),t,3.3333331174e-1);
  return fma(t*t,fma(p,t,-0.5),t);
}
fn rich_log(x:f32)->f32{
  if(x<=0.0){return -1e30;}
  let bits=bitcast<u32>(x);
  var k=i32((bits>>23u)&255u)-127;
  var m=bitcast<f32>((bits&0x7fffffu)|0x3f800000u);
  if(m>1.4142135){m*=0.5;k++;}
  let e=f32(k);
  return fma(e,0.693359375,fma(e,-2.12194440e-4,rich_log1p(m-1.0)));
}
fn rich_atan2(y:f32,x:f32)->f32{
  let ax=abs(x);let ay=abs(y);
  let top=max(ax,ay);
  if(top==0.0){return 0.0;}
  var t=min(ax,ay)/top;
  var turn=0.0;
  if(t>0.41421356){t=(t-1.0)/(t+1.0);turn=0.7853981633974483;}
  let z=t*t;
  var r=turn+fma(fma(fma(fma(8.05374449538e-2,z,-1.38776856032e-1),z,1.99777106478e-1),z,-3.33329491539e-1)*z,t,t);
  if(ay>ax){r=1.5707963267948966-r;}
  if(x<0.0){r=3.141592653589793-r;}
  return select(r,-r,y<0.0);
}
fn rich_expm1(x:f32)->f32{
  if(abs(x)<0.35){
    let p=fma(fma(fma(fma(fma(1.9875691500e-4,x,1.3981999507e-3),x,8.3334519073e-3),x,4.1665795894e-2),x,1.6666665459e-1),x,5.0000001201e-1);
    return fma(p*x,x,x);
  }
  return exp(min(x,88.0))-1.0;
}
// ln|z| と、入力の差分から求める変化。0 の対数は 0 と定め、べきの側で底が 0 の場合を分ける。
fn richSize(z:vec2f)->f32{
  let top=max(abs(z.x),abs(z.y));
  if(top==0.0){return 0.0;}
  if(top>0.0625 && top<16.0){return 0.5*rich_log(dot(z,z));}
  let k=i32((bitcast<u32>(top)>>23u)&255u)-127;
  let n=z*bitcast<f32>(u32(127-clamp(k,-126,126))<<23u);
  return fma(f32(k),0.6931471805599453,0.5*rich_log(dot(n,n)));
}
fn richLogDelta(z:vec2f,d:vec2f,scale:f32,inv:f32)->f32{
  let next=z+d*inv;
  let size=dot(z,z);
  if(size==0.0 || all(next==vec2f(0.0))){return (richSize(next)-richSize(z))*scale;}
  let change=dot(z+next,d)/size;
  let t=change*inv;
  if(abs(t)<0.0002){return 0.5*change*(1.0-0.5*t);}
  if(t>-0.29 && t<0.41){return 0.5*rich_log1p(t)*scale;}
  return 0.5*rich_log(dot(next,next)/size)*scale;
}
fn richAngleDelta(z:vec2f,d:vec2f,value:f32,scale:f32,inv:f32)->f32{
  let next=z+d*inv;
  if(all(z==vec2f(0.0))){return rich_atan2(next.y,next.x)*scale;}
  let side=z.x*d.y-z.y*d.x;
  let along=dot(z,next);
  let t=side*inv;
  var turn=0.0;
  if(along>0.0 && abs(t)<0.0002*along){turn=side/along;}
  else{turn=rich_atan2(t,along)*scale;}
  let sum=value+turn*inv;
  if(abs(sum)>2.0 && (sum<0.0)!=(next.y<0.0)){
    // 負の実軸をまたいだ点は、参照との差が 2π だけ跳ぶ。跳んだ後の丸めは差分の桁に比例しない。
    // 差分が 2^-4 より小さいと、その丸めが 1/1000 画素を越えて残りの軌道で育つため、組の精度で求め直す。
    if(scale>16.0){uncertain=true;}
    turn-=sign(sum)*6.283185307179586*scale;
  }
  return turn;
}
// 0 のべきは 0。指数もちょうど 0 なら 1。
fn richPower(base:vec2f,size:f32,e:f32)->f32{
  if(all(base==vec2f(0.0))){return select(0.0,1.0,e==0.0);}
  return exp(clamp(e*size,-100.0,88.0));
}
fn richPowerDelta(base:vec2f,dBase:vec2f,value:f32,size:f32,dSize:f32,e:f32,de:f32,scale:f32,inv:f32)->f32{
  let next=base+dBase*inv;
  if(all(next==vec2f(0.0))){return (richPower(next,0.0,e+de*inv)-value)*scale;}
  let change=(e+de*inv)*dSize+de*size;
  if(all(base==vec2f(0.0))){return (exp(clamp(change*inv,-100.0,88.0))-value)*scale;}
  let t=change*inv;
  if(abs(t)<0.0002){return value*change*(1.0+0.5*t);}
  return value*rich_expm1(t)*scale;
}
`
// c だけで決まる演算のうち、z に依存する演算か出力から読まれるもの。標本ごとに一度だけ計算して使い回す。
const EXPENSIVE = new Set(['/', 'sin', 'cos', 'sinh', 'cosh', 'exp', 'hypot', 'logr', 'angle', 'powr'])
const WAVES = new Set(['sin', 'cos', 'sinh', 'cosh'])
const inputs = ({ kind, a, b }) => {
  if (['const', 'index', 'at', 'delay', 'read'].includes(kind)) return []
  if (kind === 'choose' || kind === 'merge') return [a, ...b]
  return ['+', '-', '*', '/', 'max', 'hypot', 'logr', 'angle', 'powr', 'rootx', 'rooty'].includes(kind) ? [a, b] : [a]
}
export function parameterOnly({ ops, output }) {
  const fixed = [false, false, true, true]
  // 比較・折り返し・分岐は、参照ごとの判定や再投入の対象なので移動しない。
  const movable = new Set(['const', '+', '-', '*', '/', 'max', 'sin', 'cos', 'sinh', 'cosh', 'exp', 'hypot', 'logr', 'angle', 'powr', 'rootx', 'rooty', 'merge'])
  for (const op of ops) fixed.push(movable.has(op.kind) && inputs(op).every((i) => fixed[i]))
  const constant = (i) => ops[i - 4]?.kind === 'const'
  let cost = 0
  ops.forEach(({ kind }, k) => { if (fixed[k + 4] && kind !== 'const') cost += EXPENSIVE.has(kind) ? 4 : 1 })
  if (cost < 12) return null
  const needed = new Set(output.filter((i) => i > 3 && fixed[i] && !constant(i)))
  ops.forEach((op, k) => {
    if (fixed[k + 4]) return
    for (const i of inputs(op)) if (i > 3 && fixed[i] && !constant(i)) needed.add(i)
    // べきは対数の入力も読む。
    if (op.kind === 'powr') for (const i of [ops[op.a - 4].a, ops[op.a - 4].b]) if (i > 3 && fixed[i] && !constant(i)) needed.add(i)
  })
  return { fixed, needed: [...needed] }
}
// 差分の式が読む、参照側の中間値の並び。GPU で求め直さず、CPU の倍精度の値を f32 に丸めて渡す。
// 臨界点や周期関数の零点の近くでも相対的な桁が残り、三角関数・対数などの計算も省ける。
// c だけで決まる値は参照ごとに一度、残りは反復ごとに置く。並びは [演算, 対になる値か] の組で、
// 同じ計算をする演算は same で最初の一つにまとめる。
export function referenceValues(program) {
  const { ops } = program, fixed = [false, false, true, true], read = new Set(parameterOnly(program)?.needed)
  const still = stillInput(ops)
  for (const op of ops) {
    const { kind, a, b } = op, i = fixed.length
    fixed.push(!['index', 'at', 'delay', 'read'].includes(kind) && inputs(op).every((j) => fixed[j]))
    // 積は両方の入力、超越関数は入力でなく結果だけを読む。定数との積や商は、定数の側だけを読む。
    const used = {
      '*': still(a) ? [a] : still(b) ? [b] : [a, b], '/': still(b) ? [b] : [i, b], exp: [i], fract: [i], sin: [i], cos: [i], sinh: [i], cosh: [i],
      abs: [a], max: [a], test: [a], merge: [a], logr: [a, b], angle: [a, b, i], hypot: [a, b, i], choose: kind === 'choose' && b,
      powr: kind === 'powr' && [a, b, i, ops[a - 4].a, ops[a - 4].b],
    }[kind]
    for (const j of used || []) read.add(j)
  }
  const once = [], row = [], known = new Map(), same = [0, 1, 2, 3]
  ops.forEach((op, k) => {
    const key = JSON.stringify([op.kind, ...(op.kind === 'const' || !inputs(op).length ? [op.a, op.b] : [same[op.a], same[op.b] ?? op.b])])
    if (!known.has(key)) known.set(key, k + 4)
    same.push(known.get(key))
  })
  const first = new Set([...read].map((i) => same[i]))
  ops.forEach(({ kind }, k) => {
    const i = k + 4, list = fixed[i] ? once : row
    if (!first.has(i) || ['const', 'index', 'at', 'delay', 'read', 'test', 'choose'].includes(kind)) return
    list.push([i, false])
    if (WAVES.has(kind)) list.push([i, true])
  })
  return row.length ? { once, row, same, head: Math.ceil(once.length / 4), stride: Math.ceil(row.length / 4) } : null
}
// 差分が常に 0 の入力。掛け算や足し算の片方がこれなら、残りの項だけを計算する。
// 比較の丸めを避ける演算は、0 との積でも最適化で消えない。ループ内の定数は c で始まる名前を持つ。
export const stillInput = (ops) => (id) =>
  typeof id === 'string' ? id.startsWith('c') : ['const', 'index'].includes(ops[id - 4]?.kind)
export const isRichKind = (kind) => kind === 'logr' || kind === 'angle' || kind === 'powr'

// 入力差分の指数を移動し、積の二次項だけ逆倍率を掛ける。係数は CPU の参照軌道から渡す。
export function deltaShader(
  { ops, output, local, dynamic, comparisons, reads },
  historySize,
  extended = false,
  resume = false,
  tiledHistory = 0,
  rebased = false,
  // 収束判定用の演算列は、共通の補助関数を使い回して名前だけを変える。
  suffix = '',
  // 中間値を表から読む場合の並び。
  reference = null,
) {
  if (local)
    return `
    fn delta(z:vec2f,c:vec2f,d:vec2f,dc:vec2f,scale:f32,inv:f32,n:u32,exponent:f32)->vec2f{
      let k=34u+n*8u;
      let inputs=vec4f(d,dc);
      return vec2f(dot(inputs,vec4f(params[k],params[k+1u],params[k+2u],params[k+3u])),
                   dot(inputs,vec4f(params[k+4u],params[k+5u],params[k+6u],params[k+7u])));
    }`

  // 組み込みの超越関数は絶対誤差しか保証されない。長く続ける差分では専用の近似を使う。
  const prefix = rebased ? 'fine_' : ''
  const indices = new Set(ops.filter((o) => o.kind === 'at').map((o) => o.a))
  const length = 1 + Math.max(-1, ...ops.filter((o) => o.kind === 'delay').map((o) => o.a))
  // 指数を変更しても過去の差分は保存時の指数から復元する。全履歴の積み直しは不要。
  const type = extended || rebased ? 'vec3f' : 'vec2f'
  const stored = extended || rebased ? 'vec3f(d,exponent)' : 'd'
  const read = (name, axis) =>
    // 共通カーネルの指数は、差分が縮んだときに増えることもある。
    rebased ? `${name}[${axis}]*power(i32(exponent-${name}.z))` :
    extended ? `${name}[${axis}]*exp2(clamp(exponent-${name}.z,-126.0,0.0))` : `${name}[${axis}]`
  const storage = [...indices].map((n) => `var<private> at${n}:${type};`)
  const save = [...indices].map((n) => `if(n==${n}u){at${n}=${stored};}`)
  if (length) {
    storage.push(`var<private> past:array<${type},${length}>;`)
    save.push(`past[n%${length}u]=${stored};`)
  }
  if (rebased && reads?.length) save.push(`savedPoints[u32(planAt(n,0u).x)]=vec4f(${stored},0.0);`)
  // 同じ反復番号の履歴を隣接させ、隣り合うスレッドの書き込みを連続させる。
  const pastIndex = (n) => (historySize ? n : tiledHistory ? `historyBase+${n}*historyPitch` : `lane+${n}*lanes`)
  if (dynamic) {
    storage.push(
      historySize
        ? `var<private> dynamicPast:array<${type},${historySize}>;`
        : `@group(0) @binding(4) var<storage,read_write> dynamicPast:array<${type}>;
        var<private> lane:u32;
        var<private> lanes:u32;
        ${tiledHistory ? 'var<private> historyBase:u32; var<private> historyPitch:u32;' : ''}`,
    )
    save.push(`dynamicPast[${pastIndex('n')}]=${stored};`)
  }
  // 再開後は同じ履歴領域に絶対座標を格納する。それ以前の点だけ保存時の指数で復元する。
  const direct = []
  const places = new Map()
  reference?.once.forEach(([i, pair], k) => places.set(`${i}${pair}`, `table[u32(params[20])+${k >> 2}u].${'xyzw'[k & 3]}`))
  reference?.row.forEach(([i, pair], k) => places.set(`${i}${pair}`, `table[row+${k >> 2}u].${'xyzw'[k & 3]}`))
  const place = (i, pair) => places.get(`${reference.same[i]}${pair}`)
  const load = (i) => (place(i, false) ? `let v${i}=${place(i, false)};` : '')
  const waves = new Set()
  const still = stillInput(ops)
  const emit = ({ kind, a, b }, k) => {
    const i = k + 4
    let value, delta, actual
    switch (kind) {
      case 'test':
        direct.push(`let v${i}=v${a};`)
        // 参照を切り替えるカーネルでは、桁の足りない比較だけを別の演算へ分ける。
        if (rebased) return `let v${i}=v${a}*scale;let d${i}=d${a};`
        return `let testIndex${i}=34u+2u*(n*${comparisons}u+${b}u);
          let part${i}=params[testIndex${i}];
          let shift${i}=clamp(params[testIndex${i}+1u]+exponent,-120.0,120.0);
          let v${i}=select(part${i}*exp2(shift${i}),v${a}*scale,part${i}==2.0);
          let d${i}=d${a};`
      case 'choose': {
        const [yes, no] = b
        direct.push(`let v${i}=select(v${no},v${yes},v${a}<0.0);`)
        return `let base${i}=v${a}<0.0;
          let take${i}=v${a}+d${a}<0.0;
          let v${i}=select(v${no},v${yes},base${i});
          let change${i}=select(v${no},v${yes},take${i})-v${i};
          if(change${i}!=0.0 && ${rebased ? `abs(change${i})*scale>1024.0` : 'inv==0.0'}){uncertain=true;}
          let d${i}=select(d${no},d${yes},take${i})+change${i}*scale;`
      }
      case 'merge': {
        const [yes, no] = b
        direct.push(`let v${i}=select(v${no},v${yes},v${a}<0.0);`)
        return `${reference ? load(i) : `let v${i}=select(v${no},v${yes},v${a}<0.0);`}let d${i}=select(d${no},d${yes},v${a}<0.0);`
      }
      case 'historyIndex':
        direct.push(`let v${i}=v${a};`)
        // 最寄りの整数の左右を、座標に足し戻さず拡大した差分同士で比較する。
        return `let nearest${i}=round(v${a});
          let near${i}=nearest${i}>0.0 && abs(v${a}-nearest${i})<0.25;
          let below${i}=v${b}<0.0;
          let v${i}=select(v${a},nearest${i}-select(0.0,1.0,below${i}),near${i});
          if(near${i} && (abs(d${a}*inv)>=0.25 || below${i}!=(v${b}+d${a}<0.0))){uncertain=true;}
          let d${i}=select(d${a},0.0,near${i});`
      case 'lookup':
      case 'lag':
        direct.push(`let step${i}=max(0.0,trunc(v${a}));
          let k${i}=${kind === 'lookup' ? '' : 'n-'}u32(min(f32(n),step${i}));
          let v${i}=select(0.0,restorePoint(dynamicPast[${pastIndex(`k${i}`)}],k${i},first,inv)[${b}],step${i}<=f32(n));`)
        return `let step${i}=max(0.0,trunc(v${a}));
          if(step${i}!=max(0.0,trunc(v${a}+d${a}*inv))){uncertain=true;}
          let k${i}=${kind === 'lookup' ? '' : 'n-'}u32(min(f32(n),step${i}));
          let v${i}=select(0.0,orbit[k${i}][${b}],step${i}<=f32(n));
          let d${i}=select(0.0,${read(`dynamicPast[${pastIndex(`k${i}`)}]`, b)},step${i}<=f32(n));`
      case 'read':
        // 行の並びを演算の番号とそろえる。履歴の実座標は、差分を使わない経路では読まない。
        direct.push('')
        return `let v${i}=read${a}[${b}];let d${i}=saved${a}[${b}]*power(i32(exponent-saved${a}.z));`
      case 'at':
        actual = `select(0.0,restorePoint(at${a},${a}u,first,inv)[${b}],n>=${a}u)`
        value = `select(0.0,orbit[min(n,${a}u)][${b}],n>=${a}u)`
        delta = `select(0.0,${read(`at${a}`, b)},n>=${a}u)`
        break
      case 'delay':
        actual = `select(0.0,restorePoint(past[(n-${a}u)%${length}u],n-${a}u,first,inv)[${b}],n>=${a}u)`
        value = `select(0.0,orbit[max(n,${a}u)-${a}u][${b}],n>=${a}u)`
        delta = `select(0.0,${read(`past[(n-${a}u)%${length}u]`, b)},n>=${a}u)`
        break
      case 'index':
        value = 'f32(n)'
        delta = '0.0'
        break
      case 'sin':
      case 'cos':
      case 'sinh':
      case 'cosh': {
        const sine = kind.endsWith('h') ? 'sinh' : 'sin'
        const derivative = { sin: 'cos', cos: 'sin', sinh: 'cosh', cosh: 'sinh' }[kind]
        const sign = kind === 'cos' ? '-' : ''
        const half = `(0.5*d${a}*inv)`
        value = `${prefix}${kind}(v${a})`
        delta = `select(2.0*scale*${prefix}${sine}(${half}),d${a},abs(${half})<0.0001)*${sign}${prefix}${derivative}(v${a}+${half})`
        if (reference) {
          // 同じ入力の正弦と余弦は、差分の半分の正弦と余弦を共有する。
          const hyperbolic = kind.endsWith('h'), part = `${hyperbolic ? 'h' : 't'}${a}`
          const first = waves.has(part) ? '' : `let ${part}=waveShift(d${a},scale,inv,${hyperbolic});`
          waves.add(part)
          direct.push(`let v${i}:f32=${value};`)
          const plus = hyperbolic || kind === 'cos' ? '+' : '-'
          return `${load(i)}${first}let d${i}=${sign}${part}.x*(${place(i, true)}*${part}.y${plus}v${i}*${part}.z);`
        }
        break
      }
      case 'exp':
        value = `${prefix}exp(v${a})`
        delta = `v${i}*select(${reference ? `fine_expm1(d${a}*inv)` : `(${prefix}exp(d${a}*inv)-1.0)`}*scale,d${a}*(1.0+0.5*d${a}*inv),abs(d${a}*inv)<0.0005)`
        break
      case 'const':
        value = a.toExponential()
        delta = '0.0'
        break
      case 'logr':
        value = `richSize(vec2f(v${a},v${b}))`
        delta = `richLogDelta(vec2f(v${a},v${b}),vec2f(d${a},d${b}),scale,inv)`
        break
      case 'angle':
        value = `rich_atan2(v${b},v${a})`
        delta = `richAngleDelta(vec2f(v${a},v${b}),vec2f(d${a},d${b}),v${i},scale,inv)`
        break
      case 'powr': {
        const { a: p, b: q } = ops[a - 4]
        value = `richPower(vec2f(v${p},v${q}),v${a},v${b})`
        delta = `richPowerDelta(vec2f(v${p},v${q}),vec2f(d${p},d${q}),v${i},v${a},d${a},v${b},d${b},scale,inv)`
        break
      }
      case 'hypot':
        value = `magnitude(vec2f(v${a},v${b}))`
        delta = `diffMagnitude(vec2f(v${a},v${b}),vec2f(d${a},d${b}),v${i},inv)`
        break
      case 'fract':
        value = `fract(v${a})`
        delta = `diffFract(v${i}, d${a}, scale, inv)`
        break
      case 'abs':
        value = `abs(v${a})`
        delta = `diffAbs(v${a}, d${a}, scale)`
        break
      case 'max':
        value = `max(v${a}, v${b})`
        delta = `0.5 * (d${a} + diffAbs(v${a} - v${b}, d${a}, scale))`
        break
      default:
        value = `v${a} ${kind} v${b}`
        if (rebased && (still(a) || still(b))) {
          if (kind === '*') delta = still(a) ? `v${a} * d${b}` : `v${b} * d${a}`
          else if (kind === '/') delta = still(b) ? `d${a} / v${b}` : `-(v${i} * d${b}) / (v${b} + d${b} * inv)`
          else delta = still(b) ? `d${a}` : `${kind === '-' ? '-' : ''}d${b}`
        } else if (kind === '*') delta = `v${a} * d${b} + (v${b} + d${b} * inv) * d${a}`
        else if (kind === '/') delta = `(d${a} - v${i} * d${b}) / (v${b} + d${b} * inv)`
        else delta = `d${a} ${kind} d${b}`
    }
    direct.push(`let v${i}:f32=${actual ?? value};`)
    if (reference && !['const', 'index', 'at', 'delay'].includes(kind)) return `${load(i)}let d${i}:f32=${delta};`
    return `let v${i}: f32 = ${value}; let d${i}: f32 = ${delta};`
  }
  const lines = ops.map(emit)
  // 差分は scale に比例するため、保存時からの指数の変化だけを掛けて使う。
  const hoisted = rebased && !suffix && !dynamic ? parameterOnly({ ops, output }) : null
  // 同じ形の項の繰り返しはループにまとめる。画素の開始時に一度だけ求める部分とは別々に調べる。
  const fold = (subset, keep, both) => {
    // 参照側の値を表から読む差分の式は、値の置き場所が並びに沿わず、計算も少ないのでそのまま展開する。
    const parts = rebased && !dynamic && !(both && reference) ? findRepeats({ ops, output }, subset, keep) : null
    return parts && emitRepeats({ ops }, parts, {
      types: both ? [['v', 'f32'], ['d', 'f32']] : [['v', 'f32']],
      constant: (id, values, table) => `let v${id}=${table(values.map((v) => v.toExponential()), 'f32')};${both ? `let d${id}=0.0;` : ''}`,
      line: (op, k) => {
        const text = emit(op, k), actual = direct.pop()
        return both ? text : actual
      },
    })
  }
  if (hoisted) {
    const { fixed, needed } = hoisted
    const slot = new Map(needed.map((i, k) => [i, k]))
    const count = needed.length
    const pick = (list) => list.filter((_, k) => fixed[k + 4])
    const rest = (list, value) => list.map((line, k) => {
      const i = k + 4
      if (!fixed[i] || ops[k].kind === 'const') return line
      return slot.has(i) ? value(i, slot.get(i)) : ''
    })
    const once = `
    var<private> heldValue:array<f32,${count}>;
    var<private> heldDelta:array<f32,${count}>;
    var<private> heldActual:array<f32,${count}>;
    var<private> heldShift:f32;
    fn holdParameter(c:vec2f,actual:vec2f,dc:vec2f,scale:f32,inv:f32){
      {let v2=c.x;let v3=c.y;let d2=dc.x;let d3=dc.y;
      ${fold((k) => fixed[k + 4], needed, true) ?? pick(lines).join('\n')}
      ${needed.map((i, k) => `heldValue[${k}]=v${i};heldDelta[${k}]=d${i};`).join('')}}
      {let v2=actual.x;let v3=actual.y;
      ${fold((k) => fixed[k + 4], needed, false) ?? pick(direct).join('\n')}
      ${needed.map((i, k) => `heldActual[${k}]=v${i};`).join('')}}
    }`
    const load = (i, k) => `let v${i}=heldValue[${k}];let d${i}=heldDelta[${k}]*heldShift;`
    const loadActual = (i, k) => `let v${i}=heldActual[${k}];`
    const folded = [true, false].map((both) => {
      const body = fold((k) => !fixed[k + 4], output, both)
      return body && [needed.map(both ? load : loadActual).join(''), body]
    })
    lines.splice(0, lines.length, ...(folded[0] ?? rest(lines, load)))
    direct.splice(0, direct.length, ...(folded[1] ?? rest(direct, loadActual)))
    storage.push(once)
  } else {
    const folded = [true, false].map((both) => fold(null, output, both))
    if (folded[0]) lines.splice(0, lines.length, folded[0])
    if (folded[1]) direct.splice(0, direct.length, folded[1])
  }
  const step = `
    fn delta${suffix}(z:vec2f,c:vec2f,d:vec2f,dc:vec2f,scale:f32,inv:f32,n:u32,exponent:f32)->vec2f{
      let v0=z.x; let v1=z.y; let v2=c.x; let v3=c.y;
      let d0=d.x; let d1=d.y; let d2=dc.x; let d3=dc.y;
      ${rebased ? historyReads({ ops, reads }, 'n', (r, k, slot) => `let read${r}=recallPoint(${k});let saved${r}=recallDelta(${k},${slot});`) : save.join('\n')}
      ${reference ? `let row=u32(params[20])+${reference.head}u+n*${reference.stride}u;` : ''}
      ${lines.join('\n')}
      return vec2f(d${output[0]},d${output[1]});
    }`
  // 高精度の中間値を使う反復でも残せるよう、共通カーネルでは保存を分ける。
  const keep = rebased && save.length ? `
    fn keepDelta(d:vec2f,exponent:f32,n:u32){${save.join('\n')}}` : ''
  const fromPoint = ops.some(({ kind }) => ['index', 'at', 'delay', 'read'].includes(kind))
  const advance = `
    fn advance${suffix}(z:vec2f,c:vec2f)->vec2f{
      let v0=z.x;let v1=z.y;let v2=c.x;let v3=c.y;
      ${direct.join('\n')}
      return vec2f(v${output[0]},v${output[1]});
    }`
  if (suffix) return step + advance
  return `
    ${storage.join('\n')}
    ${ops.some(({ kind }) => isRichKind(kind)) ? richFunctions : ''}
    ${keep}
    ${rebased && !fromPoint ? advance : ''}
    ${
      resume
        ? `
    fn restorePoint(saved:${type},index:u32,first:u32,inv:f32)->vec2f{
      if(index>=first){return saved.xy;}
      return orbit[index]+saved.xy*${extended ? 'exp2(-saved.z)' : 'inv'};
    }
    fn resumeOrbit(start:vec2f,c:vec2f,first:u32,limit:u32,bailout:f32,inv:f32)->vec4f{
      var z=start;
      let v2=c.x;let v3=c.y;
      let exponent=0.0;
      for(var n=first;n<limit;n++){
        let d=z;
        let v0=z.x;let v1=z.y;
        ${save.join('\n')}
        ${direct.join('\n')}
        z=vec2f(v${output[0]},v${output[1]});
        let q=dot(z,z);
        if(!(q<1e30)){return vec4f(-1);}
        if(q>bailout){return vec4f(f32(n+4u),z,q);}
      }
      return vec4f(2,0,0,0);
    }`
        : ''
    }
    fn diffFract(x:f32,d:f32,scale:f32,inv:f32)->f32{
      let next=x+d*inv;
      if(d!=0.0 && ${rebased ? 'floor(next)!=0.0 && scale>1024.0' : 'min(min(x,1.0-x),abs(next-round(next)))<0.000001'}){uncertain=true;}
      return d-floor(next)*scale;
    }
    fn magnitude(z:vec2f)->f32{
      let factor=max(abs(z.x),abs(z.y));
      if(factor==0.0){return 0.0;}
      return factor*length(z/factor);
    }
    fn diffMagnitude(z:vec2f,d:vec2f,r:f32,inv:f32)->f32{
      if(r==0.0){return magnitude(d);}
      let next=z+d*inv;
      return dot((z+next)/(r+magnitude(next)),d);
    }
    fn diffAbs(x:f32,d:f32,scale:f32)->f32{
      if(x>=0.0){return select(-2.0*x*scale-d,d,x*scale+d>=0.0);}
      return select(2.0*x*scale+d,-d,x*scale+d<0.0);
    }
    ${step}`
}

// 初期値も含めて脱出円の内側に閉じる小円を探す。二次項があると
// 分岐を加えただけで直接描画の境界色が変わる場合があり、線形式だけに限る。
export function historyDiskTest(formula, requirements, initial, bailout, action) {
  if (!requirements.historySize && !requirements.zAt.length && !requirements.zDelay.length) return ''
  const disk = perturbationProgram(formula)?.disk
  if (!disk || disk.quadratic || disk.linear >= 0.999) return ''
  return `
  let diskRadius=min(0.999*sqrt(${bailout}),64.0);
  let diskInput=${disk.parameter.toExponential()}*length(c)+${disk.offset.toExponential()};
  if(diskRadius>=0.0001 && length(${initial})<diskRadius*0.999 &&
     diskInput<diskRadius*${(0.999 - disk.linear).toExponential()}){
    ${action}
  }`
}

// fract の出力は常に [0,1) に入る。式全体の絶対値の上限から未脱出を確定できる場合は
// 折り返し境界をまたぐ点も参照軌道や差分の符号には依存しない。
export function boundedIteration({ ops, output, disk, local, branchBound }) {
  if (disk || local || branchBound) return 'if(params[16]>0.0 && all(abs(pixelDelta)<=vec2f(params[16]))){return vec4f(2,0,0,0);}'
  if (!ops?.some((op) => op.kind === 'fract')) return ''
  const bounds = [null, null, 'abs(parameter.x)', 'abs(parameter.y)']
  const lines = ['let parameter=c+dc*inv;']
  for (const { kind, a, b } of ops) {
    let limit
    if (kind === 'fract' && (a === 0 || a === 1 || bounds[a])) limit = '1.0'
    else if (kind === 'const') limit = Math.abs(a).toExponential()
    else if (kind === 'abs') limit = bounds[a]
    else if (bounds[a] && bounds[b]) {
      if (kind === '+' || kind === '-') limit = `${bounds[a]}+${bounds[b]}`
      if (kind === '*') limit = `${bounds[a]}*${bounds[b]}`
    }
    const name = `bound${bounds.length}`
    if (limit) lines.push(`let ${name}:f32=${limit};`)
    bounds.push(limit ? name : null)
  }
  const [x, y] = output.map((i) => bounds[i])
  if (!x || !y) return ''
  lines.push(`if(${x}*${x}+${y}*${y}<bailout*0.9999){return vec4f(2,0,0,0);}`)
  return lines.join('\n')
}
