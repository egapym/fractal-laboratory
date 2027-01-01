// 単精度 2 個の組（上位・下位）で約 48 bit の仮数を持つ WGSL 演算。
// WGSL は加算の並べ替えを許すため、誤差を取り出す計算は最適化で消えることがある（Metal では NaN になった）。
// 各演算の結果を、実行時まで 0 と分からない値との XOR に通し、並べ替えの単位をそこで区切る。
import { parameterOnly } from './customDeltaShader.mjs'
import { deltaProgram } from './customPerturbation.mjs'
import { toNumber } from './fxp.mjs'
import { historyReads } from './rebasedHistory.mjs'
import { emitRepeats, findRepeats } from './repeatedOps.mjs'

// 数値を f32 の上位と、残りの下位に分ける。
export function splitPair(value) {
  const high = Math.fround(value)
  return Number.isFinite(high) ? [high, Math.fround(value - high)] : [Math.sign(value) * 3e38, 0]
}
const literal = (value) => {
  const [high, low] = splitPair(value)
  return `vec2f(${high.toExponential()},${low.toExponential()})`
}

// 係数の先頭（低次）だけを組で計算し、寄与の小さい高次の項は単精度で足す。
function horner(x, coefficients, paired) {
  const tail = coefficients.slice(paired)
  const start = tail.reduceRight((sum, c) => (sum ? `fma(${sum},${x}.x,${Math.fround(c).toExponential()})` : Math.fround(c).toExponential()), '')
  return coefficients.slice(0, paired).reduceRight((sum, c) => `pAdd(pMul(${sum},${x}),${literal(c)})`, `vec2f(${start},0.0)`)
}
const inverseFactorials = Array.from({ length: 20 }, (_, n) => {
  let value = 1
  for (let k = 2; k <= n; k++) value /= k
  return value
})
const series = (first, count) => Array.from({ length: count }, (_, k) => inverseFactorials[first + 2 * k] * (k & 1 ? -1 : 1))
const evenSeries = (first, count) => series(first, count).map(Math.abs)

// 組の和と積。呼び出し側は、実行の先頭で pairGuard に 0 を入れる。
export const pairedBasics = `
var<private> pairGuard:u32;
fn kept(v:f32)->f32{return bitcast<f32>(bitcast<u32>(v)^pairGuard);}
fn pQuick(a:f32,b:f32)->vec2f{let s=kept(a+b);return vec2f(s,b-kept(s-a));}
fn pSum(a:f32,b:f32)->vec2f{let s=kept(a+b);let t=kept(s-a);return vec2f(s,kept(a-kept(s-t))+kept(b-t));}
fn pProduct(a:f32,b:f32)->vec2f{let p=kept(a*b);return vec2f(p,fma(a,b,-p));}
fn pAdd(a:vec2f,b:vec2f)->vec2f{let s=pSum(a.x,b.x);return pQuick(s.x,s.y+(a.y+b.y));}
fn pSub(a:vec2f,b:vec2f)->vec2f{return pAdd(a,-b);}
fn pMul(a:vec2f,b:vec2f)->vec2f{let p=pProduct(a.x,b.x);return pQuick(p.x,fma(a.x,b.y,fma(a.y,b.x,p.y)));}
`
export const pairedFloatFunctions = `${pairedBasics}// 途中の値が f32 の範囲を越えたか、桁を失うほど極端な値で割った印。以後の反復は、指数を分けた演算で進める。
var<private> pairWide:bool;
// 収束式で、次の点と一緒に求めた残差。
var<private> pairBound:vec2f;
var<private> pairBoundLow:vec2f;
fn pScale(a:vec2f,k:f32)->vec2f{let p=pProduct(a.x,k);return pQuick(p.x,fma(a.y,k,p.y));}
fn pDiv(a:vec2f,b:vec2f)->vec2f{
  // 無限大で割ると 0 になり、範囲を越えたことが結果に残らない。
  if(!(abs(b.x)<1e30 && abs(b.x)>1e-30)){pairWide=true;}
  let q=a.x/b.x;
  let r=pSub(a,pScale(b,q));
  let s=r.x/b.x;
  let t=pSub(r,pScale(b,s));
  let u=pQuick(q,s);
  return pQuick(u.x,u.y+t.x/b.x);
}
fn pNegative(a:vec2f)->bool{return a.x<0.0 || (a.x==0.0 && a.y<0.0);}
fn pAbs(a:vec2f)->vec2f{return select(a,-a,pNegative(a));}
fn pMax(a:vec2f,b:vec2f)->vec2f{return select(a,b,pNegative(pSub(a,b)));}
fn pFract(a:vec2f)->vec2f{
  let whole=floor(a.x);
  var r=pAdd(a,vec2f(-whole,0.0));
  if(pNegative(r)){r=pAdd(r,vec2f(1.0,0.0));}
  if(r.x>=1.0){r=pAdd(r,vec2f(-1.0,0.0));}
  return r;
}
fn pSqrt(a:vec2f)->vec2f{
  if(!(a.x>0.0)){return vec2f(0.0);}
  let s=sqrt(a.x);
  let r=pSub(a,pProduct(s,s));
  return pQuick(s,r.x/(2.0*s));
}
fn pPower(k:i32)->f32{return bitcast<f32>(u32(clamp(k,-126,127)+127)<<23u);}
fn pExpRest(a:vec2f,k:f32)->vec2f{
  let r=pAdd(pAdd(a,-pProduct(k,${Math.fround(Math.LN2).toExponential()})),vec2f(-k*${Math.fround(Math.LN2 - Math.fround(Math.LN2)).toExponential()},0.0));
  return ${horner('r', inverseFactorials.slice(0, 13), 7)};
}
fn pExp(a:vec2f)->vec2f{
  // 範囲を越えた値は無限大にし、呼び出し側が指数を分けた計算へ移れるようにする。
  if(a.x>88.0){return vec2f(1e38*a.x,0.0);}
  if(a.x< -87.0){return vec2f(0.0);}
  let k=round(a.x*1.4426950408889634);
  return pExpRest(a,k)*pPower(i32(k));
}
fn pOverflowed(v:vec4f)->bool{return any((bitcast<vec4u>(v)&vec4u(0x7f800000u))==vec4u(0x7f800000u));}
fn pSinCos(a:vec2f)->vec4f{
  let k=round(a.x*0.6366197723675814);
  let r=pAdd(pAdd(a,-pProduct(k,${Math.fround(Math.PI / 2).toExponential()})),vec2f(-k*${Math.fround(Math.PI / 2 - Math.fround(Math.PI / 2)).toExponential()},0.0));
  let z=pMul(r,r);
  let s=pMul(r,${horner('z', series(1, 9), 5)});
  let c=${horner('z', series(0, 9), 5)};
  let turn=bitcast<u32>(i32(k))&3u;
  let u=select(s,c,(turn&1u)==1u);
  let v=select(c,s,(turn&1u)==1u);
  return vec4f(select(u,-u,turn>=2u),select(v,-v,turn==1u || turn==2u));
}
fn pSinhCosh(a:vec2f)->vec4f{
  let x=pAbs(a);
  let e=pExp(x);
  let i=pDiv(vec2f(1.0,0.0),e);
  var s=0.5*pSub(e,i);
  if(x.x<0.5){let z=pMul(x,x);s=pMul(x,${horner('z', evenSeries(1, 7), 4)});}
  return vec4f(select(s,-s,pNegative(a)),0.5*pAdd(e,i));
}
// 単精度の近似値から、逆関数の残差で一度だけ補正する。
fn pLog(a:vec2f)->vec2f{
  if(!(a.x>0.0)){return vec2f(-1e30,0.0);}
  let k=i32((bitcast<u32>(a.x)>>23u)&255u)-127;
  let m=a*pPower(-k);
  let y=log(m.x);
  let t=pAdd(pMul(m,pExp(vec2f(-y,0.0))),vec2f(-1.0,0.0));
  let step=pSum(y,t.x);
  let base=pQuick(step.x,step.y+t.y-0.5*t.x*t.x);
  return pAdd(base,pAdd(pProduct(f32(k),${Math.fround(Math.LN2).toExponential()}),vec2f(f32(k)*${Math.fround(Math.LN2 - Math.fround(Math.LN2)).toExponential()},0.0)));
}
fn pAngle(y:vec2f,x:vec2f)->vec2f{
  if(x.x==0.0 && y.x==0.0){return vec2f(0.0);}
  var guess=atan2(y.x,x.x);
  if(y.x==0.0){guess=select(0.0,3.1415927,x.x<0.0);}
  let w=pSinCos(vec2f(guess,0.0));
  let side=pSub(pMul(y,w.zw),pMul(x,w.xy));
  let along=pAdd(pMul(x,w.zw),pMul(y,w.xy));
  let t=pDiv(side,along);
  return pAdd(vec2f(guess,0.0),t);
}
fn pLogSize(x:vec2f,y:vec2f)->vec2f{
  let top=max(abs(x.x),abs(y.x));
  if(top==0.0){return vec2f(0.0);}
  let k=i32((bitcast<u32>(top)>>23u)&255u)-127;
  let f=pPower(-k);
  let u=x*f;let v=y*f;
  let whole=pAdd(pProduct(f32(k),${Math.fround(Math.LN2).toExponential()}),vec2f(f32(k)*${Math.fround(Math.LN2 - Math.fround(Math.LN2)).toExponential()},0.0));
  return pAdd(0.5*pLog(pAdd(pMul(u,u),pMul(v,v))),whole);
}
fn pLength(x:vec2f,y:vec2f)->vec2f{
  let top=max(abs(x.x),abs(y.x));
  if(top==0.0){return vec2f(0.0);}
  let k=i32((bitcast<u32>(top)>>23u)&255u)-127;
  let u=x*pPower(-k);let v=y*pPower(-k);
  return pSqrt(pAdd(pMul(u,u),pMul(v,v)))*pPower(k);
}
// 主値の平方根。負の実軸では虚部を正とし、pAngle が π を返すのとそろえる。
fn pRoot(x:vec2f,y:vec2f)->vec4f{
  let size=pSqrt(0.5*pAdd(pLength(x,y),pAbs(x)));
  if(size.x==0.0){return vec4f(0.0);}
  let other=pDiv(0.5*y,size);
  return select(vec4f(size,other),vec4f(pAbs(other),select(size,-size,pNegative(y))),pNegative(x));
}
fn pRaise(x:vec2f,y:vec2f,size:vec2f,e:vec2f)->vec2f{
  if(x.x==0.0 && y.x==0.0){return vec2f(select(0.0,1.0,e.x==0.0),0.0);}
  return pExp(pMul(e,size));
}
`

// 途中の値が f32 の範囲を越える反復のための演算。(上位, 下位, 指数) で (上位+下位)*2^指数 を表し、組の桁数を保つ。
// 名前は組の演算の先頭の p を q に替えたもの。上位は 0 か、絶対値が [1,2) になる。
const WIDE_ZERO = '-1048576.0'
export const widePairFunctions = `
fn qFit(v:vec3f)->vec3f{
  let k=i32((bitcast<u32>(v.x)>>23u)&255u)-127;
  if(k== -127){return vec3f(0.0,0.0,${WIDE_ZERO});}
  return vec3f(v.xy*pPower(-k),v.z+f32(k));
}
fn qPlain(a:vec3f)->vec2f{return select(a.xy*pPower(i32(a.z)),vec2f(0.0),a.z< -126.0);}
fn qNegative(a:vec3f)->bool{return pNegative(a.xy);}
fn qAbs(a:vec3f)->vec3f{return vec3f(pAbs(a.xy),a.z);}
fn qAdd(a:vec3f,b:vec3f)->vec3f{
  let top=max(a.z,b.z);
  return qFit(vec3f(pAdd(a.xy*pPower(i32(a.z-top)),b.xy*pPower(i32(b.z-top))),top));
}
fn qSub(a:vec3f,b:vec3f)->vec3f{return qAdd(a,vec3f(-b.xy,b.z));}
fn qMul(a:vec3f,b:vec3f)->vec3f{return qFit(vec3f(pMul(a.xy,b.xy),a.z+b.z));}
fn qDiv(a:vec3f,b:vec3f)->vec3f{return qFit(vec3f(pDiv(a.xy,b.xy),a.z-b.z));}
fn qMax(a:vec3f,b:vec3f)->vec3f{return select(a,b,qNegative(qSub(a,b)));}
fn qFract(a:vec3f)->vec3f{return qFit(vec3f(pFract(qPlain(a)),0.0));}
fn qExp(a:vec3f)->vec3f{
  // 固定小数点でも扱えない大きさは、極と同じく無限大にする。
  if(a.z>=20.0){return select(vec3f(1e38*exp2(a.z),0.0,0.0),vec3f(0.0,0.0,${WIDE_ZERO}),qNegative(a));}
  let x=qPlain(a);
  let k=round(x.x*1.4426950408889634);
  return qFit(vec3f(pExpRest(x,k),k));
}
fn qSinCos(a:vec3f)->mat2x3f{let w=pSinCos(qPlain(a));return mat2x3f(qFit(vec3f(w.xy,0.0)),qFit(vec3f(w.zw,0.0)));}
fn qSinhCosh(a:vec3f)->mat2x3f{
  if(a.z<4.0){let w=pSinhCosh(qPlain(a));return mat2x3f(qFit(vec3f(w.xy,0.0)),qFit(vec3f(w.zw,0.0)));}
  let e=qExp(qAbs(a))-vec3f(0.0,0.0,1.0);
  return mat2x3f(select(e,vec3f(-e.xy,e.z),qNegative(a)),e);
}
fn qLogSize(x:vec3f,y:vec3f)->vec3f{
  let top=max(x.z,y.z);
  if(top==${WIDE_ZERO}){return vec3f(0.0,0.0,${WIDE_ZERO});}
  let size=pLogSize(x.xy*pPower(i32(x.z-top)),y.xy*pPower(i32(y.z-top)));
  return qFit(vec3f(pAdd(size,pAdd(pProduct(top,${Math.fround(Math.LN2).toExponential()}),vec2f(top*${Math.fround(Math.LN2 - Math.fround(Math.LN2)).toExponential()},0.0))),0.0));
}
fn qAngle(y:vec3f,x:vec3f)->vec3f{
  let top=max(x.z,y.z);
  return qFit(vec3f(pAngle(y.xy*pPower(i32(y.z-top)),x.xy*pPower(i32(x.z-top))),0.0));
}
fn qLength(x:vec3f,y:vec3f)->vec3f{
  let top=max(x.z,y.z);
  return qFit(vec3f(pLength(x.xy*pPower(i32(x.z-top)),y.xy*pPower(i32(y.z-top))),top));
}
fn qRaise(x:vec3f,y:vec3f,size:vec3f,e:vec3f)->vec3f{
  if(x.x==0.0 && y.x==0.0){return qFit(vec3f(select(0.0,1.0,e.x==0.0),0.0,0.0));}
  return qExp(qMul(e,size));
}
`

// 組の演算が確実に収まる大きさ。途中の値がこれを越えない式では、指数を分けた演算へ移ることがない。
const PAIR_LIMIT = 1e30
// 画素、固定した c、始点の座標の上限。
const coordinateReach = ({ frameTopLeft, frameBottomRight, juliaRe = 0, juliaIm = 0, juliaFixed, z0, z0Real, z0Imag }) => 2 * Math.max(
  ...[...frameTopLeft, ...frameBottomRight].map((v) => Math.abs(v.toNumber())),
  ...(juliaFixed ?? []).map((v) => Math.abs(toNumber(BigInt(v.bigInt), v.scale))),
  ...[juliaRe, juliaIm, z0Real ?? z0?.[0] ?? 0, z0Imag ?? z0?.[1] ?? 0].map(Math.abs),
)
/**
 * 脱出円の中の点から一回反復する間、すべての途中の値が組の範囲に収まることを、演算ごとの大きさの上限から確かめる。
 * 0 に近い値で割る演算（除算と偏角）は桁を失うことがあるので、確かめられない式として false を返す。
 */
export function staysPaired(program, task) {
  if (program.converge) return false
  // 周期を確かめる計算は、軌道の点から 1 より近い点も調べる。
  const inside = 1 + Math.max(Math.abs(task.escapeRadius ?? 4), coordinateReach(task))
  const { ops } = algebraicPowers(program), sizes = [inside, inside, inside, inside]
  const largest = (list) => Math.max(...list.map((i) => sizes[i]))
  for (const { kind, a, b } of ops) {
    // 対数は途中で大きさを 1 に揃えるので、f32 の指数の範囲で収まる。
    const size = {
      const: () => Math.abs(a),
      index: () => task.maxIter,
      '+': () => sizes[a] + sizes[b],
      '-': () => sizes[a] + sizes[b],
      '*': () => sizes[a] * sizes[b],
      abs: () => sizes[a],
      max: () => largest([a, b]),
      test: () => sizes[a],
      choose: () => largest(b),
      merge: () => largest(b),
      hypot: () => sizes[a] + sizes[b],
      rootx: () => 1 + sizes[a] + sizes[b],
      rooty: () => 1 + sizes[a] + sizes[b],
      fract: () => 1,
      logr: () => 100,
      // 大きな引数では、周期を引いた残りにも大きな誤差が残る。
      sin: () => (sizes[a] <= 1e4 ? 2 : Infinity),
      cos: () => (sizes[a] <= 1e4 ? 2 : Infinity),
      sinh: () => (sizes[a] <= 60 ? Math.exp(sizes[a]) : Infinity),
      cosh: () => (sizes[a] <= 60 ? Math.exp(sizes[a]) : Infinity),
      exp: () => (sizes[a] <= 60 ? Math.exp(sizes[a]) : Infinity),
      at: () => inside,
      delay: () => inside,
      read: () => inside,
    }[kind]?.()
    if (!(size < PAIR_LIMIT)) return false
    sizes.push(size)
  }
  return true
}

// 定数の遅延は直近の点だけ、固定した番号の参照はその点だけを標本ごとに残す。
export const historyLength = ({ ops }) => 1 + Math.max(-1, ...ops.filter(({ kind }) => kind === 'delay').map(({ a }) => a))
export const historyPoints = ({ ops }) => [...new Set(ops.filter(({ kind }) => kind === 'at').map(({ a }) => a))]
export function pairedHistory(program) {
  const length = historyLength(program), points = historyPoints(program)
  return `
${length ? `var<private> pairPast:array<vec4f,${length}>;` : ''}
${points.map((n) => `var<private> pairPoint${n}:vec4f;`).join('\n')}
fn pairKeep(n:u32,z:vec4f){
  ${points.map((n) => `if(n==${n}u){pairPoint${n}=z;}`).join('\n  ')}
  ${length ? `pairPast[n%${length}u]=z;` : ''}
  ${program.reads?.length ? 'savedPoints[u32(planAt(n,0u).x)]=z;' : ''}
}
fn pairPastAt(known:bool,index:f32,axis:u32)->vec2f{
  if(!known){return vec2f(0.0);}
  let n=u32(index);
  ${points.map((n) => `if(n==${n}u){return select(pairPoint${n}.xy,pairPoint${n}.zw,axis==1u);}`).join('\n  ')}
  ${length ? `let saved=pairPast[n%${length}u];return select(saved.xy,saved.zw,axis==1u);` : 'return vec2f(0.0);'}
}`
}

// 指数が半整数の定数になるべき。対数と指数関数を使わず、積と平方根だけで計算できる。
const halfExponent = (ops, op) => {
  const e = op?.kind === 'powr' && ops[op.b - 4]?.kind === 'const' ? ops[op.b - 4].a : 0
  return e > 0 && e <= 32 && e % 1 === 0.5 ? e : 0
}
export const hasHalfPower = ({ ops }) => ops.some((op) => halfExponent(ops, op))

// |z|^e·cos(e·arg z) と |z|^e·sin(e·arg z) を、z^(e-1/2)·√z の実部と虚部に置き換える。
function algebraicPowers({ ops, output }) {
  if (!hasHalfPower({ ops })) return { ops, output }
  const kept = [], renamed = new Map([0, 1, 2, 3].map((i) => [i, i])), powers = new Map()
  const add = (kind, a, b) => kept.push({ kind, a, b }) + 3
  const product = ([a, b], [c, d]) => [add('-', add('*', a, c), add('*', b, d)), add('+', add('*', a, d), add('*', b, c))]
  function power(x, y, e) {
    const key = `${x} ${y} ${e}`
    if (!powers.has(key)) {
      let value = [add('rootx', x, y), add('rooty', x, y)], square = [x, y]
      for (let k = Math.floor(e); k; k >>= 1) {
        if (k & 1) value = product(value, square)
        if (k > 1) square = product(square, square)
      }
      powers.set(key, value)
    }
    return powers.get(key)
  }
  // 積が |z|^e と、同じ z の偏角の e 倍の余弦・正弦からなるときだけ、その成分を返す。
  function part(radius, wave) {
    const size = ops[radius - 4], e = halfExponent(ops, size), turn = ops[wave - 4]
    if (!e || !['cos', 'sin'].includes(turn?.kind)) return null
    const base = ops[size.a - 4], multiple = ops[turn.a - 4]
    if (multiple?.kind !== '*') return null
    const angle = [multiple.a, multiple.b].map((i) => ops[i - 4]).find((op) => op?.kind === 'angle')
    const factor = [multiple.a, multiple.b].map((i) => ops[i - 4]).find((op) => op?.kind === 'const')
    if (factor?.a !== e || angle?.a !== base.a || angle.b !== base.b) return null
    return power(visit(base.a), visit(base.b), e)[turn.kind === 'cos' ? 0 : 1]
  }
  function visit(i) {
    if (renamed.has(i)) return renamed.get(i)
    const op = ops[i - 4]
    let k = op.kind === '*' ? part(op.a, op.b) ?? part(op.b, op.a) : null
    if (k === null) {
      const leaf = ['const', 'index', 'at', 'delay', 'read'].includes(op.kind)
      const a = leaf ? op.a : visit(op.a)
      const b = leaf || op.kind === 'test' || op.b === undefined ? op.b : Array.isArray(op.b) ? op.b.map(visit) : visit(op.b)
      k = kept.push({ ...op, a, b }) + 3
    }
    renamed.set(i, k)
    return k
  }
  return { output: output.map(visit), ops: kept }
}

// 演算列を組の精度で一回評価する関数。z と c は (実部上位, 実部下位, 虚部上位, 虚部下位)。
// 履歴を読む式は pairedHistory と組み合わせ、反復の前に pairKeep でその点を残す。
// c だけで決まる部分は、name に Hold を付けた関数で画素ごとに一度だけ求める。
// 収束式では、次の点を求める途中の残差も pairBound に残す。
// split では、指数関数より後の演算だけ指数を分ける。手前は組のまま計算でき、途中の値が f32 の範囲を越えても計算し直さずに済む。
export function pairedStep({ reads, bound, ...source }, name, split = false) {
  const { ops, output: all } = algebraicPowers({ ...source, output: [...source.output, ...(bound ?? [])] })
  const output = all.slice(0, 2), rest = bound && all.slice(2)
  const { fixed, needed } = parameterOnly({ ops, output }) ?? {}
  const far = split ? grownValues(ops) : null
  const plain = (i) => (far?.[i] ? `qPlain(v${i})` : `v${i}`)
  const body = pairedBody(ops, all, fixed && ((k) => !fixed[k + 4]), false, far)
  return `
${needed ? `var<private> ${name}Held:array<vec2f,${needed.length}>;` : ''}
fn ${name}Hold(c:vec4f){
  ${needed ? `let v2=c.xy;let v3=c.zw;
  ${pairedBody(ops, needed, (k) => fixed[k + 4])}
  ${needed.map((i, k) => `${name}Held[${k}]=v${i};`).join('')}` : ''}
}
fn ${name}(z:vec4f,c:vec4f,n:f32)->vec4f{
  let v0=z.xy;let v1=z.zw;let v2=c.xy;let v3=c.zw;
  ${historyReads({ ops, reads }, 'u32(n)', (r, k, slot) => `let read${r}=recallPair(${k},${slot});`)}
  ${needed?.map((i, k) => `let v${i}=${name}Held[${k}];`).join('') ?? ''}
  ${body}${rest ? `\n  pairBound=vec2f(${plain(rest[0])}.x,${plain(rest[1])}.x);` : ''}
  return vec4f(${plain(output[0])},${plain(output[1])});
}`
}

const LEAVES = new Set(['const', 'index', 'at', 'delay', 'read'])
// べきは対数の入力も読む。
const operands = ({ kind, a, b }, ops) => (LEAVES.has(kind) ? [] : kind === 'test' ? [a]
  : [a, ...(Array.isArray(b) ? b : [b]), ...(kind === 'powr' ? [ops[a - 4].a, ops[a - 4].b] : [])].filter(Number.isInteger))
// 指数関数から後の、桁違いに大きくなり得る値。
const GROWING = new Set(['exp', 'sinh', 'cosh', 'powr'])
function grownValues(ops) {
  const far = []
  ops.forEach((op, k) => { far[k + 4] = GROWING.has(op.kind) || operands(op, ops).some((i) => far[i]) })
  return far
}
// c だけで決まる値は組で残すので、そこに大きくなり得る値を含む式では、指数を部分的に分けない。
export function canSplit({ bound, ...program }) {
  const { ops, output } = algebraicPowers({ ...program, output: [...program.output, ...(bound ?? [])] })
  const far = grownValues(ops)
  return far.some(Boolean) && !parameterOnly({ ops, output })?.needed.some((i) => far[i]) &&
    !findRepeats({ ops, output })?.some(({ length, at }) => length && Array.from({ length }, (_, j) => at(0, j).id).some((i) => far[i]))
}

const COSTLY = new Set(['exp', 'sin', 'cos', 'sinh', 'cosh', 'logr', 'angle', 'powr'])
const BRANCHES = new Set(['merge', 'choose'])
// 分岐の片側だけが使う重い計算を探す。同じ条件の分岐はまとめる。
function lazySides(ops, keep, subset) {
  const active = (k) => k >= 0 && ops[k].kind !== 'const' && (!subset || subset(k)), users = ops.map(() => [])
  ops.forEach((op, k) => { if (active(k)) for (const i of operands(op, ops)) if (i > 3) users[i - 4].push(k) })
  const kept = new Set(keep), blocks = new Map(), inner = new Set()
  for (let k = ops.length - 1; k >= 0; k--) {
    if (!BRANCHES.has(ops[k].kind) || !active(k) || inner.has(k) || blocks.has(k)) continue
    const merges = [k]
    while (active(merges[0] - 1) && !inner.has(merges[0] - 1) && ops[merges[0] - 1].kind === ops[k].kind && ops[merges[0] - 1].a === ops[k].a) merges.unshift(merges[0] - 1)
    const sides = [0, 1].map((side) => {
      const own = new Set()
      for (let i = merges[0] - 1; i >= 0; i--) {
        const id = i + 4
        if (!active(i) || inner.has(i) || blocks.has(i) || kept.has(id) || !users[i].length) continue
        if (users[i].every((u) => own.has(u) || (merges.includes(u) && ops[u].b[side] === id && ops[u].b[1 - side] !== id && ops[u].a !== id))) own.add(i)
      }
      return own
    })
    if (!sides.some((own) => [...own].some((i) => COSTLY.has(ops[i].kind)))) continue
    for (const i of merges) blocks.set(i, { merges, sides })
    for (const own of sides) for (const i of own) inner.add(i)
  }
  return blocks.size ? { blocks, inner } : null
}

// 同じ演算列を、途中の値の指数を分けて計算する関数。f32 の範囲を越えた反復だけで使う。
export function widePairedStep({ ops, output, reads, bound }, name) {
  return `
fn ${name}(z:vec4f,c:vec4f,n:f32)->vec4f{
  let v0=qFit(vec3f(z.xy,0.0));let v1=qFit(vec3f(z.zw,0.0));let v2=qFit(vec3f(c.xy,0.0));let v3=qFit(vec3f(c.zw,0.0));
  ${historyReads({ ops, reads }, 'u32(n)', (r, k, slot) => `let read${r}=recallPair(${k},${slot});`)}
  ${pairedBody(ops, [...output, ...(bound ?? [])], undefined, true)}${bound ? `\n  let rest0=qPlain(v${bound[0]});
  let rest1=qPlain(v${bound[1]});
  pairBound=vec2f(rest0.x,rest1.x);
  pairBoundLow=vec2f(rest0.y,rest1.y);` : ''}
  let point=vec4f(qPlain(v${output[0]}),qPlain(v${output[1]}));
  // ここで値が決まらないのは 0 による除算だけなので、固定小数点の計算と同じ極の値にする。
  return select(point,vec4f(1e20,0.0,0.0,0.0),pOverflowed(point));
}`
}
const wideLiteral = (value) => {
  const k = value ? Math.floor(Math.log2(Math.abs(value))) : 0
  const [high, low] = splitPair(value * 2 ** -k)
  return value ? `vec3f(${high.toExponential()},${low.toExponential()},${k.toFixed(1)})` : `vec3f(0.0,0.0,${WIDE_ZERO})`
}

// 演算列のうち subset に当たる部分を並べる。定数は使う側ごとに置く。wide は指数を分けた演算で書く。
// far は、指数を分けて書く値の印。分岐の片側だけが使う重い計算は、その側の画素だけが行う。
function pairedBody(ops, output, subset, wide = false, far = null, lazy = lazySides(ops, output, subset), nested = false) {
  const chosen = (k) => (!subset || subset(k)) && !lazy?.inner.has(k)
  const outside = lazy ? ops.flatMap((op, k) => (lazy.inner.has(k) ? operands(op, ops) : [])) : []
  let parts = findRepeats({ ops, output }, chosen, [...output, ...outside])
  const repeats = (test) => parts?.some(({ length, count, at }) => length && Array.from({ length: length * count }, (_, j) => at(0, j).k).some(test))
  if (lazy && repeats((k) => lazy.blocks.has(k))) return pairedBody(ops, output, subset, wide, far, null, nested)
  // ループの変数は型が一つなので、指数を分ける値を含む並びは展開したままにする。
  if (far && repeats((k) => far[k + 4])) parts = null
  // 正弦と余弦、双曲線関数の組は、同じ引数なら一度だけ計算する。ループの中と外では共有しない。
  const calls = { sin: 'pSinCos', cos: 'pSinCos', sinh: 'pSinhCosh', cosh: 'pSinhCosh', rootx: 'pRoot', rooty: 'pRoot' }
  const scopes = new Map((parts ?? []).flatMap(({ length, at }, p) => Array.from({ length: length ?? 0 }, (_, j) => [at(0, j).k, p])))
  const groups = new Map(), groupOf = ({ kind, a, b }, k) => `${calls[kind]} ${a} ${b} ${scopes.get(k)}`
  const inLoop = new Set((parts ?? []).flatMap(({ length, count, at }) => Array.from({ length: length ? length * (count - 1) : 0 }, (_, j) => at(1, j).k)))
  ops.forEach((op, k) => {
    if (!calls[op.kind] || inLoop.has(k) || !chosen(k)) return
    const key = groupOf(op, k)
    groups.set(key, [...(groups.get(key) ?? []), k])
  })
  const constant = wide ? wideLiteral : literal, type = wide ? 'vec3f' : 'vec2f'
  const loose = new Set(['index', 'at', 'delay', 'read'])
  const split = (k) => wide || !!far?.[k + 4]
  const input = (j, wanted) => (far && wanted && Number.isInteger(j) && !far[j] ? `qFit(vec3f(v${j},0.0))` : `v${j}`)
  const line = (op, k) => {
    const block = lazy?.blocks.get(k)
    if (block) {
      if (block.merges[0] !== k) return ''
      const [yes, no] = block.sides.map((own, side) => {
        const results = block.merges.map((i) => ops[i].b[side])
        const used = new Set([...results, ...[...own].flatMap((i) => operands(ops[i], ops))].filter((i) => ops[i - 4]?.kind === 'const'))
        // 級数のループは使う定数も自分で置くので、内側の範囲に入れる。
        return `${[...used].map((i) => line(ops[i - 4], i - 4)).join('')}{
${own.size ? pairedBody(ops, results, (i) => own.has(i), wide, far, null, true) : ''}
${block.merges.map((i, j) => `v${i + 4}=${input(results[j], split(i))};`).join('')}}`
      })
      return `${block.merges.map((i) => `var v${i + 4}:${split(i) ? 'vec3f' : 'vec2f'};`).join('')}
if(${split(op.a - 4) ? 'q' : 'p'}Negative(v${op.a})){${yes}}else{${no}}`
    }
    const text = pairedLine(op, k)
    if (!split(k)) return text
    return loose.has(op.kind) ? text.replace(/=(.*);$/, '=qFit(vec3f($1,0.0));') : text.replace(/\bp(?=[A-Z])/g, 'q')
  }
  const pairedLine = ({ kind, a, b }, k) => {
    const i = k + 4, V = (j) => input(j, split(k))
    if (calls[kind]) {
      const first = kind.startsWith('sin') || kind === 'rootx', call = `${calls[kind]}(${V(a)}${kind.startsWith('root') ? `,${V(b)}` : ''})`
      const part = split(k) ? (first ? '[0]' : '[1]') : first ? '.xy' : '.zw', group = groups.get(groupOf(ops[k], k))
      if (group.length < 2) return `let v${i}=${call}${part};`
      const holder = `w${group[0] + 4}`
      return `${group[0] === k ? `let ${holder}=${call};` : ''}let v${i}=${holder}${part};`
    }
    const value = {
      const: () => constant(a),
      index: () => 'vec2f(n,0.0)',
      '+': () => `pAdd(${V(a)},${V(b)})`,
      '-': () => `pSub(${V(a)},${V(b)})`,
      '*': () => `pMul(${V(a)},${V(b)})`,
      '/': () => `pDiv(${V(a)},${V(b)})`,
      abs: () => `pAbs(${V(a)})`,
      max: () => `pMax(${V(a)},${V(b)})`,
      test: () => V(a),
      choose: () => `select(${V(b[1])},${V(b[0])},pNegative(${V(a)}))`,
      merge: () => `select(${V(b[1])},${V(b[0])},pNegative(${V(a)}))`,
      hypot: () => `pLength(${V(a)},${V(b)})`,
      fract: () => `pFract(${V(a)})`,
      exp: () => `pExp(${V(a)})`,
      logr: () => `pLogSize(${V(a)},${V(b)})`,
      angle: () => `pAngle(${V(b)},${V(a)})`,
      powr: () => `pRaise(${V(ops[a - 4]?.a)},${V(ops[a - 4]?.b)},${V(a)},${V(b)})`,
      at: () => `pairPastAt(n-${a}.0>=0.0,${a}.0,${b}u)`,
      delay: () => `pairPastAt(n-${a}.0>=0.0,n-${a}.0,${b}u)`,
      read: () => `read${a}.${b ? 'zw' : 'xy'}`,
    }[kind]?.()
    if (value === undefined) throw new Error('Unsupported paired operation: ' + kind)
    return `let v${i}=${value};`
  }
  return parts ? emitRepeats({ ops }, parts, {
    line,
    types: [['v', type]],
    constant: (id, values, table) => (wide
      ? `let v${id}=${table(values.map((v) => wideLiteral(v).replace('vec3f', 'vec4f').replace(')', ',0.0)')), 'vec4f')}.xyz;`
      : `let v${id}=${table(values.map(literal), type)};`),
  }) : ops.map((op, k) => ((op.kind === 'const' ? !nested : chosen(k)) ? line(op, k) : '')).filter(Boolean).join('\n  ')
}

const pairedKinds = new Set([
  'const', 'index', '+', '-', '*', '/', 'abs', 'max', 'test', 'choose', 'merge', 'hypot', 'fract',
  'exp', 'sin', 'cos', 'sinh', 'cosh', 'logr', 'angle', 'powr', 'at', 'delay', 'read',
])
export function canPair(formula, program = deltaProgram(formula)) {
  const parts = program && [program, ...(program.converge ? [program.converge.seed, program.converge.residual] : [])]
  return !!parts && parts.every(({ ops }) => ops.every(({ kind }) => pairedKinds.has(kind))) ? program : null
}
