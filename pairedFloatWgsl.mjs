// 単精度 2 個の組（上位・下位）で約 48 bit の仮数を持つ WGSL 演算。
// WGSL は加算の並べ替えを許すため、誤差を取り出す計算は最適化で消えることがある（Metal では NaN になった）。
// 各演算の結果を、実行時まで 0 と分からない値との XOR に通し、並べ替えの単位をそこで区切る。
import { deltaProgram } from './customPerturbation.mjs'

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

// 呼び出し側は、実行の先頭で pairGuard に 0 を入れる。
export const pairedFloatFunctions = `
var<private> pairGuard:u32;
fn kept(v:f32)->f32{return bitcast<f32>(bitcast<u32>(v)^pairGuard);}
fn pQuick(a:f32,b:f32)->vec2f{let s=kept(a+b);return vec2f(s,b-kept(s-a));}
fn pSum(a:f32,b:f32)->vec2f{let s=kept(a+b);let t=kept(s-a);return vec2f(s,kept(a-kept(s-t))+kept(b-t));}
fn pProduct(a:f32,b:f32)->vec2f{let p=kept(a*b);return vec2f(p,fma(a,b,-p));}
fn pAdd(a:vec2f,b:vec2f)->vec2f{let s=pSum(a.x,b.x);return pQuick(s.x,s.y+(a.y+b.y));}
fn pSub(a:vec2f,b:vec2f)->vec2f{return pAdd(a,-b);}
fn pMul(a:vec2f,b:vec2f)->vec2f{let p=pProduct(a.x,b.x);return pQuick(p.x,fma(a.x,b.y,fma(a.y,b.x,p.y)));}
fn pScale(a:vec2f,k:f32)->vec2f{let p=pProduct(a.x,k);return pQuick(p.x,fma(a.y,k,p.y));}
fn pDiv(a:vec2f,b:vec2f)->vec2f{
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
fn pExp(a:vec2f)->vec2f{
  if(a.x>88.0){return vec2f(1e38,0.0);}
  if(a.x< -87.0){return vec2f(0.0);}
  let k=round(a.x*1.4426950408889634);
  let r=pAdd(pAdd(a,-pProduct(k,${Math.fround(Math.LN2).toExponential()})),vec2f(-k*${Math.fround(Math.LN2 - Math.fround(Math.LN2)).toExponential()},0.0));
  return ${horner('r', inverseFactorials.slice(0, 13), 7)}*pPower(i32(k));
}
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
fn pRaise(x:vec2f,y:vec2f,size:vec2f,e:vec2f)->vec2f{
  if(x.x==0.0 && y.x==0.0){return vec2f(select(0.0,1.0,e.x==0.0),0.0);}
  return pExp(pMul(e,size));
}
`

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
}
fn pairPastAt(known:bool,index:f32,axis:u32)->vec2f{
  if(!known){return vec2f(0.0);}
  let n=u32(index);
  ${points.map((n) => `if(n==${n}u){return select(pairPoint${n}.xy,pairPoint${n}.zw,axis==1u);}`).join('\n  ')}
  ${length ? `let saved=pairPast[n%${length}u];return select(saved.xy,saved.zw,axis==1u);` : 'return vec2f(0.0);'}
}`
}

// 演算列を組の精度で一回評価する関数。z と c は (実部上位, 実部下位, 虚部上位, 虚部下位)。
// 履歴を読む式は pairedHistory と組み合わせ、反復の前に pairKeep でその点を残す。
export function pairedStep({ ops, output }, name) {
  const lines = ops.map(({ kind, a, b }, k) => {
    const i = k + 4, V = (j) => `v${j}`
    const value = {
      const: () => literal(a),
      index: () => 'vec2f(n,0.0)',
      '+': () => `pAdd(${V(a)},${V(b)})`,
      '-': () => `pSub(${V(a)},${V(b)})`,
      '*': () => (a === b ? `pMul(${V(a)},${V(a)})` : `pMul(${V(a)},${V(b)})`),
      '/': () => `pDiv(${V(a)},${V(b)})`,
      abs: () => `pAbs(${V(a)})`,
      max: () => `pMax(${V(a)},${V(b)})`,
      test: () => V(a),
      choose: () => `select(${V(b[1])},${V(b[0])},pNegative(${V(a)}))`,
      merge: () => `select(${V(b[1])},${V(b[0])},pNegative(${V(a)}))`,
      hypot: () => `pLength(${V(a)},${V(b)})`,
      fract: () => `pFract(${V(a)})`,
      exp: () => `pExp(${V(a)})`,
      sin: () => `pSinCos(${V(a)}).xy`,
      cos: () => `pSinCos(${V(a)}).zw`,
      sinh: () => `pSinhCosh(${V(a)}).xy`,
      cosh: () => `pSinhCosh(${V(a)}).zw`,
      logr: () => `pLogSize(${V(a)},${V(b)})`,
      angle: () => `pAngle(${V(b)},${V(a)})`,
      powr: () => `pRaise(${V(ops[a - 4]?.a)},${V(ops[a - 4]?.b)},${V(a)},${V(b)})`,
      at: () => `pairPastAt(n-${a}.0>=0.0,${a}.0,${b}u)`,
      delay: () => `pairPastAt(n-${a}.0>=0.0,n-${a}.0,${b}u)`,
    }[kind]?.()
    if (value === undefined) throw new Error('Unsupported paired operation: ' + kind)
    return `let v${i}=${value};`
  })
  // 正弦と余弦、双曲線関数の組は、同じ引数なら一度だけ計算する。
  const shared = new Map()
  const body = lines.map((line) => line.replace(/(pSinCos|pSinhCosh)\((v\d+)\)\.(xy|zw)/, (_, call, input, part) => {
    const key = `${call}${input}`
    return shared.has(key) ? `${shared.get(key)}.${part}` : `${call}(${input}).${part}`
  }))
  const firstUse = new Map()
  ops.forEach(({ kind, a }, k) => {
    const call = { sin: 'pSinCos', cos: 'pSinCos', sinh: 'pSinhCosh', cosh: 'pSinhCosh' }[kind]
    if (!call) return
    const key = call + 'v' + a
    if (firstUse.has(key)) {
      const { at, holder } = firstUse.get(key)
      if (!shared.has(key)) {
        shared.set(key, holder)
        body[at] = `let ${holder}=${call}(v${a});${lines[at].replace(/=.*/, `=${holder}.${/^sin/.test(ops[at].kind) ? 'xy' : 'zw'};`)}`
      }
      body[k] = `let v${k + 4}=${shared.get(key)}.${/^sin/.test(kind) ? 'xy' : 'zw'};`
    } else firstUse.set(key, { at: k, holder: `w${k + 4}` })
  })
  return `
fn ${name}(z:vec4f,c:vec4f,n:f32)->vec4f{
  let v0=z.xy;let v1=z.zw;let v2=c.xy;let v3=c.zw;
  ${body.join('\n  ')}
  return vec4f(v${output[0]},v${output[1]});
}`
}

const pairedKinds = new Set([
  'const', 'index', '+', '-', '*', '/', 'abs', 'max', 'test', 'choose', 'merge', 'hypot', 'fract',
  'exp', 'sin', 'cos', 'sinh', 'cosh', 'logr', 'angle', 'powr', 'at', 'delay',
])
export function canPair(formula) {
  const program = deltaProgram(formula)
  const parts = program && [program, ...(program.converge ? [program.converge.seed, program.converge.residual] : [])]
  return !!parts && parts.every(({ ops }) => ops.every(({ kind }) => pairedKinds.has(kind))) ? program : null
}
