// TIA: GPU で軌道と三角不等式平均の包囲区間を計算し、CPU の色量子化が
// 区間全体で同じ画素だけ採用する。丸め境界・不正値・未対応式は既存 CPU ワーカーで補う。
import { perturbationProgram } from './customPerturbation.mjs'
import { CustomDeepZoom, needsCustomDeepZoom } from './customDeepZoom.mjs'
import { coordinateMask, BAILOUT_SMOOTH } from './sharedCalculations.mjs'
import { COLOR_PATTERN, DEFAULT_ORBIT_TRAP_CYCLES, DEFAULT_ORBIT_TRAP_PATTERN_COLORS, makeOrbitTrapColorFn } from './palette.js'
import { getQuadraticOrbitVariant } from './customFunctionParser.mjs'
import { createWorkerFrom, mandelbrotWorkerScript } from './workerLoader.mjs'

const TILE = 16
const caches = new WeakMap()
const BASIC = new Set(['const','index','+','-','*','/','max','abs','hypot','fract','test','choose','sin','cos','sinh','cosh','exp','at','delay'])
const isCustom = task => task.fractalType === 'custom' || task.fractalType === 'julia-custom' || needsCustomDeepZoom(task)
const isJulia = task => task.fractalType === 'julia' || task.fractalType === 'julia-custom'
const formula = task => task.fractalType === 'mandelbrot' || task.fractalType === 'julia' ? 'z^2+c' : task.iterationFunction || 'z^2+c'
function programFor(task) {
  try {
    const program = perturbationProgram(formula(task)), ops = BASIC
    return program && !program.dynamic && program.ops.length <= 128 && program.ops.every(o=>!(['at','delay'].includes(o.kind)) || o.a<=32) && program.ops.every(o => ops.has(o.kind) && (o.kind !== 'const' || Number.isFinite(o.a) && Math.abs(o.a) <= 1e20)) ? program : null
  } catch { return null }
}
export function canRenderTiaGpu(task) {
  return !!programFor(task) && task.supersampling!==1 && (task.maxIter ?? task.max_iter) <= 100000 && Number.isFinite(task.escapeRadius ?? 4)
}

// WGSLのf32丸め方向に依存せず、整数仮数と明示的な誤差包囲でCPUの値域を含める。
const commonArithmetic = /* wgsl */ `
fn q(a:C)->I{return aadd(amul(a.x,a.x),amul(a.y,a.y));}
fn norm(a:C)->I{return ahypot(a.x,a.y);}
fn csub(a:C,b:C)->C{return C(asub(a.x,b.x),asub(a.y,b.y));}
fn cadd(a:C,b:C)->C{return C(aadd(a.x,b.x),aadd(a.y,b.y));}
fn adot(a:C,b:C)->I{return aadd(amul(a.x,b.x),amul(a.y,b.y));}
fn same(a:I,b:I)->bool{return a.v==b.v && a.e==0.0 && b.e==0.0;}
fn bulb(c:C)->bool{
  let x=asub(c.x,lit(0.25,0.0));let yy=amul(c.y,c.y);let r=aadd(amul(x,x),yy);
  let p=aadd(c.x,lit(1.0,0.0));
  return hi(aadd(amul(p,p),yy))<0.0624 || hi(asub(amul(r,aadd(r,x)),amul(lit(0.25,0.0),yy)))< -0.0001;
}
fn term(z:C,c:C,cn:I)->I{
  let d=csub(z,c);let dn=norm(d);let zn=norm(z);
  // 元の倍精度式は減算を行うため、恒等変形で消えた丸め誤差も包囲する。
  let cpuRound=0x1p-47*(mag(dn)+mag(cn)+mag(zn)+TINY);
  let denLow=2.0*min(lo(dn),lo(cn))-cpuRound;
  let denHigh=2.0*min(hi(dn),hi(cn))+cpuRound;
  if(denHigh<=1e-10){return lit(0.0,0.0);}
  if(!(denLow>1e-10)){fault=true;return lit(0.0,1e28);}
  // 差が小さい区間では元の式を直接評価。誤差が増幅する区間は安定式を使用。
  if(mag(zn)<32.0*denLow){
    var m=cn;if(iszero(dn.w)||(!iszero(cn.w)&&(dn.w.x<cn.w.x||(dn.w.x==cn.w.x&&less(dn.w.m,cn.w.m))))){m=dn;}
    if(lo(dn)<=hi(cn)&&lo(cn)<=hi(dn)){m=wide(m.w,max(dn.e,cn.e));}
    let v=adiv(asub(zn,aabs(asub(dn,cn))),amul(lit(2.0,0.0),m));
    return wide(v.w,v.e+(1.0+mag(v))*cpuRound/denLow);
  }
  // 安定な三角恒等式。大きな z で |z|-|z-c| を f32 で直接引かない。
  var a:I;
  if(lo(dn)>=hi(cn)){
    a=adiv(adiv(adot(cadd(d,z),c),aadd(zn,dn)),cn);
  }else if(lo(cn)>hi(dn)){
    a=adiv(adiv(adot(cadd(z,c),d),aadd(zn,cn)),dn);
  }else{
    let x=adiv(adiv(adot(cadd(d,z),c),aadd(zn,dn)),cn);
    let y=adiv(adiv(adot(cadd(z,c),d),aadd(zn,cn)),dn);
    a=raw(x.v,max(x.e,abs(y.v-x.v)+y.e));
  }
  let v=aadd(lit(0.5,0.0),amul(lit(0.5,0.0),a));
  return wide(v.w,v.e+(1.0+mag(v))*cpuRound/denLow);
}
`
// 48bit 仮数をu32整数演算だけで保持。fma・特殊な丸めモードを要求しない。
const wideArithmetic = /* wgsl */ `
struct W { m:vec2u, x:i32, sg:bool }
struct I { v:f32, e:f32, w:W }
struct C { x:I, y:I }
var<private> fault:bool;
const EPS=0x1p-21;
const TINY=0x1p-110;
const WEPS=0x1p-41;
fn zeroW()->W{return W(vec2u(0u),0,false);}
fn iszero(a:W)->bool{return all(a.m==vec2u(0u));}
fn rshift(a:vec2u,n:u32)->vec2u{if(n==0u){return a;}if(n<32u){return vec2u((a.x>>n)|(a.y<<(32u-n)),a.y>>n);}if(n<64u){return vec2u(a.y>>(n-32u),0u);}return vec2u(0u);}
fn lshift(a:vec2u,n:u32)->vec2u{if(n==0u){return a;}if(n<32u){return vec2u(a.x<<n,(a.y<<n)|(a.x>>(32u-n)));}if(n<64u){return vec2u(0u,a.x<<(n-32u));}return vec2u(0u);}
fn addU(a:vec2u,b:vec2u)->vec2u{let low=a.x+b.x;return vec2u(low,a.y+b.y+u32(low<a.x));}
fn subU(a:vec2u,b:vec2u)->vec2u{return vec2u(a.x-b.x,a.y-b.y-u32(a.x<b.x));}
fn less(a:vec2u,b:vec2u)->bool{return a.y<b.y||(a.y==b.y&&a.x<b.x);}
fn normW(m:vec2u,x:i32,sg:bool)->W{
  if(all(m==vec2u(0u))){return zeroW();}if(m.y>=65536u){return W(rshift(m,1u),x+1,sg);}
  var shift=0u;if(m.y!=0u){shift=countLeadingZeros(m.y)-16u;}else{shift=countLeadingZeros(m.x)+16u;}
  return W(lshift(m,shift),x-i32(shift),sg);
}
fn approx(a:W)->f32{
  if(iszero(a)||a.x< -120){return 0.0;}
  if(a.x>99){fault=true;return 0.0;}
  let v=ldexp(f32(a.m.y)*0x1p-15+f32(a.m.x)*0x1p-47,a.x);return select(v,-v,a.sg);
}
fn fromFloat(v:f32)->W{
  let bits=bitcast<u32>(v);let x=i32((bits>>23u)&255u)-127;
  if(x< -120){return zeroW();}if(x>99){fault=true;return zeroW();}
  let m=(bits&0x7fffffu)|0x800000u;return W(vec2u(m<<24u,m>>8u),x,(bits>>31u)!=0u);
}
fn wneg(a:W)->W{return W(a.m,a.x,!a.sg);}
fn wadd(a:W,b:W)->W{
  if(iszero(a)){return b;}if(iszero(b)){return a;}
  var large=a;var small=b;if(a.x<b.x){large=b;small=a;}
  let s=rshift(small.m,u32(large.x-small.x));
  if(large.sg==small.sg){return normW(addU(large.m,s),large.x,large.sg);}
  if(less(large.m,s)){return normW(subU(s,large.m),large.x,small.sg);}
  return normW(subU(large.m,s),large.x,large.sg);
}
fn wsub(a:W,b:W)->W{return wadd(a,wneg(b));}
fn col(p:vec3u,carry:u32)->vec2u{let low=(p.x&65535u)+(p.y&65535u)+(p.z&65535u)+carry;return vec2u(low&65535u,(p.x>>16u)+(p.y>>16u)+(p.z>>16u)+(low>>16u));}
fn wmul(a:W,b:W)->W{
  if(iszero(a)||iszero(b)){return zeroW();}
  let x=vec3u(a.m.x&65535u,a.m.x>>16u,a.m.y);let y=vec3u(b.m.x&65535u,b.m.x>>16u,b.m.y);
  let c0=col(vec3u(x.x*y.x,0u,0u),0u);let c1=col(vec3u(x.x*y.y,x.y*y.x,0u),c0.y);
  let c2=col(vec3u(x.x*y.z,x.y*y.y,x.z*y.x),c1.y);let c3=col(vec3u(x.y*y.z,x.z*y.y,0u),c2.y);let c4=col(vec3u(x.z*y.z,0u,0u),c3.y);let c5=c4.y;
  if(c5>=32768u){return W(vec2u(c3.x|(c4.x<<16u),c5),a.x+b.x+1,a.sg!=b.sg);}
  return W(vec2u((c2.x>>15u)|(c3.x<<1u)|(c4.x<<17u),(c4.x>>15u)|(c5<<1u)),a.x+b.x,a.sg!=b.sg);
}
// f32の商から48bitの残差を一度補正。精度の保証はadivの最終残差による。
fn wdiv(a:W,b:W)->W{
  let q=fromFloat(approx(a)/approx(b));
  let residual=wsub(a,wmul(b,q));
  return wadd(q,fromFloat(approx(residual)/approx(b)));
}
fn wide(w:W,e:f32)->I{
  let v=approx(w);let r=e*(1.0+0x1p-18)+TINY;
  if(!(abs(v)<1e30 && r>=0.0 && r<1e28)){fault=true;return I(0.0,1e28,zeroW());}
  return I(v,r,w);
}
fn lit(v:f32,e:f32)->I{return I(v,e,fromFloat(v));}
fn exactZero(a:I)->bool{return a.e==0.0 && iszero(a.w);}
fn raw(v:f32,e:f32)->I{return wide(fromFloat(v),e+abs(v)*EPS);}
fn lo(a:I)->f32{return a.v-a.e-abs(a.v)*EPS-TINY;}
fn hi(a:I)->f32{return a.v+a.e+abs(a.v)*EPS+TINY;}
fn mag(a:I)->f32{return (abs(a.v)+a.e)*(1.0+EPS)+TINY;}
fn aadd(a:I,b:I)->I{if(exactZero(a)){return b;}if(exactZero(b)){return a;}return wide(wadd(a.w,b.w),a.e+b.e+WEPS*(mag(a)+mag(b)));}
fn asub(a:I,b:I)->I{if(exactZero(b)){return a;}if(exactZero(a)){return I(-b.v,b.e,wneg(b.w));}if(a.e==0.0&&b.e==0.0&&a.w.x==b.w.x&&a.w.sg==b.w.sg&&all(a.w.m==b.w.m)){return lit(0.0,0.0);}return wide(wsub(a.w,b.w),a.e+b.e+WEPS*(mag(a)+mag(b)));}
fn amul(a:I,b:I)->I{if(exactZero(a)||exactZero(b)){return lit(0.0,0.0);}return wide(wmul(a.w,b.w),mag(a)*b.e+mag(b)*a.e+WEPS*mag(a)*mag(b));}
// 逆数の反復そのものの精度を仮定せず、計算した商の残差と分母の下界で誤差を包囲。
fn adiv(a:I,b:I)->I{
  let d=abs(b.v)-b.e-abs(b.v)*EPS;if(!(d>1e-30)){fault=true;return lit(0.0,1e28);}
  let k=wdiv(a.w,b.w);let v=approx(k);let residual=abs(approx(wsub(a.w,wmul(b.w,k))))*(1.0+EPS);
  return wide(k,(a.e+abs(v)*(1.0+EPS)*b.e+residual+0x1p-38*(mag(a)+mag(b)*abs(v)))/d);
}
fn aabs(a:I)->I{return wide(W(a.w.m,a.w.x,false),a.e);}
fn amax(a:I,b:I)->I{
  if(lo(a)>hi(b)){return a;}if(lo(b)>hi(a)){return b;}
  return raw(max(a.v,b.v),max(a.e,b.e)+WEPS*max(mag(a),mag(b)));
}
fn asqrt(a:I)->I{
  if(hi(a)<=1e-30){return raw(0.0,sqrt(max(hi(a),0.0))+TINY);}
  if(!(a.v>1e-30)){return raw(0.0,sqrt(max(hi(a),0.0)));}
  // 平方根も同じ残差補正。初期近似の丸め方向・FMA融合は前提にしない。
  var k=fromFloat(sqrt(a.v));
  k=wadd(k,fromFloat(approx(wsub(a.w,wmul(k,k)))/(2.0*approx(k))));
  let r=approx(k);if(!(r>1e-20)){fault=true;return lit(0.0,1e28);}
  let residual=abs(approx(wsub(a.w,wmul(k,k))))*(1.0+EPS);
  return wide(k,(a.e+residual+0x1p-38*(mag(a)+r*r))/(r*(1.0-EPS)));
}
fn ahypot(a:I,b:I)->I{
  // ノルムの中間平方の指数を分け、有限範囲で比較/平方根を行う。
  let scale=max(a.w.x,b.w.x);let sf=ldexp(1.0,max(-100,min(99,scale)));
  let sa=I(a.v/sf,a.e/sf,W(a.w.m,a.w.x-max(-100,min(99,scale)),a.w.sg));
  let sb=I(b.v/sf,b.e/sf,W(b.w.m,b.w.x-max(-100,min(99,scale)),b.w.sg));
  let root=asqrt(aadd(amul(sa,sa),amul(sb,sb)));
  return wide(W(root.w.m,root.w.x+max(-100,min(99,scale)),false),root.e*sf);
}
fn quickNorm(a:C)->I{
  let s=max(1e-25,max(abs(a.x.v),abs(a.y.v)));let v=s*length(vec2f(a.x.v,a.y.v)/s);
  return raw(v,a.x.e+a.y.e+0x1p-18*(mag(a.x)+mag(a.y)));
}
fn choose(a:I,b:I,t:I)->I{if(t.e==0.0){if(!iszero(t.w)&&t.w.sg){return a;}return b;}if(hi(t)<0.0){return a;}if(lo(t)>=0.0){return b;}return raw(a.v,max(a.e,abs(b.v-a.v)+b.e));}
`+commonArithmetic

function wideFunctions() {
  // 三角・指数の狭区間Taylor級数。整数仮数演算と剰余を分離。
  // 近似に失敗した入力は従来のCPUで処理する。
  const mantissa=value=>{const [a,b,e]=packWide(value);return `W(vec2u(${a}u,${b}u),bitcast<i32>(${e}u)>>1,(${e}u&1u)!=0u)`}
  const taylor = (n, coeff, positive=false) => Array.from({length:n},(_,i)=>n-i-1).map(i=>`p=wadd(${mantissa(coeff(i))},wmul(${positive?'z.w':'z2'},p));`).join('\n')
  const fact=n=>Array.from({length:n},(_,i)=>i+1).reduce((a,b)=>a*b,1)
  return /* wgsl */`
// |z|<=1 の中心値多項式。係数の絶対値和<=cosh(1)、最後の項を除くHorner途中和の総和<=0.6を使い、
// 48bit切捨てとTaylor剰余を2^-43に包囲。入力誤差はLipschitz定数1で伝播。
fn rsin(z:I)->I{let z2=wmul(z.w,z.w);var p=zeroW();${taylor(8,i=>(i%2?-1:1)/fact(2*i+1))}return wide(wmul(z.w,p),z.e+0x1p-43);}
fn rcos(z:I)->I{let z2=wmul(z.w,z.w);var p=zeroW();${taylor(9,i=>(i%2?-1:1)/fact(2*i))}return wide(p,z.e*min(1.0,mag(z))+0x1p-43);}
fn trig(a:I,cosine:bool)->I{
  if(mag(a)>1e6){fault=true;return lit(0.0,1e28);}
  let k=i32(round(a.v/${(Math.PI/2).toExponential()}));
  let z=asub(a,amul(lit(f32(k),0.0),${wideLiteral(Math.PI/2)}));
  if(mag(z)>1.0){fault=true;return lit(0.0,1e28);}
  let phase=(k+select(0,1,cosine))&3;var v:I;
  if((phase&1)==0){v=rsin(z);}else{v=rcos(z);}
  if(phase>=2){v=wide(wneg(v.w),v.e);}
  return wide(v.w,v.e+1e-12);
}
fn asinI(a:I)->I{return trig(a,false);}
fn acosI(a:I)->I{return trig(a,true);}
fn aexp(a:I)->I{
  if(mag(a)>65.0){fault=true;return lit(0.0,1e28);}
  let k=i32(round(a.v/${Math.LN2.toExponential()}));let ln=${wideLiteral(Math.LN2)};let z=asub(a,amul(lit(f32(k),0.0),ln));
  if(mag(z)>0.5){fault=true;return lit(0.0,1e28);}
  // |z|<=1/2 では13項の剰余と中心値の丸めを2^-42に包囲。導関数はexp(hi(z))の上界で伝播する。
  var p=zeroW();${taylor(13,i=>1/fact(i),true)}
  return wide(W(p.m,p.x+k,p.sg),ldexp(exp(hi(z))*(1.0+0x1p-19)*z.e+0x1p-42,k));
}
fn asinhI(a:I)->I{return amul(lit(0.5,0.0),asub(aexp(a),aexp(wide(wneg(a.w),a.e))));}
fn acoshI(a:I)->I{return amul(lit(0.5,0.0),aadd(aexp(a),aexp(wide(wneg(a.w),a.e))));}
fn afract(a:I)->I{if(floor(lo(a))!=floor(hi(a))||abs(a.v)>1e6){fault=true;return lit(0.0,1e28);}return asub(a,lit(floor(a.v),0.0));}
`
}
function stepShader(program) {
  const binary = {'+':'aadd','-':'asub','*':'amul','/':'adiv',max:'amax',hypot:'ahypot'}
  const unary = {abs:'aabs',fract:'afract',sin:'asinI',cos:'acosI',sinh:'asinhI',cosh:'acoshI',exp:'aexp'}
  const n = i => `v${i}`
  const delay=Math.max(0,...program.ops.filter(o=>o.kind==='delay').map(o=>o.a))+1
  const prefix=Math.max(-1,...program.ops.filter(o=>o.kind==='at').map(o=>o.a))+1
  const history=program.history?`var<private> ring: array<C,${delay}>;var<private> prefix: array<C,${Math.max(1,prefix)}>;\n`+[...new Map(program.ops.filter(o=>o.kind==='at'||o.kind==='delay').map(o=>[`${o.kind}_${o.a}_${o.b}`,o])).values()].map(o=>`fn history_${o.kind}_${o.a}_${o.b}(index:u32)->I{if(index<${o.a}u){return lit(0.0,0.0);}return ${o.kind==='at'?`prefix[${o.a}u]`:`ring[(index-${o.a}u)%${delay}u]`}.${o.b?'y':'x'};}`).join('\n'):``
  const save=program.history?`ring[index%${delay}u]=z;${prefix?`if(index<${prefix}u){prefix[index]=z;}`:``}`:``
  return history+`fn step(z:C,c:C,index:u32)->C{${save}let v0=z.x;let v1=z.y;let v2=c.x;let v3=c.y;\n` + program.ops.map(({kind,a,b},i) => {
    let expr
    if(kind==='const') expr=wideLiteral(a)
    else if(kind==='index') expr='lit(f32(index),0.0)'
    else if(kind==='at'||kind==='delay') expr=`history_${kind}_${a}_${b}(index)`
    else if(kind==='test') expr=n(a)
    else if(kind==='choose') expr=`choose(${n(b[0])},${n(b[1])},${n(a)})`
    else if(binary[kind]) expr=`${binary[kind]}(${n(a)},${n(b)})`
    else if(unary[kind]) expr=`${unary[kind]}(${n(a)})`
    else throw Error('Unsupported TIA operation '+kind)
    return `let v${i+4}=${expr};`
  }).join('\n')+`\nreturn C(${n(program.output[0])},${n(program.output[1])});}`
}
function shader(program, quadratic, standard) {
  const body=/* wgsl */`
@group(0) @binding(0) var<storage,read> axes:array<vec4u>;
@group(0) @binding(1) var<storage,read> p:array<f32>;
@group(0) @binding(2) var<storage,read_write> out:array<vec4f>;
fn makeInterval(a:vec4u)->I{let w=W(a.xy,bitcast<i32>(a.z)>>1,(a.z&1u)!=0u);return I(approx(w),bitcast<f32>(a.w),w);}
fn sample(px:u32,py:u32,sx:u32,sy:u32,onlyNormal:bool)->vec4f{
  fault=false;
  let s=u32(p[2]);let mask=u32(p[4]);let maxIter=u32(p[3]);let count=s*s;
  // 標準CPU iterateQuadratic の後置インクリメントは脱出判定を1回長く進める。TIA自体はmaxIter回。
  let limit=maxIter+select(0u,1u,onlyNormal && ${standard});
  let x=makeInterval(axes[px*s+sx]);let y=makeInterval(axes[u32(p[0])*s+py*s+sy]);
  let fr=makeInterval(axes[arrayLength(&axes)-2u]);let fi=makeInterval(axes[arrayLength(&axes)-1u]);
  var c=C(x,y);if((mask&1u)!=0u){c.x=fr;}if((mask&2u)!=0u){c.y=fi;}
  var z=C(fr,fi);if((mask&4u)!=0u){z.x=x;}if((mask&8u)!=0u){z.y=y;}
  var cn=lit(0.0,0.0);let bailout=p[5];let sm=p[10]>0.0;
  var normal=!onlyNormal;var inf=select(4.0,2.0,onlyNormal);var sup=inf;
  var total=lit(0.0,0.0);var previous=total;var terms=0u;var trapOk=true;var trapDone=false;
  ${quadratic?'if(onlyNormal && bailout>=2.0 && z.x.v==0.0 && z.y.v==0.0 && z.x.e==0.0 && z.y.e==0.0 && bulb(c)){return vec4f(2.0,2.0,0.0,0.0);}':''}
  for(var n=0u;n<=limit;n++){
    let zz=quickNorm(z);
    if(!normal){
      if(fault){return vec4f(-1e9);}
      if(lo(zz)>bailout*(1.0+EPS)){
        normal=true;let it=f32(n)+3.0;${standard?'inf=it;sup=it;':'inf=max(4.0,it);sup=inf;'}
        if(sm && inf>3.0 && hi(zz)>1.0){
          if(!(lo(zz)>1.0)){return vec4f(-1e9);}
          // Smooth分類は対数の単調性で直接挟む。高精度ノルムや商を再計算しない。
          if(lo(zz)<1.01){return vec4f(-1e9);}
          let lowCorr=log2(log(lo(zz))/0.6931471805599453);
          let highCorr=log2(log(hi(zz))/0.6931471805599453);
          let margin=0.0001+EPS*abs(inf);inf=floor(inf+1.0-highCorr-margin);sup=floor(sup+1.0-lowCorr+margin);
          ${standard?'':'inf=max(4.0,inf);sup=max(4.0,sup);'}
        }
      }else if(hi(zz)>bailout*(1.0-EPS)){return vec4f(-1e9);}
      else if(n==limit){normal=true;}
      if(normal){if(fault){return vec4f(-1e9);}return vec4f(inf,sup,0.0,0.0);}
    }
    if(!onlyNormal && n>0u && !trapDone){
      if(lo(zz)>1e10){
        if(terms>1u && trapOk){let avg=adiv(total,lit(f32(terms),0.0));let avg2=adiv(previous,lit(f32(terms-1u),0.0));
          // log(|z|)/log(1e10) は [1,3]。この狭い正の範囲で末尾平均の係数を挟む。
          let fv=-log2(log(zz.v)/23.025850929940457);
          let fl=-log2(log(hi(zz))/23.025850929940457);
          let fh=-log2(log(lo(zz))/23.025850929940457);
          let f=raw(fv,max(abs(fv-fl),abs(fh-fv))+0x1p-18);
          total=aadd(avg,amul(asub(avg,avg2),f));terms=1u;}
        trapDone=true;
      }else if(hi(zz)>1e10){trapOk=false;trapDone=true;}
      else if(n>1u && trapOk){previous=total;if(terms==0u){cn=norm(c);}let a=term(z,c,cn);total=aadd(total,a);terms++;if(fault){trapOk=false;fault=false;}}
    }
    
    if(normal && (trapDone||n==limit)){break;}
    if(n==limit){break;}
    if(fault){return vec4f(-1e9);}
    z=step(z,c,n);
    if(fault){return vec4f(-1e9);}
  }
  if(!normal){return vec4f(-1e9);}
  if(!trapOk||fault){return vec4f(inf,sup,0.0,1e28);}
  var average=lit(0.0,0.0);if(terms>0u){average=adiv(total,lit(f32(terms),0.0));}
  return vec4f(inf,sup,average.v,average.e+abs(average.v)*EPS);
}
// RGB量子化の全区間が同じ整数なら、CPUの色生成は省略できる。
fn packColorRange(c:vec3f,ce:vec3f)->u32{
  let l=clamp(floor(c-ce+vec3f(0.5)),vec3f(0.0),vec3f(255.0));let h=clamp(floor(c+ce+vec3f(0.5)),vec3f(0.0),vec3f(255.0));
  if(any(l!=h)){return 0u;}let rgb=vec3u(l);return 0xff000000u|rgb.x|(rgb.y<<8u)|(rgb.z<<16u);
}
// 対称性で[-π/2,π/2]に縮め、次数12のcos多項式。剰余とf32丸めを2^-17で包囲。
fn cosPhase(phase:f32,shift:f32)->f32{
  let a=abs((fract(phase-shift+0.5)-0.5)*6.283185307179586);
  let negative=a>1.5707963267948966;
  let x=select(a,3.141592653589793-a,negative);
  let q=x*x;
  let c=1.0+q*(-0.5+q*(0.041666666666666664+q*(-0.001388888888888889+q*(0.0000248015873015873+q*(-2.755731922398589e-7+q*2.08767569878681e-9)))));
  return select(c,-c,negative);
}
fn cosineColor(avg:I,e:f32)->u32{
  if(!(e>=0.0&&e<1e8&&abs(avg.v)<1e30)){return 0u;}
  let root=asqrt(I(avg.v,e,avg.w));
  let p0=amul(root,lit(p[13],p[14]));
  if(fault||!(mag(p0)<1e6)){return 0u;}
  // 大きなcyclesでも周期の整数部を48bitで先に引く。f32への変換の誤差を増幅しない。
  let frac=asub(p0,lit(floor(p0.v),0.0));
  if(fault){return 0u;}
  let phase=frac.v;
  let pe=frac.e+abs(phase)*EPS+TINY;
  // 角度の還元とcos多項式の誤差、入力の変化は導関数上界1で包囲する。
  let ce=6.284*pe+0x1p-16;
  if(p[12]==2.0){
    let c=(vec3f(cosPhase(phase,0.5),cosPhase(phase,0.375),cosPhase(phase,0.25))+vec3f(1.0))*127.5;
    return packColorRange(c,vec3f(127.5*ce+0x1p-13));
  }
  let a=vec3f(p[15],p[16],p[17]);let b=vec3f(p[18],p[19],p[20]);let d=b-a;
  let c=a+d*((1.0-cosPhase(phase,0.0))*0.5);
  return packColorRange(c,abs(d)*ce*0.5+vec3f(0x1p-13));
}
// 既定の三角波パレットは単調区間内の整数丸めをGPUで認定できる。
fn certifyPaletteColor(avg:I,e:f32)->u32{
  if(p[12]>=2.0){return cosineColor(avg,e);}
  let v=avg.v;
  if(p[12]==0.0 || !(e>=0.0&&e<1e8&&abs(v)<1e30)){return 0u;}
  if(p[13]==0.0&&p[14]==0.0){return 0xff000000u|u32(p[15])|(u32(p[16])<<8u)|(u32(p[17])<<16u);}
  let phase=v*p[13];
  let pe=(abs(p[13])*e+abs(v)*p[14]+abs(phase)*EPS)*(1.0+0x1p-18)+TINY;
  let low=phase-pe-abs(phase)*EPS;let high=phase+pe+abs(phase)*EPS;
  if(!(abs(phase)<1e6&&floor(4.0*low)==floor(4.0*high))){return 0u;}
  let lum=1.0-2.0*abs(fract(phase)-0.5);
  let amount=select(2.0*lum-1.0,2.0*lum,lum<0.5);
  let ae=4.0*pe+0x1p-18*(1.0+abs(phase));
  let k=select(18u,15u,lum<0.5);
  let a=vec3f(p[k],p[k+1u],p[k+2u]);let b=vec3f(p[k+3u],p[k+4u],p[k+5u]);let d=b-a;
  let c=a+d*amount;let ce=abs(d)*ae+vec3f(0x1p-13);
  return packColorRange(c,ce);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
  let w=u32(p[0]);let i=id.x;let h=u32(p[1]);if(i>=w*h){return;}
  let s=u32(p[2]);let py=u32(p[11])+i/w;let px=i%w;
  var minIter=0i;var maxIter=0i;var avg=lit(0.0,0.0);
  for(var sy=0u;sy<s;sy++){for(var sx=0u;sx<s;sx++){
    let r=sample(px,py,sx,sy,true);if(r.x< -1e8){out[i]=vec4f(-1e9);return;}
    minIter+=i32(r.x);maxIter+=i32(r.y);
  }}
  let n=f32(s*s);let cutoff=${standard?'select(i32(s*s)*8,i32(s*s)*7,s>1u)':'i32(s*s)*8'};
  if(2*maxIter<cutoff){out[i]=vec4f(2.0,0.0,0.0,0.0);return;}
  if(2*minIter<cutoff){out[i]=vec4f(-1e9);return;}
  for(var sy=0u;sy<s;sy++){for(var sx=0u;sx<s;sx++){
    let r=sample(px,py,sx,sy,false);if(r.x< -1e8){out[i]=vec4f(-1e9);return;}avg=aadd(avg,lit(r.z,r.w));
  }}
  avg=adiv(avg,lit(n,0.0));let er=avg.e+abs(avg.v)*EPS;let orbitFault=fault;let color=certifyPaletteColor(avg,er);fault=orbitFault;
  if(color!=0u && !fault){out[i]=vec4f(5.0,f32(color&0xffffffu),0.0,0.0);return;}
  out[i]=select(vec4f(4.0,avg.v,er,0.0),vec4f(-1e9),fault);
}`
  return wideArithmetic+wideFunctions()+stepShader(program)+body
}

const bits=new DataView(new ArrayBuffer(4))
function floatBits(v){bits.setFloat32(0,v,true);return bits.getUint32(0,true)}
function packWide(value,other=value,fixed=false){
  const abs=Math.abs(value);if(!Number.isFinite(value)||abs>=1e30||!Number.isFinite(other)||Math.abs(other)>=1e30)throw Error('TIA coordinate exceeds GPU range');let x=abs===0?0:Math.floor(Math.log2(abs));let mant=0n,back=0;
  if(abs>1e-36&&abs<1e30){mant=BigInt(Math.floor(abs/2**x*2**47));if(mant>=2n**48n){mant>>=1n;x++}back=Number(mant)*2**(x-47)*Math.sign(value)}
  const error=Math.max(Math.abs(value-back),Math.abs(other-back),fixed?Math.max(Math.abs(value)*Number.EPSILON*4,1e-36):0,abs!==0&&mant===0n?abs:0)
  return [Number(mant&0xffffffffn),Number(mant>>32n),(x*2+Number(value<0))>>>0,floatBits(error*(1+1e-6)+(error?1e-36:0))]
}
function wideLiteral(value){const [a,b,e,r]=packWide(value,value,value!==0);return a===0&&b===0&&r===0?'lit(0.0,0.0)':`wide(W(vec2u(${a}u,${b}u),bitcast<i32>(${e}u)>>1,(${e}u&1u)!=0u),bitcast<f32>(${r}u))`}
function axesFor(task) {
  const packValue=packWide,stride=4
  const samples=task.supersampling||1, custom=isCustom(task), deep=needsCustomDeepZoom(task)
  const data=new Uint32Array(4*(samples*(task.w+task.h)+2)), sign=custom?-1:1
  const mask=coordinateMask(isJulia(task),task)
  let fr,fi
  if(deep){
    const d=new CustomDeepZoom({...task,iterationFunction:formula(task),directOnly:true},()=>false)
    const v=isJulia(task)?d.parameter:d.initial
    fr=packValue(d.number(v[0]),undefined,v[0]!==0n);fi=packValue(d.number(v[1]),undefined,v[1]!==0n)
    for(let axis=0;axis<2;axis++){
      const length=axis?task.h:task.w,base=axis?task.w*samples:0
      for(let i=0;i<length;i++)for(let s=0;s<samples;s++){
        const offset=task.supersampling?(s+.5)/samples:0
        const value=d.number(d.coordinate(axis?0:i+offset,axis?i+offset:0)[axis]);data.set(packValue(value,undefined,true),stride*(base+i*samples+s))
      }
    }
  }else{
    fr=packValue(isJulia(task)?task.juliaRe??0:task.z0Real??0)
    fi=packValue((custom?1:-1)*(isJulia(task)?task.juliaIm??0:task.z0Imag??0))
    for(let axis=0;axis<2;axis++){
      const length=axis?task.h:task.w, frame=axis?task.frameHeight:task.frameWidth, origin=axis?task.yOffset:task.xOffset
      const a=task.frameTopLeft[axis].toNumber()*(axis?sign:1), b=task.frameBottomRight[axis].toNumber()*(axis?sign:1)
      const base=axis?task.w*samples:0
      for(let first=0;first<length;first+=TILE){
        const n=Math.min(TILE,length-first), lo=a+((origin+first)*(b-a))/frame,hi=a+((origin+first+n)*(b-a))/frame, delta=(hi-lo)/n
        for(let j=0;j<n;j++)for(let s=0;s<samples;s++){
          const center=lo+delta*j, off=task.supersampling?(s+.5)/samples:0
          const v=center+delta*off, v2=task.supersampling?center+delta*(s+.5)*(1/samples):center
          data.set(packValue(v,v2),stride*(base+(first+j)*samples+s))
        }
      }
    }
  }
  data.set(fr,data.length-8);data.set(fi,data.length-4);fr=[0,0];fi=[0,0]
  return {data,mask,fr,fi,standard:!custom}
}

// 式の実数演算列を共役反転の偶・奇性で解析する。特定プリセット名には依存しない。
function conjugateProgram(program){
  if(program.history)return false
  const signs=[1,2,1,2] // 偶=1、奇=2、恒等的に0=3、不明=0
  const mul=(a,b)=>!a||!b?0:a===3||b===3?3:a===b?1:2
  for(const {kind,a,b} of program.ops){
    const x=signs[a]??0,y=signs[b]??0
    let sign=0
    if(kind==='const')sign=a===0?3:1
    else if(kind==='index')sign=1
    else if(kind==='+'||kind==='-')sign=x&y
    else if(kind==='*')sign=mul(x,y)
    else if(kind==='/')sign=y===3?0:mul(x,y)
    else if(kind==='abs'||kind==='cos'||kind==='cosh')sign=x?1:0
    else if(kind==='sin'||kind==='sinh')sign=x
    else if(kind==='hypot')sign=x&&y?1:0
    else if(kind==='exp'||kind==='fract')sign=x&1
    else if(kind==='max')sign=x&y&1
    else if(kind==='test')sign=x
    else if(kind==='choose'&&(x&1))sign=signs[b[0]]&signs[b[1]]
    signs.push(sign)
  }
  return (signs[program.output[0]]&1)!==0&&(signs[program.output[1]]&2)!==0
}
function decodePacked(data,i){
  bits.setUint32(0,data[i+3],true)
  const mant=data[i]+data[i+1]*2**32,v=mant*2**((data[i+2]>>1)-47)*(data[i+2]&1?-1:1)
  return [v,bits.getFloat32(0,true)]
}
function mirrorPlan(task,program,data,mask,s){
  // 深部の固定小数点の軸丸めは別経路のまま。浅部で全高・共役対称が証明できる場合だけ。
  if(needsCustomDeepZoom(task)||task.yOffset!==0||task.h!==task.frameHeight||!conjugateProgram(program))return null
  const a=task.frameTopLeft[1],b=task.frameBottomRight[1]
  if(a.scale!==b.scale||a.bigInt+b.bigInt!==0n)return null
  if(((mask&2)!==0||(mask&8)===0)&&(data[data.length-4]!==0||data[data.length-3]!==0||data[data.length-1]!==0))return null
  const last=s===1?task.h:task.h-1,rows=Math.floor(last/2)+1
  if(rows>=task.h)return null
  for(let y=0;y<rows;y++){
    const yy=last-y;if(yy>=task.h||yy<=y)continue
    for(let sy=0;sy<s;sy++){
      const i=4*(task.w*s+y*s+sy),j=4*(task.w*s+yy*s+s-1-sy)
      const [v,e]=decodePacked(data,i),[u,f]=decodePacked(data,j)
      // CPUは画素を16行ごとのタイルで作るため、実数軸の対称点も丸めが完全には一致しない。
      // 二つの実座標を含む一つの包囲を作り、両方の色を同時に認定する。
      data[i+3]=floatBits(Math.max(e,Math.abs(v+u)+f)*(1+1e-6)+1e-36)
    }
  }
  return {rows,last}
}

const littleEndian=new Uint8Array(new Uint32Array([1]).buffer)[0]===1
const clamp=v=>Math.max(0,Math.min(255,v))|0
const packRgb=rgb=>((clamp(rgb[0])|clamp(rgb[1])<<8|clamp(rgb[2])<<16|0xff000000)>>>0)
function exactColor(task,pattern,cycles,background) {
  if(pattern===COLOR_PATTERN.TIA_TRIANGLE){
    const [dark,midpoint,light]=task.patternColors??DEFAULT_ORBIT_TRAP_PATTERN_COLORS[pattern]
    return val=>{
      const phase=val*cycles-Math.floor(val*cycles),lum=1-2*Math.abs(phase-.5),amount=lum<.5?lum*2:lum*2-1
      const a=lum<.5?dark:midpoint,b=lum<.5?midpoint:light
      return (clamp(Math.round(a[0]+(b[0]-a[0])*amount))|clamp(Math.round(a[1]+(b[1]-a[1])*amount))<<8|clamp(Math.round(a[2]+(b[2]-a[2])*amount))<<16|0xff000000)>>>0
    }
  }
  // 余弦パレットのJS側認定も元の演算順/Math.roundをそのまま保ち、色配列の生成を省く。
  if(pattern===COLOR_PATTERN.COSINE_RGB){
    const frequency=cycles*2*Math.PI,colors=task.patternColors
    if(colors){
      const [a,b]=colors
      return val=>{
        const amount=(1-Math.cos(Math.sqrt(Math.max(val,0))*frequency))*.5
        return (clamp(Math.round(a[0]+(b[0]-a[0])*amount))|clamp(Math.round(a[1]+(b[1]-a[1])*amount))<<8|clamp(Math.round(a[2]+(b[2]-a[2])*amount))<<16|0xff000000)>>>0
      }
    }
    return val=>{
      const alpha=Math.sqrt(Math.max(val,0))*frequency
      return (clamp(Math.round((Math.cos(alpha-Math.PI)+1)*127.5))|clamp(Math.round((Math.cos(alpha-.75*Math.PI)+1)*127.5))<<8|clamp(Math.round((Math.cos(alpha-.5*Math.PI)+1)*127.5))<<16|0xff000000)>>>0
    }
  }
  const fn=makeOrbitTrapColorFn(pattern,task.patternColors,cycles)
  return val=>packRgb(fn(val,4)||background)
}
function putColor(rgba,offset,packed){rgba[offset]=packed&255;rgba[offset+1]=(packed>>>8)&255;rgba[offset+2]=(packed>>>16)&255;rgba[offset+3]=255}
// 色の連続区間にある折り返し/極値も調べる。CPU の Float32 格納前の誤差を含める。
export function tiaColorInRange(fn,pattern,cycles,value,error) {
  if(!(Number.isFinite(value)&&Number.isFinite(error)&&error>=0&&error<1e8))return null
  const l=Math.fround(value-error),h=Math.fround(value+error),color=fn(l)
  if(l===h)return color
  if(fn(h)!==color)return null
  if(pattern===COLOR_PATTERN.TIA_TRIANGLE){
    if(cycles===0)return color
    const start=Math.ceil(l*cycles*4),end=Math.floor(h*cycles*4)
    if(end-start>8)return null
    for(let k=start;k<=end;k++)if(fn(k/(cycles*4))!==color)return null
  }else if(pattern===COLOR_PATTERN.COSINE_RGB){
    if(cycles===0)return color
    const a=Math.sqrt(Math.max(l,0))*cycles*8,b=Math.sqrt(Math.max(h,0))*cycles*8
    if(b-a>12)return null
    for(let k=Math.ceil(a);k<=Math.floor(b);k++)if(fn((k/(cycles*8))**2)!==color)return null
  }else if(pattern===COLOR_PATTERN.HSL_CAPTURE){
    if(l<=0&&h>=0 || Math.floor(l)!==Math.floor(h))return null
  }else return null
  return color
}

async function corrections(task,missing,rgba,fn,background,stopped,onCompleted) {
  const tiles=[]
  for(let y=0;y<task.h;y+=TILE)for(let x=0;x<task.w;x+=TILE){
    const w=Math.min(TILE,task.w-x),h=Math.min(TILE,task.h-y),mask=new Uint8Array(w*h)
    for(let yy=0;yy<h;yy++)for(let xx=0;xx<w;xx++)mask[yy*w+xx]=missing[(y+yy)*task.w+x+xx]
    if(mask.includes(1))tiles.push({x,y,w,h,mask})
  }
  if(!tiles.length)return
  const workers=[];let next=0,cancel,aborted=false
  const cancelled=new Promise(resolve=>{cancel=resolve})
  const interval=setInterval(()=>{if(stopped())cancel()},25)
  const {onUpdate,onProgress,borrowTiaWorker,...plain}=task
  const frameTopLeft=task.frameTopLeft.map(v=>v.toJSON()),frameBottomRight=task.frameBottomRight.map(v=>v.toJSON())
  try{
    const jobs=Array.from({length:Math.min(10,tiles.length,Math.max(1,navigator.hardwareConcurrency||4))},async()=>{
      const lease=borrowTiaWorker?.(),worker=lease?.worker??await createWorkerFrom(mandelbrotWorkerScript)
      if(!lease){if(aborted||stopped()){worker.terminate();return}workers.push(worker)}
      try{
        while(next<tiles.length&&!aborted&&!stopped()){
          const group=tiles.slice(next,next+(task.supersampling>1?3:8));next+=group.length
          const batch=group.map(({x,y,w,h,mask})=>({...plain,type:'task',w,h,frameTopLeft,frameBottomRight,skipTopLeft:false,
            xOffset:task.xOffset+x,yOffset:task.yOffset+y,tiaGpuUncertain:mask,tiaGpuColorOnly:true,useTrap:true}))
          const answers=await new Promise((resolve,reject)=>{
            let error
            worker.onmessage=({data})=>{if(data.type==='batch-answer'){if(error)reject(error);else resolve(data.answers)}else if(data.type==='error')error=Error(data.error||data.message)}
            worker.onerror=e=>reject(Error(e.message));worker.onmessageerror=()=>reject(Error('TIA Worker response'))
            worker.postMessage({type:'batch',trapSpec:task.trapSpec,tasks:batch})
          })
          if(aborted||stopped())return
          for(let k=0;k<group.length;k++){
            const {x,y,w,h,mask}=group[k],answer=answers[k]
            if(!answer?.values)throw Error('Missing TIA Worker pixels')
            let done=0
            for(let yy=0;yy<h;yy++)for(let xx=0;xx<w;xx++){
              const i=yy*w+xx;if(!mask[i])continue
              done++
              const dest=4*((y+yy)*task.w+x+xx)
              if(answer.values[i]>3&&!answer.otData)throw Error('Missing TIA Worker color');putColor(rgba,dest,answer.values[i]<=3?packRgb(background):fn(answer.otData[i]))
            }
            onCompleted?.(done)
          }
        }
      }finally{lease?.release()}
    })
    await Promise.race([cancelled,Promise.all(jobs)])
  }finally{aborted=true;clearInterval(interval);for(const worker of workers)worker.terminate()}

}

export async function renderTiaWebGPU(device,task,stopped=()=>false) {
  if(stopped())return null
  const started=performance.now();const program=programFor(task)
  if(!program)throw Error('TIA formula is not supported by the certified GPU path')
  const {w,h}=task,s=task.supersampling||1, {data,mask,fr,fi,standard}=axesFor(task)
  const pattern=task.colorPatternId??COLOR_PATTERN.TIA_TRIANGLE,cycles=task.patternCycles??DEFAULT_ORBIT_TRAP_CYCLES[pattern],
    background=task.inSetColor??[0,0,0],fn=exactColor(task,pattern,cycles,background),back=packRgb(background),rgba=new Uint8ClampedArray(w*h*4),missing=new Uint8Array(w*h),packedRgba=new Uint32Array(rgba.buffer)
  // ソフトウェア実装ではこの整数演算シェーダーの準備に長時間かかる。実測上の非実用条件はCPUへ。
  if(device.adapterInfo?.isFallbackAdapter||/swiftshader/i.test(device.adapterInfo?.architecture??'')){
    missing.fill(1);const started=performance.now()
    await corrections(task,missing,rgba,fn,background,stopped)
    if(stopped())return null
    return {rgba,tiaDiagnostics:{gpuColored:0,gpuInside:0,gpuPacked:0,gpuEvaluatedPixels:0,corrected:w*h,uncertainOrbit:0,uncertainColor:0,computeMs:0,correctionMs:performance.now()-started,pixels:w*h,reason:'software-adapter'}}
  }
  const mirrored=mirrorPlan(task,program,data,mask,s),gpuRows=mirrored?.rows??h;const prepMs=performance.now()-started;const compileStart=performance.now();const quad=getQuadraticOrbitVariant(formula(task))==='mandelbrot'
  let cache=caches.get(device);if(!cache)caches.set(device,cache=new Map())
  const key=JSON.stringify([formula(task),standard,quad]);let pipeline=cache.get(key)
  if(!pipeline){
    const module=device.createShaderModule({code:shader(program,quad,standard),label:'TIA bounded orbit'});const info=await module.getCompilationInfo()
    if(info.messages.some(x=>x.type==='error'))throw Error(info.messages.map(x=>x.message).join('\n'))
    pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}})
    if(cache.size>=8)cache.delete(cache.keys().next().value);cache.set(key,pipeline)
  }
  const compileMs=performance.now()-compileStart;let colorMs=0
  // 長いトラップ・超越関数のシェーダーはキャンセルを待たせないよう仕事量を抑える。
  const stepCost=Math.max(1,program.ops.reduce((sum,o)=>sum+(['sin','cos','sinh','cosh','exp'].includes(o.kind)?24:1),0)/16)
  const rows=Math.max(1,Math.min(gpuRows,Math.floor(Math.min(524288,(device.limits.maxComputeWorkgroupsPerDimension??65535)*64,Math.max(1024,64000000/(task.maxIter*stepCost)))/(w*s*s)))),buffers=[]
  const alloc=(size,usage)=>{const b=device.createBuffer({size,usage});buffers.push(b);return b}
  const input=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST
  const tri=task.patternColors??DEFAULT_ORBIT_TRAP_PATTERN_COLORS[COLOR_PATTERN.TIA_TRIANGLE]
  const validColors=(c,n)=>Array.isArray(c)&&c.length===n&&c.every(x=>Array.isArray(x)&&x.length===3&&x.every(v=>Number.isInteger(v)&&v>=0&&v<=255))
  const validCycles=Number.isFinite(cycles)&&Math.abs(cycles)<=1e6
  let packMode=0
  if(validCycles&&pattern===COLOR_PATTERN.TIA_TRIANGLE&&validColors(tri,3))packMode=1
  else if(validCycles&&pattern===COLOR_PATTERN.COSINE_RGB){
    if(task.patternColors==null)packMode=2
    else if(validColors(task.patternColors,2))packMode=3
  }
  const gpuColors=packMode===1?tri.flat():packMode===3?[...task.patternColors.flat(),0,0,0]:Array(9).fill(0)
  let gpuPacked=0
  let corrected=0,gpuColored=0,gpuInside=0,computeMs=0,correctionMs=0,uncertainOrbit=0,uncertainColor=0
  try{
    const axis=alloc(data.byteLength,input),params=alloc(24*4,input),output=alloc(w*rows*16,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),read=alloc(output.size,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ)
    device.queue.writeBuffer(axis,0,data)
    const bailout=standard&&task.smooth?Math.sqrt(BAILOUT_SMOOTH):(task.escapeRadius??4)
    const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[axis,params,output].map((buffer,binding)=>({binding,resource:{buffer}}))})
    for(let y=0;y<gpuRows&&!stopped();y+=rows){
      const n=Math.min(rows,gpuRows-y),size=w*n*16,t=performance.now()
      device.queue.writeBuffer(params,0,new Float32Array([w,n,s,task.maxIter,mask,bailout,...fr,...fi,Number(task.smooth),y,packMode,packMode?cycles:0,packMode?Math.abs(cycles-Math.fround(cycles))*1.00001:0,...gpuColors]))
      const enc=device.createCommandEncoder(),pass=enc.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(Math.ceil(n*w/64));pass.end();enc.copyBufferToBuffer(output,0,read,0,size);device.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ,0,size);computeMs+=performance.now()-t
      const colorStart=performance.now();const out=new Float32Array(read.getMappedRange(0,size));
      for(let i=0;i<n*w;i++){
        const at=y*w+i,code=out[4*i],color=code===5?(out[4*i+1]|0xff000000)>>>0:code===2?back:code===4?tiaColorInRange(fn,pattern,cycles,out[4*i+1],out[4*i+2]):null
        const row=y+Math.floor(i/w),other=mirrored?mirrored.last-row:-1,pair=other>row&&other<h?other*w+i%w:-1
        const count=pair>=0?2:1
        if(color!==null){if(littleEndian){packedRgba[at]=color;if(pair>=0)packedRgba[pair]=color}else{putColor(rgba,at*4,color);if(pair>=0)putColor(rgba,pair*4,color)}if(code===2)gpuInside+=count;else {gpuColored+=count;if(code===5)gpuPacked+=count}}
        else {missing[at]=1;if(pair>=0)missing[pair]=1;corrected+=count;if(code===4)uncertainColor+=count;else uncertainOrbit+=count}
      }
      read.unmap();colorMs+=performance.now()-colorStart
      task.onProgress?.('pixels',gpuColored+gpuInside,w*h)
    }
    if(stopped())return null
    let completed=gpuColored+gpuInside,lastNotice=0;const t=performance.now();await corrections(task,missing,rgba,fn,background,stopped,n=>{completed+=n;const now=performance.now();if(now-lastNotice>100||completed===w*h){lastNotice=now;task.onProgress?.('pixels',completed,w*h)}});correctionMs=performance.now()-t
    if(stopped())return null
    return {rgba,tiaDiagnostics:{gpuColored,gpuInside,corrected,uncertainOrbit,uncertainColor,computeMs,correctionMs,prepMs,compileMs,colorMs,gpuPacked,gpuEvaluatedPixels:w*gpuRows,pixels:w*h}}
  }finally{for(const b of buffers)b.destroy()}
}
