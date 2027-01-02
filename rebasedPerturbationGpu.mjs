import { deltaShader, isRichKind, parameterOnly, referenceValues, richFunctions, stillInput } from './customDeltaShader.mjs'
import { kernelProgram } from './customPerturbation.mjs'
import { TRAP_MODE, TRAP_SHAPE } from './orbitTrap.mjs'
import { toNumber } from './fxp.mjs'
import { ATLAS_EXPONENT, FIRST_LEVEL, GAP_MARK, HOME_GAP, homeReach, isAnalytic, isLocked, LEAD_TOLERANCE, NEVER, powerVanishes, prefixPowers, prefixStride, UNRECORDED, vanishingLimit } from './rebasedPerturbation.mjs'
import { CUBIC_STRIDE, cubicShader } from './rebasedCubic.mjs'
import { SHARED } from './renormalizedOrbit.mjs'
import { historyReads, historyShader } from './rebasedHistory.mjs'
import { convergingShader, homePeriodShader, periodShader, UNKNOWN_PERIOD } from './rebasedPeriod.mjs'
import { canRepeatTrap, trapLeadShader, trapParameters, trapShader } from './rebasedTrap.mjs'
import { SERIES_STRIDE, seriesShader } from './rebasedTrapSeries.mjs'
import { distantShader } from './referenceSeries.mjs'
import { atlasShader } from './formulaAtlas.mjs'
import { canSplit, hasHalfPower, historyLength, historyPoints, pairedBasics, pairedFloatFunctions, pairedHistory, pairedStep, splitPair, widePairedStep, widePairFunctions } from './pairedFloatWgsl.mjs'
import { emitRepeats, findRepeats } from './repeatedOps.mjs'
import { basinShader } from './gpuBasin.mjs'
import { passageShader } from './slowPassage.mjs'

// 定数を [1,2] の仮数と指数に分ける。f32 で表せない大きさでも桁を保つ。
function extendedLiteral(value) {
  if (!value) return 'vec2f(0.0,NEVER)'
  let exponent = Math.floor(Math.log2(Math.abs(value)))
  let part = value / 2 ** exponent
  if (Math.abs(part) >= 2) { part /= 2; exponent++ }
  if (Math.abs(part) < 1) { part *= 2; exponent-- }
  return `vec2f(${Math.fround(part).toExponential()},${exponent}.0)`
}

// 仮数と指数を分けた差分演算。参照側の中間値は CPU の固定小数点から渡すため、
// 0 や折り返しに極端に近い点でも、相対的な桁と左右の判定を保つ。
export function extendedDelta({ ops, output, reads }) {
  const still = stillInput(ops)
  const line = ({ kind, a, b }, k, slot = `${k}u`) => {
    const i = k + 4
    const V = (j) => `x${j}`, D = (j) => `y${j}`
    let delta
    switch (kind) {
      case 'const':
        delta = 'vec2f(0.0,NEVER)'
        break
      case '+':
        delta = still(a) ? D(b) : still(b) ? D(a) : `plus(${D(a)},${D(b)})`
        break
      case '-':
        delta = still(a) ? `minus(${D(b)})` : still(b) ? D(a) : `plus(${D(a)},minus(${D(b)}))`
        break
      case '*':
        delta = still(a) ? `times(${V(a)},${D(b)})` : still(b) ? `times(${V(b)},${D(a)})` :
          `blend(${V(a)},${D(b)},plus(${V(b)},${D(b)}),${D(a)})`
        break
      case '/':
        delta = still(b) ? `over(${D(a)},${V(b)})` :
          `over(${still(a) ? `minus(times(${V(i)},${D(b)}))` : `plus(${D(a)},minus(times(${V(i)},${D(b)})))`},plus(${V(b)},${D(b)}))`
        break
      case 'abs':
        delta = `foldDelta(${V(a)},${D(a)})`
        break
      case 'max':
        delta = `times(vec2f(1.0,-1.0),plus(${D(a)},foldDelta(o${i},${D(a)})))`
        break
      case 'test':
        delta = D(a)
        break
      case 'choose': {
        const [yes, no] = b
        return `let x${i}=table[at+2u+${slot}].xy;
          let from${i}=x${a}.x<0.0;
          let take${i}=plus(x${a},y${a}).x<0.0;
          let gap${i}=table[at+2u+${slot}].zw;
          var y${i}=y${no};
          if(take${i}){y${i}=y${yes};}
          if(from${i}!=take${i} && gap${i}.y>f32(10-e)){uncertain=true;}
          if(from${i}!=take${i}){y${i}=plus(y${i},select(minus(gap${i}),gap${i},from${i}));}`
      }
      case 'index':
        delta = 'vec2f(0.0,NEVER)'
        break
      case 'read':
        delta = `saved${a}[${b}]`
        break
      case 'at':
        delta = `savedDelta(at${a},m>=${a}u)[${b}]`
        break
      case 'delay':
        delta = `savedDelta(past[(m-${a}u)%${historyLength({ ops })}u],m>=${a}u)[${b}]`
        break
      case 'merge':
        delta = `select(${D(b[1])},${D(b[0])},${V(a)}.x<0.0)`
        break
      case 'hypot':
        delta = `rootDelta(${V(a)},${V(b)},${D(a)},${D(b)},${V(i)})`
        break
      case 'fract':
        delta = `fractDelta(${V(i)},o${i},${D(a)},e)`
        break
      case 'exp':
        delta = `times(${V(i)},growth(${D(a)}))`
        break
      case 'logr':
        delta = `logDelta(${V(a)},${V(b)},${D(a)},${D(b)})`
        break
      case 'angle':
        delta = `angleDelta(${V(a)},${V(b)},${D(a)},${D(b)},${V(i)},e)`
        break
      case 'powr': {
        const { a: p, b: q } = ops[a - 4]
        delta = `powerDelta(${V(p)},${V(q)},${D(p)},${D(q)},${V(i)},plus(times(plus(${V(b)},${D(b)}),${D(a)}),times(${D(b)},${V(a)})),plus(${V(b)},${D(b)}))`
        break
      }
      default: {
        // 和積公式の前半を共通化し、残りは参照側の正弦・余弦だけで表す。
        const hyperbolic = kind.endsWith('h')
        delta = `waveDelta(${V(i)},o${i},${D(a)},${hyperbolic},${kind.startsWith('sin')})`
      }
    }
    const other = ['max', 'fract', 'sin', 'cos', 'sinh', 'cosh'].includes(kind) ? `let o${i}=table[at+2u+${slot}].zw;` : ''
    return `let x${i}=table[at+2u+${slot}].xy;${other}let y${i}=${delta};`
  }
  const parts = findRepeats({ ops, output })
  const body = parts ? emitRepeats({ ops }, parts, {
    line,
    types: [['x', 'vec2f'], ['y', 'vec2f']],
    constant: (id, values, table) => `let x${id}=${table(values.map(extendedLiteral), 'vec2f')};let y${id}=vec2f(0.0,NEVER);`,
  }) : ops.map((op, k) => line(op, k)).join('\n  ')
  return `
${ops.some(({ kind }) => ['at', 'delay', 'read'].includes(kind)) ? `fn savedDelta(saved:vec3f,known:bool)->mat2x2f{
  let k=-saved.z;
  return mat2x2f(select(vec2f(0.0,NEVER),fit(vec2f(saved.x,k)),known),select(vec2f(0.0,NEVER),fit(vec2f(saved.y,k)),known));
}` : ''}
fn preciseDelta(at:u32,d:vec2f,dc:vec2f,e:i32,ec:i32,m:u32)->vec4f{
  let x0=table[at].xy;let x1=table[at].zw;
  let x2=table[at+1u].xy;let x3=table[at+1u].zw;
  let y0=fit(vec2f(d.x,f32(-e)));let y1=fit(vec2f(d.y,f32(-e)));
  let y2=fit(vec2f(dc.x,f32(-ec)));let y3=fit(vec2f(dc.y,f32(-ec)));
  ${historyReads({ ops, reads }, 'm', (r, k, slot) => `let saved${r}=savedDelta(recallDelta(${k},${slot}),${k}>=0.0);`)}
  ${body}
  return vec4f(y${output[0]},y${output[1]});
}`
}

// 次の点を、仮数と指数を分けた二つの組で求める。
function extendedAdvance({ ops, output, reads }) {
  const line = ({ kind, a, b }, k) => {
    const i = k + 4, V = (j) => `x${j}`
    const wave = (even) => `wide(${V(a)},${kind.endsWith('h')},${even})`
    const value = {
      const: () => `fit(vec2f(${a.toExponential()},0.0))`,
      '+': () => `plus(${V(a)},${V(b)})`,
      '-': () => `plus(${V(a)},minus(${V(b)}))`,
      '*': () => `times(${V(a)},${V(b)})`,
      '/': () => `over(${V(a)},${V(b)})`,
      abs: () => `vec2f(abs(${V(a)}.x),${V(a)}.y)`,
      max: () => `select(${V(b)},${V(a)},plus(${V(a)},minus(${V(b)})).x>0.0)`,
      test: () => V(a),
      index: () => 'fit(vec2f(f32(escapeAt-1u),0.0))',
      at: () => `fit(vec2f(pairPastAt(escapeAt>${a}u,${a}.0,${b}u).x,0.0))`,
      delay: () => `fit(vec2f(pairPastAt(escapeAt>${a}u,f32(escapeAt)-${a + 1}.0,${b}u).x,0.0))`,
      read: () => `fit(vec2f(read${a}.${b ? 'z' : 'x'},0.0))`,
      merge: () => `select(${V(b[1])},${V(b[0])},${V(a)}.x<0.0)`,
      choose: () => `select(${V(b[1])},${V(b[0])},${V(a)}.x<0.0)`,
      hypot: () => `rootDelta(vec2f(0.0,NEVER),vec2f(0.0,NEVER),${V(a)},${V(b)},vec2f(0.0,NEVER))`,
      fract: () => `fit(vec2f(fract(plain(${V(a)})),0.0))`,
      exp: () => `raise(${V(a)})`,
      logr: () => `logSize(${V(a)},${V(b)})`,
      angle: () => `fit(vec2f(wideAngle(${V(a)},${V(b)}),0.0))`,
      powr: () => {
        const { a: p, b: q } = ops[a - 4]
        return `powerDelta(vec2f(0.0,NEVER),vec2f(0.0,NEVER),${V(p)},${V(q)},vec2f(0.0,NEVER),times(${V(a)},${V(b)}),${V(b)})`
      },
      sin: () => wave(false),
      cos: () => wave(true),
      sinh: () => wave(false),
      cosh: () => wave(true),
    }[kind]()
    return `let x${i}=${value};`
  }
  const parts = findRepeats({ ops, output })
  const body = parts ? emitRepeats({ ops }, parts, {
    line,
    types: [['x', 'vec2f']],
    constant: (id, values, table) => `let x${id}=${table(values.map(extendedLiteral), 'vec2f')};`,
  }) : ops.map(line).join('\n  ')
  return `
fn wide(v:vec2f,hyperbolic:bool,even:bool)->vec2f{
  let x=plain(v);
  if(!hyperbolic){return fit(vec2f(select(fine_sin(x),fine_cos(x),even),0.0));}
  if(abs(x)<20.0){return fit(vec2f(select(fine_sinh(x),fine_cosh(x),even),0.0));}
  let half=raise(vec2f(abs(v.x),v.y))-vec2f(0.0,1.0);
  return vec2f(half.x*select(sign(x),1.0,even),half.y);
}
fn advanceWide(z:vec2f,c:vec2f)->vec4f{
  let x0=fit(vec2f(z.x,0.0));let x1=fit(vec2f(z.y,0.0));
  let x2=fit(vec2f(c.x,0.0));let x3=fit(vec2f(c.y,0.0));
  ${historyReads({ ops, reads }, 'escapeAt-1u', (r, k, slot) => `let read${r}=recallPair(${k},${slot});`)}
  ${body}
  return vec4f(x${output[0]},x${output[1]});
}`
}

// WGSL の組み込み関数は、実装によって 0 付近の相対的な桁が数桁まで落ちる。
// 係数は Cephes の単精度版。引数の縮約は fma で行い、式の並べ替えによる桁落ちを避ける。
export const fineFunctions = `
fn fine_turn(x:f32)->vec2f{
  let k=round(x*0.6366197723675814);
  return vec2f(fma(-k,-4.371139000186241e-8,fma(-k,1.5707963705062866,x)),k);
}
fn fine_wave(r:f32,quarter:u32)->f32{
  let z=r*r;
  let s=fma(fma(fma(-1.9515295891e-4,z,8.3321608736e-3),z,-1.6666654611e-1)*z,r,r);
  let c=fma(fma(fma(2.443315711809948e-5,z,-1.388731625493765e-3),z,4.166664568298827e-2)*z,z,fma(-0.5,z,1.0));
  let v=select(s,c,(quarter&1u)==1u);
  return select(v,-v,(quarter&2u)==2u);
}
fn fine_sin(x:f32)->f32{let t=fine_turn(x);return fine_wave(t.x,bitcast<u32>(i32(t.y))&3u);}
fn fine_cos(x:f32)->f32{let t=fine_turn(x);return fine_wave(t.x,(bitcast<u32>(i32(t.y))+1u)&3u);}
fn fine_exp(x:f32)->f32{
  if(x>88.0){return 1e38*x;}
  if(x< -87.0){return 0.0;}
  let k=round(x*1.4426950408889634);
  let r=fma(-k,-1.904654323148236e-9,fma(-k,0.6931471824645996,x));
  let p=fma(fma(fma(fma(fma(1.9875691500e-4,r,1.3981999507e-3),r,8.3334519073e-3),r,4.1665795894e-2),r,1.6666665459e-1),r,5.0000001201e-1);
  return fma(p*r,r,r+1.0)*power(i32(k));
}
fn fine_sinh(x:f32)->f32{
  if(abs(x)<=1.0){
    let z=x*x;
    return fma(fma(fma(2.03721912945e-4,z,8.33028376239e-3),z,1.66667160211e-1)*z,x,x);
  }
  let e=fine_exp(abs(x));
  return sign(x)*(0.5*e-0.5/e);
}
fn fine_cosh(x:f32)->f32{let e=fine_exp(abs(x));return 0.5*e+0.5/e;}
fn fine_expm1(x:f32)->f32{
  let p=fma(fma(fma(fma(fma(1.9875691500e-4,x,1.3981999507e-3),x,8.3334519073e-3),x,4.1665795894e-2),x,1.6666665459e-1),x,5.0000001201e-1);
  return select(fine_exp(x)-1.0,fma(p*x,x,x),abs(x)<0.35);
}
// 差分の半分の角度から、正弦の 2 倍・余弦・正弦を求める。参照側の値との積で、加法定理の差を表す。
fn waveShift(d:f32,scale:f32,inv:f32,hyperbolic:bool)->vec3f{
  let h=0.5*d*inv;
  var s:f32;
  var c:f32;
  if(hyperbolic){
    s=fine_sinh(h);
    c=fine_cosh(h);
  }else{
    let t=fine_turn(h);
    let quarter=bitcast<u32>(i32(t.y))&3u;
    s=fine_wave(t.x,quarter);
    c=fine_wave(t.x,(quarter+1u)&3u);
  }
  return vec3f(select(2.0*scale*s,d,abs(h)<0.0001),c,s);
}
`

// 演算の数だけ展開されるので、分岐を置かない。分岐があると、重い式のコンパイルが数秒延びる。
export const extendedHelpers = `
const NEVER=${NEVER}.0;
fn fit(v:vec2f)->vec2f{
  let bits=bitcast<u32>(v.x);
  let k=i32((bits>>23u)&255u)-127;
  return select(vec2f(bitcast<f32>((bits&0x807fffffu)|0x3f800000u),v.y+f32(k)),vec2f(0.0,NEVER),k==-127);
}
fn minus(v:vec2f)->vec2f{return vec2f(-v.x,v.y);}
fn plus(a:vec2f,b:vec2f)->vec2f{
  let top=max(a.y,b.y);
  return fit(vec2f(a.x*power(i32(max(a.y-top,-127.0)))+b.x*power(i32(max(b.y-top,-127.0))),top));
}
fn times(a:vec2f,b:vec2f)->vec2f{return fit(vec2f(a.x*b.x,a.y+b.y));}
// a*b+c*d。積の仮数は 4 未満なので、和を取った後に一度だけ正規化すればよい。
fn blend(a:vec2f,b:vec2f,c:vec2f,d:vec2f)->vec2f{
  let j=a.y+b.y;let k=c.y+d.y;let top=max(j,k);
  return fit(vec2f(a.x*b.x*power(i32(max(j-top,-127.0)))+c.x*d.x*power(i32(max(k-top,-127.0))),top));
}
fn over(a:vec2f,b:vec2f)->vec2f{return fit(vec2f(a.x/b.x,a.y-b.y));}
fn plain(v:vec2f)->f32{return v.x*power(i32(clamp(v.y,-127.0,127.0)));}
fn foldDelta(x:vec2f,d:vec2f)->vec2f{
  let after=plus(x,d);
  if(x.x>=0.0){
    if(after.x>=0.0){return d;}
    return minus(plus(after,x));
  }
  if(after.x<0.0){return minus(d);}
  return plus(after,x);
}
fn fractDelta(x:vec2f,rest:vec2f,d:vec2f,e:i32)->vec2f{
  let whole=floor(plain(d));
  let part=plus(d,vec2f(-whole,0.0));
  var turn=0.0;
  let kept=select(part,d,whole==0.0 || whole==-1.0);
  if(plus(x,kept).x<0.0){turn=1.0;}
  if(plus(kept,minus(rest)).x>=0.0){turn=-1.0;}
  // 0 を足すと桁合わせの基準が 2^0 になり、極小の差分の指数が変わってしまう。
  if(turn==0.0){return kept;}
  if(e>10){uncertain=true;}
  return plus(kept,vec2f(turn,0.0));
}
fn rootDelta(a:vec2f,b:vec2f,da:vec2f,db:vec2f,r:vec2f)->vec2f{
  let na=plus(a,da);let nb=plus(b,db);
  let top=max(na.y,nb.y);
  if(top<=NEVER){return minus(r);}
  let n=vec2f(na.x*power(i32(max(na.y-top,-120.0))),nb.x*power(i32(max(nb.y-top,-120.0))));
  let next=fit(vec2f(length(n),top));
  return over(plus(times(plus(a,na),da),times(plus(b,nb),db)),plus(r,next));
}
fn growth(d:vec2f)->vec2f{
  if(d.y < -12.0){return times(d,plus(vec2f(1.0,0.0),times(vec2f(1.0,-1.0),d)));}
  return fit(vec2f(fine_exp(plain(d))-1.0,0.0));
}
fn waveDelta(value:vec2f,other:vec2f,d:vec2f,hyperbolic:bool,odd:bool)->vec2f{
  let small=d.y < -11.0;
  let h=0.5*plain(d);
  var half=d;
  if(!small){half=fit(vec2f(2.0*select(fine_sin(h),fine_sinh(h),hyperbolic),0.0));}
  let turn=vec2f(select(select(fine_cos(h),fine_cosh(h),hyperbolic),1.0,small),0.0);
  let side=times(half,vec2f(1.0,-1.0));
  // sin(a+h)-sin(a)=2sin(h/2)cos(a+h/2)。双曲線関数では符号だけが変わる。
  if(hyperbolic){return times(half,plus(times(other,turn),times(value,side)));}
  if(odd){return times(half,plus(times(other,turn),minus(times(value,side))));}
  return minus(times(half,plus(times(other,turn),times(value,side))));
}
fn weigh(d:vec2f,k:f32,top:f32)->vec2f{return d*power(i32(clamp(k-top,-127.0,0.0)));}
// 微分どうしが打ち消し合う点。三次までの係数を、次数ごとの指数を保って足す。
fn expandedDelta(at:u32,d:vec2f,dc:vec2f,e:i32,ec:i32)->vec4f{
  let scales=table[at+8u];
  let last=table[at+9u];
  let a=table[at];let b=table[at+1u];
  let ke=f32(-e);let kc=f32(-ec);
  let one=vec2f(dot(a.xy,d),dot(a.zw,d));
  let two=vec2f(dot(b.xy,dc),dot(b.zw,dc));
  let square=table[at+2u].xy*(d.x*d.x)+table[at+2u].zw*(d.x*d.y)+table[at+3u].xy*(d.y*d.y);
  let mixed=dc.x*(table[at+4u].xy*d.x+table[at+4u].zw*d.y)+dc.y*(table[at+5u].xy*d.x+table[at+5u].zw*d.y);
  let cube=d.x*d.x*(table[at+6u].xy*d.x+table[at+6u].zw*d.y)+d.y*d.y*(table[at+7u].xy*d.x+table[at+7u].zw*d.y);
  let k=vec4f(scales.x+ke,scales.y+kc,scales.z+2.0*ke,scales.w+ke+kc);
  let k3=last.x+3.0*ke;
  // dc が 0 の軸では、係数の指数が大きくても桁合わせの基準にしない。
  let still=all(dc==vec2f(0.0));
  let kb=select(k.y,NEVER,still);let km=select(k.w,NEVER,still);
  let top=max(max(max(k.x,kb),max(k.z,km)),k3);
  let sum=weigh(one,k.x,top)+weigh(two,kb,top)+weigh(square,k.z,top)+weigh(mixed,km,top)+weigh(cube,k3,top);
  return vec4f(fit(vec2f(sum.x,top)),fit(vec2f(sum.y,top)));
}`

// 対数・偏角・べきの差分。底が参照で 0 の点と、差分が参照より大きい点は、全体の値から直接求める。
export const richExtended = `
fn raise(v:vec2f)->vec2f{
  let k=plain(v)*1.4426950408889634;
  if(k< -4e6){return vec2f(0.0,NEVER);}
  return fit(vec2f(exp2(fract(k)),floor(k)));
}
fn logOf(v:vec2f)->f32{return rich_log(v.x)+v.y*0.6931471805599453;}
fn sizeOf(a:vec2f,b:vec2f)->vec2f{return plus(times(a,a),times(b,b));}
fn logSize(a:vec2f,b:vec2f)->vec2f{
  let size=sizeOf(a,b);
  if(size.y<=NEVER){return vec2f(0.0,NEVER);}
  return fit(vec2f(0.5*logOf(size),0.0));
}
fn logDelta(a:vec2f,b:vec2f,da:vec2f,db:vec2f)->vec2f{
  let na=plus(a,da);let nb=plus(b,db);
  let size=sizeOf(a,b);let next=sizeOf(na,nb);
  if(size.y<=NEVER || next.y<=NEVER){return plus(logSize(na,nb),minus(logSize(a,b)));}
  let change=over(plus(times(da,plus(a,na)),times(db,plus(b,nb))),size);
  if(change.y < -12.0){return times(change,vec2f(1.0-0.5*plain(change),-1.0));}
  let t=plain(change);
  if(t>-0.29 && t<0.41){return fit(vec2f(0.5*rich_log1p(t),0.0));}
  return fit(vec2f(0.5*(rich_log(next.x)-rich_log(size.x)+(next.y-size.y)*0.6931471805599453),0.0));
}
fn wideAngle(x:vec2f,y:vec2f)->f32{
  let top=max(x.y,y.y);
  if(top<=NEVER){return 0.0;}
  return rich_atan2(y.x*power(i32(max(y.y-top,-120.0))),x.x*power(i32(max(x.y-top,-120.0))));
}
fn angleDelta(a:vec2f,b:vec2f,da:vec2f,db:vec2f,value:vec2f,e:i32)->vec2f{
  let na=plus(a,da);let nb=plus(b,db);
  if(max(a.y,b.y)<=NEVER){return fit(vec2f(wideAngle(na,nb),0.0));}
  let side=plus(times(a,db),minus(times(b,da)));
  let along=plus(times(a,na),times(b,nb));
  var turn=over(side,along);
  if(along.x<=0.0 || turn.y>= -12.0){turn=fit(vec2f(wideAngle(along,side),0.0));}
  let sum=plain(value)+plain(turn);
  if(abs(sum)>2.0 && (sum<0.0)!=(nb.x<0.0)){
    if(e>4){uncertain=true;}
    turn=plus(turn,vec2f(-sign(sum)*1.5707963267948966,2.0));
  }
  return turn;
}
fn powerDelta(a:vec2f,b:vec2f,da:vec2f,db:vec2f,value:vec2f,change:vec2f,e:vec2f)->vec2f{
  let na=plus(a,da);let nb=plus(b,db);
  if(max(na.y,nb.y)<=NEVER){return plus(select(vec2f(0.0,NEVER),vec2f(1.0,0.0),e.y<=NEVER),minus(value));}
  if(max(a.y,b.y)<=NEVER){return plus(raise(change),minus(value));}
  if(change.y < -12.0){return times(value,times(change,vec2f(1.0+0.5*plain(change),0.0)));}
  let t=plain(change);
  if(abs(t)<0.35){return times(value,fit(vec2f(rich_expm1(t),0.0)));}
  return times(value,plus(raise(change),vec2f(-1.0,0.0)));
}`
// 脱出円のすぐ近くを通る点。画素の間隔が単精度の |z|² の刻みより狭いと、q>bailout では画素ごとの内外が決まらない。
// 円の外へ一度出るだけで内外が分かれる式があるので、参照の |z|²-R² に差分による変化を足した符号で決める。
export const rimShader = `
fn pairBeyond(v:vec4f)->bool{
  let gap=pSub(pAdd(pMul(v.xy,v.xy),pMul(v.zw,v.zw)),table[u32(params[33])].yz);
  return gap.x>0.0 || (gap.x==0.0 && gap.y>0.0);
}
fn beyondRim(m:u32,reach:vec2f,d:vec2f,e:i32)->bool{
  let base=u32(params[33]);
  let count=u32(table[base].x);
  var low=0u;
  var high=count;
  while(low<high){
    let mid=(low+high)/2u;
    if(u32(table[base+1u+mid].x)<m){low=mid+1u;}else{high=mid;}
  }
  let entry=table[base+1u+min(low,max(count,1u)-1u)];
  if(low<count && u32(entry.x)==m){
    return plus(entry.yz,fit(vec2f(dot(2.0*reach+d*power(-e),d),f32(-e)))).x>0.0;
  }
  // 差分が急に大きくなった点は、参照が円から遠く、一覧にない。
  return pairBeyond(widened(reach,lowDigits(m)+d*power(-e)));
}`
const wideExponential = `
fn raise(v:vec2f)->vec2f{
  let k=plain(v)*1.4426950408889634;
  return fit(vec2f(exp2(fract(k)),floor(k)));
}`

// 差分がこの大きさに達した点は、参照と共有できる桁がほとんど残っていない。
export const FREE_EXPONENT = -4
// 丸めに敏感な式では、差分の桁をより長く保つ。
const LATE_EXPONENT = -1
// 絶対座標の画素は、始点へ homeReach の距離まで近づくと、参照の先頭からの差分へ戻す。広げると、すぐまた離れる画素が二つの計算を行き来し、
// 同じ組のレーンを待たせる。収束式は、根に集まる画素の細かな差で収束と周期を決めるので、早めに差分へ戻して桁を保つ。
const CONVERGING_RETURN = 2 ** -6
// 短いループを抜けて区間の表へ移る、最短の区間の段。これより短い区間は、一反復ずつ進める方が速い。
const WORTHY_LEVEL = 3
// 短いループを使う画角の境。16 反復の区間が使える差分の大きさの中央値を、2 の指数で表す。
const STEADY_EXPONENT = -31
// 描画条件の後に配色の設定、区間の位置を続ける。
// その手前に、吸引域の形の位置、ゆっくり進む区間をまとめた多項式の位置、一回の投入で各レーンが回る回数、CPU へ引き渡すまでに一つの標本が回る回数、参照の先頭へ乗り換える差分の上限、homeReach の二つの距離を置く。
export const COLOR_PARAMETERS = 43
export const HOME_REACH = COLOR_PARAMETERS - 2, HOME_LIMIT = COLOR_PARAMETERS - 3, TURN_BUDGET = COLOR_PARAMETERS - 4, TURN_LIMIT = COLOR_PARAMETERS - 5, PASSAGE = COLOR_PARAMETERS - 6, BASIN = COLOR_PARAMETERS - 7
// 脱出せずに反復を終えたことを表す値。負の値のうち -1 は、確定できなかった標本を表す。
const ENDED = -4
// 同時に動かすレーンの数。残りの画素は、先に終わったレーンが順に引き受ける。
export const POOL_LANES = 16384
// 表を外れた画素だけを描く投入のレーンの数。式を計算する回数は画素によって百倍違い、すべてを一度に始めると、
// 早く終わったレーンの空きを埋める画素が残らない。
export const FORMULA_LANES = 6144
// 途中の画素の状態に使う行数。
const PARKED_ROWS = 20
export const PARKED_BYTES = 2 * POOL_LANES * PARKED_ROWS * 16
// 次に始める画素の番号、二つの置き場所それぞれに残した画素の数、前の投入が使った側。
export const POOL_BYTES = 16
// 参照から離れたまま、単精度で進めてよい反復数の合計。丸めは反復ごとに積もり、中立に近い周期のそばでは
// 一回の歩みが単精度の桁より短くなって止まる。これより長く留まる画素は、組の精度で求め直す。
// 脱出した結果だけを残して内側の結果だけを求め直すと、丸めで行き先が変わる画素は外へ出る機会を二度得て、画面全体が外側へ偏る。
// そのため、求め直すかどうかは結果によらず反復数だけで決める。
const LOOSE_LIMIT = 2 ** 8
// 参照に沿ったまま、まとめて進められずに周期を回り続ける画素は、離れた反復数では見つからない。合計の手順がこれを超えたら、
// 周期に捕まったことを確かめられる組の精度へ回す。
const LOOSE_STEP_LIMIT = 2 ** 18
// 反復の上限がこれ以下の画面では、丸めが積もる前に終わる。
export const STRICT_START = 2 ** 13
// 周期点へ戻った回数がこの値の 2 の冪倍になるたびに、画素が吸引的な周期に捕まったかどうかを調べる。
const FIRST_LAP = 8
// 離れた画素が、参照の周期点からの差分を調べる距離と、その差分へ移るまでの反復数。
const JOIN_REACH = 2 ** -6
const JOIN_AFTER = 2 ** 14
// 多数決をとるレーンの数。同時に命令を実行するレーンの数（多くの GPU で 32 以下）に合わせる。
export const CREW = 32
// 残りが少ないときに使う組の数。GPU が同時に動かせる組の数までなら、分けるほど組の中の待ちが減る。
const SPREAD = 128
// 多数決から次の多数決までに続ける反復数。参照から離れた後の反復と、参照に沿う反復。
export const APART_RUN = 64
// 一反復の演算が多い式では、組の中で先に終わったレーンが待つ時間の方が投票より長いので、短く区切る。
const HEAVY_OPERATIONS = 96, HEAVY_RUN = 8
const NEAR_RUN = 16
// 周期の判定では、重い確認と、参照への短い寄り道で、レーンがばらばらに抜ける。長い反復では寄り道の割合が減るので、区切りを延ばす。
// 長さがレーンごとに違うと、組の全体が最も長いレーンを待つので、全レーンで同じにする。
// 描画時に変わる値にすると、ループが展開されずに遅くなる。
const SETTLE_RUN = 16
export const PROLONGED = 2048
// 少数の側のレーンが待つ回数の上限。カウンターの読み取りがずれても、待ち続けて止まらないようにする。
const PATIENCE = 256
const LATE_PATIENCE = 0, LATE_LANES = 4096
// 組の精度で画素の間隔を表せる、差分の指数の上限。
const PAIRED_EXPONENT = 28

// 一回の投入で進める標本の上限。長い軌道の重い式で GPU を占有し続けないようにする。
// 投入ごとに最も長い軌道の完了を待つため、通常の画面では分けない。
const DISPATCH_OPERATIONS = 3e12
export const dispatchSamples = ({ task, program }) => DISPATCH_OPERATIONS / (Math.min(task.maxIter, STEP_LIMIT) * program.ops.length)
export const MAX_DISPATCH_SAMPLES = 2 ** 20
// 画素ごとの結果を 32 bit に詰める。反復値は 22 bit、象限は 2 bit、補間色は 8 bit。
// 反復値が収まらない長さでは、補間色を 6 bit に減らして 24 bit を使う。
export const isWide = (task) => task.maxIter > 2 ** 22 - 256
// 24 bit に収まらない反復数は、小さい数をそのまま、大きい数を対数で表す符号に直して返す。
// 対数の目盛りは 2 倍ごとに 8192 で、倍精度で表せる回数まで 24 bit に収まる。
export const EXACT_COUNT = 2 ** 23
const COUNT_OCTAVE = 8192
// 途中の状態を残して投入を分けるカーネル。
export const isResumable = (task, program, strict, packed) => packed && (strict || isWide(task)) && !isLocked(program)
export const isVast = (task) => task.maxIter > 2 ** 24 - 256
export const decodeCount = (code) => (code < EXACT_COUNT ? code : EXACT_COUNT * 2 ** ((code - EXACT_COUNT) / COUNT_OCTAVE))
export const encodeCount = (n) => (n < EXACT_COUNT ? n : Math.min(2 ** 24 - 8, EXACT_COUNT + Math.floor(COUNT_OCTAVE * Math.log2(n / EXACT_COUNT) + 0.5)))
// 一標本に使う手順の上限。区間もはしごも使えないまま反復の上限まで進む画素で、GPU を占有し続けないようにする。
const STEP_LIMIT = 2 ** 22
// 絶対値や共役を含む式には、周期点に落ち着かないまま狭い範囲を回り続ける、広さのあるカオス領域がある。
// 正則な式と違い、残る画素のほとんどは脱出しないので、早めに打ち切る。
const FOLDED_STEP_LIMIT = 2 ** 21
// 隙間を抜ける軌道は、一回りが短い手順で済む。この手順で何百回も回って残る画素は、集合の境界のすぐそばにある。
const GAP_STEP_LIMIT = 2 ** 20
// 収束式は一反復が重く、まとめて進める手段もない。どの根にも着かず、周期にも捕まらない画素は、ここで打ち切る。
const CONVERGE_STEP_LIMIT = 2 ** 21
// 組の精度のカーネルが一標本に使う手順の上限。
export const stepLimit = (program, gap) => (gap ? GAP_STEP_LIMIT : program.converge ? CONVERGE_STEP_LIMIT : isAnalytic(program) ? STEP_LIMIT : FOLDED_STEP_LIMIT)
// 周回をまとめた参照では、初めの四つに、まとめた周回の数、写像の位置と段数、周期を入れる。
// 合流点の番号、はしごの位置と段数、周期、周期点とのずれ（仮数 2 個と指数）、反復の上限（仮数と指数）、隙間の入口の番号と係数の位置、一周期の微分と 1 の差（仮数 4 個と指数）。
const LOOP_PARAMETERS = 16
// 隙間の入口までの距離に対する、写像へ移る差の上限。
export const GAP_REACH = 0.25
// 一反復ずつ区別する、画素ごとの増減の上限。
const COUNT_DETAIL = 2 ** 20
// 周期点に捕まるかどうかを調べ始める、時間の虚部の大きさ。周期の回数で数える。戻る写像の補正は exp(-2π·6) より小さい。
export const CAPTURED = 6
export const packing = (wide) => (wide ? { bits: 24, levels: 63 } : { bits: 22, levels: 255 })
// GPU は連続する番号を同時に進め、一番遅い画素を待つ。反復数の近い画素がまとまるよう、番号を 8×8 の正方形に割り当てる。
export const tiledPixel = `
fn tiledPixel(id:u32,width:u32)->u32{
  let columns=(width+7u)/8u;
  let x=8u*((id/64u)%columns)+(id&7u);
  let y=8u*((id/64u)/columns)+((id>>3u)&7u);
  return select(y*width+x,0xffffffffu,x>=width);
}`
// 長さの二乗だけが f32 の範囲を越える点は 3e38 で返す。その点の対数は、座標を縮めて求める。
export const escapeLog = `
fn escapeLog(hit:vec4f)->f32{
  let near=hit.yz*0x1p-32;
  return select(log2(hit.w),64.0+log2(dot(near,near)),hit.w>=3e38);
}`
// 一つの投入で待っている画素の番号を 0 に戻し、必要な数のレーンだけを動かす。
// turn は続けて投入した回数。途中の画素の数と状態の置き場所を、交互に使う。
export function dispatchPool(device, pass, pool, count, turn = 0, most = POOL_LANES) {
  const side = turn & 1, lanes = Math.min(count, most)
  if (turn) {
    device.queue.writeBuffer(pool, 8 - 4 * side, new Uint32Array(1))
    device.queue.writeBuffer(pool, 12, new Uint32Array([side]))
  } else device.queue.writeBuffer(pool, 0, new Uint32Array(4))
  pass.dispatchWorkgroups(Math.max(Math.ceil(lanes / CREW), turn ? Math.min(lanes, SPREAD) : 0))
}
export const tiledGroups = (width, count) => Math.ceil(width / 8) * Math.ceil(count / width / 8)
// 固定小数点で一標本を求める時間の見積もり（ms）。超越関数は四則より一桁以上重い。
export function repairCost({ task, program }) {
  const step = program.ops.reduce((sum, { kind }) =>
    sum + (['sin', 'cos', 'sinh', 'cosh', 'exp', 'logr', 'angle', 'powr', 'hypot'].includes(kind) ? 8e-3 : 3e-4), 0)
  return task.maxIter * step / 2
}

// 参照から離れた後の計算。桁落ちの大きい級数、履歴式、単精度で決まらなかった画素は、
// 単精度 2 個の組で倍精度相当の桁を保つ。絶対座標でも画素の間隔が残るため、参照を替えずに続けられる。
// bounded は、途中の値が組の範囲を越えないと分かっている式。指数を分けた演算は展開すると大きいので、使わない式には置かない。
// single は、組の精度の計算を、指数を分けた一種類だけにする場合。
export function pairedAdvance(program, converge, locked, bounded = false, single = false) {
  const length = historyLength(program), points = historyPoints(program)
  return `
${pairedFloatFunctions}${bounded ? '' : widePairFunctions}
${program.history ? pairedHistory(program) : ''}
${single ? 'fn pairAdvanceHold(c:vec4f){}' : pairedStep(program, 'pairAdvance', !!converge && canSplit(program))}${bounded ? '' : widePairedStep(program, 'pairAdvanceWide')}
${converge ? pairedStep(converge.seed, 'pairSeed') + pairedStep(converge.residual, 'pairResidual') : ''}
var<private> zLow:vec2f;
var<private> parameterPair:vec4f;
var<private> parameterHeld:bool;
fn widened(high:vec2f,low:vec2f)->vec4f{return vec4f(pSum(high.x,low.x),pSum(high.y,low.y));}
// c だけで決まる値は、参照を離れる画素だけが使う。
fn holdPair(){if(!parameterHeld){parameterHeld=true;pairAdvanceHold(parameterPair);}}
${bounded ? `// 周期を確かめる計算は、始めの点の丸めだけで脱出円の外へ出ることがある。範囲を越えた点は極に置いて続ける。
fn pairNext(z:vec4f)->vec4f{
  let next=pairAdvance(z,parameterPair,0.0);
  return select(next,vec4f(1e20,0.0,0.0,0.0),pOverflowed(next));
}
// 極から戻らない点は同じ値を繰り返し、どの間隔の差も 0 に見える。その動きから周期を読み取らない。
fn stuck(z:vec4f)->bool{return z.x==1e20;}` : `// 途中の値が f32 の範囲を越えた画素は、その反復から指数を分けて進める。
fn pairNext(z:vec4f)->vec4f{
  ${single ? 'return pairAdvanceWide(z,parameterPair,0.0);' : `var next:vec4f;
  if(!pairWide){
    next=pairAdvance(z,parameterPair,0.0);
    pairWide=pairWide || pOverflowed(next);
  }
  if(pairWide){next=pairAdvanceWide(z,parameterPair,0.0);}
  return next;`}
}
fn stuck(z:vec4f)->bool{return false;}`}
// 参照の m 番目の点から離れる。履歴式では、直前までの差分も絶対座標に直す。
fn separate(m:u32,d:vec2f,e:i32)->vec2f{
  holdPair();
  ${program.reads?.length ? '// 差分のまま残した点は、読むときに絶対座標へ直す。\n  separatedAt=m;' : ''}
  ${program.history ? `
  for(var k=1u;k<${length}u && k<=m;k++){
    let i=m-k;
    ${length ? `let saved=past[i%${length}u];
    pairPast[i%${length}u]=widened(orbit[i].xy,lowDigits(i)+saved.xy*power(-i32(saved.z)));` : 'break;'}
  }
  ${points.map((n) => `if(m>${n}u){pairPoint${n}=widened(orbit[${n}].xy,lowDigits(${n}u)+at${n}.xy*power(-i32(at${n}.z)));}`).join('\n  ')}` : ''}
  let pair=widened(orbit[m].xy,lowDigits(m)+d*power(-e));
  zLow=pair.yw;
  return pair.xz;
}
${locked ? `
// 脱出後の続きも、同じ反復番号と履歴で進める。
var<private> escapeAt:u32;
fn advance(z:vec2f,c:vec2f)->vec2f{
  let wide=vec4f(z.x,0.0,z.y,0.0);
  ${program.history ? 'pairKeep(escapeAt,wide);' : ''}
  let next=pairAdvance(wide,parameterPair,f32(escapeAt));
  escapeAt++;
  return next.xz;
}` : ''}`
}

// 参照から離れた画素が、自身の吸引的な周期に捕まったことを確かめる。いまの点の近くの周期点をニュートン法で求め、
// 一周期の写像の微分と、いまの点までの微分の変化から、軌道が離れない範囲に入っているかどうかを決める。
// 式の値だけを組の精度で評価するので、どの式にも使える。ほかのレーンと一緒に少しずつ進める。
// 区間をまとめて進む画素は、上限まで回っても手数が少ない。それでも長く残る画素だけ、周期に捕まったかどうかを調べる。
const WATCH_AFTER = 16384
const settlingShader = (converge, worked = 'n') => `
const MAX_TRIAL=4096u;
const PROBE=0x1p-17;
var<private> markZ:vec2f;
var<private> markN:u32;
var<private> remark:bool;
var<private> closest:f32;
var<private> closestAt:u32;
var<private> trial:u32;
var<private> trialAt:u32;
var<private> trialProbe:u32;
var<private> trialRound:u32;
var<private> trialLast:bool;
${converge ? 'var<private> trialRest:f32;' : ''}
var<private> trialFrom:vec4f;
var<private> trialZ:vec4f;
var<private> trialNow:vec4f;
var<private> trialMiss:array<vec2f,5>;
var<private> firstSlope:vec4f;
var<private> firstMiss:vec2f;
fn probeStart(k:u32)->vec4f{
  let h=select(-PROBE,PROBE,(k&1u)==1u);
  if(k==0u){return trialZ;}
  if(k<3u){return vec4f(pAdd(trialZ.xy,vec2f(h,0.0)),trialZ.zw);}
  return vec4f(trialZ.xy,pAdd(trialZ.zw,vec2f(h,0.0)));
}
fn beginTrial(z:vec4f,period:u32){
  trial=period;trialZ=z;trialFrom=z;trialProbe=0u;trialAt=0u;trialRound=0u;trialLast=false;trialNow=z;${converge ? 'trialRest=1e30;' : ''}
}
fn ratioOf(a:vec2f,b:vec2f)->vec2f{return vec2f(a.x*b.x+a.y*b.y,a.y*b.x-a.x*b.y)/dot(b,b);}
fn turnedBy(a:vec2f,b:vec2f)->vec2f{return vec2f(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
// 目印を付けた点に最も近づいたときの反復数を残す。
fn revisit(z:vec2f,n:u32){
  let back=z-markZ;
  let size=dot(back,back);
  if(n>markN && size<closest){closest=0.25*size;closestAt=n-markN;}
}
// 目印を付け直す。同じ所へ戻っていれば、その反復数を周期として確かめ始める。
// 確かめる計算は一周期の数十倍かかるので、それまでに進めた反復より短い場合だけ始める。
fn mark(z:vec4f,n:u32){
  remark=false;
  if(closest<1e-6 && closestAt>0u && closestAt<=MAX_TRIAL && 40u*closestAt<=${worked}){beginTrial(z,closestAt);}
  markZ=z.xz;markN=n;closest=1e30;closestAt=0u;
}
// 0 は途中、1 は捕まった、2 は決まらない。
fn advanceTrial(bailout:f32)->u32{
  for(var k=0u;k<${APART_RUN}u && trialAt<trial;k++){
    trialNow=pairNext(trialNow);
    trialAt++;
    ${converge ? `if(!(max(abs(trialNow.x),abs(trialNow.z))<1e6)){return 2u;}
    if(trialProbe==0u){let rest=pairResidual(trialNow,parameterPair,0.0).xz;trialRest=min(trialRest,dot(rest,rest));}` : 'if(!(dot(trialNow.xz,trialNow.xz)<bailout)){return 2u;}'}
  }
  if(trialAt<trial){return 0u;}
  let start=probeStart(trialProbe);
  trialMiss[trialProbe]=vec2f(pSub(trialNow.xy,start.xy).x,pSub(trialNow.zw,start.zw).x);
  trialProbe++;
  trialAt=0u;
  if(trialProbe<5u){trialNow=probeStart(trialProbe);return 0u;}
  trialProbe=0u;
  let miss=trialMiss[0];
  let across=(trialMiss[1]-trialMiss[2])/(2.0*PROBE);
  let along=(trialMiss[3]-trialMiss[4])/(2.0*PROBE);
  let j=vec4f(across.x,along.x,across.y,along.y);
  if(trialRound==0u){firstSlope=j;firstMiss=miss;}
  let y=vec2f(pSub(trialFrom.xy,trialZ.xy).x,pSub(trialFrom.zw,trialZ.zw).x);
  let away=length(y);
  // (1+J) の作用素ノルムの二乗から 1 を引いた値の半分。負なら、周期点のそばの差はどの向きにも縮む。
  let a=2.0*j.x+j.x*j.x+j.z*j.z;
  let c=2.0*j.w+j.y*j.y+j.w*j.w;
  let b=j.y+j.z+j.x*j.y+j.z*j.w;
  let grow=0.25*(a+c+length(vec2f(a-c,2.0*b)));
  let change=firstSlope-j;
  let det=j.x*j.w-j.y*j.z;
  if(det==0.0){return 2u;}
  let jump=vec2f(j.w*miss.x-j.y*miss.y,j.x*miss.y-j.z*miss.x)/det;
  // 周期点が並ぶ所では、残りのずれが小さく見えても微分はまだ変わる。その変化が伸び縮みより十分小さくなるまで続ける。
  let settled=trialLast && length(change)*length(jump)<=0.02*abs(grow)*away;
  if(!settled){
    trialRound++;
    if(trialRound>12u){return 2u;}
    if(!(length(jump)+away<0.0625)){return 2u;}
    trialZ=vec4f(pAdd(trialZ.xy,vec2f(-jump.x,0.0)),pAdd(trialZ.zw,vec2f(-jump.y,0.0)));
    trialLast=length(jump)<=max(1e-3*length(y+jump),1e-12);
    trialNow=trialZ;${converge ? '\n    trialRest=1e30;' : ''}
    return 0u;
  }${converge ? `
  // 根へゆっくり近づいている画素は、いずれ許容値に届く。周期上のどの点でも残差が残る場合だけを、収束しないとみなす。
  if(!(trialRest>${(16 * converge.tolerance ** 2).toExponential()})){return 2u;}` : ''}
  let mu=j.xz;
  // 組の精度の丸めから見積もった、微分の誤差。
  let slack=1e-8+2e-9*f32(trial)+1e-6*length(mu);
  if(!(grow< -slack)){return 2u;}
  if(2.0*length(change)< -grow){return 1u;}
  if(length(vec2f(j.x-j.w,j.y+j.z))>0.01*length(mu)+slack || length(vec2f(change.x-change.w,change.y+change.z))>0.02*length(change.xz)+slack){return 2u;}
  // z について正則な写像。いまの点での値と微分から、二次と三次の係数を求める。
  let rest=ratioOf(firstMiss-turnedBy(mu,y),y);
  let cube=change.xz-2.0*rest;
  let bend=3.0*rest-change.xz;
  if(!(length(cube)<0.5*length(bend))){return 2u;}
  // 比 (z-p1)/(z-p2) の大きさは一周期ごとに縮み、軌道はその等高線の内側から出ない。
  let other=turnedBy(ratioOf(mu,bend),y);
  let apartBy=length(other);
  var ratio=away/length(y+other);
  if(!(ratio<0.98)){return 2u;}
  let skew=4.0*length(cube)/(length(bend)*away);
  ratio*=exp(min(skew*apartBy*(1.0+ratio/(1.0-ratio)),10.0));
  if(!(ratio<0.98)){return 2u;}
  let wide=apartBy*ratio/(1.0-ratio);
  return select(2u,1u,wide<8.0*away && wide<0.0625);
}`

// 先頭の反復の差分を、画素の位置の多項式から求める。係数の実部と虚部を次の点として並べ、最後に指数を置く。
function prefixShader(degree) {
  const powers = prefixPowers(degree)
  const term = (k) => `t[${k >> 1}].${k & 1 ? 'zw' : 'xy'}`
  return `
fn prefixDelta(n:u32,at:vec2f)->vec3f{
  let k=u32(params[27])+1u+${prefixStride(degree)}u*n;
  let t=array(${Array.from({ length: prefixStride(degree) }, (_, i) => `table[k+${i}u]`).join(',')});
  return vec3f(${powers.map(([i, j], k) => `${term(k)}*(${[...Array(i).fill('at.x'), ...Array(j).fill('at.y')].join('*')})`).join('+')},t[${powers.length >> 1}].${powers.length & 1 ? 'z' : 'x'});
}`
}

// 画面全体の多項式より先の反復を、8×8 画素の区画ごとの三次式で飛ばす。区画に並べた 10 点の差分を同じ手順で進め、
// 補間で表せる最後の点を残す。式の微分は使わず、折り返しや分岐で曲がった区画は、検算の点との差が開いた時点で止まる。
const TILE = 8
// 区画の並べ方。点の間隔は、標本をずらした画素も点の内側に収まるようにする。最後の一点は、最も遠い角での検算に使う。
const TILE_NODES = [[0, 0], [1, 0], [2, 0], [3, 0], [0, 1], [1, 1], [2, 1], [0, 2], [1, 2], [0, 3], [3, 3]]
// 検算の点での、点の間隔に対する誤差。画素の位置に直すと、角でも 1/180 画素に収まる。
const TILE_TOLERANCE = 2e-3
// 区画ごとの行数。先頭は m、n、指数、状態で、残りは差分を並べた多項式の係数。
const TILE_ROWS = 6
// 円の近くでは、点の間にある画素が先に脱出することがある。
const TILE_BAILOUT = 0.9
const TILE_STEPS = 4096
// 区画の状態。離れた点は絶対座標で、使えない区画は画面全体の多項式から始める。
const TILE_APART = 1, TILE_UNUSED = 2
const tileCount = (w, h) => Math.ceil(w / TILE) * Math.ceil(h / TILE)
export const tileBytes = (w, h) => 16 * TILE_ROWS * tileCount(w, h)
export const tileGroups = (w, h) => Math.ceil(tileCount(w, h) / CREW)

// これより標本の少ない画像は計算が短く、CPU での準備を待つ時間の方が長い。カーネルを増やす分だけ、初回が遅くなる。
const TILED_SAMPLES = 2 ** 19
/**
 * 区画ごとに進めた点から始める利点があり、画素が一点ずつの差分だけで進む式かどうか。
 * 過去の点や残差、画素ごとに覚える値を使う式は、点をまとめて進められない。
 */
export function startsByTile(source, { w, h, supersampling }, { distant, atlas, loop, gap, coil, degree, leap }) {
  const program = kernelProgram(source)
  return w * h * (supersampling || 1) ** 2 >= TILED_SAMPLES && !!degree && leap && !distant && !atlas && !loop && !gap && !coil && !program.converge && !program.history && !parameterOnly(program)
}

function tileShader({ hasTable, cubic, lean, precise, direct, locked, late, stride, levels }) {
  // 点の値は配列に置かず、点ごとの変数に展開する。添字で読む配列は GPU のメモリーに置かれ、まれに組全体の値が壊れた。
  const each = (body) => TILE_NODES.map((_, i) => `{${body.replaceAll('[i]', i)}}`).join('\n    ')
  const list = (name) => TILE_NODES.map((_, i) => name + i).join(',')
  const declare = (name) => TILE_NODES.map((_, i) => `var ${name}${i}:vec2f;`).join('')
  // 画素ごとの計算と同じく、始点の近くで離れる区画は、参照の先頭へ戻す。
  const homeFirst = !direct && !locked
  return `
@group(0) @binding(9) var<storage,read_write> tiles:array<vec4f>;
// 点の値を格子の差分に直し、三次式で検算の点を表せるかどうかを返す。
fn formed(${TILE_NODES.map((_, i) => `a${i}:vec2f`).join(',')})->bool{
  let x1=a1-a0;let x2=a2-a1;let y1=a4-a0;let y2=a7-a4;
  let u1=a5-a4;
  let xx=x2-x1;let yy=y2-y1;let xy=u1-x1;
  let xxx=(a3-a2)-x2-xx;let yyy=(a9-a7)-y2-yy;
  let xxy=(a6-a5)-u1-xx;let xyy=(a8-a7)-u1-xy;
  let corner=3.0*(x1+xx+y1+yy)+9.0*(xy+xxy+xyy)+xxx+yyy;
  let miss=abs(corner-(a10-a0));
  let unit=max(abs(x1),abs(y1));
  return max(miss.x,miss.y)<=${TILE_TOLERANCE}*max(unit.x,unit.y);
}
@compute @workgroup_size(${CREW})
fn main(@builtin(global_invocation_id) lane:vec3u){
  let row=${TILE_ROWS}u*lane.x;
  if(row>=arrayLength(&tiles)){return;}
  let columns=(u32(params[2])+${TILE - 1}u)/${TILE}u;
  let origin=${TILE}.0*vec2f(f32(lane.x%columns),f32(lane.x/columns))-0.5;
  let ec=i32(params[8]);
  let c=vec2f(params[9],params[10]);
  let bailout=${TILE_BAILOUT}*params[11];
  let limit=u32(params[12]);
  let last=u32(params[13]);
  let start=orbit[0].xy;
  let ahead=table[u32(params[27])];
  ${declare('d')}
  ${declare('kept')}
  ${declare('dc')}
  var n=u32(ahead.z);
  var m=n;
  var e=ec;
  var still=true;
  var apart=false;
  ${TILE_NODES.map(([x, y], i) => `{
    let place=origin+vec2f(${(x * TILE / 3).toFixed(8)},${(y * TILE / 3).toFixed(8)})-vec2f(params[4],params[5]);
    dc${i}=place*vec2f(params[6],params[7])*vec2f(params[24],params[25]);
    still=still && all(dc${i}==vec2f(0.0));
    let begin=prefixDelta(u32(ahead.w),place/ahead.xy);
    d${i}=begin.xy;
    e=i32(begin.z);
  }`).join('\n  ')}
  uncertain=false;
  if(!formed(${list('d')})){
    tiles[row]=bitcast<vec4f>(vec4u(0u,0u,0u,${TILE_UNUSED}u));
    return;
  }
  ${each('kept[i]=d[i];')}
  var state=vec4u(m,n,bitcast<u32>(e),0u);
  for(var step=0u;step<${TILE_STEPS}u;step++){
    var fine=n+1u<limit;
    ${direct ? '' : `if(apart){
      ${each(`
        let z=advance(d[i],c+dc[i]*power(-ec));
        let gap=abs(z-start);
        fine=fine && dot(z,z)<=bailout && max(gap.x,gap.y)>=0.001;
        d[i]=z;
      `)}
      if(!fine || !formed(${list('d')})){break;}
      n++;
      ${each('kept[i]=d[i];')}
      state=vec4u(m,n,bitcast<u32>(e),${TILE_APART}u);
      continue;
    }`}
    var top=vec2f(0.0);
    ${each('top=max(top,abs(d[i]));')}
    let shift=peakExponent(top);
    if(shift== -127){break;}
    let next=select(min(e-shift,ec+60),e-shift,still);
    let lift=power(next-e);
    ${each('d[i]*=lift;')}
    e=next;
    var skipped=false;
    ${hasTable ? `if(m>0u && ((m-1u)&${(1 << FIRST_LEVEL) - 1}u)==0u){
      let size=log2(max(top.x,top.y)*lift)+0.5-f32(e);
      var length=0u;
      var at=0u;
      var scales=vec4f(0.0);
      var curved=false;
      for(var l=0u;l<u32(params[16]);l++){
        let bits=l+${FIRST_LEVEL}u;
        let k=(m-1u)>>bits;
        let step=1u<<bits;
        if((k<<bits)!=m-1u || m+step>last || n+step>=limit){break;}
        let base=u32(params[${levels}u+l])+${stride}u*k;
        let info=table[base+2u];
        let within=info.z>size;
        ${cubic ? `if(!within){
          let range=table[base+8u];
          if(!(range.z>size && range.w<size)){break;}
        }` : 'if(!within){break;}'}
        curved=!within;
        length=step;
        at=base;
        scales=info;
      }
      if(length>0u){
        let a=table[at];let b=table[at+1u];
        let ka=scales.x-f32(e);
        let kb=select(scales.y-f32(ec),NEVER,still);
        let high=max(ka,kb);
        ${each(`
          var moved=vec2f(dot(a.xy,d[i]),dot(a.zw,d[i]));
          ${cubic ? 'if(curved){moved=cubicMap(a,at+3u,d[i],dc[i],power(-e-i32(scales.w)));}' : ''}
          d[i]=weigh(moved,ka,high)+weigh(vec2f(dot(b.xy,dc[i]),dot(b.zw,dc[i])),kb,high);
        `)}
        e=-i32(high);
        m+=length;
        n+=length;
        skipped=true;
      }
    }` : ''}
    if(!skipped){
      let here=orbit[m];
      if(here.w==${UNRECORDED.toExponential()} || !fine || m+1u>last){break;}
      let at=u32(abs(here.w));
      if(here.w==0.0 || (here.w<0.0 && f32(1-e)>=table[at+9u].y)){
        ${lean ? 'break;' : `let real=select(power(-e),0.0,e>126);
        ${each('d[i]=delta(here.xy,c,d[i],dc[i]*power(e-ec),power(min(e,100)),real,m,f32(e));')}`}
      }else{
        ${TILE_NODES.map((_, i) => `var pairs${i}:vec4f;`).join('')}
        var high=NEVER;
        ${each(`
          ${lean || !precise ? 'pairs[i]=expandedDelta(at,d[i],dc[i],e,ec);' : `if(here.w>0.0){pairs[i]=preciseDelta(at,d[i],dc[i],e,ec,m);}
          else{pairs[i]=expandedDelta(at,d[i],dc[i],e,ec);}`}
          high=max(high,max(pairs[i].y,pairs[i].w));
        `)}
        if(high<=NEVER){break;}
        ${each('let v=pairs[i];d[i]=vec2f(v.x*power(i32(max(v.y-high,-127.0))),v.z*power(i32(max(v.w-high,-127.0))));')}
        e=-i32(high);
      }
      m++;
      n++;
    }
    let reach=orbit[m];
    let real=power(-e);
    top=vec2f(0.0);
    ${homeFirst ? 'var fromStart=0.0;' : ''}
    ${each(`
      let point=reach.xy+d[i]*real;
      fine=fine && dot(point,point)<=bailout;
      top=max(top,abs(d[i]));
      ${homeFirst ? 'let away=point-orbit[0].xy;fromStart=max(fromStart,dot(away,away));' : ''}
    `)}
    let peak=peakExponent(top);
    if(!fine || uncertain || peak==128){break;}
    if(!skipped && peak-e>=${late ? LATE_EXPONENT : FREE_EXPONENT}${homeFirst ? ` && fromStart>=params[${HOME_REACH + 1}]*params[${HOME_REACH + 1}]` : ''}){
      // 組の精度で進める式は、離れた後を画素ごとの計算に任せる。
      ${direct ? 'break;' : `apart=true;
      ${each('d[i]=reach.xy+d[i]*real;')}`}
    }${locked ? '' : `else{
      // 画素ごとの計算と同じ条件で、区画全体を参照の先頭からの差分に置き換える。
      let gap=i32(reach.z)+e;
      let ended=m>=last;
      if(gap<3+peak || ended){
        if(gap>100){
          if(ended){break;}
        }else{
          let pair=table[m>>1u];
          let near=select(pair.xy,pair.zw,(m&1u)==1u)*power(gap);
          var before=0.0;
          var after=0.0;
          ${each(`
            let moved=d[i]+near;
            before+=dot(d[i],d[i]);
            after+=dot(moved,moved);
          `)}
          if(ended || after<before || ${powerVanishes(`i32(params[${HOME_LIMIT}])`, 'peak')}){
            if(gap>8+peak){break;}
            ${each('d[i]+=near;')}
            m=0u;
          }
        }
      }
    }`}
    if(!formed(${list('d')})){break;}
    ${each('kept[i]=d[i];')}
    state=vec4u(m,n,bitcast<u32>(e),select(0u,${TILE_APART}u,apart));
  }
  tiles[row]=bitcast<vec4f>(state);
  // 格子の差分を、多項式の係数として並べる。
  let x1=kept1-kept0;let x2=kept2-kept1;let y1=kept4-kept0;let y2=kept7-kept4;
  let u1=kept5-kept4;
  let xx=x2-x1;let yy=y2-y1;let xy=u1-x1;
  tiles[row+1u]=vec4f(kept0,x1);
  tiles[row+2u]=vec4f(y1,xx);
  tiles[row+3u]=vec4f(xy,yy);
  tiles[row+4u]=vec4f((kept3-kept2)-x2-xx,(kept6-kept5)-u1-xx);
  tiles[row+5u]=vec4f((kept8-kept7)-u1-xy,(kept9-kept7)-y2-yy);
}
`
}

// 画素の開始点を、区画の三次式から求める。
const tiledStart = `
  let tile=vec2u(xy)/${TILE}u;
  let tileRow=${TILE_ROWS}u*(tile.y*((width+${TILE - 1}u)/${TILE}u)+tile.x);
  let begun=bitcast<vec4u>(tiles[tileRow]);
  if(begun.w==${TILE_UNUSED}u){
    let begin=prefixDelta(u32(ahead.w),place);
    d=begin.xy;
    e=i32(begin.z);
    m=known;
    n=known;
  }else{
    let t=(xy+offset-${TILE}.0*vec2f(tile)+0.5)*${(3 / TILE).toFixed(8)};
    let t2=0.5*t*(t-1.0);
    let t3=t2*(t-2.0)*${(1 / 3).toFixed(8)};
    let f0=tiles[tileRow+1u];let f1=tiles[tileRow+2u];let f2=tiles[tileRow+3u];let f3=tiles[tileRow+4u];let f4=tiles[tileRow+5u];
    d=f0.xy+(f0.zw*t.x+f1.xy*t.y+(f1.zw*t2.x+f2.xy*(t.x*t.y)+f2.zw*t2.y+(f3.xy*t3.x+f3.zw*(t2.x*t.y)+f4.xy*(t.x*t2.y)+f4.zw*t3.y)));
    m=begun.x;
    n=begun.y;
    e=bitcast<i32>(begun.z);
  }`

// 先頭の反復の軌道配色の集計。始める点の行の次に、中央の値、個数、位置の多項式の係数を並べる。
function leadShader(degree, mode) {
  const powers = prefixPowers(degree)
  return `
fn trapLead(at:vec2f,rows:u32){
  let k=u32(params[27])+1u+${prefixStride(degree)}u*(rows+1u);
  let head=table[k];
  let count=head.y;
  if(count==0.0){return;}
  let t=array(${Array.from({ length: Math.ceil(powers.length / 4) }, (_, i) => `table[k+${i + 1}u]`).join(',')});
  let value=head.x+(${powers.map(([i, j], k) => `t[${k >> 2}].${'xyzw'[k & 3]}*(${[...Array(i).fill('at.x'), ...Array(j).fill('at.y')].join('*')})`).join('+')});
  ${trapLeadShader(mode)}
}`
}

// 一周期をまとめた歩を一度に続ける回数と、吸引的な周期を調べ始めるまでの回数（2 の冪の指数）。
const TURN_RUN = 256,
  PROBED_TURNS = 8,
  // 続ける回数の上限（2 の冪の指数）と、そのうち周期を確かめる計算に使う割合（の逆数）。
  MOST_RUN = 15,
  TURN_CREDIT = 16
// 相似形の中の一周期を、w → w^degree + C の差分一回で進める。w は始点からのずれを κ 倍したもので、turnD は参照の w との差（指数は -turnE）。
// 表は順に、κ と一周期の反復数、C の単位と参照の周回数、1/κ と参照が閉じているか、始点の近くへ戻る点の w。
function turnShader(degree, direct) {
  const lines = []
  let binomial = 1
  for (let i = degree - 1; i > 0; i--) {
    binomial = (binomial * (i + 1)) / (degree - i)
    lines.push(`${lines.length ? 'raised=turnTimes(raised,W);' : 'var raised=W;'}q=turnTimes(q,x)+${binomial}.0*raised;`)
  }
  return `${direct ? '' : pairedBasics}
fn turnTimes(a:vec2f,b:vec2f)->vec2f{return vec2f(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
var<private> turnRows:u32;
var<private> turnCount:u32;
var<private> turnClosed:bool;
var<private> turnStill:bool;
var<private> turnC:vec2f;
var<private> turnEC:i32;
var<private> turnD:vec2f;
var<private> turnE:i32;
var<private> turnK:u32;
var<private> turnAt:vec2f;
// 仮数を 1 の近くへそろえる。C より極端に小さい差は、C の桁を失わない範囲で止める。
fn turnTrim(d:vec2f,e:i32){
  let size=peakExponent(d);
  if(size== -127){turnD=vec2f(0.0);turnE=turnEC;return;}
  turnE=select(min(e-size,turnEC+60),e-size,turnStill);
  turnD=d*power(turnE-e);
}
// 一周期進める。0 は始点から離れるので進めなかったこと、2 は参照の先頭へ乗り換えたこと、3 は参照の末尾へ着いたことを表す。
fn turnStep()->u32{
  let W=table[turnRows+3u+turnK].xy;
  let x=turnD*select(power(-turnE),0.0,turnE>126);
  let fromD=turnD;
  let fromE=turnE;
  var q=vec2f(1.0,0.0);
  ${lines.join('\n  ')}
  turnAt=W+x;
  turnTrim(turnTimes(turnD,q)+turnC*power(turnE-turnEC),turnE);
  let ahead=table[turnRows+4u+turnK].xy;
  let w=ahead+turnD*select(power(-turnE),0.0,turnE>126);
  if(!(dot(w,w)<${2 ** 20}.0) || turnE< -20){
    turnD=fromD;
    turnE=fromE;
    return 0u;
  }
  turnK++;
  if(turnK==turnCount && turnClosed){turnK=0u;return 2u;}
  if(turnE<=100 && dot(w,w)<dot(w-ahead,w-ahead)){
    turnTrim(turnD+ahead*power(turnE),turnE);
    turnK=0u;
    return 2u;
  }
  return select(1u,3u,turnK==turnCount);
}
// 参照の先頭から数える画素が、始点から離れ始めた後の一周期。w が大きいので、指数を分けて w^degree + C を求める。
// 始点からの距離が 2^far を越えるなら、進めずに false を返す。
fn turnLeap(far:i32)->bool{
  let e=${degree}*turnE;
  if(peakExponent(turnD)*${degree}+2-e>far){return false;}
  var raised=turnD;
  ${'raised=turnTimes(raised,turnD);'.repeat(degree - 1)}
  turnTrim(raised+table[turnRows+4u].xy*power(e)+turnC*power(e-turnEC),e);
  return true;
}
// 直前の一周期の微分。
fn turnSlope()->vec2f{
  var slope=turnAt;
  ${'slope=turnTimes(slope,turnAt);'.repeat(degree - 2)}
  return ${degree}.0*slope;
}
// 実部と虚部を f32 の組で持つ複素数の積。
fn turnExact(a:vec4f,b:vec4f)->vec4f{
  return vec4f(pSub(pMul(a.xy,b.xy),pMul(a.zw,b.zw)),pAdd(pMul(a.xy,b.zw),pMul(a.zw,b.xy)));
}
// 点 rest（指数は -e）が laps 周期後に apart だけずれて戻るとき、その近くに吸引的な周期点があるかどうか。
// 一周期の写像の臨界点は一つだけなので、吸引的な周期点があれば、どの画素の軌道もそこへ引き寄せられ、脱出しない。
// 乗数と 1 の差はごく小さいことがあるので、周期点はニュートン法で、組の精度のまま求める。
fn turnSettles(rest:vec2f,e:i32,laps:u32,apart:vec2f,rate:vec2f)->bool{
  let unit=select(power(-e),0.0,e>126);
  let first=table[turnRows+4u];
  let moved=turnC*select(power(-turnEC),0.0,turnEC>126);
  let c=vec4f(pAdd(first.xz,vec2f(moved.x,0.0)),pAdd(first.yw,vec2f(moved.y,0.0)));
  // 乗数の誤差が画素の大きさに響く画角では、1 との差がそれより大きいときだけ決める。
  let sure=table[turnRows+3u].z;
  var guess=vec4f(rest.x*unit,0.0,rest.y*unit,0.0);
  var gap=apart*unit;
  var over=vec2f(1.0,0.0)-rate;
  var before=vec4f(rate.x,0.0,rate.y,0.0);
  var last=1e30;
  for(var round=0u;round<8u;round++){
    let step=turnTimes(gap,vec2f(over.x,-over.y))/dot(over,over);
    let size=dot(step,step);
    if(!(size<4.0) || !(size<=last)){return false;}
    last=size;
    guess=vec4f(pAdd(guess.xy,vec2f(step.x,0.0)),pAdd(guess.zw,vec2f(step.y,0.0)));
    var z=guess;
    var slope=vec4f(1.0,0.0,0.0,0.0);
    for(var lap=0u;lap<laps;lap++){
      var raised=z;
      ${'raised=turnExact(raised,z);'.repeat(degree - 2)}
      slope=turnExact(slope,raised)${Number.isInteger(Math.log2(degree)) ? `*${degree}.0` : ';slope=vec4f(pMul(slope.xy,vec2f(' + degree + '.0,0.0)),pMul(slope.zw,vec2f(' + degree + '.0,0.0)))'};
      z=turnExact(raised,z);
      z=vec4f(pAdd(z.xy,c.xy),pAdd(z.zw,c.zw));
      if(!(dot(slope.xz,slope.xz)<1e20 && dot(z.xz,z.xz)<1e3)){return false;}
    }
    gap=vec2f(pSub(z.xy,guess.xy).x,pSub(z.zw,guess.zw).x);
    over=vec2f(pSub(vec2f(1.0,0.0),slope.xy).x,-slope.z);
    // 周期点へ近づいて乗数がほぼ決まれば、1 より小さいかどうかを調べる。
    let room=0.5*pSub(vec2f(1.0,0.0),pAdd(pMul(slope.xy,slope.xy),pMul(slope.zw,slope.zw))).x;
    let change=vec2f(pSub(slope.xy,before.xy).x,pSub(slope.zw,before.zw).x);
    before=slope;
    if(dot(change,change)<0.0625*room*room){return room>sure;}
  }
  return false;
}
`
}

// 画素の軌道を参照の先頭へ戻しながら進める。区間を飛ばす表は短い順に調べる。
// rim は、脱出円のすぐ近くを通る点の内外を組の精度で決め直すかどうか。thrown は、参照が単精度の範囲の外へ脱出するかどうか。
// trap は軌道配色の設定、period は周期の上限。どちらも通常の反復結果に加えて求める。
// converging は、許容差まで縮む前の軌道からも周期を求めるカーネル。
// exact は、単精度で決まらなかった画素を同じ参照で求め直すカーネル。
// absolute は、その計算を参照との差分に戻さず、最初から最後まで組の精度の絶対座標で行う。
// bounded は、組の精度の反復が f32 の範囲を越えないと分かっているカーネル。
// late は、参照から大きく離れるまで差分のまま進めるカーネル。
// passage は、参照を離れた後にゆっくり進む区間を、slowPassage.mjs の多項式でまとめて進めるカーネル。
// tiled は、区画ごとに進めた点から始めるカーネル。nodes は、その点を求めるカーネル。
export function rebasedShader(source, { hasTable, cubic = false, distant = false, atlas = false, shifted = false, sealed = false, lean = false, precise = true, valued = false, late = false, trap = null, period = 0, homing = false, converging = false, exact = false, absolute = false, slots = 0, prefix = 0, leap = false, rim = false, thrown = false, loop = false, gap = false, coil = false, turn = 0, vast = false, coded = false, lengthy = vast, handoff = false, strict = false, packed = true, prolonged = false, bounded = false, tiled = false, nodes = false, passage = false, basin = false, cycle: closing = null }) {
  const program = kernelProgram(source)
  const series = cubic && !!trap
  const stride = cubic ? 3 + CUBIC_STRIDE + (series ? SERIES_STRIDE : 0) : trap ? 4 : 3
  const { converge } = program
  // 表のない場所をゆっくり進む画素を、何反復かまとめて進める。脱出する式の集計は、円を越える番号まで一つずつ調べる。
  const creeps = atlas && !sealed && ((!trap && !period) || (!!converge && !closing && !homing)), watched = creeps && !!(trap || period)
  // 収束式は初回だけ別の式を使う。参照の先頭は、その式を通した 1 点目になる。
  const home = converge ? 1 : 0
  const tia = trap?.mode === TRAP_MODE.TIA
  // 脱出後も長く続く集計は、ループを出てから行う。途中で呼ぶと、同時に進む画素が別の反復で脱出するたびに順番待ちになる。
  const deferred = tia && !converge
  // 配色の設定、収束式の初回の係数、区間の位置の順に並ぶ。
  const seedBase = COLOR_PARAMETERS + (trap ? trapParameters(trap).length : period ? 1 : 0)
  const loopBase = seedBase + (converge ? 8 : 0)
  const levels = loopBase + (loop || gap || coil || vast ? LOOP_PARAMETERS : 0)
  const at = (k) => `params[${loopBase + k}]`
  const rich = [program, converge?.residual].some((part) => part?.ops.some(({ kind }) => isRichKind(kind)))
  // 反復番号や履歴に依存する写像は、参照と同じ番号のまま進める。
  const locked = isLocked(program)
  // 収束式は許容値の近くまで残差の桁が要り、根の近くでは単精度の座標の丸めが収束回数に現れる。
  // 半整数べきは組の精度でも平方根と積だけで済む。偏角を通す単精度の計算では、浅い倍率の画素間の差に足りない。
  // 一反復の重い式では、二種類の計算が同じ組のレーンに混ざると、両方の時間がかかる。
  const single = (distant || atlas) && !bounded && !program.history
  const direct = program.special || locked || converge || exact || gap || hasHalfPower(program) ? pairedAdvance(program, converge, locked, bounded, single) : null
  // 縮小写像としての外挿は、同じ写像を繰り返す式だけに使える。
  const settles = period > 0 && !homing && !converging && !locked && !converge && !exact
  // 級数を使わない収束式は、どの画素も近い回数で終わるので、短く区切る利点がない。
  // 手順の上限は APART_RUN 反復ずつの回数で決まっているので、短く区切る分だけ増やす。
  const run = settles ? (prolonged ? 2 : 1) * SETTLE_RUN : program.ops.length >= HEAVY_OPERATIONS && (distant || atlas || !converge) ? HEAVY_RUN : APART_RUN, shorter = APART_RUN / run
  // 組の精度で続ける式は、離れた後も画素の差の桁が残る。
  const homeFirst = !direct && !locked && !absolute
  // c だけで決まる部分式の差分は、画素の開始時の指数で一度だけ求める。
  const held = parameterOnly(program)
  // 残差は参照の値に差分を足して求め、許容値の近くでも画素間の桁を保つ。
  const settled = (value) => (converge ? `
      {let rest=${value};${converging ? '\n      approach(length(rest),n);' : ''}
      if(dot(rest,rest)<=${(converge.tolerance ** 2).toExponential()}){hit=${period ? 'vec4f(2.0,1.0,0.0,0.0)' : `vec4f(${counted('n+4u')},point,-2.0)`};running=false;break;}}` : '')
  // 長い反復では、参照の先頭へ戻らない画素の繰り返しも調べる。
  const guarded = (lengthy || strict) && !trap && !period && !locked
  // 軌道の集計でも、同じ点を繰り返す画素は残りをまとめて済ませる。
  const repeats = !!trap && canRepeatTrap(trap) && !locked && !closing
  // 長い反復では、各レーンが途中の状態を残して投入を終え、次の投入で続きから進める。
  const resumes = guarded && packed
  // 単精度で長く進めた画素を、組の精度のカーネルへ回す。
  const loose = strict && !direct && !trap && !period
  // 参照の周期表がない画角でも、組の精度の反復から画素自身の吸引的な周期を確かめる。
  const settling = guarded && !!direct && !absolute
  const captures = loop && cubic && !trap && !period
  // 相似形の中で、一周期をまとめて進める。
  const turning = coil && turn > 1 && !trap && !period && !locked && !homing && !tia && !converge
  // 核の参照を何周も進む間は、同じ長い区間を繰り返し使える。軌道の集計や周期の判定では区間ごとに追加の制約がある。
  const longestFirst = coil && !trap && !period
  // 始点の近くにいる画素は、一周期をまとめた歩（turnShader）で進める。
  const turnLoop = `
    {
      let span=u32(${at(6)});
      turnRows=u32(${at(5)});
      let scale=table[turnRows];let unit=table[turnRows+1u];let back=table[turnRows+2u];
      turnCount=u32(unit.w);
      turnK=m/span;
      if(m==turnK*span && turnK<turnCount){
        let whole=u32(scale.w);
        turnClosed=back.w>0.0;
        turnStill=still;
        turnC=turnTimes(unit.xy,dc);
        turnEC=ec-i32(unit.z);
        turnTrim(turnTimes(scale.xy,d),e-i32(scale.z));
        ${direct ? '' : 'pairGuard=bitcast<u32>(params[22]);'}
        var laps=0u;
        // 長く脱出しない画素では、参照の先頭へ戻った点 rest から、もう一度戻るまでの写像の微分 slope も求める。
        let passed=${vast ? 'leapt.y+log2(max(leapt.x,1e-30))' : 'log2(max(f32(n),1.0))'}-log2(f32(whole));
        // 一度に続ける回数が上限に達した後は、周回が 2^(1/4) 倍になるごとに調べる。
        let probing=passed>=${PROBED_TURNS}.0 && (passed<${MOST_RUN + 1}.0 || fract(4.0*passed)<8.0*exp2(${MOST_RUN}.0-passed));
        // 長い周期も見つかるよう、進んだ周回に比例して、一度に続ける回数を増やす。
        let run=max(${TURN_RUN}u,select(0u,1u<<u32(clamp(passed-1.0,0.0,${MOST_RUN}.0)),passed>=${PROBED_TURNS}.0));
        // 確かめる計算は一歩の手間が大きいので、調べる周回の一部に抑える。
        var credit=run/${TURN_CREDIT}u;
        var homes=0u;
        var rest=vec2f(0.0);
        var eRest=0;
        var restLap=0u;
        var slope=vec2f(0.0);
        var nearest=0.0;
        for(;laps<run;laps++){
          let moved=turnStep();
          // 始点から離れた画素は、ここからは一反復ずつの参照に沿って進める。
          if(moved==0u){
            if(turnK>0u){break;}
            for(;laps<run+64u;laps++){
              if(!turnLeap(${SHARED}-i32(back.z))){break;}
              ${vast ? '' : 'if(n+(laps+1u)*whole>=limit){hit=orbitEnded;running=false;break;}'}
            }
            break;
          }
          ${vast ? '' : `// 始点の近くへ戻る周回の途中では脱出しないので、上限をまたいだ画素は内側と決まる。
          if(n+(laps+1u)*whole>=limit){hit=orbitEnded;running=false;break;}`}
          if(probing){slope=turnTimes(turnSlope(),slope);}
          if(moved==2u){
            let state=vec3f(turnD,f32(turnE));
            if(all(state==saved)){hit=orbitEnded;running=false;break;}
            visits++;
            if((visits&(visits-1u))==0u){saved=state;}
            if(probing){
              if(homes>0u && dot(slope,slope)<1e20){
                let apart=turnD*power(eRest-turnE)-rest;
                let size=dot(apart,apart);
                let period=laps+1u-restLap;
                if(size<nearest && period<=credit){
                  nearest=0.25*size;
                  credit-=period;
                  if(turnSettles(rest,eRest,period,apart,slope)){hit=orbitEnded;running=false;break;}
                  turnD=state.xy;
                  turnE=i32(state.z);
                  turnK=0u;
                }
              }
              homes++;
              if((homes&(homes-1u))==0u || !(dot(slope,slope)<1e20)){
                rest=turnD;
                eRest=turnE;
                restLap=laps+1u;
                slope=vec2f(1.0,0.0);
                nearest=dot(rest,rest);
              }
            }
          }
          if(moved==3u){laps++;break;}
        }
        if(!running){break;}
        if(laps>0u){
          ${vast ? `leapt=addCount(leapt,vec2f(f32(laps)*f32(whole),0.0));
          if(finished(addCount(leapt,vec2f(f32(max(n,1u)),0.0)))){hit=orbitEnded;running=false;break;}` : 'n+=laps*whole;'}
          m=turnK*span;
          d=turnTimes(back.xy,turnD);
          e=turnE-i32(back.z);
          let size=peakExponent(d);
          if(size== -127){d=vec2f(0.0);e=ec;}
          else{let next=select(min(e-size,ec+60),e-size,still);d*=power(next-e);e=next;}
        }
      }
    }`
  // 参照に沿う反復は、毎回の指数の調整や表の確認を省き、差分の式だけを短いループで進める。
  // 逆正接やべきなど一反復の重い式では、例外の反復を二度計算する時間を取り戻せない。
  const quick = !rich && !direct && !distant && !atlas && !lean && !gap && !trap && !period && !converge && !locked && !program.history && !guarded && program.ops.length < HEAVY_OPERATIONS
  const worthy = 1 << (FIRST_LEVEL + WORTHY_LEVEL)
  const joins = captures && !!direct && guarded && !gap
  // 反復数。vast では f32 に収まる符号へ直す。
  const counted = (value) => (vast ? `countCode(${value})` : coded ? `longCode(${value})` : `f32(${value})`)
  // 参照の合流点へ着いた画素は、周期点からの差分に置き換える。一周期の終わりは、合流点へ戻るだけでよい。
  const arrive = loop ? `if(m==junction){
        let near=-i32(${at(6)});
        if(all(d==vec2f(0.0))){e=near;}
        let joint=min(e,near);
        d=d*power(joint-e)+vec2f(${at(4)},${at(5)})*power(joint-near);
        e=joint;
      }else if(m==last){m=junction;}` : ''
  // 単精度で続けられない点を、画素の間隔が残る範囲で組の精度に移す。
  const rescue = direct ? `{
          ${atlas && lean ? '' : `if(e>${PAIRED_EXPONENT}){hit=failed;running=false;break;}`}
          apart=true;
          z=separate(m,d,e);
          break;
        }` : '{hit=failed;running=false;break;}'
  // 確定した周期は、脱出や最大反復の結果と区別できる組にして返す。
  const follow = (z, high, low, plain, at = 'n') => (period ? `
      let found=follow(${z},${high},${low},${plain},parameter,${at},limit);
      if(found!=0u){hit=vec4f(2.0,f32(found),0.0,0.0);running=false;break;}` : '')
  // 計算の状態が以前と完全に一致した軌道は、同じ値を繰り返すので脱出しない。比べる状態は間隔を倍にしながら選び直す。
  // 深い倍率の周期は、始点からのずれを戻るたびに比べて求める。
  const homeward = (offset, exponent) => (homing ? `
          {let found=returned(${offset},${exponent},n);
          if(found!=0u){hit=vec4f(2.0,f32(found),0.0,0.0);running=false;break;}}` : '')
  // 単精度で離れて回ってきた画素の一致は、丸めで止まっただけのことがあるので、組の精度で確かめ直す。
  const cycle = (state, returning = false) => (trap || period || locked ? '' : `
          let state=${state};
          if(all(state==saved)){hit=${loose && returning ? 'failed' : 'orbitEnded'};running=false;break;}
          visits++;
          if((visits&(visits-1u))==0u){saved=state;}`)
  // 単精度のカーネルに判定まで入れると全画素が遅くなるので、該当する画素だけを組の精度のカーネルへ回す。
  const rimmed = (decide) => (!rim ? '' : `if(abs(q-bailout)<params[30]){${direct ? `beyond=${decide};` : '{hit=failed;running=false;break;}'}}`)
  // 座標が有限なら、二乗が f32 の範囲を越えても脱出は確定している。放物線の距離は座標の二乗を使う。
  // 収束式は 1e20 に届くまで脱出とみなさず、離れた点もそのまま続ける。
  const far = (z, leave = (value) => `{hit=${value};running=false;break;}`) => (converge || (trap && !tia && trap.shape === TRAP_SHAPE.PARABOLA) ? `if(!(q<3e38))${leave('failed')}` : `if(!(q<3e38)){
        if(overflowed(${z}))${leave('failed')}
        ${leave(`vec4f(${counted('n+3u')},${z},3e38)`)}
      }`)
  // 途中の点を使わない描画では、多項式で表せる最後の反復から始める（leap）。それ以外は、その範囲の差分だけを多項式から求める。
  // 決まらない周期の候補を、組の精度で続きを進めて調べ直す。
  const retests = converging && !!direct
  // 途中の反復で要る重い確認は、多数決に加えて、組の中でまとめて行う。
  const stalls = retests || settles
  // 式の計算は表を読む反復より桁違いに重い。別の処理として数え、待つ画素がそろってから一緒に計算する。
  const gathers = atlas && !sealed && !stalls && !settling && !deferred
  // 参照の先頭へ戻った画素が数反復で再び離れる周期の判定では、多数が離れたままになる。戻った画素を待たせると、その画素だけが最後に残る。
  const eager = period > 0 && !homing && !converging
  const finish = period ? `var found=tailPeriod(select(0u,m,params[${COLOR_PARAMETERS}]>0.0 && !apart));
  ${retests ? `if(found==${UNKNOWN_PERIOD}u){
    var high=z;
    if(!apart){high=separate(m,d,e);}
    doubtTail(vec4f(high.x,zLow.x,high.y,zLow.y));
  }` : ''}
  return vec4f(2.0,f32(found),0.0,0.0);` : 'return vec4f(2,0,0,0);'
  // 軌道が閉じる式では、閉じるまでの点を残し、続きの集計はその点を繰り返す。写像を続けて掛けないので、丸め誤差が育たない。
  const visited = (z) => (closing ? `rounds[n]=vec4f(${z},${tia ? 'fromC' : '0.0,0.0'});visit(${z},parameter,n);` : `visit(${z},parameter,n);`)
  // TIA は脱出円より先の点も集計する。円の外でも軌道は閉じるので、脱出した番号だけを残し、同じ手順で閉じるまで進める。
  const passing = (z) => (closing && tia ? `if(beyond && max(abs(${z}.x),abs(${z}.y))<1e9){
        if(leaving.x==0.0){leaving=vec4f(f32(n+3u),${z},dot(${z},${z}));}
        beyond=false;
      }` : '')
  const full = closing ? `${closing.limit}u` : 'limit'
  const repeated = !closing ? '' : trap ? `{
          var k=${closing.start + 1}u+(limit-${closing.start}u)%${closing.end - closing.start}u;
          for(var next=limit+1u;next<=${full};next++){
            ${tia ? 'fromC=rounds[k].zw;' : ''}
            visit(rounds[k].xy,parameter,next);
            k=select(k+1u,${closing.start + 1}u,k==${closing.end}u);
          }
          hit=${tia ? 'select(vec4f(2.0,0.0,0.0,0.0),leaving,leaving.x>0.0)' : 'vec4f(2.0,0.0,0.0,0.0)'};
        }` : `hit=vec4f(2.0,${closing.end - closing.start + 1}.0,0.0,0.0);`
  const functions = `
${lean ? `fn advance(z:vec2f,c:vec2f)->vec2f{return pairAdvanceWide(vec4f(z.x,0.0,z.y,0.0),vec4f(c.x,0.0,c.y,0.0),0.0).xz;}` : deltaShader(program, 0, false, false, 0, true, '', valued ? referenceValues(program) : null)}
${rich && (lean || !program.ops.some(({ kind }) => isRichKind(kind))) ? richFunctions : ''}
${converge && !lean ? deltaShader(converge.residual, 0, false, false, 0, true, 'Residual') : ''}
${settles && valued ? deltaShader(program, 0, false, false, 0, true, 'Slope') : ''}
${direct ?? ''}
${distant ? distantShader('u32(table[u32(params[33])].w)') : ''}${atlas ? atlasShader('u32(table[u32(params[33])].w)') : ''}${creeps ? creepShader : ''}
@group(0) @binding(0) var<storage,read> orbit:array<vec4f>;
@group(0) @binding(4) var<storage,read> table:array<vec4f>;
${coded ? `// 24 bit に収まらない反復数を、sumCode と同じ符号で返す。
fn longCode(n:u32)->f32{return select(f32(${EXACT_COUNT})+floor(${COUNT_OCTAVE}.0*max(0.0,log2(f32(n))-23.0)+0.5),f32(n),n<${EXACT_COUNT}u);}
` : ''}${vast ? `// はしごで飛ばした反復数の合計。仮数と 2 の指数に分ける。n は端数だけを数える。
var<private> leapt:vec2f;
fn addCount(a:vec2f,b:vec2f)->vec2f{
  if(a.x==0.0){return b;}
  let top=max(a.y,b.y);
  let sum=a.x*power(i32(a.y-top))+b.x*power(i32(b.y-top));
  let shift=floor(log2(sum));
  return vec2f(sum*power(-i32(shift)),top+shift);
}
${gap ? `// 隙間を抜けた反復数の合計と、画素ごとの増減。
var<private> crossed:vec2f;
var<private> slip:i32;` : ''}
// 24 bit で正確に表せる合計は整数のまま、それより大きい合計は対数で返す。
fn sumCode(sum:vec2f)->f32{
  // 指数が 0 のままでも、隙間を何度も抜けた画素の合計は 24 bit を超えることがある。
  let size=sum.y+log2(sum.x);
  if(size<23.0){return floor(sum.x*power(i32(sum.y))+0.5);}
  return f32(${EXACT_COUNT})+floor(${COUNT_OCTAVE}.0*max(0.0,size-23.0)+0.5);
}
fn countCode(n:u32)->f32{
  ${gap ? `let own=i32(n)+slip;
  if(crossed.x>0.0){
    let sum=addCount(addCount(crossed,leapt),vec2f(f32(max(own,1)),0.0));
    if(finished(sum)){return ${ENDED}.0;}
    // 隙間の長さは対数で表し、画素ごとの増減は一反復ずつ区別する。
    if(leapt.x==0.0 && abs(own)<${COUNT_DETAIL}){
      return min(f32(${2 ** 24 - 8}),max(4.0,sumCode(crossed)+f32(own)));
    }
    return min(f32(${2 ** 24 - 8}),sumCode(sum));
  }` : 'let own=i32(n);'}
  if(leapt.x==0.0 && own<${EXACT_COUNT}){return f32(max(own,4));}
  let sum=addCount(leapt,vec2f(f32(max(own,1)),0.0));
  return select(min(f32(${2 ** 24 - 8}),sumCode(sum)),${ENDED}.0,finished(sum));
}
fn finished(count:vec2f)->bool{
  let limit=vec2f(${at(7)},${at(8)});
  return count.y>limit.y || (count.y==limit.y && count.x>=limit.x);
}` : ''}
var<private> uncertain:bool;
fn power(k:i32)->f32{return bitcast<f32>(u32(clamp(k,-127,127)+127)<<23u);}
${historyShader(program, slots)}
${fineFunctions}
${extendedHelpers}
${rich ? richExtended : tia ? wideExponential : ''}
${precise && !lean ? extendedDelta(program) : ''}
${direct && rim ? rimShader : ''}
${tia ? extendedAdvance(program) : ''}
${trap ? trapShader(trap, COLOR_PARAMETERS) : homing ? homePeriodShader(COLOR_PARAMETERS) : converging ? convergingShader(retests, converge ? converge.tolerance : null) : period ? periodShader(period, { held: !!held, settles, precise: absolute, slope: valued ? 'deltaSlope' : 'delta' }) : ''}${closing && trap ? `\nvar<private> rounds:array<vec4f,${closing.end + 1}>;${tia ? '\nvar<private> leaving:vec4f;' : ''}` : ''}
${cubic ? cubicShader : ''}
${series ? seriesShader(trap.mode) : ''}
${period || tia || direct || gap ? `fn lowDigits(m:u32)->vec2f{
  let pair=table[u32(params[17])+(m>>1u)];
  return select(pair.xy,pair.zw,(m&1u)==1u);
}` : ''}
// 1e20 を越える点。無限大も同じ扱いにするため、指数のビットで比べる。
fn beyondRange(z:vec2f)->bool{
  let bits=(bitcast<vec2u>(z)>>vec2u(23u))&vec2u(255u);
  return max(bits.x,bits.y)>193u;
}
fn overflowed(d:vec2f)->bool{
  let bits=bitcast<vec2u>(d)&vec2u(0x7f800000u);
  return bits.x==0x7f800000u || bits.y==0x7f800000u;
}
fn peakExponent(d:vec2f)->i32{
  return i32((bitcast<u32>(max(abs(d.x),abs(d.y)))>>23u)&255u)-127;
}
${turning ? turnShader(turn, !!direct) : ''}${prefix ? prefixShader(prefix) + (leap && trap ? leadShader(prefix, trap.mode) : '') : ''}
${quick && hasTable ? `// まとめて飛ばす価値のある長さの区間が、この大きさの差分に使えるかどうか。大きさは、実際の値を越えない指数で受け取る。
fn tabled(m:u32,size:f32)->bool{
  if(${WORTHY_LEVEL}.0>=params[16]){return false;}
  let base=u32(params[${levels + WORTHY_LEVEL}u])+${stride}u*(m/${worthy}u);
  return ${cubic ? 'max(table[base+2u].z,table[base+8u].z)' : 'table[base+2u].z'}>size+0.5;
}
` : ''}const failed=vec4f(-1.0);
const orbitEnded=vec4f(${ENDED}.0);
const unfinished=vec4f(-2.0);
// 反復を終えた標本の集計。
fn conclude(z:vec2f,d:vec2f,e:i32,apart:bool,escaped:bool,parameter:vec2f,m:u32,n:u32,limit:u32,bailout:f32)->vec4f{
  ${deferred ? `if(escaped){
    if(max(abs(z.x),abs(z.y))>=1e20){return vec4f(${counted('n+3u')},1e20,0.0,1e30);}
    let q=dot(z,z);
    ${far('z', (value) => `{return ${value};}`)}
    return vec4f(${counted('n+3u')},select(z,sign(d)*1e-30,(z==vec2f(0.0)) & vec2<bool>(!apart)),q);
  }` : ''}
  ${finish}
}
@group(0) @binding(3) var<storage,read> retry:array<u32>;
${loop ? `var<private> junction:u32;
${joins ? 'var<private> jointPoint:vec4f;' : ''}
var<private> ladderRung:i32;` : ''}
${loop || coil ? `// 差分が段の範囲に収まれば、一次式なら 1、三次式なら 2 を返す。
fn ladderFit(rung:i32,size:f32)->u32{
  let at=u32(${at(1)})+${stride}u*u32(rung);
  if(table[at+2u].z>size){return 1u;}
  ${cubic ? 'let range=table[at+8u];\n  if(range.z>size && range.w<size){return 2u;}' : ''}
  return 0u;
}` : ''}
${settling ? settlingShader(converge, passage ? `min(n,turns*${NEAR_RUN}u)` : 'n') : ''}
${passage ? passageShader : ''}
${basin ? basinShader : ''}
${captures ? `var<private> laps:u32;
// 画素自身の周期点が吸引的で、いまの点がその縮小域に入っていれば、反復を続けても脱出しない。
// 一周期の写像の係数だけを使い、差分から近くの周期点を求めて、そこまでの円板で写像が縮むことを確かめる。
fn captured(x:vec2f,e:i32,dc:vec2f,ec:i32)->bool{
  let at=u32(${at(1)});
  let scales=table[at+2u];let range=table[at+8u];
  let unit=i32(scales.w);
  if(e>100 || e+unit< -6 || !(range.z>f32(-e)-20.0)){return false;}
  let q=table[at+3u];let u=table[at+4u];let v=table[at+5u];let t=table[at+6u];let g=table[at+7u];let w=table[at+8u];
  let own=vec4f(${at(11)},${at(12)},${at(13)},${at(14)})*power(i32(${at(15)}));
  let size=power(i32(scales.x));
  let bend=power(-e-unit);
  let line=own+size*(vec4f(t.z,t.w,g.z,g.w)*dc.x+vec4f(g.x,g.y,w.x,w.y)*dc.y);
  let push=table[at+1u];
  let base=vec2f(dot(push.xy,dc),dot(push.zw,dc))*power(i32(scales.y)-ec+e);
  let limit=exp2(min(range.z+f32(e),60.0));
  var p=x;
  var j=vec4f(0.0);
  var near=1e30;
  for(var k=0u;k<12u;k++){
    let D=p*bend;
    if(max(abs(p.x),abs(p.y))>limit){return false;}
    let bent=D.x*(q.xy+D.x*u.zw+D.y*v.xy)+D.y*(q.zw+D.y*v.zw);
    let rest=D.y*(u.xy+D.y*t.xy);
    let miss=vec2f(dot(line.xy,p),dot(line.zw,p))+base+size*(p.x*bent+p.y*rest);
    let left=2.0*D.x*q.xy+D.y*q.zw+3.0*D.x*D.x*u.zw+2.0*D.x*D.y*v.xy+D.y*D.y*v.zw;
    let right=D.x*q.zw+2.0*D.y*u.xy+D.x*D.x*v.xy+2.0*D.x*D.y*v.zw+3.0*D.y*D.y*t.xy;
    j=line+size*vec4f(left.x,right.x,left.y,right.y);
    let det=j.x*j.w-j.y*j.z;
    if(det==0.0){return false;}
    let jump=vec2f(j.w*miss.x-j.y*miss.y,j.x*miss.y-j.z*miss.x)/det;
    p-=jump;
    // 微分は最後の一歩の前の点で求めているので、収束した後にもう一度だけ求め直す。
    let settled=near<=1e-4*max(abs(p.x),abs(p.y));
    near=max(abs(jump.x),abs(jump.y));
    if(settled){break;}
  }
  let away=length(x-p);
  if(!(near<=1e-3*away || near<=1e-5*max(abs(p.x),abs(p.y)))){return false;}
  // (1+J) の作用素ノルムの二乗から 1 を引いた値。負なら、周期点のそばの差はどの向きにも縮む。
  let a=2.0*j.x+j.x*j.x+j.z*j.z;
  let c=2.0*j.w+j.y*j.y+j.w*j.w;
  let b=j.y+j.z+j.x*j.y+j.z*j.w;
  let grow=0.5*(a+c+length(vec2f(a-c,2.0*b)));
  // z について正則な写像では、微分は複素数の積になる。二つの周期点が並ぶとき、比 (z-p1)/(z-p2) の大きさは一周期ごとに
  // 同じ割合で縮み、軌道はその等高線の内側から出ない。回りながらゆっくり近づく点も、円板よりずっと広い範囲で決められる。
  let mu=j.xz;let q1=q.xy;
  // 係数と周期点の位置の丸めと、最後の一歩の分だけ微分が動く量。
  let slack=2e-6*(length(mu)+2.0*size*length(q1)*length(p)*bend)+40.0*size*length(q1)*bend*near;
  if(grow< -slack && length(vec2f(j.x-j.w,j.y+j.z))<=0.01*length(mu) && length(u.xy+q1)+length(q.zw-2.0*vec2f(-q1.y,q1.x))<=0.01*length(q1)){
    let pull=size*bend*q1;
    let apartBy=vec2f(mu.x*pull.x+mu.y*pull.y,mu.y*pull.x-mu.x*pull.y)/dot(pull,pull);
    let gapBy=length(apartBy);
    var ratio=away/length(x-p+apartBy);
    // 三次の項による等高線のゆがみを、点がたどる範囲の広さに応じて差し引く。
    let skew=4.0*length(u.zw)/length(q1)*bend;
    if(ratio<0.98){
      ratio*=exp(min(skew*gapBy*(1.0+ratio/(1.0-ratio)),10.0));
      if(ratio<0.98 && length(p)+gapBy*ratio/(1.0-ratio)<0.5*limit){return true;}
    }
  }
  // 円板の中で微分が変わる幅。
  let R=away*bend;let P=length(p)*bend;
  let turn=size*(2.0*(length(q.xy)+length(q.zw)+length(u.xy))*R
    +3.0*(length(u.zw)+length(v.xy)+length(v.zw)+length(t.xy))*(2.0*P+R)*R);
  return grow< -slack && turn< -0.25*grow && max(away+length(p),length(x))<limit;
}` : ''}
${gap ? `var<private> crossedD:vec2f;
var<private> crossedE:i32;
var<private> crossedN:u32;
fn gapTimes(a:vec2f,b:vec2f)->vec2f{return vec2f(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
fn gapOver(a:vec2f,b:vec2f)->vec2f{return vec2f(a.x*b.x+a.y*b.y,a.y*b.x-a.x*b.y)/dot(b,b);}
// 周期点の間を抜けるまでの反復をまとめて進める。入口から離れすぎていれば 0、抜ければ 1、上限に届けば 2 を返す。
fn passGap(at:u32,d:vec2f,e:i32,dc:vec2f,ec:i32,n:u32,limit:u32)->u32{
  let enter=table[at];let leave=table[at+1u];let size=table[at+2u];
  // 入口のずれを、周期点からの距離の比の対数にしてから、進み具合に直す。
  var y=gapOver(d,enter.xy);
  var ky=-e-i32(enter.z);
  let empty=all(d==vec2f(0.0));
  if(!empty && peakExponent(y)+ky>=-1){return 0u;}
  if(!empty && ky>-30){
    let r=y*power(ky);
    let t=gapOver(r,r+vec2f(2.0,0.0));
    let q=gapTimes(t,t);
    y=2.0*(t+gapTimes(t,gapTimes(q,vec2f(1.0/3.0,0.0)+gapTimes(q,vec2f(0.2,0.0)+gapTimes(q,vec2f(1.0/7.0,0.0)+q/9.0)))));
    ky=0;
  }
  if(ky==0 && length(y)>size.w){return 0u;}
  let first=table[at+3u].xy;
  var ahead=gapTimes(first,y);
  if(ky==0){
    ahead=vec2f(0.0);
    for(var k=0u;k<5u;k++){
      let pair=table[at+7u-k];
      ahead=gapTimes(y,pair.xy+gapTimes(y,pair.zw+ahead));
    }
  }
  // 折り目をまたぐ画素は、隙間の途中から別の式に従う。別の参照に任せる。
  // 参照から一度離れて戻った画素は、もう始点からの差の桁を持たないので調べない。
  let guard=u32(table[at+13u].y);
  for(var k=0u;!strayed && k<u32(table[at+13u].z);k++){
    let row=table[guard+2u*k];let scale=table[guard+2u*k+1u].xy;
    let side=dot(row.yz,dc)*power(clamp(i32(scale.x)-ec,-120,120));
    let across=select(row.w*ahead.y*power(clamp(ky+i32(scale.y),-120,120)),0.0,empty);
    if(!(row.x+side+across>=1e-5*(abs(row.x)+abs(side)+abs(across)))){return 3u;}
  }
  // 時間の虚部が大きい所では、抜けて戻るたびに同じ量だけずれる。外へ向かってずれた画素は、周期点の周りに捕まる。
  let phase=table[at+13u].x+select(ahead.y,0.0,ky!=0);
  if(abs(phase)>${CAPTURED}.0 && phase*drift>0.0 && abs(drift)>${CAPTURED / 2}.0 && abs(phase)>abs(drift)){return 2u;}
  drift=phase;
  // 同じ隙間の入口の差が前と同じなら、同じ道をたどり続ける。
  let state=vec4f(d,f32(e),f32(at));
  if(all(state==entered)){return 2u;}
  entries++;
  if((entries&(entries-1u))==0u){entered=state;}
  let g0=table[at+10u];let g1=table[at+11u];let g2=table[at+12u];
  let line=vec2f(dot(g0.xy,dc),dot(g0.zw,dc));
  let curve=g1.xy*(dc.x*dc.x)+g1.zw*(dc.x*dc.y)+g2.xy*(dc.y*dc.y);
  let still=all(dc==vec2f(0.0));
  let k0=select(ky,-1000000,empty);
  let k1=select(i32(g2.z)-ec,-1000000,still);
  let k2=select(i32(g2.w)-2*ec,-1000000,still);
  let top=max(k0,max(k1,k2));
  var late=ahead*power(k0-top)+line*power(k1-top)+curve*power(k2-top);
  var kl=top;
  var turns=0.0;
  if(top>-30){
    let whole=late*power(top);
    turns=floor(whole.x+0.5);
    late=vec2f(whole.x-turns,whole.y);
    kl=0;
    // 虚数方向の遅れが大きい画素は、周期点の間を抜けずにその周りを回り続ける。
    if(!(abs(whole.y)<0.5*size.z)){return 2u;}
    if(!(abs(turns)<16777216.0)){turns=clamp(turns,-1e30,1e30);late.x=0.0;}
  }
  let f=late/size.z;
  let s0=table[at+8u];let s1=table[at+9u];
  var out=gapTimes(s0.xy,f);
  if(kl==0){out=gapTimes(f,s0.xy+gapTimes(f,s0.zw+gapTimes(f,s1.xy+gapTimes(f,s1.zw))));}
  crossedD=gapTimes(out,leave.xy);
  crossedE=-(kl+i32(enter.w));
  let less=turns*size.x;
  ${vast ? `if(size.y>0.0 && abs(less)<${COUNT_DETAIL}.0){slip+=i32(size.y)-i32(less);}
  else if(abs(less)<${COUNT_DETAIL}.0){crossed=addCount(crossed,leave.zw);slip-=i32(less);}
  else{
    let rest=leave.z-less*power(-i32(min(leave.w,1e6)));
    if(rest>0.0){crossed=addCount(crossed,addCount(vec2f(1e-30,leave.w-60.0),vec2f(rest,leave.w)));}
  }
  crossedN=n;
  let sum=addCount(addCount(crossed,leapt),vec2f(f32(max(i32(n)+slip,1)),0.0));
  if(finished(sum)){return 2u;}` : `let count=f32(n)+leave.z*power(i32(min(leave.w,100.0)))-less;
  if(!(count<f32(limit))){return 2u;}
  crossedN=u32(max(i32(n)+i32(leave.z*power(i32(leave.w)))-i32(less),i32(n)));`}
  return 1u;
}
var<private> gapPoint:vec4f;
var<private> gapNear:f32;
var<private> strayed:bool;
var<private> drift:f32;
var<private> entered:vec4f;
var<private> entries:u32;` : ''}
${loose ? 'var<private> loose:u32;' : ''}
${guarded || repeats ? 'var<private> turns:u32;\nvar<private> resting:vec4f;' : ''}${repeats ? '\nvar<private> restedAt:u32;' : ''}
@group(0) @binding(7) var<storage,read_write> pool:array<atomic<u32>,4>;
${resumes ? `// 途中の画素の状態。前の投入が残した側を先頭のレーンから順に引き継ぎ、残すときはもう一方の側へ詰めて置く。
// GPU が同時に動かせるレーンには限りがあるので、少数の画素が多くのレーンに散らばると、順番待ちが増える。
@group(0) @binding(8) var<storage,read_write> parked:array<array<vec4u,${PARKED_ROWS}>>;` : ''}
`
  if (nodes) return functions + tileShader({ hasTable, cubic, lean, precise, direct, locked, late, stride, levels })
  return `${functions}${tiled ? '@group(0) @binding(9) var<storage,read> tiles:array<vec4f>;' : ''}${tiledPixel}
// 終わったレーンで待っている画素をすぐに始め、反復数の違う画素が並んでも計算の空きを作らない。
// 描画側は、画素の始め（pixelStart）、標本の追加（pixelAdd）、画素の終わり（pixelEnd）だけを用意する。
// packed でない描画は標本ごとに結果を分けるので、画素の代わりに標本を一つずつ引き受ける。
// レーンが次に待つ処理ごとの人数。0 は次の画素の開始、1 は参照から離れた後の反復、2 は参照に沿う反復、3 は脱出後の集計、周期の確認、または表のない場所の式の計算。
var<workgroup> crowd:array<atomic<u32>,4>;
@compute @workgroup_size(${CREW})
fn main(@builtin(global_invocation_id) lane:vec3u${resumes ? ',@builtin(local_invocation_index) seat:u32,@builtin(workgroup_id) crew:vec3u,@builtin(num_workgroups) crews:vec3u' : ''}){
  let width=u32(params[2]);
  let size=u32(params[0]);
  let listed=params[31]>0.0;
  let count=u32(params[1])*u32(params[1]);
  let ordered=listed${packed ? '' : ' || count>1u'};
  let total=select(64u*((width+7u)/8u)*((size/width+7u)/8u),size,ordered);
  var thread=0u;
  var index=0u;
  var subIndex=0u;
  var hit=vec4f(0.0);
  var running=false;
  var held=false;
  var c:vec2f;
  var dc:vec2f;
  var ec:i32;
  var homeLimit:i32;
  var homeNear:f32;
  var homeFar:f32;
  var still:bool;
  var bailout:f32;
  var limit:u32;
  var last:u32;
  var parameter:vec2f;
  var d:vec2f;
  var e:i32;
  var m:u32;
  var n:u32;
  var z:vec2f;
  var apart:bool;
${creeps ? '  var stride:u32;\n  var strideFrom:u32;\n  var stuck:u32;' : ''}
${deferred ? 'var escaped:bool;' : ''}
${trap || period ? '' : 'var saved:vec3f;\n  var visits:u32;'}
${prefix ? 'var place:vec2f;\n  var known:u32;' : ''}
  ${locked || absolute ? '' : `let start=vec4f(orbit[${home}].xy,${direct ? `lowDigits(${home}u)` : 'vec2f(0.0)'});`}
  ${resumes ? `let budget=u32(params[${TURN_BUDGET}]);
  var spent=0u;
  // 引き継ぐ画素が少ないときは、同時に動く組へ均等に分ける。
  let rank=crew.x+seat*crews.x;
  let side=atomicLoad(&pool[3]);
  let origin=side*${POOL_LANES}u;
  // 残りが少なければ、組の中でそろえるより、それぞれを早く終える方がよい。
  let patience=select(${PATIENCE}u,${LATE_PATIENCE}u,crews.x*${CREW}u<=${LATE_LANES}u || crews.x==${SPREAD}u);
  var waking=rank<atomicLoad(&pool[1u+side]);
  if(waking){
    // 前の投入で途中だった画素から始める。座標だけで決まる値は、画素の開始と同じ手順で求め直す。
    let kept=parked[origin+rank][0];
    thread=kept.x-1u;
    index=thread;
    if(listed){index=retry[thread];}
    subIndex=kept.y;
    held=true;
    pixelRestore(parked[origin+rank][1]);
  }` : ''}
  ${gathers ? 'var formula=false;\n  var waiting=false;' : ''}
  var voted=0u;
  var waited=0u;
  atomicAdd(&crowd[0],1u);
  loop{
    // 同時に動くレーンは、違う処理が混ざるとすべての処理の時間を待つ。多数が待つ処理を選び、同じ処理だけをまとめて続ける。
    // 次の画素の開始は軽く数える。始める画素がそろうまで待つほど、始めた後も同じ処理を一緒に進めやすい。
    ${resumes ? `spent++;
    if(spent>budget && running){
      let flags=u32(apart)${gap ? '|(u32(strayed)<<1u)' : ''}${settling ? '|(u32(remark)<<2u)|(u32(trialLast)<<3u)' : ''}${direct ? '|(u32(pairWide)<<4u)' : ''};
      let at=${POOL_LANES}u-origin+atomicAdd(&pool[2u-side],1u);
      parked[at][0]=vec4u(thread+1u,subIndex,flags,turns);
      parked[at][1]=pixelKeep();
      parked[at][2]=bitcast<vec4u>(vec4f(d,z));
      parked[at][3]=vec4u(bitcast<u32>(e),m,n,visits);
      parked[at][4]=bitcast<vec4u>(resting);
      parked[at][5]=bitcast<vec4u>(vec4f(saved,${gap ? 'drift' : '0.0'}));
      ${direct || vast ? `parked[at][6]=bitcast<vec4u>(vec4f(${direct ? 'zLow' : 'vec2f(0.0)'},${vast ? 'leapt' : 'vec2f(0.0)'}));` : ''}
      ${loop || loose || gap ? `parked[at][7]=vec4u(${loop ? 'bitcast<u32>(ladderRung)' : '0u'},${captures ? 'laps' : '0u'},${loose ? 'loose' : '0u'},${gap ? 'entries' : '0u'});` : ''}
      ${gap ? 'parked[at][8]=bitcast<vec4u>(entered);' : ''}
      ${gap && vast ? 'parked[at][9]=vec4u(bitcast<vec2u>(crossed),bitcast<u32>(slip),0u);' : ''}
      ${settling ? `parked[at][10]=vec4u(bitcast<vec2u>(markZ),markN,closestAt);
      parked[at][11]=vec4u(bitcast<u32>(closest),trial,trialAt,trialProbe|(trialRound<<8u));
      // 周期を確かめている途中なら、その計算も引き継ぐ。
      if(trial!=0u){
        parked[at][12]=bitcast<vec4u>(trialFrom);
        parked[at][13]=bitcast<vec4u>(trialZ);
        parked[at][14]=bitcast<vec4u>(trialNow);
        parked[at][15]=bitcast<vec4u>(vec4f(trialMiss[0],trialMiss[1]));
        parked[at][16]=bitcast<vec4u>(vec4f(trialMiss[2],trialMiss[3]));
        parked[at][17]=bitcast<vec4u>(vec4f(trialMiss[4],firstMiss));
        parked[at][18]=bitcast<vec4u>(firstSlope);
        ${converge ? 'parked[at][19].x=bitcast<u32>(trialRest);' : ''}
      }` : ''}
      atomicSub(&crowd[voted],1u);
      break;
    }` : ''}
    var phase=0u;
    if(running){phase=select(select(2u,1u,apart),3u,${deferred ? 'escaped' : 'false'});}
    ${gathers ? 'if(running && apart && formula){phase=3u;}' : ''}
    ${stalls ? 'if(doubt!=0u){phase=3u;}' : ''}
    ${settling ? 'if(running && trial!=0u){phase=3u;}' : ''}
    if(phase!=voted){
      atomicSub(&crowd[voted],1u);
      atomicAdd(&crowd[phase],1u);
      voted=phase;
    }
    let votes=vec4u(atomicLoad(&crowd[0]),atomicLoad(&crowd[1]),atomicLoad(&crowd[2]),atomicLoad(&crowd[3]))*vec4u(1u,2u,2u,${stalls || settling ? 8 : gathers ? 1 : 2}u);
    if(votes[phase]<max(max(votes.x,votes.y),max(votes.z,votes.w)) && waited<${resumes ? 'patience' : eager ? `select(${PATIENCE}u,1u,phase==2u)` : `${PATIENCE}u`}){
      waited++;
      continue;
    }
    waited=0u;
    ${stalls ? `if(doubt!=0u){
      let found=resolveDoubt(${settles ? 'parameter,limit' : ''});
      if(found!=0u){
        hit=vec4f(2.0,f32(found),0.0,0.0);
        running=false;
      }
      continue;
    }` : ''}
    ${settling ? `if(running && trial!=0u){
      let found=advanceTrial(bailout);
      if(found!=0u){trial=0u;}
      if(found==1u){hit=orbitEnded;running=false;}
      continue;
    }` : ''}
    if(!running){
      if(held${resumes ? ' && !waking' : ''}){
        if(hit.x==orbitEnded.x){
          ${closing ? `if(${deferred ? 'escaped' : 'false'}){hit=conclude(z,d,e,apart,true,parameter,m,n,limit,bailout);}else ${repeated.startsWith('{') ? repeated : `{${repeated}}`}` : `hit=conclude(z,d,e,apart,${deferred ? 'escaped' : 'false'},parameter,m,n,limit,bailout);`}
          ${retests ? 'if(doubt!=0u){continue;}' : ''}
        }
        held=pixelAdd(thread,subIndex,hit);
        subIndex++;
        if(held${packed ? ' && subIndex==count' : ''}){
          pixelEnd(thread,count);
          held=false;
        }
      }
      if(!held){
        ${resumes ? `if(spent>budget){
          atomicSub(&crowd[voted],1u);
          break;
        }` : ''}
        let next=atomicAdd(&pool[0],1u);
        if(next>=total){
          ${resumes ? '// 後から画素を継ぎ足せるように、始められなかった分の番号を戻す。\n          atomicSub(&pool[0],1u);' : ''}
          atomicSub(&crowd[0],1u);
          break;
        }
        thread=next;
        if(!ordered){thread=tiledPixel(next,width);}
        if(thread>=size){continue;}
${packed ? `        index=thread;
        if(listed){index=retry[thread];}
        subIndex=0u;` : `        index=thread;
        if(listed){index=retry[thread];}
        subIndex=index%count;
        index/=count;`}
        held=true;
        pixelStart();
      }
      running=true;
  let samples=u32(params[1]);
  let width=u32(params[2]);
  let sub=vec2f(f32(subIndex%samples),f32(subIndex/samples));
  let xy=vec2f(f32(index%width),f32(index/width)+params[3]);
  let offset=select(vec2f(0),(sub+0.5)/f32(samples)-params[28],params[29]>0.0);
  let pixelDelta=(xy-vec2f(params[4],params[5])+offset)*vec2f(params[6],params[7]);
  dc=pixelDelta*vec2f(params[24],params[25]);
  still=all(dc==vec2f(0.0));
  ec=i32(params[8]);
  homeLimit=i32(params[${HOME_LIMIT}]);
  homeNear=params[${HOME_REACH}];
  homeFar=params[${HOME_REACH + 1}]*params[${HOME_REACH + 1}];
  c=vec2f(params[9],params[10]);
  bailout=params[11];
  limit=u32(params[12]);
  last=u32(params[13]);
  ${loop ? `junction=u32(${at(0)});ladderRung=0;${captures ? 'laps=0u;' : ''}${joins ? 'jointPoint=vec4f(orbit[junction].xy,lowDigits(junction));' : ''}` : ''}
  ${gap ? `drift=0.0;entered=vec4f(-1e30);entries=0u;strayed=false;
  {let gate=table[u32(${at(10)})];
  gapPoint=vec4f(orbit[u32(${at(9)})].xy,lowDigits(u32(${at(9)})));
  gapNear=min(${GAP_REACH},0.6*table[u32(${at(10)})+2u].w)*length(gate.xy)*power(i32(gate.z));}` : ''}
  ${vast ? `leapt=vec2f(0.0);${gap ? 'crossed=vec2f(0.0);slip=0;' : ''}` : ''}
  ${loose ? 'loose=0u;' : ''}
  ${passage ? `readPassage(u32(params[${PASSAGE}]));` : ''}
  ${basin ? `findBasin(u32(params[${BASIN}]),dc,ec);
  if(capturedByRate){hit=orbitEnded;running=false;continue;}` : ''}
  ${settling ? 'trial=0u;remark=false;markZ=vec2f(1e10);markN=0u;closest=1e30;closestAt=0u;' : ''}
  ${guarded || repeats ? 'turns=0u;resting=vec4f(-1e30);' : ''}
  d=pixelDelta*vec2f(params[14],params[15]);
  // 差分は d*2^-e。毎回 [1,2) に揃え、参照へ戻った後の縮小にも追従する。
  e=ec;
  let first=orbit[0].xy+d*power(-e);
  if(dot(first,first)>=bailout*0.99999){hit=failed;running=false;continue;}
  m=${home}u;
  n=${home}u;
  // 参照から離れた後は、差分の桁を保つ利点がない。絶対座標で進め、始点に近づいたときだけ差分へ戻す。
  parameter=c+dc*power(-ec);
  ${gathers ? 'formula=false;waiting=false;' : ''}
  ${creeps ? 'stride=0u;creepKnown=0u;stuck=0u;' : ''}
  ${held ? 'holdParameter(c,parameter,dc,power(min(ec,100)),select(power(-ec),0.0,ec>126));' : ''}
  ${direct ? `pairGuard=bitcast<u32>(params[22]);
  parameterPair=widened(c,vec2f(params[18],params[19])+dc*power(-ec));
  parameterHeld=false;
  pairWide=false;` : ''}
  ${converge ? `if(params[21]>0.0){
    // 画面が広く初回の式を一次式とみなせない場合は、組の精度で求めた点と参照の差を取る。
    let begin=pairSeed(widened(orbit[0].xy,lowDigits(0u)+d*power(-e)),parameterPair,0.0);
    let home=widened(orbit[1].xy,lowDigits(1u));
    d=vec2f(pSub(begin.xy,home.xy).x,pSub(begin.zw,home.zw).x);
    e=0;
  }else{
d=vec2f(params[${seedBase}],params[${seedBase + 2}])*d.x+vec2f(params[${seedBase + 1}],params[${seedBase + 3}])*d.y
    +vec2f(params[${seedBase + 4}],params[${seedBase + 6}])*dc.x+vec2f(params[${seedBase + 5}],params[${seedBase + 7}])*dc.y;
  }` : ''}
  ${prefix ? `let ahead=table[u32(params[27])];
  place=(xy-vec2f(params[4],params[5])+offset)/ahead.xy;
  known=u32(ahead.z);${tiled ? tiledStart : leap ? `
  let begin=prefixDelta(u32(ahead.w),place);
  d=begin.xy;
  e=i32(begin.z);
  m=known;
  n=known;
  ${program.history ? `// 飛ばした反復のうち、この後で読む点だけを履歴に残す。点の番号は指数の次に並ぶ。
  for(var k=0u;k<u32(ahead.w);k++){
    let past=prefixDelta(k,place);
    keepDelta(past.xy,past.z,u32(table[u32(params[27])+(k+1u)*${prefixStride(prefix)}u].${'xyzw'[(2 * prefixPowers(prefix).length + 1) & 3]}));
  }` : ''}` : ''}` : ''}
  apart=false;
  z=vec2f(0.0);
  uncertain=false;
  ${deferred ? 'escaped=false;' : ''}
  ${trap || period ? '' : 'saved=vec3f(-1e30);visits=0u;'}
  ${trap ? `trapStart();${leap && prefix ? 'trapLead(place,u32(ahead.w));' : ''}${closing && tia ? 'leaving=vec4f(0.0);' : ''}` : period ? `periodStart(${leap ? 'orbit[m].xy+d*power(-e)' : 'first'},n);` : ''}
  ${converging && leap && prefix ? `if(ahead.w>0.0){
    // 飛ばした反復で付けた印の点を求める。
    let past=prefixDelta(0u,place);
    let row=table[u32(params[27])+${prefixStride(prefix)}u];
    var at=nextMark;
    while(2u*at<=n){at*=2u;}
    resumeMark(vec4f(orbit[at].xy,lowDigits(at)+past.xy*power(-i32(past.z))),at,row.z,u32(row.w),u32(row.y),${LEAD_TOLERANCE.toExponential()}*power(1-i32(past.z)));
  }` : ''}
  ${converge && (trap || period) ? `// 初回の式を通した点も、軌道の最初の点として数える。
  {let point=orbit[m].xy+d*power(-e);${trap ? leap && prefix ? '' : 'visit(point,parameter,n);' : leap && prefix && converging ? '' : 'let begun=follow(point,orbit[m].xy,lowDigits(m)+d*power(-e),false,parameter,n,limit);'}}` : ''}
  ${absolute ? 'apart=true;\n  z=separate(m,d,e);\n  // 次の多数決から、離れた後の反復として進める。続けて参照に沿う反復へ入ると、反復番号だけが先に進む。\n  continue;' : ''}
  ${resumes ? `if(waking){
    waking=false;
    let at=origin+rank;
    let flags=parked[at][0].z;
    turns=parked[at][0].w;
    apart=(flags&1u)!=0u;
    {let v=bitcast<vec4f>(parked[at][2]);d=v.xy;z=v.zw;}
    {let v=parked[at][3];e=bitcast<i32>(v.x);m=v.y;n=v.z;visits=v.w;}
    resting=bitcast<vec4f>(parked[at][4]);
    {let v=bitcast<vec4f>(parked[at][5]);saved=v.xyz;${gap ? 'drift=v.w;' : ''}}
    ${direct || vast ? `{let v=bitcast<vec4f>(parked[at][6]);${direct ? 'zLow=v.xy;' : ''}${vast ? 'leapt=v.zw;' : ''}}` : ''}
    ${loop || loose || gap ? `{let v=parked[at][7];${loop ? 'ladderRung=bitcast<i32>(v.x);' : ''}${captures ? 'laps=v.y;' : ''}${loose ? 'loose=v.z;' : ''}${gap ? 'entries=v.w;' : ''}}` : ''}
    ${gap ? `strayed=(flags&2u)!=0u;entered=bitcast<vec4f>(parked[at][8]);` : ''}
    ${gap && vast ? '{let v=parked[at][9];crossed=bitcast<vec2f>(v.xy);slip=bitcast<i32>(v.z);}' : ''}
    ${direct ? `pairWide=(flags&16u)!=0u;
    if(apart){holdPair();}` : ''}
    ${settling ? `remark=(flags&4u)!=0u;
    {let v=parked[at][10];markZ=bitcast<vec2f>(v.xy);markN=v.z;closestAt=v.w;}
    {let v=parked[at][11];closest=bitcast<f32>(v.x);trial=v.y;trialAt=v.z;trialProbe=v.w&255u;trialRound=v.w>>8u;}
    if(trial!=0u){
      trialLast=(flags&8u)!=0u;
      trialFrom=bitcast<vec4f>(parked[at][12]);
      trialZ=bitcast<vec4f>(parked[at][13]);
      trialNow=bitcast<vec4f>(parked[at][14]);
      {let v=bitcast<vec4f>(parked[at][15]);trialMiss[0]=v.xy;trialMiss[1]=v.zw;}
      {let v=bitcast<vec4f>(parked[at][16]);trialMiss[2]=v.xy;trialMiss[3]=v.zw;}
      {let v=bitcast<vec4f>(parked[at][17]);trialMiss[4]=v.xy;firstMiss=v.zw;}
      firstSlope=bitcast<vec4f>(parked[at][18]);
      ${converge ? 'trialRest=bitcast<f32>(parked[at][19].x);' : ''}
    }` : ''}
    continue;
  }` : ''}${tiled ? `
  if(begun.w==${TILE_APART}u){
    apart=true;
    z=d;
    // 次の多数決から、離れた後の反復として進める。
    continue;
  }` : ''}
    }
    ${deferred ? `if(escaped){
      if(trapFollow(parameter,n,${full})){hit=orbitEnded;running=false;}
      continue;
    }` : ''}
    // 参照から離れた後の反復。大半は特別な扱いが要らないので、条件を一つにまとめて続け、例外だけを後の処理で調べる。
    // 収束式は、残差を毎回調べる。
    ${guarded ? `turns++;
    if(turns>${handoff && !loose ? `u32(params[${TURN_LIMIT}])${shorter > 1 ? `*${shorter}u` : ''}` : `${(loose ? LOOSE_STEP_LIMIT : stepLimit(program, gap)) / run}u`}){hit=${loose ? 'failed' : handoff ? 'unfinished' : 'orbitEnded'};running=false;continue;}
    // 参照から離れたまま、または周期点のそばで内側の周期に落ち着いた画素も、同じ点を繰り返すので脱出しない。
    ${gathers ? 'if(!waiting)' : ''}{let state=select(vec4f(d,f32(e),f32(m)),vec4f(z,${direct ? 'zLow' : '0.0,0.0'}),apart);
    if(all(state==resting)){hit=orbitEnded;running=false;continue;}
    if((turns&(turns-1u))==0u){resting=state;${settling ? `remark=${passage ? `turns>=${WATCH_AFTER / run}u` : 'true'};` : ''}}}
    ` : ''}
    ${repeats ? `// 状態が印と完全に一致すれば、その後は同じ点を繰り返す。残りの周回をまとめて集計し、端数だけを続ける。
    turns++;
    ${gathers ? 'if(!waiting)' : ''}{let state=select(vec4f(d,f32(e),f32(m)),vec4f(z,${direct ? 'zLow' : '0.0,0.0'}),apart);
    if(all(state==resting)){
      let span=n-restedAt;
      let rounds=(limit-n)/span;
      trapRepeat(f32(rounds));
      n+=rounds*span;
      resting=vec4f(-1e30);
      turns=0x80000001u;
      if(n>=limit){hit=orbitEnded;running=false;continue;}
    }else if((turns&(turns-1u))==0u && n>=2u${watched ? ' && stride<=1u' : ''}){resting=state;restedAt=n;trapMark();}}
    ` : ''}${gathers ? 'waiting=false;' : ''}if(phase==1u${gathers ? ' || phase==3u' : ''}){
    ${settling ? `// 周期ごとに参照の先頭へ戻る画素もあるので、参照から離れている間に目印を付け、同じ所へ戻るまでの反復数を測る。
    revisit(z,n);
    if(remark){mark(vec4f(z.x,zLow.x,z.y,zLow.y),n);}` : ''}
    ${basin ? `// 手順が約 2 割増えるごとに、吸引域に入ったかどうかを調べる。周期が長ければ、域のそばへ来る点を順に調べる。
    if(basin!=0u && turns>=8u && (turns&((1u<<(firstLeadingBit(turns)-2u))-1u))==0u){seeking=basinPeriod;}` : ''}
    ${loose ? `if(loose>${LOOSE_LIMIT}u){hit=failed;running=false;continue;}` : ''}
    ${loose ? 'loose-=n;' : ''}
    for(var run=0u;run<${run}u;run++){${converge ? '\n      let point=z;' : ''}${converge && !program.bound && !atlas ? settled('pairResidual(vec4f(z.x,zLow.x,z.y,zLow.y),parameterPair,0.0).xz') : ''}
      ${atlas ? `let leaf=atlasLeaf(z);
      ${sealed ? '' : gathers ? `// 次の処理が今と違えば、多数決からやり直す。一反復も進まなかった回は、同じ点の繰り返しと数えない。
      let wants=leaf==0u${creeps ? ' || stride>1u' : ''};
      if(wants!=formula){
        formula=wants;
        waiting=run==0u;
        ${guarded || repeats ? 'if(waiting){turns--;}' : ''}
        break;
      }` : `// 式を計算する画素は、次の多数決までの先頭にそろえる。一画素ずつばらばらに計算すると、組の全体がそのたびに待つ。
      if((leaf==0u${creeps ? ' || stride>1u' : ''}) && run>0u){break;}`}
      var span=1u;` : ''}
      ${tia ? 'before=z;' : ''}
      ${program.history ? 'pairKeep(n,vec4f(z.x,zLow.x,z.y,zLow.y));' : ''}
      ${direct ? `let origin=vec4f(z.x,zLow.x,z.y,zLow.y);
      ${atlas ? `var moved:vec4f;
      ${converge ? 'var rest=vec2f(1e10);' : ''}
      if(leaf!=0u${creeps ? ' && stride<=1u' : ''}){
        // 覚えた多項式で進める。まとめて進む間は、脱出も収束もしないと確かめてある。
        let kind=table[leaf].w;
        moved=atlasStep(leaf,origin);
        ${shifted ? 'moved=vec4f(pAdd(moved.xy,parameterPair.xy),pAdd(moved.zw,parameterPair.zw));' : ''}
        span=u32(abs(kind));
        ${converge ? 'if(kind<0.0){rest=atlasLeft;}' : ''}
      }else{
        ${sealed ? 'hit=failed;running=false;break;' : `moved=${bounded ? 'pairAdvance' : 'pairAdvanceWide'}(origin,parameterPair,f32(n));
        ${converge ? `rest=${program.bound ? 'pairBound' : 'pairResidual(origin,parameterPair,0.0).xz'};` : ''}`}
      }
${!creeps ? '' : `
      // 表のない場所をゆっくり進む軌道は、進む幅も滑らかに変わる。通った点の幅から先の幅を予想して何反復かまとめて進み、
      // 着いた先で計算した幅が予想と違えば、まとめる前の点へ戻って短く進み直す。
      if(leaf==0u || stride>1u){
        let step=vec4f(pSub(moved.xy,origin.xy),pSub(moved.zw,origin.zw));
        // 根に着いても、残差が丸めのために許容値まで下がらない点は、この先も動かない。
        stuck=select(0u,stuck+1u,max(abs(step.x),abs(step.z))<=${2 ** -42}*max(abs(z.x),abs(z.y)));
        let off=abs((step.xz-creepGuess.xz)+(step.yw-creepGuess.yw));
        // 遠くの点では、座標の丸めだけでも幅が揺れる。
        let fine=max(off.x,off.y)<=max(${2 ** -14}*max(abs(step.x),abs(step.z))/f32(max(stride,1u)),${2 ** -36}*max(abs(z.x),abs(z.y)));
        if(stride>1u && !fine){
          n=strideFrom;
          stride=max(stride/4u,1u);
          ${tia && watched ? 'before=creepZ[0].xz;' : ''}
        }else{
          ${watched ? `// 予想が正しかったので、まとめて進んだ途中の点も順に集計する。
          if(stride>1u){
            var ahead=creepD[0];
            for(var k=1u;k<=stride;k++){
              let there=vec4f(pAdd(creepZ[0].xy,ahead.xy),pAdd(creepZ[0].zw,ahead.zw));
              ${tia ? 'fromC=there.xz-parameter;' : ''}
              ${trap ? 'visit(there.xz,parameter,strideFrom+k);' : follow('there.xz', 'there.xz', 'there.yw', 'false', 'strideFrom+k')}
              ${tia ? 'before=there.xz;' : ''}
              let next=creepNext(ahead);
              ahead=vec4f(pAdd(ahead.xy,next.xy),pAdd(ahead.zw,next.zw));
            }
            ${period ? 'if(!running){break;}' : ''}
          }` : ''}
          // 予想が外れても、通った点は残す。捨てると幅の変化が分からず、同じ外れ方を繰り返す。
          creepPush(origin,step);
          stride=select(1u,min(2u*stride,512u),fine && stride>0u);
          strideFrom=n;
        }
        if(leaf!=0u && fine){stride=0u;creepKnown=0u;}else{
          span=min(stride,limit-1u-min(n,limit-1u));
          stride=max(span,1u);
          span=creepAhead(stride);
          stride=span;
          moved=vec4f(pAdd(creepZ[0].xy,creepMoved.xy),pAdd(creepZ[0].zw,creepMoved.zw));
          ${converge ? 'if(span>1u || n!=strideFrom){rest=vec2f(1e10);}' : ''}
        }
      }else{stride=0u;creepKnown=0u;}`}
      ${converge ? settled('rest').replace(/let rest=rest;/, '') : ''}
      ${!creeps ? '' : `if(stuck>4u){
        ${watched ? `// 残りの反復は、同じ点の繰り返しとして集計する。
        for(var k=n+1u;k<=limit;k++){${trap ? 'visit(z,parameter,k);' : follow('z', 'z', 'zLow', 'false', 'k')}}
        ` : ''}if(running){hit=orbitEnded;running=false;}
        break;
      }`}
      if(span>1u && n+span>limit){hit=orbitEnded;running=false;break;}` : single ? 'let moved=pairAdvanceWide(origin,parameterPair,f32(n));' : bounded ? 'let moved=pairAdvance(origin,parameterPair,f32(n));' : `var moved:vec4f;
      if(!pairWide){
        moved=pairAdvance(origin,parameterPair,f32(n));
        // 途中の値が f32 の範囲を越えた画素は、その反復から指数を分けて進める。結果も範囲外なら脱出になる。
        pairWide=pairWide || pOverflowed(moved);
      }
      if(pairWide){moved=pairAdvanceWide(origin,parameterPair,f32(n));}`}
      ${program.bound && !atlas ? '// 残差は次の点と一緒に求まる。収束した画素では、次の点を捨てる。' + settled('pairBound') : ''}
      z=moved.xz;
      zLow=moved.yw;` : 'z=advance(z,parameter);'}
      n+=${atlas ? 'span' : '1u'};
      ${settling ? (passage ? 'if(markN>0u){revisit(z,n);}' : 'revisit(z,n);') : ''}
      ${tia ? `fromC=${closing && direct ? '(z-parameterPair.xz)+(zLow-parameterPair.yw)' : 'z-parameter'};` : ''}
      ${locked ? 'escapeAt=n;' : ''}
      let q=dot(z,z);
      ${locked || absolute ? '' : `let gap=z-start.xy${direct ? '+(zLow-start.zw)' : ''};`}
      ${gap ? `let entry=(z-gapPoint.xy)${direct ? '+(zLow-gapPoint.zw)' : ''};
      let arriving=max(abs(entry.x),abs(entry.y))<gapNear;` : ''}
      ${joins ? `let beside=(z-jointPoint.xy)+(zLow-jointPoint.zw);
      let joining=max(abs(beside.x),abs(beside.y))<${JOIN_REACH};` : ''}
      ${passage ? `let place=passPlace(z,zLow);
      let entering=all(abs(place)<passSize);` : ''}
      ${basin ? `let beneath=(z-basinPoint.xz)+(zLow-basinPoint.yw);
      let luring=seeking!=0u && max(abs(beneath.x),abs(beneath.y))<basinBox;` : ''}
      ${converge ? '' : `if((q<=${rim ? 'bailout-params[30]' : 'bailout'}) & (n<limit)${locked || absolute ? '' : ` & (max(abs(gap.x),abs(gap.y))>=homeNear)`}${gap ? ' & !arriving' : ''}${passage ? ' & !entering' : ''}${basin ? ' & !luring' : ''}${joins ? ' & !joining' : ''}${period ? ` & quiet(z,${direct ? 'zLow,false' : 'vec2f(0.0),true'},n,limit)` : ''}){
        ${trap ? visited('z') : ''}
        continue;
      }`}
      ${direct ? '' : 'if(overflowed(z)){hit=failed;running=false;break;}'}
      var beyond=!(q<=bailout);
      ${rimmed('pairBeyond(vec4f(z.x,zLow.x,z.y,zLow.y))')}${passing('z')}
      ${watched && trap ? '// まとめて進んだ点は、予想を確かめてから集計する。\n      if(span==1u){' : ''}
      ${trap ? `if(beyond){${converge ? '' : deferred ? 'escaped=true;tailZ=z;tailN=n;break;' : `trapEscape(z,parameter,n,${full});`}}else{${visited('z')}}` : ''}
      ${watched && trap ? '}' : ''}
      if(max(abs(z.x),abs(z.y))>=1e20){hit=vec4f(${counted('n+3u')},1e20,0.0,1e30);running=false;break;}
      ${converge ? '' : `${far('z')}
      if(beyond){hit=vec4f(${counted('n+3u')},z,q);running=false;break;}`}${watched && period ? 'if(span==1u){' : ''}${direct ? follow('z', 'z', 'zLow', 'false') : follow('z', 'z', 'vec2f(0.0)', 'true')}${watched && period ? '}' : ''}
      if(n>=limit){hit=orbitEnded;running=false;break;}
      ${gap ? `// 隙間の入口へ来た画素は、参照との差分へ戻して一度に抜けさせる。
      if(arriving){
        d=entry;
        strayed=true;
        apart=false;
        m=u32(${at(9)});
        e=0;
        break;
      }` : ''}
      ${basin ? `if(luring){
        seeking--;
        if(inBasin(z,zLow)){hit=orbitEnded;running=false;break;}
      }` : ''}
      ${passage ? `// ゆっくり進む区間の入口では、出口までの反復をまとめて進める。途中では脱出しないので、上限をまたいだ画素は内側と決まる。
      if(entering){
        if(n+passSpan>=limit){hit=orbitEnded;running=false;break;}
        let out=crossPassage(passTile(u32(params[${PASSAGE}]),place.y),vec4f(z.x,zLow.x,z.y,zLow.y),dc,ec);
        z=out.xz;
        zLow=out.yw;
        n+=passSpan;
        continue;
      }` : ''}
      ${joins ? `// 参照の周期点に近づいた画素が、もう捕まっているかどうかを調べる。決まらなければ、桁の多い絶対座標のまま進める。
      // 周期点からの差分は、周期をまとめて進められる代わりに丸めが積もるので、一反復ずつでは終わらない画素だけを移す。
      if(joining){
        laps++;
        if((laps&(laps-1u))==0u && peakExponent(beside)> -127 && captured(beside*power(-peakExponent(beside)),-peakExponent(beside),dc,ec)){hit=orbitEnded;running=false;break;}
        if(turns>${JOIN_AFTER / run}u){
          d=beside;
          apart=false;
          m=junction;
          e=0;
          break;
        }
      }` : ''}
      ${locked || absolute ? '' : `if(max(abs(gap.x),abs(gap.y))<${converge ? CONVERGING_RETURN : 'homeNear'}){
        d=gap;
        apart=false;${gap ? '\n        strayed=true;' : ''}
        m=${home}u;
        e=0;${homeward('d', '0')}${cycle('vec3f(d,0.0)', true)}
        break;
      }`}
      ${stalls ? 'if(doubt!=0u){break;}' : ''}
    }
    ${loose ? 'loose+=n;' : ''}
    continue;
    }
    for(var step=0u;step<${NEAR_RUN}u${stalls ? ' && doubt==0u' : ''};step++){
    var skipped=false;
    let shift=peakExponent(d);
    if(shift== -127){
      d=vec2f(0.0);
      e=ec;
    }else{
      // δc より極端に小さい差分は、δc の桁を失わない範囲で止める。
      let next=select(min(e-shift,ec+60),e-shift,still);
      d*=power(next-e);
      e=next;
    }${turning ? turnLoop : ''}${quick ? `
    // 特別な扱いが要らない反復は、指数を固定したまま、条件を一つにまとめて続ける。例外の反復は、進めずに後の処理へ渡す。
    if(${loop ? 'm!=junction && ' : ''}${hasTable ? `params[34]>0.0 && (m==0u || ((m-1u)&${worthy - 1}u)!=0u || !tabled(m-1u,f32(peakExponent(d)-e)))` : 'true'}){
      let lift=power(min(e,100));
      let real=select(power(-e),0.0,e>126);
      let drift=dc*power(e-ec);
      for(var stride=0u;stride<${NEAR_RUN}u;stride++){
        let here=orbit[m];
        let ahead=orbit[m+1u];
        let moved=delta(here.xy,c,d,drift,lift,real,m,f32(e));
        let offset=moved*real;
        let point=ahead.xy+offset;
        let away=point-start.xy;
        let size=peakExponent(moved);
        // 参照の先頭までの距離が差分より明らかに長ければ、先頭からの差分に置き換える必要はない。
        let distantHome=(i32(ahead.z)+e>=3+size) | (dot(away,away)>4.0*dot(offset,offset)+0x1p-40);
        if(!((here.w==0.0) & (dot(point,point)<=${rim ? 'bailout-params[30]' : 'bailout'}) & (n+1u<limit) & (m+1u<last) & (size-e<${late ? LATE_EXPONENT : FREE_EXPONENT}) & (abs(size)<30) & distantHome & !uncertain${loop ? ' & (m+1u!=junction)' : ''})){break;}
        d=moved;
        m++;
        n++;
        ${hasTable ? `// 表でまとめて飛ばせる点では、短いループを抜ける。
        if(((m-1u)&${worthy - 1}u)==0u && tabled(m-1u,f32(size-e))){break;}` : ''}
      }
      uncertain=false;
      let grown=peakExponent(d);
      if(grown> -127){
        let next=select(min(e-grown,ec+60),e-grown,still);
        d*=power(next-e);
        e=next;
      }
    }` : ''}${distant ? '\n    let series=seriesRow(m,d,e);' : ''}${settling && !converge ? `
    // 参照に沿ったまま周期を回り続け、まとめて進められない画素も、離れた画素と同じ方法で確かめる。
    // 目印と同時に resting も記録するので、少なくとも一反復は進めてから判定へ移る。
    if(ec<=${PAIRED_EXPONENT}){
      revisit(orbit[m].xy+d*power(-e),n);
      if(remark && m<last){let here=separate(m,d,e);mark(vec4f(here.x,zLow.x,here.y,zLow.y),n);}
    }` : ''}${converge ? `
    {
      let point=orbit[m].xy+d*power(-e);
      let pair=table[u32(params[23])+(m>>1u)];
      var residue=select(pair.xy,pair.zw,(m&1u)==1u);
      ${distant ? 'if(series!=0u){residue=table[series].zw+seriesDelta(series,1u,d*power(-e));}' : ''}${lean ? `${distant ? 'else ' : ''}if(!(orbit[m].w<0.0)){
        // 係数のない点では残差を求められない。参照を離れてから、画素自身の点で確かめる。
        residue=vec2f(1e10);
      }` : `${distant ? 'else' : ''}{
        residue+=deltaResidual(orbit[m].xy,c,d,dc*power(e-ec),power(min(e,100)),select(power(-e),0.0,e>126),m,0.0)*power(-e);
      }`}${settled('residue')}
      ${settling ? `revisit(point,n);
      if(remark && m<last){let here=separate(m,d,e);mark(vec4f(here.x,zLow.x,here.y,zLow.y),n);}` : ''}
      // 参照が先に収束した点では、続きを絶対座標で求める。
      if(m>=last){
        apart=true;
        z=${direct ? 'separate(m,d,e)' : 'point'};
        break;
      }
    }` : ''}${locked ? `
    if(m>=last)${rescue}` : ''}
    ${gap ? `
    if(orbit[m].w<=${-GAP_MARK}.0){
      let done=passGap(u32((-orbit[m].w-${GAP_MARK}.0)*0.5),d,e,dc,ec,n,limit);
      if(done==2u){hit=orbitEnded;running=false;break;}
      if(done==3u){hit=failed;running=false;break;}
      if(done==1u){
        d=crossedD;
        e=crossedE;
        n=crossedN;
        m++;
        continue;
      }
      apart=true;
      z=${direct ? 'separate(m,d,e)' : 'orbit[m].xy+d*power(-e)'};
      break;
    }` : ''}
    ${coil ? `
    // 周期軌道を回る部分は、全部の周回をまとめた写像で抜ける。途中で参照から離れる画素は、離れる直前の周回まで、2^k 周ずつ進める。
    // 回っている間の参照は周期点と全桁が同じなので、残りの周回を飛ばしても、離れた後の計算は変わらない。
    if(orbit[m].w<=${-GAP_MARK}.0){
      let rows=u32(${at(2)});
      // 脱出する参照の最後の一周は、周回の数が違う。
      let parting=orbit[m].w<${-GAP_MARK}.0;
      let whole=u32(select(${at(0)},${at(4)},parting));
      var left=whole;
      for(var k=0u;k<rows && left>0u;k++){
        let span=select(1u<<(rows-1u-k),left,k==0u);
        if(span>left){continue;}
        let high=peakExponent(d);
        let fit=ladderFit(i32(select(k,rows,parting && k==0u)),select(log2(max(abs(d.x),abs(d.y)))+0.5-f32(e),NEVER,high== -127));
        if(fit==0u){continue;}
        let at=u32(${at(1)})+${stride}u*select(k,rows,parting && k==0u);
        let a=table[at];let b=table[at+1u];let scales=table[at+2u];
        let ka=select(scales.x-f32(e),NEVER,high== -127);
        let kb=select(scales.y-f32(ec),NEVER,still);
        let top=max(ka,kb);
        var moved=vec2f(dot(a.xy,d),dot(a.zw,d));
        ${cubic ? 'if(fit==2u){moved=cubicMap(a,at+3u,d,dc,power(-e-i32(scales.w)));}' : ''}
        d=weigh(moved,ka,top)+weigh(vec2f(dot(b.xy,dc),dot(b.zw,dc)),kb,top);
        e=select(-i32(top),ec,top<=NEVER);
        // 一次式の係数で大きさが変わるので、次の段の前に仮数をそろえ直す。
        let grown=peakExponent(d);
        if(grown> -127){d*=power(-grown);e-=grown;}
        left-=span;
      }
      // まとめた写像の範囲に収まる間は脱出しない。上限をまたいだ画素は内側と決まる。
      let turned=(whole-left)*u32(${at(3)});
      ${trap ? `visitLaps(u32(${at(5)}),n,whole-left,u32(${at(3)}));` : ''}
      ${vast ? `leapt=addCount(leapt,vec2f(f32(max(turned,1u)),0.0));
      if(finished(addCount(leapt,vec2f(f32(max(n,1u)),0.0)))){hit=orbitEnded;running=false;break;}` : `if(n+turned>=limit){hit=orbitEnded;running=false;break;}
      n+=turned;`}
      m++;
      continue;
    }` : ''}
    ${loop ? `
    // 合流点では、周期を 2^k 回まとめた写像のうち、差分が範囲に収まる最も長いものを使う。前回の段から探す。
    if(m==junction){
      let size=select(log2(max(abs(d.x),abs(d.y)))+0.5-f32(e),NEVER,shift== -127);
      var rung=ladderRung;
      while(rung>0 && ladderFit(rung,size)==0u){rung--;}
      var fit=ladderFit(rung,size);
      ${captures ? `laps++;
      if((laps&(laps-1u))==0u && laps>=${FIRST_LAP}u && shift> -127 && captured(d,e,dc,ec)){hit=orbitEnded;running=false;break;}` : ''}
      if(fit>0u){
        while(rung+1<i32(${at(2)})){
          let next=ladderFit(rung+1,size);
          if(next==0u){break;}
          rung++;
          fit=next;
        }
        ladderRung=rung;
        // 範囲に収まる区間では脱出しないので、上限をまたぐ区間に入った画素は内側と決まる。
        ${vast ? `let count=addCount(addCount(leapt,vec2f(f32(max(n,1u)),0.0)),vec2f(${at(3)},f32(rung)));
        if(finished(count)){hit=orbitEnded;running=false;break;}
        leapt=addCount(leapt,vec2f(${at(3)},f32(rung)));` : `let length=u32(${at(3)})<<u32(rung);
        if(n+length>=limit){hit=orbitEnded;running=false;break;}
        n+=length;`}
        let at=u32(${at(1)})+${stride}u*u32(rung);
        let a=table[at];let b=table[at+1u];let scales=table[at+2u];
        let ka=select(scales.x-f32(e),NEVER,shift== -127);
        let kb=select(scales.y-f32(ec),NEVER,still);
        let top=max(ka,kb);
        var moved=vec2f(dot(a.xy,d),dot(a.zw,d));
        ${cubic ? 'if(fit==2u){moved=cubicMap(a,at+3u,d,dc,power(-e-i32(scales.w)));}' : ''}
        d=weigh(moved,ka,top)+weigh(vec2f(dot(b.xy,dc),dot(b.zw,dc)),kb,top);
        e=select(-i32(top),ec,top<=NEVER);
        continue;
      }
      ladderRung=0;
    }` : ''}
    ${hasTable ? `
    if(m>0u && ((m-1u)&${(1 << FIRST_LEVEL) - 1}u)==0u){
      let size=select(log2(max(abs(d.x),abs(d.y)))+0.5-f32(e),NEVER,shift== -127);
      var length=0u;
      var at=0u;
      var scales=vec4f(0.0);${cubic ? '\n      var curved=false;' : ''}
      ${longestFirst ? `// m から始まり、参照の末尾と反復上限を越えない最長の区間を先に試す。
      // 一次式の有効半径は合成前の前半の半径以下なので、使えるなら短い段から調べても同じ区間になる。
      var levels=u32(params[16]);
      let room=min(last-m,limit-n);
      if(room>=${1 << FIRST_LEVEL}u){
        let bits=min(min(countTrailingZeros(m-1u),firstLeadingBit(room)),levels+${FIRST_LEVEL - 1}u);
        let base=u32(params[${levels - FIRST_LEVEL}u+bits])+${stride}u*((m-1u)>>bits);
        let info=table[base+2u];
        if(info.z>size){
          length=1u<<bits;
          at=base;
          scales=info;
          levels=0u;
        }
      }
      ` : ''}for(var l=0u;l<${longestFirst ? 'levels' : 'u32(params[16])'};l++){
        let bits=l+${FIRST_LEVEL}u;
        let k=(m-1u)>>bits;
        let step=1u<<bits;
        if((k<<bits)!=m-1u || m+step>last || n+step${period ? '+TAIL' : ''}>limit){break;}
        ${trap ? 'if(!blockAllowed(n,step)){break;}' : ''}
        let base=u32(params[${levels}u+l])+${stride}u*k;
        let info=table[base+2u];
        ${cubic ? `// 差分が一次式の範囲より大きければ、三次式の範囲と比べる。
        let within=info.z>size;
        if(!within){
          let range=table[base+8u];
          if(!(range.z>size && range.w<size)){break;}
        }
        curved=!within;` : 'if(!(info.z>size)){break;}'}
        length=step;
        at=base;
        scales=info;
      }
      if(length>0u){
        let a=table[at];let b=table[at+1u];
        let ka=select(scales.x-f32(e),NEVER,shift== -127);
        let kb=select(scales.y-f32(ec),NEVER,still);
        let top=max(ka,kb);
        ${series ? `visitSeries(at+${3 + CUBIC_STRIDE}u,d*power(-e-i32(scales.w)),n,length);` : ''}
        ${cubic ? `var moved=vec2f(dot(a.xy,d),dot(a.zw,d));
        if(curved){moved=cubicMap(a,at+3u,d,dc,power(-e-i32(scales.w)));}` : 'let moved=vec2f(dot(a.xy,d),dot(a.zw,d));'}
        d=weigh(moved,ka,top)+weigh(vec2f(dot(b.xy,dc),dot(b.zw,dc)),kb,top);
        e=select(-i32(top),ec,top<=NEVER);
        ${trap && !series ? 'visitBlock(at+3u,scales.w,n,length);' : ''}
        m+=length;
        n+=length;
        ${arrive}
        skipped=true;
      }
    }` : ''}
    if(!skipped){
      let here=orbit[m];
      ${direct ? 'let previous=d;let shiftBefore=e;' : ''}
      ${program.history ? 'keepDelta(d,f32(e),m);' : ''}
      ${tia ? 'before=here.xy+d*power(-e);' : ''}
      let at=u32(abs(here.w));
      ${prefix && !leap ? `if(m<known){
        let next=prefixDelta(m+1u,place);
        d=next.xy;
        e=i32(next.z);
      }else ` : ''}${distant ? `if(series!=0u){
        d=seriesDelta(series,0u,d*power(-e));
        e=0;
      }else ` : ''}${leap || distant || atlas ? `if(here.w==${UNRECORDED.toExponential()}){
        uncertain=true;
      }else ` : ''}${lean ? `if(!(here.w<0.0 && f32(1-e)<table[at+9u].y)){
        uncertain=true;
      }else{` : `if(here.w==0.0 || (here.w<0.0 && f32(1-e)>=table[at+9u].y)){
        ${held ? 'heldShift=power(e-ec);' : ''}
        d=delta(here.xy,c,d,dc*power(e-ec),power(min(e,100)),select(power(-e),0.0,e>126),m,f32(e));
      }else{`}
        var pair:vec4f;
        ${lean || !precise ? 'pair=expandedDelta(at,d,dc,e,ec);' : `if(here.w>0.0){pair=preciseDelta(at,d,dc,e,ec,m);}
        else{pair=expandedDelta(at,d,dc,e,ec);}`}
        let top=max(pair.y,pair.w);
        if(top<=NEVER){
          d=vec2f(0.0);
          e=ec;
        }else{
          d=vec2f(pair.x*power(i32(max(pair.y-top,-127.0))),pair.z*power(i32(max(pair.w-top,-127.0))));
          e=-i32(top);
        }
      }
      // 式の並べ替えで途中の積が f32 の範囲を越えることがある。最適化で消えないよう、ビット列で調べる。
      ${!thrown ? 'if(overflowed(d)){uncertain=true;}' : `if(overflowed(d)){
        // 参照の次の点も f32 の範囲を越えるなら、差がごく小さい画素は同じ反復で発散している。
        if(e>${PAIRED_EXPONENT} && beyondRange(orbit[m+1u].xy)){
          d=vec2f(0.0);
          e=ec;
        }else{uncertain=true;}
      }`}
      // 不連続な枝へ移った差分には、画素の間隔を表す桁が残らない。
      if(uncertain)${direct ? `{
        // その反復を絶対座標で行えば、画素ごとに正しい枝を選べる。
        uncertain=false;
        d=previous;
        e=shiftBefore;
        ${rescue}
      }` : '{hit=failed;running=false;break;}'}
      m++;
      n++;
      ${arrive}
      let reach=orbit[m].xy;
      let point=reach+d*power(-e);
      let q=dot(point,point);
      var beyond=!(q<=bailout);
      ${rimmed('beyondRim(m,reach,d,e)')}${passing('point')}
      ${tia ? '// 上位・下位の差を先に求める。並べ替えられると、点が c に重なる反復で桁が残らない。\n      fromC=fenced(reach-c)+(fenced(lowDigits(m)-vec2f(params[18],params[19]))+fenced(d*power(-e)-dc*power(-ec)));' : ''}
      ${locked && trap ? 'if(beyond){let restored=separate(m,d,e);escapeAt=n;}' : ''}
      ${locked ? '// 参照より極端に 0 へ近い点では、差分の桁が残らない。\n      if(q<1e-6*dot(reach,reach)){hit=failed;running=false;break;}' : ''}
      ${trap ? `if(beyond){${converge ? '' : deferred ? 'escaped=true;z=point;tailZ=z;tailN=n;break;' : `trapEscape(point,parameter,n,${full});`}}else{${visited('point')}}` : ''}
      // 発散が f32 の範囲を越えた点は、固定小数点での打ち切りと同じ値にする。
      if(max(abs(point.x),abs(point.y))>=1e20){hit=vec4f(${counted('n+3u')},1e20,0.0,1e30);running=false;break;}
      ${far('point')}
      ${converge ? '' : `if(beyond){
        // 差分の実数値が f32 の範囲を下回っても、参照が軸上なら仮数で象限を決められる。
        {hit=vec4f(${counted('n+3u')},select(point,sign(d)*1e-30,point==vec2f(0.0)),q);running=false;break;}
      }`}${follow('point', 'reach', 'lowDigits(m)+d*power(-e)', 'false')}
      ${homeFirst ? 'let fromStart=point-start.xy;' : ''}
      if(peakExponent(d)-e>=${late ? LATE_EXPONENT : atlas ? ATLAS_EXPONENT : FREE_EXPONENT}${distant ? ' && seriesRow(m,d,e)==0u' : ''}${homeFirst ? ' && dot(fromStart,fromStart)>=homeFar' : ''}){
        apart=true;
        z=${direct ? 'separate(m,d,e)' : 'select(point,sign(d)*1e-30,point==vec2f(0.0))'};
        if(n>=limit){hit=orbitEnded;running=false;break;}
        break;
      }
    }
    ${homing ? '// 最後の点も、始点へ戻っていれば比べてから終える。' : 'if(n>=limit){hit=orbitEnded;running=false;break;}'}
    ${locked ? '' : `// 始点からの距離が参照との差より短くなったら、参照の先頭からの差分に置き換える。
    let gap=i32(orbit[m].z)+e;
    let ended=${converge ? 'false' : homing ? 'm>=last && n<limit' : 'm>=last'};
    if(gap<${homing ? HOME_GAP : 3}+peakExponent(d) || ended){
      let pair=table[m>>1u];
      let near=select(pair.xy,pair.zw,(m&1u)==1u);
      if(gap<=100){
        let moved=d+near*power(gap);${homeward('moved', 'e')}${homing ? 'if(n>=limit){hit=orbitEnded;running=false;break;}' : ''}
        // 始点のすぐ近くでは、乗り換えないと次の反復で差分の二乗以上の項が f32 の範囲を下回る。その項が δc に比べて
        // 無視できない間は、差が短くならなくても乗り換える。始点から動かない軌道では、区間の表を使い続ける。
        if(ended || dot(moved,moved)<dot(d,d) || ${powerVanishes('homeLimit', 'peakExponent(d)')}){
          // 参照が尽きた時点で差分がまだ小さいと、始点からの距離に足した桁が残らない。
          if(gap>8+peakExponent(d))${rescue}
          d=moved;${gap ? '\n          strayed=true;' : ''}
          m=${home}u;${cycle('vec3f(d,f32(e))')}
        }
      }else if(ended)${rescue}
    }${homing ? 'if(n>=limit){hit=orbitEnded;running=false;break;}' : ''}`}
    }
  }
}
`
}

// 通った点での進む幅から、差商で二次の式を作り、先の幅を予想する。正則な写像なら、一方向に並ぶ点だけで決まる。
const creepShader = `
var<private> creepZ:array<vec4f,3>;
var<private> creepD:array<vec4f,3>;
var<private> creepKnown:u32;
var<private> creepGuess:vec4f;
var<private> creepMoved:vec4f;
fn creepMul(a:vec2f,b:vec2f)->vec2f{return vec2f(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
fn creepDiv(a:vec2f,b:vec2f)->vec2f{return vec2f(dot(a,b),a.y*b.x-a.x*b.y)/dot(b,b);}
fn creepGap(a:vec4f,b:vec4f)->vec2f{return vec2f(pSub(a.xy,b.xy).x,pSub(a.zw,b.zw).x);}
fn creepPush(z:vec4f,d:vec4f){
  for(var k=2u;k>0u;k--){creepZ[k]=creepZ[k-1u];creepD[k]=creepD[k-1u];}
  creepZ[0]=z;
  creepD[0]=d;
  creepKnown=min(creepKnown+1u,3u);
}
var<private> creepA:vec2f;
var<private> creepB:vec2f;
var<private> creepNear:vec2f;
var<private> creepChange:vec2f;
// 最後に計算した点から w だけ進んだ所での、次の一歩の予想。
fn creepNext(w:vec4f)->vec4f{
  let v=w.xz;
  creepChange=creepMul(v,creepA+creepMul(v+creepNear,creepB));
  return vec4f(pAdd(creepD[0].xy,vec2f(creepChange.x,0.0)),pAdd(creepD[0].zw,vec2f(creepChange.y,0.0)));
}
fn creepAhead(count:u32)->u32{
  creepA=vec2f(0.0);
  creepB=vec2f(0.0);
  creepNear=creepGap(creepZ[0],creepZ[1]);
  if(creepKnown>1u){creepA=creepDiv(creepGap(creepD[0],creepD[1]),creepNear);}
  if(creepKnown>2u){
    let second=creepDiv(creepGap(creepD[1],creepD[2]),creepGap(creepZ[1],creepZ[2]));
    creepB=creepDiv(creepA-second,creepGap(creepZ[0],creepZ[2]));
  }
  let first=creepD[0];
  var w=first;
  var d=first;
  var done=1u;
  for(;;){
    d=creepNext(w);
    // 進む幅が大きく変わる先は、根に近いか、別の領域に入っている。
    if(done>=count || !(max(abs(creepChange.x),abs(creepChange.y))<0.25*max(abs(first.x),abs(first.z)))){break;}
    w=vec4f(pAdd(w.xy,d.xy),pAdd(w.zw,d.zw));
    done++;
  }
  creepGuess=d;
  creepMoved=w;
  return done;
}
`

export function rebasedParameters(deep, reference, data, scaledStep, colors = []) {
  const { task } = deep
  const levels = COLOR_PARAMETERS + colors.length
  const params = new Float32Array(levels + Math.max(1, data.bases.length))
  params.set([
    0,
    task.supersampling || 1,
    task.w,
    0,
    reference.x,
    reference.y,
    ...scaledStep,
    data.exponent,
    ...reference.c,
    deep.bailout === Infinity ? 1e30 : deep.bailout,
    Math.min(task.maxIter, 2 ** 31),
    data.last,
    Number(!!(deep.mask & 4)),
    Number(!!(deep.mask & 8)),
    data.bases.length,
    data.low,
    ...reference.c.map((v) => v - Math.fround(v)),
  ])
  params.set(
    [
      Number(!(deep.mask & 1)),
      Number(!(deep.mask & 2)),
      0,
      0,
      task.convergenceSupersampling ? 0.5 : 0,
      Number(!!task.supersampling),
      1,
      0,
      Number(!!task.smooth),
    ],
    24,
  )
  params.set(colors, COLOR_PARAMETERS)
  params.set(data.bases, levels)
  params[20] = data.valued || 0
  params[27] = data.prefix ?? 0
  params[21] = Number(!!data.wideSeed)
  params[23] = data.residuals ?? 0
  params[26] = data.plan
  params[30] = data.rimWidth
  params[33] = data.rim
  params[34] = Number(isSteady(data))
  params[PASSAGE] = data.passage ?? 0
  params[BASIN] = data.basin ?? 0
  params[HOME_LIMIT] = vanishingLimit(deep, reference, data.exponent)
  params.set(homeReach(deep, reference), HOME_REACH)
  return params
}

// 一反復ずつの短いループが、短い区間を表で飛ばすより速い画角かどうか。
// 16 反復の区間が大きな差分まで使える画角では、差分の大きい反復も参照に沿い続け、短いループが長く続く。
// そうでない画角は参照からすぐ離れ、短いループに入り直す手間が勝る。
function isSteady({ bases, table, stride, last }) {
  const level = 2, count = Math.floor((last - 1) / (1 << (FIRST_LEVEL + level)))
  if (bases.length <= level || !count) return false
  const reach = Float32Array.from({ length: count }, (_, i) => table[(bases[level] + i * stride + 2) * 4 + 2]).sort()
  return reach[count >> 1] > STEADY_EXPONENT
}

// 周期点への合流と、f32 に収まらない反復の上限。
function loopParameters({ maxIter }, { loop, gap, coil }) {
  const exponent = Math.floor(Math.log2(maxIter)), limit = [maxIter / 2 ** exponent, exponent]
  // 参照が周期点にちょうど重なると、ずれは 0 になる。0 の指数を渡さないと 2^0 に桁を合わせ、深い画角の差分が消える。
  const near = loop?.shift.m.some(Boolean) ? loop.shift.e : NEVER
  return [...(loop ? [loop.join, loop.base, loop.rounds, loop.cycle, ...loop.shift.m, near] : coil ? [coil.rounds, coil.base, coil.rows, coil.cycle, coil.last?.rounds ?? 0, coil.turnBase, coil.length] : Array(7).fill(0)), ...limit, gap?.at ?? 0, gap?.base ?? 0, ...(loop ? [...loop.turn.m, loop.turn.e] : Array(5).fill(0))]
}

// 並べた点を、指数を分けた組の精度で一反復だけ進めた値と残差を返す。収束式だけで使う。
const sampleShader = ({ converge, ...program }) => `
${pairedFloatFunctions}${widePairFunctions}
${widePairedStep(program, 'pairAdvanceWide')}${program.bound ? '' : pairedStep(converge.residual, 'pairResidual')}
@group(0) @binding(0) var<storage,read> points:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> results:array<vec4f>;
@group(0) @binding(2) var<storage,read> settings:array<vec4f,2>;
@compute @workgroup_size(${CREW})
fn main(@builtin(global_invocation_id) lane:vec3u){
  if(lane.x>=arrayLength(&points)){return;}
  pairGuard=bitcast<u32>(settings[1].x);
  let origin=points[lane.x];
  results[2u*lane.x]=pairAdvanceWide(origin,settings[0],0.0);
  results[2u*lane.x+1u]=${program.bound ? 'vec4f(pairBound.x,pairBoundLow.x,pairBound.y,pairBoundLow.y)' : 'pairResidual(origin,settings[0],0.0)'};
}`
const samplers = new WeakMap()
/**
 * 写像の表に加えるマスのために、点の並びを一反復だけ GPU で進める関数を返す。
 * 描画のカーネルより式がずっと短く、コンパイルを待つ時間も短い。
 */
export function mapSampler(device, deep, reference) {
  const source = sampleShader(kernelProgram(deep.program)), last = samplers.get(device)
  const pipeline = last?.source === source ? last.pipeline
    : device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: source }), entryPoint: 'main' } })
  samplers.set(device, { source, pipeline })
  // 途中で描画をやめると、失敗を受け取る処理がない。次の描画では作り直す。
  pipeline.catch(() => samplers.delete(device))
  const settings = new Float32Array([...reference.c.flatMap(splitPair), 0, 0, 0, 0])
  return async (points) => {
    const kernel = await pipeline, count = points.length / 4, used = []
    // 一度の描画で何度も呼ばれるので、描画の終わりを待たずに解放する。
    const allocate = (size, usage) => {
      used.push(device.createBuffer({ size, usage }))
      return used.at(-1)
    }
    try {
      const inputs = [points, settings].map((values) => {
        const buffer = allocate(values.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
        device.queue.writeBuffer(buffer, 0, values)
        return buffer
      })
      const output = allocate(32 * count, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC), back = allocate(output.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
      const entries = [inputs[0], output, inputs[1]].map((buffer, binding) => ({ binding, resource: { buffer } }))
      const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass()
      pass.setPipeline(kernel)
      pass.setBindGroup(0, device.createBindGroup({ layout: kernel.getBindGroupLayout(0), entries }))
      pass.dispatchWorkgroups(Math.ceil(count / CREW))
      pass.end()
      encoder.copyBufferToBuffer(output, 0, back, 0, output.size)
      device.queue.submit([encoder.finish()])
      await back.mapAsync(GPUMapMode.READ)
      return new Float32Array(back.getMappedRange().slice(0))
    } finally {
      for (const buffer of used) buffer.destroy()
    }
  }
}

// 参照軌道、設定、区間の表を送る。結果と再投入の一覧は呼び出し側が用意する。
export function uploadRebased(device, allocate, deep, reference, data, colors = []) {
  const step = deep.span.map((v, i) => toNumber(v, deep.precision - data.exponent) / deep.size[i])
  const params = rebasedParameters(deep, reference, data, step, [...colors, ...(data.seed ?? []), ...(data.loop || data.gap || data.coil || isVast(deep.task) ? loopParameters(deep.task, data) : [])])
  const [points, settings, table] = [data.points, params, data.table].map((values) => {
    const buffer = allocate(values.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    device.queue.writeBuffer(buffer, 0, values)
    return buffer
  })
  if (data.fitted) device.queue.writeBuffer(table, 16 * data.prefix, Float32Array.from(data.fitted))
  return { settings, entries: [[0, points], [2, settings], [4, table]].map(([binding, buffer]) => ({ binding, resource: { buffer } })) }
}
