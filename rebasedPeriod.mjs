// 再基準化カーネルで Orbit Period を求めるための WGSL。
// 引き込まれた軌道は、残りの反復で縮む量を一周分の微分から求めるため、最大反復まで進めずに判定できる。
import { TOLERANCE_SQUARED, REPEATS, SHORT_ORBIT_PERIOD } from './orbitPeriod.mjs'

// 判定できない標本を表す値。色の表の添字（周期の上限 + 1 まで）と重ならない。
export const UNKNOWN_PERIOD = 0xffff

const TOLERANCE = Math.sqrt(TOLERANCE_SQUARED)
// f32 の軌道でも十分な桁が残る距離で、周期の候補を見つける。
const NEAR = 2 ** -13
// f32 の座標だけで進めた点どうしの距離に残る誤差。
const POINT_NOISE = 2 ** -20
// 長周期の末尾で差分の丸めが累積するため、判定閾値の前後 5% を再計算に回す。
const LONG_PERIOD_MARGIN = TOLERANCE * 0.05
// さらに長い周期では、一周の間に積み重なる f32 の丸めが許容差を越え、収束した軌道も一致しなくなる。
// 誤差の見積もりを周期に比例させ、倍精度で確かめ直す。短い周期にも広げると再計算が増え、GPU で描けない画角が出る。
const ROUNDING_PERIOD = 253

// 返り値は 0 が脱出、1 が周期なし、p+1 が周期 p。色の表の添字と一致する。
// settles を外すと、縮小写像としての外挿をせず、最大反復まで進めて末尾の点だけで決める。
// slope は任意の点で差分を求める関数。参照の点に限って中間値を表から読む delta は使えない。
export const periodShader = (limit, { held = false, settles = true, slope = 'delta' } = {}) => `
const PERIODS=${limit}u;
const TAIL=${REPEATS * limit}u;
// 参照の座標、参照の下位の桁と差分の和。二つの和は f64 に近い桁を持つ。
var<private> tail:array<vec4f,${REPEATS * limit}>;
var<private> tailNoise:f32;
var<private> anchor:vec2f;
var<private> anchorAt:u32;
var<private> nextTest:u32;
var<private> testWait:u32;

fn periodStart(z:vec2f,n:u32){
  tailNoise=0.0;
  anchor=z;
  anchorAt=n;
  nextTest=n;
  testWait=PERIODS;
  if(TAIL>u32(params[12])){tail[0]=vec4f(z,0.0,0.0);tailNoise=${POINT_NOISE};}
}
${settles ? `fn slopes(z:vec2f,c:vec2f)->mat2x2f{
  // 差分を極端に小さくすると、二次以上の項は丸めより小さくなる。
  let none=vec2f(0.0);
  ${held ? 'heldShift=0.0;' : ''}
  let x=${slope}(z,c,vec2f(1.0,0.0),none,0x1p60,0x1p-60,0u,0.0);
  let y=${slope}(z,c,vec2f(0.0,1.0),none,0x1p60,0x1p-60,0u,0.0);
  return mat2x2f(x,y);
}
fn matrixSize(m:mat2x2f)->f32{return sqrt(dot(m[0],m[0])+dot(m[1],m[1]));}
fn spectralRadius(m:mat2x2f)->f32{
  let half=0.5*(m[0].x+m[1].y);
  let product=determinant(m);
  let gap=half*half-product;
  return select(sqrt(max(product,0.0)),abs(half)+sqrt(max(gap,0.0)),gap>=0.0);
}
fn fitVector(v:vec3f)->vec3f{
  let size=max(abs(v.x),abs(v.y));
  let k=i32((bitcast<u32>(size)>>23u)&255u)-127;
  if(k== -127){return vec3f(0.0,0.0,-1e9);}
  return vec3f(v.xy*power(-k),v.z+f32(k));
}
fn applyPower(matrix:mat2x2f,start:vec3f,count:u32)->vec3f{
  var m=matrix;
  var e=0.0;
  var v=start;
  for(var k=count;k>0u;k>>=1u){
    if((k&1u)==1u){v=fitVector(vec3f(m*v.xy,v.z+e));}
    m=m*m;
    e*=2.0;
    let size=matrixSize(m);
    let shift=i32((bitcast<u32>(size)>>23u)&255u)-127;
    if(shift== -127){
      if(k>1u){return vec3f(0.0,0.0,-1e9);}
      break;
    }
    m*=power(-shift);
    e+=f32(shift);
  }
  return v;
}
// 直近の一周との差 gap を持つ点から、最後の判定区間での差を求める。
// 縮小写像だと確かめられなければ 0 を返し、通常の反復を続ける。
fn settle(start:vec2f,c:vec2f,gap:vec2f,candidate:u32,first:u32,limit:u32)->u32{
  // 長い周期では一周の単精度の誤差が外挿で増幅されるため、末尾の軌道を直接比較する。
  if(candidate>${SHORT_ORBIT_PERIOD}u){return 0u;}
  var period=candidate;
  let measured=length(gap);
  // 丸めと区別できない差は、上限だけを使う。
  var rough=measured<16.0*${POINT_NOISE};
  var v=fitVector(vec3f(select(gap,vec2f(16.0*${POINT_NOISE}),rough),0.0));
  var z=start;
  var n=first;
  var matrix=mat2x2f(0.0,0.0,0.0,0.0);
  var change=1.0;
  var radius=1.0;
  // 向きを変えながら近づく軌道では、一周の差より数周分の差が先に小さくなる。
  // 収束した位置で候補の約数を短い順に調べ、見つかれば短い周期で縮み方を測り直す。
  for(var turn=0u;;turn++){
    var next=mat2x2f(1.0,0.0,0.0,1.0);
    for(var i=0u;i<period;i++){
      let slope=slopes(z,c);
      next=slope*next;
      v=fitVector(vec3f(slope*v.xy,v.z));
      z=advance(z,c);
    }
    n+=period;
    let size=matrixSize(next);
    // 差が広がる軌道は、周期の近くを通り過ぎている途中とみなす。
    if(!(size<1e6) || v.z>${Math.log2(NEAR) + 3}.0){return 0u;}
    radius=spectralRadius(next);
    if(!(radius<0.9999)){return 0u;}
    change=matrixSize(next-matrix);
    matrix=next;
    // 収束が遅い軌道では、微分の変化が残りの縮みに影響しない大きさになった時点で判定する。
    let slow=turn>=24u;
    if(slow && !(change<0.05*(1.0-radius))){return 0u;}
    if(slow || (turn>0u && change<4e-6*(1.0+size))){
      // 現在の点はまだ収束先から離れている。縮み方から収束先を外挿し、そこで短い周期を調べる。
      // 符号を変えながら近づく軌道を、二倍の周期と取り違えない。
      var goal=z;
      if(!rough){
        let g=mat2x2f(1.0,0.0,0.0,1.0)-matrix;
        let area=determinant(g);
        var gap=v.xy*power(i32(max(v.z,-120.0)));
        for(var i=0u;area!=0.0 && i<4u;i++){
          let shift=vec2f(g[1].y*gap.x-g[1].x*gap.y,g[0].x*gap.y-g[0].y*gap.x)/area;
          // 遠くへ外挿した点は、別の周期に引き込まれることがある。
          if(!(dot(shift,shift)<0.01)){goal=z;break;}
          goal+=shift;
          var next=goal;
          for(var j=0u;j<period;j++){next=advance(next,c);}
          gap=next-goal;
        }
      }
      var y=goal;
      var shorter=period;
      for(var i=1u;2u*i<=period;i++){
        y=advance(y,c);
        if(period%i==0u && length(y-goal)<${NEAR}){
          shorter=i;
          break;
        }
      }
      if(shorter==period){break;}
      y=z;
      for(var i=0u;i<shorter;i++){y=advance(y,c);}
      let measured=length(y-z);
      rough=measured<16.0*${POINT_NOISE};
      v=fitVector(vec3f(select(y-z,vec2f(16.0*${POINT_NOISE}),rough),0.0));
      z=y;
      n+=shorter;
      period=shorter;
      matrix=mat2x2f(0.0,0.0,0.0,0.0);
      turn=0u;
      continue;
    }
  }
  // 微分のずれが残りの周回で積み重なる量。
  let decay=max(-log(max(radius,1e-9)),1e-5);
  for(var q=1u;q*period<=PERIODS;q++){
    let last=i32(limit)-i32((${REPEATS}u*q-1u)*period)+1-i32(n);
    if(last<0){return 0u;}
    let turns=u32(last)/period;
    let phase=u32(last)%period;
    var w=applyPower(matrix,v,turns);
    // z[t+(q-1)p]-z[t-p] は、一周ごとの差の和になる。
    var sum=w.xy;
    var term=w.xy;
    for(var i=1u;i<q;i++){
      term=matrix*term;
      sum+=term;
    }
    w=fitVector(vec3f(sum,w.z));
    var y=z;
    var peak=-1e9;
    for(var i=0u;i<phase+period;i++){
      if(i>=phase){peak=max(peak,w.z+log2(max(length(w.xy),1e-30)));}
      w=fitVector(vec3f(slopes(y,c)*w.xy,w.z));
      y=advance(y,c);
    }
    let margin=0.05+2.0*min(f32(turns),40.0/decay)*(change/(1.0-radius)+1e-6);
    let excess=peak-${Math.log2(TOLERANCE)};
    if(excess< -margin){return q*period+1u;}
    if(rough || excess<margin){return ${UNKNOWN_PERIOD}u;}
  }
  return 1u;
}` : ''}
// 各反復の点を記録する。周期が確定した場合だけ 0 以外を返す。
fn follow(z:vec2f,high:vec2f,low:vec2f,plain:bool,c:vec2f,n:u32,limit:u32)->u32{
  if(n+TAIL>limit){
    tail[n+TAIL-limit-1u]=vec4f(high,low);
    if(plain){tailNoise=${POINT_NOISE};}
  }
  ${settles ? `let gap=z-anchor;
  let span=n-anchorAt;
  if(dot(gap,gap)<${NEAR * NEAR} && n>=nextTest){
    let found=settle(z,c,gap,span,n,limit);
    uncertain=false;
    if(found!=0u){return found;}
    // 反発する周期の近くに長く留まる軌道では、確認の間隔を延ばす。
    nextTest=n+testWait;
    testWait*=2u;
    anchor=z;
    anchorAt=n;
  }else if(span>=PERIODS){
    anchor=z;
    anchorAt=n;
  }` : ''}
  return 0u;
}
// 最後の ${REPEATS} 周を従来と同じ順に比べる。誤差の範囲で決まらない標本だけを残す。
// 長い周期の軌道は、反発する短い周期の近くに長く留まり、末尾だけが短い周期に見えることがある。
// 閉じた参照を何周もたどる標本では、lap 回前に始点へ戻り、その後は戻っていないので、lap より短い周期は成り立たない。
fn tailPeriod(lap:u32)->u32{
  for(var p=max(1u,lap);p<=PERIODS;p++){
    var matched=true;
    var doubtful=false;
    for(var j=TAIL-1u;j>=TAIL-${REPEATS - 1}u*p;j--){
      let a=tail[j];
      let b=tail[j-p];
      let distance=length((a.xy-b.xy)+(a.zw-b.zw));
      var noise=tailNoise+0x1p-21*(length(a.zw)+length(b.zw))+0x1p-44;
      if(p>${ROUNDING_PERIOD}u){noise*=f32(p)/${SHORT_ORBIT_PERIOD}.0;}
      if(p>${SHORT_ORBIT_PERIOD}u){noise+=${LONG_PERIOD_MARGIN};}
      if(!(distance<=${TOLERANCE}+noise)){
        matched=false;
        break;
      }
      if(distance>${TOLERANCE}-noise){doubtful=true;}
    }
    if(matched){return select(p+1u,${UNKNOWN_PERIOD}u,doubtful);}
  }
  return 1u;
}`
