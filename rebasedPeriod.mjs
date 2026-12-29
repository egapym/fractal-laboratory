// 再基準化カーネルで Orbit Period を求めるための WGSL。
// 引き込まれた軌道は、残りの反復で縮む量を一周分の微分から求めるため、最大反復まで進めずに判定できる。
import { convergingPeriodShader } from './convergingPeriod.mjs'
import { HOME_BAND, HOME_LAGS, HOME_RATE_SPREAD, HOME_SAME_RATE, HOME_SHRINK, HOME_TOLERANCE } from './homePeriod.mjs'
import { LONG_CANDIDATE_TOLERANCE_SQUARED, TOLERANCE_SQUARED, REPEATS, SHORT_ORBIT_PERIOD } from './orbitPeriod.mjs'

// 判定できない標本を表す値。周期に 1 を足した番号と重ならない。
export const UNKNOWN_PERIOD = 0xffffff

// 履歴に収める周期の上限。一つの配列は 32,768 バイトまでなので、16 バイトの点 3 周分では 682 が限度になる。
export const MAX_TAIL_PERIOD = 512

const TOLERANCE = Math.sqrt(TOLERANCE_SQUARED)
const LOOSE = Math.sqrt(LONG_CANDIDATE_TOLERANCE_SQUARED)
// 長周期の末尾で差分の丸めが累積するため、判定閾値の前後 5% を再計算に回す。
const LONG_PERIOD_MARGIN = TOLERANCE * 0.05
// 組の精度の絶対座標だけで進めた四則演算の軌道では、この誤差が一桁以上小さい（実測で最大 1.2e-11）。
const PRECISE_PERIOD_MARGIN = TOLERANCE * 0.005
// さらに長い周期では、一周の間に積み重なる f32 の丸めが許容差を越え、収束した軌道も一致しなくなる。
// 誤差の見積もりを周期に比例させ、倍精度で確かめ直す。短い周期にも広げると再計算が増え、GPU で描けない画角が出る。
const ROUNDING_PERIOD = 253
// 末尾の手前から残す点の数。
const OLD_POINTS = 32
// f32 の軌道でも十分な桁が残る距離で、周期の候補を見つける。
const NEAR = 2 ** -13
// f32 の座標だけで進めた点どうしの距離に残る誤差。
const POINT_NOISE = 2 ** -20

export const convergingShader = (paired, residual) => convergingPeriodShader(UNKNOWN_PERIOD, TOLERANCE, LOOSE, REPEATS, paired, residual)

// 深い倍率で、軌道が始点の近くへ戻るたびにずれを比べる。手順は homePeriod.mjs と同じ。
export const homePeriodShader = (reach) => `
const LAGS=${HOME_LAGS}u;
const TAIL=0u;
// 印からの差（log2）と、その間隔。直近の三つの印の分を持つ。
var<private> epochs:array<array<vec2f,${HOME_LAGS}>,3>;
var<private> epoch:u32;
var<private> closest:f32;
var<private> visits:u32;
var<private> markD:vec2f;
var<private> markE:i32;
var<private> markN:u32;
var<private> markVisit:u32;
var<private> candidate:u32;
var<private> matched:bool;
var<private> ended:u32;
fn forgetEpoch(k:u32){for(var i=0u;i<LAGS;i++){epochs[k][i]=vec2f(0.0);}}
fn forgetHome(){
  for(var k=0u;k<3u;k++){forgetEpoch(k);}
  visits=0u;
  candidate=0u;
  ended=0u;
}
fn quiet(z:vec2f,low:vec2f,plain:bool,n:u32,limit:u32)->bool{return true;}
fn periodStart(z:vec2f,n:u32){closest=1e6;epoch=0u;forgetHome();}
fn follow(z:vec2f,high:vec2f,low:vec2f,plain:bool,c:vec2f,n:u32,limit:u32)->u32{return 0u;}
fn recorded(i:u32)->bool{
  let span=epochs[epoch][i].y;
  return span>0.0 && span==epochs[(epoch+2u)%3u][i].y && span==epochs[(epoch+1u)%3u][i].y;
}
// 三つの印の間で、差がどれだけ変わったか。
fn changes(i:u32)->vec2f{
  let before=epochs[(epoch+2u)%3u][i].x;
  return vec2f(epochs[epoch][i].x-before,before-epochs[(epoch+1u)%3u][i].x);
}
// 短い間隔の差も同じ割合で縮むなら、短い周期へ近づく途中の軌道とみなす。
fn baseSpan(i:u32)->u32{
  let rate=changes(i);
  if(all(rate<vec2f(-${HOME_SHRINK}))){
    if(i==1u && recorded(0u) && all(changes(0u)<vec2f(-${HOME_SHRINK}))){return u32(epochs[epoch][0].y);}
    for(var k=0u;k<i;k++){
      if(recorded(k) && all(abs(changes(k)-rate)<max(vec2f(${HOME_SAME_RATE}),-${HOME_RATE_SPREAD}*rate))){return u32(epochs[epoch][k].y);}
    }
  }
  return u32(epochs[epoch][i].y);
}
fn shrinkingSpan()->u32{
  for(var i=0u;i<LAGS;i++){
    if(recorded(i) && epochs[epoch][i].x<closest-3.0 && all(changes(i)<vec2f(-${HOME_SHRINK}))){return baseSpan(i);}
  }
  return 0u;
}
fn tailPeriod(lap:u32)->u32{
  var found=shrinkingSpan();
  if(found==0u){found=ended;}
  if(found==0u){found=candidate;}
  return found+1u;
}
// d*2^-e は始点からのずれ。周期が確定した場合だけ、周期に 1 を足して返す。
fn returned(d:vec2f,e:i32,n:u32)->u32{
  let size=max(abs(d.x),abs(d.y));
  let top=select(log2(size)-f32(e),-1e6,size==0.0);
  // 始点の近くと呼べない点では、短い一致を周期とみなさない。
  if(top>=params[${reach}] || top>closest+${HOME_BAND}.0){return 0u;}
  if(top+${HOME_BAND}.0<closest){forgetHome();}
  closest=min(closest,top);
  if(visits>0u){
    let lag=visits-markVisit-1u;
    let moved=d-markD*power(clamp(e-markE,-120,120));
    let gap=max(abs(moved.x),abs(moved.y));
    let span=n-markN;
    if(lag<LAGS){epochs[epoch][lag]=vec2f(select(log2(gap)-f32(e),-1e6,gap==0.0),f32(span));}
    if(gap<=${HOME_TOLERANCE}*size && !matched){
      matched=true;
      var found=0u;
      if(lag<LAGS){
        if(recorded(lag)){found=baseSpan(lag);}
      }else if(span==candidate){
        found=shrinkingSpan();
        if(found==0u){found=span;}
      }
      if(found>0u){return found+1u;}
      candidate=span;
    }
  }
  visits++;
  if((visits&(visits-1u))==0u){
    let found=shrinkingSpan();
    if(found>0u){ended=found;}
    epoch=(epoch+1u)%3u;
    forgetEpoch(epoch);
    markD=d;
    markE=e;
    markN=n;
    markVisit=visits-1u;
    matched=false;
  }
  return 0u;
}`

// 浅い倍率では、limit までの周期を末尾の点から求める。返り値は 0 が脱出、1 が周期なし、p+1 が周期 p。
// settles を外すと、縮小写像としての外挿をせず、最大反復まで進めて末尾の点だけで決める。
// precise は、組の精度の絶対座標だけで軌道を進める場合。
// 参照が長い周期に収束する画角（limit が 65 以上）では、その周期へ近づく途中の画素が多い。長い周期の候補を一組の点だけで選ぶと、
// その大半が CPU へ回るので、残した点をすべて比べる。
// 周期の確認は重く、画素ごとに違う反復で要る。その場では続けず、同じ組のレーンでまとめて行えるように、必要になった時点の状態だけを残す（doubt）。
// slope は任意の点で差分を求める関数。参照の点に限って中間値を表から読む delta は使えない。
export const periodShader = (limit, { held = false, settles = true, precise = false, slope = 'delta' } = {}) => {
  const long = limit > SHORT_ORBIT_PERIOD
  return `
const PERIODS=${limit}u;
const TAIL=${REPEATS * limit}u;
// 参照の座標、参照の下位の桁と差分の和。二つの和は f64 に近い桁を持つ。
var<private> tail:array<vec4f,${REPEATS * limit}>;
var<private> tailNoise:f32;
var<private> anchor:vec2f;
var<private> anchorAt:u32;
var<private> nextTest:u32;
var<private> testWait:u32;
// 残した点どうしで調べる間隔の上限。
const SPAN=${long ? 2 : 1}u*TAIL;
${long ? `// 末尾の手前の点を間引いて残す。末尾の長さから二倍までの間隔を、離れた位置どうしで比べる。
const OLD=${OLD_POINTS}u;
var<private> old:array<vec4f,${OLD_POINTS}>;
var<private> oldAt:array<u32,${OLD_POINTS}>;
var<private> oldCount:u32;
var<private> nextOld:u32;` : ''}
// さらに長い周期の候補を拾うための印。残りの反復の 1/3 ごとに選び直す。
var<private> late:vec4f;
var<private> lateAt:u32;
var<private> nextLate:u32;
var<private> candidate:bool;

${settles ? `var<private> doubt:u32;
var<private> askedZ:vec2f;
var<private> askedGap:vec2f;
var<private> askedSpan:u32;
var<private> askedAt:u32;` : ''}
fn periodStart(z:vec2f,n:u32){
  ${settles ? 'doubt=0u;' : ''}
  tailNoise=0.0;
  anchor=z;
  anchorAt=n;
  nextTest=n;
  testWait=PERIODS;
  candidate=false;
  lateAt=0xffffffffu;
  nextLate=u32(params[12])-u32(params[12])/3u;
  ${long ? `let total=u32(params[12])+1u;
  oldCount=0u;
  nextOld=select(0xffffffffu,total-min(total,SPAN),total>=${REPEATS}u*TAIL);` : ''}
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
fn settle(start:vec2f,c:vec2f,gap:vec2f,lap:u32,first:u32,limit:u32)->u32{
  // 長い周期では一周の単精度の誤差が外挿で増幅されるため、末尾の軌道を直接比較する。
  if(lap>${SHORT_ORBIT_PERIOD}u){return 0u;}
  var period=lap;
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
  // 収束先が脱出円の近くにある軌道は、残りの反復で円の外へ出ることがある。残りの移動量に余裕を足して調べる。
  let edge=sqrt(params[11])*(1.0-0x1p-20)-4.0*length(v.xy)*power(i32(max(v.z,-120.0)))/(1.0-radius);
  var near=z;
  for(var i=0u;params[30]!=0.0 && i<period;i++){
    if(length(near)>edge){return 0u;}
    near=advance(near,c);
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
// 記録も判定も起きず、follow を呼ばなくても結果が変わらない反復かを調べる。
fn quiet(z:vec2f,low:vec2f,plain:bool,n:u32,limit:u32)->bool{
  let past=(z-late.xy)+(low-late.zw);
  let waiting=(n>lateAt) & (n-lateAt>=SPAN) & !candidate;
  let calm=(n+TAIL<=limit) & (n<nextLate) & !(waiting & (length(past)<=${LOOSE}+select(0.0,${POINT_NOISE},plain)))${long ? ' & ((n<nextOld) | (oldCount>=OLD))' : ''};
  ${settles ? `let gap=z-anchor;
  return calm & (n-anchorAt<PERIODS) & ((dot(gap,gap)>=${NEAR * NEAR}) | (n<nextTest));` : 'return calm;'}
}
// 各反復の点を記録する。周期が確定した場合だけ 0 以外を返す。
fn follow(z:vec2f,high:vec2f,low:vec2f,plain:bool,c:vec2f,n:u32,limit:u32)->u32{
  if(n+TAIL>limit){
    tail[n+TAIL-limit-1u]=vec4f(high,low);
    if(plain){tailNoise=${POINT_NOISE};}
  }${long ? `else if(n>=nextOld && oldCount<OLD){
    old[oldCount]=vec4f(high,low);
    oldAt[oldCount]=n;
    oldCount++;
    nextOld=n+(TAIL+OLD-1u)/OLD;
    if(plain){tailNoise=${POINT_NOISE};}
  }` : ''}
  if(n>=nextLate){
    late=vec4f(high,low);
    lateAt=n;
    let rest=(limit-n)/3u;
    nextLate=select(0xffffffffu,limit-rest,rest>=SPAN);
  }else if(n>lateAt && n-lateAt>=SPAN && !candidate){
    let gap=(high-late.xy)+(low-late.zw);
    candidate=length(gap)<=${LOOSE}+select(0.0,${POINT_NOISE},plain);
  }
  ${settles ? `let gap=z-anchor;
  let span=n-anchorAt;
  if(dot(gap,gap)<${NEAR * NEAR} && n>=nextTest){
    if(span>0u){
      doubt=1u;
      askedZ=z;
      askedGap=gap;
      askedSpan=span;
      askedAt=n;
    }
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
${settles ? `fn resolveDoubt(c:vec2f,limit:u32)->u32{
  let found=settle(askedZ,c,askedGap,askedSpan,askedAt,limit);
  uncertain=false;
  doubt=0u;
  return found;
}` : ''}
fn separation(a:vec4f,b:vec4f)->f32{return length((a.xy-b.xy)+(a.zw-b.zw));}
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
      if(p>${SHORT_ORBIT_PERIOD}u){noise+=${precise ? PRECISE_PERIOD_MARGIN : LONG_PERIOD_MARGIN};}
      if(!(distance<=${TOLERANCE}+noise)){
        matched=false;
        break;
      }
      if(distance>${TOLERANCE}-noise){doubtful=true;}
    }
    if(matched){return select(p+1u,${UNKNOWN_PERIOD}u,doubtful);}
  }
  // 長い周期の候補と、丸めのために短い周期の比較から漏れた軌道は、軌道全体を保持できる CPU で確かめる。
  // 末尾に収まる間隔は、最後の点で絞る。
  ${long ? `let end=u32(params[12])+1u;
  let wide=${precise ? TOLERANCE * 1.1 : LOOSE}+tailNoise;` : ''}
  for(var p=PERIODS+1u;p<SPAN && !candidate;p++){
    ${long ? `if(${REPEATS}u*p>end){break;}
    candidate=oldCount>0u;
    if(p<TAIL){candidate=separation(tail[TAIL-1u],tail[TAIL-1u-p])<=${TOLERANCE * 1.1}+tailNoise;}
    for(var j=TAIL-1u;candidate && j>=max(p,TAIL-min(TAIL,2u*p));j--){
      candidate=separation(tail[j],tail[j-p])<=wide;
    }
    for(var i=0u;candidate && i<oldCount;i++){
      let at=oldAt[i]+p+TAIL;
      // 最後の三周に入る点だけを比べる。
      if(oldAt[i]+${REPEATS}u*p>=end && at>=end && at<end+TAIL){candidate=separation(tail[at-end],old[i])<=wide;}
    }` : `candidate=separation(tail[TAIL-1u],tail[TAIL-1u-p])<=${TOLERANCE * 1.1}+tailNoise;`}
  }
  return select(1u,${UNKNOWN_PERIOD}u,candidate && ${REPEATS}u*(PERIODS+1u)<=u32(params[12])+1u);
}`
}
