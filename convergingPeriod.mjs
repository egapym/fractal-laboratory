// 収束の途中にある軌道から周期を求める。長い周期では、反復の上限まで進めても数周しか回らず、差が許容差まで縮まない。
// 離れた点に印を付け、最も近づく間隔を候補とする。続く 4 周の差が一つの線形写像に従い、十分に縮むまで縮み続ければ、その間隔を周期とする。
// CPU は倍精度の配列、GPU は組の精度の点を順に受け取り、同じ手順で判定する。

// 一つの候補を調べる周回数。
const LAPS = 4
// 最初の印の位置。その後は間隔を倍にしながら選び直す。
const FIRST_MARK = 256
// 候補とみなす距離と、4 周後に縮んでいるべき距離。
const NEAR = 1e-2
const SETTLED = 1e-3
// それまでの最短距離の半分より近づいたときだけ候補を替える。収束先の近くを回る軌道で、周期の倍数を選びにくくする。
const CLOSER = 0.5
// 短い周期では、候補を調べる区間を反復数のこの割合まで広げる。不動点の近くを通り過ぎるだけの軌道を除く。
const SPREAD = 0.1
// 一周で縮む割合の上限と、次の周の差を予測したときの誤差の上限。
const CONTRACTION = 0.9
const MISMATCH = 0.2
// 狭い範囲を動き続けるカオス的な軌道では、差が縮まなくても 4 周の動きが線形写像に当てはまることがある。
// 最初の差のこの割合に縮むまで、続く区間も同じ条件で縮むことを確かめる。
const SHRUNK = 0.1
// 予測の誤差が FITTED 以下なら、この割合に縮んだ時点で確認を終える。
const FALLING = 0.2
const FITTED = 0.05
// 確認を続ける間の、一区間で縮む割合の上限。
const SLOW = 0.97
// 反復の上限で確認を終えるときに、縮んでいるべき割合。届かなくても、予測の誤差が PRECISE 以下なら周期とする。
const SHRINKING = 0.5
const PRECISE = 0.02
// 桁の多い計算で反復の上限より先まで進めて確かめるときの、区間の数の上限。
const LAPS_LIMIT = 20
// 候補の約数を調べる上限。32 以下の約数の数は、候補自身（1）を含めて、10 万までの周期では 22 個以下になる。
const DIVISORS = 32
const MAX_PARTS = 22
// 約数の間隔の差は、候補の差のこの倍数より小さく、この割合以上の速さ（対数の比）で縮むことを求める。
const PART_REACH = 100
const PART_RATE = 0.5
// 候補の間隔の差は、数周分をまとめた差の |m-1|/|m^k-1| 倍になる。一周で縮む割合の上限から、2/(1-0.9) 倍を越えない。
const LAG_REACH = 20
// 倍精度と組の精度の丸めより大きく、10^14 倍までの画角で周期点を区別できる距離。
const FLOOR = 2 ** -42
// 単精度の計算では、丸めがこの距離を越えたら判定を桁の多い計算に任せる。従来の許容差 1e-8 より一桁小さい。
const BLUR = 1e-9
// 実測した丸めの大きさに見込む余裕。
const MARGIN = 8
// 収束式の残差が、残りの反復で減り得る量の見積もり。一区間で縮む割合の上限から、直前の減り方の 0.9/(1-0.9) 倍を越えない。
const RESIDUAL_REACH = 9

const firstMark = (limit) => Math.max(1, Math.min(FIRST_MARK, Math.floor(limit / 12)))

// 差の列が v[s+2] = t*v[s+1] - d*v[s] に従うとみなし、一周で縮む割合と、次の差を予測したときの誤差の割合を返す。
function contraction(vx, vy, size) {
  const miss = (x, y, s, scale) => {
    const excess = Math.hypot(x - vx[s], y - vy[s]) - FLOOR
    return excess > 0 ? excess / scale : 0
  }
  // 一つの向きだけに縮む軌道では、二つの差が平行になり t と d が決まらない。
  const ratio = (vx[0] * vx[1] + vy[0] * vy[1]) / size[0] ** 2
  let straight = 0
  for (let s = 1; s < LAPS; s++) straight = Math.max(straight, miss(ratio * vx[s - 1], ratio * vy[s - 1], s, size[s]))
  const cross = vx[0] * vy[1] - vy[0] * vx[1]
  if (!(Math.abs(cross) >= 1e-6 * size[0] * size[1])) return [Math.abs(ratio), straight]
  const t = (vx[0] * vy[2] - vy[0] * vx[2]) / cross
  const d = (vx[1] * vy[2] - vy[1] * vx[2]) / cross
  const error = Math.min(straight, miss(t * vx[2] - d * vx[1], t * vy[2] - d * vy[1], 3, Math.max(size[3], 0.1 * size[2])))
  if (straight <= MISMATCH) return [Math.abs(ratio), error]
  const gap = t * t / 4 - d
  return [gap < 0 ? Math.sqrt(d) : Math.abs(t / 2) + Math.sqrt(gap), error]
}

/** 点 0〜length-1 の軌道から周期を求める。縮んでいると確かめられなければ 0 を返す。 */
export function convergingPeriod(real, imag, length) {
  return scanPeriod(real, imag, length - 1)
}

// 軌道の先頭が画面のどの画素でもほぼ同じなら、判定の状態も同じになる。すべての軌道の状態が一致する、last 以下で最後の反復と状態を返す。
// 印の番号、それまでの最短距離とその間隔、最後に調べた候補の間隔が、判定の状態になる。印を付ける前なら mark は 0。
const SAME = 0.02
export function sharedStart(limit, last, orbits) {
  const traces = orbits.map(([real, imag]) => {
    const trace = [{ n: 0, ready: true, mark: 0, closest: Infinity, lag: 0, checked: 0 }]
    scanPeriod(real, imag, limit, last, (state) => {
      trace.push(state)
      last = Math.min(last, state.end ?? last)
    })
    return trace
  })
  for (let start = last; start > 0;) {
    const states = traces.map((trace) => {
      while (trace.at(-1).n > start) trace.pop()
      return trace.at(-1)
    })
    const [{ mark, closest, lag, checked }] = states
    if (states.every((state) => state.ready && state.mark === mark && state.lag === lag && state.checked === checked &&
      (state.closest === closest || Math.abs(state.closest - closest) <= SAME * closest))) {
      // 丸めの大きさまで縮んだ距離は、GPU では 0 になる。0 としておかないと、一致した後の点が新しい候補に選ばれる。
      return { start, mark, closest: closest <= FLOOR ? 0 : closest, lag, checked }
    }
    start = Math.max(...states.map(({ n }) => n)) - 1
  }
  return { start: 0, mark: 0 }
}

// known より先の点を渡せないときは、そこまでで決まる範囲だけを調べ、状態が変わった反復を note へ渡す。
function scanPeriod(real, imag, limit, known = limit, note = null) {
  const vx = new Float64Array(LAPS), vy = new Float64Array(LAPS), size = new Float64Array(LAPS)
  const distance = (a, b) => Math.hypot(real[a] - real[b], imag[a] - imag[b])
  const shrinks = ([rate, error], most, mismatch) => rate < most && error <= mismatch
  function verify(base, lag, span) {
    for (let s = 0; s < LAPS; s++) {
      const a = base + (s + 1) * span, b = a - span
      vx[s] = real[a] - real[b]
      vy[s] = imag[a] - imag[b]
      size[s] = Math.hypot(vx[s], vy[s])
    }
    const last = size[LAPS - 1]
    if (!(last < SETTLED)) return 0
    if (!(last <= FLOOR && size[LAPS - 2] <= 4 * FLOOR) &&
        !(size[0] < NEAR && size[0] > 0 && shrinks(contraction(vx, vy, size), CONTRACTION, MISMATCH))) return 0
    const fall = Math.log(Math.max(last, FLOOR) / Math.max(size[0], FLOOR))
    const tail = base + (LAPS - 1) * span
    for (let j = Math.min(DIVISORS, lag); j > 1; j--) {
      if (lag % j) continue
      const part = lag / j, before = distance(base + part, base), after = distance(tail + part, tail)
      if (after > PART_REACH * Math.max(last, FLOOR)) continue
      if (after <= FLOOR || size[0] <= 16 * FLOOR ||
          (after < before && Math.log(Math.max(after, FLOOR) / Math.max(before, FLOOR)) < PART_RATE * fall)) return part
    }
    // 数周分をまとめた span は、別の短い周期の倍数でも一致する。候補の間隔そのものでも戻ることを確かめる。
    // 収束しきった軌道は丸めの分だけ揺れ続けるので、BLUR までの差は許す。
    return distance(tail + lag, tail) <= Math.max(LAG_REACH * last, BLUR) ? lag : 0
  }
  // 区間を一つずつずらしながら、差が十分に縮むまで縮み方を確かめる。最後に調べた点を end に残す。
  let end = 0
  function keepsShrinking(span) {
    const first = size[0], enough = Math.max(SHRUNK * first, BLUR), last = LAPS - 1
    while (!(size[last] <= enough)) {
      const fit = contraction(vx, vy, size)
      if (!shrinks(fit, SLOW, MISMATCH)) return false
      if (size[last] <= FALLING * first && fit[1] <= FITTED) return true
      if (end + span > known && known < limit) return true
      if (end + span > limit) return size[last] <= SHRINKING * first || (size[last] < first && fit[1] <= PRECISE)
      for (const values of [vx, vy, size]) values.copyWithin(0, 1)
      vx[last] = real[end + span] - real[end]
      vy[last] = imag[end + span] - imag[end]
      size[last] = Math.hypot(vx[last], vy[last])
      end += span
    }
    return true
  }
  let mark = 0, next = firstMark(limit), closest = Infinity, lag = 0, checked = 0
  let ready = true, noted = 0
  const report = (n) => {
    // 状態は、印を付けるか、候補か、候補を調べ終わるかで変わる。
    if (!note || (ready === n >= end && noted === mark + lag)) return
    ready = n >= end
    noted = mark + lag
    note({ n, ready, mark, closest, lag, checked })
  }
  for (let n = 1; n <= known; n++) {
    if (mark) {
      const gap = Math.max(Math.abs(real[n] - real[mark]), Math.abs(imag[n] - imag[mark]))
      if (gap < CLOSER * closest) {
        closest = gap
        lag = n - mark
      }
    }
    if (n < next) {
      report(n)
      continue
    }
    const room = Math.floor((limit - n) / (LAPS * lag))
    if (n >= end && lag && closest < NEAR && room > 0) {
      const span = lag * Math.min(Math.ceil(SPREAD * n / lag), room)
      end = n + LAPS * span
      checked = lag
      const open = end > known, found = !open && verify(n, lag, span)
      if (open || (found && keepsShrinking(span))) {
        // 決まるまでの点がそろわない候補や、周期が決まる候補は、GPU で画素ごとに調べる。
        note?.({ n, ready: false, mark, closest, lag, checked, end: n - 1 })
        return found || 0
      }
    }
    mark = n
    next = 2 * n
    closest = Infinity
    lag = 0
    report(n)
  }
  return 0
}

// 再基準化カーネルで使う WGSL。follow は各反復の点を受け取り、周期が決まったときだけ周期に 1 を足して返す。
// high と low の和が座標で、low が小さいほど桁が残る。plain は単精度だけで進めた点。
// paired は、組の精度で軌道を進める関数を使えるカーネルかどうか。
// residual は収束式の許容値。根へ向かう途中の軌道も差が縮むので、残差が許容値まで下がらない軌道だけを周期とする。
export const convergingPeriodShader = (unknown, tolerance, loose, repeats, paired, residual = null) => `
const TAIL=0u;
const IDLE=0xffffffffu;
var<private> mark:vec4f;
var<private> markAt:u32;
var<private> nextMark:u32;
var<private> closest:f32;
var<private> lag:u32;
var<private> markNoise:f32;
var<private> markBlur:f32;
var<private> lagNoise:f32;
// 約数の間隔と、最初の周・最後の周での差。
var<private> parts:array<u32,${MAX_PARTS}>;
var<private> opening:array<f32,${MAX_PARTS}>;
var<private> closing:array<f32,${MAX_PARTS}>;
var<private> partCount:u32;
var<private> laps:array<vec4f,${LAPS + 1}>;
var<private> base:u32;
var<private> span:u32;
var<private> checked:u32;
var<private> turn:u32;
var<private> eventAt:u32;
var<private> noise:f32;
var<private> blurred:bool;
// 縮み方を続く区間でも確かめている周期に 1 を足した値と、その最初の差。
var<private> pending:u32;
var<private> opened:f32;
${residual === null ? '' : `// 候補を調べる最初の ${LAPS} 区間の、前半と後半での最小の残差。どちらも一周以上を含むので、すべての位相を見ている。
// 確認を続ける区間まで含めると、周期へゆっくり近づく軌道の残差の減り方を、根への接近と取り違える。
var<private> nearest:vec2f;
fn approach(size:f32,n:u32){
  if(eventAt==IDLE || pending!=0u){return;}
  if(n==base){nearest=vec2f(1e30);}
  if(n-base<${LAPS / 2}u*span){nearest.x=min(nearest.x,size);}else{nearest.y=min(nearest.y,size);}
}
fn staysOff()->bool{
  return nearest.y-${RESIDUAL_REACH}.0*max(nearest.x-nearest.y,0.0)>${(2 * residual).toExponential()};
}
`}fn periodStart(z:vec2f,n:u32){
  markAt=0u;
  markBlur=0.0;
  nextMark=clamp(u32(params[12])/12u,1u,${FIRST_MARK}u);
  closest=1e9;
  lag=0u;
  eventAt=IDLE;
  pending=0u;
  blurred=false;
  checked=0u;
  ${paired ? 'doubt=0u;' : ''}
}
// 印 at の後から始める。near と span は、それまでに印の点へ最も近づいた距離と、その間隔。tried は最後に調べた候補の間隔。
// 多項式で求めた印の点には blur ほどの誤差がある。それより近い距離は比べられないので 0 とし、先に見つけた間隔を候補に残す。
fn resumeMark(point:vec4f,at:u32,near:f32,span:u32,tried:u32,blur:f32){
  mark=point;
  markAt=at;
  markBlur=4.0*blur;
  markNoise=blur+roundoff(point.zw,false);
  nextMark=2u*at;
  closest=select(near,0.0,near<=markBlur);
  lag=span;
  lagNoise=2.0*markNoise;
  checked=tried;
}
// 上位どうし・下位どうしの差を先に求める。並べ替えられると単精度の桁しか残らないため、常に 0 の設定値との XOR で区切る。
fn parted(v:vec2f)->vec2f{return bitcast<vec2f>(bitcast<vec2u>(v)^vec2u(bitcast<u32>(params[22])));}
fn between(a:vec4f,b:vec4f)->vec2f{return parted(a.xy-b.xy)+parted(a.zw-b.zw);}
fn schedule(){
  if(turn<partCount){eventAt=base+parts[turn];}
  else if(turn<partCount+${LAPS - 1}u){eventAt=base+(turn-partCount+1u)*span;}
  else if(turn<2u*partCount+${LAPS - 1}u){eventAt=base+${LAPS - 1}u*span+parts[turn-partCount-${LAPS - 1}u];}
  else{eventAt=base+${LAPS}u*span;}
}
fn begin(here:vec4f,n:u32,room:u32,error:f32){
  checked=lag;
  base=n;
  span=lag*min(u32(ceil(${SPREAD}*f32(n)/f32(lag))),room);
  laps[0]=here;
  noise=error;
  pending=0u;
  partCount=0u;
  // span が候補の間隔より長いときは、候補の間隔そのものも調べる。
  for(var j=min(${DIVISORS}u,lag);j>select(1u,0u,span>lag);j--){
    if(lag%j==0u && partCount<${MAX_PARTS}u){parts[partCount]=lag/j;partCount++;}
  }
  turn=0u;
  schedule();
}
// 予定した点を記録する。候補を調べる区間の最後の点なら true を返す。
fn measured(here:vec4f)->bool{
  if(pending!=0u){
    // 確認を続ける間は、直近の ${LAPS} 区間だけを残す。
    for(var s=0u;s<${LAPS}u;s++){laps[s]=laps[s+1u];}
    laps[${LAPS}]=here;
    eventAt=IDLE;
    return true;
  }
  if(turn<partCount){opening[turn]=length(between(here,laps[0]));}
  else if(turn<partCount+${LAPS - 1}u){laps[turn-partCount+1u]=here;}
  else if(turn<2u*partCount+${LAPS - 1}u){closing[turn-partCount-${LAPS - 1}u]=length(between(here,laps[${LAPS - 1}]));}
  else{
    laps[${LAPS}]=here;
    eventAt=IDLE;
    return true;
  }
  turn++;
  schedule();
  return false;
}
// 一周で縮む割合と、次の差を予測したときの誤差の割合。
fn contraction(v:array<vec2f,${LAPS}>,size:array<f32,${LAPS}>,least:f32)->vec2f{
  let ratio=dot(v[0],v[1])/dot(v[0],v[0]);
  var straight=0.0;
  for(var s=1u;s<${LAPS}u;s++){straight=max(straight,(length(ratio*v[s-1u]-v[s])-least)/size[s]);}
  let cross=v[0].x*v[1].y-v[0].y*v[1].x;
  if(!(abs(cross)>=1e-6*size[0]*size[1])){return vec2f(abs(ratio),straight);}
  let t=(v[0].x*v[2].y-v[0].y*v[2].x)/cross;
  let d=(v[1].x*v[2].y-v[1].y*v[2].x)/cross;
  let error=min(straight,(length(t*v[2]-d*v[1]-v[3])-least)/max(size[3],0.1*size[2]));
  let gap=t*t/4.0-d;
  let rate=select(abs(t/2.0)+sqrt(max(gap,0.0)),sqrt(max(d,0.0)),gap<0.0);
  return vec2f(select(rate,abs(ratio),straight<=${MISMATCH}),error);
}
// 約数の間隔の差から、候補に含まれる最短の周期を選ぶ。周期に 1 を足して返す。
fn shortest(first:f32,last:f32)->u32{
  let fall=log(max(last,noise)/max(first,noise));
  for(var i=0u;i<partCount;i++){
    let before=opening[i];
    let after=closing[i];
    if(parts[i]==checked){return select(0u,checked+1u,after<=max(${LAG_REACH}.0*max(last,noise),${BLUR}));}
    if(after>${PART_REACH}.0*max(last,noise)){continue;}
    if(after<=noise || first<=16.0*noise ||
       (after<before && log(max(after,noise)/max(before,noise))<${PART_RATE}*fall)){return parts[i]+1u;}
  }
  return checked+1u;
}
// 点 n で終わる区間を調べる。まだ十分に縮んでいない候補は pending に残し、次の区間を予定して 0 を返す。
fn judge(n:u32,limit:u32)->u32{
  // 積が f32 の範囲を下回らないよう、最初の差を 1 にそろえる。
  var v:array<vec2f,${LAPS}>;
  var size:array<f32,${LAPS}>;
  let first=length(between(laps[1],laps[0]));
  let unit=max(first,1e-20);
  for(var s=0u;s<${LAPS}u;s++){
    v[s]=between(laps[s+1u],laps[s])/unit;
    size[s]=length(v[s]);
  }
  let last=size[${LAPS - 1}]*unit;
  var found=pending;
  pending=0u;
  // 確認中の候補は、最初の差から十分に縮んだ時点で、当てはまりを調べずに確定する。
  let settled=found!=0u && last<=max(${SHRUNK}*opened,max(noise,${BLUR}));
  let fit=contraction(v,size,noise/unit);
  if(found==0u && !(last<${SETTLED})){return 0u;}
  if(!(last<=noise && size[${LAPS - 2}]*unit<=4.0*noise) && !settled &&
     !(first<${NEAR} && first>0.0 && fit.y<=${MISMATCH} && fit.x<select(${SLOW},${CONTRACTION},found==0u))){
    // 差が丸めに埋もれた候補は、桁の多い計算で確かめ直す。
    blurred=blurred || (noise>${BLUR} && last<64.0*noise);
    return 0u;
  }
  if(noise>${BLUR} && last<8.0*noise){return ${unknown}u;}
  if(found==0u){
    found=shortest(first,last);
    opened=first;
  }
  if(found!=0u && last>max(${SHRUNK}*opened,max(noise,${BLUR})) &&
     !(last<=${FALLING}*opened && fit.y<=${FITTED})){
    if(n+span<=limit){
      pending=found;
      eventAt=n+span;
      return 0u;
    }
    if(last>${SHRINKING}*opened && !(last<opened && fit.y<=${PRECISE})){return 0u;}
  }
  return found;
}
// 印の選び直しも候補の更新も起きず、follow を呼ばなくても結果が変わらない反復かを調べる。
fn quiet(z:vec2f,low:vec2f,plain:bool,n:u32,limit:u32)->bool{
  let gap=between(vec4f(z,low),mark);
  return (n!=eventAt) & (n<nextMark) & ((markAt==0u) | (max(abs(gap.x),abs(gap.y))>=${CLOSER}*closest)) & (blurred | !plain);
}
fn follow(z:vec2f,high:vec2f,low:vec2f,plain:bool,c:vec2f,n:u32,limit:u32)->u32{
  let here=vec4f(high,low);
  // 単精度だけで進めた軌道は、周期が見つからなくても組の精度で調べ直す。
  blurred=blurred || plain;
  if(n==eventAt){
    noise=max(noise,roundoff(low,plain));
    if(measured(here)){
      ${residual === null ? 'let found=judge(n,limit);' : `var found=judge(n,limit);
      if(found!=0u && !staysOff()){
        // 根へ収束する可能性が残る軌道は、周期とせずに反復を続ける。
        blurred=true;
        found=0u;
      }`}
      ${paired ? `if(found==${unknown}u){
        // 参照との差分に桁が足りない点は、組の精度の絶対座標で続きを進めて確かめる。
        doubted=vec4f(high.x,low.x,high.y,low.y);
        doubtedAt=n;
        doubtedLag=checked;
        doubt=DURING;
      }else ` : ''}if(found!=0u){return found;}
    }
  }
  if(markAt>0u){
    let gap=between(here,mark);
    let size=max(abs(gap.x),abs(gap.y));
    if(size<${CLOSER}*closest){closest=select(size,0.0,size<=markBlur);lag=n-markAt;lagNoise=markNoise+roundoff(low,plain);}
  }
  if(n>=nextMark){
    if(eventAt==IDLE && lag>0u && closest<${NEAR}){
      let room=(limit-n)/(${LAPS}u*lag);
      if(room>0u){begin(here,n,room,roundoff(low,plain));}
    }
    mark=here;
    markAt=n;
    markNoise=roundoff(low,plain);
    markBlur=0.0;
    nextMark=2u*n;
    closest=1e9;
    lag=0u;
  }
  return 0u;
}
fn roundoff(low:vec2f,plain:bool)->f32{return ${FLOOR}+0x1p-22*length(low)+select(0.0,0x1p-20,plain);}
// 十分に近づいたのに縮み方を確かめられなかった候補だけを、軌道全体を比べる CPU で確かめる。
// CPU は末尾の数周のすべての差が許容差に収まることを求める。印がその範囲にあれば、印での差だけで不合格と分かる。
fn tailPeriod(lap:u32)->u32{
  let limit=u32(params[12]);
  let reach=select(${loose},${tolerance * 1.1}+lagNoise,markAt+${repeats}u*lag>limit);
  return select(1u,${unknown}u,blurred || (lag>0u && closest<=reach && ${repeats}u*lag<=limit+1u));
}
${paired ? `// 調べ直しを待つ候補と、その始めの点。retest は展開すると大きいので、呼び出しを描画の一か所にまとめる。
const DURING=1u;
const FINAL=2u;
const LAST=3u;
var<private> doubt:u32;
var<private> doubted:vec4f;
var<private> doubtedAt:u32;
var<private> doubtedLag:u32;
var<private> otherLag:u32;
fn apartBy(a:vec4f,b:vec4f)->f32{
  // 有限でない値の比較は、GPU によっては真になる。
  if(!(max(abs(a.x),abs(a.z))<1e20)){return 1e20;}
  return length(parted(a.xz-b.xz)+parted(a.yw-b.yw));
}
// 決まらなかった候補を、その点から組の精度の絶対座標で続きを進めて判定し直す。軌道は保存しない。
// 参照との差分より桁が多く、進めた分だけ差も縮むので、軌道全体を CPU で比べ直さずに決まる。
// 反復計算は展開すると大きいので、三つの段階（一周、残りの周の確認、縮み方の計測）で同じ一か所を使う。
fn retest(start:vec4f,first:u32,longest:u32)->u32{
  if(longest==0u){return 0u;}
  holdPair();
  var candidate=longest;
  var here=start;
  var back=start;
  // 約数の間隔の点が、始めの点からすべて離れているか。
  var single=true;
  var stage=0u;
  var k=0u;
  var n=first;
  let kept=lag;
  var found=0u;
  loop{
    here=pairNext(here);
    k++;
    if(stage==0u){
      let gap=apartBy(here,start);
      if(k<candidate){
        if(candidate%k!=0u){continue;}
        if(gap>${BLUR}){
          if(gap<${NEAR}){single=false;}
          continue;
        }
        // 途中でほぼ同じ点へ戻るなら、候補は周期の倍数だった。
        candidate=k;
      }
      // 一周しても近くへ戻らない候補は続けない。
      if(!(gap<${NEAR})){return 0u;}
      if(single && gap<=${tolerance}){
        // 短い周期と紛れない候補は、CPU と同じく ${repeats} 周のすべての差が許容差に収まれば確定する。
        stage=1u;
        k=0u;
        continue;
      }
    }else if(stage==1u){
      // 二つの点を交互に進める。
      let moved=here;
      here=back;
      back=moved;
      if((k&1u)==1u){continue;}
      if(apartBy(here,back)<=${tolerance}){
        if(k<2u*(${repeats - 1}u*candidate-1u)){continue;}
        return candidate+1u;
      }
    }else{
      n++;
      if(n!=eventAt || !measured(here.xzyw)){continue;}
      if(stuck(here)){break;}
      let last=length(between(laps[${LAPS}],laps[${LAPS - 1}]));
      let before=length(between(laps[${LAPS - 1}],laps[${LAPS - 2}]));
      for(var again=0u;again<2u && found==0u;again++){
        if(again==1u){
          if(pending!=0u || max(last,before)>${BLUR / MARGIN}){break;}
          // 差が縮まなくなった大きさを、この式の計算に残る丸めとみなす。
          noise=${MARGIN}.0*max(last,before);
        }
        found=judge(n,base+${LAPS_LIMIT}u*span);
      }
      if(pending!=0u){continue;}
      if(found!=0u || stage==3u || !(last<0.5*length(between(laps[1],laps[0])))){break;}
      stage=3u;
      begin(here.xzyw,n,n,${FLOOR});
      continue;
    }
    stage=2u;
    lag=candidate;
    here=start;
    begin(here.xzyw,n,n,${FLOOR});
  }
  lag=kept;
  return select(found,0u,found==${unknown}u);
}
// 反復を終えても決まらない標本は、末尾の候補、途中で調べた候補の順に調べ直す。
fn doubtTail(z:vec4f){
  doubted=z;
  doubtedAt=u32(params[12]);
  doubtedLag=lag;
  otherLag=select(checked,0u,checked==lag);
  doubt=FINAL;
}
// 待っている候補を調べる。周期に 1 を足した値、周期なしなら 1、途中の点で決まらず軌道を続ける場合は 0 を返す。
fn resolveDoubt()->u32{
  let found=retest(doubted,doubtedAt,doubtedLag);
  let stage=doubt;
  doubt=0u;
  if(found!=0u){return found;}
  if(stage==DURING){
    blurred=true;
    return 0u;
  }
  if(stage==FINAL && otherLag!=0u){
    doubtedLag=otherLag;
    doubt=LAST;
    return 0u;
  }
  return 1u;
}` : ''}`
