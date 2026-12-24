// 値の巨大なprivate配列渡しを避け、storage arena上のアドレスで多倍長整数を扱う。
export const SCRATCH_SLOTS=160
export function integerShader(precision,limbs,{interleaved=false,runtimePrecision=false}={}) {
  const code= /* wgsl */ `
${runtimePrecision?'var<private> P:u32;var<private> L:u32;var<private> STRIDE:u32;':`const P:u32=${precision}u;const L:u32=${limbs}u;const STRIDE:u32=L+2u;`}
const MASK:u32=65535u;
const DATA_TAG:u32=0x80000000u;
alias B=u32;
alias C=vec2u;
var<private> fault:u32;
var<private> sp:u32;
var<private> scratchStart:u32;
var<private> scratchEnd:u32;
fn fail(k:u32){if(fault==0u||k==2u||k==5u){fault=k;}}
fn readB(a:B,i:u32)->u32{
  if((a&DATA_TAG)!=0u){return data[(a&~DATA_TAG)+i];}return mem[a+i];
}
fn alen(a:B)->u32{return readB(a,0u);}
fn signB(a:B)->u32{return readB(a,1u);}
fn digit(a:B,j:u32)->u32{
  if(j>=alen(a)){return 0u;}return readB(a,2u+j);
}
fn header(a:B,n:u32,s:u32){mem[a]=n;mem[a+1u]=select(s,0u,n==0u);}
fn writeD(a:B,j:u32,d:u32){mem[a+2u+j]=d;}
fn allocB()->B{
  if(sp+STRIDE>scratchEnd){fail(5u);return scratchStart;}
  let a=sp;sp+=STRIDE;header(a,0u,0u);return a;
}
fn copyB(dst:B,src:B){
  if(dst==src){return;}
  // 有効桁数の範囲はここで確定している。各桁での再検査を省く。
  if((src&DATA_TAG)!=0u){
    let a=src&~DATA_TAG;let n=data[a];header(dst,n,data[a+1u]);
    for(var k=0u;k<n;k++){mem[dst+2u+k]=data[a+2u+k];}
  }else{
    let n=mem[src];header(dst,n,mem[src+1u]);
    for(var k=0u;k<n;k++){mem[dst+2u+k]=mem[src+2u+k];}
  }
}
fn cloneB(src:B)->B{let a=allocB();copyB(a,src);return a;}
fn trim(a:B){
  var n=alen(a);loop{if(n==0u||mem[a+1u+n]!=0u){break;}n--;}
  header(a,n,signB(a));
}
fn uintB(v:u32)->B{
  let a=allocB();if(v>MASK){header(a,2u,0u);writeD(a,0u,v&MASK);writeD(a,1u,v>>16u);}
  else if(v!=0u){header(a,1u,0u);writeD(a,0u,v);}return a;
}
fn negB(a:B)->B{let r=cloneB(a);if(alen(r)!=0u){header(r,alen(r),1u-signB(r));}return r;}
fn absB(a:B)->B{let r=cloneB(a);header(r,alen(r),0u);return r;}
fn bitLen(a:B)->u32{let n=alen(a);if(n==0u){return 0u;}return 16u*(n-1u)+32u-countLeadingZeros(digit(a,n-1u));}
fn cmpAbs(a:B,b:B)->i32{
  if(alen(a)!=alen(b)){return select(-1,1,alen(a)>alen(b));}
  var j=alen(a);loop{if(j==0u){break;}j--;let x=readB(a,2u+j);let y=readB(b,2u+j);if(x!=y){return select(-1,1,x>y);}}
  return 0;
}
fn cmp(a:B,b:B)->i32{
  if(signB(a)!=signB(b)){return select(1,-1,signB(a)!=0u);}
  return cmpAbs(a,b)*select(1,-1,signB(a)!=0u);
}
fn powerOfTwo(a:B)->bool{var bits=0u;for(var i=0u;i<alen(a);i++){bits+=countOneBits(digit(a,i));if(bits>1u){return false;}}return bits==1u;}
fn addAbs(a:B,b:B)->B{
  let r=allocB();let n=max(alen(a),alen(b));var carry=0u;
  header(r,n,0u);
  for(var j=0u;j<n;j++){let v=digit(a,j)+digit(b,j)+carry;writeD(r,j,v&MASK);carry=v>>16u;}
  if(carry!=0u){if(n>=L){fail(2u);return r;}writeD(r,n,carry);header(r,n+1u,0u);}
  trim(r);return r;
}
fn subAbs(a:B,b:B)->B{
  let r=allocB();var borrow=0u;header(r,alen(a),0u);
  for(var j=0u;j<alen(a);j++){let v=65536u+digit(a,j)-digit(b,j)-borrow;writeD(r,j,v&MASK);borrow=u32(v<65536u);}
  trim(r);return r;
}
fn addB(a:B,b:B)->B{
  if(alen(a)==0u){return b;}if(alen(b)==0u){return a;}
  var r:B;var sign:u32;
  if(signB(a)==signB(b)){r=addAbs(a,b);sign=signB(a);}
  else if(cmpAbs(a,b)>=0){r=subAbs(a,b);sign=signB(a);}
  else{r=subAbs(b,a);sign=signB(b);}header(r,alen(r),sign);return r;
}
fn subB(a:B,b:B)->B{
  if(alen(b)==0u){return a;}if(alen(a)==0u){return negB(b);}
  let out=allocB();let mark=sp;copyB(out,addB(a,negB(b)));sp=mark;return out;
}
fn shl(a:B,k:u32)->B{
  let r=allocB();let n=alen(a);let w=k/16u;let t=k%16u;
  if(n==0u){return r;}if(w>=L||n>L-w){fail(2u);return r;}
  var carry=0u;for(var j=0u;j<w;j++){writeD(r,j,0u);}
  for(var j=0u;j<n;j++){let v=(readB(a,2u+j)<<t)|carry;writeD(r,j+w,v&MASK);carry=v>>16u;}
  header(r,n+w,signB(a));
  if(carry!=0u){if(alen(r)>=L){fail(2u);return r;}writeD(r,alen(r),carry);header(r,alen(r)+1u,signB(a));}
  return r;
}
fn shrT(a:B,k:u32)->B{
  let r=allocB();let w=k/16u;let t=k%16u;
  if(w>=alen(a)){return r;}header(r,alen(a)-w,signB(a));
  let n=alen(a);for(var j=0u;j<n-w;j++){
    var v=readB(a,2u+j+w)>>t;
    if(t!=0u&&j+w+1u<n){v|=(readB(a,3u+j+w)<<(16u-t))&MASK;}writeD(r,j,v);
  }
  trim(r);return r;
}
fn shrF(a:B,k:u32)->B{
  let out=allocB();let mark=sp;let r=shrT(a,k);copyB(out,r);
  if(signB(a)!=0u&&k!=0u){
    let w=k/16u;let t=k%16u;var lost=false;
    for(var j=0u;j<min(w,alen(a));j++){lost=lost||digit(a,j)!=0u;}
    if(w<alen(a)&&t!=0u){lost=lost||(digit(a,w)&((1u<<t)-1u))!=0u;}
    if(lost){copyB(out,negB(addAbs(r,uintB(1u))));}
  }
  sp=mark;return out;
}
fn mulRaw(a:B,b:B)->B{
  let r=allocB();let n=alen(a);let m=alen(b);
  if(n==0u||m==0u){return r;}if(n+m>L){fail(2u);return r;}
  header(r,n+m,signB(a)^signB(b));
  var firstA=0u;var firstB=0u;
  while(firstA<n&&readB(a,2u+firstA)==0u){firstA++;}
  while(firstB<m&&readB(b,2u+firstB)==0u){firstB++;}
  let start=firstA+firstB;
  for(var k=0u;k<start;k++){writeD(r,k,0u);}
  // 列ごとの積和をu32二語で保持するComba積。各項でのstorage上の積和の読み書きを省く。
  // 下位語の桁上がりを上位語に加えるので基数2^16でも数学的な全積になる。
  var lo=0u;var hi=0u;
  for(var k=start;k<n+m;k++){
    let low=max(firstA,select(0u,k-(m-1u),k>=m-1u));
    let high=min(n-1u,k-firstB);
    if(low<=high){
      for(var i=low;i<=high;i++){
        let product=readB(a,2u+i)*readB(b,2u+k-i);let previous=lo;lo+=product;hi+=u32(lo<previous);
      }
    }
    writeD(r,k,lo&MASK);lo=(lo>>16u)|(hi<<16u);hi>>=16u;
  }
  if(lo!=0u||hi!=0u){fail(3u);}trim(r);return r;
}
fn divSmall(a:B,b:u32)->B{
  let r=allocB();if(b==0u){fail(1u);return r;}
  var rem=0u;var j=alen(a);header(r,j,signB(a));
  loop{if(j==0u){break;}j--;let v=(rem<<16u)|readB(a,2u+j);let q=v/b;writeD(r,j,q);rem=v-q*b;}
  trim(r);return r;
}
// 基数2^16の正規化長除算。作業領域の正規化被除数、除数、商を保存すれば任意の商桁で再開できる。
// 2桁の商推定と積差し引き、過大推定の補正はu32の範囲内で行う。
fn divideStart(a:B,b:B,q:B,u:B,v:B)->u32{
  header(q,0u,0u);
  if(alen(b)==0u){fail(1u);return 0u;}
  if(cmpAbs(a,b)<0){return 0u;}
  let mark=sp;
  if(alen(b)==1u){copyB(q,divSmall(a,digit(b,0u)));header(q,alen(q),signB(a)^signB(b));sp=mark;return 0u;}
  if(powerOfTwo(b)){copyB(q,shrT(a,bitLen(b)-1u));header(q,alen(q),signB(a)^signB(b));sp=mark;return 0u;}
  let n=alen(a);let m=alen(b);
  if(n>=L){fail(2u);return 0u;}
  let shift=countLeadingZeros(digit(b,m-1u))-16u;
  copyB(v,shl(absB(b),shift));copyB(u,shl(absB(a),shift));sp=mark;
  let old=alen(u);header(u,n+1u,0u);for(var k=old;k<=n;k++){writeD(u,k,0u);}
  let count=n-m+1u;
  header(q,count,signB(a)^signB(b));for(var k=0u;k<count;k++){writeD(q,k,0u);}
  return count;
}
fn divideDigit(q:B,u:B,v:B,j:u32){
  let m=alen(v);let top=mem[v+2u+m-1u];
  let hi=mem[u+2u+j+m];let lo=mem[u+2u+j+m-1u];
  let numerator=(hi<<16u)|lo;
  var estimate=min(MASK,numerator/top);var rem=numerator-estimate*top;
  loop{
    if(rem>=65536u||estimate*mem[v+2u+m-2u]<=((rem<<16u)|mem[u+2u+j+m-2u])){break;}
    estimate--;rem+=top;
  }
  var carry=0u;
  for(var k=0u;k<m;k++){
    let p=estimate*mem[v+2u+k]+carry;
    let lower=p&MASK;let d=mem[u+2u+j+k];
    writeD(u,j+k,(d-lower)&MASK);carry=(p>>16u)+u32(d<lower);
  }
  let over=mem[u+2u+j+m]<carry;
  writeD(u,j+m,(mem[u+2u+j+m]-carry)&MASK);
  if(over){
    estimate--;carry=0u;
    for(var k=0u;k<m;k++){
      let t=mem[u+2u+j+k]+mem[v+2u+k]+carry;
      writeD(u,j+k,t&MASK);carry=t>>16u;
    }
    writeD(u,j+m,(mem[u+2u+j+m]+carry)&MASK);
  }
  writeD(q,j,estimate);
}
fn divRaw(a:B,b:B)->B{
  let q=allocB();let mark=sp;let u=allocB();let v=allocB();
  var count=divideStart(a,b,q,u,v);
  loop{if(count==0u||fault!=0u){break;}count--;divideDigit(q,u,v,count);}
  trim(q);sp=mark;return q;
}
fn divU(a:B,b:u32)->B{
  if(b<=MASK){return divSmall(a,b);}let out=allocB();let mark=sp;copyB(out,divRaw(a,uintB(b)));sp=mark;return out;
}
// 有効桁数だけで固定点の一量子未満が証明できる場合、全積を計算しない。
fn belowQuantum(a:B,b:B)->bool{return (alen(a)+alen(b))*16u<=P;}
// 正確に1limbの仮数と二進指数へ分解できる定数係数。負積は右シフト前に符号を付ける。
fn mulDyad(a:B,factor:u32,negative:u32,shift:i32)->B{
  if(factor==0u||alen(a)==0u){return zeroB();}
  if(factor==1u&&shift==0){if(negative==0u){return a;}return negB(a);}
  let out=allocB();let mark=sp;let product=allocB();let n=alen(a);
  header(product,n,signB(a)^negative);var carry=0u;
  for(var j=0u;j<n;j++){let x=readB(a,2u+j)*factor+carry;writeD(product,j,x&MASK);carry=x>>16u;}
  if(carry!=0u){if(n>=L){fail(2u);}else{writeD(product,n,carry);header(product,n+1u,signB(a)^negative);}}
  if(shift>=0){copyB(out,shrF(product,u32(shift)));}else{copyB(out,shl(product,u32(-shift)));}
  sp=mark;return out;
}
fn mulF(a:B,b:B)->B{
  if(a==unitB()){return b;}if(b==unitB()){return a;}
  if(alen(a)==0u||alen(b)==0u){return zeroB();}
  if(belowQuantum(a,b)){
    if(signB(a)!=signB(b)){let one=uintB(1u);header(one,1u,1u);return one;}return zeroB();
  }
  let r=allocB();let mark=sp;copyB(r,shrF(mulRaw(a,b),P));sp=mark;return r;
}
fn mulT(a:B,b:B)->B{
  if(a==unitB()){return b;}if(b==unitB()){return a;}
  if(alen(a)==0u||alen(b)==0u||belowQuantum(a,b)){return zeroB();}
  let r=allocB();let mark=sp;copyB(r,shrT(mulRaw(a,b),P));sp=mark;return r;
}
// 級数の truncateProduct(a,b) / k を合成する。固定点の切捨ては同じ二段階の整数商に等しい。
fn mulTDivU(a:B,b:B,k:u32)->B{
  if(k>MASK||k==0u){return divU(mulT(a,b),k);}
  if(belowQuantum(a,b)){return zeroB();}
  let out=allocB();let mark=sp;let product=mulRaw(a,b);
  let n=alen(product);let w=P/16u;let t=P%16u;
  if(n<=w){sp=mark;return out;}
  header(out,n-w,signB(product));
  var j=n-w;var rem=0u;
  loop{
    if(j==0u){break;}j--;
    var digitValue=readB(product,2u+j+w)>>t;
    if(t!=0u&&j+w+1u<n){digitValue|=(readB(product,3u+j+w)<<(16u-t))&MASK;}
    let value=(rem<<16u)|digitValue;let q=value/k;writeD(out,j,q);rem=value-q*k;
  }
  trim(out);sp=mark;return out;
}
fn divF(a:B,b:B)->B{let r=allocB();let mark=sp;copyB(r,divRaw(shl(a,P),b));sp=mark;return r;}
fn integer(v:u32)->B{return shl(uintB(v),P);}
fn zeroB()->B{return getConst(23u);}
fn unitB()->B{return getConst(0u);}
fn scalar(v:B)->C{return C(v,zeroB());}
fn czero()->C{return scalar(zeroB());}
fn cone()->C{return scalar(unitB());}
fn cAlloc()->C{return C(allocB(),allocB());}
fn copyC(dst:C,src:C){copyB(dst.x,src.x);copyB(dst.y,src.y);}
fn cadd(a:C,b:C)->C{return C(addB(a.x,b.x),addB(a.y,b.y));}
fn csub(a:C,b:C)->C{return C(subB(a.x,b.x),subB(a.y,b.y));}
fn cneg(a:C)->C{return C(negB(a.x),negB(a.y));}
fn cmul(a:C,b:C)->C{
  // 実数係数・純虚数係数の零積を省く。各成分の固定点積の丸めは維持する。
  if(alen(b.y)==0u){return C(mulF(a.x,b.x),mulF(a.y,b.x));}
  if(alen(a.y)==0u){return C(mulF(a.x,b.x),mulF(a.x,b.y));}
  let out=cAlloc();let mark=sp;
  copyB(out.x,subB(mulF(a.x,b.x),mulF(a.y,b.y)));sp=mark;
  copyB(out.y,addB(mulF(a.x,b.y),mulF(a.y,b.x)));sp=mark;
  return out;
}
fn csquare(a:C)->C{
  let out=cAlloc();let mark=sp;let xy=mulF(a.x,a.y);
  copyB(out.x,subB(mulF(a.x,a.x),mulF(a.y,a.y)));copyB(out.y,addB(xy,xy));sp=mark;return out;
}
fn rawNorm(a:C)->B{let r=allocB();let mark=sp;copyB(r,addAbs(mulRaw(a.x,a.x),mulRaw(a.y,a.y)));sp=mark;return r;}
fn cnorm(a:C)->B{let r=allocB();let mark=sp;copyB(r,addB(mulF(a.x,a.x),mulF(a.y,a.y)));sp=mark;return r;}
fn canDivideAxis(axis:B,guarded:bool)->bool{
  if(alen(axis)==0u){return false;}
  if(!guarded||cmpAbs(axis,unitB())>=0){return true;}
  let mark=sp;let safe=cmpAbs(mulRaw(axis,axis),getConst(3u))>=0;sp=mark;return safe;
}
fn cdiv(a:C,b:C,guarded:bool)->C{
  // 実軸/虚軸の分母でguardが作動しない時は共通因子を除いた厳密な整数商にする。
  if(alen(b.y)==0u&&canDivideAxis(b.x,guarded)){return C(divF(a.x,b.x),divF(a.y,b.x));}
  if(alen(b.x)==0u&&canDivideAxis(b.y,guarded)){return C(divF(a.y,b.y),divF(negB(a.x),b.y));}
  let out=cAlloc();let mark=sp;var d=rawNorm(b);
  if(guarded){let minD=getConst(3u);if(cmpAbs(d,minD)<0){d=minD;}}
  let temp=sp;copyB(out.x,divF(addB(mulRaw(a.x,b.x),mulRaw(a.y,b.y)),d));sp=temp;
  copyB(out.y,divF(subB(mulRaw(a.y,b.x),mulRaw(a.x,b.y)),d));sp=mark;return out;
}
fn check(v:C)->C{
  let bound=2u*P+1024u;let x=bitLen(v.x);let y=bitLen(v.y);
  if(x>bound+1u||y>bound+1u||(x==bound+1u&&!powerOfTwo(v.x))||(y==bound+1u&&!powerOfTwo(v.y))){fail(1u);}return v;
}
fn equals(a:B,b:B)->bool{return cmp(a,b)==0;}
fn lowU(a:B)->u32{return digit(a,0u)|(digit(a,1u)<<16u);}
fn sqrtRaw(v:B)->B{
  if(alen(v)==0u){return v;}if(signB(v)!=0u){fail(1u);return zeroB();}
  let root=allocB();let mark=sp;copyB(root,shl(uintB(1u),(bitLen(v)+1u)/2u));sp=mark;
  loop{if(fault!=0u){break;}let next=shrT(addAbs(root,divRaw(v,root)),1u);
    if(cmpAbs(next,root)>=0){break;}copyB(root,next);sp=mark;}
  sp=mark;return root;
}
fn magnitude(a:C)->B{
  if(alen(a.x)==0u){return absB(a.y);}if(alen(a.y)==0u){return absB(a.x);}
  let out=allocB();let mark=sp;copyB(out,sqrtRaw(rawNorm(a)));sp=mark;return out;
}
fn modulo(a:B,b:B)->B{
  if(alen(b)==0u){return zeroB();}let out=allocB();let mark=sp;
  var q=divRaw(a,b);let remainder=subB(a,mulRaw(q,b));
  if(alen(remainder)!=0u&&signB(a)!=signB(b)){q=subB(q,uintB(1u));}
  copyB(out,subB(a,mulRaw(q,b)));sp=mark;return out;
}
fn fold(a:B,b:B)->B{
  let out=allocB();let mark=sp;let r=absB(b);let two=addAbs(r,r);
  if(cmp(a,r)>0){copyB(out,subB(two,a));}else if(cmp(a,negB(r))<0){copyB(out,subB(negB(two),a));}else{copyB(out,a);}
  sp=mark;return out;
}
fn boundedSigned(a:B)->i32{
  if(bitLen(a)>30u){return select(2147483647,-2147483647,signB(a)!=0u);}return i32(lowU(a))*select(1,-1,signB(a)!=0u);
}
fn shiftSigned(a:B,e:i32)->B{if(e>=0){return shl(a,u32(e));}return shrF(a,u32(-e));}
// 元の固定小数点CPUと同じ項の評価順・ゼロ方向の積・整数除算を維持する。
fn series(a:B,alternating:bool)->B{
  let sum=cloneB(a);let mark=sp;let term=cloneB(a);var ratio=mulF(a,a);if(alternating){ratio=negB(ratio);}
  let temp=sp;
  for(var k=3u;fault==0u;k+=2u){
    if(bitLen(term)<=1u){break;}
    copyB(term,mulT(term,ratio));copyB(sum,addB(sum,divU(term,k)));sp=temp;
  }
  sp=mark;return sum;
}
fn logB(a:B)->B{
  if(equals(a,unitB())){return zeroB();}if(alen(a)==0u||signB(a)!=0u){fail(1u);return zeroB();}
  let out=allocB();let mark=sp;let e=i32(bitLen(a))-1-i32(P);var v=a;
  if(e>=0){v=shrT(a,u32(e));}else{v=shl(a,u32(-e));}
  let d=divF(subB(v,unitB()),addB(v,unitB()));
  var eb=uintB(u32(abs(e)));if(e<0){eb=negB(eb);}
  copyB(out,addB(shl(series(d,false),1u),mulRaw(eb,getConst(2u))));sp=mark;return out;
}
fn expB(a:B)->B{
  if(alen(a)==0u){return unitB();}
  let out=allocB();let mark=sp;let ln2=getConst(2u);let q=divRaw(a,ln2);let e=boundedSigned(q);
  if(e>i32(P)+1024){fail(1u);sp=mark;return out;}if(e< -i32(P)-1){sp=mark;return out;}
  let r=subB(a,mulRaw(q,ln2));let term=cloneB(unitB());let sum=cloneB(term);let temp=sp;
  for(var k=1u;alen(term)!=0u&&fault==0u;k++){copyB(term,mulTDivU(term,r,k));copyB(sum,addB(sum,term));sp=temp;}
  copyB(out,shiftSigned(sum,e));sp=mark;return out;
}
fn hyper(a:B)->C{
  if(alen(a)==0u){return C(unitB(),zeroB());}
  let out=cAlloc();let mark=sp;let ln2=getConst(2u);let q=divRaw(a,ln2);let e=boundedSigned(q);
  if(abs(e)>i32(P)+1024){fail(1u);sp=mark;return out;}
  let r=subB(a,mulRaw(q,ln2));let term=cloneB(unitB());let even=cloneB(term);let odd=allocB();let temp=sp;
  for(var k=1u;alen(term)!=0u&&fault==0u;k++){
    copyB(term,mulTDivU(term,r,k));let dst=select(even,odd,(k&1u)!=0u);copyB(dst,addB(dst,term));sp=temp;
  }
  var a1=zeroB();var b1=zeroB();
  if(e>=-i32(P)-1){a1=shiftSigned(addB(even,odd),e);}if(e<=i32(P)+1){b1=shiftSigned(subB(even,odd),-e);}
  copyB(out.x,shrT(addB(a1,b1),1u));copyB(out.y,shrT(subB(a1,b1),1u));sp=mark;return out;
}
fn sincos(a:B)->C{
  if(alen(a)==0u){return C(unitB(),zeroB());}
  let out=cAlloc();let mark=sp;let half=shrT(getConst(1u),1u);let turns=divRaw(a,half);
  let r=subB(a,mulRaw(turns,half));let quadrant=(select(digit(turns,0u),0u-digit(turns,0u),signB(turns)!=0u)&3u);
  let si=cloneB(r);let co=cloneB(unitB());let term=cloneB(r);let temp=sp;
  for(var k=2u;alen(term)!=0u&&fault==0u;k++){
    copyB(term,mulTDivU(term,r,k));var v=term;if((k&2u)!=0u){v=negB(v);}
    let dst=select(co,si,(k&1u)!=0u);copyB(dst,addB(dst,v));sp=temp;
  }
  switch quadrant{case 1u:{copyC(out,C(negB(si),co));}case 2u:{copyC(out,C(negB(co),negB(si)));}case 3u:{copyC(out,C(si,negB(co)));}default:{copyC(out,C(co,si));}}
  sp=mark;return out;
}
fn polar(r:B,a:B)->C{let out=cAlloc();let mark=sp;let sc=sincos(a);copyC(out,C(mulF(r,sc.x),mulF(r,sc.y)));sp=mark;return out;}
fn cexp(a:C)->C{let out=cAlloc();let mark=sp;copyC(out,polar(expB(a.x),a.y));sp=mark;return out;}
fn arg(a:C)->B{
  let pi=getConst(1u);
  if(alen(a.y)==0u){return select(zeroB(),pi,signB(a.x)!=0u);}
  if(alen(a.x)==0u){let v=shrT(pi,1u);if(signB(a.y)!=0u){return negB(v);}return v;}
  let out=allocB();let mark=sp;
  let t=divF(absB(a.y),addB(absB(a.x),magnitude(a)));
  let root=sqrtRaw(shl(addB(unitB(),mulF(t,t)),P));
  var v=shl(series(divF(t,addB(unitB(),root)),true),2u);
  if(signB(a.x)!=0u){v=subB(pi,v);}if(signB(a.y)!=0u){v=negB(v);}
  copyB(out,v);sp=mark;return out;
}
fn clog(a:C)->C{let out=cAlloc();let mark=sp;copyB(out.x,logB(magnitude(a)));sp=mark;copyB(out.y,arg(a));sp=mark;return out;}
fn csqrt(a:C)->C{let out=cAlloc();let mark=sp;copyC(out,polar(sqrtRaw(shl(magnitude(a),P)),shrT(arg(a),1u)));sp=mark;return out;}
fn catansqrt(a:C)->C{
  let out=cAlloc();let mark=sp;var v=a;if(signB(v.x)!=0u){v=cneg(v);}
  copyC(out,polar(sqrtRaw(shl(magnitude(a),P)),shrT(arg(v),1u)));sp=mark;return out;
}
fn trig(a:C,kind:u32)->C{
  let out=cAlloc();let mark=sp;var p:C;var q:C;
  if(kind>=3u){let sc=sincos(a.y);let h=hyper(a.x);p=C(mulF(sc.x,h.y),mulF(sc.y,h.x));q=C(mulF(sc.x,h.x),mulF(sc.y,h.y));}
  else{let sc=sincos(a.x);let h=hyper(a.y);p=C(mulF(sc.y,h.x),mulF(sc.x,h.y));q=C(mulF(sc.x,h.x),mulF(sc.y,negB(h.y)));}
  switch kind%3u{case 0u:{copyC(out,p);}case 1u:{copyC(out,q);}default:{copyC(out,cdiv(p,q,true));}}
  sp=mark;return out;
}
fn cpowInteger(a:C,n:B,guarded:bool)->C{
  let out=cAlloc();let mark=sp;let result=cAlloc();copyC(result,cone());let z=cAlloc();copyC(z,a);
  let temp=sp;var k=lowU(n);
  loop{if(k==0u||fault!=0u){break;}if((k&1u)!=0u){copyC(result,check(cmul(result,z)));sp=temp;}k>>=1u;if(k>0u){copyC(z,check(cmul(z,z)));sp=temp;}}
  if(signB(n)!=0u){copyC(out,cdiv(cone(),result,guarded));}else{copyC(out,result);}sp=mark;return out;
}
fn cpow(a:C,b:C,guarded:bool)->C{
  let out=cAlloc();let mark=sp;let n=shrT(b.x,P);
  if(alen(b.y)==0u&&equals(shl(n,P),b.x)&&bitLen(n)<=25u&&lowU(n)<=16777216u){copyC(out,cpowInteger(a,n,guarded));}
  else if(alen(a.x)==0u&&alen(a.y)==0u){if(alen(b.y)==0u&&signB(b.x)!=0u){fail(1u);}}
  else{copyC(out,cexp(cmul(b,clog(a))));}
  sp=mark;return out;
}
`
  // 同じ論理桁を隣の標本と隣接させる。各標本専用領域の論理アドレスからの変換は
  // 事前に設定した基準を引くだけで、内側の除算は不要。並列ζの共有arenaへは適用しない。
  return interleaved?code.replace(/mem\[([^\]]+)\]/g,'mem[memAddress($1)]')+`
var<private> laneMemoryBase:u32;
var<private> laneMemoryCount:u32;
var<private> laneMemoryIndex:u32;
fn memAddress(address:u32)->u32{return (address-laneMemoryBase)*laneMemoryCount+laneMemoryIndex;}
`:code
}
