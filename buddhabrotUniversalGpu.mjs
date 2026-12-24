// ユーザー式から型付き命令を生成し、GPUで固定点演算・軌道・投影を実行する。
// 通常の高速経路は維持し、実験指定または実際のCPU補正負荷に応じて未確定標本だけに使用する。
import { getParsedIteration, getQuadraticOrbitVariant } from './customFunctionParser.mjs'
import { isParameterOnlyAst, parseExprFromString } from './wgslCompiler.mjs'
import { fixedSpecialCoefficients } from './customFixedFormula.mjs'
import { fixedMath } from './customFixedMath.mjs'
import { fromJSON } from './fxp.mjs'
import { coordinateMask } from './sharedCalculations.mjs'
import { FORMULA_FORMS, FORMULA_QUADRATURE, FORMULA_QUADRATURE_24 } from './formulaForms.mjs'
import { getBuddhabrotProjection } from './buddhabrotProjection.mjs'
import { integerShader, SCRATCH_SLOTS } from './buddhabrotUniversalGpuIntegers.mjs'

const OP = Object.fromEntries('CONST COPY TUPLE REAL IMAG NEG ADD SUB MUL DIV SQUARE POWINT POWER CONJ FOLD ABS ABS2 ARG BOXFOLD FRAC MOD ROTATE EXP LOG LOG10 SQRT ATANSQRT SIN COS TAN SINH COSH TANH AT DELAY JLT JMP BUDGET RET QUAD JLE JEQ INDEX LIMIT SPEND TABLE FAIL DIVINT MULDIV FLOORABS ZSUM ZTAIL DIVSMALL JVALID ITERCONST SCALE JITER'.split(' ').map((name,i)=>[name,i+1]))
const HEADER=24
const BASE_CONSTANTS=26
const operations = {
  complexAdd:'ADD',complexSubtract:'SUB',complexMultiply:'MUL',complexDivide:'DIV',
  convergenceDivide:'DIV',complexConj:'CONJ',complexFold:'FOLD',complexAbs:'ABS',
  complexAbs2:'ABS2',complexArg:'ARG',complexRe:'REAL',complexIm:'IMAG',
  complexBoxFold:'BOXFOLD',complexFract:'FRAC',complexMod:'MOD',complexRotate:'ROTATE',
  complexExp:'EXP',complexLog:'LOG',complexLog10:'LOG10',complexSqrt:'SQRT',complexAtanSqrt:'ATANSQRT',
  complexZAt:'AT',complexZDelay:'DELAY',
}
const scalarOps=new Set(['REAL','IMAG','ABS','ABS2','ARG','AT','DELAY'])
const trigNames=['complexSin','complexCos','complexTan','complexSinh','complexCosh','complexTanh']
const trigOpcodes=['SIN','COS','TAN','SINH','COSH','TANH']
const scalarTrig={'Math.sin':0,'Math.cos':1,'Math.sinh':3,'Math.cosh':4}
function isReal(node) {
  if(['number','unary','binary'].includes(node.type))return true
  if(node.type==='ident')return ['Math.PI','Math.E','zReal','zImag','cReal','cImag','iterIndex'].includes(node.name)
  return node.type==='call'&&(['complexRe','complexIm','complexAbs','complexAbs2','complexArg','abs','Math.exp'].includes(node.name)||node.name in scalarTrig)
}

// 分岐・ループを含む命令CFGから生存集合を求め、一時レジスタのstorageスロットを再利用する。
// z,c,n、局所変数、各entryの戻り値は別entryや反復状態から読まれるので専用スロットとする。
function compactUniversalRegisters(words,registers,locals,binding){
  const pinned=new Set([0,1,2,...locals]);if(binding!==0xffffffff)pinned.add(binding)
  const names=Object.fromEntries(Object.entries(OP).map(([name,id])=>[id,name]))
  const branch=new Set(['JLT','JLE','JEQ','JVALID','JITER'])
  const unary=new Set('COPY REAL IMAG NEG SQUARE CONJ FOLD ABS ABS2 ARG FRAC EXP LOG LOG10 SQRT ATANSQRT SIN COS TAN SINH COSH TANH AT DELAY INDEX TABLE FLOORABS DIVSMALL JVALID SCALE'.split(' '))
  const control=new Set(['RET','FAIL','JMP','JLT','JLE','JEQ','JVALID','JITER','BUDGET','LIMIT','SPEND'])
  const immediate=new Set(['CONST','ITERCONST','JITER','FAIL','JMP','BUDGET'])
  const count=words.length/5,records=[]
  for(let pc=0;pc<count;pc++){
    const [op,dst,a,b,flags]=words.slice(pc*5,pc*5+5),name=names[op]
    const useA=!immediate.has(name),useB=useA&&!unary.has(name)&&!['RET','LIMIT','SPEND'].includes(name)
    const uses=useA?[a]:[];if(useB)uses.push(b);if(name==='MULDIV')uses.push(flags>>2)
    if(name==='RET')pinned.add(a)
    const def=control.has(name)?null:dst
    const next=pc+1<count?[pc+1]:[]
    const successors=name==='RET'||name==='FAIL'?[]:name==='JMP'?[flags]:branch.has(name)?[...next,flags]:next
    records.push({name,useA,useB,uses,def,successors,in:new Set(),out:new Set()})
  }
  let changed
  do{
    changed=false
    for(let i=records.length-1;i>=0;i--){
      const r=records[i],out=new Set()
      for(const successor of r.successors){if(records[successor])for(const v of records[successor].in)out.add(v)}
      const input=new Set(out);if(r.def!==null)input.delete(r.def);for(const v of r.uses)input.add(v)
      if(input.size!==r.in.size||[...input].some(v=>!r.in.has(v)))changed=true
      r.in=input;r.out=out
    }
  }while(changed)
  const edges=Array.from({length:registers},()=>new Set())
  for(const r of records){
    // 同一命令の入力/出力も別スロットにし、複素成分のコピー順で上書きしない。
    const live=[...new Set([...r.in,...r.out,...r.uses,...(r.def===null?[]:[r.def])])].filter(v=>!pinned.has(v))
    for(let i=0;i<live.length;i++)for(let j=i+1;j<live.length;j++){edges[live[i]].add(live[j]);edges[live[j]].add(live[i])}
  }
  const physical=Array(registers).fill(-1);let used=0
  for(const v of pinned)physical[v]=used++
  const base=used
  const order=Array.from({length:registers},(_,i)=>i).filter(i=>!pinned.has(i)).sort((a,b)=>edges[b].size-edges[a].size)
  for(const v of order){
    const occupied=new Set([...edges[v]].map(i=>physical[i]))
    let color=base;while(occupied.has(color))color++
    physical[v]=color;used=Math.max(used,color+1)
  }
  const output=Uint32Array.from(words)
  records.forEach((r,i)=>{
    const k=i*5
    if(r.def!==null)output[k+1]=physical[r.def]
    if(r.useA)output[k+2]=physical[output[k+2]]
    if(r.useB)output[k+3]=physical[output[k+3]]
    if(r.name==='MULDIV')output[k+4]=(physical[output[k+4]>>2]<<2)|(output[k+4]&3)
  })
  return {words:output,registers:used,binding:binding===0xffffffff?binding:physical[binding]}
}
export function compileUniversalProgram(formula,math,constants,quadratic,{parallelZeta=true,fuseZetaTail=Number(math.bits)<=2048,compactRegisters=true,memoInvariant=true,iterationCount=0}={}) {
  const parsed=getParsedIteration(formula), words=[],used=new Set(),locals=new Map()
  let registers=3 // z, c, n
  let historyFull=false,historyDelay=0,usesIndex=false
  const memoRegisters=[],memoSlots=new Map();let insideMemo=false
  const reg=()=>registers++
  function instruction(name,dst=0,a=0,b=0,aux=0) {
    if(!OP[name])throw new Error('Unsupported prototype opcode: '+name)
    used.add(name)
    const pc=words.length/5
    words.push(OP[name],dst,a,b,aux)
    return pc
  }
  const emit=(name,a=0,b=0,aux=0)=>{const dst=reg();instruction(name,dst,a,b,aux);return dst}
  const patch=(pc,target)=>words[pc*5+4]=target
  const pc=()=>words.length/5
  const literal=value=>{const index=constants.length;constants.push(value);return emit('CONST',index)}
  function local(slot) {
    if(!locals.has(slot))locals.set(slot,reg())
    return locals.get(slot)
  }
  function slot(n) {
    const value=Number(n?.items?.[0]?.value)
    if(!Number.isSafeInteger(value)||value<0)throw Error('Invalid local slot')
    return value
  }
  function compileLoop(name,a,forms){
    const slots=a.slice(0,FORMULA_FORMS[name][0]).map(n=>local(slot(n)))
    const args=a.slice(slots.length),body=args.at(-1)
    const zero=emit('CONST',23),one=emit('CONST',0)
    const copy=(dst,src)=>instruction('COPY',dst,src)
    const address=(r)=>emit('COPY',r)
    const add=(x,y,check=0)=>emit('ADD',x,y,check)
    const sub=(x,y,check=0)=>emit('SUB',x,y,check)
    const mul=(x,y,check=0)=>emit('MUL',x,y,check)
    const div=(x,y)=>emit('DIV',x,y)
    const first=address(compile(args[0],forms)),second=address(compile(args[1],forms))
    const range=name==='sum'||name==='prod',iterate=name==='iterate'||name==='iterateuntil'
    let start=zero,count
    if(range){
      start=emit('INDEX',first);count=emit('INDEX',second)
      count=add(sub(count,start),one)
      const positive=instruction('JLE',0,zero,count)
      copy(count,zero);patch(positive,pc())
    }else count=emit('INDEX',name==='integral'?compile(args[2],forms):name==='series'?second:first)
    instruction('LIMIT',0,count)
    if(name==='integral'){
      const points=emit('INDEX',compile(args[3],forms)),four=literal(math.integer(4)),twentyFour=literal(math.integer(24))
      const offset=address(four)
      const small=instruction('JEQ',0,points,four),large=instruction('JEQ',0,points,twentyFour)
      instruction('FAIL')
      patch(small,pc());copy(offset,zero);patch(large,pc())
      const valid=instruction('JLT',0,zero,count);instruction('FAIL');patch(valid,pc())
      instruction('SPEND',0,mul(count,points))
      const step=div(sub(second,first),count),sum=address(zero),k=address(zero),j=address(zero)
      const nodeBase=constants.length;for(const [node]of [...FORMULA_QUADRATURE,...FORMULA_QUADRATURE_24])constants.push(math.literal(node))
      const weightBase=constants.length;for(const [,weight]of [...FORMULA_QUADRATURE,...FORMULA_QUADRATURE_24])constants.push(math.literal(weight))
      const outer=pc(),exit=instruction('JLE',0,count,k)
      copy(j,zero)
      const inner=pc(),innerExit=instruction('JLE',0,points,j)
      const tableIndex=add(j,offset)
      const node=emit('TABLE',tableIndex,nodeBase,28*4),weight=emit('TABLE',tableIndex,weightBase,28*4)
      copy(slots[0],add(first,mul(step,add(k,node))))
      copy(sum,add(sum,mul(compile(body,forms),weight)))
      copy(j,add(j,one));instruction('JMP',0,0,0,inner);patch(innerExit,pc())
      copy(k,add(k,one));instruction('JMP',0,0,0,outer);patch(exit,pc())
      return mul(sum,step)
    }
    instruction('SPEND',0,count)
    const term=address(name==='seriesslope'?second:one)
    const result=address(iterate?second:name==='sum'?zero:name==='seriesslope'?compile(args[2],forms):one)
    const slope=address(result)
    const tolerance=name==='iterateuntil'?emit('ABS',compile(args[2],forms)):null
    const k=address(zero),loop=pc(),exit=instruction('JLE',0,count,k)
    copy(slots[0],add(add(k,start),range||iterate?zero:one))
    if(iterate)copy(slots[1],result)
    const value=compile(body,forms)
    let early
    if(iterate){
      const previous=address(result);copy(result,value)
      if(tolerance!==null){
        const delta=emit('ABS',sub(result,previous)),threshold=mul(tolerance,add(one,emit('ABS',result)))
        early=instruction('JLE',0,delta,threshold)
      }
    }else if(name==='series'){
      copy(term,mul(mul(term,first),value,1));copy(result,add(result,term))
    }else if(name==='seriesslope'){
      const ratio=compile(args[3],forms)
      copy(slope,add(mul(slope,ratio),mul(term,value),1));copy(term,mul(term,ratio,1));copy(result,add(result,slope))
    }else copy(result,name==='sum'?add(result,value):mul(result,value,1))
    copy(k,add(k,one));instruction('JMP',0,0,0,loop)
    patch(exit,pc());if(early!==undefined)patch(early,pc())
    return result
  }
  // CPUと同じ係数生成を共有する。標本別の特殊関数値は入力には含めない。
  let specialTables
  function tables(needZeta){
    if(!specialTables){
      const {order,coefficients}=fixedSpecialCoefficients(math)
      const addTable=values=>{const base=constants.length;for(const v of values)constants.push(v);return base}
      specialTables={order,addTable,coefs:coefficients,gamma:addTable(coefficients.map(x=>x.gamma)),
        logTwoPi:math.log(2n*math.pi())}
    }
    const t=specialTables
    if(needZeta&&t.logs===undefined){
      // (x*b)/d の整数商はb,dの厳密な最大公約数による約分で変わらない。
      function gcd(a,b){a=math.abs(a);while(b){const r=a%b;a=b;b=r;}return a;}
      const reduced=t.coefs.map(({bernoulli,divisor})=>{const g=gcd(bernoulli,divisor);return [bernoulli/g,divisor/g]})
      t.bernoulli=t.addTable(reduced.map(x=>x[0]))
      t.divisor=t.addTable(reduced.map(x=>x[1]))
      // 正確な整数対数を全標本で共有。項の指数・三角関数評価はGPUのみ。
      t.logs=t.addTable([0n,...Array.from({length:2048},(_,i)=>-math.log(math.integer(i+1)))])
    }
    return t
  }
  function specialArithmetic(){
    const zero=emit('CONST',23),one=emit('CONST',0),half=literal(math.unit/2n)
    const copy=(dst,src)=>instruction('COPY',dst,src)
    const save=src=>emit('COPY',src)
    const add=(a,b)=>emit('ADD',a,b),sub=(a,b)=>emit('SUB',a,b),mul=(a,b)=>emit('MUL',a,b),div=(a,b)=>emit('DIV',a,b)
    return {zero,one,half,copy,save,add,sub,mul,div,int:n=>literal(math.integer(n))}
  }
  function gamma(source){
    const {zero,one,copy,save,sub,mul,div}=specialArithmetic()
    const z=save(source),reflect=save(zero),sine=save(zero)
    // 反射時は先にsinを評価し、正実部のGammaへ進む。
    const positive=instruction('JLE',0,zero,z)
    copy(reflect,one);copy(sine,emit('SIN',mul(z,emit('CONST',1))));copy(z,sub(one,z));patch(positive,pc())
    const result=save(emit('EXP',logGamma(z)))
    const noReflect=instruction('JEQ',0,reflect,zero)
    copy(result,div(emit('CONST',1),mul(sine,result)));patch(noReflect,pc())
    return result
  }
  // 実部が 0 以上の点で使う。
  function logGamma(source){
    const t=tables(false),{zero,one,half,copy,save,add,sub,mul,div,int}=specialArithmetic()
    const z=save(source),scale=save(one)
    const order=int(t.order),loop=pc(),exit=instruction('JLE',0,order,z)
    copy(scale,mul(scale,z));copy(z,add(z,one));instruction('JMP',0,0,0,loop);patch(exit,pc())
    const value=add(sub(mul(sub(z,half),emit('LOG',z)),z),literal(t.logTwoPi/2n))
    const correction=save(zero),square=mul(z,z),k=save(int(t.order-1)),negative=pc()
    const end=instruction('JLT',0,k,zero)
    copy(correction,add(emit('TABLE',k,t.gamma,4*t.order),div(correction,square)))
    copy(k,sub(k,one));instruction('JMP',0,0,0,negative);patch(end,pc())
    return sub(add(value,div(correction,z)),emit('LOG',scale))
  }
  function zeta(source){
    const t=tables(true),{zero,one,half,copy,save,add,sub,mul,div,int}=specialArithmetic()
    const s=save(source),reflect=save(zero),factor=save(zero),sine=save(zero),gammaValue=save(zero),result=save(zero)
    const positive=instruction('JLE',0,zero,s)
    // 負の偶整数はCPU実装と同様に厳密な零を返す。
    const offAxis=instruction('JLT',0,zero,emit('ABS',emit('IMAG',s)))
    const mod=emit('MOD',emit('REAL',s),int(2)),trivial=instruction('JEQ',0,mod,zero)
    patch(offAxis,pc())
    // 虚部が大きい点では、CPUと同じく正弦とガンマ関数の大きさを対数のまま打ち消す。
    const mirrored=save(zero),near=instruction('JLE',0,emit('ABS',emit('IMAG',s)),int(4))
    const quarter=save(literal(math.pi()/2n)),upper=instruction('JLT',0,zero,emit('IMAG',s))
    copy(quarter,emit('NEG',quarter));patch(upper,pc())
    const turn=mul(quarter,s),wave=mul(add(quarter,quarter),s),mirror=save(sub(one,s))
    copy(factor,emit('EXP',add(add(mul(mirror,literal(-t.logTwoPi)),logGamma(mirror)),emit('TUPLE',emit('IMAG',turn),sub(quarter,emit('REAL',turn))))))
    copy(factor,mul(factor,sub(one,emit('EXP',emit('TUPLE',emit('NEG',emit('IMAG',wave)),emit('REAL',wave))))))
    copy(mirrored,one);copy(s,mirror);const ready=instruction('JMP',0,0,0);patch(near,pc())
    copy(reflect,one);copy(factor,emit('EXP',mul(s,literal(t.logTwoPi))))
    copy(sine,emit('SIN',mul(s,literal(math.pi()/2n))))
    copy(s,sub(one,s));copy(gammaValue,gamma(s));patch(positive,pc());patch(ready,pc())
    const count=save(add(int(t.order),emit('FLOORABS',emit('IMAG',s)))),cap=int(2048)
    const within=instruction('JLE',0,count,cap);copy(count,cap);patch(within,pc())
    const squared=mul(count,count),sum=parallelZeta?emit('ZSUM',s,count,4*t.logs):save(zero),k=save(one)
    const term=(index)=>emit('EXP',mul(s,emit('TABLE',index,t.logs,4*2049)))
    if(!parallelZeta){
      const loop=pc(),end=instruction('JLE',0,count,k)
      copy(sum,add(sum,term(k)));copy(k,add(k,one));instruction('JMP',0,0,0,loop);patch(end,pc())
    }
    let tail
    if(fuseZetaTail)tail=emit('ZTAIL',s,count,4*t.bernoulli)
    else{
      tail=save(add(half,div(count,sub(s,one))));const rising=save(emit('DIVINT',s,count))
      copy(k,zero);const order=int(t.order),correction=pc(),correctionEnd=instruction('JLE',0,order,k)
      const bernoulli=emit('TABLE',k,t.bernoulli,4*t.order),divisor=emit('TABLE',k,t.divisor,4*t.order)
      copy(tail,add(tail,emit('MULDIV',rising,bernoulli,4*divisor)))
      const odd=add(add(k,k),one),even=add(odd,one)
      copy(rising,emit('DIVINT',mul(mul(rising,add(s,odd)),add(s,even)),squared,1))
      copy(k,add(k,one));instruction('JMP',0,0,0,correction);patch(correctionEnd,pc())
    }
    copy(result,add(sum,mul(term(count),tail)))
    const noReflect=instruction('JEQ',0,reflect,zero)
    copy(result,div(mul(mul(factor,sine),mul(gammaValue,result)),emit('CONST',1)))
    patch(noReflect,pc());const plain=instruction('JEQ',0,mirrored,zero)
    copy(result,mul(factor,result))
    const done=pc();patch(plain,done);patch(trivial,done)
    return result
  }
  // cとリテラルだけに依存する高価な純粋部分式を、各標本で最初に実行された時だけ評価する。
  // ifltの未選択枝の例外やフォーム仕事予算を変えないため、事前評価・z依存・局所変数は対象外。
  const costly=new Set(['complexMultiply','complexDivide','convergenceDivide','complexPower','complexAbs','complexSqrt','complexArg','complexAtanSqrt','complexRotate','complexMod','complexExp','complexLog','complexLog10','complexFactorial','complexZeta','Math.exp',...trigNames,...Object.keys(scalarTrig)])
  function invariantCost(n){
    if(n.type==='call')return costly.has(n.name)||n.args.some(invariantCost)
    if(n.type==='tuple')return n.items.some(invariantCost)
    if(n.type==='binary')return n.op==='*'||invariantCost(n.left)||invariantCost(n.right)
    return n.type==='unary'&&invariantCost(n.arg)
  }
  // nだけに依存する純粋な算術は全標本で同値。固定点CPUの演算順・丸めを共有定数表にする。
  // 未選択枝や仕事予算を変えないよう、フォーム・履歴・局所変数・特殊関数は対象外。
  const iterationTables=new Map()
  const iterationOps=new Set(['complexAdd','complexSubtract','complexMultiply','complexDivide','convergenceDivide','complexRe','complexIm','complexConj','complexFold','abs'])
  const tableBudget=Math.floor(2*1024**2/((Math.ceil((3*Number(math.bits)+128)/16)+2)*4))
  let tableWords=0
  function iterationInfo(n){
    if(!n)return null
    if(n.type==='number')return {n:false,cost:0}
    if(n.type==='ident')return ['iterIndex','Math.PI','Math.E'].includes(n.name)?{n:n.name==='iterIndex',cost:0}:null
    const children=n.type==='tuple'?n.items:n.type==='unary'?[n.arg]:n.type==='binary'&&['+','-','*'].includes(n.op)?[n.left,n.right]:n.type==='call'&&iterationOps.has(n.name)?n.args:null
    if(!children)return null
    const info=children.map(iterationInfo)
    if(info.some(x=>!x))return null
    return {n:info.some(x=>x.n),cost:info.reduce((sum,x)=>sum+x.cost,n.type==='call'||n.type==='binary'?1:0)}
  }
  function evalIteration(n,k,forms){
    if(n.type==='number')return math.literal(n.value)
    if(n.type==='ident')return n.name==='iterIndex'?math.integer(k):n.name==='Math.PI'?math.pi():math.exp(math.unit)
    if(n.type==='tuple')return n.items.map(x=>evalIteration(x,k,forms))
    if(n.type==='unary')return -evalIteration(n.arg,k,forms)
    if(n.type==='binary'){
      const a=evalIteration(n.left,k,forms),b=evalIteration(n.right,k,forms)
      return n.op==='+'?a+b:n.op==='-'?a-b:math.mul(a,b)
    }
    const name=forms&&n.name==='complexDivide'?'convergenceDivide':n.name
    const v=math.functions[name](...n.args.map(x=>evalIteration(x,k,forms)))
    return Array.isArray(v)?math.check(v):v
  }
  function sharedIteration(n,forms){
    if(iterationCount<16||iterationCount>4096||tableWords+iterationCount*2>tableBudget)return null
    const info=iterationInfo(n)
    if(!info?.n||info.cost<2)return null
    const key=Number(!!forms)+JSON.stringify(n)
    let base=iterationTables.get(key)
    if(base===undefined){
      const values=[]
      try{
        for(let k=0;k<iterationCount;k++){
          const value=evalIteration(n,k,forms),pair=Array.isArray(value)?value:[value,0n]
          if(pair.length!==2||pair.some(x=>typeof x!=='bigint'))throw Error('Iteration table type')
          values.push(pair[0],pair[1])
        }
      }catch{return null} // 極/未定義が一つでもあれば元の遅延実行へ戻す。
      base=constants.length;constants.push(...values);iterationTables.set(key,base);tableWords+=values.length
    }
    return emit('ITERCONST',base)
  }
  // 反復番号だけで決まる分岐は共有真偽表にする。両比較項を同じ固定点演算で評価し、
  // 一つでも未定義なら従来の遅延命令へ戻す。枝自体の評価・仕事予算には触れない。
  const iterationBranches=new Map()
  function sharedBranch(a,b,forms){
    if(iterationCount<16||iterationCount>4096||tableWords+iterationCount>tableBudget)return null
    const left=iterationInfo(a),right=iterationInfo(b)
    if(!left||!right||!(left.n||right.n))return null
    const key=Number(!!forms)+JSON.stringify([a,b]);let base=iterationBranches.get(key)
    if(base===undefined){
      const values=[]
      const real=x=>Array.isArray(x)?x[0]:x
      try{
        for(let k=0;k<iterationCount;k++){
          const l=real(evalIteration(a,k,forms)),r=real(evalIteration(b,k,forms))
          if(typeof l!=='bigint'||typeof r!=='bigint')return null
          values.push(l<r?1n:0n)
        }
      }catch{return null}
      base=constants.length;constants.push(...values);iterationBranches.set(key,base);tableWords+=values.length
    }
    return base
  }
  const scaleTables=new Map()
  function dyadicTable(node,forms){
    const info=iterationInfo(node)
    if(!info||info.n&&(iterationCount<16||iterationCount>4096))return null
    const count=info.n?iterationCount:1,key=Number(!!forms)+JSON.stringify(node)
    if(scaleTables.has(key))return scaleTables.get(key)
    if(tableWords+count*2>tableBudget)return null
    const values=[]
    try{
      for(let k=0;k<count;k++){
        const v=evalIteration(node,k,forms),pair=Array.isArray(v)?v:[v,0n]
        if(pair[1]!==0n||typeof pair[0]!=='bigint')return null
        let value=pair[0],mag=math.abs(value),shift=math.bits
        if(mag===0n){values.push(0n,0n);continue}
        // 上位1limbの有効仮数と指数へ分解。単に近いdyadicに丸めてはいけない。
        while((mag&65535n)===0n){mag>>=16n;shift-=16n}
        while((mag&1n)===0n){mag>>=1n;shift--}
        if(mag>65535n||math.abs(shift)>2147483647n)return null
        values.push(value<0n?-mag:mag,shift)
      }
    }catch{return null}
    const table={base:constants.length,varying:info.n}
    constants.push(...values);scaleTables.set(key,table);tableWords+=values.length
    return table
  }
  function compileScale(a,b,forms,check=1){
    let coefficient=dyadicTable(a,forms),other=b
    if(!coefficient){coefficient=dyadicTable(b,forms);other=a}
    if(!coefficient)return null
    return emit('SCALE',compile(other,forms),coefficient.base,check+(coefficient.varying?2:0))
  }
  function compile(n,forms){
    const shared=iterationCount?sharedIteration(n,forms):null
    if(shared!==null)return shared
    if(memoInvariant&&!insideMemo&&n&&isParameterOnlyAst(n)&&invariantCost(n)){
      const key=Number(!!forms)+JSON.stringify(n)
      let cache=memoSlots.get(key)
      if(!cache){cache={value:reg(),flag:reg()};memoSlots.set(key,cache);memoRegisters.push(cache.value,cache.flag)}
      const ready=instruction('JVALID',0,cache.flag)
      insideMemo=true
      let value
      try{value=compileNode(n,forms)}finally{insideMemo=false}
      instruction('COPY',cache.value,value);instruction('CONST',cache.flag,0);patch(ready,pc())
      return cache.value
    }
    return compileNode(n,forms)
  }
  function compileNode(n,forms) {
    if(!n)throw Error('Empty AST')
    if(n.type==='number')return literal(math.literal(n.value))
    if(n.type==='ident') {
      if(n.name==='z')return 0
      if(n.name==='c')return 1
      if(n.name==='iterIndex'){usesIndex=true;return 2}
      if(n.name==='Math.PI')return emit('CONST',1)
      if(n.name==='Math.E')return literal(math.exp(math.unit))
      if(n.name.startsWith('formlocal'))return local(Number(n.name.slice(9)))
      const m=/^([zc])(Real|Imag)$/.exec(n.name)
      if(m)return emit(m[2]==='Real'?'REAL':'IMAG',m[1]==='z'?0:1)
      throw Error('Unsupported identifier '+n.name)
    }
    if(n.type==='tuple')return emit('TUPLE',compile(n.items[0],forms),compile(n.items[1],forms))
    if(n.type==='unary')return emit('NEG',compile(n.arg,forms))
    if(n.type==='binary') {
      if(n.op==='*'){const scaled=compileScale(n.left,n.right,forms,0);if(scaled!==null)return scaled}
      const name={'+':'ADD','-':'SUB','*':'MUL'}[n.op]
      if(!name)throw Error('Unsupported scalar binary '+n.op)
      return emit(name,compile(n.left,forms),compile(n.right,forms))
    }
    if(n.type!=='call')throw Error('Unsupported AST')
    const a=n.args
    if(n.name==='formlet') {
      const source=compile(a[1],forms)
      instruction('COPY',local(slot(a[0])),source)
      return compile(a[2],forms)
    }
    if(n.name==='formiflt') {
      const shared=sharedBranch(a[0],a[1],forms),result=reg()
      const branch=shared===null?instruction('JLT',0,compile(a[0],forms),compile(a[1],forms)):instruction('JITER',0,shared)
      instruction('COPY',result,compile(a[3],forms))
      const jump=instruction('JMP')
      patch(branch,pc())
      instruction('COPY',result,compile(a[2],forms))
      patch(jump,pc())
      return result
    }
    if(n.name==='formpoly') {
      instruction('BUDGET',0,a.length-3)
      const x=compile(a[1],forms)
      let result=compile(a.at(-1),forms)
      for(let i=a.length-2;i>=2;i--){
        // CPUのcheckは多項式の各加算の後。積の直後には行わない。
        result=emit('ADD',emit('MUL',result,x),compile(a[i],forms),1)
      }
      return result
    }
    if(n.name.startsWith('form')){
      const name=n.name.slice(4)
      if(!(name in FORMULA_FORMS))throw Error('Unknown form '+name)
      return compileLoop(name,a,forms)
    }
    if(n.name==='complexZeta')return emit('COPY',zeta(compile(a[0],forms)),0,1)
    if(n.name==='complexFactorial')return emit('COPY',gamma(emit('ADD',compile(a[0],forms),emit('CONST',0))),0,1)
    if(n.name==='complexPower') {
      if(a[1].type==='number'&&a[1].value==='2')return emit('SQUARE',compile(a[0],forms),0,1)
      // 固定点CPUが指数を先に評価する順序も保持する。
      const literalExponent=a[1].type==='number'?math.literal(a[1].value):null
      const specialized=literalExponent!==null&&literalExponent%math.unit===0n&&math.abs(literalExponent/math.unit)<=16777216n
      const exponent=specialized?null:compile(a[1],forms),base=compile(a[0],forms)
      const guarded=!forms&&isReal(a[1])?2:0
      if(a[1].type==='number'){
        const n=math.literal(a[1].value)
        if(n%math.unit===0n&&math.abs(n/math.unit)<=16777216n){
          // 固定整数指数はCPUと同じ二進法を命令列へ展開し、不要な汎用対数・除算を呼ばない。
          let magnitude=Number(math.abs(n/math.unit)),result=null,z=base
          // 複素積の同じ二進法。単位元との積は検査付きコピー、同一値の積はxyを一回求める平方命令。
          while(magnitude){
            if(magnitude%2)result=result===null?emit('COPY',z,0,1):emit('MUL',result,z,1)
            magnitude=Math.floor(magnitude/2)
            if(magnitude)z=emit('SQUARE',z,0,1)
          }
          if(result===null)result=emit('CONST',0)
          return n<0n?emit('DIV',emit('CONST',0),result,guarded):result
        }
      }
      return emit('POWER',base,exponent,guarded)
    }
    if(trigNames.includes(n.name))return emit(trigOpcodes[trigNames.indexOf(n.name)],compile(a[0],forms),0,1)
    if(n.name==='abs')return emit('ABS',compile(a[0],forms))
    if(n.name==='Math.exp')return emit('REAL',emit('EXP',compile(a[0],forms)))
    if(n.name in scalarTrig)return emit('REAL',emit(trigOpcodes[scalarTrig[n.name]],compile(a[0],forms)))
    if(n.name==='complexMultiply'){const scaled=compileScale(a[0],a[1],forms);if(scaled!==null)return scaled}
    const name=operations[n.name]
    if(!name)throw Error('Unimplemented prototype operation: '+n.name)
    // 固定添字の遅延だけなら最後のmaxDelay+1点で十分。一般の履歴は全点を保持する。
    if(name==='AT')historyFull=true
    if(name==='DELAY'){
      const x=a[0]?.type==='tuple'?a[0].items[0]:null
      const v=x?.type==='number'?math.literal(x.value):x?.type==='unary'&&x.arg?.type==='number'?-math.literal(x.arg.value):null
      if(v===null)historyFull=true
      else historyDelay=Math.max(historyDelay,Number(v<=0n?0n:v/math.unit))
    }
    if(name==='DIV'){
      // 実整数の分母ではCPUの複素除算式のUと共通因子が厳密に消える。
      // 現行のguard下限にもかからない|k|>=1の確定リテラルだけを対象にする。
      const denominator=a[1],real=denominator?.type==='tuple'?denominator.items[0]:denominator
      const imaginary=denominator?.type==='tuple'?denominator.items[1]:null
      const literalValue=x=>x?.type==='number'?math.literal(x.value):x?.type==='unary'&&x.arg?.type==='number'?-math.literal(x.arg.value):null
      const re=literalValue(real),im=imaginary?literalValue(imaginary):0n
      if(re!==null&&im===0n&&re!==0n&&re%math.unit===0n&&math.abs(re/math.unit)<=65535n){
        const integer=re/math.unit
        return emit('DIVSMALL',compile(a[0],forms),Number(math.abs(integer)),1+(integer<0n?2:0))
      }
    }
    const left=compile(a[0],forms),right=a.length>1?compile(a[1],forms):0
    const flags=name==='DIV'?1+(n.name==='complexDivide'&&!forms?2:0):scalarOps.has(name)?0:1
    return emit(name,left,right,flags)
  }
  function entry(code,binding=false) {
    if(!code)return 0xffffffff
    const start=pc(),result=compile(parseExprFromString(code),binding||/\bform/.test(code))
    instruction('RET',0,result)
    return start
  }
  let step
  if(quadratic) {
    step=pc()
    const kind=['mandelbrot','tricorn','burning_ship','burning_ship_conjugate'].indexOf(quadratic)
    if(kind<0)throw Error('Unknown quadratic variant')
    instruction('RET',0,emit('QUAD',0,1,4*kind))
  }else step=entry(parsed.step,parsed.binding!==undefined)
  const seed=entry(parsed.seed),residual=entry(parsed.residual),tolerance=entry(parsed.tolerance)
  const binding=parsed.binding===undefined?0xffffffff:local(parsed.binding)
  const allocation=compactRegisters?compactUniversalRegisters(words,registers,[...locals.values(),...memoRegisters],binding):{words:Uint32Array.from(words),registers,binding}
  return {...allocation,virtualRegisters:registers,memoCount:memoSlots.size,iterationTableCount:iterationTables.size,scaleTableCount:scaleTables.size,used:[...used].sort(),step,seed,residual,tolerance,historyFull,historyDelay,usesIndex}
}

const ZETA_WORK_SLOTS=67
const zetaTermHelper=`
fn zetaTerm(x:C,k:u32,logBase:u32)->C{return cexp(cmul(x,scalar(getConst(logBase+k))));}
fn zetaSum(x:C,count:u32,logBase:u32)->C{
  let out=cAlloc();let mark=sp;
  for(var k=1u;k<count&&fault==0u;k++){copyC(out,cadd(out,zetaTerm(x,k,logBase)));sp=mark;}
  return out;
}
`
const zetaTailHelper=`
const ZETA_ORDER:u32=(P+4u)/5u+4u;
fn rawMulDiv(a:B,b:B,d:B)->B{
  if(alen(a)==0u||alen(b)==0u||bitLen(a)+bitLen(b)<bitLen(d)){return zeroB();}
  return divRaw(mulRaw(a,b),d);
}
fn zetaCorrection(tail:C,rising:C,x:C,base:u32,k:u32,squared:u32){
  let mark=sp;let bernoulli=getConst(base+k);let divisor=getConst(base+ZETA_ORDER+k);
  copyC(tail,cadd(tail,C(rawMulDiv(rising.x,bernoulli,divisor),rawMulDiv(rising.y,bernoulli,divisor))));sp=mark;
  let odd=scalar(integer(2u*k+1u));let even=scalar(integer(2u*k+2u));
  let next=cmul(cmul(rising,cadd(x,odd)),cadd(x,even));
  copyC(rising,check(C(divU(next.x,squared),divU(next.y,squared))));sp=mark;
}
fn zetaTail(x:C,count:B,base:u32)->C{
  let out=cAlloc();let mark=sp;let n=lowU(shrT(count,P));let rising=cAlloc();let temporary=sp;
  copyC(out,cadd(scalar(shrT(unitB(),1u)),cdiv(scalar(count),csub(x,cone()),false)));sp=temporary;
  copyC(rising,C(divU(x.x,n),divU(x.y,n)));sp=temporary;
  for(var k=0u;k<ZETA_ORDER&&fault==0u;k++){zetaCorrection(out,rising,x,base,k,n*n);}
  sp=mark;return out;
}
`
const cases = {
 CONST:'v=scalar(getConst(a));', ITERCONST:'v=C(getConst(a+2u*iteration),getConst(a+2u*iteration+1u));',
 SCALE:'let index=b+select(0u,2u*iteration,(flags&2u)!=0u);let factor=getConst(index);let e=getConst(index+1u);let shift=i32(lowU(e))*select(1,-1,signB(e)!=0u);let z=getReg(a);v=C(mulDyad(z.x,lowU(factor),signB(factor),shift),mulDyad(z.y,lowU(factor),signB(factor),shift));', COPY:'v=getReg(a);', TUPLE:'v=C(getReg(a).x,getReg(b).x);',
 REAL:'v=scalar(getReg(a).x);', IMAG:'v=scalar(getReg(a).y);', NEG:'v=cneg(getReg(a));',
 ADD:'v=cadd(getReg(a),getReg(b));', SUB:'v=csub(getReg(a),getReg(b));', MUL:'v=cmul(getReg(a),getReg(b));',
 DIV:'v=cdiv(getReg(a),getReg(b),(flags&2u)!=0u);', SQUARE:'v=csquare(getReg(a));',
 POWINT:'v=cpowInteger(getReg(a),shrT(getReg(b).x,P),(flags&2u)!=0u);',
 POWER:'v=cpow(getReg(a),getReg(b),(flags&2u)!=0u);',
 CONJ:'let x=getReg(a);v=C(x.x,negB(x.y));', FOLD:'let x=getReg(a);v=C(absB(x.x),absB(x.y));',
 ABS:'v=scalar(magnitude(getReg(a)));', ABS2:'v=scalar(cnorm(getReg(a)));', ARG:'v=scalar(arg(getReg(a)));',
 BOXFOLD:'let x=getReg(a);let r=getReg(b).x;v=C(fold(x.x,r),fold(x.y,r));',
 FRAC:'let x=getReg(a);v=C(modulo(x.x,unitB()),modulo(x.y,unitB()));',
 MOD:'let x=getReg(a);let y=getReg(b);v=C(modulo(x.x,y.x),modulo(x.y,y.y));',
 ROTATE:'let x=getReg(a);let y=getReg(b);v=cmul(x,polar(expB(negB(y.y)),y.x));',
 EXP:'v=cexp(getReg(a));', LOG:'v=clog(getReg(a));',
 LOG10:'let x=clog(getReg(a));let d=logB(integer(10u));v=C(divF(x.x,d),divF(x.y,d));',
 SQRT:'v=csqrt(getReg(a));', ATANSQRT:'v=catansqrt(getReg(a));',
 ...Object.fromEntries(trigOpcodes.map((name,i)=>[name,'v=trig(getReg(a),'+i+'u);'])),
 AT:'v=getHistory(getReg(a).x,false);', DELAY:'v=getHistory(getReg(a).x,true);',
 DIVSMALL:'let x=getReg(a);v=C(divSmall(x.x,b),divSmall(x.y,b));if((flags&2u)!=0u){v=cneg(v);}',
 DIVINT:'let x=getReg(a);let k=shrT(getReg(b).x,P);v=C(divRaw(x.x,k),divRaw(x.y,k));',
 MULDIV:'let x=getReg(a);let k=getReg(b).x;let d=getReg(flags>>2u).x;v=C(divRaw(mulRaw(x.x,k),d),divRaw(mulRaw(x.y,k),d));',
 FLOORABS:'v=scalar(shl(shrT(absB(getReg(a).x),P),P));',
 ZSUM:'v=zetaSum(getReg(a),lowU(shrT(getReg(b).x,P)),flags>>2u);',
 ZTAIL:'v=zetaTail(getReg(a),getReg(b).x,flags>>2u);',
 INDEX:'v=getReg(a);let q=shrT(v.x,P);if(alen(v.y)!=0u||cmp(shl(q,P),v.x)!=0||bitLen(q)>25u||lowU(q)>16777216u){fail(1u);}',
 LIMIT:'let q=getReg(a);let k=shrT(q.x,P);if(signB(k)!=0u||bitLen(k)>9u||lowU(k)>256u){fail(1u);}continue;',
 SPEND:'let k=shrT(getReg(a).x,P);if(signB(k)!=0u||bitLen(k)>13u||lowU(k)>budget){fail(1u);}else{budget-=lowU(k);}continue;',
 TABLE:'let k=shrT(getReg(a).x,P);if(signB(k)!=0u||bitLen(k)>31u||lowU(k)>=(flags>>2u)){fail(3u);v=czero();}else{v=scalar(getConst(b+lowU(k)));}',
 FAIL:'fail(1u);continue;',
 JVALID:'if(alen(getReg(a).x)!=0u){pc=flags;}continue;',
 JLE:'if(cmp(getReg(a).x,getReg(b).x)<=0){pc=flags;}continue;',
 JEQ:'if(cmp(getReg(a).x,getReg(b).x)==0){pc=flags;}continue;',
 JLT:'if(cmp(getReg(a).x,getReg(b).x)<0){pc=flags;}continue;',
 JITER:'if(alen(getConst(a+iteration))!=0u){pc=flags;}continue;',
 JMP:'pc=flags;continue;',
 BUDGET:'if(a>budget){fail(1u);}else{budget-=a;}continue;',
 RET:'return getReg(a);',
 QUAD:`let z=getReg(a);let c=getReg(b);let kind=flags>>2u;
 let rr=mulF(z.x,z.x);let ii=mulF(z.y,z.y);
 var cross=zeroB();
 if(kind==1u){cross=shl(mulF(z.x,negB(z.y)),1u);}
 else if(kind==0u){cross=shrF(shl(mulRaw(z.x,z.y),1u),P);}
 else{cross=shrF(shl(mulRaw(absB(z.x),absB(z.y)),1u),P);if(kind==3u){cross=negB(cross);}}
 v=C(addB(subB(rr,ii),c.x),addB(cross,c.y));`,
}

function vmShader(precision,limbs,used,{interleaved=false,runtimePrecision=false}={}) {
  const opCases=used.map(name=>'case '+OP[name]+'u:{'+cases[name]+'}').join('\n')
  return integerShader(precision,limbs,{interleaved,runtimePrecision})+/* wgsl */`
@group(0) @binding(0) var<storage,read> prog:array<u32>;
@group(0) @binding(1) var<storage,read> data:array<u32>;
@group(0) @binding(2) var<storage,read_write> mem:array<u32>;
@group(0) @binding(3) var<storage,read_write> outputData:array<u32>;
var<private> lane:u32;
var<private> budget:u32;
var<private> iteration:u32;
fn getConst(index:u32)->B{return DATA_TAG|(${HEADER}u+index*STRIDE);}
fn offset(reg:u32)->u32{return (lane*((data[0]+data[18])*2u+${SCRATCH_SLOTS}u+data[16])+reg*2u)*STRIDE;}
fn getReg(reg:u32)->C{let a=offset(reg);return C(a,a+STRIDE);}
fn setReg(reg:u32,v:C){copyC(getReg(reg),v);}
fn getHistory(x:B,delay:bool)->C{
  let n=shrT(x,P);
  var k=0u;if(signB(n)==0u){if(bitLen(n)>32u){return czero();}k=lowU(n);}
  if(k>iteration){return czero();}
  var index=select(k,iteration-k,delay);if(data[19]!=0u){index%=data[18];}return getReg(data[0]+index);
}
fn storeHistory(z:C){if(data[18]!=0u){var index=iteration;if(data[19]!=0u){index%=data[18];}setReg(data[0]+index,z);}}
${used.includes('ZSUM')?zetaTermHelper:''}
${used.includes('ZTAIL')?zetaTailHelper:''}
fn vm(entry:u32)->C{
  var pc=entry;
  loop{
    if(fault!=0u){return czero();}
    if(pc>=arrayLength(&prog)/5u){fail(3u);return czero();}
    sp=scratchStart;
    let i=pc*5u;let op=prog[i];let dst=prog[i+1u];let a=prog[i+2u];let b=prog[i+3u];let flags=prog[i+4u];pc++;
    var v:C;
    switch op{
      ${opCases}
      default:{fail(3u);return czero();}
    }
    if((flags&1u)!=0u){v=check(v);}
    setReg(dst,v);
  }
  return czero();
}
fn outside(z:C,convergence:bool)->bool{
  sp=scratchStart;
  let limit=getConst(4u);
  if(cmpAbs(z.x,limit)>=0||cmpAbs(z.y,limit)>=0){return true;}
  if(convergence){return false;}
  let radius=getConst(24u);let inner=getConst(25u);
  if(cmpAbs(z.x,radius)>0||cmpAbs(z.y,radius)>0){return true;}
  if(cmpAbs(z.x,inner)<=0&&cmpAbs(z.y,inner)<=0){return false;}
  return cmpAbs(rawNorm(z),getConst(5u))>0;
}
// 画素の整数境界を共有定数として保存し、軌道点の巨大な積を正確な比較に置換。
fn pixelBoundaryPassed(z:B,start:u32,k:u32,descending:bool)->bool{
  let order=cmp(z,getConst(start+k-1u));return select(order>=0,order<=0,descending);
}
fn pixelTable(z:B,start:u32,length:u32,descending:bool,previous:i32)->i32{
  var lo=0u;var hi=length;
  // 前の訪問画素の両境界を厳密比較し、同じ/隣の画素なら全範囲の二分探索を省く。
  if(previous>=0&&u32(previous)<length){
    let p=u32(previous);
    if(p>0u&&!pixelBoundaryPassed(z,start,p,descending)){
      hi=p;if(p==1u||pixelBoundaryPassed(z,start,p-1u,descending)){return i32(p-1u);}hi=p-1u;
    }else{
      lo=p;if(p+1u>=length||!pixelBoundaryPassed(z,start,p+1u,descending)){return previous;}
      lo=p+1u;if(lo+1u>=length||!pixelBoundaryPassed(z,start,lo+1u,descending)){return i32(lo);}lo++;
    }
  }
  while(lo+1u<hi){
    let mid=(lo+hi)/2u;let order=cmp(z,getConst(start+mid-1u));
    if(select(order>=0,order<=0,descending)){lo=mid;}else{hi=mid;}
  }
  return i32(lo);
}
fn project(z0:C,previous:vec2i)->vec2i{
  sp=scratchStart;
  var z=z0;
  if(data[13]==0u){
    z=C(addB(addB(mulF(getConst(17u),z0.x),mulF(getConst(18u),z0.y)),getConst(21u)),
        addB(addB(mulF(getConst(19u),z0.x),mulF(getConst(20u),z0.y)),getConst(22u)));
  }
  var x=-1;var y=-1;
  if(cmp(z.x,getConst(13u))>=0&&cmp(z.x,getConst(14u))<=0){
    if(data[20]!=0u){x=pixelTable(z.x,data[20],data[2],false,previous.x);}
    else{let u=addB(getConst(9u),mulRaw(subB(z.x,getConst(6u)),getConst(8u)));
    x=i32(lowU(shrT(u,2u*P+2u)));}
  }
  if(cmp(z.y,getConst(15u))>=0&&cmp(z.y,getConst(16u))<=0){
    if(data[20]!=0u){y=pixelTable(z.y,data[20]+data[2]-1u,data[3],true,previous.y);}
    else{let v=subB(getConst(10u),mulRaw(addB(z.y,getConst(7u)),getConst(8u)));
    y=i32(lowU(shrT(v,2u*P+2u)));}
  }
  return vec2i(x,y);
}
fn storeOut(offset:u32,b:B){
  outputData[offset]=alen(b);outputData[offset+1u]=signB(b);
  for(var i=0u;i<alen(b);i++){outputData[offset+2u+i]=digit(b,i);}
}
fn pointWords()->u32{return select(2u,2u+2u*STRIDE,data[17]!=0u);}
fn visit(base:u32,n:u32,z:C){
  let k=base+4u+n*pointWords();var previous=vec2i(-1,-1);
  if(n>0u&&data[20]!=0u){let previousOffset=k-pointWords();previous=vec2i(bitcast<i32>(outputData[previousOffset]),bitcast<i32>(outputData[previousOffset+1u]));}
  let pos=project(z,previous);
  outputData[k]=bitcast<u32>(pos.x);outputData[k+1u]=bitcast<u32>(pos.y);
  if(data[17]!=0u){storeOut(k+2u,z.x);storeOut(k+2u+STRIDE,z.y);}
}
@compute @workgroup_size(8)
fn main(@builtin(global_invocation_id) id:vec3u){
  lane=id.x;if(lane>=data[14]){return;}fault=0u;
  scratchStart=offset(data[0]+data[18])+data[16]*STRIDE;scratchEnd=scratchStart+${SCRATCH_SLOTS}u*STRIDE;sp=scratchStart;
  let base=lane*(4u+(data[1]+1u)*pointWords());
  let inputOffset=${HEADER}u+(data[15]+4u*lane)*STRIDE;
  let c=C(DATA_TAG|inputOffset,DATA_TAG|(inputOffset+STRIDE));
  var z=C(DATA_TAG|(inputOffset+2u*STRIDE),DATA_TAG|(inputOffset+3u*STRIDE));
  let convergence=data[6]!=0u;let anti=data[4]!=0u;
  var count=0u;var escaped=false;var stopped=false;var keep=false;
  if(outside(z,convergence)){stopped=true;}
  else{
    if(data[5]!=0u){visit(base,count,z);count++;}
    setReg(1u,c);
    for(var n=0u;n<data[1]&&fault==0u;n++){
      iteration=n;budget=4096u;sp=scratchStart;setReg(0u,z);if(data[23]!=0u){setReg(2u,scalar(integer(n)));}storeHistory(z);
      var next:C;
      if(convergence){
        if(n==0u){next=vm(data[8]);}
        else{
          let residual=vm(data[9]);if(data[11]!=0xffffffffu){setReg(data[11],residual);}
          let tolerance=vm(data[10]);
          if(fault==0u&&cmpAbs(rawNorm(residual),rawNorm(tolerance))<=0){escaped=true;break;}
          next=vm(data[7]);
        }
      }else{next=vm(data[7]);}
      if(fault!=0u){if(fault==1u){escaped=true;}break;}
      if(outside(next,convergence)){escaped=true;break;}
      visit(base,count,next);count++;z=next;
    }
    keep=escaped!=anti;
  }
  if(fault>=2u||stopped){keep=false;}
  outputData[base]=fault;outputData[base+1u]=u32(keep);
  outputData[base+2u]=count;outputData[base+3u]=u32(escaped);
}`
}

// 分岐なしの命令列を対象に、個別カーネルで軌道を進める第二の試作。
// 反復状態・レジスタ・履歴・投影結果はstorageに保持し、命令間のCPU読み戻しは行わない。
function splitShader(precision,limbs,stage) {
  const instruction=stage in OP
  const source=vmShader(precision,limbs,instruction?[stage]:['RET'])
  const head=source.slice(0,source.indexOf('@compute @workgroup_size(8)'))
  const body={
    INIT:`let inputOffset=${HEADER}u+(data[15]+4u*lane)*STRIDE;
      setReg(1u,C(DATA_TAG|inputOffset,DATA_TAG|(inputOffset+STRIDE)));
      setReg(0u,C(DATA_TAG|(inputOffset+2u*STRIDE),DATA_TAG|(inputOffset+3u*STRIDE)));
      if(outside(getReg(0u),false)){outputData[base]=fault;outputData[base+1u]=0u;return;}
      outputData[base+1u]=1u;
      if(data[5]!=0u){visit(base,0u,getReg(0u));outputData[base+2u]=1u;}`,
    PRE:`if(data[23]!=0u){setReg(2u,scalar(integer(iteration)));}storeHistory(getReg(0u));`,
    POST:`let z=getReg(0u);
      if(outside(z,false)){outputData[base+3u]=1u;outputData[base+1u]=2u;}
      else{let n=outputData[base+2u];visit(base,n,z);outputData[base+2u]=n+1u;}`,
    FINAL:`let didStart=outputData[base+1u]!=0u;
      outputData[base+1u]=u32(fault<2u&&didStart&&((outputData[base+3u]!=0u)!=(data[4]!=0u)));return;`,
    RET:`let a=prog[command.x*5u+2u];setReg(0u,getReg(a));`,
  }[stage]??`let i=command.x*5u;let dst=prog[i+1u];let a=prog[i+2u];let b=prog[i+3u];let flags=prog[i+4u];var v:C;
    ${cases[stage]}
    if((flags&1u)!=0u){v=check(v);}setReg(dst,v);`
  return head+`
@group(0) @binding(4) var<uniform> command:vec4u;
@compute @workgroup_size(8)
fn main(@builtin(global_invocation_id) id:vec3u){
  lane=id.x;if(lane>=data[14]){return;}
  scratchStart=offset(data[0]+data[18])+data[16]*STRIDE;scratchEnd=scratchStart+${SCRATCH_SLOTS}u*STRIDE;sp=scratchStart;
  let base=lane*(4u+(data[1]+1u)*pointWords());
  fault=outputData[base];iteration=command.y;
  ${stage==='INIT'||stage==='FINAL'?'':'if(outputData[base+1u]!=1u||fault!=0u){return;}'}
  ${body}
  outputData[base]=fault;
  if(fault!=0u){outputData[base+1u]=2u;if(fault==1u){outputData[base+3u]=1u;}}
}`
}
const opcodeNames=Object.fromEntries(Object.entries(OP).map(([name,id])=>[id,name]))
function splitCommands(program,opts){
  const instructions=[]
  for(let pc=program.step;pc<program.words.length/5;pc++){
    const name=opcodeNames[program.words[pc*5]]
    if(['JLT','JITER','JMP','BUDGET'].includes(name))throw Error('Split prototype: branch/form scheduling not implemented')
    instructions.push({name,pc})
    if(name==='RET')break
  }
  if(instructions.at(-1)?.name!=='RET')throw Error('Split prototype: missing return')
  const commands=[{name:'INIT',pc:0,n:0}]
  for(let n=0;n<opts.maxIter;n++){
    commands.push({name:'PRE',pc:0,n},...instructions.map(i=>({...i,n})),{name:'POST',pc:0,n})
  }
  commands.push({name:'FINAL',pc:0,n:0})
  return commands
}

// 動的な分岐・反復・収束を標本別pcで進める。storageに状態を保持したまま少量ずつ投入する。
const STATE_WORDS=12
const RESUME_SLOTS=8
const SIMPLE_OPS=new Set('CONST ITERCONST SCALE COPY TUPLE REAL IMAG NEG ADD SUB MUL SQUARE CONJ FOLD ABS2 BOXFOLD QUAD AT DELAY JLT JLE JEQ JVALID JITER JMP BUDGET INDEX LIMIT SPEND TABLE FAIL FLOORABS DIVSMALL RET'.split(' '))
function dynamicGroups(program,fused){
  const basic=program.used.filter(n=>SIMPLE_OPS.has(n))
  return [
    ...(fused?[['CONTROL_BASIC',basic]]:[['CONTROL',[]],['BASIC',basic]]),
    ...(program.used.includes('ZSUM')?[['ZSUM_TERMS',['ZSUM']],['ZSUM_REDUCE',['ZSUM']]]:[]),
    ...program.used.filter(n=>!SIMPLE_OPS.has(n)&&n!=='ZSUM').map(n=>[n,[n]]),
  ].filter(([name,ops])=>name==='CONTROL'||name==='CONTROL_BASIC'||ops.length)
}
// 独立なDirichlet級数項を標本×作業laneで処理する。
// 各項の固定点丸めを一切変えず、整数加算だけを分割・合成する。
function zetaSumShader(precision,limbs,terms){
  const source=vmShader(precision,limbs,['RET']),head=source.slice(0,source.indexOf('@compute @workgroup_size(8)'))
  return head+zetaTermHelper+`
@group(0) @binding(4) var<storage,read_write> state:array<u32>;
@group(0) @binding(5) var<storage,read_write> completed:array<atomic<u32>>;
fn zetaWork(sampleLane:u32,worker:u32)->u32{
  let arena=((data[0]+data[18])*2u+${SCRATCH_SLOTS}u+data[16])*STRIDE;
  return data[14]*arena+(sampleLane*data[12]+worker)*${ZETA_WORK_SLOTS}u*STRIDE;
}
@compute @workgroup_size(${terms?32:8})
fn main(@builtin(global_invocation_id) id:vec3u){
  ${terms?'lane=id.x/data[12];let worker=id.x%data[12];':'lane=id.x;'}
  if(lane>=data[14]){return;}let s=lane*${STATE_WORDS}u;
  if(state[s]!=2u){return;}let pc=state[s+1u];let i=pc*5u;
  if(pc>=arrayLength(&prog)/5u||prog[i]!=${OP.ZSUM}u){return;}
  fault=0u;
  ${terms?`
  let work=zetaWork(lane,worker);let total=C(work,work+STRIDE);
  scratchStart=work+3u*STRIDE;scratchEnd=work+${ZETA_WORK_SLOTS}u*STRIDE;sp=scratchStart;
  header(total.x,0u,0u);header(total.y,0u,0u);
  let count=lowU(shrT(getReg(prog[i+3u]).x,P));let x=getReg(prog[i+2u]);let logs=prog[i+4u]>>2u;
  if(count>2048u||count==0u){fail(3u);}
  for(var k=worker+1u;k<count&&fault==0u;k+=data[12]){
    sp=scratchStart;copyC(total,cadd(total,zetaTerm(x,k,logs)));
  }
  mem[work+2u*STRIDE]=fault;`:`
  scratchStart=offset(data[0]+data[18])+data[16]*STRIDE;scratchEnd=scratchStart+${SCRATCH_SLOTS}u*STRIDE;sp=scratchStart;
  let result=cAlloc();let mark=sp;
  for(var worker=0u;worker<data[12];worker++){
    let work=zetaWork(lane,worker);let status=mem[work+2u*STRIDE];
    if(status!=0u){fail(status);}else if(fault==0u){copyC(result,cadd(result,C(work,work+STRIDE)));sp=mark;}
  }
  if(fault!=0u){
    let base=lane*(4u+(data[1]+1u)*pointWords());state[s]=4u;atomicAdd(&completed[0],1u);outputData[base]=fault;
    outputData[base+3u]=u32(fault==1u);outputData[base+1u]=u32(fault==1u&&data[4]==0u);
  }else{setReg(prog[i+1u],result);state[s+1u]=pc+1u;}`}
}`
}
// Euler–Maclaurinの逐次補正は丸め順を変えず、項の境界で保存/再開する。
function zetaTailShader(precision,limbs,chunk,workgroupSize,interleaved){
  const source=vmShader(precision,limbs,['RET'],{interleaved}),head=source.slice(0,source.indexOf('@compute @workgroup_size(8)'))
  return head+zetaTailHelper+`
@group(0) @binding(4) var<storage,read_write> state:array<u32>;
@group(0) @binding(5) var<storage,read_write> completed:array<atomic<u32>>;
@compute @workgroup_size(${workgroupSize})
fn main(@builtin(global_invocation_id) id:vec3u){
  lane=id.x;if(lane>=data[14]){return;}let s=lane*${STATE_WORDS}u;
  if(state[s]!=2u){return;}let pc=state[s+1u];let i=pc*5u;
  if(pc>=arrayLength(&prog)/5u||prog[i]!=${OP.ZTAIL}u){return;}
  ${interleaved?'laneMemoryBase=offset(0u);laneMemoryCount=data[14];laneMemoryIndex=lane;':''}
  scratchStart=offset(data[0]+data[18])+data[16]*STRIDE;scratchEnd=scratchStart+${SCRATCH_SLOTS}u*STRIDE;sp=scratchStart;fault=0u;
  let work=scratchStart-${RESUME_SLOTS}u*STRIDE;let tail=C(work,work+STRIDE);let rising=C(work+2u*STRIDE,work+3u*STRIDE);
  let x=getReg(prog[i+2u]);let count=getReg(prog[i+3u]).x;let n=lowU(shrT(count,P));let base=prog[i+4u]>>2u;
  if(state[s+7u]==0u){
    copyC(tail,cadd(scalar(shrT(unitB(),1u)),cdiv(scalar(count),csub(x,cone()),false)));sp=scratchStart;
    copyC(rising,C(divU(x.x,n),divU(x.y,n)));state[s+7u]=1u;state[s+8u]=0u;
  }
  for(var j=0u;j<${chunk}u&&state[s+8u]<ZETA_ORDER&&fault==0u;j++){
    sp=scratchStart;let k=state[s+8u];zetaCorrection(tail,rising,x,base,k,n*n);state[s+8u]=k+1u;
  }
  if(fault!=0u){
    let offsetOut=lane*(4u+(data[1]+1u)*pointWords());state[s]=4u;atomicAdd(&completed[0],1u);outputData[offsetOut]=fault;
    outputData[offsetOut+3u]=u32(fault==1u);outputData[offsetOut+1u]=u32(fault==1u&&data[4]==0u);
  }else if(state[s+8u]>=ZETA_ORDER){setReg(prog[i+1u],tail);state[s+1u]=pc+1u;state[s+7u]=0u;}
}`
}
function dynamicShader(precision,limbs,name,ops,stepLimit,divisionDigits,tailChunk,workgroupSize,interleaved,runtimePrecision){
  if(name==='ZSUM_TERMS'||name==='ZSUM_REDUCE')return zetaSumShader(precision,limbs,name==='ZSUM_TERMS')
  if(name==='ZTAIL')return zetaTailShader(precision,limbs,tailChunk,workgroupSize,interleaved)
  const source=vmShader(precision,limbs,ops.length?ops:['RET'],{interleaved,runtimePrecision})
  const head=source.slice(0,source.indexOf('@compute @workgroup_size(8)'))
  const casesForGroup=ops.map(op=>{
    let code=cases[op],store=true
    if(op==='RET'){code='state[s+6u]=a;state[s]=3u;';store=false}
    else if(code.includes('continue;')){code=code.replaceAll('continue;','');store=false}
    return 'case '+OP[op]+'u:{'+code+(store?'if((flags&1u)!=0u){v=check(v);}setReg(dst,v);':'')+'}'
  }).join('\n')
  const control=`
  switch state[s]{
    case 0u:{
      let inputOffset=${HEADER}u+(data[15]+4u*lane)*STRIDE;
      setReg(1u,C(DATA_TAG|inputOffset,DATA_TAG|(inputOffset+STRIDE)));
      setReg(0u,C(DATA_TAG|(inputOffset+2u*STRIDE),DATA_TAG|(inputOffset+3u*STRIDE)));
      if(outside(getReg(0u),data[6]!=0u)){state[s]=4u;atomicAdd(&completed[0],1u);outputData[base]=fault;return;}
      if(data[5]!=0u){visit(base,0u,getReg(0u));outputData[base+2u]=1u;}
      state[s]=1u;
    }
    case 1u:{
      if(iteration>=data[1]){finish(false);return;}
      if(data[23]!=0u){setReg(2u,scalar(integer(iteration)));}storeHistory(getReg(0u));state[s+3u]=4096u;
      state[s+1u]=data[7];state[s+4u]=0u;
      if(data[6]!=0u){
        if(iteration==0u){state[s+1u]=data[8];}
        else{state[s+1u]=data[9];state[s+4u]=1u;}
      }
      state[s]=2u;
    }
    case 3u:{
      let result=getReg(state[s+6u]);let kind=state[s+4u];
      if(kind==1u){
        state[s+5u]=state[s+6u];if(data[11]!=0xffffffffu){setReg(data[11],result);}
        state[s+1u]=data[10];state[s+4u]=2u;state[s]=2u;
      }else if(kind==2u){
        if(cmpAbs(rawNorm(getReg(state[s+5u])),rawNorm(result))<=0){finish(true);return;}
        state[s+1u]=data[7];state[s+4u]=0u;state[s]=2u;
      }else{
        if(outside(result,data[6]!=0u)){finish(true);return;}
        let count=outputData[base+2u];visit(base,count,result);setReg(0u,result);
        outputData[base+2u]=count+1u;state[s+2u]=iteration+1u;state[s]=1u;
      }
    }
    default:{}
  }`
  const runBasic=`if(state[s]!=2u){return;}
  var pc=state[s+1u];budget=state[s+3u];
  for(var step=0u;step<${stepLimit}u&&state[s]==2u&&fault==0u;step++){
    if(pc>=arrayLength(&prog)/5u){fail(3u);break;}
    sp=scratchStart;
    let i=pc*5u;let op=prog[i];let dst=prog[i+1u];let a=prog[i+2u];let b=prog[i+3u];let flags=prog[i+4u];
    if(!(${ops.map(op=>'op=='+OP[op]+'u').join('||')||'false'})){break;}
    pc++;var v:C;
    switch op{${casesForGroup} default:{fail(3u);}}
  }
  state[s+1u]=pc;state[s+3u]=budget;`
  // 安い反復開始・終了・履歴保存と基本命令を同じカーネルで進める。
  // 仕事上限を共有し、重いopcodeに到達したら元のpcを保持して分割処理へ渡す。
  const combined=`var work=0u;
  loop{
    if(work>=${stepLimit}u||state[s]==4u||fault!=0u){break;}
    sp=scratchStart;iteration=state[s+2u];
    if(state[s]!=2u){
      work++;${control}
    }else{
      var pc=state[s+1u];budget=state[s+3u];
      for(;work<${stepLimit}u&&state[s]==2u&&fault==0u;work++){
        if(pc>=arrayLength(&prog)/5u){fail(3u);break;}
        sp=scratchStart;
        let i=pc*5u;let op=prog[i];let dst=prog[i+1u];let a=prog[i+2u];let b=prog[i+3u];let flags=prog[i+4u];
        if(!(${ops.map(op=>'op=='+OP[op]+'u').join('||')||'false'})){break;}
        pc++;var v:C;
        switch op{${casesForGroup} default:{fail(3u);}}
      }
      state[s+1u]=pc;state[s+3u]=budget;
      if(state[s]==2u){break;}
    }
  }`
  const resumableDivision=['DIV','DIVINT','MULDIV'].includes(name)
  const division=`if(state[s]!=2u){return;}
  let pc=state[s+1u];
  if(pc>=arrayLength(&prog)/5u){fail(3u);finish(false);return;}
  let i=pc*5u;if(prog[i]!=${OP[name]??0}u){return;}
  let dst=prog[i+1u];let a=prog[i+2u];let b=prog[i+3u];let flags=prog[i+4u];
  // 専用永続スロットはscratchの外側。商桁ごとに同じ被除数・除数・商を更新する。
  let nr=scratchStart-${RESUME_SLOTS}u*STRIDE;let ni=nr+STRIDE;let den=ni+STRIDE;
  let q=den+STRIDE;let u=q+STRIDE;let v=u+STRIDE;let realResult=v+STRIDE;
  state[s+9u]++;
  if(state[s+7u]==0u){
    let x=getReg(a);
    ${name==='DIV'?`let y=getReg(b);let guarded=(flags&2u)!=0u;
      if(alen(y.y)==0u&&canDivideAxis(y.x,guarded)){
        copyB(den,y.x);copyB(nr,shl(x.x,P));copyB(ni,shl(x.y,P));
      }else if(alen(y.x)==0u&&canDivideAxis(y.y,guarded)){
        copyB(den,y.y);copyB(nr,shl(x.y,P));copyB(ni,shl(negB(x.x),P));
      }else{
        var d=rawNorm(y);if(guarded&&cmpAbs(d,getConst(3u))<0){d=getConst(3u);}
        copyB(den,d);copyB(nr,shl(addB(mulRaw(x.x,y.x),mulRaw(x.y,y.y)),P));
        copyB(ni,shl(subB(mulRaw(x.y,y.x),mulRaw(x.x,y.y)),P));
      }`:
      name==='DIVINT'?`copyB(den,shrT(getReg(b).x,P));copyB(nr,x.x);copyB(ni,x.y);`:
      `let k=getReg(b).x;copyB(den,getReg(flags>>2u).x);copyB(nr,mulRaw(x.x,k));copyB(ni,mulRaw(x.y,k));`}
    sp=scratchStart;state[s+8u]=divideStart(nr,den,q,u,v);state[s+7u]=1u;
  }
  for(var step=0u;step<${divisionDigits}u&&fault==0u;step++){
    let count=state[s+8u];
    if(count>0u){divideDigit(q,u,v,count-1u);state[s+8u]=count-1u;}
    else{
      trim(q);
      if(state[s+7u]==1u){
        copyB(realResult,q);sp=scratchStart;state[s+8u]=divideStart(ni,den,q,u,v);state[s+7u]=2u;
      }else{
        var result=C(realResult,q);if((flags&1u)!=0u){result=check(result);}
        setReg(dst,result);state[s+1u]=pc+1u;state[s+7u]=0u;break;
      }
    }
  }`
  return head+`
@group(0) @binding(4) var<storage,read_write> state:array<u32>;
@group(0) @binding(5) var<storage,read_write> completed:array<atomic<u32>>;
var<private> s:u32;var<private> base:u32;
fn finish(escaped:bool){
  state[s]=4u;atomicAdd(&completed[0],1u);outputData[base]=fault;outputData[base+3u]=u32(escaped);
  outputData[base+1u]=u32(fault<2u&&(escaped!=(data[4]!=0u)));
}
@compute @workgroup_size(${workgroupSize})
fn main(@builtin(global_invocation_id) id:vec3u){
  lane=id.x;if(lane>=data[14]){return;}
  ${runtimePrecision?'P=data[21u];L=data[22u];STRIDE=L+2u;':''}
  s=lane*${STATE_WORDS}u;base=lane*(4u+(data[1]+1u)*pointWords());
  if(state[s]==4u){return;}fault=outputData[base];iteration=state[s+2u];
  ${interleaved?'laneMemoryBase=offset(0u);laneMemoryCount=data[14];laneMemoryIndex=lane;':''}
  scratchStart=offset(data[0]+data[18])+data[16]*STRIDE;scratchEnd=scratchStart+${SCRATCH_SLOTS}u*STRIDE;sp=scratchStart;
  ${name==='CONTROL'?control:name==='CONTROL_BASIC'?combined:resumableDivision?division:runBasic}
  if(fault!=0u){finish(fault==1u);}
}`
}

// CPUで準備するのは既存の乱数→10進→固定小数点座標と、描画に共通する設定・定数のみ。
// CPUの軌道計算や描画結果はGPU入力に含めない。
export function prepareUniversalJob(opts,randoms,{rawVisits=true,parallelZeta=true,fuseZetaTail,compactRegisters=true,memoInvariant=true}={}) {
  const {width,height,maxIter,fixedView,fixedSampling,juliaFixed}=opts
  const precision=Math.max(128,fixedView?.zoom.scale??0,fixedSampling?.zoom.scale??0,juliaFixed?.[0].scale??0)+64
  const math=fixedMath(precision),u=math.unit,formula=opts.iterationFunction||'z^2+c'
  const parsed=getParsedIteration(formula)
  const julia=opts.fractalType==='julia'||opts.fractalType==='julia-custom'
  const mask=coordinateMask(julia,opts)
  const fixed=v=>fromJSON(v).withScale(precision).bigInt
  const center=(view,fallback)=>view?view.center.map(fixed):[fallback.x,fallback.y].map(math.literal)
  const display=center(fixedView,opts.center),zoom=fixedView?fixed(fixedView.zoom):math.literal(opts.zoom)
  const sampling=fixedSampling??(opts.samplingCenter?null:fixedView)
  const source=center(sampling,opts.samplingCenter??opts.center)
  const sampleZoom=sampling?fixed(sampling.zoom):math.literal(opts.samplingZoom??opts.zoom)
  const half=2n*u*u/sampleZoom,vertical=opts.samplingAspect===undefined?half*BigInt(height)/BigInt(width):math.mul(half,math.literal(opts.samplingAspect))
  const cFixed=juliaFixed?[fixed(juliaFixed[0]),-fixed(juliaFixed[1])]:[opts.juliaRe??0,opts.juliaIm??0].map(math.literal)
  const initial=[opts.z0Real??0,opts.z0Imag??0].map(math.literal)
  const radius=parsed.seed?0n:math.abs(math.literal(opts.escapeRadius??4))
  const projection=getBuddhabrotProjection(formula,opts.fractalType)
  const span=4n*u*u,scale=zoom*BigInt(width),shiftX=span*BigInt(width)/2n,shiftY=span*BigInt(height)/2n
  if(!(scale>0n))throw Error('Unrepresentable view')
  const constants=[u,math.pi(),math.log(2n*u),math.literal(1e-12)*u,math.literal(1e20),radius*radius,
    ...display,scale,shiftX,shiftY,span*BigInt(width),span*BigInt(height),
    display[0]-shiftX/scale,display[0]+(shiftX-1n)/scale,-display[1]-(shiftY-1n)/scale,-display[1]+shiftY/scale,
    ...[projection.xx,projection.xy,projection.yx,projection.yy,projection.tx,projection.ty].map(math.literal),0n,radius,radius*181n>>8n]
  if(constants.length!==BASE_CONSTANTS)throw Error('Constant layout')
  const candidate=!parsed.seed&&radius<=64n*u?getQuadraticOrbitVariant(formula):null
  // CPUの固定点二次専用経路が用意する丸め契約だけを使う。虚部折り返しの一般式は汎用命令へ。
  const variant=['mandelbrot','tricorn','burning_ship','burning_ship_conjugate'].includes(candidate)?candidate:null
  const program=compileUniversalProgram(formula,math,constants,variant,{parallelZeta,fuseZetaTail,compactRegisters,memoInvariant,iterationCount:maxIter})
  // ceil/floor は符号付き境界でも厳密。各整数画素の左/上境界の座標を一度だけ計算。
  // 巨大な画像では定数表の領域を制限し、従来の積・シフトを使う。
  const projectionTable=width+height<=8192&&(width+height)*(Math.ceil((3*precision+128)/16)+2)*4<=4*1024**2?constants.length:0
  if(projectionTable){
    const floor=(a,b)=>a/b-(a<0n&&a%b!==0n?1n:0n)
    for(let k=1;k<width;k++)constants.push(display[0]-floor(shiftX-BigInt(k)*span,scale))
    for(let k=1;k<height;k++)constants.push(-display[1]+floor(shiftY-BigInt(k)*span,scale))
  }
  const sample=([rx,ry])=>{
    const r=opts.samplingRadius?opts.samplingRadius*Math.sqrt(rx):0,a=2*Math.PI*ry
    const x=source[0]+(opts.samplingRadius?math.literal(r*Math.cos(a)):math.mul(half,math.literal(2*rx-1)))
    const y=-source[1]+(opts.samplingRadius?math.literal(-r*Math.sin(a)):math.mul(vertical,math.literal(1-2*ry)))
    return [mask&1?cFixed[0]:x,mask&2?cFixed[1]:y,mask&4?x:initial[0],mask&8?y:initial[1]]
  }
  const historyUsed=program.used.some(x=>x==='AT'||x==='DELAY'),historyRing=historyUsed&&!program.historyFull
  const historySlots=historyUsed?(historyRing?Math.min(maxIter+1,program.historyDelay+1):maxIter+1):0
  const extent=opts.samplingRadius?math.abs(math.literal(opts.samplingRadius))+2n:null
  const inputMagnitude=[math.abs(source[0])+(extent??half),math.abs(source[1])+(extent??vertical),...cFixed.map(math.abs),...initial.map(math.abs)].reduce((a,b)=>a>b?a:b,0n)
  const inputLimbs=Math.ceil(inputMagnitude.toString(2).length/16)
  return {opts,precision,constants,samples:randoms.map(sample),sample,program,julia,convergence:!!parsed.seed,projection,variant,rawVisits,historySlots,historyRing,projectionTable,inputLimbs}
}

function packB(target,offset,value,limbs) {
  let v=value<0n?-value:value,n=0
  target[offset+1]=Number(value<0n)
  while(v) {
    if(n>=limbs)throw new RangeError('GPU working capacity')
    target[offset+2+n++]=Number(v&65535n);v>>=16n
  }
  target[offset]=n
}
function unpackB(data,offset,limbs) {
  const n=data[offset]
  if(n>limbs)throw Error('Invalid GPU limb length')
  let v=0n
  for(let i=n-1;i>=0;i--)v=v*65536n+BigInt(data[offset+2+i])
  return data[offset+1]?-v:v
}
const pipelines=new WeakMap()
const dynamicLayouts=new WeakMap()
const packedConstants=new WeakMap()
const bufferPools=new WeakMap(),POOL_BYTES=64*1024**2
function acquireBuffer(device,size,usage){
  let pool=bufferPools.get(device)
  if(!pool)bufferPools.set(device,pool={buffers:[],bytes:0})
  const at=pool.buffers.findIndex(b=>b.size===size&&b.usage===usage)
  if(at<0)return {buffer:device.createBuffer({size,usage}),reused:false}
  const buffer=pool.buffers.splice(at,1)[0];pool.bytes-=buffer.size
  return {buffer,reused:true}
}
function releaseBuffer(device,buffer){
  const pool=bufferPools.get(device)
  if(!pool||buffer.size>POOL_BYTES||buffer.mapState!=='unmapped'){buffer.destroy();return}
  pool.buffers.push(buffer);pool.bytes+=buffer.size
  while(pool.bytes>POOL_BYTES){const old=pool.buffers.shift();pool.bytes-=old.size;old.destroy()}
}

// 共有読み取り専用定数の桁と、標本毎の可変整数アリーナの桁を独立にする。
// 固定点Pは変更しない。作業桁の不足は既存のstatus=2で同じ標本を広いアリーナへ再投入する。
function compactStorageShader(code){
  if(!code.includes('index*STRIDE')||!code.includes('let n=data[a];header(dst,n,data[a+1u]);'))throw Error('Compact storage shader layout mismatch')
  return code.replace('index*STRIDE','index*(data[23]>>1u)')
    .replaceAll('(data[15]+4u*lane)*STRIDE','(data[15]+4u*lane)*(data[23]>>1u)')
    .replaceAll('inputOffset+STRIDE','inputOffset+(data[23]>>1u)')
    .replaceAll('inputOffset+2u*STRIDE','inputOffset+2u*(data[23]>>1u)')
    .replaceAll('inputOffset+3u*STRIDE','inputOffset+3u*(data[23]>>1u)')
    .replaceAll('data[23]!=0u','(data[23]&1u)!=0u')
    .replace('let n=data[a];header(dst,n,data[a+1u]);','let n=data[a];if(n>L){fail(2u);header(dst,0u,0u);return;}header(dst,n,data[a+1u]);')
    .replace('let n=max(alen(a),alen(b));var carry=0u;','let n=max(alen(a),alen(b));if(n>L){fail(2u);return r;}var carry=0u;')
    .replace('let r=allocB();var borrow=0u;header(r,alen(a),0u);','let r=allocB();if(alen(a)>L){fail(2u);return r;}var borrow=0u;header(r,alen(a),0u);')
    .replace('if(w>=alen(a)){return r;}header(r,alen(a)-w,signB(a));','if(w>=alen(a)){return r;}if(alen(a)-w>L){fail(2u);return r;}header(r,alen(a)-w,signB(a));')
    .replace('header(product,n,signB(a)^negative);','if(n>L){fail(2u);sp=mark;return out;}header(product,n,signB(a)^negative);')
}
const COMPACT_STORAGE_OPS=new Set('CONST ITERCONST SCALE COPY TUPLE REAL IMAG NEG ADD SUB MUL SQUARE CONJ FOLD ABS2 BOXFOLD QUAD JLT JLE JEQ JITER JMP JVALID RET FLOORABS DIVSMALL FAIL'.split(' '))
function compactWorkingLimbs(job){
  if(job.compactWorking!==undefined)return job.compactWorking
  const {program}=job
  if(job.precision<256||!job.projection.identity||!job.projectionTable||job.historySlots||job.convergence||program.usesIndex||program.used.some(n=>!COMPACT_STORAGE_OPS.has(n)))return job.compactWorking=0
  const cap=Math.max(16,2*job.inputLimbs+8)
  if(cap*2>preferredLimbs(job))return job.compactWorking=0
  const fits=v=>Math.ceil((v<0n?-v:v).toString(2).length/16)<=cap
  for(let i=0;i<program.words.length;i+=5){
    const op=program.words[i],a=program.words[i+2]
    if(op===OP.CONST&&!fits(job.constants[a]))return job.compactWorking=0
    if(op===OP.ITERCONST&&!job.constants.slice(a,a+2*job.opts.maxIter).every(fits))return job.compactWorking=0
  }
  return job.compactWorking=cap
}

// 固定点Pが384以上で、生整数が符号付き192bit未満なら積の切下げ値は厳密に0または-1。
// 有界な純粋演算をu32レジスタだけで処理する。範囲外はstatus=2で多倍長VMに再投入。
const SMALL_OPS=new Set('CONST ITERCONST SCALE COPY TUPLE REAL IMAG NEG ADD SUB MUL SQUARE CONJ FOLD ABS2 DIVSMALL RET JLT JLE JEQ JITER JMP'.split(' '))
function compileSmallJob(job){
  if(job.smallProgram!==undefined)return job.smallProgram
  const {program}=job
  if(job.precision<384||!job.projection.identity||!job.projectionTable||job.historySlots||job.convergence||program.usesIndex||program.memoCount||job.inputLimbs>12||job.constants[24]<=(1n<<193n)||job.constants[4]<=(1n<<193n)||program.used.some(n=>!SMALL_OPS.has(n))||program.words.length>40*5)return job.smallProgram=null
  const words=program.words,code=[];let emitted=0,maxPath=0,paths=0
  const fits=value=>Math.ceil((value<0n?-value:value).toString(2).length/16)<=12
  for(let i=0;i<words.length;i+=5){
    const [op,,a,b,flags]=words.slice(i,i+5)
    if(op===OP.CONST&&!fits(job.constants[a]))return job.smallProgram=null
    if(op===OP.ITERCONST&&!job.constants.slice(a,a+2*job.opts.maxIter).every(fits))return job.smallProgram=null
    if(op===OP.SCALE){const n=flags&2?job.opts.maxIter:1;for(let k=0;k<n;k++){const shift=job.constants[b+2*k+1];if(shift<=-32n||shift>=32n)return job.smallProgram=null}}
  }
  function path(pc,regs,count,depth){
    while(pc<words.length/5){
      if(++emitted>56||++count>20||depth>4)throw Error('small path limit')
      const [opcode,dst,a,b,flags]=words.slice(pc*5,pc*5+5),name=opcodeNames[opcode]
      const get=r=>{const v=regs.get(r);if(!v)throw Error('small undefined value');return v}
      if(name==='RET'){paths++;maxPath=Math.max(count,maxPath);code.push('return '+get(a)+';');return}
      if(name==='JMP'){if(flags<=pc)throw Error('small loop');pc=flags;continue}
      if(['JLT','JLE','JEQ','JITER'].includes(name)){
        if(flags<=pc)throw Error('small loop')
        const test=name==='JITER'?`data[ca(${a}u+iteration)]!=0u`:`icmp(${get(a)}.x,${get(b)}.x)${name==='JLT'?'<':name==='JLE'?'<=':'=='}0`
        code.push('if('+test+'){');path(flags,new Map(regs),count,depth+1);code.push('}else{');path(pc+1,new Map(regs),count,depth+1);code.push('}');return
      }
      let expr
      if(name==='CONST')expr=`scalar(load(ca(${a}u)))`
      else if(name==='ITERCONST')expr=`C(load(ca(${a}u+2u*iteration)),load(ca(${a}u+2u*iteration+1u)))`
      else if(name==='SCALE')expr=`cscale(${get(a)},${b}u+select(0u,2u*iteration,${(flags&2)!==0}))`
      else if(name==='COPY')expr=get(a)
      else if(name==='TUPLE')expr=`C(${get(a)}.x,${get(b)}.x)`
      else if(name==='REAL'||name==='IMAG')expr=`scalar(${get(a)}.${name==='REAL'?'x':'y'})`
      else if(name==='NEG')expr=`cneg(${get(a)})`
      else if(name==='ADD'||name==='SUB'||name==='MUL')expr=`c${name.toLowerCase()}(${get(a)},${get(b)})`
      else if(name==='SQUARE')expr=`cmul(${get(a)},${get(a)})`
      else if(name==='CONJ')expr=`C(${get(a)}.x,ineg(${get(a)}.y))`
      else if(name==='FOLD')expr=`C(iabs(${get(a)}.x),iabs(${get(a)}.y))`
      else if(name==='ABS2')expr='scalar(izero())'
      else if(name==='DIVSMALL')expr=`cdivSmall(${get(a)},${b}u,${(flags&2)!==0})`
      else throw Error('small op')
      const id='v'+emitted;code.push('let '+id+'='+expr+';if(fault!=0u){return scalar(izero());}');regs.set(dst,id);pc++
    }
    throw Error('small no return')
  }
  try{path(program.step,new Map([[0,'z0'],[1,'c0']]),0,0)}catch{return job.smallProgram=null}
  if(paths>8)return job.smallProgram=null
  return job.smallProgram={source:'fn calc(z0:C,c0:C)->C{'+code.join('\n')+'\nreturn scalar(izero());}',paths,emitted,maxPath}
}
const SMALL_MEM_WORDS=14
function smallShader(compiled,iterations,workgroupSize){
  return /* wgsl */`
@group(0) @binding(0) var<storage,read> prog:array<u32>;
@group(0) @binding(1) var<storage,read> data:array<u32>;
@group(0) @binding(2) var<storage,read_write> mem:array<u32>;
@group(0) @binding(3) var<storage,read_write> outputData:array<u32>;
@group(0) @binding(4) var<storage,read_write> state:array<u32>;
@group(0) @binding(5) var<storage,read_write> completed:array<atomic<u32>>;
struct I { w:array<u32,6>, sign:u32 }
struct C { x:I, y:I }
var<private> fault:u32;var<private> iteration:u32;var<private> lane:u32;var<private> s:u32;var<private> base:u32;var<private> stride:u32;
fn izero()->I{var r:I;return r;}
fn scalar(a:I)->C{return C(a,izero());}
fn ca(index:u32)->u32{return ${HEADER}u+index*(data[23]>>1u);}
fn iz(a:I)->bool{return (a.w[0]|a.w[1]|a.w[2]|a.w[3]|a.w[4]|a.w[5])==0u;}
fn norm(a:I)->I{var r=a;if(iz(r)){r.sign=0u;}return r;}
fn ineg(a:I)->I{var r=a;if(!iz(r)){r.sign^=1u;}return r;}
fn iabs(a:I)->I{var r=a;r.sign=0u;return r;}
fn load(a:u32)->I{
  var r:I;let n=data[a];if(n>12u){fault=2u;return r;}r.sign=data[a+1u];
  for(var j=0u;j<n;j++){r.w[j/2u]|=data[a+2u+j]<<(16u*(j%2u));}return norm(r);
}
fn icmpAbs(a:I,b:I)->i32{for(var j=6u;j>0u;j--){let x=a.w[j-1u];let y=b.w[j-1u];if(x!=y){return select(-1,1,x>y);}}return 0;}
fn icmp(a:I,b:I)->i32{if(a.sign!=b.sign){return select(1,-1,a.sign!=0u);}return icmpAbs(a,b)*select(1,-1,a.sign!=0u);}
fn cmpData(a:I,index:u32)->i32{let offset=ca(index);if(data[offset]>12u){return select(-1,1,data[offset+1u]!=0u);}return icmp(a,load(offset));}
fn iaddAbs(a:I,b:I,sign:u32)->I{var carry=0u;let t0=a.w[0]+b.w[0];let u0=t0+carry;carry=u32(t0<a.w[0]||u0<t0);let t1=a.w[1]+b.w[1];let u1=t1+carry;carry=u32(t1<a.w[1]||u1<t1);let t2=a.w[2]+b.w[2];let u2=t2+carry;carry=u32(t2<a.w[2]||u2<t2);let t3=a.w[3]+b.w[3];let u3=t3+carry;carry=u32(t3<a.w[3]||u3<t3);let t4=a.w[4]+b.w[4];let u4=t4+carry;carry=u32(t4<a.w[4]||u4<t4);let t5=a.w[5]+b.w[5];let u5=t5+carry;carry=u32(t5<a.w[5]||u5<t5);if(carry!=0u){fault=2u;}return norm(I(array<u32,6>(u0,u1,u2,u3,u4,u5),sign));}
fn isubAbs(a:I,b:I,sign:u32)->I{var borrow=0u;let t0=a.w[0]-b.w[0];let u0=t0-borrow;borrow=u32(a.w[0]<b.w[0]||t0<borrow);let t1=a.w[1]-b.w[1];let u1=t1-borrow;borrow=u32(a.w[1]<b.w[1]||t1<borrow);let t2=a.w[2]-b.w[2];let u2=t2-borrow;borrow=u32(a.w[2]<b.w[2]||t2<borrow);let t3=a.w[3]-b.w[3];let u3=t3-borrow;borrow=u32(a.w[3]<b.w[3]||t3<borrow);let t4=a.w[4]-b.w[4];let u4=t4-borrow;borrow=u32(a.w[4]<b.w[4]||t4<borrow);let t5=a.w[5]-b.w[5];let u5=t5-borrow;borrow=u32(a.w[5]<b.w[5]||t5<borrow);return norm(I(array<u32,6>(u0,u1,u2,u3,u4,u5),sign));}
fn iadd(a:I,b:I)->I{if(iz(a)){return b;}if(iz(b)){return a;}if(a.sign==b.sign){return iaddAbs(a,b,a.sign);}if(icmpAbs(a,b)>=0){return isubAbs(a,b,a.sign);}return isubAbs(b,a,b.sign);}
fn isub(a:I,b:I)->I{return iadd(a,ineg(b));}
fn imulF(a:I,b:I)->I{var r:I;if(a.sign!=b.sign&&!iz(a)&&!iz(b)){r.w[0]=1u;r.sign=1u;}return r;}
fn cadd(a:C,b:C)->C{return C(iadd(a.x,b.x),iadd(a.y,b.y));}
fn csub(a:C,b:C)->C{return C(isub(a.x,b.x),isub(a.y,b.y));}
fn cneg(a:C)->C{return C(ineg(a.x),ineg(a.y));}
fn cmul(a:C,b:C)->C{return C(isub(imulF(a.x,b.x),imulF(a.y,b.y)),iadd(imulF(a.x,b.y),imulF(a.y,b.x)));}
fn idivSmall(a:I,d:u32)->I{if(d==0u){fault=2u;return izero();}var rem=0u;let x5=a.w[5];let h5=(rem<<16u)|(x5>>16u);let q5=h5/d;rem=h5-q5*d;let l5=(rem<<16u)|(x5&65535u);let t5=l5/d;rem=l5-t5*d;let v5=(q5<<16u)|t5;let x4=a.w[4];let h4=(rem<<16u)|(x4>>16u);let q4=h4/d;rem=h4-q4*d;let l4=(rem<<16u)|(x4&65535u);let t4=l4/d;rem=l4-t4*d;let v4=(q4<<16u)|t4;let x3=a.w[3];let h3=(rem<<16u)|(x3>>16u);let q3=h3/d;rem=h3-q3*d;let l3=(rem<<16u)|(x3&65535u);let t3=l3/d;rem=l3-t3*d;let v3=(q3<<16u)|t3;let x2=a.w[2];let h2=(rem<<16u)|(x2>>16u);let q2=h2/d;rem=h2-q2*d;let l2=(rem<<16u)|(x2&65535u);let t2=l2/d;rem=l2-t2*d;let v2=(q2<<16u)|t2;let x1=a.w[1];let h1=(rem<<16u)|(x1>>16u);let q1=h1/d;rem=h1-q1*d;let l1=(rem<<16u)|(x1&65535u);let t1=l1/d;rem=l1-t1*d;let v1=(q1<<16u)|t1;let x0=a.w[0];let h0=(rem<<16u)|(x0>>16u);let q0=h0/d;rem=h0-q0*d;let l0=(rem<<16u)|(x0&65535u);let t0=l0/d;rem=l0-t0*d;let v0=(q0<<16u)|t0;return norm(I(array<u32,6>(v0,v1,v2,v3,v4,v5),a.sign));}
fn cdivSmall(a:C,d:u32,negative:bool)->C{let r=C(idivSmall(a.x,d),idivSmall(a.y,d));if(negative){return cneg(r);}return r;}
fn low(a:u32)->u32{var result=0u;let n=data[a];if(n>0u){result=data[a+2u];}if(n>1u){result|=data[a+3u]<<16u;}return result;}
fn iscale(a:I,factor:u32,negative:u32,shift:i32)->I{
  if(factor==0u||iz(a)){return izero();}if(factor==1u&&shift==0){return selectSmallSign(a,negative);}
  if(shift<= -32||shift>=32){fault=2u;return izero();}var carry=0u;
let lo0=(a.w[0]&65535u)*factor+carry;let hi0=(a.w[0]>>16u)*factor+(lo0>>16u);let p0=(lo0&65535u)|(hi0<<16u);carry=hi0>>16u;
let lo1=(a.w[1]&65535u)*factor+carry;let hi1=(a.w[1]>>16u)*factor+(lo1>>16u);let p1=(lo1&65535u)|(hi1<<16u);carry=hi1>>16u;
let lo2=(a.w[2]&65535u)*factor+carry;let hi2=(a.w[2]>>16u)*factor+(lo2>>16u);let p2=(lo2&65535u)|(hi2<<16u);carry=hi2>>16u;
let lo3=(a.w[3]&65535u)*factor+carry;let hi3=(a.w[3]>>16u)*factor+(lo3>>16u);let p3=(lo3&65535u)|(hi3<<16u);carry=hi3>>16u;
let lo4=(a.w[4]&65535u)*factor+carry;let hi4=(a.w[4]>>16u)*factor+(lo4>>16u);let p4=(lo4&65535u)|(hi4<<16u);carry=hi4>>16u;
let lo5=(a.w[5]&65535u)*factor+carry;let hi5=(a.w[5]>>16u)*factor+(lo5>>16u);let p5=(lo5&65535u)|(hi5<<16u);carry=hi5>>16u;
  let p6=carry;let sign=a.sign^negative;
  if(shift==0){if(p6!=0u){fault=2u;return izero();}return norm(I(array<u32,6>(p0,p1,p2,p3,p4,p5),sign));}
  if(shift>0){let t=u32(shift);if((p6>>t)!=0u){fault=2u;return izero();}
    let r=I(array<u32,6>((p0>>t)|(p1<<(32u-t)),(p1>>t)|(p2<<(32u-t)),(p2>>t)|(p3<<(32u-t)),(p3>>t)|(p4<<(32u-t)),(p4>>t)|(p5<<(32u-t)),(p5>>t)|(p6<<(32u-t))),sign);
    if(sign!=0u&&(p0&((1u<<t)-1u))!=0u){var one:I;one.w[0]=1u;return iaddAbs(r,one,1u);}return norm(r);
  }
  let t=u32(-shift);if(p6!=0u||(p5>>(32u-t))!=0u){fault=2u;return izero();}
  return norm(I(array<u32,6>(p0<<t,(p1<<t)|(p0>>(32u-t)),(p2<<t)|(p1>>(32u-t)),(p3<<t)|(p2>>(32u-t)),(p4<<t)|(p3>>(32u-t)),(p5<<t)|(p4>>(32u-t))),sign));
}
fn selectSmallSign(a:I,negative:u32)->I{if(negative!=0u){return ineg(a);}return a;}
fn cscale(a:C,index:u32)->C{let f=ca(index);let e=ca(index+1u);let shift=i32(low(e))*select(1,-1,data[e+1u]!=0u);return C(iscale(a.x,low(f),data[f+1u],shift),iscale(a.y,low(f),data[f+1u],shift));}
${compiled.source}
fn boundary(a:I,offset:u32,k:u32,descending:bool)->bool{let order=cmpData(a,offset+k-1u);return select(order>=0,order<=0,descending);}
fn pixel(a:I,offset:u32,length:u32,descending:bool,previous:i32)->i32{
  var lo=0u;var hi=length;
  if(previous>=0&&u32(previous)<length){let p=u32(previous);if(p>0u&&!boundary(a,offset,p,descending)){
    hi=p;if(p==1u||boundary(a,offset,p-1u,descending)){return i32(p-1u);}hi=p-1u;
  }else{lo=p;if(p+1u>=length||!boundary(a,offset,p+1u,descending)){return previous;}lo=p+1u;if(lo+1u>=length||!boundary(a,offset,lo+1u,descending)){return i32(lo);}lo++;}}
  while(lo+1u<hi){let mid=(lo+hi)/2u;if(boundary(a,offset,mid,descending)){lo=mid;}else{hi=mid;}}return i32(lo);
}
fn project(z:C,previous:vec2i)->vec2i{var x=-1;var y=-1;
  if(cmpData(z.x,13u)>=0&&cmpData(z.x,14u)<=0){x=pixel(z.x,data[20],data[2],false,previous.x);}
  if(cmpData(z.y,15u)>=0&&cmpData(z.y,16u)<=0){y=pixel(z.y,data[20]+data[2]-1u,data[3],true,previous.y);}return vec2i(x,y);
}
fn pointWords()->u32{return select(2u,2u+2u*stride,data[17]!=0u);}
fn storeOut(k:u32,a:I){var n=12u;while(n>0u&&((a.w[(n-1u)/2u]>>(16u*((n-1u)%2u)))&65535u)==0u){n--;}
  outputData[k]=n;outputData[k+1u]=a.sign;for(var j=0u;j<n;j++){outputData[k+2u+j]=(a.w[j/2u]>>(16u*(j%2u)))&65535u;}}
fn visit(z:C){let n=outputData[base+2u];let k=base+4u+n*pointWords();var previous=vec2i(-1,-1);
  if(n>0u){let prev=k-pointWords();previous=vec2i(bitcast<i32>(outputData[prev]),bitcast<i32>(outputData[prev+1u]));}
  let v=project(z,previous);outputData[k]=bitcast<u32>(v.x);outputData[k+1u]=bitcast<u32>(v.y);
  if(data[17]!=0u){storeOut(k+2u,z.x);storeOut(k+2u+stride,z.y);}outputData[base+2u]=n+1u;
}
fn saveI(a:I,offset:u32){for(var j=0u;j<6u;j++){mem[(offset+j)*data[14]+lane]=a.w[j];}mem[(offset+6u)*data[14]+lane]=a.sign;}
fn loadI(offset:u32)->I{var r:I;for(var j=0u;j<6u;j++){r.w[j]=mem[(offset+j)*data[14]+lane];}r.sign=mem[(offset+6u)*data[14]+lane];return r;}
fn finish(){state[s]=4u;state[s+2u]=iteration;atomicAdd(&completed[0],1u);outputData[base]=fault;outputData[base+1u]=u32(fault==0u&&data[4]!=0u);outputData[base+3u]=0u;}
@compute @workgroup_size(${workgroupSize})
fn main(@builtin(global_invocation_id) id:vec3u){lane=id.x;if(lane>=data[14]){return;}
  stride=data[22u]+2u;s=lane*${STATE_WORDS}u;base=lane*(4u+(data[1]+1u)*pointWords());
  if(state[s]==4u){return;}fault=0u;iteration=state[s+2u];
  let inputOffset=ca(data[15]+4u*lane);let step=data[23]>>1u;let c=C(load(inputOffset),load(inputOffset+step));var z:C;
  if(state[s]==0u){z=C(load(inputOffset+2u*step),load(inputOffset+3u*step));if(fault!=0u){finish();return;}if(data[5]!=0u){visit(z);}state[s]=1u;}
  else{z=C(loadI(0u),loadI(7u));}
  if(fault!=0u){finish();return;}
  for(var k=0u;k<${iterations}u;k++){
    if(iteration>=data[1]){finish();return;}
    z=calc(z,c);if(fault!=0u){finish();return;}visit(z);if(fault!=0u){finish();return;}iteration++;
  }
  saveI(z.x,0u);saveI(z.y,7u);state[s+2u]=iteration;
}`
}

const MAX_PIPELINES=48
async function getDynamicStages(device,job,limbs,execution={}){
  const {precision,program}=job,workgroupSize=execution.workgroupSize??32
  const workers=program.used.includes('ZSUM')?(execution.zetaWorkers??16):0
  let cache=pipelines.get(device)
  if(!cache)pipelines.set(device,cache=new Map())
  const fuseControl=execution.fuseControl??true
    const interleaved=(execution.interleaved??false)&&!workers
    const workBudget=execution.stepsPerDispatch??(fuseControl?(precision<=512?128:precision<=2048?64:32):32)
    // 一つのGPUDevice内で、式の他の命令が異なっても共通カーネルを再利用する。
    // 一時的な倍率/式変更の列でパイプラインを無制限に保持しない。
    if(!dynamicLayouts.has(device)){
      const bindLayout=device.createBindGroupLayout({entries:[
        ...['read-only-storage','read-only-storage','storage','storage','storage','storage'].map((type,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type}})),
      ]})
      dynamicLayouts.set(device,{bindLayout,layout:device.createPipelineLayout({bindGroupLayouts:[bindLayout]})})
    }
    const layout=dynamicLayouts.get(device)
    const bindLayout=layout.bindLayout
    const small=execution.smallConfiguration?compileSmallJob(job):null
    const smallIterations=Math.max(1,Math.min(256,execution.smallIterations??64))
    const groups=small?[['SMALL',[]]]:dynamicGroups(program,fuseControl)
    const compiled=await Promise.all(groups.map(async ([name,ops])=>{
      ops=ops.slice().sort()
      const steps=['BASIC','CONTROL_BASIC'].includes(name)?workBudget:1
      const runtimePrecision=execution.runtimePrecision!==false&&!['ZSUM_TERMS','ZSUM_REDUCE','ZTAIL'].includes(name)
      const stageKey=['stage',runtimePrecision?'runtime':precision,runtimePrecision?'runtime':limbs,name,...ops,steps,execution.divisionDigits??8,execution.tailChunk??4,workgroupSize,Number(interleaved),...(execution.compactConfiguration?['compact-storage']:[]),...(small?[smallIterations,small.source]:[])].join(':')
      let future=cache.get(stageKey)
      execution.onPipeline?.({name,reused:!!future})
      if(future)cache.delete(stageKey)
      else{
        future=(async()=>{
          const source=small?smallShader(small,smallIterations,workgroupSize):dynamicShader(precision,limbs,name,ops,steps,execution.divisionDigits??8,execution.tailChunk??4,workgroupSize,interleaved,runtimePrecision)
          const shader=device.createShaderModule({code:!small&&execution.compactConfiguration?compactStorageShader(source):source,label:'Universal resumable GPU '+name})
          const info=await shader.getCompilationInfo()
          if(info.messages.some(m=>m.type==='error'))throw Error(info.messages.map(m=>m.lineNum+':'+m.linePos+': '+m.message).join('\n'))
          return device.createComputePipelineAsync({layout:layout.layout,compute:{module:shader,entryPoint:'main'}})
        })()
      }
      cache.set(stageKey,future)
      while(cache.size>MAX_PIPELINES)cache.delete(cache.keys().next().value)
      try{return [name,await future]}
      catch(error){if(cache.get(stageKey)===future)cache.delete(stageKey);throw error}
    }))
    return {bindLayout,stages:new Map(compiled)}
}
async function runBatch(device,job,indices,limbs,split,execution={}) {
  const {opts,precision,program,constants,samples,convergence,julia,projection}=job
  const workgroupSize=execution.workgroupSize??32
  const dynamic=split==='dynamic',reserved=dynamic?RESUME_SLOTS:0,workers=dynamic&&program.used.includes('ZSUM')?(execution.zetaWorkers??16):0
  const stride=limbs+2,pointStride=job.rawVisits?2+2*stride:2,outputStride=4+(opts.maxIter+1)*pointStride
  const compactConfiguration=dynamic&&execution.compactStorage===true&&compactWorkingLimbs(job)>0&&limbs<preferredLimbs(job)
  const smallConfiguration=compactConfiguration&&execution.smallRegisters===true&&!!compileSmallJob(job)
  const dataLimbs=compactConfiguration?preferredLimbs(job):limbs,dataStride=dataLimbs+2
  const configuration=new Uint32Array(HEADER+(constants.length+indices.length*4)*dataStride)
  configuration.set([program.registers,opts.maxIter,opts.width,opts.height,Number(opts.mode==='antibuddha'),Number(julia),Number(convergence),
    program.step,program.seed,program.residual,program.tolerance,program.binding,workers,Number(projection.identity),indices.length,constants.length,reserved,Number(job.rawVisits),job.historySlots,Number(job.historyRing),job.projectionTable,precision,limbs,Number(program.usesIndex)+(compactConfiguration?dataStride*2:0)])
  // 同じ画角の画素境界と式定数を各バッチでBigIntから再パックしない。
  let packed=packedConstants.get(constants)
  if(!packed||packed.limbs!==dataLimbs){
    const words=new Uint32Array(constants.length*dataStride)
    constants.forEach((v,i)=>packB(words,i*dataStride,v,dataLimbs))
    packed={limbs:dataLimbs,words};packedConstants.set(constants,packed)
  }
  configuration.set(packed.words,HEADER)
  indices.forEach((index,i)=>samples[index].forEach((v,j)=>packB(configuration,HEADER+(constants.length+i*4+j)*dataStride,v,dataLimbs)))
  let cache=pipelines.get(device)
  if(!cache)pipelines.set(device,cache=new Map())
  const key=[precision,limbs,...program.used].join(':')
  async function compile(key,code,layout){
    if(!cache.has(key)){
      const shader=device.createShaderModule({code,label:'Universal fixed-point GPU prototype'})
      const info=await shader.getCompilationInfo()
      if(info.messages.some(m=>m.type==='error'))throw Error(info.messages.map(m=>m.lineNum+':'+m.linePos+': '+m.message).join('\n'))
      cache.set(key,device.createComputePipelineAsync({layout,compute:{module:shader,entryPoint:'main'}}))
    }
    return cache.get(key)
  }
  let pipeline,commands,stages,bindLayout,commandStride
  if(dynamic){
    ;({bindLayout,stages}=await getDynamicStages(device,job,limbs,{...execution,compactConfiguration,smallConfiguration}))
  }else if(split){
    if(convergence)throw Error('Split prototype: convergence scheduling not implemented')
    commands=splitCommands(program,opts)
    bindLayout=device.createBindGroupLayout({entries:[
      ...['read-only-storage','read-only-storage','storage','storage'].map((type,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type}})),
      {binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',hasDynamicOffset:true,minBindingSize:16}},
    ]})
    const layout=device.createPipelineLayout({bindGroupLayouts:[bindLayout]})
    stages=new Map()
    for(const name of new Set(commands.map(c=>c.name))){
      // 分割試作のレイアウトはジョブごとに構成するため、pipelineはジョブ内で共有する。
      const shader=device.createShaderModule({code:splitShader(precision,limbs,name),label:'Universal GPU stage '+name})
      const info=await shader.getCompilationInfo()
      if(info.messages.some(m=>m.type==='error'))throw Error(info.messages.map(m=>m.lineNum+':'+m.linePos+': '+m.message).join('\n'))
      stages.set(name,await device.createComputePipelineAsync({layout,compute:{module:shader,entryPoint:'main'}}))
    }
    commandStride=Math.max(16,device.limits.minUniformBufferOffsetAlignment)
  }else pipeline=await compile(key,vmShader(precision,limbs,program.used),'auto')
  const buffers=[],clear=[]
  const reuse=dynamic&&!workers&&execution.reuseBuffers===true
  let recyclable=false,reusedBytes=0
  const allocate=(size,usage,zero=false)=>{
    if(!Number.isSafeInteger(size)||size>device.limits.maxBufferSize||size>device.limits.maxStorageBufferBindingSize||size>0x80000000*4)
      throw new RangeError('GPU buffer capacity')
    if(reuse&&zero)usage|=GPUBufferUsage.COPY_DST
    const row=reuse?acquireBuffer(device,size,usage):{buffer:device.createBuffer({size,usage}),reused:false}
    const b=row.buffer;buffers.push(b)
    if(row.reused){reusedBytes+=b.size;if(zero)clear.push(b)}
    return b
  }
  try {
    const upload=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST
    const p=allocate(program.words.byteLength,upload),d=allocate(configuration.byteLength,upload)
    const m=allocate(indices.length*(smallConfiguration?SMALL_MEM_WORDS:((program.registers+job.historySlots)*2+SCRATCH_SLOTS+reserved+workers*ZETA_WORK_SLOTS)*stride)*4,GPUBufferUsage.STORAGE,true)
    const out=allocate(indices.length*outputStride*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,true)
    const read=allocate(out.size,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ)
    device.queue.writeBuffer(p,0,program.words);device.queue.writeBuffer(d,0,configuration)
    const entries=[p,d,m,out].map((buffer,binding)=>({binding,resource:{buffer}}))
    let encoder=device.createCommandEncoder()
    let sweeps=0,slices=0,lastStates=null,finalStateRead=null,stateReadBytes=0,allCompleted=false
    if(dynamic){
      const state=allocate(indices.length*STATE_WORDS*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,true)
      const completed=allocate(4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,true)
      const stateRead=allocate(state.size,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ)
      const counterRead=allocate(4,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ)
      const bind=device.createBindGroup({layout:bindLayout,entries:[...entries,{binding:4,resource:{buffer:state}},{binding:5,resource:{buffer:completed}}]})
      for(const buffer of clear)encoder.clearBuffer(buffer)
      const maxSweeps=execution.maxSweeps??65536,inspect=!!execution.onSlice||execution.fullStateReadback===true
      let chunk=execution.chunkSweeps??16,finished=false
      for(;sweeps<maxSweeps&&!finished;){
        if(execution.cancelled?.())break
        const steps=Math.min(chunk,maxSweeps-sweeps),sliceStart=performance.now()
        for(let i=0;i<steps;i++){
          const pass=encoder.beginComputePass()
          for(const [name,pipeline]of stages){
            pass.setPipeline(pipeline);pass.setBindGroup(0,bind);
            pass.dispatchWorkgroups(Math.ceil(name==='ZSUM_TERMS'?indices.length*workers/32:name==='ZSUM_REDUCE'?indices.length/8:indices.length/workgroupSize))
          }
          pass.end()
        }
        // 通常のスケジューリングではGPU内の完了カウンター4byteだけを取得する。
        // 各laneのpc、履歴、部分商などの状態はGPU側に置いたまま、最後に一度だけ読む。
        const progress=inspect?stateRead:counterRead,bytes=inspect?state.size:4
        encoder.copyBufferToBuffer(inspect?state:completed,0,progress,0,bytes);device.queue.submit([encoder.finish()])
        await progress.mapAsync(GPUMapMode.READ)
        const view=new Uint32Array(progress.getMappedRange())
        let completedCount=0
        if(inspect){lastStates=view.slice();for(let i=0;i<indices.length;i++)completedCount+=Number(lastStates[i*STATE_WORDS]===4)}
        else completedCount=view[0]
        progress.unmap();stateReadBytes+=bytes;sweeps+=steps;slices++
        finished=completedCount===indices.length;allCompleted=finished
        if(execution.onSlice)execution.onSlice({sweeps,states:Array.from(lastStates)})
        if(execution.targetSliceMs&&!finished){
          const elapsed=Math.max(0.1,performance.now()-sliceStart)
          const target=Math.round(chunk*execution.targetSliceMs/elapsed)
          chunk=Math.max(1,Math.min(execution.maxChunkSweeps??64,chunk*2,Math.max(Math.floor(chunk/2),target)))
          if(completedCount*2>=indices.length)chunk=Math.min(chunk,16)
        }
        encoder=device.createCommandEncoder()
      }
      if((!inspect||!lastStates)&&(!allCompleted||job.rawVisits||execution.captureState===true)){encoder.copyBufferToBuffer(state,0,stateRead,0,state.size);finalStateRead=stateRead;stateReadBytes+=state.size}
    }else if(split){
      const commandWords=new Uint32Array(commands.length*commandStride/4)
      commands.forEach((c,i)=>commandWords.set([c.pc,c.n,0,0],i*commandStride/4))
      const commandBuffer=allocate(commandWords.byteLength,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST)
      device.queue.writeBuffer(commandBuffer,0,commandWords)
      const bind=device.createBindGroup({layout:bindLayout,entries:[...entries,{binding:4,resource:{buffer:commandBuffer,size:16}}]})
      for(const [i,c] of commands.entries()){
        const pass=encoder.beginComputePass()
        pass.setPipeline(stages.get(c.name));pass.setBindGroup(0,bind,[i*commandStride])
        pass.dispatchWorkgroups(Math.ceil(indices.length/8));pass.end()
      }
    }else{
      const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries})
      const pass=encoder.beginComputePass()
      pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(Math.ceil(indices.length/8));pass.end()
    }
    encoder.copyBufferToBuffer(out,0,read,0,out.size);device.queue.submit([encoder.finish()])
    await Promise.all([read.mapAsync(GPUMapMode.READ),...(finalStateRead?[finalStateRead.mapAsync(GPUMapMode.READ)]:[])])
    const data=new Uint32Array(read.getMappedRange()).slice();read.unmap()
    if(finalStateRead){lastStates=new Uint32Array(finalStateRead.getMappedRange()).slice();finalStateRead.unmap()}
    const rows=indices.map((index,i)=>{
      const start=i*outputStride,status=dynamic&&!allCompleted&&lastStates?.[i*STATE_WORDS]!==4?4:data[start],keep=!!data[start+1],n=data[start+2],escaped=!!data[start+3]
      if(status>=2)return {index,status,keep:false,visits:[]}
      if(n>opts.maxIter+1)throw Error('Invalid GPU orbit length')
      const points=new Int32Array(n*2)
      for(let j=0;j<n;j++){const k=start+4+j*pointStride;points[j*2]=data[k]|0;points[j*2+1]=data[k+1]|0;}
      const visits=job.rawVisits?Array.from({length:n},(_,j)=>{
        const k=start+4+j*pointStride
        return {pixel:[data[k]|0,data[k+1]|0],z:[unpackB(data,k+2,limbs),unpackB(data,k+2+stride,limbs)]}
      }):undefined
      return {index,status,keep,escaped,visits,points,sweeps,slices,stateReadBytes,reusedBytes,divisionDispatches:lastStates?.[i*STATE_WORDS+9]}
    })
    recyclable=true;return rows
  }finally{for(const b of buffers){if(reuse&&recyclable)releaseBuffer(device,b);else b.destroy()}}
}

// 一標本全履歴がアドレス可能な場合は、標本を連続したメモリーページに分割する。
// バッファ上限を超えることとlimb不足を区別し、桁不足だけを容量を増やして再投入する。
export function universalPageCapacity(device,job,limbs,split,requested=8,maxPageBytes=Infinity,zetaWorkers=16,dataLimbs=limbs,small=false){
  const stride=limbs+2,cap=Math.min(device.limits.maxStorageBufferBindingSize,device.limits.maxBufferSize,0x80000000*4,maxPageBytes)
  const dataStride=dataLimbs+2,constantBytes=(HEADER+job.constants.length*dataStride)*4,pointWords=job.rawVisits?2+2*stride:2
  const workers=split==='dynamic'&&job.program.used.includes('ZSUM')?zetaWorkers:0
  const memoryBytes=small?SMALL_MEM_WORDS*4:((job.program.registers+job.historySlots)*2+SCRATCH_SLOTS+(split==='dynamic'?RESUME_SLOTS:0)+workers*ZETA_WORK_SLOTS)*stride*4
  const outputBytes=(4+(job.opts.maxIter+1)*pointWords)*4
  const capacity=Math.max(0,Math.min(requested,device.limits.maxComputeWorkgroupsPerDimension*8,workers?Math.floor(device.limits.maxComputeWorkgroupsPerDimension*32/workers):Infinity,
    Math.floor((cap-constantBytes)/(4*dataStride*4)),Math.floor(cap/memoryBytes),Math.floor(cap/outputBytes),Math.floor(cap/(STATE_WORDS*4))))
  return {capacity,memoryBytes,outputBytes,constantBytes,cap}
}

// 画素境界を定数表で照合する基本命令だけの式は、投影用の約3P桁を最初から確保する必要がない。
function preferredLimbs(job){
  const standard=Math.ceil((3*job.precision+128)/16)
  const compact=job.projectionTable&&job.program.used.every(n=>SIMPLE_OPS.has(n))?Math.ceil((2*job.precision+160)/16):standard
  return job.minimumLimbs??=(job.constants.reduce((n,v)=>Math.max(n,Math.ceil((v<0n?-v:v).toString(2).length/16)),compact))
}
// Pは変えず作業桁だけを増やし、未完了標本を同じ番号で再投入する。
// 取消・仕事量上限・バッファ不足は確定標本と別に残す。
export async function executeUniversalJob(device,job,{initialLimbs,maxRetries=Infinity,batchSize=8,split=false,...execution}={}) {
  for(const v of [execution.stepsPerDispatch??32,execution.divisionDigits??8,execution.chunkSweeps??16,execution.zetaWorkers??16,execution.tailChunk??4,execution.workgroupSize??32,batchSize]){
    if(!Number.isSafeInteger(v)||v<1||v>65536)throw new RangeError('Invalid GPU scheduling budget')
  }
  const compact=split==='dynamic'&&execution.compactStorage===true?compactWorkingLimbs(job):0
  let limbs=Math.max(2,initialLimbs??(compact||preferredLimbs(job)))
  const standardLimbs=Math.ceil((3*job.precision+128)/16)
  let pending=job.samples.map((_,i)=>i),results=Array(pending.length),attempts=0,rounds=[],unresolved=[],pages=[]
  for(let r=0;r<=maxRetries&&pending.length;r++,limbs=initialLimbs===undefined&&limbs<standardLimbs?standardLimbs:limbs*2){
    const next=[];let at=0
    const page=universalPageCapacity(device,job,limbs,split,batchSize,execution.maxPageBytes,execution.zetaWorkers,compact&&limbs<preferredLimbs(job)?preferredLimbs(job):limbs,!!(compact&&limbs<preferredLimbs(job)&&execution.smallRegisters&&compileSmallJob(job)))
    if(page.capacity<1){
      unresolved.push(...pending.map(index=>({index,status:5})));pending=[];break
    }
    for(;at<pending.length;at+=page.capacity){
      if(execution.cancelled?.()){unresolved.push(...pending.slice(at).map(index=>({index,status:4})));break;}
      const ids=pending.slice(at,at+page.capacity);let got
      try{got=await runBatch(device,job,ids,limbs,split,execution);}
      catch(error){if(!(error instanceof RangeError))throw error;next.push(...ids);continue;}
      attempts+=ids.length
      pages.push({firstIndex:ids[0],samples:ids.length,limbs,memoryBytes:page.memoryBytes*ids.length,outputBytes:page.outputBytes*ids.length})
      for(const x of got)if(x.status===2)next.push(x.index);else if(x.status>=3)unresolved.push({index:x.index,status:x.status});else results[x.index]=x
    }
    rounds.push({limbs,pending:next.length,attempted:pending.length})
    pending=next
  }
  return {results,pending:[...pending,...unresolved.map(x=>x.index)],unresolved,attempts,rounds,pages}
}

function serviceOptions(job){
  const heavy=job.historySlots>0||job.program.used.some(n=>['ZSUM','ZTAIL','EXP','LOG','LOG10','SQRT','ATANSQRT','SIN','COS','TAN','SINH','COSH','TANH','POWER','MULDIV','DIVINT','ABS','ARG'].includes(n))
  const compact=!heavy&&job.opts.maxIter>=64&&compactWorkingLimbs(job)>0&&(!Number.isFinite(job.opts.samples)||job.opts.continuous||job.opts.samples*job.opts.maxIter>=500000)
  return {split:'dynamic',batchSize:heavy?32:compact?2048:512,compactStorage:compact,smallRegisters:compact&&!!compileSmallJob(job),chunkSweeps:4,targetSliceMs:heavy?12:16,
    fuseControl:heavy||job.opts.continuous||!Number.isFinite(job.opts.samples)||job.opts.samples*job.opts.maxIter>100000,
    interleaved:!heavy,workgroupSize:heavy?8:32,maxPageBytes:48*1024**2}
}
// 実用経路は従来カーネルを先に温め、別桁配置の初回コンパイルがCPU補正の停止につながらないようにする。
function initialWorkingLimbs(job,execution){return execution.compactStorage?compactWorkingLimbs(job)||preferredLimbs(job):preferredLimbs(job)}
function readyExecution(device,job,execution){
  if(!execution.compactStorage)return execution
  if(job.compactReadyDevice!==device)return {...execution,compactStorage:false,smallRegisters:false,batchSize:512}
  return {...execution,smallRegisters:execution.smallRegisters&&job.smallReady===true}
}
async function warmExecution(device,job,execution){
  const base=readyExecution(device,job,execution);const limbs=initialWorkingLimbs(job,base)
  await getDynamicStages(device,job,limbs,{...base,compactConfiguration:!!base.compactStorage,smallConfiguration:!!base.smallRegisters})
  if(!execution.compactStorage||job.compactReadyDevice===device)return
  if(job.compactWarmDevice!==device){
    job.compactWarmDevice=device
    job.compactWarm=getDynamicStages(device,job,initialWorkingLimbs(job,execution),{...execution,compactConfiguration:true,smallConfiguration:!!execution.smallRegisters})
      .then(()=>{job.compactReadyDevice=device;job.smallReady=!!execution.smallRegisters},async()=>{
        if(!execution.smallRegisters)return
        await getDynamicStages(device,job,initialWorkingLimbs(job,execution),{...execution,compactConfiguration:true,smallConfiguration:false})
        job.compactReadyDevice=device;job.smallReady=false
      }).catch(()=>{})
  }
  let timer;await Promise.race([job.compactWarm,new Promise(resolve=>{timer=setTimeout(resolve,20)})]).finally(()=>clearTimeout(timer))
}

// 64個以上の重い超越関数を逐次評価することが静的に判明するフォームは、高精度の実用経路から外す。
/* 動的な上限や少数のフォームを一律除外しない。CPU契約・検証用の汎用VMはそのまま。 */
function expensiveLiteralLoop(parsed){
  const expensive=new Set(['complexExp','complexLog','complexLog10','complexSin','complexCos','complexTan','complexSinh','complexCosh','complexTanh','complexSqrt','complexAtanSqrt','complexArg'])
  const integer=node=>node?.type==='tuple'&&Number(node.items?.[1]?.value)===0&&Number.isSafeInteger(Number(node.items?.[0]?.value))?Number(node.items[0].value):undefined
  function work(node){
    if(!node||typeof node!=='object')return 0
    if(node.type==='call'){
      const children=node.args.map(work),name=node.name.slice(4),form=node.name.startsWith('form')&&FORMULA_FORMS[name]
      if(form&&['sum','prod','series','seriesslope','integral','iterate','iterateuntil'].includes(name)){
        const args=node.args.slice(form[0]),body=args.at(-1)
        let count=name==='sum'||name==='prod'?integer(args[1])-integer(args[0])+1:
          name==='integral'?integer(args[2])*integer(args[3]):integer(args[name==='series'?1:0])
        // 不変項や動的な上限では静的な繰返し費を確定しない。
        if(Number.isSafeInteger(count)&&count>0&&/formlocal\d+/.test(JSON.stringify(body)))return Math.min(4096,count*work(body))
      }
      return (expensive.has(node.name)?1:0)+children.reduce((a,b)=>a+b,0)
    }
    return Object.values(node).filter(v=>v&&typeof v==='object').reduce((total,v)=>total+(Array.isArray(v)?v.reduce((a,b)=>a+work(b),0):work(v)),0)
  }
  for(const expr of [parsed.step,parsed.seed,parsed.residual,parsed.tolerance])if(typeof expr==='string'){
    try{if(work(parseExprFromString(expr))>=64)return true}catch{}
  }
  return false
}
// 特殊関数全体ではなく、現在の画角・履歴容量・実測仕事量で通常経路への投入を選ぶ。
export function practicalUniversalAdmission(device,job){
  const parsed=getParsedIteration(job.opts.iterationFunction||'z^2+c')
  if(/complex(?:Factorial|Zeta)/.test(JSON.stringify(parsed)))return {eligible:false,reason:'special-function'}
  if(job.precision>=384&&expensiveLiteralLoop(parsed))return {eligible:false,reason:'expensive-literal-loop'}
  const execution=serviceOptions(job),limbs=initialWorkingLimbs(job,execution)
  const page=universalPageCapacity(device,job,limbs,'dynamic',execution.batchSize,execution.maxPageBytes,16,execution.compactStorage?preferredLimbs(job):limbs,execution.smallRegisters)
  const historyBytes=job.historySlots*2*(limbs+2)*4
  if(historyBytes>1024**2)return {eligible:false,reason:'history-memory',historyBytes}
  if(page.capacity<16)return {eligible:false,reason:'page-capacity',capacity:page.capacity}
  return {eligible:true,capacity:page.capacity,historyBytes}
}
// 同じCPU Worker内のGPUDeviceを使う適応補正。独立したGPUキューの並行実行が有利な密な仕事で比較する。
function localUniversalExecutor(device,job,execution,stopped){
  // 同じWorkerでCPU補正を続ける間の読み戻し再開を減らす。GPUの小仕事単位と取消確認は維持。
  execution={...execution,chunkSweeps:job.precision<=2048?16:8,maxChunkSweeps:32}
  let active=null,closed=false
  return {
    async warm(){if(closed||stopped())return {ready:false};await warmExecution(device,job,execution);return {ready:!closed&&!stopped()}},
    compute(coordinates,allowWait){
      if(closed||stopped()||active)return Promise.resolve({results:[]})
      const run={cancelled:false};active=run
      const result=executeUniversalJob(device,{...job,samples:coordinates.map(job.sample)},{...readyExecution(device,job,execution),cancelled:()=>closed||run.cancelled||stopped()})
        .finally(()=>{if(active===run)active=null})
      result.admission=Promise.resolve(!!allowWait)
      return result
    },
    cancel(){if(active)active.cancelled=true},
    dispose(){closed=true;if(active)active.cancelled=true},
  }
}
// 既存GPUで確定しない標本だけを汎用VMへ渡す。実用経路は準備中もCPUを止めない。
// 旧readの契約（null: 未確定、0: 棄却、>0: 全訪問の画素）と乱数順を維持する。
export function prepareExperimentalUniversalGpu(device,opts,primary,stopped,connect,{automatic=false,cpuMsPerSample=0,cpuFallbackRatio=0,remainingCpuMs=0,localAutomatic}={}){
  if(automatic&&/complex(?:Factorial|Zeta)/.test(JSON.stringify(getParsedIteration(opts.iterationFunction||'z^2+c'))))return primary
  const job=prepareUniversalJob(opts,[],{rawVisits:false})
  if(automatic&&!practicalUniversalAdmission(device,job).eligible)return primary
  const execution=serviceOptions(job),requested=execution.batchSize
  const limbs=initialWorkingLimbs(job,execution)
  const cap=universalPageCapacity(device,job,limbs,'dynamic',requested,48*1024**2,16,execution.compactStorage?preferredLimbs(job):limbs,execution.smallRegisters).capacity
  if(cap<1)return primary
  // 共有キューの直列待ちを避ける価値がある密な基本命令の仕事だけ、既にあるWorkerのGPUDeviceで並行補正。
  // 固定倍率/式名でなく、実測CPU一ページ費用と未確定率を用いる。疎/重い仕事は共有の適応補正を維持。
  const useLocal=automatic&&(localAutomatic??(!execution.compactStorage&&cpuFallbackRatio>=0.5&&remainingCpuMs>=1500&&cap>=128&&cpuMsPerSample*cap>=40&&job.program.used.every(n=>SIMPLE_OPS.has(n))))
  const capacity=automatic?(primary?.capacity??cap):Math.min(primary?.capacity??cap,cap)
  const trialPoints=new Int32Array(2*(opts.maxIter+1))
  let disposed=false,unavailable=false,remote,connected=false,slowBatches=0
  let pendingTrial=null,readTrial=null,ahead=null,sequence=0,gpuLatency=Infinity,gpuCount=1
  // 同じVMでは小バッチが比例して短くなるとは限らない。観測した投入時間を下限にする。
  const predictGpu=count=>gpuLatency*Math.max(1,count/gpuCount)
  const faster=(count,ratio=0.8)=>predictGpu(count)<cpuMsPerSample*count*ratio
  async function getRemote(){
    if(!connected){connected=true;remote=useLocal?localUniversalExecutor(device,job,execution,stopped):connect?await connect():null}
    return remote
  }
  function cancelTrial(trial){
    if(!trial)return
    trial.cancelled=true
    if(trial.page)cancelTrial(trial.page)
    if(pendingTrial===trial){remote?.cancel();pendingTrial=null}
  }
  function finishReadTrial(){
    if(!readTrial)return
    const trial=readTrial;readTrial=null
    if(!trial.done)cancelTrial(trial)
    if(trial.count>=16){
      if(trial.consumed<Math.max(1,trial.count/8))slowBatches++;else slowBatches=0
      if(slowBatches>=3){unavailable=true;cancelTrial(ahead);ahead=null;remote?.dispose()}
    }
  }
  function launch(indices,coordinates,start,allowWait){
    if(pendingTrial||unavailable||disposed||stopped())return null
    let admitted
    const admission=new Promise(resolve=>{admitted=resolve})
    const trial={start,count:indices.length,consumed:0,done:false,cancelled:false,result:new Map(),started:performance.now(),admission}
    pendingTrial=trial
    trial.promise=(async()=>{
      try{
        const target=await getRemote()
        if(trial.cancelled||disposed||stopped()){admitted(false);return}
        if(!target)throw Error('Universal GPU service unavailable')
        const request=target.compute(indices.map(i=>coordinates[i]),allowWait)
        if(request.admission)request.admission.then(admitted,()=>admitted(false));else admitted(false)
        const solved=await request
        if(trial.cancelled||disposed||stopped())return
        for(const [i,row]of solved.results.entries())if(row)trial.result.set(indices[i],row)
        if(indices.length>=16&&trial.result.size===indices.length){
          // キュー待ち・転送も含む実時間。観測したバッチが小さくなっても固定費を無視しない。
          gpuLatency=performance.now()-trial.started;gpuCount=indices.length
        }
      }catch(error){
        if(!trial.cancelled){unavailable=true;if(!stopped())console.warn('Buddhabrot universal WebGPU:',error)}
      }finally{admitted(false);trial.done=true;if(pendingTrial===trial)pendingTrial=null}
    })()
    return trial
  }
  function waitAtMost(promise,ms){
    let timer
    return Promise.race([promise,new Promise(resolve=>{timer=setTimeout(resolve,ms)})]).finally(()=>clearTimeout(timer))
  }
  async function waitIfFaster(trial,lease){
    if(!trial||trial.done||!faster(trial.count))return
    const budget=Math.min(lease?80:40,cpuMsPerSample*trial.count*(lease?0.8:0.5))
    if(budget<2)return
    const t=performance.now()
    if(lease&&!await waitAtMost(trial.admission,Math.min(4,budget)))return
    const remaining=budget-(performance.now()-t)
    if(remaining>0)await waitAtMost(trial.promise,remaining)
  }
  function makeReader(readPrimary,trial){
    const read=(points,i,visible)=>{
      if(trial)trial.lastRead=i
      const row=trial?.result.get(i)
      if(!row)return readPrimary?readPrimary(points,i,visible):null
      trial.consumed++
      if(!row.keep)return 0
      points.set(row.points)
      if(visible){
        let n=0
        for(let k=0;k<row.points.length/2;k++)if(row.points[2*k]>=0&&row.points[2*k+1]>=0)visible[++n]=k
        visible[0]=n
      }
      return row.points.length/2
    }
    read.isUniversal=i=>!!trial?.result.has(i)
    return read
  }
  async function practicalRead(count,random,plan,coordinates,readPrimary){
    const token=++sequence
    finishReadTrial()
    if(unavailable||disposed||stopped())return makeReader(readPrimary,null)
    // 全件未確定の経路では次の標本番号を先読みする。現在の標本をCPUで処理している間に未来の確定点を準備する。
    // 旧GPUが存在する時は、まだ分類していない次バッチをGPUへ重複投入しない。
    const canAhead=!primary&&plan&&Number.isSafeInteger(plan.start)&&Number.isSafeInteger(plan.nextCount)&&plan.nextCount>=0&&plan.nextCount<=cap
    if(canAhead){
      const current=ahead?.start===plan.start&&ahead.count===count?ahead:null
      if(ahead&&!current)cancelTrial(ahead)
      ahead=null
      function queueNext(){
        if(token!==sequence||unavailable||disposed||stopped()||pendingTrial||plan.nextCount<Math.max(16,count/2)||!faster(plan.nextCount,0.9))return
        const future=Array.from({length:plan.nextCount},(_,i)=>random(count+i))
        ahead=launch(future.map((_,i)=>i),future,plan.start+count,false)
      }
      if(current){
        readTrial=current
        if(current.done)queueNext();else void current.promise.then(queueNext)
        await waitIfFaster(current,false)
        return makeReader(null,current)
      }
      // 実測が速くなった時は現在バッチから開始し、共有GPUが空いている場合だけ短い待機を認める。
      // 未来を先読みするために現在の標本を無条件にCPUへ回さない。
      if(faster(count)){
        const trial=launch(coordinates.map((_,i)=>i),coordinates,plan.start,true)
        if(trial){
          readTrial=trial;void trial.promise.then(queueNext)
          await waitIfFaster(trial,true)
          return makeReader(null,trial)
        }
      }
      // 初回や遅い条件は現在バッチの適応補正に戻す。
    }else if(ahead){cancelTrial(ahead);ahead=null}
    const indices=[]
    let at=count-1
    for(;at>=0&&indices.length<cap;at--)if(!readPrimary||readPrimary(trialPoints,at)===null)indices.push(at)
    indices.reverse()
    // 疎な未確定リストの転送往復よりCPU補正が短いと実測される条件を避ける。
    if(indices.length*cpuMsPerSample<2||indices.length<cap&&Number.isFinite(gpuLatency)&&predictGpu(indices.length)>indices.length*cpuMsPerSample*1.25)return makeReader(readPrimary,null)
    // 既存GPUの一つの結果に多数の未確定点が残る場合、同じ分類結果から後半ページを連続して救済する。
    // GPUが実測上速い時だけ次の未確定ページへ進み、CPUが通過した標本は投入しない。
    if(readPrimary&&at>=0&&indices.length===cap){
      const batch={result:new Map(),count:0,consumed:0,lastRead:-1,done:false,cancelled:false,page:null}
      function append(ids){
        if(batch.cancelled||token!==sequence||unavailable||disposed||stopped()||!ids.length){batch.done=true;return}
        const page=launch(ids,coordinates,null,false)
        if(!page){batch.done=true;return}
        batch.page=page;batch.count+=ids.length
        void page.promise.then(()=>{
          if(batch.cancelled||token!==sequence||disposed||stopped()){batch.done=true;return}
          for(const [i,row]of page.result)if(i>batch.lastRead)batch.result.set(i,row)
          if(!faster(page.count,0.95)){batch.done=true;return}
          const next=[]
          for(;at>batch.lastRead&&next.length<cap;at--)if(readPrimary(trialPoints,at)===null)next.push(at)
          next.reverse()
          if(next.length*cpuMsPerSample<2||!faster(next.length,1.0)){batch.done=true;return}
          append(next)
        })
      }
      append(indices);readTrial=batch
      return makeReader(readPrimary,batch)
    }
    const allowWait=at<0&&faster(indices.length)
    const trial=launch(indices,coordinates,null,allowWait)
    readTrial=trial
    if(allowWait)await waitIfFaster(trial,true)
    return makeReader(readPrimary,trial)
  }
  return {
    get capacity(){return unavailable&&primary?primary.capacity:capacity},
    localPractical:!!useLocal,
    async warm(){
      const target=await getRemote()
      if(!target||stopped()||disposed)return false
      try{return !!(await target.warm()).ready}catch{return false}
    },
    discard(){remote?.dispose()},
    sparse:primary?.sparse?Math.max(primary.sparse,opts.maxIter+1):undefined,
    dispose(){if(disposed)return;disposed=true;remote?.dispose();primary?.dispose()},
    async compute(count,random,plan){
      if(unavailable)return primary?primary.compute(count,random):()=>null
      const coordinates=Array.from({length:count},(_,i)=>random(i))
      let readPrimary
      if(primary){
        try{readPrimary=await primary.compute(count,i=>coordinates[i])}
        catch(error){
          primary.dispose();primary=null
          if(!stopped())console.warn('Buddhabrot primary GPU:',error)
        }
      }
      if(automatic)return practicalRead(count,random,plan,coordinates,readPrimary)
      const trial={result:new Map(),consumed:0}
      if(!disposed&&!stopped()){
        const indices=[]
        for(let i=0;i<count;i++)if(!readPrimary||readPrimary(trialPoints,i)===null)indices.push(i)
        if(indices.length)try{
          const target=await getRemote()
          const solved=target?await target.compute(indices.map(i=>coordinates[i])):
            await executeUniversalJob(device,{...job,samples:indices.map(i=>job.sample(coordinates[i]))},
              {...execution,batchSize:Math.min(cap,capacity),cancelled:()=>disposed||stopped()})
          for(const [i,row]of solved.results.entries())if(row)trial.result.set(indices[i],row)
        }catch(error){unavailable=true;if(!stopped())console.warn('Buddhabrot universal WebGPU:',error)}
      }
      return makeReader(readPrimary,trial)
    },
  }
}

// 汎用補正専用のWorker。CPUの標本列・旧GPUの確定順は変更せず、一つのGPUDeviceで命令パイプラインを再利用する。
const serviceJobs=new Map()
let serviceDevice,serviceQueue=[],serviceRunning=false,serviceWake,serviceIdle
async function getServiceDevice(){
  clearTimeout(serviceIdle)
  if(!serviceDevice){
    const future=(async()=>{
      const adapter=await navigator.gpu?.requestAdapter(),device=await adapter?.requestDevice()
      if(!device)throw Error('Universal WebGPU unavailable')
      device.lost.then(()=>{if(serviceDevice===future)serviceDevice=undefined})
      return device
    })()
    serviceDevice=future
    future.catch(()=>{if(serviceDevice===future)serviceDevice=undefined})
  }
  return serviceDevice
}
function retireServiceDevice(){
  clearTimeout(serviceIdle)
  serviceIdle=setTimeout(()=>{
    const previous=serviceDevice;serviceDevice=undefined
    previous?.then(device=>device.destroy(),()=>{})
  },60000)
}
function scheduleService(){
  if(serviceRunning||serviceWake!==undefined)return
  // 同じ描画を担当する複数Workerの未確定標本を一つの投入へまとめる。
  serviceWake=setTimeout(()=>{serviceWake=undefined;void runService()},0)
}
async function runService(){
  serviceRunning=true
  try{
    while(serviceQueue.length){
      const first=serviceQueue.shift()
      if(first.client.closed||first.cancelled)continue
      const group=first.client.group,requests=[first]
      let size=first.coordinates.length
      const options=first.client.group.job?serviceOptions(first.client.group.job):null
      const pageLimit=options&&(!options.compactStorage||first.client.group.job.compactReadyDevice)?options.batchSize:512
      const maxGroup=Math.max(size,Math.min(pageLimit,Math.floor(48*1024**2/(8*(first.opts.maxIter+1)))))
      for(let i=0;i<serviceQueue.length;){
        const req=serviceQueue[i]
        if(req.client.closed||req.cancelled){serviceQueue.splice(i,1);continue}
        if(!first.waiting&&req.client.group===group&&size+req.coordinates.length<=maxGroup){
          serviceQueue.splice(i,1);requests.push(req);size+=req.coordinates.length
        }else i++
      }
      try{
        const device=await getServiceDevice()
        const job=group.job??(group.job=prepareUniversalJob(first.opts,[],{rawVisits:false}))
        const prepared={...job,samples:requests.flatMap(req=>req.coordinates.map(job.sample))}
        const result=await executeUniversalJob(device,prepared,{...readyExecution(device,job,serviceOptions(job)),reuseBuffers:true,cancelled:()=>requests.every(r=>r.client.closed||r.cancelled)})
        let offset=0
        for(const req of requests){
          const results=result.results.slice(offset,offset+req.coordinates.length)
          offset+=req.coordinates.length
          req.client.requests.delete(req.id)
          if(req.client.closed||req.cancelled)continue
          req.client.port.postMessage({id:req.id,results},results.flatMap(row=>row?[row.points.buffer]:[]))
        }
      }catch(error){
        for(const req of requests){req.client.requests.delete(req.id);if(!req.client.closed&&!req.cancelled)req.client.port.postMessage({id:req.id,error:String(error)})}
      }
    }
  }finally{serviceRunning=false;retireServiceDevice();if(serviceQueue.length)scheduleService()}
}
export function serveUniversalPort(port,jobId){
  let group=serviceJobs.get(jobId)
  if(!group)serviceJobs.set(jobId,group={clients:0,job:null})
  group.clients++
  const client={port,group,closed:false,requests:new Map()}
  const close=()=>{
    if(client.closed)return
    client.closed=true;client.requests.clear();port.close()
    if(--group.clients===0)serviceJobs.delete(jobId)
  }
  port.onmessage=({data})=>{
    if(data.cmd==='close'){close();return}
    if(data.cmd==='cancel'){const req=client.requests.get(data.id);if(req){req.cancelled=true;client.requests.delete(data.id)}return}
    if(data.cmd==='warm'&&!client.closed){
      // コンパイルだけをバックグラウンドで行う。標本を生成・確定済み扱いにはしない。
      if(!group.warm)group.warm=(async()=>{
        const device=await getServiceDevice()
        const job=group.job??(group.job=prepareUniversalJob(data.opts,[],{rawVisits:false}))
        const admission=practicalUniversalAdmission(device,job)
        if(!admission.eligible)return false
        await warmExecution(device,job,serviceOptions(job))
        return true
      })()
      group.warm.then(ready=>{if(!client.closed)port.postMessage({id:data.id,ready})},
        error=>{if(!client.closed)port.postMessage({id:data.id,error:String(error)})}).finally(()=>{if(!serviceRunning)retireServiceDevice()})
      return
    }
    if(data.cmd==='compute'&&!client.closed){
      const waiting=!!data.allowWait&&!serviceRunning&&serviceQueue.length===0
      if(data.allowWait)port.postMessage({id:data.id,admission:waiting})
      const req={client,id:data.id,coordinates:data.coordinates,opts:data.opts,cancelled:false,waiting}
      client.requests.set(req.id,req);serviceQueue.push(req)
      scheduleService()
    }
  }
  port.onmessageerror=close
}
export function makeUniversalGpuClient(port,opts,{timeoutMs=30000}={}){
  let pending,serial=0,closed=false
  const {iterationFunctionCompiled,...settings}=opts
  const dispose=()=>{
    if(closed)return
    closed=true
    try{port.postMessage({cmd:'close'})}catch{}
    port.close()
    if(pending){clearTimeout(pending.timer);pending.admit(false);pending.reject(Error('Universal GPU service closed'));pending=null}
  }
  port.onmessage=({data})=>{
    if(data.fatal){dispose();return}
    if(!pending||data.id!==pending.id)return
    if(data.admission!==undefined){pending.admit(data.admission);return}
    const request=pending;pending=null;clearTimeout(request.timer);request.admit(false)
    if(data.error)request.reject(Error(data.error))
    else request.resolve(data)
  }
  port.onmessageerror=dispose
  function send(cmd,coordinates,allowWait=false){
    if(closed||pending)return Promise.reject(Error('Universal GPU service unavailable'))
    let admit
    const admission=new Promise(resolve=>{admit=resolve})
    if(!allowWait)admit(false)
    const result=new Promise((resolve,reject)=>{
      const id=++serial,timer=setTimeout(dispose,timeoutMs)
      pending={id,resolve,reject,timer,admit}
      try{port.postMessage({cmd,id,opts:settings,coordinates,allowWait})}
      catch(error){dispose()}
    })
    result.admission=admission
    return result
  }
  function cancel(){
    if(!pending)return
    const request=pending;pending=null;clearTimeout(request.timer);request.admit(false)
    try{port.postMessage({cmd:'cancel',id:request.id})}catch{}
    request.resolve({results:[]})
  }
  return {dispose,cancel,compute:(coordinates,allowWait)=>send('compute',coordinates,allowWait),warm:()=>send('warm')}
}
