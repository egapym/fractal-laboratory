import { perturbationProgram } from './customPerturbation.mjs'

// 入力差分の指数を移動し、積の二次項だけ逆倍率を掛ける。係数は CPU の参照軌道から渡す。
export function deltaShader(
  { ops, output, local, dynamic, comparisons },
  historySize,
  extended = false,
  resume = false,
  tiledHistory = 0,
  rebased = false,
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
  const type = extended ? 'vec3f' : 'vec2f'
  const stored = extended ? 'vec3f(d,exponent)' : 'd'
  const read = (name, axis) =>
    extended ? `${name}[${axis}]*exp2(clamp(exponent-${name}.z,-126.0,0.0))` : `${name}[${axis}]`
  const storage = [...indices].map((n) => `var<private> at${n}:${type};`)
  const save = [...indices].map((n) => `if(n==${n}u){at${n}=${stored};}`)
  if (length) {
    storage.push(`var<private> past:array<${type},${length}>;`)
    save.push(`past[n%${length}u]=${stored};`)
  }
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
  const lines = ops.map(({ kind, a, b }, k) => {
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
        break
      }
      case 'exp':
        value = `${prefix}exp(v${a})`
        delta = `v${i}*select((${prefix}exp(d${a}*inv)-1.0)*scale,d${a}*(1.0+0.5*d${a}*inv),abs(d${a}*inv)<0.0005)`
        break
      case 'const':
        value = a.toExponential()
        delta = '0.0'
        break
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
        if (kind === '*') delta = `v${a} * d${b} + (v${b} + d${b} * inv) * d${a}`
        else if (kind === '/') delta = `(d${a} - v${i} * d${b}) / (v${b} + d${b} * inv)`
        else delta = `d${a} ${kind} d${b}`
    }
    direct.push(`let v${i}:f32=${actual ?? value};`)
    return `let v${i}: f32 = ${value}; let d${i}: f32 = ${delta};`
  })
  return `
    ${storage.join('\n')}
    ${rebased ? `
    fn advance(z:vec2f,c:vec2f)->vec2f{
      let v0=z.x;let v1=z.y;let v2=c.x;let v3=c.y;
      ${direct.join('\n')}
      return vec2f(v${output[0]},v${output[1]});
    }` : ''}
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
    fn delta(z:vec2f,c:vec2f,d:vec2f,dc:vec2f,scale:f32,inv:f32,n:u32,exponent:f32)->vec2f{
      let v0=z.x; let v1=z.y; let v2=c.x; let v3=c.y;
      let d0=d.x; let d1=d.y; let d2=dc.x; let d3=dc.y;
      ${save.join('\n')}
      ${lines.join('\n')}
      return vec2f(d${output[0]},d${output[1]});
    }`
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
