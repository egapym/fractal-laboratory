import { CREW, tiledPixel } from './rebasedPerturbationGpu.mjs'

// 軌道が分離した二次式を再計算する。単精度の絶対座標に戻すと折り返しの左右が
// 失われるため、各桁を -4096..4095 にそろえ、乗算と繰り上げを整数のまま行う。
// 実部は (x-y)(x+y)、虚部は 2xy。最大 22 項の和も符号付き 32 ビットに収まる。
const bits = 13
const base = 1 << bits
const half = base / 2
const fullDigits = [16, 19, 22]
// 終わりを確かめる間隔。
const BLOCK_STEPS = 16
const maxFractionalBits = (fullDigits.at(-1) - 1) * bits

export function checkedQuadraticDigits(requiredPrecision) {
  // 省桁版の試行は固定小数点の本計算が扱える範囲まで。特定の倍率で突然打ち切らない。
  if (requiredPrecision < 70 || requiredPrecision + 48 > maxFractionalBits) return 0
  return requiredPrecision <= 95 ? 11 : Math.ceil((requiredPrecision + 12) / bits) + 1
}

export function fixedQuadratic(deep, scaledParameter = false) {
  const multiple = scaledParameter && deep.program?.parameterMultiple
  if ((!deep.quadratic && !multiple) || deep.bailout > 64 ** 2) return null
  // 倍精度で座標を区別できる範囲では小数部 104 ビットを使い、長い反復での積の数を抑える。
  const digits = deep.task.requiredPrecision <= 54 && deep.task.precision <= 104
    ? 9
    : fullDigits.find((n) => (n - 1) * bits >= Math.min(deep.precision, maxFractionalBits))
  if ((digits - 1) * bits < deep.task.requiredPrecision + 48) return null
  const limit = 64n << BigInt(deep.precision)
  if (
    [...deep.origin, ...deep.origin.map((x, i) => x + deep.span[i]), ...deep.initial, ...deep.parameter].some(
      (v) => v > limit || v < -limit,
    )
  )
    return null
  return { digits, variant: deep.quadratic || 'mandelbrot', mask: deep.mask, multiple: multiple || 1 }
}

// 同じ折り返し側で脱出しない先頭区間を、座標差の2次式で表す。残余は GPU に渡す。
export function foldedPrefix(deep, reference, full, short) {
  const { w, h, maxIter } = deep.task
  const width = deep.bound * (1 + 1e-12)
  if (!(width > 0 && width < 1e-17) || w > 8192 || h > 8192) return null
  const p = BigInt(deep.precision)
  const unit = 1n << p
  const round = 2 ** (8 - Math.min(deep.precision, bits * (full.digits - 1)))
  const maxRadius = Math.sqrt(deep.bailout) * (1 - 1e-5)
  const frame = deep.frame(reference.x, reference.y)
  const plus = (a, b) => [a[0] + b[0], a[1] + b[1]]
  const times = (a, b, double = false) => {
    const shift = double ? p - 1n : p
    return [(a[0] * b[0] - a[1] * b[1]) >> shift, (a[0] * b[1] + a[1] * b[0]) >> shift]
  }
  const zero = [0n, 0n]
  let dx = zero, dy = zero, dxx = zero, dxy = zero, dyy = zero
  let radius = 0, linear = 0, quadratic = 0, error = 0
  const margin = 2 ** (short.digits <= 11 ? 62 : 82)
  let prefix = null
  for (; frame.n + 1 < reference.orbit.length && frame.n < maxIter - 1; frame.n++) {
    const n = frame.n
    if (!(n & 127) && deep.stopped()) return null
    const [x, y] = reference.orbit[n]
    // 絶対値の折り返しをまたいだり、先頭区間で脱出する可能性があれば共有をやめる。
    if (n && Math.abs(y) <= radius * (1 + 1e-12)) break
    const gain = 2 * Math.hypot(x, y) + 1e-12
    error = gain * error + (radius + linear) * (quadratic + error) + round
    quadratic = gain * quadratic + linear * linear + round
    linear = gain * linear + width + round
    radius = (gain + radius) * radius + width + round
    if (!(Math.hypot(...reference.orbit[n + 1]) + radius < maxRadius)) break
    // (T(z) + T(d))² = T(z)² + 2 T(z)T(d) + T(d)²。T はその区間の虚部の符号変換。
    const sign = frame.z[1] < 0n ? 1n : -1n
    const fold = (v) => [v[0], sign * v[1]]
    const z = fold(frame.z)
    const next = deep.evaluate(frame)
    if (!next) break
    frame.z = next
    const lx = fold(dx), ly = fold(dy)
    dxx = plus(times(z, fold(dxx), true), times(lx, lx))
    dxy = plus(times(z, fold(dxy), true), times(lx, ly, true))
    dyy = plus(times(z, fold(dyy), true), times(ly, ly))
    dx = plus(times(z, lx, true), [unit, 0n])
    dy = plus(times(z, ly, true), [0n, unit])
    // 残る反復で誤差が広がるため、先頭区間を延ばすのは残余が座標差より十分小さい間だけ。
    if (n >= 127 && error * margin <= radius)
      prefix = { first: n + 1, seed: frame.z, dx, dy, dxx, dxy, dyy, error }
  }
  if (!prefix || deep.stopped()) return null
  const anchor = deep.coordinate(reference.x, reference.y)
  const axis = (i, position) => {
    const d = deep.coordinate(position, position)[i] - anchor[i]
    const l = i ? prefix.dy : prefix.dx
    const q = i ? prefix.dyy : prefix.dxx
    return l.map((a, j) => ((a * d) >> p) + ((q[j] * d * d) >> (2n * p)))
  }
  // y の1画素ぶんを軸ごとに保存し、シェーダーでは整数の行オフセットだけを掛ける。
  const mixed = (x) => {
    const d = deep.coordinate(x, x)[0] - anchor[0]
    return prefix.dxy.map((v) => (v * d * deep.span[1]) / (unit * unit * BigInt(deep.size[1])))
  }
  // 座標の整数除算、軸の正規化と交差項の行方向の乗算も誤差に含める。
  const crossRound = 4 * deep.number(1n) * Math.hypot(...prefix.dxy.map((v) => deep.number(v))) * width
  const axisRound = (2 * h + 16) * 2 ** (-bits * (short.digits - 1))
  const startError = 2 * (prefix.error + crossRound + axisRound)
  const scaledError = Math.fround(startError * 2 ** checkedErrorShift(short.digits))
  if (!(startError < 1e-4 && Number.isFinite(scaledError) && scaledError > 0)) return null
  return { first: prefix.first, seed: prefix.seed, axis, mixed, bound: startError, error: scaledError }
}

function checkedErrorShift(digits) {
  // 逆倍率も f32 の正規数に保ち、再開判定で使う誤差上限が無限大にならないようにする。
  return digits > 11 ? Math.min(124, Math.max(0, bits * (digits - 1) - 7 - 96)) : 0
}

// 入力は横軸と縦軸に分け、座標展開のコストを画素数ではなく幅と高さの和に抑える。
export function quadraticAxes(deep, { digits }, prefix) {
  const { w, h, supersampling } = deep.task
  const samples = supersampling || 1
  const axes = new Int32Array((prefix ? 6 + 5 * w + 3 * h : 4 + (w + h) * samples) * digits)
  const shift = BigInt(deep.precision - bits * (digits - 1))
  function store(index, value) {
    let x = value >> shift
    for (let k = digits - 1; k > 0; k--) {
      const limb = Number(BigInt.asIntN(bits, x))
      axes[index * digits + k] = limb
      x = (x - BigInt(limb)) >> BigInt(bits)
    }
    axes[index * digits] = Number(x)
  }
  ;[...deep.initial, ...deep.parameter].forEach((x, i) => {
    store(i, x)
  })
  if (prefix) {
    prefix.seed.forEach((v, i) => store(4 + i, v))
    for (let x = 0; x < w; x++) {
      const j = 6 + 5 * x
      store(j, deep.coordinate(x, x)[0])
      prefix.axis(0, x).forEach((v, i) => store(j + 1 + i, v))
      prefix.mixed(x).forEach((v, i) => store(j + 3 + i, v))
    }
    for (let y = 0; y < h; y++) {
      const j = 6 + 5 * w + 3 * y
      store(j, deep.coordinate(y, y)[1])
      prefix.axis(1, y).forEach((v, i) => store(j + 1 + i, v))
    }
    return axes
  }
  for (const axis of [0, 1]) {
    const count = (axis ? h : w) * samples
    const start = 4 + (axis ? w * samples : 0)
    for (let i = 0; i < count; i++) {
      const p = (i + (supersampling ? 0.5 : 0)) / samples
      store(start + i, deep.coordinate(p, p)[axis])
    }
  }
  return axes
}

// pooled は、終わったレーンが次の標本か次の画素を引き受ける描画。標本の値は pixelAdd へ渡す。
export function quadraticShader({ digits, variant, mask, multiple = 1, checked = false, prefix = false }, record = false, pooled = false) {
  const indices = Array.from({ length: digits }, (_, k) => k)
  const foldImag = variant === 'fold_imag_conjugate'
  const fold = foldImag || variant.startsWith('burning_ship')
  const sign = variant === 'tricorn' || variant === 'burning_ship_conjugate' ? -1 : 1
  const lines = []
  // 反復の中では終わり方だけを記録し、結果は外で組み立てる。中で組み立てると一反復が約 1 割重くなる。
  const fail = pooled ? 'state=FAILED;break;' : 'return vec4f(-1);'
  const escape = pooled ? 'state=ESCAPED;break;' : 'return vec4f(f32(n+4u),point,q);'
  const axis = (index) => `axes[${index}]`
  if (prefix) {
    // 軸の種は一度だけ合成する。反復ループの桁別演算とは分け、シェーダーを大きくしない。
    lines.push(`var seed:array<vec2i,${digits}>;
    var seedCarry=vec2i(0);
    for(var col=${digits}u;col>0u;){
      col--;
      let value=seedCarry
          +vec2i(axes[${4 * digits}u+col],axes[${5 * digits}u+col])
          +vec2i(axes[x+${digits}u+col],axes[x+${2 * digits}u+col])
          +vec2i(axes[y+${digits}u+col],axes[y+${2 * digits}u+col])
          +vec2i(axes[x+${3 * digits}u+col],axes[x+${4 * digits}u+col])*dy;
      seedCarry=(value+vec2i(${half}))>>vec2u(${bits});
      seed[col]=select(value-seedCarry*${base},value,col==0u);
    }`)
  }
  for (const k of indices) {
    lines.push(`${pooled ? '' : 'let '}c${k}=vec2i(${axis(mask & 1 ? 2 * digits + k : `x+${k}u`)},${axis(mask & 2 ? 3 * digits + k : `y+${k}u`)})${multiple !== 1 ? ` * ${multiple}` : ''};
    ${prefix ? `${pooled ? '' : 'var '}z${k}=seed[${k}];` :
      `${pooled ? '' : 'var '}z${k}=vec2i(${axis(mask & 4 ? `x+${k}u` : k)},${axis(mask & 8 ? `y+${k}u` : digits + k)});`}`)
  }
  // 前の反復の符号は、上位桁がゼロなら最初の非ゼロ桁から求める。
  const head = `vec2f(z0)+(vec2f(z1)+vec2f(z2)*0x1p-13)*0x1p-13`
  // 省桁版は丸め誤差を画素ごとに追う。初期座標と各複素積の差を含め、短い版と
  // 本来の桁数の軌道の間を囲う。絶対値による折り返しは距離を拡大しない。
  // 桁の単位そのものは f32 の非正規数。さらに深い場合は誤差を定数倍して正規数のまま追う。
  const errorBits = bits * (digits - 1) - 7
  const errorShift = checkedErrorShift(digits)
  const rounding = `0x1p-${errorBits - errorShift}`
  const physicalError = errorShift ? `max(1e-30,error*0x1p-${errorShift}*1.000001)` : 'error'
  const limit = errorShift ? `(1e-4*0x1p${errorShift})` : '1e-4'
  const declare = pooled ? '' : 'var '
  // 反復を始める前に決まる標本は、一反復も進めずに終える。
  const early = (value) => (pooled ? `state=DONE;hit=${value};` : `return ${value};`)
  lines.push(`${declare}point=${head};
    ${checked ? `${declare}error=${prefix ? `max(params[26],${rounding})` : rounding};
    let initialQ=dot(point,point);
    ${declare}magnitude=sqrt(initialQ);
    if(abs(initialQ-params[11])<=1e-6*max(1.0,initialQ)){${early('vec4f(-1)')}}` : ''}
    ${record ? 'savePoint(0u,point);' : ''}
    ${multiple === 1 ? '' : `if(abs(dot(point,point)-params[11])<=1e-5*params[11]){${early('vec4f(-1)')}}`}
    if(${pooled ? 'state==RUNNING && ' : ''}dot(point,point)>params[11]){${early(prefix ? 'vec4f(-1)' : 'vec4f(4,point,dot(point,point))')}}`)
  const setup = lines.splice(0).join('\n')
  const first = prefix ? 'u32(params[13])' : '0u'
  lines.push(`${checked ? `// 下位桁の積の切り捨て、繰り上げ、座標の差に余裕を持たせる。
    error=(2.0*magnitude+1e-5+${physicalError})*error+${rounding};
    if(!(error<${limit})){${fail}}` : ''}`)
  if (fold) {
    lines.push('var leading=z0;')
    for (const k of indices.slice(1)) lines.push(`leading=select(leading,z${k},leading==vec2i(0));`)
    if (foldImag) lines.push('let factor=select(-1,1,leading.y<0);')
    else lines.push(`let factor=select(${sign},${-sign},(leading.x^leading.y)<0);`)
  }
  for (const k of indices)
    lines.push(`let a${k}=vec2i(z${k}.x-z${k}.y,2*z${k}.x);
    let b${k}=vec2i(z${k}.x+z${k}.y,z${k}.y);`)
  // 最下位桁の次の列も繰り上げに使う。積を作り終わるまで入力は書き換えない。
  lines.push('var carry=vec2i(0);')
  for (let k = digits; k >= 0; k--) {
    const terms = indices.filter((i) => i <= k && k - i < digits).map((i) => `a${i}*b${k - i}`)
    lines.push(`let product${k}=${terms.join('+')};`)
    const value = k === digits ? 'carry' : `carry+c${k}`
    lines.push(`let sum${k}=${value}+vec2i(product${k}.x,product${k}.y*${fold ? 'factor' : sign});`)
    if (k > 0) lines.push(`carry=(sum${k}+vec2i(${half}))>>vec2u(${bits});`)
    if (k < digits) lines.push(`z${k}=sum${k}${k ? `-carry*${base}` : ''};`)
  }
  lines.push(`point=${head};
    ${record ? 'savePoint(n+1u,point);' : ''}
    let q=dot(point,point);
    ${multiple === 1 ? '' : `if(abs(q-params[11])<=1e-5*params[11] || (q>params[11] && any(abs(point)<vec2f(1e-13)))){${fail}}`}
    ${checked ? `magnitude=sqrt(q);
    ${errorShift ? `let bound=${physicalError};` : 'let bound=error;'}
    let qError=(4.0*magnitude+2.0*bound)*bound+1e-6*max(1.0,q);
    if(abs(q-params[11])<=qError){${fail}}
    if(q>params[11]){
      if(min(abs(point.x),abs(point.y))<=bound+1e-6){${fail}}
      if(params[32]>0.0 && q>1.0){
        let low=log2(log2(q-qError))-1.0;
        let high=log2(log2(q+qError))-1.0;
        if(ceil(low)!=ceil(high) || u32(255.0*(1.0-fract(low)))!=u32(255.0*(1.0-fract(high)))){${fail}}
      }
      ${escape}
    }` : `if(q>params[11]){${escape}}`}`)
  const locate = prefix ? `let row=index/width+u32(params[3]);
      let x=(6u+5u*(index%width))*${digits}u;
      let y=(6u+5u*width+3u*row)*${digits}u;
      let dy=i32(row)-i32(params[5]);` : `
      let x=(4u+(index%width)*samples+subIndex%samples)*${digits}u;
      let y=(4u+(width+index/width+u32(params[3]))*samples+subIndex/samples)*${digits}u;`
  if (pooled) return `
    @group(0) @binding(0) var<storage,read> axes:array<i32>;
    @group(0) @binding(3) var<storage,read> retry:array<u32>;
    @group(0) @binding(7) var<storage,read_write> pool:array<atomic<u32>,4>;
    const RUNNING=0u;const ESCAPED=1u;const FAILED=2u;const DONE=3u;
    ${tiledPixel}
    // 一画素を一レーンに固定すると、レーンの一組が最も長い軌道を待って空回りする。
    @compute @workgroup_size(${CREW})
    fn main(){
      let samples=u32(params[1]);
      let width=u32(params[2]);
      let size=u32(params[0]);
      let listed=params[31]>0.0;
      let count=samples*samples;
      let total=select(64u*((width+7u)/8u)*((size/width+7u)/8u),size,listed);
      let limit=u32(params[12]);
      var thread=0u;
      var index=0u;
      var subIndex=0u;
      var held=false;
      var started=false;
      var state=RUNNING;
      var hit=vec4f(0);
      var n=0u;
      var point=vec2f(0);
      ${checked ? 'var error=0.0;\n      var magnitude=0.0;' : ''}
      ${indices.map((k) => `var c${k}=vec2i(0);var z${k}=vec2i(0);`).join('')}
      loop{
        if(!started){
          if(!held){
            let next=atomicAdd(&pool[0],1u);
            if(next>=total){break;}
            thread=next;
            if(!listed){thread=tiledPixel(next,width);}
            if(thread>=size){continue;}
            index=thread;
            if(listed){index=retry[thread];}
            subIndex=0u;
            held=true;
            pixelStart();
          }
          started=true;
          state=RUNNING;
          n=${first};
          ${locate}
          ${setup}
        }
        if(state==RUNNING){
          for(let stop=min(limit,n+${BLOCK_STEPS}u);n<stop;n++){
            ${lines.join('\n')}
          }
          if(state==RUNNING){
            if(n<limit){continue;}
            hit=vec4f(2,0,0,0);
          }else if(state==ESCAPED){hit=vec4f(f32(n+4u),point,dot(point,point));}
          else{hit=vec4f(-1);}
        }
        started=false;
        held=pixelAdd(thread,subIndex,hit);
        subIndex++;
        if(held && subIndex==count){
          pixelEnd(thread,count);
          held=false;
        }
      }
    }`
  return `
    @group(0) @binding(0) var<storage,read> axes:array<i32>;
    fn trace(index:u32,subIndex:u32)->vec4f{
      let samples=u32(params[1]);
      let width=u32(params[2]);
      ${locate}
      ${setup}
      for(var n=${first};n<u32(params[12]);n++){
      ${lines.join('\n')}
      }
      return vec4f(2,0,0,0);
    }`
}
