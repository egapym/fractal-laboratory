// 軌道が分離した二次式を再計算する。単精度の絶対座標に戻すと折り返しの左右が
// 失われるため、各桁を -4096..4095 にそろえ、乗算と繰り上げを整数のまま行う。
// 実部は (x-y)(x+y)、虚部は 2xy。最大 22 項の和も符号付き 32 ビットに収まる。
const bits = 13
const base = 1 << bits
const half = base / 2

export function fixedQuadratic(deep, scaledParameter = false) {
  const multiple = scaledParameter && deep.program?.parameterMultiple
  if ((!deep.quadratic && !multiple) || deep.bailout > 64 ** 2) return null
  // 倍精度で座標を区別できる範囲では小数部 104 ビットを使い、長い反復での積の数を抑える。
  const digits = deep.task.requiredPrecision <= 54 && deep.task.precision <= 104
    ? 9
    : [16, 19, 22].find((n) => (n - 1) * bits >= Math.min(deep.precision, 21 * bits))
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

// 入力は横軸と縦軸に分け、座標展開のコストを画素数ではなく幅と高さの和に抑える。
export function quadraticAxes(deep, { digits }) {
  const { w, h, supersampling } = deep.task
  const samples = supersampling || 1
  const axes = new Int32Array((4 + (w + h) * samples) * digits)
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

export function quadraticShader({ digits, variant, mask, multiple = 1, checked = false }, record = false) {
  const indices = Array.from({ length: digits }, (_, k) => k)
  const foldImag = variant === 'fold_imag_conjugate'
  const fold = foldImag || variant.startsWith('burning_ship')
  const sign = variant === 'tricorn' || variant === 'burning_ship_conjugate' ? -1 : 1
  const lines = []
  const axis = (index) => `axes[${index}]`
  for (const k of indices) {
    lines.push(`let c${k}=vec2i(${axis(mask & 1 ? 2 * digits + k : `x+${k}u`)},${axis(mask & 2 ? 3 * digits + k : `y+${k}u`)})${multiple !== 1 ? ` * ${multiple}` : ''};
    var z${k}=vec2i(${axis(mask & 4 ? `x+${k}u` : k)},${axis(mask & 8 ? `y+${k}u` : digits + k)});`)
  }
  // 前の反復の符号は、上位桁がゼロなら最初の非ゼロ桁から求める。
  const head = `vec2f(z0)+(vec2f(z1)+vec2f(z2)*0x1p-13)*0x1p-13`
  // 省桁版は丸め誤差を画素ごとに追う。初期座標と各複素積の差を含め、短い版と
  // 本来の桁数の軌道の間を囲う。絶対値による折り返しは距離を拡大しない。
  // 桁の単位そのものは f32 の非正規数なので、誤差上限の 128 倍を直接リテラルにする。
  const rounding = `0x1p-${bits * (digits - 1) - 7}`
  lines.push(`var point=${head};
    ${checked ? `var error=${rounding};
    let failed=vec4f(-1);
    let initialQ=dot(point,point);
    var magnitude=sqrt(initialQ);
    if(abs(initialQ-params[11])<=1e-6*max(1.0,initialQ)){return failed;}` : ''}
    ${record ? 'savePoint(0u,point);' : ''}
    ${multiple === 1 ? '' : 'if(abs(dot(point,point)-params[11])<=1e-5*params[11]){return vec4f(-1);}'}
    if(dot(point,point)>params[11]){return vec4f(4,point,dot(point,point));}
    for(var n=0u;n<u32(params[12]);n++){
    ${checked ? `// 下位桁の積の切り捨て、繰り上げ、座標の差に余裕を持たせる。
    error=(2.0*magnitude+1e-5+error)*error+${rounding};
    if(!(error<1e-4)){return failed;}` : ''}`)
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
    ${multiple === 1 ? '' : 'if(abs(q-params[11])<=1e-5*params[11] || (q>params[11] && any(abs(point)<vec2f(1e-13)))){return vec4f(-1);}'}
    ${checked ? `magnitude=sqrt(q);
    let qError=(4.0*magnitude+2.0*error)*error+1e-6*max(1.0,q);
    if(abs(q-params[11])<=qError){return failed;}
    if(q>params[11]){
      if(min(abs(point.x),abs(point.y))<=error+1e-6){return failed;}
      if(params[32]>0.0 && q>1.0){
        let low=log2(log2(q-qError))-1.0;
        let high=log2(log2(q+qError))-1.0;
        if(ceil(low)!=ceil(high) || u32(255.0*(1.0-fract(low)))!=u32(255.0*(1.0-fract(high)))){return failed;}
      }
      return vec4f(f32(n+4u),point,q);
    }` : 'if(q>params[11]){return vec4f(f32(n+4u),point,q);}'}
    }
    return vec4f(2,0,0,0);`)
  return `
    @group(0) @binding(0) var<storage,read> axes:array<i32>;
    fn trace(index:u32,subIndex:u32)->vec4f{
      let samples=u32(params[1]);
      let width=u32(params[2]);
      let x=(4u+(index%width)*samples+subIndex%samples)*${digits}u;
      let y=(4u+(width+index/width+u32(params[3]))*samples+subIndex/samples)*${digits}u;
      ${lines.join('\n')}
    }`
}
