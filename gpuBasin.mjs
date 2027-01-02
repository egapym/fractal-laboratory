// 中立に近い周期点に捕まる画素を、GPU で内側と決めるための表と WGSL。吸引域の形は basinShape.mjs で一度だけ求め、
// 各画素は、軌道がその中に入ったかどうかだけを調べる。公開ページの本体では WebAssembly を作れないので、ここでは JavaScript で進める。
import { addFamily, decidedByRate, familiesFor } from './basinShape.mjs'
import { compileIterationFunction } from './customFunctionParser.mjs'
import { isTrapped, lastShape } from './orbitCapture.mjs'
import { ESCAPED, ORBIT, RESTED, RETURNED } from './orbitWasm.mjs'
import { makeLinearizer } from './rebasedPerturbation.mjs'

// 調べる画素の数と、その軌道を追う長さ。
const SCOUTS = 32, FIRST_CHECK = 2 ** 16
// 折れ線の点の数と、c の差の多項式に残す項の大きさ。GPU では単精度で足りる。
const POINTS = 256, NEGLIGIBLE = 2 ** -26
const MAX_BASINS = 4, MAX_PERIOD = 4096

// orbitWasm.mjs の run と turn と同じ働きを、JavaScript で行う。続けて使えるのは一つの軌道だけ。
const kernels = new WeakMap()
function scripted(formula, program) {
  if (kernels.has(program)) return kernels.get(program)
  const next = compileIterationFunction(formula), linearize = makeLinearizer(program), words = new Float64Array(21)
  const run = (steps) => {
    const [, , re, im, bailout, startX, startY, home, markX, markY] = words
    let x = words[0], y = words[1], closest = words[ORBIT.CLOSEST], closestAt = words[ORBIT.CLOSEST_AT], since = words[ORBIT.SINCE], state = 0, n = 0
    while (n < steps) {
      const z = next(x, y, re, im, n)
      if (z[0] === x && z[1] === y) {
        state = RESTED
        break
      }
      x = z[0]
      y = z[1]
      n++
      since++
      if (!(x * x + y * y <= bailout)) {
        state = ESCAPED
        break
      }
      const size = Math.max(Math.abs(x - markX), Math.abs(y - markY))
      if (size < closest) {
        closest = size / 2
        closestAt = since
      }
      if (Math.abs(x - startX) < home && Math.abs(y - startY) < home) {
        state = RETURNED
        break
      }
    }
    words[ORBIT.X] = x
    words[ORBIT.Y] = y
    words[ORBIT.CLOSEST] = closest
    words[ORBIT.CLOSEST_AT] = closestAt
    words[ORBIT.SINCE] = since
    words[ORBIT.STATE] = state
    return n
  }
  const turn = (steps) => {
    let [x, y, re, im, bailout] = words, p = 1, q = 0, r = 0, s = 1
    for (let n = 0; n < steps; n++) {
      const { a } = linearize(x, y, re, im, 0, n), z = next(x, y, re, im, n)
      ;[p, q, r, s] = [a[0] * p + a[1] * r, a[0] * q + a[1] * s, a[2] * p + a[3] * r, a[2] * q + a[3] * s]
      x = z[0]
      y = z[1]
      if (!(x * x + y * y <= bailout)) return 0
    }
    words[ORBIT.X] = x
    words[ORBIT.Y] = y
    words.set([p, q, r, s], ORBIT.SLOPE)
    return 1
  }
  const kernel = { words, run, turn }
  kernels.set(program, kernel)
  return kernel
}

/** 少数の画素の軌道から、画面で使える吸引域の形を求める。place(k, count) は、調べる画素の初期値と c を返す。 */
export function findBasins(formula, program, { view, bailout, limit, place, stopped = () => false }) {
  if (limit < 2 * FIRST_CHECK) return []
  const kernel = scripted(formula, program), { words, run } = kernel, whole = { ...view, start: place(0, SCOUTS).z }, known = familiesFor(kernel, bailout, whole)
  for (let k = 0; k < SCOUTS && known.list.length < MAX_BASINS; k++) {
    if (stopped()) return []
    const { z, c } = place(k, SCOUTS)
    if (known.list.some((family) => family.covers(c))) continue
    words.fill(0)
    words.set([...z, ...c, bailout])
    words[ORBIT.MARK_X] = 1e10
    run(FIRST_CHECK)
    if (words[ORBIT.STATE]) continue
    const before = lastShape, from = [words[ORBIT.X], words[ORBIT.Y]]
    const trapped = isTrapped(kernel, from, c, bailout, FIRST_CHECK, true, new Set())
    // すぐに確かめられる画素ばかりなら、領域の形を作る手間に見合わない。
    if (lastShape && lastShape !== before && lastShape.period <= MAX_PERIOD && (!trapped || decidedByRate(known, kernel, bailout, whole, program))) addFamily(known, kernel, c, bailout, lastShape, whole, program)
  }
  return known.list
}

const pair = (x) => [Math.fround(x), x - Math.fround(x)]

/** GPU の表に並べる値。c は画面の参照の c。先頭に形の数、続けて形ごとの位置を置く。 */
export function basinValues(basins, c) {
  const values = [basins.length, 0, 0, 0, ...new Array(Math.ceil(basins.length / 4) * 4).fill(0)]
  basins.forEach(({ center, reach, period, multiplier, pull, curves, terms }, k) => {
    values[4 + k] = values.length / 4
    const step = curves ? curves[0].x.length / POINTS : 0, [a, b] = curves ? [terms[0].x[0], terms[0].y[0]] : [0, 0]
    const points = !curves ? [[]] : curves.map(({ x, y }, t) => Array.from({ length: POINTS }, (_, i) => [x[i * step] - (t ? 0 : a), y[i * step] - (t ? 0 : b)]))
    const size = Math.max(...points[0].map(([x, y]) => Math.hypot(x, y)))
    while (points.length > 1 && points.at(-1).every(([x, y]) => Math.hypot(x, y) < NEGLIGIBLE * size)) points.pop()
    const [p, q] = multiplier(center)
    let box = 0
    for (let i = 0; curves && i < POINTS; i++) box = Math.max(box, points.reduce((sum, list) => sum + Math.hypot(...list[i]), 0))
    values.push(...pair(a), ...pair(b),
      center[0] - c[0], center[1] - c[1], 1 / reach, box,
      // 1-|λ|² と、判定に要る大きさ。
      p, q, (1 - Math.hypot(p, q)) * (1 + Math.hypot(p, q)), 2 * Math.max(pull, 2 ** -40) + 2 ** -21 * terms.slice(1).reduce((sum, { size, turn }) => sum + Math.hypot(size, turn), 0),
      points.length, period, Number(!curves), 0)
    for (let t = 0; t < 8; t++) values.push(...(t && terms[t] ? [terms[t].size, terms[t].turn] : [0, 0]))
    for (let i = 0; curves && i < POINTS; i++) for (const list of points) values.push(...list[i])
    while (values.length % 4) values.push(0)
  })
  return values
}

/** 軌道が吸引域に入ったかどうかを調べる WGSL。findBasin は、画素の c に使える形を選ぶ。 */
export const basinShader = `
var<private> basin:u32;
var<private> basinPoint:vec4f;
var<private> basinPlace:vec2f;
var<private> basinBox:f32;
var<private> basinPeriod:u32;
var<private> seeking:u32;
// 軌道を進めなくても、内側と決まった。
var<private> capturedByRate:bool;
fn basinTimes(a:vec2f,b:vec2f)->vec2f{return vec2f(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
fn findBasin(at:u32,dc:vec2f,ec:i32){
  basin=0u;seeking=0u;capturedByRate=false;
  for(var k=0u;k<u32(table[at].x);k++){
    let row=at+u32(table[at+1u+k/4u][k%4u]);
    let range=table[row+1u];let rate=table[row+2u];
    let place=(dc*power(-ec)-range.xy)*range.z;
    if(dot(place,place)>1.0){continue;}
    // 乗数の、中心での値からの差。
    var change=vec2f(0.0);
    for(var t=7;t>=1;t--){let pair=table[row+4u+u32(t)/2u];change=basinTimes(change+select(pair.xy,pair.zw,(t&1)==1),place);}
    if(rate.z-2.0*dot(rate.xy,change)-dot(change,change)<=rate.w){continue;}
    capturedByRate=table[row+3u].z>0.0;
    basin=row;basinPlace=place;basinPoint=table[row];basinBox=range.w;basinPeriod=u32(table[row+3u].y);
    return;
  }
}
fn inBasin(z:vec2f,zLow:vec2f)->bool{
  let p=(z-basinPoint.xz)+(zLow-basinPoint.yw);
  let terms=u32(table[basin+3u].x);
  var inside=false;
  var last=basinEdge(${POINTS - 1}u,terms);
  for(var i=0u;i<${POINTS}u;i++){
    let next=basinEdge(i,terms);
    if((next.y>p.y)!=(last.y>p.y) && p.x-next.x<(last.x-next.x)*((p.y-next.y)/(last.y-next.y))){inside=!inside;}
    last=next;
  }
  return inside;
}
fn basinEdge(i:u32,terms:u32)->vec2f{
  var sum=vec2f(0.0);
  for(var t=i32(terms)-1;t>=0;t--){
    let at=i*terms+u32(t);let pair=table[basin+8u+at/2u];
    sum=basinTimes(sum,basinPlace)+select(pair.xy,pair.zw,(at&1u)==1u);
  }
  return sum;
}`
