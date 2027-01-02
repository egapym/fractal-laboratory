// 周期点が消えた跡や中立に近い周期点のそばを、少しずつ進む区間をまとめる。参照を離れた画素は、この区間を通るたびに
// 何百回もの反復を繰り返す。入口の点の近くでは、区間の全部の反復をまとめた写像が、位置のずれと c の差の短い多項式になる。
// 写像は式の値だけから標本化して求めるので、式の形にも周期にもよらない。反復の回数は固定なので、丸めで回数が変わることもない。
import { compileIterationFunction } from './customFunctionParser.mjs'

// 入口を探す軌道の長さと、周期の上限。
const MAX_ORBIT = 2 ** 14, MAX_PERIOD = 64
// まとめる価値のある、区間の最も短い長さ。
const LEAST_SPAN = 256
// 一周期の歩みの上限と、歩みが一周期に変わる割合の上限。この割合は、周期点から遠いほど大きい。遠いほど飛ばせる反復が増え、項も増える。
const SLOW = 2 ** -7, STEADY = 1 / 32
// 入口の円の半径（一周期の歩みに対する比）と、使う範囲。円の外接正方形の中に収める。
const REACH = 4, INNER = 0.7
const SAMPLES = 16, MAX_DEGREE = 13
// 入口の両側に並べる写像の数の上限と下限。
const TILES = 8, LEAST_TILES = 4
// 入口を探す画素の数、通り道を調べる画素の数と、一つの画素で追う長さ（区間の反復数に対する比）。
const FINDERS = 8, SCOUTS = 48, SCOUT_LENGTH = 16
// 写像を一つ作る時間で GPU が進める通過の数。通過がこれより少なければ作らない。
const WORTH = 100000
// 省く項の大きさと、確かめる点での誤差の上限（一周期の歩みに対する比）。
const TOLERANCE = 2 ** -33, LARGEST_ERROR = 2 ** -26
const CHECKS = [[0.69, 0.69, 0.7, -0.4], [-0.65, 0.3, -0.5, 0.7], [0.1, -0.68, 0.2, 0.9], [-0.4, -0.6, -0.95, -0.1]]
// 単精度で足りない項の次数の上限。
export const PAIRED_ROWS = 3

const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1])

/** 軌道の中で、ゆっくり進む区間の入口 at、周期 period、反復数 span、入口での歩み step とその向き heading を求める。 */
export function findPassage(orbit) {
  for (let period = 1; period <= MAX_PERIOD; period++) {
    for (let at = 2 * period; at + LEAST_SPAN < orbit.length; at += period) {
      const [a, b, d] = [orbit[at], orbit[at - period], orbit[at - 2 * period]], step = distance(a, b)
      // 歩みが縮んでいて、その変わり方がゆるやかになった所を入口とする。
      if (!(step < SLOW && step > 0 && step < distance(b, d) && Math.hypot(a[0] - 2 * b[0] + d[0], a[1] - 2 * b[1] + d[1]) < STEADY * step)) continue
      // 歩みがいったん縮み、入口と同じ大きさに戻るまでを一つにまとめる。
      let n = at + period
      while (n < orbit.length && distance(orbit[n], orbit[n - period]) < step) n += period
      if (n < orbit.length && n - at >= LEAST_SPAN) return { at, period, span: n - at, step, point: a, heading: [(a[0] - b[0]) / step, (a[1] - b[1]) / step] }
      at = n
    }
  }
  return null
}

function follow(next, [x, y], [re, im], bailout, limit) {
  const orbit = [[x, y]]
  while (orbit.length <= limit) {
    const z = next(x, y, re, im, orbit.length - 1)
    x = z[0]
    y = z[1]
    if (!(x * x + y * y < bailout)) break
    orbit.push([x, y])
  }
  return orbit
}

/**
 * 区間の写像を、入口のずれ u と c の差 w の多項式にする。view は、画面の隅までの c の差。作れないか、作る時間に見合うほど画素が通らなければ null を返す。
 * place(k, count) は、調べる画素の初期値と c を返す。pixels は、これから計算する画素の数。
 * 画素は歩みと直角の向きに散らばって入口を通るので、同じ反復数の写像を横に並べて作る。
 */
export function buildPassage(formula, { start, c, view, bailout, limit, place, pixels, stopped = () => false }) {
  const next = compileIterationFunction(formula), length = Math.min(limit, MAX_ORBIT)
  const own = findPassage(follow(next, start, c, bailout, length))
  let found = own
  // 参照の軌道が区間の途中から始まる画面では、画素の軌道から探す。
  for (let k = 0; !found && k < FINDERS; k++) {
    if (stopped()) return null
    const { z, c } = place(k, FINDERS)
    found = findPassage(follow(next, z, c, bailout, length))
  }
  if (!found) return null
  const { span, step, point, heading } = found
  const run = (x, y, re, im) => {
    for (let n = 0; n < span; n++) {
      const z = next(x, y, re, im, n)
      x = z[0]
      y = z[1]
      if (!(x * x + y * y < bailout)) return null
    }
    return [x, y]
  }
  const end = run(...point, ...c), least = 2 ** -40, beside = end && run(...point, c[0] + least, c[1])
  if (!beside) return null
  // 2 の冪にそろえ、GPU での割り算に丸めを入れない。ごく狭い画面では、倍精度で区別できる広さまで標本の円を広げる。
  const radius = 2 ** Math.round(Math.log2(REACH * step)), sway = distance(beside, end) / least
  const spread = 2 ** Math.ceil(Math.log2(Math.max(view, step / Math.max(sway, 1)))), reach = INNER * radius
  const range = busyTiles(next, found, reach, own ? found.at + span / 2 : 0, { bailout, limit, place, pixels, stopped })
  if (!range) return null
  const shared = { run, c, view, radius, spread, step, heading }, middle = buildTile(shared, point, SAMPLES, stopped)
  if (!middle) return null
  // c の差の次数は並びの中でほとんど変わらない。余裕があれば、残りの標本を半分にする。
  const samples = middle.rows.every((row) => row.length <= SAMPLES / 4) ? SAMPLES / 2 : SAMPLES, tiles = [middle]
  let first = 0
  for (const side of [-1, 1]) {
    for (let k = 1; k <= side * range[side < 0 ? 0 : 1]; k++) {
      const shift = 2 * reach * side * k, tile = buildTile(shared, [point[0] - shift * heading[1], point[1] + shift * heading[0]], samples, stopped)
      if (!tile) break
      if (side < 0) {
        tiles.unshift(tile)
        first--
      } else tiles.push(tile)
    }
  }
  return stopped() ? null : { ...found, radius, spread, reach, first, tiles }
}

/** 少数の画素の軌道から、作る価値のある入口の並びの両端を求める。なければ null を返す。 */
function busyTiles(next, { span, point, heading }, reach, first, { bailout, limit, place, pixels, stopped }) {
  const visits = new Array(2 * TILES + 1).fill(0), last = Math.min(limit, SCOUT_LENGTH * span)
  for (let k = 0; k < SCOUTS; k++) {
    if (stopped()) return null
    // 倍精度で見分けられない画素にも、離れた後の道筋の違いが出るように、わずかにずらす。
    const { z: [p, q], c: [re, im] } = place(k, SCOUTS), moved = re + ((k + 0.5) / SCOUTS - 0.5) * 2 ** -44
    // 参照も通る最初の通過は、差分のまま進む。
    for (let n = 0, x = p, y = q, rest = first; n < last; n++) {
      const z = next(x, y, moved, im, n)
      x = z[0]
      y = z[1]
      if (!(x * x + y * y < bailout)) break
      if (n < rest) continue
      const a = x - point[0], b = y - point[1]
      if (!(Math.abs(a * heading[0] + b * heading[1]) < reach)) continue
      const tile = TILES + Math.round((b * heading[0] - a * heading[1]) / (2 * reach))
      if (!(tile >= 0 && tile < visits.length)) continue
      visits[tile]++
      rest = n + span
    }
  }
  // まれにしか通らない入口を省くと、そこを通る画素だけが長く残り、ほかの計算が終わった後の待ち時間になる。
  // 調べた画素が通らなかった入口も、少し先まで作る。
  const passes = visits.reduce((a, b) => a + b, 0)
  return passes * pixels > WORTH * SCOUTS ? [visits.findIndex(Boolean) - TILES, visits.findLastIndex(Boolean) - TILES].map((k, i) => (i ? Math.max(k, LEAST_TILES) : Math.min(k, -LEAST_TILES))) : null
}

/** 点 point のまわりの写像。rows[j][k] は u^j w^k の係数で、step を単位とする。 */
function buildTile({ run, c, view, radius, spread, step, heading }, point, samples, stopped) {
  const end = run(...point, ...c)
  if (!end) return null
  const columns = []
  for (const [a, b] of circle(samples)) {
    if (stopped()) return null
    const values = circle(SAMPLES).map(([p, q]) => run(point[0] + radius * p, point[1] + radius * q, c[0] + spread * a, c[1] + spread * b))
    if (values.some((value) => !value)) return null
    columns.push(transform(values.map(([x, y]) => [(x - end[0]) / step, (y - end[1]) / step])))
  }
  const rows = columns[0].map((_, j) => transform(columns.map((column) => column[j])).slice(0, Math.max(0, MAX_DEGREE + 1 - j)))
  for (const row of rows) while (row.length && Math.hypot(...row.at(-1)) < TOLERANCE) row.pop()
  while (rows.length && !rows.at(-1).length) rows.pop()
  if (rows.length < 2) return null
  const tile = { point, end, step, rows }
  for (const [p, q, a, b] of CHECKS) {
    const u = [p * heading[0] - q * heading[1], p * heading[1] + q * heading[0]]
    const truth = run(point[0] + radius * u[0], point[1] + radius * u[1], c[0] + view * a * INNER, c[1] + view * b * INNER)
    const value = crossTile(tile, u, [view * a * INNER / spread, view * b * INNER / spread])
    if (!(truth && distance(truth, value) < LARGEST_ERROR * step)) return null
  }
  return tile
}

const circle = (count) => Array.from({ length: count }, (_, k) => [Math.cos(2 * Math.PI * k / count), Math.sin(2 * Math.PI * k / count)])

// 円周上の値をフーリエ変換し、係数を取り出す。
function transform(values) {
  const wave = circle(values.length)
  return values.map((_, j) => values.reduce(([x, y], [p, q], k) => {
    const [a, b] = wave[(j * k) % wave.length]
    return [x + (p * a + q * b) / wave.length, y + (q * a - p * b) / wave.length]
  }, [0, 0]))
}

/** 多項式の値。u と w は、円の半径に対する比。 */
export function crossTile({ rows, end, step }, [p, q], [a, b]) {
  let x = 0, y = 0
  for (let j = rows.length - 1; j >= 0; j--) {
    let s = 0, t = 0
    for (let k = rows[j].length - 1; k >= 0; k--) [s, t] = [s * a - t * b + rows[j][k][0], s * b + t * a + rows[j][k][1]]
    ;[x, y] = [x * p - y * q + s, x * q + y * p + t]
  }
  return [end[0] + step * x, end[1] + step * y]
}

const pair = ([x, y]) => [Math.fround(x), x - Math.fround(x), Math.fround(y), y - Math.fround(y)]

/** GPU の表に並べる値。先頭は入口の位置、向きと大きさ、反復数と並びの範囲で、写像ごとの位置、写像と続く。 */
export function passageValues({ point, heading, reach, span, first, tiles, radius, spread, step }) {
  const unit = 2 ** Math.round(Math.log2(step)), values = [...pair(point), ...heading, reach, (2 * first + tiles.length - 1) * reach, span, first, tiles.length * reach, 0]
  const ahead = values.length
  for (let k = 0; k < Math.ceil(tiles.length / 4) * 4; k++) values.push(0)
  tiles.forEach(({ rows, point, end }, k) => {
    values[ahead + k] = values.length / 4
    values.push(...pair(point), ...pair(end), 1 / radius, Math.log2(spread), unit, rows.length)
    let at = 3 + rows.length
    for (const row of rows) {
      values.push(at, row.length, 0, 0)
      at += row.length
    }
    for (const row of rows) for (const [x, y] of row) values.push(...pair([x * step / unit, y * step / unit]))
  })
  return values
}

/** 入口に着いた画素を出口へ移す WGSL。at は表の位置。 */
export const passageShader = `
var<private> passPoint:vec4f;
var<private> passHeading:vec2f;
var<private> passMiddle:f32;
var<private> passSize:vec2f;
var<private> passSpan:u32;
fn readPassage(at:u32){
  let size=table[at+1u];let range=table[at+2u];
  passPoint=table[at];passHeading=size.xy;passMiddle=size.w;passSize=vec2f(size.z,range.z);passSpan=u32(range.x);
}
// 入口からのずれを、歩みの向きと、並びの中央から測った横向きに分ける。
fn passPlace(z:vec2f,zLow:vec2f)->vec2f{
  let d=(z-passPoint.xz)+(zLow-passPoint.yw);
  return vec2f(d.x*passHeading.x+d.y*passHeading.y,d.y*passHeading.x-d.x*passHeading.y-passMiddle);
}
fn passTile(at:u32,across:f32)->u32{
  let count=u32(passSize.y/passSize.x+0.5);
  let k=min(u32(max((across+passSize.y)/(2.0*passSize.x),0.0)),count-1u);
  return at+u32(table[at+3u+k/4u][k%4u]);
}
fn passTimes(a:vec2f,b:vec2f)->vec2f{return vec2f(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
fn passTimesPair(a:vec4f,b:vec4f)->vec4f{return vec4f(pSub(pMul(a.xy,b.xy),pMul(a.zw,b.zw)),pAdd(pMul(a.xy,b.zw),pMul(a.zw,b.xy)));}
fn passAdd(a:vec4f,b:vec4f)->vec4f{return vec4f(pAdd(a.xy,b.xy),pAdd(a.zw,b.zw));}
fn crossPassage(at:u32,z:vec4f,dc:vec2f,ec:i32)->vec4f{
  let enter=table[at];let leave=table[at+1u];let size=table[at+2u];
  let u=vec4f(pSub(z.xy,enter.xy),pSub(z.zw,enter.zw))*size.x;
  let w=dc*power(-ec-i32(size.y));
  var sum=vec4f(0.0);
  for(var j=i32(size.w)-1;j>=0;j--){
    let row=table[at+3u+u32(j)];
    let base=at+u32(row.x);
    // c の差の二次より先と、高い次数の行は小さいので、単精度で足りる。
    let whole=select(0,2,j<${PAIRED_ROWS});
    var part=vec2f(0.0);
    for(var k=i32(row.y)-1;k>=whole;k--){part=passTimes(part,w)+table[base+u32(k)].xz;}
    if(whole==0){sum=vec4f(passTimes(sum.xz,u.xz)+part,0.0,0.0).xzyw;}
    else{
      sum=passTimesPair(sum,u);
      var line=vec4f(part.x,0.0,part.y,0.0);
      for(var k=min(i32(row.y),2)-1;k>=0;k--){line=passAdd(passTimesPair(line,vec4f(w.x,0.0,w.y,0.0)),table[base+u32(k)]);}
      // 二次より先の項は、二次の係数から始まる。
      sum=passAdd(sum,line);
    }
  }
  return passAdd(leave,sum*size.z);
}`
