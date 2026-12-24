// 反復番号だけで決まる添字（zDelay(n/2)、zAt(n-3) など）の履歴を、画素ごとに必要な点だけ残す。
// 参照と同じ番号で進めるので、どの点をいつまで残すかは全画素で共通になる。各点に置き場所を割り当て、
// 最後に読まれた後は別の点に使い回す。zDelay(n/2) なら最大反復数の 1/4 の点で足りる。

// 画素ごとに持つ点の上限。これより多い式は従来の経路に任せる。
export const MAX_HISTORY_SLOTS = 2048

// 一反復ぶんの表は、書く場所の後に、読む点の番号と場所を読み出しの数だけ並べる。
export const historyStride = ({ reads }) => Math.ceil((1 + 2 * reads.length) / 4)

export function planHistory({ reads }, count, historyIndex) {
  // まだない点と負の番号は 0 とみなすので、-1 で表す。
  const points = reads.map(({ node, steps, lag }) => {
    const index = node ? historyIndex(node) : () => steps
    return Int32Array.from({ length: count }, (_, n) => {
      const k = lag ? n - index(n) : index(n)
      return k >= 0 && k <= n ? k : -1
    })
  })
  const last = new Int32Array(count).fill(-1)
  for (const list of points) list.forEach((k, n) => { if (k >= 0) last[k] = Math.max(last[k], n) })
  const slots = new Int32Array(count).fill(-1), ending = Array.from({ length: count }, () => []), free = []
  let used = 0
  for (let n = 0; n < count; n++) {
    // 同じ反復で読む点と、新しく残す点の場所は重ねない。
    if (n) free.push(...ending[n - 1])
    if (last[n] < 0) continue
    slots[n] = free.pop() ?? used++
    ending[last[n]].push(slots[n])
  }
  if (used >= MAX_HISTORY_SLOTS) return null
  const stride = 4 * historyStride({ reads }), table = new Float32Array(count * stride)
  for (let n = 0; n < count; n++) {
    // 読まれない点は、余分に設けた末尾の場所へ書く。
    table[n * stride] = slots[n] < 0 ? used : slots[n]
    points.forEach((list, r) => {
      table[n * stride + 1 + 2 * r] = list[n]
      table[n * stride + 2 + 2 * r] = list[n] < 0 ? used : slots[list[n]]
    })
  }
  // 配列の長さはシェーダーに埋め込む。反復数が少し変わっただけでは作り直さないよう、2 の冪の 1/4 刻みにそろえる。
  const step = 2 ** Math.max(0, Math.floor(Math.log2(used + 1)) - 2)
  return { points, table, slots: Math.ceil((used + 1) / step) * step }
}

// 反復 n の表から、読み出しごとの番号と場所を取り出す。
const entry = (i) => `plan${i >> 2}.${'xyzw'[i & 3]}`
export const historyReads = ({ ops, reads }, n, body) => {
  const used = [...new Set(ops.filter(({ kind }) => kind === 'read').map(({ a }) => a))]
  if (!used.length) return ''
  const parts = [...new Set(used.flatMap((r) => [(1 + 2 * r) >> 2, (2 + 2 * r) >> 2]))]
  return parts.map((i) => `let plan${i}=planAt(${n},${i}u);`).join('') +
    used.map((r) => body(r, entry(1 + 2 * r), entry(2 + 2 * r))).join('')
}

// 差分のまま残した点は (差分, 指数)、参照から離れた後の点は組の精度の座標を持つ。
export const historyShader = (program, slots) => (program.reads?.length ? `
var<private> savedPoints:array<vec4f,${slots}>;
var<private> separatedAt:u32;
fn planAt(n:u32,part:u32)->vec4f{return table[u32(params[26])+n*${historyStride(program)}u+part];}
fn recallPoint(k:f32)->vec2f{return select(vec2f(0.0),orbit[u32(max(k,0.0))].xy,k>=0.0);}
fn recallDelta(k:f32,slot:f32)->vec3f{return select(vec3f(0.0),savedPoints[u32(slot)].xyz,k>=0.0);}
fn recallPair(k:f32,slot:f32)->vec4f{
  if(k<0.0){return vec4f(0.0);}
  let saved=savedPoints[u32(slot)];
  let n=u32(k);
  if(n>=separatedAt){return saved;}
  return widened(orbit[n].xy,lowDigits(n)+saved.xy*power(-i32(saved.z)));
}` : '')
