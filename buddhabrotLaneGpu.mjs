/** Fractal Laboratory プロジェクトの一部。ライセンスは GPL-3.0。 */
// 長い軌道を「判定」と「再生」に分け、空いたレーンが次の標本を取りに行く GPU 描画。
// 1標本1レーンでは、SIMD の一組が最も長い軌道に付き合って空回りする。
import { wgslIterationStep } from './wgslCompiler.mjs'

// 最初のパスで終わらせる反復数。長い軌道の処理が軽いので、短く切るほど空回りが減る。
export const SHORT_ORBIT_STEPS = 8
const LANES = 16384
// 1回の投入で1レーンが進める反復数。終わらない標本は次の投入に残し、GPU を長く占有しない。
const LANE_STEPS = 8192
const QUEUE_CAPACITY = 2 ** 19
const MIN_QUEUE_CAPACITY = 2 ** 17
const MAX_GROUP_SAMPLES = 2 ** 22
// 次の標本を取りに行く判定は塊ごとに行い、分岐の回数を減らす。
const BLOCK_STEPS = 16
const COUNT_WORDS = 12
// 区間を飛ばす描画で、判定の間に覚えておく画面内の点の数。これより多く通る軌道だけを再生する。
const KEPT_VISITS = 12

// 動的な履歴は private 配列に置く。レーンごとに反復番号がずれると配列の読み書きが揃わず
// 数倍遅いので、1レーンに1標本だけを渡し、全レーンの番号をそろえて進める。
const laneSteps = (lockstep) => lockstep ? 1 : LANE_STEPS

/** 1群の標本数を、長い軌道の列があふれない範囲で決める。 */
export function planLaneGroup({ pixels, capacity, maxGroups, interactive, measured }) {
  if (interactive) return Math.min(pixels, capacity)
  const largest = Math.min(pixels * 8, maxGroups * 64, MAX_GROUP_SAMPLES)
  // 実測前は、全標本が長い軌道でも収まる数から始める。
  if (!measured) return Math.max(1, Math.min(capacity, largest))
  const share = Math.max(measured.queued / measured.samples, 1 / MAX_GROUP_SAMPLES)
  return Math.max(1, Math.min(largest, Math.max(capacity, Math.floor((capacity * 0.75) / share))))
}

/** 列の長さ。少数の標本では確保と初期化が目立つので縮め、シェーダーが増えないよう2の累乗にそろえる。 */
export function getLaneCapacity(pixels, samples, maxGroups, maxBindingBytes, paired = false) {
  const needed = Math.max(MIN_QUEUE_CAPACITY, 2 ** Math.ceil(Math.log2(samples)))
  return Math.min(QUEUE_CAPACITY, needed, pixels * 8, maxGroups * 64, Math.floor(maxBindingBytes / (paired ? 32 : 16)))
}

const visible = (p) => `!(${p}.x < 0.0 || ${p}.y < 0.0 || ${p}.x >= f32(u.width) || ${p}.y >= f32(u.height))`

// checked: 加算ごとに桁上がりを確かめる。false では確かめず、一群の総和を後で照合する。
export const laneDensityWgsl = (checked) => `
var<private> tallyLow: u32;
var<private> tallyHigh: u32;
fn tally(low: u32, high: u32) {
  tallyLow += low;
  tallyHigh += high + select(0u, 1u, tallyLow < low);
}
fn mulHigh(a: u32, b: u32) -> u32 {
  let ah = a >> 16u; let al = a & 0xffffu; let bh = b >> 16u; let bl = b & 0xffffu;
  let low = al * bl;
  let middle = ah * bl + (low >> 16u);
  let cross = al * bh + (middle & 0xffffu);
  return ah * bh + (middle >> 16u) + (cross >> 16u);
}
fn addRepeated(idx: u32, contribution: vec3<u32>, times: u32) {
  let low = contribution * times;
  let high = vec3<u32>(mulHigh(contribution.x, times), mulHigh(contribution.y, times), mulHigh(contribution.z, times));
${checked ? `  let before = vec3<u32>(atomicAdd(&acc[3u * idx], low.x), atomicAdd(&acc[3u * idx + 1u], low.y), atomicAdd(&acc[3u * idx + 2u], low.z));
  let carry = high + select(vec3<u32>(0u), vec3<u32>(1u), before > vec3<u32>(0xffffffffu) - low);
  for (var ch = 0u; ch < 3u; ch++) {
    if (carry[ch] > 0u) { atomicAdd(&accHigh[3u * idx + ch], 2u * carry[ch]); }
  }` : `  atomicAdd(&acc[3u * idx], low.x);
  atomicAdd(&acc[3u * idx + 1u], low.y);
  atomicAdd(&acc[3u * idx + 2u], low.z);
  tally(low.x, high.x);
  tally(low.y, high.y);
  tally(low.z, high.z);`}
}
${checked ? '' : `fn addSum(idx: u32, sum: vec3<u32>) {
  atomicAdd(&acc[3u * idx], sum.x);
  atomicAdd(&acc[3u * idx + 1u], sum.y);
  atomicAdd(&acc[3u * idx + 2u], sum.z);
}
fn addDensity(idx: u32, contribution: vec3<u32>) {
  addSum(idx, contribution);
  tally(contribution.x + contribution.y + contribution.z, 0u);
}`}
`

/**
 * 判定と再生のエントリーポイント。
 * 反復の書き方は短い軌道のパスと同じにする。分岐をなくすと丸め順が変わり、軌道が別物になる。
 */
export function laneShader({
  points,
  iteration, setup, declarations, convergence, seeded, cycles, anti, perTrajectory, checked, capacity, lockstep,
  outsideOrbit, historyDeclarations, historyInitialize, historyBefore, historyAfter, historyReset, diskTest,
}) {
  const step = wgslIterationStep(iteration, '_tmp_iter')
  // 画面に入り得ない点が続く区間は、一度に進める。区間の中では脱出もしないので、軌道の終わりを越えてもよい。
  const { leaps } = points, advanced = leaps ? 'leapt' : '1u'
  // 周期に入った後の各点へ残り回数をまとめて加える。色が反復ごとに変わる場合は使えない。
  const folded = cycles && anti && perTrajectory
  // 区間を飛ばす軌道が画面に残す点はわずかなので、判定の間に覚え、採用が決まったらそのまま加える。
  // 標本自身の点は 0 番、反復の点は反復番号に 1 を足した番号で区別する。標本自身は、周期に入っても一度しか通らない。
  const visit = (pixel, at) => `{
        let p = ${pixel};
        if (${visible('p')}) {
          if (visits < ${KEPT_VISITS}u) { kept[visits] = vec2<u32>(u32(p.y) * u.width + u32(p.x), ${at}); }
          visits++;
        }
      }`
  const finishTally = checked ? '' : `
  let previous = atomicAdd(&counts[4], tallyLow);
  let carried = tallyHigh + select(0u, 1u, previous > 0xffffffffu - tallyLow);
  if (carried > 0u) { atomicAdd(&counts[5], carried); }`
  const start = `
  ${points.enter}${leaps ? '\n  leaping = true;' : ''}
  let iterationLimit = u.maxIter;
  ${convergence ? '' : 'let escapeRadiusSquared = u.escapeRadius * u.escapeRadius;'}
  var c = ${points.type}(0.0);
  var z = ${points.type}(0.0);
  var iter = 0u;
  var used = 0u;
${historyDeclarations}
${historyInitialize}`
  // 標本の座標は最初のパスで求めた値を使う。計算し直すと丸めが変わることがある。
  const load = `
      c = ${points.parameter};
      z = ${points.initial};
      iter = 0u;
      ${setup}
${historyReset}`
  // 組の精度の座標は4ワードになるので、軌道の長さと周期を次の要素に置く。
  const paired = points.type === 'vec4<f32>'
  const bits = paired ? 'vec4<u32>' : 'vec2<u32>'
  const accept = (length, period = '0u') => paired
    ? `{ let place = 2u * atomicAdd(&counts[2], 1u); accepted[place] = bitcast<vec4<u32>>(point); accepted[place + 1u] = vec4<u32>(0u, 0u, ${length}, ${period}); }`
    : `accepted[atomicAdd(&counts[2], 1u)] = vec4<u32>(bitcast<vec2<u32>>(point), ${length}, ${period});`
  // 覚えた点だけで描ける軌道は、その場で加える。whole が false なら、まだたどっていない点が残っている。
  const settle = (length, { period = '0u', whole = true } = {}) => leaps ? `if (visits > ${whole ? KEPT_VISITS : 0}u) { ${accept(length, period)} } else {
        ${perTrajectory ? `let color = sampleColor(${folded ? 'iterationLimit' : length}).xyz;` : ''}
        for (var i = 0u; i < visits; i++) {
          let turn = kept[i].y;
          ${perTrajectory ? '' : 'let color = sampleColor(max(turn, 1u) - 1u).xyz;'}
          ${period === '0u' ? '' : `if (turn > iter - (${period})) { addRepeated(kept[i].x, color, 1u + (iterationLimit - turn) / (${period})); continue; }`}
          addDensity(kept[i].x, color);
        }
        settled++;
        if (faded) { smeared++; }
      }` : accept(length, period)
  return `
${declarations}
@group(0) @binding(13) var<storage, read_write> accepted: array<vec4<u32>>;

@compute @workgroup_size(64)
fn search() {
  let count = min(atomicLoad(&counts[0]), ${capacity}u);
${start}
  var point = ${points.type}(0.0);
  var running = false;
  ${leaps ? `var kept: array<vec2<u32>, ${KEPT_VISITS}>;
  var visits = 0u;
  var settled = 0u;
  var smeared = 0u;
  // 描く点までに桁が足りなくなったかどうか。脱出する最後の一歩や、上限を越えて進めた分は描かないので数えない。
  var faded = false;` : ''}
  ${cycles ? `var anchor = ${bits}(0u);
  var anchorIter = 0u;
  var checkpoint = 0u;` : ''}
  loop {
    if (!running) {
      if (used >= ${laneSteps(lockstep)}u) { break; }
      let slot = atomicAdd(&counts[1], 1u);
      if (slot >= count) { break; }
      point = queue[slot];
      let sample = point;
${load}
      running = true;
      ${leaps ? `visits = 0u;
      faded = false;
      if ((u.coordinateMask & 3u) != 0u${convergence ? '' : ` && dot(${points.high('sample')}, ${points.high('sample')}) <= escapeRadiusSquared`}) ${visit((points.samplePixel ?? points.pixel)('sample'), '0u')}` : ''}
      ${cycles ? `anchor = bitcast<${bits}>(z); anchorIter = 0u; checkpoint = 16u;` : ''}
      ${diskTest(`{ running = false; used++; ${anti ? accept('iterationLimit') : ''} continue; }`)}
    }
    var escaped = false;
    ${cycles ? 'var closed = false;' : ''}
    used += ${BLOCK_STEPS}u;
    // 回数を固定した塊にすると展開されて速い。上限を越えて進めた分は、下の判定で捨てる。
    for (var k = 0u; k < ${BLOCK_STEPS}u; k++) {
      let n = f32(iter);
${historyBefore('iter')}
      ${step}
      ${seeded ? 'if (converged) { escaped = true; break; }' : ''}
${historyAfter('iter')}
      if (${outsideOrbit('_tmp_iter')}) { escaped = true; break; }
      z = _tmp_iter;
      ${leaps ? `if (iter < iterationLimit) {
      ${visit(points.pixel('z'), 'iter + 1u')}
      faded = blurred;
      }` : ''}
      iter += ${advanced};
      ${cycles ? `// 両成分がビット単位で元へ戻った自律式は、同じ点を永久に回る。
      if (all(bitcast<${bits}>(z) == anchor)) { closed = true; break; }` : ''}
    }
    if (iter >= iterationLimit) {
      running = false;
      ${anti ? settle('iterationLimit') : ''}
    } else if (escaped) {
      running = false;
      ${anti ? '' : settle('iter')}
    }${cycles ? ` else if (closed) {
      running = false;
      ${anti ? folded ? settle('iter', { period: 'iter - anchorIter' }) : settle('iterationLimit', { whole: false }) : ''}
    } else if (iter >= checkpoint) {
      anchor = bitcast<${bits}>(z);
      anchorIter = iter;
      checkpoint = select(iter * 2u, 0xffffffffu, iter > 0x7fffffffu);
    }` : ''}
  }
  ${leaps ? `if (settled > 0u) { atomicAdd(&counts[8], settled); }
  if (smeared > 0u) { atomicAdd(&counts[7], smeared); }
${finishTally}` : ''}
}

@compute @workgroup_size(64)
fn replay() {
  let count = atomicLoad(&counts[2]);
${start}
  var orbit = vec4<u32>(0u);
  var color = vec3<u32>(0u);
  ${anti ? `// 静止した軌道や2画素を往復する軌道の加算を、レーン内でまとめる。
  var cachedPixel = vec2<u32>(0xffffffffu);
  var cachedColor0 = vec3<u32>(0u);
  var cachedColor1 = vec3<u32>(0u);` : ''}
  loop {
    if (iter >= orbit.z) {
      if (used >= ${laneSteps(lockstep)}u) { break; }
      let slot = atomicAdd(&counts[3], 1u);
      if (slot >= count) { break; }
      ${paired ? `orbit = accepted[2u * slot + 1u];
      let sample = bitcast<vec4<f32>>(accepted[2u * slot]);` : `orbit = accepted[slot];
      let sample = bitcast<vec2<f32>>(orbit.xy);`}
${load}
      used += ${leaps ? '1u' : 'max(1u, orbit.z)'};
      ${perTrajectory ? `color = sampleColor(${folded ? 'iterationLimit' : 'orbit.z'}).xyz;` : ''}
      if ((u.coordinateMask & 3u) != 0u${convergence ? '' : ` && dot(${points.high('sample')}, ${points.high('sample')}) <= escapeRadiusSquared`}) {
        let first = ${(points.samplePixel ?? points.pixel)('sample')};
        if (${visible('first')}) {
          addDensity(u32(first.y) * u.width + u32(first.x), ${perTrajectory ? 'color' : 'sampleColor(0u).xyz'});
        }
      }
      if (orbit.z == 0u) { continue; }
    }
    ${leaps ? `used += ${BLOCK_STEPS}u;` : ''}
    for (var k = 0u; k < ${BLOCK_STEPS}u; k++) {
      let n = f32(iter);
${historyBefore('iter')}
      ${step}
${historyAfter('iter')}
      if (${outsideOrbit('_tmp_iter')}) {
        // 脱出点は密度の累積対象から除く。
        iter = orbit.z;
        break;
      }
      z = _tmp_iter;
      let p = ${points.pixel('z')};
      if (${visible('p')}) {
        let idx = u32(p.y) * u.width + u32(p.x);
        ${perTrajectory ? '' : 'color = sampleColor(iter).xyz;'}
        ${folded ? `if (orbit.w > 0u && iter >= orbit.z - orbit.w) {
          addRepeated(idx, color, 1u + (iterationLimit - 1u - iter) / orbit.w);
        } else {` : ''}
        ${anti ? `${checked ? '' : 'tally(color.x + color.y + color.z, 0u);'}
        if (idx == cachedPixel.x) {
          accumulateLocal(idx, &cachedColor0, color);
        } else if (idx == cachedPixel.y) {
          accumulateLocal(idx, &cachedColor1, color);
        } else {
          if (cachedPixel.y != 0xffffffffu) { addSum(cachedPixel.y, cachedColor1); }
          cachedPixel = vec2<u32>(idx, cachedPixel.x);
          cachedColor1 = cachedColor0;
          cachedColor0 = color;
        }` : 'addDensity(idx, color);'}
        ${folded ? '}' : ''}
      }
      iter += ${advanced};
      if (iter >= orbit.z) { break; }
    }${points.settle ?? ''}
  }
  ${anti ? `if (cachedPixel.x != 0xffffffffu) { addSum(cachedPixel.x, cachedColor0); }
  if (cachedPixel.y != 0xffffffffu) { addSum(cachedPixel.y, cachedColor1); }` : ''}
${finishTally}
}
`
}

/** 最初のパス。短い軌道はここで描き切り、残りの座標を列へ渡す。 */
export const laneClassifyWgsl = ({ checked, capacity, body, points }) => `
@group(0) @binding(6) var<storage, read_write> queue: array<${points.type}>;
@group(0) @binding(7) var<storage, read_write> counts: array<atomic<u32>>;
${checked ? '' : 'var<workgroup> groupTally: atomic<u32>;'}

fn enqueue(sample: ${points.type}) {
  let slot = atomicAdd(&counts[0], 1u);
  if (slot < ${capacity}u) { queue[slot] = sample; }
}

fn classifySample(id: u32) {
${body}
}

@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  if (gid.x < u.invocations) { classifySample(gid.x); }
  ${checked ? '' : `// 1レーンは最大${SHORT_ORBIT_STEPS + 1}点なので、64レーンの合計は32 bitに収まる。
  atomicAdd(&groupTally, tallyLow);
  workgroupBarrier();
  if (lane == 0u) {
    let sum = atomicLoad(&groupTally);
    if (atomicAdd(&counts[4], sum) > 0xffffffffu - sum) { atomicAdd(&counts[5], 1u); }
  }`}
}
`

// 桁あふれは必ず総和を 2^32 の倍数だけ減らす。全画素の下位ワードの総和を、
// 足したはずの量と 64 bit で比べれば、加算ごとに確かめなくても見つかる。
// 同じ走査で 2^31 以上の値を上位へ移し、次の一群に 2^31 の余裕を残す。
const auditWgsl = (words) => `
@group(0) @binding(0) var<storage, read_write> acc: array<u32>;
@group(0) @binding(1) var<storage, read_write> accHigh: array<u32>;
@group(0) @binding(2) var<storage, read_write> audit: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> counts: array<u32>;
var<workgroup> low16: atomic<u32>;
var<workgroup> high16: atomic<u32>;
var<workgroup> moved: atomic<u32>;

fn addWide(word: u32, low: u32, high: u32) {
  let carry = high + select(0u, 1u, atomicAdd(&audit[word], low) > 0xffffffffu - low);
  if (carry > 0u) { atomicAdd(&audit[word + 1u], carry); }
}

@compute @workgroup_size(64)
fn scan(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  var low = 0u;
  var high = 0u;
  var carries = 0u;
  for (var k = 0u; k < 32u; k++) {
    let i = gid.x * 32u + k;
    if (i >= ${words}u) { break; }
    let value = acc[i];
    low += value & 0xffffu;
    high += value >> 16u;
    if (value >= 0x80000000u) {
      acc[i] = value - 0x80000000u;
      accHigh[i] += 1u;
      carries++;
    }
  }
  atomicAdd(&low16, low);
  atomicAdd(&high16, high);
  atomicAdd(&moved, carries);
  workgroupBarrier();
  if (lane == 0u) {
    let h = atomicLoad(&high16);
    let l = atomicLoad(&low16);
    let sum = (h << 16u) + l;
    addWide(0u, sum, (h >> 16u) + select(0u, 1u, sum < l));
    let count = atomicLoad(&moved);
    addWide(2u, count << 31u, count >> 1u);
  }
}

@compute @workgroup_size(1)
fn settle() {
  let sum = vec2<u32>(atomicLoad(&audit[0]), atomicLoad(&audit[1]));
  let moved = vec2<u32>(atomicLoad(&audit[2]), atomicLoad(&audit[3]));
  let base = vec2<u32>(atomicLoad(&audit[4]), atomicLoad(&audit[5]));
  let low = base.x + counts[4];
  let high = base.y + counts[5] + select(0u, 1u, low < base.x);
  // audit[7] は、ほかの経路が密度を変えた直後の基準の取り直し。
  if (atomicLoad(&audit[7]) == 0u && any(sum != vec2<u32>(low, high))) { atomicStore(&audit[6], 1u); }
  counts[6] = atomicLoad(&audit[6]);
  atomicStore(&audit[4], sum.x - moved.x);
  atomicStore(&audit[5], sum.y - moved.y - select(0u, 1u, sum.x < moved.x));
  for (var i = 0u; i < 4u; i++) { atomicStore(&audit[i], 0u); }
  atomicStore(&audit[7], 0u);
}
`

/** 列と計数を flights 組持ち、その数の群まで同時に投入できる。 */
export async function createLanePipelines(device, code, { uniforms, bands, histogram, pixels, capacity, paired, flights, checked, colorCount, lockstep, leaps = false, extra = {} }) {
  const owned = []
  const buffer = (label, size, usage) => {
    const created = device.createBuffer({ label, size, usage })
    owned.push(created)
    return created
  }
  const destroy = () => { for (const item of owned) item.destroy() }
  const { STORAGE, COPY_DST, COPY_SRC, MAP_READ, UNIFORM } = GPUBufferUsage
  try {
    const module = device.createShaderModule({ code })
    // 別々のスレッドでコンパイルできるよう、まとめて要求する。
    const pipeline = (source, entryPoint) =>
      device.createComputePipelineAsync({ layout: 'auto', compute: { module: source, entryPoint } })
    const auditModule = checked ? null : device.createShaderModule({ code: auditWgsl(pixels * 3) })
    const [classify, search, replay, scan, settle, prepare] = await Promise.all([
      pipeline(module, 'classify'), pipeline(module, 'search'), pipeline(module, 'replay'),
      auditModule && pipeline(auditModule, 'scan'), auditModule && pipeline(auditModule, 'settle'),
      colorCount ? pipeline(module, 'prepareColors') : null,
    ])
    const bind = (target, entries) => ({ pipeline: target, group: device.createBindGroup({
      layout: target.getBindGroupLayout(0),
      entries: Object.entries(entries).map(([binding, resource]) => ({ binding: Number(binding), resource: { buffer: resource } })),
    }) })
    const [low, high] = histogram
    const colors = colorCount ? buffer('Buddhabrot step colors', colorCount * 16, STORAGE | UNIFORM) : null
    const drawing = { 0: uniforms, 1: low, 4: bands[0], 5: bands[1], ...(checked ? { 8: high } : {}), ...(colors ? { 12: colors } : {}), ...extra }
    const laneGroups = lockstep ? Math.ceil(capacity / 64) : LANES / 64
    const audit = checked ? null : buffer('Buddhabrot density audit', 32, STORAGE | COPY_DST)
    const slots = Array.from({ length: flights }, () => {
      const queue = buffer('Buddhabrot long samples', capacity * (paired ? 16 : 8), STORAGE)
      const counts = buffer('Buddhabrot lane counts', COUNT_WORDS * 4, STORAGE | COPY_DST | COPY_SRC)
      const accepted = buffer('Buddhabrot accepted orbits', capacity * (paired ? 32 : 16), STORAGE)
      const staging = buffer('Buddhabrot lane count readback', COUNT_WORDS * 4, COPY_DST | MAP_READ)
      return { counts, staging,
        classify: bind(classify, leaps ? { 0: uniforms, 6: queue, 7: counts, ...extra } : { ...drawing, 6: queue, 7: counts }),
        search: bind(search, leaps ? { ...drawing, 6: queue, 7: counts, 13: accepted } : { 0: uniforms, 6: queue, 7: counts, 13: accepted, ...extra }),
        replay: bind(replay, { ...drawing, 7: counts, 13: accepted }),
        settle: settle && bind(settle, { 2: audit, 3: counts }) }
    })
    const scanPass = scan && bind(scan, { 0: low, 1: high, 2: audit })
    const encodePass = (encoder, { pipeline: target, group }, count) => {
      const pass = encoder.beginComputePass()
      pass.setPipeline(target)
      pass.setBindGroup(0, group)
      pass.dispatchWorkgroups(count)
      pass.end()
    }
    const encodeAudit = (encoder, slot) => {
      if (checked) return
      encodePass(encoder, scanPass, Math.ceil((pixels * 3) / 2048))
      encodePass(encoder, slot.settle, 1)
    }
    const run = async (slot, samples) => {
      const encoder = device.createCommandEncoder()
      if (samples) {
        encoder.clearBuffer(slot.counts)
        encodePass(encoder, slot.classify, Math.ceil(samples / 64))
      }
      encodePass(encoder, slot.search, laneGroups)
      encodePass(encoder, slot.replay, laneGroups)
      encodeAudit(encoder, slot)
      encoder.copyBufferToBuffer(slot.counts, 0, slot.staging, 0, COUNT_WORDS * 4)
      device.queue.submit([encoder.finish()])
      await slot.staging.mapAsync(GPUMapMode.READ)
      const words = new Uint32Array(slot.staging.getMappedRange()).slice()
      slot.staging.unmap()
      const queued = Math.min(words[0], capacity)
      const searched = Math.min(words[1], queued)
      const drawn = Math.min(words[3], words[2])
      return { queued: words[0], overflow: words[0] > capacity, invalid: words[6] !== 0,
        remaining: queued - searched + words[2] - drawn, searched, accepted: words[2], drawn, blurred: words[7], settled: words[8] }
    }
    return {
      slots, destroy, checked, capacity,
      /** 新しい一群。標本番号の先頭は、呼び出し側がユニフォームに書いておく。 */
      start: (slot, samples) => run(slot, samples),
      /** 歩数の上限で残った軌道を続ける。行き過ぎた取り出し位置は件数まで戻す。 */
      resume(slot, { queued, searched, accepted, drawn }) {
        device.queue.writeBuffer(slot.counts, 0, Uint32Array.of(queued, searched, accepted, drawn, 0, 0, 0, 0))
        return run(slot, 0)
      },
      /** ヒストグラムを消すときは、照合の基準も同じ命令で消す。 */
      clear(encoder) { if (audit) encoder.clearBuffer(audit) },
      /** 低速再生などが同じ密度へ加算した後に、照合の基準を取り直す。 */
      rebase() {
        if (checked) return
        device.queue.writeBuffer(audit, 28, Uint32Array.of(1))
        const encoder = device.createCommandEncoder()
        encodeAudit(encoder, slots[0])
        device.queue.submit([encoder.finish()])
      },
      prepareColors: prepare && bind(prepare, { 0: uniforms, 4: bands[0], 5: bands[1], 11: colors }),
    }
  } catch (error) {
    destroy()
    throw error
  }
}
