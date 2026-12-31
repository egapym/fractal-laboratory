import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  affectedModules, compileChange, hasSignOfChange, judge, moduleGraph, reachableModules, saltShader, selectCases, steadierWorkload, summarize,
} from './renderPerformanceAnalysis.mjs'
import { formatReport } from './renderPerformanceReport.mjs'

// 往復ごとに揺れる before と、その ratio 倍の after を作る。
const pairs = (count, ratio, { base = 20, gpuRatio = ratio, noise = 0 } = {}) => Array.from({ length: count }, (_, i) => {
  const before = base * (1 + (i % 3) / 10)
  const jitter = 1 + noise * (i % 2 ? 1 : -1)
  return {
    before: { wallMs: before, gpuMs: before / 2 },
    after: { wallMs: before * ratio * jitter, gpuMs: before / 2 * gpuRatio * jitter },
  }
})

test('差・同じ・決められないを区別し、マシン全体の速度変化は往復ごとの比で打ち消す', () => {
  assert.equal(judge(pairs(9, 1.1)).verdict, 'slower')
  assert.equal(judge(pairs(9, 0.9)).verdict, 'faster')
  assert.equal(judge(pairs(9, 1)).verdict, 'same')
  assert.equal(judge(pairs(9, 1.01)).verdict, 'same')
  assert.equal(judge(pairs(9, 1, { noise: 0.2 })).verdict, 'unclear')
  const drifting = pairs(9, 1.1).map((pair, i) => ({
    before: { wallMs: pair.before.wallMs * (i + 1), gpuMs: null }, after: { wallMs: pair.after.wallMs * (i + 1), gpuMs: null },
  }))
  assert.equal(judge(drifting).verdict, 'slower')
  assert.equal(judge(drifting).gpu, null)
  assert.ok(Math.abs(summarize(drifting, 'wallMs').changePercent - 10) < 1e-9)
})

test('割合が大きくても 0.1 ms 未満の差は報告せず、GPU だけの差は拾う', () => {
  assert.equal(judge(pairs(9, 1.1, { base: 0.5 })).verdict, 'same')
  assert.equal(judge(pairs(9, 1, { gpuRatio: 1.3 })).verdict, 'slower')
  assert.equal(judge(pairs(9, 0.8, { gpuRatio: 1.3 })).verdict, 'faster')
})

test('99% 区間は 12 往復以上で外れ値を除き、少ない往復では最小・最大を使う', () => {
  const samples = (ratios) => ratios.map((ratio) => ({ before: { wallMs: 100 }, after: { wallMs: 100 * ratio } }))
  const interval = (ratios) => summarize(samples(ratios), 'wallMs').intervalPercent.map(Math.round)
  assert.deepEqual(interval([1.5, 1.1, 1.2]), [10, 50])
  // 符号検定の 99% 区間は、9 往復では最小・最大、15 往復では外側の 2 個ずつを除く。
  assert.deepEqual(interval([1, 2, 3, 4, 5, 6, 7, 8, 9]), [0, 800])
  assert.deepEqual(interval(Array.from({ length: 15 }, (_, i) => i + 1)), [200, 1200])
})

test('粗い調査は外れ値が 1 つあっても差の兆候を拾い、揺れだけなら拾わない', () => {
  const samples = pairs(8, 1.15)
  samples[3].after = { wallMs: 5, gpuMs: 3 }
  assert.equal(judge(samples).verdict, 'unclear')
  assert.equal(hasSignOfChange(samples), true)
  assert.equal(hasSignOfChange(pairs(8, 1)), false)
  assert.equal(hasSignOfChange(pairs(8, 1, { noise: 0.2 })), false)
})

test('差の兆候があるのに判定できない GPU の条件だけ、描画量を増やして測り直す', () => {
  const row = (samples) => ({ samples, ...judge(samples) })
  // 三往復に二回は遅いが、残りは大きく速い。
  const swaying = pairs(9, 1).map((pair, i) => ({ ...pair, after: { wallMs: pair.after.wallMs * (i % 3 ? 1.2 : 0.7), gpuMs: pair.after.gpuMs * (i % 3 ? 1.2 : 0.7) } }))
  assert.equal(row(swaying).verdict, 'unclear')
  assert.equal(steadierWorkload(row(swaying), 1), 8)
  assert.equal(steadierWorkload(row(swaying), 4), 16)
  assert.equal(steadierWorkload(row(swaying), 16), null)
  assert.equal(steadierWorkload({ ...row(swaying), gpu: null }, 1), null)
  assert.equal(steadierWorkload(row(pairs(9, 1.1)), 1), null)
  assert.equal(steadierWorkload(row(pairs(9, 1)), 1), null)
})

test('変更の影響は、静的・動的 import と Worker を逆にたどって求める', () => {
  const graph = moduleGraph(new Map([
    ['a.mjs', "import { b } from './b.mjs'"],
    ['b.mjs', "const load = () => import('./c.mjs')"],
    ['c.mjs', ''],
    ['d.mjs', "startWorker('./worker.js')"],
    ['worker.js', "import './c.mjs'"],
    ['other.mjs', "import './b2.mjs'"],
  ]))
  assert.deepEqual([...affectedModules([graph], ['c.mjs'])].sort(), ['a.mjs', 'b.mjs', 'c.mjs', 'd.mjs', 'worker.js'])
  assert.deepEqual([...reachableModules([graph], ['a.mjs'])], ['a.mjs', 'b.mjs', 'c.mjs'])
  // 変更前だけにある依存も影響とみなす。
  const before = moduleGraph(new Map([['other.mjs', "import './c.mjs'"]]))
  assert.ok(affectedModules([before, graph], ['c.mjs']).has('other.mjs'))
})

test('コンパイルの比較用に、指定した入口だけへ実行しない分岐を加える', () => {
  const code = `fn main_helper(a: vec2u) -> u32 { return a.x; }
@compute @workgroup_size(8, 8) fn first(@builtin(global_invocation_id) id: vec3u,) { out[id.x] = 1; }
@compute @workgroup_size(1) fn second() { out[0] = 2; }`
  const first = saltShader(code, 'first', 4)
  assert.match(first, /fn first\(@builtin\(global_invocation_id\) id: vec3u, @builtin\(num_workgroups\) benchmark_groups: vec3u\) \{if \(benchmark_groups\.x == 2147483650u\) \{ return; \} out/)
  assert.match(first, /fn second\(\) \{ out/)
  assert.match(saltShader(code, 'second', 4), /fn second\(@builtin\(num_workgroups\) benchmark_groups: vec3u\) \{if/)
  assert.notEqual(saltShader(code, undefined, 4), saltShader(code, undefined, 6))
  assert.equal(saltShader('fn main() {}', 'main', 1), null)
})

test('コンパイル時間は、割合と実時間の両方が大きい差だけを報告の対象にする', () => {
  const change = (before, after) => compileChange([{ before, after }]).notable
  assert.equal(change(367, 1782), true)
  assert.equal(change(1782, 367), true)
  assert.equal(change(400, 460), false)
  assert.equal(change(10, 30), false)
})

test('条件名と型を選び、該当しない指定は誤りにする', () => {
  const names = ['deep-a', 'deep-b', 'julia']
  assert.deepEqual(selectCases(names, ['julia', 'deep-*', 'deep-a']), ['julia', 'deep-a', 'deep-b'])
  assert.throws(() => selectCases(names, ['deep']), /Unknown case: deep/)
  assert.throws(() => selectCases(names, ['constructor']), /Unknown case/)
})

test('報告は判断に必要な条件だけを示し、差がない条件は件数にまとめる', () => {
  const settings = { width: 10, height: 5, maxIter: 100 }
  const row = (name, samples, extra = {}) => ({
    name, settings, samples, stage: 'repeat', routes: { before: 'gpu', after: 'gpu' }, quality: { status: 'match' }, ...judge(samples), ...extra,
  })
  const revision = { kind: 'commit', head: 'a'.repeat(40) }
  const text = formatReport({
    baseline: revision, target: { kind: 'working-tree', head: 'a'.repeat(40) },
    options: { budget: 60 }, changedModules: ['worker.js', 'index.js'], unmeasuredModules: ['index.js'],
    results: [{
      backend: 'native', chrome: 'Chrome/1', adapter: null, elapsedMs: 1000, postponed: ['later'], incomplete: null,
      compile: { shaders: 3, measured: [
        { cases: ['slow-case', 'quiet-case'], beforeMs: 367, afterMs: 1782, changePercent: 386, notable: true },
        { cases: ['later'], beforeMs: 100, afterMs: 101, changePercent: 1, notable: false },
      ] },
      results: [
        row('slow-case', pairs(9, 1.5)), row('quiet-case', pairs(9, 1)), row('scanned-case', pairs(2, 1), { stage: 'scan' }),
        row('noisy-case', pairs(9, 1, { noise: 0.2 }), { stage: 'confirm' }), row('later', pairs(3, 1.4), { stage: 'scan' }),
        row('changed-case', pairs(9, 1), { routes: { before: 'cpu', after: 'gpu' }, quality: { status: 'mismatch', difference: {
          pixels: 2, total: 50, channels: {
            rgba: { pixels: 2, maxDifference: 9, examples: [{ x: 1, y: 2, before: [1, 1, 1, 1], after: [2, 2, 2, 2] }] },
            orbitPeriods: { pixels: 2, maxDifference: 3, examples: [{ x: 1, y: 2, before: [0], after: [3] }] },
          },
        } } }),
        { name: 'broken-case', failures: { after: 'WGSL: broken\nstack' }, alone: { before: { wallMs: 5 } } },
        { name: 'skipped-case', unaffected: true },
      ],
    }],
  }, { saved: 'local/last.json' })
  assert.match(text, /1 slower · 0 faster · 1 output changed · 1 failed · 1 not confirmed · 0 unclear · 2 same · 2 no sign of change · 1 skipped/)
  assert.match(text, /slow-case .*\+50% \[\+50%, \+50%\]/)
  assert.match(text, /changed-case .*2 of 50 pixels \(4%\) \| orbitPeriods 2 px, max difference 3, e\.g\. \(1,2\) 0 → 3$/m)
  assert.match(text, /broken-case .*after: WGSL: broken \| before renders in 5\.00 ms$/m)
  assert.match(text, /NOT CONFIRMED .*\n {2}later .*\(scan only\)/)
  assert.match(text, /Not measured by these cases: index\.js/)
  assert.match(text, /FIRST COMPILATION, uncached \(1 notable of 2 measured, 3 changed shader sets\)\n {2}slow-case .* 1782\.0 ms \+386% \| same shaders in 1 more cases\n/)
  assert.doesNotMatch(text, /quiet-case|scanned-case|noisy-case|skipped-case|stack/)
})
