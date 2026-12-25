import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { bestConditions, bestKey, compareBest, withBestLedger } from './renderPerformanceBest.mjs'

const before = { kind: 'commit', head: 'a'.repeat(40), dirty: false }
const after = { kind: 'commit', head: 'b'.repeat(40), dirty: false }
const revisions = { before, after }
const clean = () => ({ version: 1, entries: {} })
const row = (beforeMs = 20, afterMs = 10, quality = { status: 'match', fingerprint: '1'.repeat(64) }) => ({
  name: 'buddhabrot',
  settings: { width: 640, height: 360, maxIter: 1000, samples: 1000, sampleSeed: 12 },
  samples: [0, 1, 2].map(i => ({
    before: { wallMs: beforeMs + i - 1, gpuMs: beforeMs / 2 },
    after: { wallMs: afterMs + i - 1, gpuMs: afterMs / 2 },
  })),
  quality,
})
const machine = { cpu: 'Apple M5', arch: 'arm64', osRelease: '25.0' }
const measurement = { backend: 'native', chrome: 'Chrome/159', adapter: { vendor: 'apple', device: 'metal-3' }, timestamps: true }
const spec = { fixedZoom: 10n ** 350n, fixedScale: 100 }
const options = { rounds: 3, warmup: 1, workload: 1 }
const conditions = (result = row()) => bestConditions(machine, measurement, result, spec, options)

test('測定条件別に時間は最小、Samples/sは最大を保存し、更新前との差を返す', () => {
  const ledger = clean()
  const first = compareBest(ledger, conditions(), row(), revisions)
  assert.equal(first.metrics.wallMs.previous, null)
  assert.equal(first.metrics.wallMs.best.value, 10)
  assert.equal(first.metrics.gpuMs.best.value, 5)
  assert.equal(first.metrics.samplesPerSecond.best.value, 100000)
  assert.equal(first.metrics.wallMs.best.shortHash, after.head.slice(0, 12))

  const worse = compareBest(ledger, conditions(), row(20, 15), revisions)
  assert.equal(worse.changed, false)
  assert.equal(worse.metrics.wallMs.after.difference, 5)
  assert.equal(worse.metrics.wallMs.after.changePercent, 50)
  assert.ok(worse.metrics.samplesPerSecond.after.changePercent < 0)

  const faster = compareBest(ledger, conditions(), row(5, 8), revisions)
  assert.equal(faster.metrics.wallMs.previous.value, 10)
  assert.equal(faster.metrics.wallMs.before.difference, -5)
  assert.equal(faster.metrics.wallMs.best.value, 5)
  assert.equal(faster.metrics.wallMs.best.head, before.head)
  assert.equal(faster.metrics.samplesPerSecond.best.value, 200000)
  assert.equal(faster.metrics.samplesPerSecond.previous.value, 100000)
})

test('dirty tree・スナップショットを確定コミットと混同せず、確定側だけ初回から記録する', () => {
  const ledger = clean()
  const dirty = compareBest(ledger, conditions(), row(), {
    before, after: { ...after, kind: 'working-tree', dirty: true },
  })
  assert.equal(dirty.metrics.wallMs.best.value, 20)
  assert.equal(dirty.metrics.wallMs.best.head, before.head)
  assert.equal(dirty.eligible.after, false)
  const snapshot = compareBest(clean(), conditions(), row(), {
    before: { ...before, kind: 'snapshot' }, after,
  })
  assert.equal(snapshot.eligible.before, false)
  assert.equal(snapshot.metrics.wallMs.best.head, after.head)
})

test('出力不一致・未検証・過去の出力差・不正な計時・読取専用で記録を保持する', () => {
  const ledger = clean()
  compareBest(ledger, conditions(), row(), revisions)
  const saved = JSON.stringify(ledger)
  for (const quality of [{ status: 'mismatch' }, { status: 'unverified' }, { status: 'match', fingerprint: '2'.repeat(64) }]) {
    const invalid = compareBest(ledger, conditions(), row(3, 2, quality), revisions)
    assert.ok(invalid.blocked)
    assert.equal(invalid.changed, false)
    assert.equal(invalid.metrics.wallMs.after.difference, null)
  }
  const failed = row(3, 2)
  failed.samples.pop()
  assert.equal(compareBest(ledger, conditions(), failed, revisions).blocked, 'invalid timing samples')
  assert.equal(compareBest(ledger, conditions(), row(3, 2), revisions, { record: false }).changed, false)
  // 往復数を自動で決めた計測は、少ない往復で記録を更新しない。
  const automatic = bestConditions(machine, measurement, row(), spec, { ...options, rounds: 'auto' })
  assert.equal(compareBest(ledger, automatic, row(), revisions).blocked, 'invalid timing samples')
  assert.equal(JSON.stringify(ledger), saved)
})

test('機種・バックエンド・ブラウザー・精度・画角・試行条件・式を独立したベストとして扱う', () => {
  const original = bestKey(conditions())
  for (const changed of [
    bestConditions({ ...machine, cpu: 'Apple M4' }, measurement, row(), spec, options),
    bestConditions(machine, { ...measurement, backend: 'cpu' }, row(), spec, options),
    bestConditions(machine, { ...measurement, chrome: 'Chrome/160' }, row(), spec, options),
    bestConditions(machine, measurement, row(), { ...spec, fixedZoom: spec.fixedZoom + 1n }, options),
    bestConditions(machine, measurement, row(), { ...spec, expression: '3*z+c' }, options),
    bestConditions(machine, measurement, row(), spec, { ...options, warmup: 2 }),
    bestConditions(machine, measurement, row(), spec, { ...options, workload: 2 }),
    bestConditions(machine, measurement, {
      ...row(), settings: { ...row().settings, maxIter: 2000 },
    }, spec, options),
  ]) assert.notEqual(bestKey(changed), original)
  assert.equal(bestKey({ ...conditions(), spec: { fixedScale: 100, fixedZoom: { bigint: String(spec.fixedZoom) } } }), original)
})

test('ベストファイルの永続化、より遅い測定・読取専用・破損時の保護', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'fractal-best-test-'))
  const path = join(directory, 'best.json')
  try {
    await withBestLedger(path, true, ledger => compareBest(ledger, conditions(), row(), revisions).changed)
    const saved = await readFile(path, 'utf8')
    await withBestLedger(path, true, ledger => compareBest(ledger, conditions(), row(30, 20), revisions).changed)
    await withBestLedger(path, false, ledger => compareBest(ledger, conditions(), row(3, 2), revisions, { record: false }).changed)
    assert.equal(await readFile(path, 'utf8'), saved)
    const interruption = new AbortController()
    await assert.rejects(withBestLedger(path, true, ledger => {
      const changed = compareBest(ledger, conditions(), row(3, 2), revisions).changed
      interruption.abort(new Error('interrupted'))
      return changed
    }, interruption.signal), /interrupted/)
    assert.equal(await readFile(path, 'utf8'), saved)
    await writeFile(path + '.lock', 'locked')
    await assert.rejects(withBestLedger(path, true, () => true), /locked/)
    assert.equal(await readFile(path, 'utf8'), saved)
    await rm(path + '.lock')
    await writeFile(path, '{"version":0}')
    await assert.rejects(withBestLedger(path, true, () => true), /Invalid/)
    assert.equal(await readFile(path, 'utf8'), '{"version":0}')
  } finally {
    await rm(directory, { recursive: true, force: true })
  }
})
