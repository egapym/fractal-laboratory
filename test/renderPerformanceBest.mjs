// ハードウェア・画角・計測条件が同じ場合だけ、確定コミットの最良中央値を比較する。
import { createHash, randomUUID } from 'node:crypto'
import { mkdir, open, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'

const VERSION = 1
// ブラウザーの計時・出力照合方法を非互換に変更した場合は別の記録にする。
// 2: 計時の刻みを 0.1 ms から数 µs に細かくし、往復数を自動で決められるようにした。
const PROTOCOL = 2
// 往復数を自動で決めた計測は、この回数以上そろった場合だけ記録する。
export const MIN_AUTO_ROUNDS = 9
const metrics = { wallMs: -1, gpuMs: -1, samplesPerSecond: 1 }

function normalized(value) {
  if (typeof value === 'bigint') return { bigint: String(value) }
  if (typeof value === 'number' && !Number.isFinite(value)) return { number: String(value) }
  if (Array.isArray(value)) return value.map(normalized)
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.keys(value).sort()
      .filter(key => value[key] !== undefined).map(key => [key, normalized(value[key])]))
  }
  return value
}

export function bestConditions(machine, measurement, row, spec, options) {
  return normalized({
    protocol: PROTOCOL,
    machine,
    backend: measurement.backend,
    chrome: measurement.chrome,
    adapter: measurement.adapter,
    timestamps: measurement.timestamps,
    name: row.name,
    spec,
    settings: row.settings,
    workload: row.workload ?? options.workload,
    rounds: options.rounds,
    warmup: options.warmup,
  })
}

export function bestKey(conditions) {
  return createHash('sha256').update(JSON.stringify(normalized(conditions))).digest('hex')
}

function median(values) {
  if (!values.length || values.some(value => !Number.isFinite(value) || value <= 0)) return null
  const ordered = values.toSorted((a, b) => a - b)
  const mid = Math.floor(ordered.length / 2)
  return ordered.length % 2 ? ordered[mid] : (ordered[mid - 1] + ordered[mid]) / 2
}

function valuesFor(row, variant) {
  return {
    wallMs: median(row.samples.map(pair => pair[variant].wallMs)),
    gpuMs: median(row.samples.map(pair => pair[variant].gpuMs)),
    samplesPerSecond: row.settings.samples
      ? median(row.samples.map(pair => 1000 * row.settings.samples / pair[variant].wallMs))
      : null,
  }
}

function eligible(revision) {
  return revision.kind === 'commit' && revision.dirty === false && /^[a-f0-9]{40,64}$/.test(revision.head)
}

function comparison(value, previous) {
  if (value == null || !previous) return { value, difference: null, changePercent: null }
  return { value, difference: value - previous.value, changePercent: (value / previous.value - 1) * 100 }
}

// 比較時点のベストを先に固定し、今回の候補による更新後の値と分けて返す。
export function compareBest(ledger, conditions, row, revisions, { record = true, now = new Date().toISOString() } = {}) {
  const key = bestKey(conditions)
  const previousEntry = ledger.entries[key]
  const fingerprint = row.quality?.fingerprint
  const quality = row.quality?.status
  const enough = conditions.rounds === 'auto'
    ? row.samples.length >= MIN_AUTO_ROUNDS : row.samples.length === conditions.rounds
  const validTimings = enough && row.samples.every(pair =>
    ['before', 'after'].every(variant => Number.isFinite(pair[variant]?.wallMs) && pair[variant].wallMs >= 0 &&
      (pair[variant].gpuMs === null || (Number.isFinite(pair[variant].gpuMs) && pair[variant].gpuMs >= 0))))
  const blocked = !validTimings
    ? 'invalid timing samples'
    : quality !== 'match' || !/^[a-f0-9]{64}$/.test(fingerprint ?? '')
      ? 'output ' + (quality === 'match' ? 'unverified' : quality ?? 'unverified')
      : previousEntry && previousEntry.fingerprint !== fingerprint
        ? 'output differs from recorded best'
        : null
  const before = valuesFor(row, 'before')
  const after = valuesFor(row, 'after')
  const scores = { ...previousEntry?.scores }
  const comparisons = {}
  let changed = false
  for (const [metric, direction] of Object.entries(metrics)) {
    const previous = previousEntry?.scores[metric] ?? null
    if (before[metric] == null && after[metric] == null && !previous) continue
    let winner = previous
    let recorded = null
    if (!blocked && record) {
      for (const variant of ['before', 'after']) {
        const value = (variant === 'before' ? before : after)[metric]
        const revision = revisions[variant]
        if (value != null && eligible(revision) && (!winner || direction * (value - winner.value) > 0)) {
          winner = { value, head: revision.head, shortHash: revision.head.slice(0, 12), recordedAt: now }
          recorded = variant
        }
      }
    }
    if (recorded) {
      changed = true
      scores[metric] = winner
    }
    comparisons[metric] = {
      previous,
      before: comparison(before[metric], blocked ? null : previous),
      after: comparison(after[metric], blocked ? null : previous),
      recorded,
      best: winner,
    }
  }
  if (changed) ledger.entries[key] = { conditions, fingerprint, scores }
  return {
    key, blocked,
    eligible: { before: eligible(revisions.before), after: eligible(revisions.after) },
    metrics: comparisons,
    changed,
  }
}

async function loadLedger(path) {
  let raw
  try {
    raw = await readFile(path, 'utf8')
  } catch (error) {
    if (error.code === 'ENOENT') return { version: VERSION, entries: {} }
    throw error
  }
  const ledger = JSON.parse(raw)
  if (ledger?.version !== VERSION || !ledger.entries || Array.isArray(ledger.entries) || typeof ledger.entries !== 'object') {
    throw new Error('Invalid or unsupported best-score file: ' + path)
  }
  for (const [key, entry] of Object.entries(ledger.entries)) {
    if (!entry || !entry.conditions || key !== bestKey(entry.conditions) ||
        !/^[a-f0-9]{64}$/.test(entry.fingerprint) || !entry.scores ||
        Object.entries(entry.scores).some(([metric, score]) => !Object.hasOwn(metrics, metric) ||
          !Number.isFinite(score?.value) || score.value <= 0 ||
          !/^[a-f0-9]{40,64}$/.test(score.head) || score.shortHash !== score.head.slice(0, 12))) {
      throw new Error('Invalid best-score entry: ' + key)
    }
  }
  return ledger
}

// 計測が全て成功した後だけ呼ぶ。並行実行の上書きと書き込み途中の破損を避ける。
export async function withBestLedger(path, record, compare, signal) {
  signal?.throwIfAborted()
  if (!record) return compare(await loadLedger(path))
  await mkdir(dirname(path), { recursive: true })
  const lockPath = path + '.lock'
  const lock = await open(lockPath, 'wx').catch(error => {
    if (error.code === 'EEXIST') throw new Error('Best-score file is locked: ' + lockPath + ' (remove only after verifying no benchmark is writing it)')
    throw error
  })
  const temporary = path + '.' + randomUUID() + '.tmp'
  try {
    const ledger = await loadLedger(path)
    const changed = compare(ledger)
    signal?.throwIfAborted()
    if (changed) {
      await writeFile(temporary, JSON.stringify(ledger, null, 2) + '\n', { flag: 'wx' })
      signal?.throwIfAborted()
      await rename(temporary, path)
    }
    return changed
  } finally {
    await lock.close()
    await rm(temporary, { force: true })
    await rm(lockPath, { force: true })
  }
}
