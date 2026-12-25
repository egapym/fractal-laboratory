// 1 条件を多数のコミットで計測し、速度・出力・失敗が変わったコミットだけを取り出す。
import { judge } from './renderPerformanceAnalysis.mjs'
import { describeCheck, describeDifference, number, signed } from './renderPerformanceReport.mjs'

const PASSES = 2
const PLAN = { warmup: 1, rounds: 5 }

const paired = (from, to) => from.samples.map((before, i) => ({ before, after: to.samples[i] }))

/** 前の変化点と比べ、差がある版を新しい変化点にする。小さな差の積み重ねも、変化点からの差として拾う。 */
export function findChanges(revisions) {
  const changes = []
  let anchor
  for (const revision of revisions) {
    const reasons = []
    let timing = null
    if (revision.failure !== anchor?.failure && (revision.failure || anchor)) reasons.push(revision.failure ? 'fails' : 'renders again')
    if (anchor && !revision.failure && !anchor.failure) {
      timing = judge(paired(anchor, revision))
      if (timing.verdict === 'slower' || timing.verdict === 'faster') reasons.push(timing.verdict)
    }
    if (revision.outputChanged) reasons.push('output changed')
    if (anchor && !reasons.length) continue
    changes.push({ revision, reasons, timing })
    // 出力だけが変わった版では、時間の基準を元のまま保つ。
    if (!anchor || reasons.some((reason) => reason !== 'output changed')) anchor = revision
  }
  return changes
}

export async function measureHistory({ call, reload }, cases, labels, closures, progress) {
  const merged = new Map()
  for (let pass = 0; pass < PASSES; pass++) {
    // JIT の状態など、1 つのページを通して続く偏りを避けるため、別のページでも測って合わせる。
    if (pass) await reload()
    for (const name of cases) {
      progress('pass ' + (pass + 1) + '/' + PASSES + ' ' + name)
      const result = await call('measureCase', name, { ...PLAN, revisions: labels, closures })
      const earlier = merged.get(name)
      if (!earlier || result.failures) {
        merged.set(name, result)
        continue
      }
      for (const [i, revision] of (earlier.revisions ?? []).entries()) {
        const repeated = result.revisions[i]
        revision.samples.push(...repeated.samples)
        revision.failure ??= repeated.failure
      }
    }
  }
  return cases.map((name) => {
    const result = merged.get(name)
    return result.revisions ? { ...result, changes: findChanges(result.revisions) } : result
  })
}

export function formatHistory({ revisions, results, elapsedMs, chrome, adapter, backend }, { saved, verbose }) {
  const byLabel = new Map(revisions.map((revision) => [revision.label, revision]))
  const name = ({ kind, head }) => kind === 'working-tree' ? 'worktree' : head.slice(0, 8)
  const lines = [
    revisions.length + ' revisions: ' + name(revisions[0]) + ' → ' + name(revisions.at(-1)),
    [backend, chrome, adapter && adapter.vendor + ' ' + adapter.architecture, (elapsedMs / 1000).toFixed(0) + ' s'].filter(Boolean).join(' · '),
  ]
  const unchanged = []
  for (const result of results) {
    if (result.failures) {
      lines.push('', result.name, '  could not be measured: ' + Object.values(result.failures)[0])
      continue
    }
    const { settings, changes } = result
    const wall = ({ samples }) => samples.length ? number(judge(samples.map((sample) => ({ before: sample, after: sample }))).wall.beforeMs) + ' ms' : '—'
    const summary = result.name + ' (' + settings.width + '×' + settings.height + ', ' + settings.maxIter + ' iterations; ' +
      result.revisions.length + ' of ' + revisions.length + ' revisions run different code)'
    if (changes.length === 1 && !verbose) {
      unchanged.push(result.name + ' ' + (changes[0].revision.failure ? 'fails: ' + changes[0].revision.failure : wall(changes[0].revision)))
      continue
    }
    lines.push('', summary)
    const shown = verbose
      ? result.revisions.map((revision) => changes.find((change) => change.revision === revision) ?? { revision, reasons: [] })
      : changes
    for (const [i, { revision, reasons, timing }] of shown.entries()) {
      const source = byLabel.get(revision.label)
      const parts = [revision.failure ? 'FAILS: ' + revision.failure.split('\n')[0] : wall(revision)]
      const metric = timing && (timing.wall.verdict === timing.verdict ? timing.wall : timing.gpu)
      if (reasons.some((reason) => reason === 'slower' || reason === 'faster')) {
        parts.push((metric === timing.wall ? '' : 'GPU ') + timing.verdict.toUpperCase() + ' ' + signed(metric.changePercent) +
          ' [' + metric.intervalPercent.map(signed).join(', ') + ']')
      }
      if (reasons.includes('renders again')) parts.push('RENDERS AGAIN')
      if (revision.outputChanged) {
        parts.push('OUTPUT ' + (revision.difference ? describeDifference(revision.difference, 1).join(', ') : 'changed'))
        if (revision.check) parts.push(describeCheck(revision.check))
      }
      lines.push('  ' + name(source).padEnd(8) + '  ' + parts.join(' | ') + (i ? '  — ' + source.subject : ''))
    }
  }
  if (unchanged.length) lines.push('', 'NO CHANGE: ' + unchanged.join(', '))
  lines.push('', 'Each time is compared with the last listed change (99% interval). Revisions between listed ones made no clear difference. Details: ' + saved)
  return lines.join('\n')
}
