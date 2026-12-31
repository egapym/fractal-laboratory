import { DECISIVE_PAIRS, hasSignOfChange } from './renderPerformanceAnalysis.mjs'

// 計測結果のうち、判断に必要な条件だけを短く示す。全条件の値は JSON に残る。

export const number = (value) => value.toFixed(value < 10 ? 2 : 1)
export const signed = (value) => (value >= 0 ? '+' : '') + value.toFixed(Math.abs(value) < 10 ? 1 : 0) + '%'

function formatMetric(label, metric) {
  if (!metric) return ''
  const change = metric.changePercent === null
    ? '' : ' ' + signed(metric.changePercent) + ' [' + metric.intervalPercent.map(signed).join(', ') + ']'
  return label + ' ' + number(metric.beforeMs) + ' → ' + number(metric.afterMs) + ' ms' + change
}

// 前回までの最良値より遅い場合だけ示す。小さな悪化の積み重ねに気付けるようにする。
function formatBest({ best }) {
  const wall = best?.metrics.wallMs
  if (!wall?.previous || !(wall.after.changePercent > 5)) return ''
  return ' | best ' + number(wall.previous.value) + ' ms @' + wall.previous.shortHash
}

const decisive = ({ verdict }) => verdict === 'slower' || verdict === 'faster'

function formatTiming(row, width) {
  const { samples: count } = row.settings
  const { routes } = row
  const route = routes.before === routes.after ? (routes.after === 'cpu' && row.gpu !== undefined ? 'CPU' : '')
    : routes.before.toUpperCase() + ' → ' + routes.after.toUpperCase()
  return '  ' + row.name.padEnd(width) + ' ' + [
    formatMetric('total', row.wall), formatMetric('GPU', row.gpu), route,
    count ? 'samples ' + count : row.settings.width + '×' + row.settings.height + ', ' + row.settings.maxIter + ' iterations',
    row.workload && 'workload ×' + row.workload,
    row.samples.length + ' pairs' + ({ scan: ' (scan only)', confirm: decisive(row) ? ' (not repeated)' : '' }[row.stage] ?? ''),
  ].filter(Boolean).join(' | ') + formatBest(row)
}

const formatValue = (values) => values.map((value) => Number(value.toPrecision(6))).join(',')

/** 変わった画素の数と例。examples は示す例の数。 */
export function describeDifference({ pixels, total, channels }, examples = 3) {
  const parts = [pixels + ' of ' + total + ' pixels (' + Number((100 * pixels / total).toPrecision(2)) + '%)']
  const entries = Object.entries(channels)
  // 色は元の値から決まるため、周期の番号などの違いがあればそちらだけを示す。
  const primary = entries.filter(([channel]) => channel !== 'rgba')
  for (const [channel, detail] of primary.length ? primary : entries) {
    parts.push(channel + ' ' + (detail.onlyIn ? 'only in ' + detail.onlyIn : detail.pixels + ' px, max difference ' +
      Number(detail.maxDifference.toPrecision(3)) + ', e.g. ' + detail.examples.slice(0, examples).map(({ x, y, before, after }) =>
      '(' + x + ',' + y + ') ' + formatValue(before) + ' → ' + formatValue(after)).join('; ')))
  }
  return parts
}

/** 変わった画素のうち、CPU の直接計算と一致した数を版ごとに示す。 */
export function describeCheck({ error, checked, unstable, matches }) {
  if (error) return 'CPU check failed: ' + error.split('\n')[0]
  const skipped = unstable ? unstable + ' pixels change with a 1/1000 pixel shift' : ''
  if (!checked) return 'CPU check impossible: all ' + skipped
  // 大半の画素で答えが定まらない画角では、残った数画素の優劣から正しさを判断しない。
  return (matches.after < matches.before && checked >= unstable ? 'AFTER IS LESS ACCURATE: ' : '') + 'CPU agrees with ' + Object.entries(matches).map(([name, count]) => name + ' ' + count + '/' + checked).join(', ') +
    (skipped && ' (' + skipped + ', not counted)')
}

function formatOutput({ name, quality, settings }, width) {
  const parts = []
  if (settings.beforeIterationFunction !== undefined) parts.push('preset formula changed')
  if (quality.difference) parts.push(...describeDifference(quality.difference))
  if (quality.check) parts.push(describeCheck(quality.check))
  if (!parts.length) parts.push(quality.status === 'unverified' ? 'output could not be compared' : 'fingerprints differ')
  return '  ' + name.padEnd(width) + ' ' + parts.join(' | ')
}

function formatAudit({ name, audit }, width) {
  const examples = audit.mismatches?.map(({ x, y, actual, cpu }) =>
    '(' + x + ',' + y + ') ' + formatValue(actual) + ', CPU ' + formatValue(cpu)).join('; ')
  return '  ' + name.padEnd(width) + ' ' + (audit.error ? describeCheck(audit)
    : audit.checked - audit.matches.after + ' of ' + audit.checked + ' pixels differ | ' + audit.channel + ' ' + examples +
      (audit.unstable ? ' | ' + audit.unstable + ' unstable pixels not counted' : ''))
}

function formatFailure({ name, failures, alone }, width) {
  const messages = Object.entries(failures).map(([variant, message]) => [variant, message.split('\n')[0]])
  const parts = messages.length === 2 && messages[0][1] === messages[1][1]
    ? ['before and after: ' + messages[0][1]] : messages.map((message) => message.join(': '))
  for (const [variant, timing] of Object.entries(alone)) parts.push(variant + ' renders in ' + number(timing.wallMs) + ' ms')
  return '  ' + name.padEnd(width) + ' ' + parts.join(' | ')
}

// 最初の 1 回だけの待ち時間。OS のキャッシュがない状態で、版の間で違うシェーダーだけを比べる。
function formatCompile({ cases, beforeMs, afterMs, changePercent }, width) {
  return '  ' + cases[0].padEnd(width) + ' ' + number(beforeMs) + ' → ' + number(afterMs) + ' ms ' + signed(changePercent) +
    (cases.length > 1 ? ' | same shaders in ' + (cases.length - 1) + ' more cases' : '')
}

function describe(revision) {
  return revision.head.slice(0, 12) + (revision.kind === 'snapshot' ? ' (snapshot)' :
    revision.kind === 'working-tree' ? ' + working tree' : '')
}

function formatMeasurement(measurement, { options }) {
  const { backend, chrome, adapter, results, postponed, compile, incomplete, elapsedMs } = measurement
  const rows = results.filter((row) => !row.unaffected && !row.failures)
  const failures = results.filter((row) => row.failures)
  const changed = rows.filter(({ quality }) => quality.status !== 'match')
  // 別のページでも確かめた条件（往復数を指定した場合はその計測）だけを、差があると言い切る。
  const waiting = new Set(postponed)
  const possible = rows.filter((row) => waiting.has(row.name) ||
    (decisive(row) && (row.stage === 'confirm' || (row.stage === 'fixed' && row.samples.length < DECISIVE_PAIRS))))
  const listed = (verdict) => rows.filter((row) => row.verdict === verdict && !possible.includes(row) && row.stage !== 'scan')
  const same = listed('same')
  const unclear = listed('unclear').filter((row) => hasSignOfChange(row.samples))
  // 揺れが大きくて「同じ」とは言い切れないが、差の兆候もない条件。
  const quiet = rows.filter((row) => !possible.includes(row) && !decisive(row) && !same.includes(row) && !unclear.includes(row))
  const unaffected = results.length - rows.length - failures.length
  const width = Math.max(0, ...results.map(({ name }) => name.length))
  const change = (row) => Math.abs((row.wall.verdict === row.verdict ? row.wall : row.gpu ?? row.wall).changePercent ?? 0)
  const lines = [
    [backend, chrome, adapter && adapter.vendor + ' ' + adapter.architecture, (elapsedMs / 1000).toFixed(0) + ' s'].filter(Boolean).join(' · '),
    [
      listed('slower').length + ' slower', listed('faster').length + ' faster',
      changed.length + ' output changed', failures.length + ' failed',
      ...(possible.length ? [possible.length + ' not confirmed'] : []),
      unclear.length + ' unclear', same.length + ' same',
      ...(quiet.length ? [quiet.length + ' no sign of change'] : []),
      ...(unaffected ? [unaffected + ' skipped (cannot reach the change)'] : []),
    ].join(' · '),
  ]
  const section = (title, items, format) => {
    if (items.length) lines.push('', title, ...items.map((item) => format(item, width)))
  }
  if (incomplete) lines.push('', 'INCOMPLETE: ' + incomplete)
  section('FAILED', failures, formatFailure)
  section('SLOWER', listed('slower').sort((a, b) => change(b) - change(a)), formatTiming)
  section('OUTPUT CHANGED', changed.sort((a, b) => (b.quality.difference?.pixels ?? 0) - (a.quality.difference?.pixels ?? 0)), formatOutput)
  // 境界の画素では丸め誤差だけでも反復回数が変わる。割合が大きい条件から確かめられるようにする。
  const audited = rows.filter(({ audit }) => audit)
  const wrong = audited.filter(({ audit }) => audit.error || audit.matches.after < audit.checked)
  const rate = ({ audit }) => audit.error ? 1 : 1 - audit.matches.after / audit.checked
  section('DIFFERS FROM CPU (' + wrong.length + ' of ' + audited.length + ' checked cases)', wrong.sort((a, b) => rate(b) - rate(a)), formatAudit)
  section('FASTER', listed('faster').sort((a, b) => change(b) - change(a)), formatTiming)
  section('NOT CONFIRMED (possible difference; ' + (postponed.length ? '--budget ' + options.budget + ' ran out' : 'fewer than ' + DECISIVE_PAIRS + ' pairs or not repeated') + ')', possible, formatTiming)
  section('UNCLEAR (timing varies too much)', unclear, formatTiming)
  if (compile?.shaders) {
    const { shaders, measured } = compile
    const shown = options.verbose || options.named?.length ? measured : measured.filter(({ notable }) => notable)
    section('FIRST COMPILATION, uncached (' + measured.filter(({ notable }) => notable).length + ' notable of ' + measured.length + ' measured, ' +
      shaders + ' changed shader sets)', shown.toSorted((a, b) => (b.afterMs - b.beforeMs) - (a.afterMs - a.beforeMs)), formatCompile)
    if (!shown.length) lines.push('', 'First compilation: no notable change in ' + measured.length + ' of ' + shaders + ' changed shader sets')
  }
  if (options.verbose || options.cases) section('SAME', same, formatTiming)
  if (options.verbose || options.named?.length) {
    section('NO SIGN OF CHANGE', quiet.filter(({ name }) => options.verbose || options.named.includes(name)), formatTiming)
  }
  return lines.join('\n')
}

export function formatReport(report, { saved }) {
  const { baseline, target, changedModules, unmeasuredModules, results } = report
  const lines = [describe(baseline) + ' → ' + describe(target) + ' · changed: ' + (changedModules.join(', ') || 'none (identical code)')]
  for (const measurement of results) lines.push('', formatMeasurement(measurement, report))
  lines.push('')
  if (unmeasuredModules.length) lines.push('Not measured by these cases: ' + unmeasuredModules.join(', '))
  lines.push('Change is after/before with a 99% interval; below 3% or 0.1 ms counts as same. Details: ' + saved)
  return lines.join('\n')
}
