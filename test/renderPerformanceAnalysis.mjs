// 性能比較の判定と対象選び。Node の集計とブラウザーの計測ループが同じ判定を使う。

// これより小さい差は、有意でも「同じ」とみなす。割合と実時間（ms）の両方を超えた差だけを報告する。
export const MEANINGFUL_CHANGE = 0.03
export const MEANINGFUL_MS = 0.1

export function median(values) {
  const sorted = values.toSorted((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
}

// 中央値の信頼区間（符号検定、99% 以上）。外れ値に強く、分布を仮定しない。7 個以下では最小・最大を返す。
// 一度に多くの条件を判定するため、95% では同じコードでも差があると誤ることが増える。
function medianInterval(values) {
  const sorted = values.toSorted((a, b) => a - b)
  const n = sorted.length
  let rank = 0
  let probability = 2 ** -n
  let tail = probability
  while (2 * tail <= 0.01 && rank + 1 < n / 2) {
    rank++
    probability *= (n - rank + 1) / rank
    tail += probability
  }
  const trim = Math.max(0, rank - 1)
  return [sorted[trim], sorted[n - 1 - trim]]
}

// 同じ往復の before / after の比で比べ、マシン全体が遅くなる影響を打ち消す。
export function summarize(samples, key) {
  const before = samples.map((pair) => pair.before[key])
  const after = samples.map((pair) => pair.after[key])
  if (!samples.length || before.includes(null) || after.includes(null)) return null
  const beforeMs = median(before)
  const afterMs = median(after)
  const ratios = samples.filter((pair) => pair.before[key] > 0).map((pair) => pair.after[key] / pair.before[key])
  if (!ratios.length) return { beforeMs, afterMs, changePercent: null, intervalPercent: null, verdict: 'unclear' }
  const middle = median(ratios)
  const [low, high] = medianInterval(ratios)
  const large = Math.abs(middle - 1) >= MEANINGFUL_CHANGE && Math.abs(afterMs - beforeMs) >= MEANINGFUL_MS
  const tolerance = Math.max(2 * MEANINGFUL_CHANGE, MEANINGFUL_MS / beforeMs)
  const verdict = large && low > 1 ? 'slower'
    : large && high < 1 ? 'faster'
      : !large && low > 1 - tolerance && high < 1 + tolerance ? 'same' : 'unclear'
  const percent = (ratio) => (ratio - 1) * 100
  return { beforeMs, afterMs, changePercent: percent(middle), intervalPercent: [percent(low), percent(high)], verdict }
}

// 完了時間を優先し、完了時間に差が出ていないときは GPU の計算時間の差も拾う。
export function judge(samples) {
  const wall = summarize(samples, 'wallMs')
  const gpu = summarize(samples, 'gpuMs')
  const decisive = (metric) => metric?.verdict === 'slower' || metric?.verdict === 'faster'
  return { wall, gpu, verdict: !decisive(wall) && decisive(gpu) ? gpu.verdict : wall?.verdict ?? 'unclear' }
}

// 往復がこれより少ないと、すべて同じ向きでも 99% 区間に届かず、差があるとは言い切れない。
export const DECISIVE_PAIRS = 8

// 粗い調査では偶然の差を含めて広めに拾い、確認の計測で落とす。全往復の一致を求めると、外れ値 1 つで本物の差を見落とす。
export function hasSignOfChange(samples) {
  return ['wallMs', 'gpuMs'].some((key) => {
    const metric = summarize(samples, key)
    if (metric?.changePercent == null || Math.abs(metric.changePercent) < MEANINGFUL_CHANGE * 100 ||
        Math.abs(metric.afterMs - metric.beforeMs) < MEANINGFUL_MS) return false
    const agreeing = samples.filter((pair) => (pair.after[key] - pair.before[key]) * metric.changePercent > 0).length
    return agreeing >= 0.6 * samples.length
  })
}

export const MAX_WORKLOAD = 16

// 数 ms の描画では GPU のクロックが定まらず、往復を増やしても揺れが消えない。差の兆候があるのに判定できない条件を
// 測り直すときの描画量を返す。測り直す必要がないか、これ以上増やせなければ null。
export function steadierWorkload({ verdict, samples, gpu, failures }, workload) {
  if (failures || verdict !== 'unclear' || !gpu || !hasSignOfChange(samples)) return null
  const heavier = Math.min(MAX_WORKLOAD, 8 * workload)
  return heavier > workload ? heavier : null
}

// 文字列中の ./name.mjs をすべて依存とみなす。動的 import・Worker・wasm も含め、多めに拾う。
export function moduleGraph(sources) {
  const graph = new Map()
  for (const [name, source] of sources) {
    graph.set(name, new Set([...source.matchAll(/\.\/([\w.-]+\.(?:m?js|wasm))\b/g)].map((match) => match[1])))
  }
  return graph
}

// 変更したファイルへ届くモジュール。ここにない入口だけを使う条件は、変更前後で同じコードを実行する。
export function affectedModules(graphs, changed) {
  const affected = new Set(changed)
  let size
  do {
    size = affected.size
    for (const graph of graphs) {
      for (const [name, dependencies] of graph) {
        if (!affected.has(name) && !dependencies.isDisjointFrom(affected)) affected.add(name)
      }
    }
  } while (affected.size > size)
  return affected
}

export function reachableModules(graphs, entries) {
  const reached = new Set(entries)
  for (const name of reached) {
    for (const graph of graphs) for (const dependency of graph.get(name) ?? []) reached.add(dependency)
  }
  return reached
}

export function selectCases(all, patterns) {
  const selected = new Set()
  for (const pattern of patterns) {
    const expression = new RegExp('^' + pattern.replace(/[\\^$.+?()[\]{}|]/g, '\\$&').replaceAll('*', '.*') + '$')
    const matches = all.filter((name) => expression.test(name))
    if (!matches.length) throw new Error('Unknown case: ' + pattern + ' (see --list)')
    for (const name of matches) selected.add(name)
  }
  return [...selected]
}

/**
 * 実行しない分岐を入口に加え、OS のシェーダーキャッシュに当たらないようにする。
 * 条件には実行時まで決まらない値を使い、最適化で消えないようにする。加えられない形なら null を返す。
 */
export function saltShader(code, entryPoint, salt) {
  const attribute = code.search(/@compute\b/)
  const entry = attribute < 0 || /\bnum_workgroups\b/.test(code) ? null
    : new RegExp('\\bfn\\s+' + (entryPoint || '\\w+') + '\\s*\\(').exec(code.slice(attribute))
  if (!entry) return null
  const start = attribute + entry.index + entry[0].length
  let end = start
  for (let depth = 1; end < code.length; end++) {
    if (code[end] === '(') depth++
    else if (code[end] === ')' && --depth === 0) break
  }
  const body = code.indexOf('{', end) + 1
  if (!body) return null
  const parameters = code.slice(start, end).trim().replace(/,$/, '')
  // ワークグループの数は 65,535 までなので、この分岐には入らない。
  return code.slice(0, start) + (parameters && parameters + ', ') + '@builtin(num_workgroups) benchmark_groups: vec3u' + code.slice(end, body) +
    'if (benchmark_groups.x == ' + (0x80000000 + (salt >>> 1)) + 'u) { return; }' + code.slice(body)
}

// コンパイルは一度だけの待ち時間なので、割合と実時間の両方が大きい差だけを報告する。
export function compileChange(samples) {
  const [beforeMs, afterMs] = ['before', 'after'].map((key) => median(samples.map((pair) => pair[key])))
  const changePercent = (median(samples.map(({ before, after }) => after / before)) - 1) * 100
  return { beforeMs, afterMs, changePercent, notable: Math.abs(changePercent) >= 25 && Math.abs(afterMs - beforeMs) >= 30 }
}
