import { copyFile, mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises'
import { cpus, release, tmpdir, totalmem, version } from 'node:os'
import { dirname, join, relative, resolve } from 'node:path'
import { parseArgs } from 'node:util'
import { withChrome } from './headlessChrome.mjs'
import { affectedModules, compileChange, hasSignOfChange, judge, MAX_WORKLOAD, reachableModules, selectCases, steadierWorkload } from './renderPerformanceAnalysis.mjs'
import { bestConditions, compareBest, MIN_AUTO_ROUNDS, withBestLedger } from './renderPerformanceBest.mjs'
import { renderCases } from './renderPerformanceBrowser.mjs'
import { formatHistory, measureHistory } from './renderPerformanceHistory.mjs'
import { formatReport } from './renderPerformanceReport.mjs'
import { formatViews, instrumentApp, measureViews, parsePermalink } from './renderPerformanceView.mjs'
import {
  closureHashes, commitRevision, compareSources, extractRevision, readSources, repo, revisionHistory, serveDirectory,
  snapshotRevision, snapshotWorkingTree, workingTreeState,
} from './renderRevisions.mjs'

const browserModules = ['renderPerformanceBrowser.mjs', 'renderPerformanceAnalysis.mjs']
const backends = ['cpu', 'native', 'swift']

// 粗い調査は 1 条件あたり約 0.1 秒で切り上げ、差の兆候がある条件だけを確認の計測へ回す。
const SCAN_PLAN = { warmup: 1, minRounds: 3, maxRounds: 8, budgetMs: 100 }
const CONFIRM_PLAN = { warmup: 2, minRounds: MIN_AUTO_ROUNDS, maxRounds: 27, untilClear: true, budgetMs: 20_000 }

function parseOptions() {
  const { values } = parseArgs({ options: {
    baseline: { type: 'string' },
    target: { type: 'string' },
    'best-file': { type: 'string' },
    'no-record': { type: 'boolean' },
    'baseline-snapshot': { type: 'string' },
    'save-baseline': { type: 'string' },
    backend: { type: 'string', default: 'native' },
    cases: { type: 'string' },
    'max-iter': { type: 'string' },
    workload: { type: 'string', default: '1' },
    rounds: { type: 'string' },
    warmup: { type: 'string' },
    budget: { type: 'string', default: '60' },
    verbose: { type: 'boolean' },
    timeout: { type: 'string', default: '600' },
    json: { type: 'boolean' },
    list: { type: 'boolean' },
    history: { type: 'string' },
    permalink: { type: 'string', multiple: true },
    viewport: { type: 'string', default: '1174x936' },
    'check-cpu': { type: 'boolean' },
    help: { type: 'boolean' },
  } })
  if (values.help) {
    console.log(`node test/renderPerformanceBenchmark.mjs [options]
node test/renderPerformanceBenchmark.mjs --history REV..REV --cases NAME,NAME
node test/renderPerformanceBenchmark.mjs --permalink URL [--baseline REV | --history REV..REV]
node test/renderPerformanceBenchmark.mjs --save-baseline DIR

Compares HEAD with the working tree. Every case that can reach a changed module is scanned briefly,
then only cases with a possible difference are measured again until the result is clear.
A GPU case that stays unclear is measured once more with 8 times the work per render.
A difference is measured once more on a fresh page before it is reported.
Named cases skip the scan and are always measured in full.

  --baseline REV           pre-change revision (default: HEAD)
  --baseline-snapshot DIR  pre-change files stored by --save-baseline
  --target REV             measure a commit instead of the working tree
  --history REV..REV       measure every commit that changed the renderer and list those that changed the speed,
                           the output or a failure; 'REV' alone ends at the working tree
  --permalink URL          open a shared link in the real app of each revision and compare time and image (repeatable)
  --viewport WxH           window size for --permalink (default: 1174x936)
  --check-cpu              compare sampled pixels of every measured case with a direct CPU calculation
  --backend NAME           native (default), cpu, swift, or all
  --cases NAME,NAME        cases to measure in full; patterns such as 'burning-ship-*' are scanned first
  --budget SECONDS         time to confirm possible differences after the scan (default: 60);
                           comparing the first compilation of changed shaders may take half as long;
                           repeating them on a fresh page may take half as long again;
                           with --permalink, the limit of one render
  --rounds N, --warmup N   fixed number of pairs for every selected case, without a scan
  --workload 1-16          multiplies pixel count or Buddhabrot samples per render (default: 1)
  --max-iter N             overrides the iteration limit of every case
  --timeout SECONDS        limit per backend (default: 600); completed cases are still reported
  --best-file PATH         best scores (default: local/render-performance-best.json)
  --no-record              compare with the best scores without updating them
  --verbose                list every measured case
  --json                   print the full result as JSON
  --list                   list the cases

The full result is always written to local/render-performance-last.json.
Set CHROME_BIN to override Chrome/Chromium discovery.`)
    return null
  }
  if (values.list) {
    console.log(Object.keys(renderCases).join('\n'))
    return null
  }
  if ([values.baseline, values['baseline-snapshot'], values['save-baseline']].filter((value) => value !== undefined).length > 1) {
    throw new Error('Choose one of --baseline, --baseline-snapshot, or --save-baseline')
  }
  if (values['save-baseline'] !== undefined && values.target !== undefined) {
    throw new Error('--save-baseline saves the working tree; do not combine it with --target')
  }
  if (values.backend !== 'all' && !backends.includes(values.backend)) throw new Error('Unknown backend: ' + values.backend)
  const patterns = values.cases?.split(',').map((name) => name.trim())
  const cases = patterns && selectCases(Object.keys(renderCases), patterns)
  const readInteger = (key, min, max) => {
    const value = Number(values[key])
    if (!/^\d+$/.test(values[key]) || !Number.isSafeInteger(value) || value < min || value > max) {
      throw new Error('--' + key + ' must be an integer between ' + min + ' and ' + max)
    }
    return value
  }
  if (values.history !== undefined) {
    if (values.baseline !== undefined || values.target !== undefined || values['baseline-snapshot'] !== undefined) {
      throw new Error('--history selects the revisions; do not combine it with --baseline or --target')
    }
    if (!values.permalink && !cases) throw new Error('--history needs --cases or --permalink')
    if (values.backend === 'all') throw new Error('--history measures one backend')
  }
  if (values['check-cpu'] && (values.history !== undefined || values.permalink)) {
    throw new Error('--check-cpu checks the default comparison; --history already checks changed output')
  }
  if (values.permalink && (cases || values.backend !== 'native')) throw new Error('--permalink uses the settings of the link; omit --cases and --backend')
  const viewport = /^(\d{2,5})x(\d{2,5})$/.exec(values.viewport)?.slice(1).map(Number)
  if (!viewport) throw new Error('--viewport must look like 1174x936')
  return {
    history: values.history,
    permalinks: values.permalink?.map(parsePermalink),
    viewport,
    checkCpu: Boolean(values['check-cpu']),
    baseline: values.baseline ?? 'HEAD',
    target: values.target,
    bestFile: values['best-file'] === undefined ? join(repo, 'local', 'render-performance-best.json') : resolve(values['best-file']),
    recordBest: !values['no-record'],
    baselineSnapshot: values['baseline-snapshot'],
    saveBaseline: values['save-baseline'],
    backends: values.backend === 'all' ? backends : [values.backend],
    cases,
    // 名前を 1 件ずつ指定した条件は、兆候の有無によらず必ず確認まで計測する。
    named: patterns?.filter((pattern) => !pattern.includes('*')) ?? [],
    maxIter: values['max-iter'] === undefined ? undefined : readInteger('max-iter', 1, 0x7fffffff),
    workload: readInteger('workload', 1, MAX_WORKLOAD),
    rounds: values.rounds === undefined ? 'auto' : readInteger('rounds', 1, 1000),
    warmup: values.warmup === undefined ? CONFIRM_PLAN.warmup : readInteger('warmup', 0, 1000),
    budget: readInteger('budget', 0, 3600),
    timeout: readInteger('timeout', 1, 3600),
    verbose: values.verbose,
    json: values.json,
  }
}

// 計測ページの関数を call(name, ...args) で呼べるようにして use へ渡す。
function withBenchmarkPage(origin, config, signal, use) {
  const url = origin + '/'
  const flags = config.backend === 'swift' ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] : []
  return withChrome({ url, signal, flags }, async (page) => {
    const call = (name, ...args) => page.evaluate('import(' + JSON.stringify(url + browserModules[0]) + ').then((page) => page.' +
      name + '(...' + JSON.stringify(args) + '))')
    const opened = await call('openBenchmark', config)
    let pages = 0
    // モジュールと JIT の状態を捨て、新しいページと GPU デバイスで続ける。
    const reload = async () => {
      await call('closeBenchmark')
      await page.navigate(url + '?page=' + ++pages)
      await call('openBenchmark', config)
    }
    const measured = await use({ call, reload })
    if (!signal.aborted) await call('closeBenchmark')
    return { chrome: page.version, ...opened, ...measured }
  })
}

// 初めて使うシェーダーのコンパイルは、暖機後の時間に現れない。コードが増えたシェーダーから順に調べ、差があるものだけを測り直す。
async function compareCompile(call, results, seconds, status) {
  const groups = new Map()
  for (const { name, shaderKey, shaderBytes } of results) {
    if (!shaderKey) continue
    if (!groups.has(shaderKey)) groups.set(shaderKey, { cases: [], bytes: shaderBytes, samples: [] })
    groups.get(shaderKey).cases.push(name)
  }
  const deadline = performance.now() + seconds * 1000
  const growth = ({ bytes: [before, after] }) => after - before
  const ordered = [...groups].sort(([, a], [, b]) => growth(b) - growth(a))
  const measured = []
  for (const [key, group] of ordered) {
    if (performance.now() >= deadline) break
    status('compile ' + group.cases[0])
    const samples = await call('measureCompile', key, 1)
    if (samples && compileChange(samples).notable) samples.push(...await call('measureCompile', key, 2))
    if (samples) measured.push({ ...group, samples, ...compileChange(samples) })
  }
  return { shaders: groups.size, measured }
}

const status = (text) => process.stderr.isTTY && process.stderr.write('\r\x1b[2K' + text)

const summarized = (result) => ({ ...result, ...(result.samples ? judge(result.samples) : {}) })

// 出力の不一致は時間の差がなくても確認し、最後まで計測した結果として報告する。
const suspicious = (result) => !result.unaffected && !result.failures &&
  (hasSignOfChange(result.samples) || result.quality.status === 'mismatch')

async function measureCases({ call, reload }, cases, options, affected, interruption, timeout) {
  const results = new Map()
  const failure = {}
  const started = performance.now()
  const run = async (name, stage, plan) => {
    failure.case = name
    status(stage + ' ' + name)
    const result = summarized({ ...await call('measureCase', name, { ...plan, checkAll: options.checkCpu }), stage, workload: plan.workload })
    // 確認中だけ描画に失敗した場合も、その失敗を残す。前の段階の不一致は、後で一致しても消さない。
    const earlier = results.get(name)
    // 描画量を増やした画像だけがメモリの上限などで描けない場合は、元の計測を残す。
    if (plan.workload && result.failures) return earlier
    if (earlier?.quality?.status === 'mismatch' && result.quality.status === 'match') result.quality = earlier.quality
    if (stage === 'repeat' && !result.failures) {
      result.samples = [...earlier.samples, ...result.samples]
      Object.assign(result, judge(result.samples), { firstPass: earlier.verdict })
    }
    results.set(name, result)
    return result
  }
  let postponed = []
  let compile = null
  // ページを開き直すとシェーダーの記録が消えるため、その前に測る。
  const measureShaders = async () => { compile = await compareCompile(call, [...results.values()], options.budget / 2, status) }
  try {
    if (options.rounds !== 'auto') {
      const plan = { warmup: options.warmup, minRounds: options.rounds, maxRounds: options.rounds, budgetMs: 0 }
      for (const name of cases) await run(name, 'fixed', plan)
      await measureShaders()
    } else {
      const plan = { ...CONFIRM_PLAN, warmup: options.warmup }
      const named = new Set(options.named)
      for (const name of cases) if (!named.has(name)) await run(name, 'scan', { ...SCAN_PLAN, affected })
      for (const name of cases) if (named.has(name)) await run(name, 'confirm', { ...plan, precise: true })
      // 差が大きい条件から確認する。上限に達したら、残りは粗い値であることを示して報告する。
      const change = ({ wall, gpu }) => Math.max(...[wall, gpu].map((metric) =>
        Math.abs(Math.log1p((metric?.changePercent ?? 0) / 100))))
      const queue = [...results.values()].filter((result) => result.stage === 'scan' && suspicious(result))
        .sort((a, b) => change(b) - change(a)).map((result) => result.name)
      const deadline = performance.now() + options.budget * 1000
      while (queue.length && performance.now() < deadline) await run(queue.shift(), 'confirm', plan)
      postponed = queue
      for (const { name, ...result } of [...results.values()]) {
        const workload = result.stage === 'confirm' ? steadierWorkload(result, options.workload) : null
        if (workload && performance.now() < deadline) await run(name, 'confirm', { ...plan, workload })
      }
      // JIT の状態など、1 つのページを通して続く偏りは往復を増やしても消えない。差がある条件は別のページでも確かめる。
      const decided = [...results.values()].filter(({ stage, failures, verdict }) =>
        stage === 'confirm' && !failures && (verdict === 'slower' || verdict === 'faster')).map(({ name }) => name)
      await measureShaders()
      if (decided.length) await reload()
      const repeatDeadline = Math.max(deadline, performance.now()) + options.budget * 500
      for (const name of decided) {
        // 確認で上限に達しても、差が大きい順に半分の時間までは確かめる。
        if (performance.now() >= repeatDeadline && !named.has(name)) break
        await run(name, 'repeat', { ...plan, maxRounds: plan.minRounds, workload: results.get(name).workload })
      }
    }
  } catch (error) {
    // 時間切れでは、終わった条件の結果を捨てずに報告する。
    if (interruption.aborted || !timeout.aborted) throw error
    failure.message = 'Timed out while measuring ' + failure.case + ' (--timeout ' + options.timeout + ')'
  } finally {
    status('')
  }
  return {
    results: cases.flatMap((name) => results.get(name) ?? []), postponed, compile,
    incomplete: failure.message ?? null, elapsedMs: performance.now() - started,
  }
}

async function saveReport(report) {
  const saved = join(repo, 'local', 'render-performance-last.json')
  const json = JSON.stringify(report, null, 2)
  await mkdir(dirname(saved), { recursive: true })
  await writeFile(saved, json + '\n')
  return { json, saved: relative(repo, saved) }
}

// CPU との照合には、計測する版と同じ内容を別の URL のモジュールとして読み込む。
// 同じモジュールを使うと、照合の計算で JIT の状態が変わり、計測中の片方の版だけが遅くなる。
const linkCheckModules = (directory, label) => symlink(label, join(directory, 'check'))

/** 複数のコミット、または共有リンクを実アプリで比べる。版はページから r0、r1…として読み込む。 */
async function compareRevisions(directory, revisions, options, signal) {
  revisions.forEach((revision, i) => { revision.label = 'r' + i })
  for (const revision of revisions) await extractRevision(directory, revision.label, revision)
  const labels = revisions.map(({ label }) => label)
  const started = performance.now()
  const elapsed = () => ({ elapsedMs: performance.now() - started })
  if (options.permalinks) {
    const output = join(repo, 'local', 'render-performance-view')
    // 前回の画像が残っていると、今回の結果と取り違える。
    await rm(output, { recursive: true, force: true })
    const server = await serveDirectory(directory, { transform: instrumentApp, isolated: false })
    try {
      const url = server.origin + '/'
      const report = await withChrome({ url, signal, flags: ['--window-size=' + options.viewport.join(',')] }, async (page) => {
        const [width, height] = options.viewport
        await page.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false })
        const views = await measureViews(page, server.origin, directory, options.permalinks, labels,
          { limitMs: options.budget * 1000, output }, status)
        return { revisions, views, viewport: options.viewport, chrome: page.version, ...elapsed() }
      })
      const { json, saved } = await saveReport(report)
      status('')
      console.log(options.json ? json : formatViews(report, { saved, output: relative(repo, output) }))
    } finally {
      await server.close()
    }
    return
  }
  const closures = {}
  for (const { label } of revisions) closures[label] = closureHashes(await readSources(join(directory, label)))
  await linkCheckModules(directory, labels.at(-1))
  const server = await serveDirectory(directory)
  try {
    const config = { backend: options.backends[0], workload: options.workload, maxIter: options.maxIter }
    const measured = await withBenchmarkPage(server.origin, config, signal, async (page) =>
      ({ results: await measureHistory(page, options.cases, labels, closures, status) }))
    const report = { revisions, options, ...measured, ...elapsed() }
    const { json, saved } = await saveReport(report)
    status('')
    console.log(options.json ? json : formatHistory(report, { saved, verbose: options.verbose }))
  } finally {
    await server.close()
  }
}

async function main() {
  const options = parseOptions()
  if (!options) return
  const workingTree = await workingTreeState()
  if (options.saveBaseline) {
    const destination = resolve(options.saveBaseline)
    await mkdir(destination)
    try {
      await snapshotWorkingTree(destination)
      await writeFile(join(destination, 'benchmark-baseline.json'), JSON.stringify({ version: 1, ...workingTree }) + '\n')
    } catch (error) {
      await rm(destination, { recursive: true, force: true })
      throw error
    }
    console.log('Saved benchmark baseline to ' + destination)
    return
  }
  const directory = await mkdtemp(join(tmpdir(), 'fractal-render-benchmark-'))
  const interruption = new AbortController()
  const abort = () => interruption.abort(new Error('Benchmark interrupted'))
  process.once('SIGINT', abort)
  let server
  try {
    for (const name of browserModules) await copyFile(join(repo, 'test', name), join(directory, name))
    if (options.history) {
      const revisions = await revisionHistory(options.history, workingTree)
      await compareRevisions(directory, revisions, options, AbortSignal.any([interruption.signal, AbortSignal.timeout(options.timeout * 1000)]))
      return
    }
    const baseline = options.baselineSnapshot
      ? await snapshotRevision(options.baselineSnapshot) : await commitRevision(options.baseline)
    const target = options.target !== undefined
      ? await commitRevision(options.target)
      : { kind: workingTree.dirty ? 'working-tree' : 'commit', ...workingTree }
    if (options.permalinks) {
      await compareRevisions(directory, [baseline, target], options, AbortSignal.any([interruption.signal, AbortSignal.timeout(options.timeout * 1000)]))
      return
    }
    await extractRevision(directory, 'before', baseline)
    await extractRevision(directory, 'after', target)
    const { changed, graphs } = await compareSources(directory)
    if (!changed.length && !options.cases) {
      console.log('No rendering module differs between ' + baseline.head.slice(0, 12) + ' and the target. Nothing to compare.' +
        '\nUse --baseline REV for an earlier commit, or --cases to measure identical code.')
      return
    }
    // 同じコード同士の計測は、環境の揺れや絶対時間を調べるために名前か型で指定された場合だけ行う。
    const affected = changed.length ? [...affectedModules(graphs, changed)] : null
    await linkCheckModules(directory, 'after')
    server = await serveDirectory(directory)
    const results = []
    for (const backend of options.backends) {
      // GPU では全条件を調べる。CPU 描画は 1 件に数秒かかるため、基本の条件に絞る。
      const cases = options.cases ??
        Object.keys(renderCases).filter((name) => backend === 'native' ? !renderCases[name].fullOrbit : !renderCases[name].optIn)
      if (process.stderr.isTTY) console.error(backend + ': ' + cases.length + ' cases')
      const timeout = AbortSignal.timeout(options.timeout * 1000)
      const signal = AbortSignal.any([interruption.signal, timeout])
      const config = { backend, workload: options.workload, maxIter: options.maxIter }
      results.push(await withBenchmarkPage(server.origin, config, signal,
        (page) => measureCases(page, cases, options, affected, interruption.signal, timeout)))
    }
    interruption.signal.throwIfAborted()
    const processors = cpus()
    const machine = {
      platform: process.platform, arch: process.arch, cpu: processors[0]?.model,
      logicalCores: processors.length, memoryBytes: totalmem(), osRelease: release(),
      osVersion: version(), node: process.version,
    }
    await withBestLedger(options.bestFile, options.recordBest, ledger => {
      interruption.signal.throwIfAborted()
      let changed = false
      for (const measurement of results) {
        for (const row of measurement.results) {
          if (row.stage === 'scan' || row.failures || row.unaffected) continue
          const conditions = bestConditions(machine, measurement, row, renderCases[row.name], options)
          row.best = compareBest(ledger, conditions, row, { before: baseline, after: target }, { record: options.recordBest })
          changed ||= row.best.changed
        }
      }
      return changed
    }, interruption.signal)
    const entries = results.flatMap(({ results: rows }) => rows.flatMap((row) => row.entries))
    const reached = reachableModules(graphs, entries)
    const report = {
      baseline, target, workingTree, options, machine,
      changedModules: changed, unmeasuredModules: changed.filter((name) => !reached.has(name)), results,
    }
    const { json, saved } = await saveReport(report)
    console.log(options.json ? json : formatReport(report, { saved }))
    if (results.some(({ incomplete }) => incomplete)) process.exitCode = 1
  } finally {
    process.removeListener('SIGINT', abort)
    await server?.close()
    await rm(directory, { recursive: true, force: true, maxRetries: 3 })
  }
}

try {
  await main()
} catch (error) {
  console.error(error.message)
  process.exitCode = 1
}
