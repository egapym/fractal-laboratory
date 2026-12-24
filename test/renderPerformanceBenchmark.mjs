import { execFile, spawn } from 'node:child_process'
import { constants } from 'node:fs'
import { access, copyFile, cp, lstat, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { once } from 'node:events'
import { createServer } from 'node:http'
import { cpus, release, tmpdir, totalmem, version } from 'node:os'
import { delimiter, dirname, isAbsolute, join, relative, resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'
import { parseArgs, promisify } from 'node:util'
import { renderCases } from './renderPerformanceBrowser.mjs'
import { bestConditions, compareBest, withBestLedger } from './renderPerformanceBest.mjs'

const exec = promisify(execFile)
const repo = fileURLToPath(new URL('../', import.meta.url))
const browserModule = fileURLToPath(new URL('./renderPerformanceBrowser.mjs', import.meta.url))
const git = async (...args) => (await exec('git', args, { cwd: repo })).stdout
const backends = ['cpu', 'native', 'swift']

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
    rounds: { type: 'string', default: '7' },
    warmup: { type: 'string', default: '2' },
    timeout: { type: 'string', default: '600' },
    json: { type: 'boolean' },
    list: { type: 'boolean' },
    help: { type: 'boolean' },
  } })
  if (values.help) {
    console.log(
      'node test/renderPerformanceBenchmark.mjs [--baseline REV | --baseline-snapshot DIR] [--target REV] [--backend cpu|native|swift|all]\n' +
      '  [--cases NAME,NAME] [--workload N] [--max-iter N] [--rounds N] [--warmup N] [--timeout SECONDS] [--best-file PATH] [--no-record] [--json] [--list]\n' +
      'node test/renderPerformanceBenchmark.mjs --save-baseline DIR\n' +
      'Defaults: HEAD → working tree, native, non-opt-in cases, 7 measured pairs, 2 warmup pairs, 600 seconds per backend.\n' +
      '--target REV: compare an archived commit instead of the working tree (HEAD for the pre-change version).\n' +
      '--best-file PATH: defaults to local/render-performance-best.json (ignored by Git). --no-record only reads it.\n' +
      '--workload 1–16 (default 1): multiplies pixel count or Buddhabrot samples per render.\n' +
      'Set CHROME_BIN to override Chrome/Chromium discovery.',
    )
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
  const cases = values.cases
    ? [...new Set(values.cases.split(',').map((name) => name.trim()))]
    : Object.keys(renderCases).filter((name) => !renderCases[name].optIn)
  for (const name of cases) {
    if (!Object.hasOwn(renderCases, name)) throw new Error('Unknown case: ' + name + ' (see --list)')
  }
  const readInteger = (key, min, max) => {
    const value = Number(values[key])
    if (!/^\d+$/.test(values[key]) || !Number.isSafeInteger(value) || value < min || value > max) {
      throw new Error('--' + key + ' must be an integer between ' + min + ' and ' + max)
    }
    return value
  }
  return {
    baseline: values.baseline ?? 'HEAD',
    target: values.target,
    bestFile: values['best-file'] === undefined ? join(repo, 'local', 'render-performance-best.json') : resolve(values['best-file']),
    recordBest: !values['no-record'],
    baselineSnapshot: values['baseline-snapshot'],
    saveBaseline: values['save-baseline'],
    backends: values.backend === 'all' ? backends : [values.backend],
    cases,
    maxIter: values['max-iter'] === undefined ? undefined : readInteger('max-iter', 1, 0x7fffffff),
    workload: readInteger('workload', 1, 16),
    rounds: readInteger('rounds', 1, 1000),
    warmup: readInteger('warmup', 0, 1000),
    timeout: readInteger('timeout', 1, 3600),
    json: values.json,
  }
}

async function findChrome() {
  if (process.env.CHROME_BIN) return process.env.CHROME_BIN
  const filenames = process.platform === 'darwin'
    ? ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/Applications/Chromium.app/Contents/MacOS/Chromium']
    : ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser']
  const candidates = filenames.flatMap((name) => isAbsolute(name)
    ? [name]
    : (process.env.PATH ?? '').split(delimiter).filter(Boolean).map((dir) => join(dir, name)))
  for (const path of candidates) {
    try {
      await access(path, constants.X_OK)
      return path
    } catch {
      // 次の実行ファイルを探す。
    }
  }
  throw new Error('Chrome/Chromium was not found. Set CHROME_BIN to its executable path.')
}

async function snapshotWorkingTree(destination) {
  const paths = await git('ls-files', '--cached', '--others', '--exclude-standard', '-z', '--', '*.js', '*.mjs', '*.wasm')
  for (const name of new Set(paths.split('\0'))) {
    if (!name || name.startsWith('test/')) continue
    const source = join(repo, name)
    const info = await lstat(source).catch((error) => {
      if (error.code !== 'ENOENT') throw error
    })
    if (!info?.isFile()) continue
    const target = join(destination, name)
    await mkdir(dirname(target), { recursive: true })
    await copyFile(source, target)
  }
}

async function commitRevision(revision) {
  const head = (await git('rev-parse', '--verify', '--end-of-options', revision + '^{commit}')).trim()
  return { kind: 'commit', head, dirty: false }
}

async function archiveRevision(directory, label, revision) {
  const destination = join(directory, label)
  const archive = join(directory, label + '.tar')
  await mkdir(destination)
  // Git の作業ツリーやインデックスを変更せず、確定版を別ディレクトリに展開する。
  await git('archive', '--format=tar', '--output=' + archive, revision.head)
  await exec('tar', ['-xf', archive, '-C', destination])
}

async function snapshot(directory, options, workingTree) {
  const before = join(directory, 'before')
  const after = join(directory, 'after')
  let baseline
  if (options.baselineSnapshot) {
    const source = resolve(options.baselineSnapshot)
    const metadata = JSON.parse(await readFile(join(source, 'benchmark-baseline.json'), 'utf8'))
    if (metadata.version !== 1 || typeof metadata.head !== 'string') throw new Error('Invalid benchmark baseline snapshot')
    baseline = { kind: 'snapshot', head: metadata.head, dirty: metadata.dirty }
    await cp(source, before, { recursive: true })
  } else {
    baseline = await commitRevision(options.baseline)
    await archiveRevision(directory, 'before', baseline)
  }
  const target = options.target !== undefined
    ? await commitRevision(options.target)
    : { kind: workingTree.dirty ? 'working-tree' : 'commit', ...workingTree }
  if (target.kind === 'commit') await archiveRevision(directory, 'after', target)
  else await snapshotWorkingTree(after)
  await copyFile(browserModule, join(directory, 'benchmark.mjs'))
  return { baseline, target }
}

async function serve(directory) {
  const server = createServer(async (request, response) => {
    try {
      const path = decodeURIComponent(new URL(request.url, 'http://localhost').pathname)
      if (path === '/') {
        response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' })
        response.end('<!doctype html><meta charset="utf-8"><title>Fractal Lab renderer benchmark</title>')
        return
      }
      if (path !== '/benchmark.mjs' && !/^\/(?:before|after)\/.+\.(?:m?js|wasm)$/.test(path)) {
        response.writeHead(404).end()
        return
      }
      const file = resolve(directory, '.' + path)
      const subpath = relative(directory, file)
      if (subpath.startsWith('..') || isAbsolute(subpath) || !(await lstat(file)).isFile()) {
        response.writeHead(404).end()
        return
      }
      const data = await readFile(file)
      response.writeHead(200, {
        'Content-Type': path.endsWith('.wasm') ? 'application/wasm' : 'text/javascript; charset=utf-8',
      })
      response.end(data)
    } catch {
      response.writeHead(404).end()
    }
  })
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  return server
}

async function waitForPage(profile, origin, signal) {
  const startup = AbortSignal.any([signal, AbortSignal.timeout(15_000)])
  for (;;) {
    startup.throwIfAborted()
    try {
      const [port] = (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')
      const endpoint = 'http://127.0.0.1:' + Number(port)
      const pages = await (await fetch(endpoint + '/json/list', { signal: startup })).json()
      const page = pages.find(({ type, url }) => type === 'page' && url === origin + '/')
      if (page) return { endpoint, socketUrl: page.webSocketDebuggerUrl }
    } catch {
      // ページが起動するまで少し待つ。
    }
    await delay(100, undefined, { signal: startup })
  }
}

function command(socket, method, params, signal) {
  return new Promise((resolveCommand, reject) => {
    // 呼び出しは直列に行うため、応答 ID を共有できる。
    const onMessage = ({ data }) => {
      const message = JSON.parse(data)
      if (message.method === 'Runtime.consoleAPICalled' && message.params.args[0]?.value === 'benchmark-case') {
        console.error('  ' + message.params.args[1].value)
      }
      if (message.id !== 1) return
      if (message.error) settle(reject, new Error(message.error.message))
      else settle(resolveCommand, message.result)
    }
    const onAbort = () => settle(reject, signal.reason)
    const onClose = () => settle(reject, new Error('Chrome debugger disconnected'))
    function settle(callback, value) {
      socket.removeEventListener('message', onMessage)
      socket.removeEventListener('close', onClose)
      signal.removeEventListener('abort', onAbort)
      callback(value)
    }
    if (signal.aborted) {
      reject(signal.reason)
      return
    }
    socket.addEventListener('message', onMessage)
    socket.addEventListener('close', onClose)
    signal.addEventListener('abort', onAbort, { once: true })
    socket.send(JSON.stringify({ id: 1, method, params }))
  })
}

async function waitForDocument(socket, origin, signal) {
  const startup = AbortSignal.any([signal, AbortSignal.timeout(15_000)])
  const expression = 'location.origin === ' + JSON.stringify(origin) + " && document.readyState === 'complete'"
  for (;;) {
    startup.throwIfAborted()
    try {
      const evaluation = await command(socket, 'Runtime.evaluate', { expression, returnByValue: true }, startup)
      if (evaluation.result?.value) return
    } catch (error) {
      if (!/context|navigation/i.test(error.message)) throw error
    }
    await delay(50, undefined, { signal: startup })
  }
}

async function runChrome(executable, directory, origin, config, parentSignal) {
  const signal = AbortSignal.any([parentSignal, AbortSignal.timeout(config.timeout * 1000)])
  const profile = join(directory, 'chrome-' + config.backend)
  const flags = config.backend === 'swift' ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] : []
  const browser = spawn(executable, [
    '--headless', '--no-first-run', '--enable-unsafe-webgpu', '--remote-debugging-port=0',
    '--user-data-dir=' + profile, ...flags, origin + '/',
  ], { stdio: ['ignore', 'ignore', 'pipe'] })
  let stderr = ''
  browser.stderr.setEncoding('utf8').on('data', (chunk) => { stderr = (stderr + chunk).slice(-4000) })
  const closed = once(browser, 'close').catch(() => {})
  let socket
  try {
    await once(browser, 'spawn', { signal })
    const { endpoint, socketUrl } = await waitForPage(profile, origin, signal)
    const { Browser: chrome } = await (await fetch(endpoint + '/json/version', { signal })).json()
    socket = new WebSocket(socketUrl)
    await once(socket, 'open', { signal })
    await command(socket, 'Runtime.enable', {}, signal)
    await waitForDocument(socket, origin, signal)
    const evaluation = await command(socket, 'Runtime.evaluate', {
      expression: 'import(' + JSON.stringify(origin + '/benchmark.mjs') +
        ').then(({ runBenchmark }) => runBenchmark(' + JSON.stringify(config) + '))',
      awaitPromise: true,
      returnByValue: true,
    }, signal)
    if (evaluation.exceptionDetails) {
      throw new Error(evaluation.exceptionDetails.exception?.description ?? evaluation.exceptionDetails.text)
    }
    return { chrome, ...evaluation.result.value }
  } catch (error) {
    if (!socket && stderr) throw new Error(error.message + '\n' + stderr, { cause: error })
    throw error
  } finally {
    socket?.close()
    if (browser.exitCode === null) {
      browser.kill()
      await Promise.race([closed, delay(2000, undefined, { ref: false })])
      if (browser.exitCode === null && browser.signalCode === null) browser.kill('SIGKILL')
    }
    await closed
  }
}

function median(values) {
  const sorted = values.toSorted((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
}

function summarize(samples, key) {
  const before = samples.map((sample) => sample.before[key])
  const after = samples.map((sample) => sample.after[key])
  if (before.includes(null) || after.includes(null)) return null
  const ratios = samples.filter((sample) => sample.before[key] > 0)
    .map((sample) => sample.after[key] / sample.before[key])
  return { beforeMs: median(before), afterMs: median(after), changePercent: ratios.length ? (median(ratios) - 1) * 100 : null }
}

async function main() {
  const options = parseOptions()
  if (!options) return
  const head = (await git('rev-parse', 'HEAD')).trim()
  const dirty = Boolean((await git('status', '--porcelain')).trim())
  const workingTree = { head, dirty }
  if (options.saveBaseline) {
    const destination = resolve(options.saveBaseline)
    await mkdir(destination)
    try {
      await snapshotWorkingTree(destination)
      await writeFile(join(destination, 'benchmark-baseline.json'), JSON.stringify({ version: 1, head, dirty }) + '\n')
    } catch (error) {
      await rm(destination, { recursive: true, force: true })
      throw error
    }
    console.log('Saved benchmark baseline to ' + destination)
    return
  }
  const executable = await findChrome()
  const directory = await mkdtemp(join(tmpdir(), 'fractal-render-benchmark-'))
  const interruption = new AbortController()
  const abort = () => interruption.abort(new Error('Benchmark interrupted'))
  process.once('SIGINT', abort)
  let server
  try {
    const { baseline, target } = await snapshot(directory, options, workingTree)
    server = await serve(directory)
    const origin = 'http://127.0.0.1:' + server.address().port
    const results = []
    for (const backend of options.backends) {
      console.error(backend + ': ' + options.rounds + ' measured pairs, ' + options.warmup + ' warmup pairs')
      const measured = await runChrome(executable, directory, origin, {
        backend, cases: options.cases, workload: options.workload, maxIter: options.maxIter,
        rounds: options.rounds, warmup: options.warmup, timeout: options.timeout,
      }, interruption.signal)
      for (const result of measured.results) {
        result.wall = summarize(result.samples, 'wallMs')
        result.gpu = summarize(result.samples, 'gpuMs')
      }
      results.push(measured)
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
          const conditions = bestConditions(machine, measurement, row, renderCases[row.name], options)
          row.best = compareBest(ledger, conditions, row, { before: baseline, after: target }, { record: options.recordBest })
          changed ||= row.best.changed
        }
      }
      return changed
    }, interruption.signal)
    if (options.json) {
      console.log(JSON.stringify({ baseline, target, workingTree, options, machine, results }, null, 2))
    } else {
      const format = (measurement) => measurement
        ? measurement.beforeMs.toFixed(2) + ' → ' + measurement.afterMs.toFixed(2) + ' ms' +
          (measurement.changePercent === null ? '' : ' (' + measurement.changePercent.toFixed(1) + '%)')
        : '—'
      const short = revision => revision.head.slice(0, 12) +
        (revision.kind === 'snapshot' ? ' (snapshot)' : revision.kind === 'working-tree' ? ' (working tree)' : '') +
        (revision.dirty ? ' (modified)' : '')
      const formatScore = (entry, unit) => entry ? entry.value.toFixed(2) + unit + ' @' + entry.shortHash : '—'
      const formatDifference = (value, unit) => {
        const signed = number => (number >= 0 ? '+' : '') + number.toFixed(2)
        return value.changePercent == null ? '—' : signed(value.difference) + unit + ' (' + signed(value.changePercent) + '%)'
      }
      const metricUnits = { wallMs: ' ms', gpuMs: ' ms', samplesPerSecond: '/s' }
      const metricNames = { wallMs: 'completion', gpuMs: 'compute', samplesPerSecond: 'Samples/s' }
      const throughput = metric => metric?.before.value != null && metric.after.value != null
        ? metric.before.value.toFixed(2) + ' → ' + metric.after.value.toFixed(2) : '—'
      console.log('Baseline ' + short(baseline) + ' → target ' + short(target))
      console.log('Workload ' + options.workload + '×')
      console.log('Best scores: ' + options.bestFile + (options.recordBest ? '' : ' (read-only)'))
      console.log('Δ vs previous best (negative ms / positive Samples/s is better); modified trees and snapshots are not recorded.')
      for (const { backend, chrome, adapter, results: rows } of results) {
        console.log(backend + ' · ' + chrome + (adapter ? ' · ' + adapter.vendor + ' ' + adapter.architecture : ''))
        console.table(rows.map(({ name, settings, wall, gpu, quality, best }) => ({
          case: name,
          maxIter: settings.maxIter,
          resolution: `${settings.width}×${settings.height}`,
          ...(settings.samples ? { samples: settings.samples } : {}),
          completion: format(wall),
          compute: format(gpu),
          ...(settings.samples ? { 'Samples/s': throughput(best.metrics.samplesPerSecond) } : {}),
          quality: best.blocked ?? quality.status,
        })))
        console.table(rows.flatMap(({ name, best }) => Object.entries(best.metrics).map(([metric, score]) => ({
          case: name,
          metric: metricNames[metric],
          'previous best': formatScore(score.previous, metricUnits[metric]),
          'Δ baseline': formatDifference(score.before, metricUnits[metric]),
          'Δ target': formatDifference(score.after, metricUnits[metric]),
          'new best': score.recorded ? formatScore(score.best, metricUnits[metric]) + ' [' + score.recorded + ']' : '—',
        }))))
      }
    }
  } finally {
    process.removeListener('SIGINT', abort)
    if (server) {
      server.closeAllConnections()
      await new Promise((done) => server.close(done))
    }
    await rm(directory, { recursive: true, force: true, maxRetries: 3 })
  }
}

try {
  await main()
} catch (error) {
  console.error(error.message)
  process.exitCode = 1
}
