// test.html のスイートをヘッドレス Chrome で実行する。編集中の変更が途中で混ざらないよう、固定コピーを配信する。
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { createServer } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { parseArgs } from 'node:util'
import { withChrome } from './headlessChrome.mjs'
import { repo, snapshotWorkingTree } from './renderRevisions.mjs'

const usage = `node test/runBrowserTests.mjs [--timeout SECONDS] [--jobs N] [--verbose] SUITE[:CASE]...
node test/runBrowserTests.mjs --list

Runs the suites of test/test.html in headless Chrome from a fixed copy of the working tree.
CASE is passed as ?case=, for example rebased-deep-zoom:period. Use quotes for names with spaces.
--jobs N runs suites in N browsers at the same time (default: 1; GPU timing suites need 1).`

// 翻訳ページや公開範囲も製品と同じにするため、固定コピーの server.js を空いているポートで動かす。
async function startServer(directory) {
  const probe = createServer().listen(0, '127.0.0.1')
  await once(probe, 'listening')
  const { port } = probe.address()
  probe.close()
  const file = join(directory, 'server.js')
  const source = await readFile(file, 'utf8')
  const changed = source.replace(/^const PORT = \d+$/m, 'const PORT = ' + port)
  if (changed === source) throw new Error('server.js no longer defines PORT; update test/runBrowserTests.mjs')
  await writeFile(file, changed)
  const server = spawn(process.execPath, [file], { cwd: directory, stdio: ['ignore', 'ignore', 'inherit'] })
  const origin = 'http://127.0.0.1:' + port
  for (let i = 0; ; i++) {
    try {
      await fetch(origin + '/test/test.html', { signal: AbortSignal.timeout(2000) })
      return { origin, close: () => server.kill() }
    } catch (error) {
      if (i >= 100 || server.exitCode !== null) {
        server.kill()
        throw new Error('The test server did not start', { cause: error })
      }
      await new Promise((resolve) => setTimeout(resolve, 50))
    }
  }
}

function parseSuite(argument) {
  const [suite, ...rest] = argument.split(':')
  return { suite, testCase: rest.join(':') || null, name: argument }
}

async function runSuite({ suite, testCase, name }, origin, timeout) {
  const query = new URLSearchParams({ suite, ...(testCase ? { case: testCase } : {}) })
  const url = origin + '/test/test.html?' + query
  const started = performance.now()
  // 開始後すぐに終わらないスイートがあるため、結果の文字と状態の両方で完了を判定する。
  const state = `(() => {
    const result = document.getElementById('result')
    const text = result?.textContent ?? ''
    const status = document.documentElement.dataset.result
    return { text, status, done: !result?.hasAttribute('aria-busy') && (!!status || !/^(Running|$)/.test(text)) }
  })()`
  let last = { text: '' }
  let messages = []
  let error = null
  try {
    const signal = AbortSignal.timeout(timeout * 1000)
    await withChrome({ url: origin + '/test/test.html', signal, flags: ['--window-size=1280,900'] }, async (page) => {
      await page.navigate(url)
      do {
        last = await page.evaluate(state)
        if (!last.done) await new Promise((resolve) => setTimeout(resolve, 100))
        signal.throwIfAborted()
      } while (!last.done)
      messages = page.takeMessages()
    })
  } catch (failure) {
    error = failure.name === 'TimeoutError' ? 'timed out after ' + timeout + ' s' : failure.message
  }
  const passed = !error && last.status !== 'failed' && !/^FAIL|\nFAIL|^Unknown suite/.test(last.text) &&
    (last.status === 'passed' || /\bPASS\b/.test(last.text))
  return { name, passed, error, text: last.text, messages: [...new Set(messages)], seconds: (performance.now() - started) / 1000 }
}

function print({ name, passed, error, text, messages, seconds }, verbose) {
  const lines = text.trim().split('\n')
  console.log((passed ? 'PASS ' : 'FAIL ') + name + ' (' + seconds.toFixed(1) + ' s)' +
    (passed && !verbose ? ' ' + lines[0].slice(0, 160) : ''))
  if (error) console.log('  ' + error)
  // 失敗したときは、原因の手掛かりを省かずに示す。
  if (!passed || verbose) {
    for (const line of lines) console.log('  ' + line)
    for (const message of messages.slice(0, 10)) console.log('  console: ' + message.split('\n').slice(0, 4).join('\n    '))
  }
}

async function main() {
  const { values, positionals } = parseArgs({ allowPositionals: true, options: {
    timeout: { type: 'string', default: '300' }, jobs: { type: 'string', default: '1' },
    verbose: { type: 'boolean' }, list: { type: 'boolean' }, help: { type: 'boolean' },
  } })
  const page = await readFile(join(repo, 'test', 'test.html'), 'utf8')
  const suites = [...page.matchAll(/href="\?suite=([\w-]+)" data-module/g)].map((match) => match[1])
  if (values.list) {
    console.log(suites.join('\n'))
    return
  }
  if (values.help || !positionals.length) {
    console.log(usage)
    if (!values.help) process.exitCode = 1
    return
  }
  const requests = positionals.map(parseSuite)
  for (const { suite } of requests) if (!suites.includes(suite)) throw new Error('Unknown suite: ' + suite + ' (see --list)')
  const [timeout, jobs] = [Number(values.timeout), Number(values.jobs)]
  if (!Number.isInteger(timeout) || timeout < 1) throw new Error('--timeout must be a positive integer')
  if (!Number.isInteger(jobs) || jobs < 1 || jobs > 8) throw new Error('--jobs must be between 1 and 8')
  const directory = await mkdtemp(join(tmpdir(), 'fractal-browser-tests-'))
  let server
  try {
    await snapshotWorkingTree(directory, { tests: true })
    server = await startServer(directory)
    let failed = 0
    await Promise.all(Array.from({ length: Math.min(jobs, requests.length) }, async () => {
      while (requests.length) {
        const result = await runSuite(requests.shift(), server.origin, timeout)
        if (!result.passed) failed++
        print(result, values.verbose)
      }
    }))
    if (failed) process.exitCode = 1
  } finally {
    server?.close()
    await rm(directory, { recursive: true, force: true, maxRetries: 3 })
  }
}

try {
  await main()
} catch (error) {
  console.error(error.message)
  process.exitCode = 1
}
