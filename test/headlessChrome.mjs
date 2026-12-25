// ヘッドレス Chrome の起動と操作。性能比較・実アプリの計測・ブラウザーテストの実行で共有する。
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { constants } from 'node:fs'
import { access, mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { delimiter, isAbsolute, join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

export async function findChrome() {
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

async function findPage(profile, url, signal) {
  const startup = AbortSignal.any([signal, AbortSignal.timeout(15_000)])
  for (;;) {
    startup.throwIfAborted()
    try {
      const [port] = (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')
      const endpoint = 'http://127.0.0.1:' + Number(port)
      const pages = await (await fetch(endpoint + '/json/list', { signal: startup })).json()
      const page = pages.find((entry) => entry.type === 'page' && entry.url === url)
      if (page) return { endpoint, socketUrl: page.webSocketDebuggerUrl }
    } catch {
      // ページが起動するまで少し待つ。
    }
    await delay(100, undefined, { signal: startup })
  }
}

function connect(socket, signal) {
  let serial = 0
  const pending = new Map()
  const messages = []
  const fail = (error) => {
    for (const { reject } of pending.values()) reject(error)
    pending.clear()
  }
  socket.addEventListener('close', () => fail(new Error('Chrome debugger disconnected')))
  signal.addEventListener('abort', () => fail(signal.reason), { once: true })
  socket.addEventListener('message', ({ data }) => {
    const message = JSON.parse(data)
    if (message.method === 'Runtime.exceptionThrown') {
      const { exception, text } = message.params.exceptionDetails
      messages.push(exception?.description ?? text)
    } else if (message.method === 'Runtime.consoleAPICalled' && ['warning', 'error'].includes(message.params.type)) {
      messages.push(message.params.args.map((value) => value.value ?? value.description).join(' '))
    }
    const request = pending.get(message.id)
    if (!request) return
    pending.delete(message.id)
    if (message.error) request.reject(new Error(message.error.message))
    else request.resolve(message.result)
  })
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(signal.reason)
      return
    }
    const id = ++serial
    pending.set(id, { resolve, reject })
    socket.send(JSON.stringify({ id, method, params }))
  })
  // 未処理の例外と警告は、次に取り出すまで順にためる。
  return { send, takeMessages: () => messages.splice(0) }
}

/** 新しい一時プロファイルで url を開き、use(page) の終了後にブラウザーとプロファイルを片付ける。 */
export async function withChrome({ url, signal, flags = [] }, use) {
  const executable = await findChrome()
  const profile = await mkdtemp(join(tmpdir(), 'fractal-chrome-'))
  const browser = spawn(executable, [
    '--headless', '--no-first-run', '--enable-unsafe-webgpu', '--remote-debugging-port=0',
    // GPU のタイムスタンプが 0.1 ms に丸められるのを避ける。
    '--enable-webgpu-developer-features',
    // アプリの計測用スクリプトなどから、外部へ何も送らない。
    '--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1',
    '--user-data-dir=' + profile, ...flags, url,
  ], { stdio: ['ignore', 'ignore', 'pipe'] })
  let stderr = ''
  browser.stderr.setEncoding('utf8').on('data', (chunk) => { stderr = (stderr + chunk).slice(-4000) })
  // close は子プロセスが stderr を閉じるまで来ないことがあるため、本体の終了だけを待つ。
  const exited = once(browser, 'exit').catch(() => {})
  let socket
  try {
    await once(browser, 'spawn', { signal })
    const { endpoint, socketUrl } = await findPage(profile, url, signal)
    const { Browser: version } = await (await fetch(endpoint + '/json/version', { signal })).json()
    socket = new WebSocket(socketUrl)
    await once(socket, 'open', { signal })
    const { send, takeMessages } = connect(socket, signal)
    await send('Runtime.enable')
    const evaluate = async (expression) => {
      const evaluation = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })
      if (evaluation.exceptionDetails) {
        throw new Error(evaluation.exceptionDetails.exception?.description ?? evaluation.exceptionDetails.text)
      }
      return evaluation.result.value
    }
    const waitUntil = async (expression, ms = 15_000) => {
      const startup = AbortSignal.any([signal, AbortSignal.timeout(ms)])
      for (;;) {
        startup.throwIfAborted()
        try {
          if (await evaluate(expression)) return
        } catch (error) {
          if (!/context|navigat/i.test(error.message)) throw error
        }
        await delay(20, undefined, { signal: startup })
      }
    }
    const loaded = (address) =>
      waitUntil('location.href === ' + JSON.stringify(address) + " && document.readyState === 'complete'")
    const navigate = async (address) => {
      const { errorText } = await send('Page.navigate', { url: address })
      if (errorText) throw new Error('Could not open ' + address.slice(0, 200) + ': ' + errorText)
      await loaded(address)
    }
    await loaded(url)
    return await use({ version, send, evaluate, waitUntil, navigate, takeMessages })
  } catch (error) {
    if (!socket && stderr) throw new Error(error.message + '\n' + stderr, { cause: error })
    throw error
  } finally {
    socket?.close()
    if (browser.exitCode === null) {
      browser.kill()
      await Promise.race([exited, delay(2000)])
      if (browser.exitCode === null && browser.signalCode === null) browser.kill('SIGKILL')
    }
    await Promise.race([exited, delay(5000)])
    browser.stderr.destroy()
    await rm(profile, { recursive: true, force: true, maxRetries: 3 })
  }
}
