// 共有リンクを各版の実アプリで開き、描画の時間・完了・画像を比べる。
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { decodePermalinkSettings, decodeSettings, readLinkParams, writeLinkParams } from '../settingsState.mjs'
import { DECISIVE_PAIRS, judge } from './renderPerformanceAnalysis.mjs'
import { describeDifference, number, signed } from './renderPerformanceReport.mjs'

const PASSES = 3
const REDRAWS = 3

// 計測用スクリプトを外し、ページの外から描画の状態を読めるようにする。古い版にない変数は無視する。
export function instrumentApp(path, body) {
  if (/^\/r\d+\/index\.html$/.test(path)) {
    return body.toString().replace(/<script type="module" src="\.\/site-analytics\.mjs"><\/script>/, '')
  }
  if (/^\/r\d+\/index\.js$/.test(path)) {
    return body.toString() + `
;globalThis.__benchmark = {
  fractal,
  isBuddhabrotPending: () => typeof buddhaRenderPending !== 'undefined' && Boolean(buddhaRenderPending),
};`
  }
}

/** リンクの設定を取り出す。URL 全体でも params の値だけでもよい。 */
export function parsePermalink(link) {
  let encoded = link
  try {
    encoded = readLinkParams(new URL(link))
  } catch {
    // URL でなければ、params の値として読む。
  }
  if (!encoded) throw new Error('--permalink has no params value')
  if (/%[0-9a-f]{2}/i.test(encoded)) encoded = decodeURIComponent(encoded)
  let settings
  try {
    settings = decodePermalinkSettings(encoded)
  } catch (error) {
    throw new Error('--permalink could not be decoded: ' + error.message, { cause: error })
  }
  const magnitude = settings.zoom.bigInt.length - 1 - settings.zoom.scale * Math.log10(2)
  const requested = decodeSettings(encoded).max_iter
  const iterations = requested > settings.max_iter ? requested + ' requested iterations' : settings.max_iter + ' iterations'
  return {
    encoded,
    summary: [
      settings.fractalType, settings.iterationFunction, 'zoom 1e' + magnitude.toFixed(1), iterations,
      'palette ' + settings.palette?.id, settings.buddhaView ? 'Buddhabrot' : '',
    ].filter(Boolean).join(' · '),
  }
}

// リンクの形式は版によって違うので、開く版の関数で書き直す。
async function encodeFor(directory, label, encoded) {
  const { encodeSettings } = await import(pathToFileURL(join(directory, label, 'settingsState.mjs')))
  return encodeSettings(decodeSettings(encoded))
}

async function openView(page, origin, label, encoded, plan) {
  page.takeMessages()
  const result = {}
  try {
    const url = new URL(origin + '/' + label + '/index.html')
    writeLinkParams(url, encoded)
    await page.navigate(url.href)
    await page.waitUntil('Boolean(globalThis.__benchmark) && __benchmark.fractal.jobId > 0')
    Object.assign(result, await page.evaluate('import(' + JSON.stringify(origin + '/renderPerformanceBrowser.mjs') +
      ').then((module) => module.measureView(' + JSON.stringify(plan) + '))'))
  } catch (error) {
    if (error.name === 'AbortError' || /disconnected/.test(error.message)) throw error
    result.failure = error.name === 'TimeoutError' ? 'the app did not start' : error.message.split('\n')[0]
  }
  result.messages = [...new Set(page.takeMessages())].slice(0, 5)
  return result
}

export async function measureViews(page, origin, directory, links, labels, { limitMs, output }, progress) {
  await mkdir(output, { recursive: true })
  const views = []
  for (const [index, { encoded, summary }] of links.entries()) {
    const versions = labels.map((label) => ({ label, samples: [], firstMs: [], messages: [] }))
    const encodedFor = new Map(await Promise.all(labels.map(async (label) => [label, await encodeFor(directory, label, encoded)])))
    let passes = PASSES
    // OS のシェーダーキャッシュは、以前に開いた版だけに残っていることがある。各版を一度ずつ開き、そろえてから測る。
    // この回の画像は比較に使い、時間は判定に含めない。
    for (let pass = -1; pass < passes; pass++) {
      for (const version of pass % 2 ? versions.toReversed() : versions) {
        if (version.failure) continue
        progress('view ' + (index + 1) + (pass < 0 ? ' warmup ' : ' pass ' + (pass + 1) + '/' + passes + ' ') + version.label)
        const result = await openView(page, origin, version.label, encodedFor.get(version.label), { limitMs, redraws: pass < 0 ? 1 : REDRAWS, image: pass < 0 })
        version.failure = result.failure ?? result.unfinished
        version.messages = [...new Set([...version.messages, ...result.messages])]
        if (result.width) Object.assign(version, { backend: result.backend, width: result.width, height: result.height, maxIter: result.maxIter })
        if (pass < 0) version.warmupMs = result.firstMs
        else {
          if (result.firstMs != null) version.firstMs.push(result.firstMs)
          for (const wallMs of result.redrawMs ?? []) version.samples.push({ wallMs, gpuMs: null })
        }
        if (!result.png) continue
        const file = 'view' + (index + 1) + '-' + version.label + '.png'
        await writeFile(join(directory, file), result.png, 'base64')
        await writeFile(join(output, file), result.png, 'base64')
        version.image = file
        // 1 回が長い画角では、繰り返しより早く結果を返すことを優先する。
        if (result.firstMs > 10_000) passes = 1
      }
    }
    // 描画用のページから離れ、画像だけを比べる。
    await page.navigate(origin + '/')
    let previous
    for (const version of versions) {
      if (!version.image) continue
      const url = (file) => origin + '/' + file
      const compared = await page.evaluate('import(' + JSON.stringify(origin + '/renderPerformanceBrowser.mjs') +
        ').then((module) => module.compareImages(' + JSON.stringify(previous ? url(previous.image) : null) + ',' + JSON.stringify(url(version.image)) + '))')
      version.colors = compared.colors
      version.resized = compared.resized
      version.difference = compared.difference ?? null
      if (compared.png) {
        version.differenceImage = 'view' + (index + 1) + '-' + previous.label + '-' + version.label + '-difference.png'
        await writeFile(join(output, version.differenceImage), compared.png, 'base64')
      }
      previous = version
    }
    for (let i = 1; i < versions.length; i++) {
      const [before, after] = [versions[i - 1], versions[i]]
      const count = Math.min(before.samples.length, after.samples.length)
      if (count) after.timing = judge(Array.from({ length: count }, (_, k) => ({ before: before.samples[k], after: after.samples[k] })))
    }
    views.push({ summary, versions })
  }
  return views
}

const middle = (values) => values.toSorted((a, b) => a - b)[values.length >> 1]

export function formatViews({ revisions, views, elapsedMs, chrome, viewport }, { saved, output }) {
  const byLabel = new Map(revisions.map((revision) => [revision.label, revision]))
  const lines = [chrome + ' · viewport ' + viewport.join('×') + ' · ' + (elapsedMs / 1000).toFixed(0) + ' s · real app']
  for (const { summary, versions } of views) {
    lines.push('', summary)
    for (const version of versions) {
      const source = byLabel.get(version.label)
      const parts = []
      if (version.failure) parts.push('FAILED: ' + version.failure)
      if (version.firstMs.length) parts.push('first ' + number(middle(version.firstMs)) + ' ms')
      if (version.samples.length) parts.push('redraw ' + number(middle(version.samples.map(({ wallMs }) => wallMs))) + ' ms')
      const wall = version.timing?.wall
      if (wall?.changePercent != null) {
        const decided = version.samples.length >= DECISIVE_PAIRS && ['slower', 'faster'].includes(wall.verdict)
        parts.push((decided ? wall.verdict.toUpperCase() + ' ' : '') + signed(wall.changePercent) + ' [' + wall.intervalPercent.map(signed).join(', ') + ']')
      }
      if (version.width) parts.push([version.width + '×' + version.height, version.backend].filter(Boolean).join(' '))
      if (version.maxIter != null) parts.push(version.maxIter + ' iterations')
      if (version.colors === 1) parts.push('ONE COLOR ONLY')
      if (version.resized) parts.push('CANVAS SIZE CHANGED')
      if (version.difference) parts.push('OUTPUT ' + describeDifference(version.difference, 2).join(', '))
      else if (version.difference === null && version !== versions[0] && !version.resized) parts.push('same image')
      lines.push('  ' + (source.kind === 'working-tree' ? 'worktree' : source.head.slice(0, 8)).padEnd(8) + '  ' + parts.join(' | ') +
        (source.subject ? '  — ' + source.subject : ''))
      for (const message of version.messages) lines.push('            console: ' + message.split('\n')[0].slice(0, 200))
    }
  }
  lines.push('', 'Each row is compared with the row above. Images: ' + output + ' · Details: ' + saved)
  return lines.join('\n')
}
