import assert from 'node:assert/strict'
import { test } from 'node:test'
import { AnimationFramePool, animationWorkerCount } from '../animationFramePool.mjs'

const wait = () => new Promise((resolve) => setTimeout(resolve, 0))

// 送られたメッセージを記録し、応答はテストから返す。
function fakeWorkers(respond = () => ({ type: 'ready' })) {
  const workers = []
  const create = async () => {
    const worker = { index: workers.length, sent: [], terminated: false, postMessage(data) { this.sent.push(data) }, terminate() { this.terminated = true } }
    workers.push(worker)
    queueMicrotask(() => queueMicrotask(() => { const data = respond(worker.index); if (data) worker.onmessage({ data }) }))
    return worker
  }
  const frames = (worker) => worker.sent.filter(({ type }) => type === 'frame')
  const finish = (worker, frame, result = { blob: frame.task.name }) => worker.onmessage({ data: { type: 'result', id: frame.id, result } })
  return { workers, create, frames, finish }
}
const signal = () => new AbortController().signal

test('worker count follows cores and image size and never drops to zero', () => {
  const small = { width: 430, height: 350 }
  assert.deepEqual([1, 4, 8, 10, 64].map((cores) => animationWorkerCount(small, cores)), [1, 3, 5, 6, 6])
  assert.equal(animationWorkerCount({ width: 1920, height: 1080 }, 10), 4)
  assert.equal(animationWorkerCount({ width: 7680, height: 4320 }, 10), 1)
})

test('frames sharing a reference stay on one worker while others take different groups', async () => {
  const { workers, create, frames, finish } = fakeWorkers()
  const pool = new AnimationFramePool(2, null, create), abort = signal()
  await pool.opening
  await wait()
  const results = [['a0', 'a'], ['a1', 'a'], ['a2', 'a'], ['b0', 'b'], ['a3', 'a'], ['b1', 'b']]
    .map(([name, id]) => pool.run('direct', { name, group: { id } }, abort))
  const names = (worker) => frames(worker).map(({ task }) => task.name)
  assert.deepEqual(workers.map(names), [['a0', 'a1'], ['b0', 'b1']])
  finish(workers[0], frames(workers[0])[0])
  assert.deepEqual(names(workers[0]), ['a0', 'a1', 'a2'])
  finish(workers[1], frames(workers[1])[0])
  assert.deepEqual(names(workers[1]), ['b0', 'b1'], 'A group being computed elsewhere is not split')
  for (let i = 1; i < 4; i++) finish(workers[0], frames(workers[0])[i])
  finish(workers[1], frames(workers[1])[1])
  assert.deepEqual((await Promise.all(results)).map(({ blob }) => blob), ['a0', 'a1', 'a2', 'b0', 'a3', 'b1'])
  pool.dispose()
  assert.ok(workers.every(({ terminated }) => terminated))
})

test('an idle worker waits for the next group and takes over part of a long group only at the end', async () => {
  const { workers, create, frames, finish } = fakeWorkers()
  const pool = new AnimationFramePool(2, null, create), abort = signal()
  await pool.opening
  await wait()
  const results = ['a0', 'a1', 'a2', 'a3', 'a4', 'a5', 'a6'].map((name) => pool.run('direct', { name, group: { id: 'a' } }, abort))
  const names = (worker) => frames(worker).map(({ task }) => task.name)
  assert.deepEqual(workers.map(names).flat(), ['a0', 'a1'], 'More frames are coming, so the group stays on one worker')
  pool.ending = true
  results.push(pool.run('direct', { name: 'a7', group: { id: 'a' } }, abort))
  assert.deepEqual(workers.map(names).flat().toSorted(), ['a0', 'a1', 'a2', 'a3'], 'Both workers share the last group')
  for (let i = 0; i < 4; i++) for (const worker of workers) if (frames(worker)[i]) finish(worker, frames(worker)[i])
  assert.deepEqual((await Promise.all(results)).map(({ blob }) => blob), ['a0', 'a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7'])
  pool.dispose()
})

test('frames return to the caller when no worker has a GPU, and move on when one fails', async () => {
  const none = fakeWorkers(() => ({ type: 'unavailable', message: 'no GPU' }))
  const pool = new AnimationFramePool(2, null, none.create)
  assert.equal(await pool.run('direct', { name: 'x' }, signal()), null)
  assert.equal(pool.members.length, 0)
  assert.equal(await pool.run('direct', { name: 'y' }, signal()), null)
  const blocked = new AnimationFramePool(2, null, async () => { throw new Error('blocked') })
  assert.equal(await blocked.run('direct', { name: 'z' }, signal()), null)
  const mixed = fakeWorkers((index) => (index ? { type: 'ready' } : { type: 'unavailable', message: 'no GPU' }))
  const partial = new AnimationFramePool(2, null, mixed.create)
  const running = partial.run('direct', { name: 'w' }, signal())
  await wait()
  mixed.finish(mixed.workers[1], mixed.frames(mixed.workers[1])[0])
  assert.equal((await running).blob, 'w')
})

test('a trap bitmap is sent once and stop reaches waiting and running frames', async () => {
  const { workers, create, frames } = fakeWorkers()
  const trapSpec = { bitmapData: new Uint8Array(4) }, controller = new AbortController()
  const pool = new AnimationFramePool(1, trapSpec, create)
  await pool.opening
  await wait()
  const runs = [0, 1, 2].map((name) => pool.run('orbit', { name, trapSpec }, controller.signal))
  const settled = Promise.allSettled(runs)
  assert.equal(workers[0].sent[0].trapSpec, trapSpec)
  assert.deepEqual(frames(workers[0]).map(({ task }) => task.trapSpec), [true, true])
  controller.abort(new DOMException('Stopped', 'AbortError'))
  assert.equal(workers[0].sent.filter(({ type }) => type === 'cancel').length, 1)
  for (const { id } of frames(workers[0])) workers[0].onmessage({ data: { type: 'error', id, name: 'AbortError', message: 'Stopped' } })
  assert.deepEqual((await settled).map(({ reason }) => reason.name), ['AbortError', 'AbortError', 'AbortError'])
})
