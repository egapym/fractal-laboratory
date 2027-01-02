// 通常のNode回帰と明示的な全組合せ検査。ブラウザー専用テストやベンチマークを混ぜない。
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const suites = [
  'animationBuddhabrotTests.mjs',
  'animationFramePoolTests.mjs',
  'animationReferenceTests.mjs',
  'animationTests.mjs',
  'animationVideoTests.mjs',
  'basinShapeTests.mjs',
  'buddhabrotAnimationCacheTests.mjs',
  'buddhabrotContinuousTests.mjs',
  'buddhabrotConvergenceTests.mjs',
  'buddhabrotCpuColorMapTests.mjs',
  'buddhabrotDeltaTests.mjs',
  'buddhabrotGpuSamplingTests.mjs',
  'buddhabrotPairedGpuTests.mjs',
  'buddhabrotProjectionTests.mjs',
  'buddhabrotRealtimeTests.mjs',
  'buddhabrotRunnerTests.mjs',
  'buddhabrotSamplingTests.mjs',
  'buddhabrotSettingsTests.mjs',
  'buddhabrotWorkerTests.mjs',
  'complexIterationTests.mjs',
  'convergingPeriodTests.mjs',
  'cpuRenderingTests.mjs',
  'customDeepZoomTests.mjs',
  'cyclePassageTests.mjs',
  'customFunctionRenderabilityTests.mjs',
  'deltaProgramTests.mjs',
  'exactCycleTests.mjs',
  'formulaAtlasTests.mjs',
  'gpuReadbackSchedulingTests.mjs',
  'homePeriodTests.mjs',
  'inputLimitsTests.mjs',
  'longComplexTests.mjs',
  'longIterationTests.mjs',
  'nucleusSearchTests.mjs',
  'orbitCaptureTests.mjs',
  'orbitFollowTests.mjs',
  'orbitPeriodLabelTests.mjs',
  'orbitPrecisionTests.mjs',
  'paletteEditorTests.mjs',
  'randomIterationFunctionGeneratorTests.mjs',
  'rebasedCubicTests.mjs',
  'rebasedPerturbationTests.mjs',
  'renderPerformanceAnalysisTests.mjs',
  'renderPerformanceBestTests.mjs',
  'renderPerformanceHistoryTests.mjs',
  'renormalizedOrbitTests.mjs',
  'settingsStateTests.mjs',
  'siteLocalizationTests.mjs',
  'slowPassageTests.mjs',
  'uniformViewTests.mjs',
]
const args = process.argv.slice(2)
if (args.includes('--help')) {
  console.log('node test/runTests.mjs [--extended]  (browser tests: test/test.html)')
} else if (args.some(arg => arg !== '--extended')) {
  console.error('Unknown option. See --help.')
  process.exitCode = 1
} else {
  const extended = args.includes('--extended')
  const env = extended ? { ...process.env, BUDDHA_TEST_EXHAUSTIVE: '1' } : process.env
  const result = spawnSync(process.execPath, ['--test', ...suites.map(name => fileURLToPath(new URL(name, import.meta.url)))], { env, stdio: 'inherit' })
  if (result.error) throw result.error
  process.exitCode = result.status ?? 1
}
