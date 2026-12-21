# カスタム関数の高速描画 引き継ぎメモ

2026-12-22 時点。次の作業は **Orbit Period の Exponential で CPU 補正が残る理由を分類すること**。800×600 のうち 265,278 画素が補正対象で、今回調べた 4 式で最も多い。

目標は、カスタム式でも通常 Mandelbrot に近い速度で、通常描画、Julia、Orbit Trap、Orbit Period、Buddhabrot とその派生モードを深い倍率まで使えるようにすること。速度を優先する。非発散領域の誤判定、未完了フレーム、CPU への意図しない切り替えは独立に検査し、Smooth や最終色の差も記録する。任意の式・座標・モードでの同速や完全一致は未達。

## 作業を始めるとき

1. リポジトリ直下で `git status --short --branch` と `git diff --stat` を確認する。記録時の HEAD は `ece12ed` で、描画本体・テストとも未コミットの変更を含む。特に [customQuadraticGpu.mjs](../customQuadraticGpu.mjs) は当時未追跡で、高精度 GPU 描画に必要。別の作業ツリーに移す場合は未追跡ファイルも確認する。
2. Node.js 22 以降と Chrome / Chromium を使う。変更前の作業ツリーを下の手順で保存する。別のシェルで再開できるよう保存先を控える。
3. 下の診断と性能計測は順に実行する。他の計測、アニメーション、連続描画を同時に走らせると時間が変動する。

```sh
mkdir -p local
bench=$(mktemp -d "$PWD/local/render.XXXXXX")
echo "$bench"
node test/renderPerformanceBenchmark.mjs --save-baseline "$bench/before"
node test/renderPerformanceBenchmark.mjs --list
node --test test/cpuRenderingTests.mjs test/complexIterationTests.mjs test/customFunctionRenderabilityTests.mjs test/customDeepZoomTests.mjs
```

`local/` は Git 管理外。保存対象はテスト以外の描画モジュールで、HTML や UI 設定のバックアップには使えない。ブラウザー検証用に別のターミナルで `node server.js` を実行する。既にサーバーが動いている場合は同じ作業ツリーを配信していることを確認する。

## ブラウザーでの再現と判定

| ローカルテスト | 確認する内容 |
| --- | --- |
| [WebGPU 描画診断](http://localhost:3030/test/test.html?suite=gpu-rendering-diagnostics) | 高倍率 3 画面の標本、5 条件の周期と色、補正画素数。最後に PASS と JSON が出るまで待つ |
| [GPU resources](http://localhost:3030/test/test.html?suite=gpu-resources) | 深い倍率の小画面全画素、合成 RGBA、履歴参照、バッファの再利用・解放、読み戻し失敗からの復旧 |
| [Orbit Period 比較](http://localhost:3030/test/orbitPeriodGpuBrowserTests.html) | プリセット、Julia、履歴、SS、キャンセル、Worker の貸出・返却。標準画面と式別の差分を確認 |
| [反復式](http://localhost:3030/test/complexIterationBrowserTests.html) | CPU と WGSL の評価、脱出、軌道、反復番号と履歴に依存する式 |
| [Canvas 再描画 GPU](http://localhost:3030/test/test.html?suite=canvas-redraw&gpu=true) / [CPU](http://localhost:3030/test/test.html?suite=canvas-redraw) | Julia 切り替え、前画像の保持。GPU ではホイール後の重複描画、描画完了と Render time の差も検査 |
| [CPU Worker](http://localhost:3030/test/test.html?suite=cpu-worker) / [Buddhabrot](http://localhost:3030/test/test.html?suite=buddhabrot-gpu-preview) / [アニメーション](http://localhost:3030/test/test.html?suite=animation) | 共通処理の変更時に、CPU 経路、途中画像と Stop、フレーム準備への影響を確認 |

### 高倍率で CPU に切り替わる、または非発散域が乱れる場合

[診断ページ](http://localhost:3030/test/test.html?suite=gpu-rendering-diagnostics) 上部のケース名を開くと、アプリに中心・倍率・式・配色を復元できる。Canvas Scale は 50%。UI の解像度はウィンドウに依存する。テスト完了後に開き、画面の WebGPU 表示、非発散域の縦縞、連続ズーム後の最終画像と Render time を確認する。

[座標の定義](../test/renderPerformanceBrowser.mjs) の `fixedCenter` と `fixedZoom` は整数文字列。実値は各整数を `2 ** fixedScale` で割った値。中心の第 2 成分は画面内部の向きで、数学上の虚部と符号が逆。再現時は表示用の丸めた座標を入力せず、`fixedZoomFrame` で端点を整数のまま復元する。

| ケース | 倍率の目安 | 診断サイズ | 要求精度 | 標本数 | 非発散標本 | Smooth 最大差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `deep-fold-imag` | 2.367e7 | 1012×636 | 39 bit | 3,701 | 906 | 0 |
| `deep-fold-inside` | 2.125e8 | 1012×636 | 42 bit | 1,845 | 1,791 | 0 |
| `deep-burning-ship` | 3.0585e17 | 1024×640 | 73 bit | 1,878 | 0 | 1 |

- 上の値は Apple M5 の実測例。最初の 2 件は `(Re(z) - i*|Im(z)|)^2 + c`。最後は実部も絶対値にする Burning Ship。最大 1000 反復、脱出半径 4、Smooth ON、SS OFF。計測 CLI の既定はこの 3 件とも 160×90。要求精度は同じだが画角と標本位置は異なる。
- [診断テスト](../test/gpuRenderingDiagnosticsBrowserTests.mjs) は GPU への投入と結果サイズを確認し、349 画素おきの標本と縦縞が出た範囲を `CustomDeepZoom.direct` と比較する。反復値と象限は完全一致、Smooth 差は 1 まで。2 件目では標本の 90% 以上が非発散であることも確認する。部分的な CPU 補正は許容する。
- 過去の UI 比較では元画面の CPU 表示と GPU 表示で色が違う 14,749 画素を高精度直接計算と照合し、GPU に 23 画素の色差が残った。その 23 画素はすべて発散側。標本検査の成功だけで全画素の色一致とは判断できない。UI の CPU 表示も近似を含み得る。

### Orbit Period の CPU 補正を調べる場合

800×600、中心 (-0.5, 0)、倍率 1、最大 1000 反復、SS OFF。Julia は中心 (0, 0)、定数 (-0.5, 0)。診断では式別の高速化を使わない CPU 評価と RGBA 全画素を照合し、ラベルありでは周期配列も照合する。ラベル文字の Canvas 合成は別の Orbit Period 比較ページで検査する。

| 式 | 変更前の補正画素数 | 変更後の補正画素数 | WebGPU 経路の時間の中央値 |
| --- | ---: | ---: | ---: |
| Sine | 368,044 | 37,586 | 432.5 → 190.4 ms |
| Cosine | 403,763 | 87,866 | 684.7 → 327.4 ms |
| Tangent | 398,197 | 53,475 | 805.9 → 201.5 ms |
| Exponential | 327,170 | 265,278 | 534.6 → 364.5 ms |
| Julia・Sine | 未記録 | 1,363 | 554.2 → 23.9 ms |

補正数は Worker へ転送する直前の `periodGpuRgba` のアルファ値 `ORBIT_PERIOD_CPU_PIXEL` を数える。対称行へのコピーは含まない。実測ではラベルの有無で同じ値。件数は診断指標であり、機種共通の合格値にはしない。時間は別途 CLI で測ったラベルありの結果。通常 Mandelbrot の同モードは 18.1 → 18.5 ms。通常配色の比較では変更後の Mandelbrot 2.5 ms、Sine 10.4 ms で差が残る。

## 変更後の性能計測

同じシェルで以下を実行する。シェルを開き直した場合は `bench` に保存先を再設定する。履歴の全ケースは [計測記録](benchmarks/rendering-2026-12-22.json) から取り出せる。

```sh
cases=period-size-direct,period-size-sine,orbit-period,orbit-period-labels,sine-period,custom-period-labels,cosine-period-labels,tangent-period-labels,exponential-period-labels,julia-custom-period-labels
node test/renderPerformanceBenchmark.mjs --baseline-snapshot "$bench/before" --backend native --cases "$cases" --rounds 5 --warmup 2 --json > "$bench/period.json"
node test/renderPerformanceBenchmark.mjs --baseline-snapshot "$bench/before" --backend native --cases deep-fold-imag,deep-fold-inside,deep-burning-ship --rounds 5 --warmup 2 --json > "$bench/deep.json"
```

全 59 件を同じ測定条件で取り直す場合は、対象を絞った上記の計測に代えて次を使う。

```sh
for backend in native cpu swift; do
  cases=$(node -e 'const a=require("./docs/benchmarks/rendering-2026-12-22.json"); console.log(a.measurements.filter(x=>x.backend===process.argv[1]).map(x=>x.name).join(","))' "$backend")
  if [ "$backend" = native ]; then rounds=5; warmup=2; else rounds=3; warmup=1; fi
  node test/renderPerformanceBenchmark.mjs --baseline-snapshot "$bench/before" --backend "$backend" --cases "$cases" --rounds "$rounds" --warmup "$warmup" --json > "$bench/$backend.json" || break
done
```

- 2026-12-22 の記録は macOS arm64、Apple M5、Chrome 159.0.8154.110、Node.js 26.15.0。実 GPU 36 件、CPU 14 件、SwiftShader 9 件。重複する条件は後の再計測を採用した。SwiftShader はソフトウェア実行。Windows・モバイルの実 GPU は未検証。
- 記録の変更前は深い倍率の修正を含む未コミットのスナップショット。履歴 JSON は計測結果であり `--baseline-snapshot` の入力にはできない。新しい変更の効果は着手直前に保存したモジュールと比較する。
- `wall` はレンダラーの完了まで。読み戻し・必要な Worker 起動と補正を含み、画面合成を除く。`gpu` はタイムスタンプ対応時の計算パスのみ。増えても補正が減って全体が短縮する場合がある。`changePercent` はペアごとの時間比の中央値から算出する。短時間の差は `--workload 4` や反復測定で再確認する。
- Buddhabrot はシード、Sampling Range、バンド、サンプル数を合わせる。`deep-anti-buddhabrot` は軌道と投影だけを測る。密度や途中描画の比較は [README の Testing](../README.md#testing) も参照。

## 実装の入口と次の検証

| 優先 | 着眼点 | 変更前に見る箇所と検証方法 |
| --- | --- | --- |
| 1 | 周期判定 | [orbitPeriodWebGPU.mjs](../orbitPeriodWebGPU.mjs) の `contractionBound`、`customIteration`、`refineOnCpu`。4 式で最長 128 回、周期 1〜4 を推定する。Exponential で誤差拡大・脱出境界・回数上限のどれが多いかを先に計数する。短周期以外も CPU に残る。[orbitPeriod.mjs](../orbitPeriod.mjs) の末尾 3 周の判定と照合する |
| 2 | 特殊関数・通常倍率 | [mandelbrotCustomWebGPU.mjs](../mandelbrotCustomWebGPU.mjs) の出力圧縮、[wgslCompiler.mjs](../wgslCompiler.mjs) の式生成。終点が必要な配色、大きい反復上限、収束式の SS を分けて検証する。Zeta の加算順を変えた試行は画素差が出たため不採用 |
| 3 | 参照軌道からの離脱 | [customDeepZoom.mjs](../customDeepZoom.mjs)、[customDeepWebGPU.mjs](../customDeepWebGPU.mjs)、[customQuadraticGpu.mjs](../customQuadraticGpu.mjs) で参照追加、固定小数点再計算、CPU 補正を区別する。949 bit は CPU 差分の境界。GPU は指数を分離するが、式・メモリ・反復数による制限が残る。二次式の固定小数点再計算は最大 273 小数ビットから余裕 48 ビットを引いた範囲に限る |
| 4 | 自動生成の適用条件 | [customPerturbation.mjs](../customPerturbation.mjs) の `buildBla` は履歴や比較を含む式を除外する。[customLocalModel.mjs](../customLocalModel.mjs) の中心差分モデルは履歴式に使えない。GPU の深い倍率の式判定には最大 100,000 反復の条件もある。`medium-branch,medium-history,medium-zeta` で分岐・履歴・特殊関数を比較する |
| 5 | 軌道を使うモード | [customOrbitGpu.mjs](../customOrbitGpu.mjs)、[orbitTrapBitmapWebGPU.mjs](../orbitTrapBitmapWebGPU.mjs)、[buddhabrotWebGPU.mjs](../buddhabrotWebGPU.mjs)。省略した途中点が配色や密度に必要か確認する。Buddhabrot の周期による早期終了と脱出情報の圧縮は前回の条件で有意な短縮がなく不採用 |

次回の記録には、対象式・座標・解像度・反復数・配色・SS、実際の経路、補正画素数、変更前後の中央値、画像差と未検証の環境を残す。
