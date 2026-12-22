# カスタム関数の高速描画 引き継ぎメモ

2026-12-22 第 13 追試。任意式の参照軌道・数値プローブ・CPU 補正が共用する固定小数点演算を、丸めを変えず高速化した。全式・全モード・全倍率での同速は未達。

目標は、カスタム式でも通常 Mandelbrot に近い速度で、通常描画、Julia、Orbit Trap、Orbit Period、Buddhabrot とその派生モードを深い倍率まで使えるようにすること。速度を優先する。非発散領域の誤判定、未完了フレーム、CPU への意図しない切り替えは独立に検査し、Smooth や最終色の差も記録する。任意の式・座標・モードでの同速や完全一致は未達。

## 第 13 追試の変更と検証（基準 `1299fcf`）

- **共通の固定小数点演算**：級数で BigInt を `k × 2^p` で割る際、2 の冪をゼロ方向の丸めで先に除き、小さい整数 `k` による除算を残す。逐次和・停止条件・負数を含む各項の丸めは従来と一致する。引数縮約で同じ商から余りを計算し、正接・双曲線正接は分子・分母の三角成分を共用する。特殊関数の数値プローブも同じカーネルを使う。WGSL の反復式や BLA の許容幅は変更していない。
- **共通の脱出判定**：半径内の内接側と外接側の正方形では BigInt の大小比較だけで判定し、間の領域のみ従来の平方和を使う。深い Buddhabrot 系の固定小数点投影でも同じ判定を共用する。軌道を記録しない CPU 補正は途中点の倍精度変換を省き、脱出・収束・非有限判定に必要な終点を同じ方法で変換する。軌道配色やコールバックが必要とする点と順序、Buddhabrot の飽和時の固定小数点しきい値は従来どおり。

Apple M5、Chrome 159.0.8154.113 / Metal、ウォームアップ 2 対を除く 9 対の中央値。160×90。通常の表の完了時間は参照準備、GPU 読み戻しと CPU 補正を含み、Canvas 合成は含まない。

| 条件 | 描画完了（ms） | GPU 計算（ms） |
| --- | ---: | ---: |
| 反復番号つき Sine、10¹⁰⁰ 倍・1,000 反復 | 25.6 → 15.8 | 0.02 → 0.02 |
| 同じ式、10³⁵⁰ 倍 | 267.7 → 103.0 | 0.02 → 0.02 |
| 指数を含む非自律式、10⁴⁵ 倍 | 8.6 → 5.9 | 0.02 → 0.02 |
| 正接を含む非自律式、10⁴⁵ 倍 | 22.9 → 8.7 | 0.02 → 0.02 |
| 分岐つき Sine、10¹⁰⁰ 倍 | 19.1 → 12.4 | 1.48 → 1.58 |
| 動的ゼータ・数値局所モデル、10²¹ 倍 | 107.8 → 81.5 | 3.59 → 3.59 |
| 動的履歴、10¹⁰⁰ 倍・3,000 反復 | 27.0 → 26.3 | 22.66 → 22.85 |
| 折り返し二次式、10¹⁰⁰ 倍 | 1.4 → 1.4 | 0.01 → 0.01 |
| 同じ Sine の画角で通常 Mandelbrot（対照） | 0.8 → 0.9 | 0.39 → 0.39 |

- **参照準備の分離計測**：Node.js 26.15.0 で、反復番号つき Sine の 10³⁵⁰ 倍は 311.91 → 114.02 ms、正接式は 41.12 → 10.34 ms、動的ゼータの数値モデルは 321.85 → 157.99 ms。測定ごとに参照軌道・BLA・局所モデルの全成分を照合した。GPU 計算ではなく参照準備が主に短縮した。
- **試作での切り分け**：平方判定の削減だけでは、10³⁵⁰ 倍の非自律 Sine の参照準備は 317.5 → 317.6 ms とほぼ変化しなかった。級数を変えずに除算を分けた版で 115.3 ms に短縮。反対に履歴式や分岐式の CPU 直接描画では、軌道を記録しない場合の変換削減が効いた。
- **CPU 直接描画**：10³⁵⁰ 倍・112 反復、25×14 の履歴式は 109.0 → 58.4 ms、分岐式は 56.7 → 17.5 ms。10⁴⁵ 倍の Sine を含む非自律式は 15×9・250 反復で 336.2 → 217.7 ms（各 7 対）。
- **大画面**：320×180 の Sine は 27.5 → 16.9 ms、動的ゼータは 116.8 → 89.8 ms、動的履歴は 86.3 → 85.0 ms（各 5 対）。GPU が大半を占める履歴式では差が小さい。
- **Buddhabrot 系**：固定シードの CPU 投影 3 条件で、軌道長、投影先、最終密度配列が一致した。10²¹ 倍の Anti-Buddhabrot は 20,608 訪問すべてが画面内で 14.95 → 11.61 ms。10¹⁰⁰ 倍の脱出ケースは 24,480 訪問（画面内 32）で 436.62 → 189.26 ms（各 5 対）。
- **SwiftShader**：10³⁵⁰ 倍の Sine は 272.1 → 104.9 ms、動的ゼータは 401.7 → 360.2 ms、GPU の履歴処理が支配する条件は 370.1 → 368.0 ms（各 3 対）。物理 GPU とは別のソフトウェア実行。
- **画質と実アプリ**：Metal 42 条件・985,668 画素、SwiftShader 10 条件・122,690 画素で、新旧の反復・象限・Smooth・脱出終点、対応するトラップ値と周期色が一致。20 条件では固定小数点 CPU の直接計算とも一致した。1000×700・Canvas Scale 50%・290×322 の Chrome 実アプリでは、10¹⁰⁰ 倍の Sine は 51 → 39 ms、ゼータは 164 → 128 ms、別の脱出画面は 35 → 28 ms（ウォームアップ 2 対を除く各 5 対）。最初の Canvas とホイール操作後の RGBA はいずれも一致。
- **旧パーマリンク**：10²¹ 倍は 41.1 → 40.6 ms、10³⁸ 倍は 68.6 → 68.5 ms（各 9 対）。GPU 時間もほぼ同じ。 実アプリでも各 3 対で新旧 RGBA が一致。
- **回帰と公開用バンドル**：Node.js 120 件、Chrome 7 スイートが通過。縮小公開版の非自律式の描画とホイール操作、両 Worker の起動をローカルで確認した（未配信）。
- **残課題**：高精度で長い参照軌道を作るコスト、数値局所モデルの評価回数、GPU の履歴・補正・軌道密度の計算時間は残る。一般の式や画角で通常 Mandelbrot と同速にはなっていない。他の実機 GPU・OS は未計測。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline 1299fcf --backend native --cases deep-core-sine,deep-core-sine-extreme,deep-core-exponential,deep-core-tangent,deep-core-zeta,deep-core-history,deep-core-branch,deep-core-fold,deep-core-mandelbrot-control --rounds 9 --warmup 2`。CPU は `--backend cpu --cases deep-core-direct-history,deep-core-direct-branch,deep-core-direct-sine --rounds 7 --warmup 2`。生のペアと検証は[第 13 追試の記録](benchmarks/rendering-deep-fixed-core-2026-12-22.json)。

## 第 12 追試の変更と検証（基準 `c8eee3c`）

- **前進自動微分**：参照軌道ごとに値、4 偏微分、変動幅、剰余の Float64 作業領域を確保し、反復ごとに再利用する。出力するヤコビ行列は各ステップで独立にし、演算順、区間合成、折り返し・分母のしきい値は従来どおり。
- **固定小数点の参照軌道**：自律式で、脱出・非有限の判定を通過した BigInt の実部・虚部が完全一致した場合だけ、残りの参照点を同じ周期で埋める。単なる近似一致は使わない。反復番号、履歴、比較に依存する式、収束条件のある式、軌道配色や各反復のコールバック、中心差分の局所モデルは対象外。
- **途中 BLA**：内部指数が 100 を超えると、従来は合成済みの途中区間を GPU に渡していなかった。半径を 2 の整数指数に切り下げてさらに 1 ビット余裕を取り、描画中に差分を再正規化しても、その時点の指数で判定する。行列や適用後の差分を f32 で有限に扱えない区間、条件を満たさない差分では反復を飛ばさない。低倍率側の半径は従来と同じ表現を使う。

Apple M5、Chrome 159.0.8154.113 / Metal、ウォームアップ 2 対を除く 9 対の中央値。完了時間には参照準備、読み戻し、必要な CPU 補正を含み、Canvas への合成を含まない。

| 条件 | 描画完了（ms） | GPU 計算（ms） |
| --- | ---: | ---: |
| Sine 系、10¹³ 倍・1,000 反復、160×90（BLA なし） | 7.5 → 3.9 | 1.08 → 1.08 |
| Sine 系、10²¹ 倍・1,000 反復、160×90 | 8.5 → 3.3 | 0.02 → 0.02 |
| Sine 系、10²¹ 倍・10,000 反復、377×440 | 74.8 → 6.6 | 0.09 → 0.09 |
| Tricorn、10²¹ 倍・1,000 反復、160×90 | 1.8 → 0.7 | 0.02 → 0.02 |
| 脱出あり、10¹⁰⁰ 倍・1,000 反復、377×440 | 12.8 → 3.9 | 8.08 → 0.11 |
| 脱出反復が混在、10³⁵⁰ 倍・1,400 反復、160×90 | 22.5 → 17.6 | 3.44 → 0.44 |
| 脱出ケースと同一画角の通常 Mandelbrot（対照） | 4.7 → 4.4 | 3.43 → 3.33 |

- **分離計測**：同一の参照軌道を渡した Node.js 26.15.0 では、10²¹ 倍・10,000 反復の Sine 系の BLA 構築が 12.57 → 3.03 ms。参照点の固定小数点評価は 10,000 → 362 回で、参照準備全体は 134.27 → 7.47 ms。10³⁵⁰ 倍・1,000 反復の同じ式では周期に届かず、BLA が 1.28 → 0.32 ms に縮んでも、参照準備全体は 315.75 → 314.77 ms だった。
- **実アプリ**：1000×700 のビューポート、Canvas Scale 50%、290×322。10²¹ 倍・10,000 反復の Sine 系は Render time 112 → 30 ms、10¹⁰⁰ 倍の脱出画面は 37 → 25 ms（いずれもウォームアップ 2 対・計測 5 対）。10¹³ 倍を含む 3 画角とも、表示開始時とホイール再描画後の新旧 Canvas RGBA が一致した。
- **大画面・別バックエンド**：754×880 の脱出ケースは 38.9 → 6.2 ms、320×180 の混在ケース・2×2 SS は 11.7 → 6.5 ms（各 5 対）。SwiftShader は原寸の Sine 系・10,000 反復が 80.4 → 10.5 ms、10¹⁰⁰ 倍の脱出が 379.4 → 12.7 ms、10³⁵⁰ 倍の混在ケースが 117.3 → 35.9 ms（各 3 対）。
- **画質**：実 GPU の 32 条件・711,498 画素、SwiftShader の 11 条件・457,535 画素で、反復・象限・Smooth・必要な脱出終点の新旧出力が一致した。分岐や履歴、Julia、2×2 SS、方程式の収束、極や軸、高倍率の非線形な混在画面を含む。12 条件・各 11×9 の固定小数点 CPU 直接計算とも一致した。
- **回帰と公開用バンドル**：以前の 10²¹ 倍・10³⁸ 倍のパーマリンクは各 3 対の実アプリ RGBA が一致し、GPU 時間もそれぞれ 35.05 → 35.17 ms、58.20 → 58.40 ms と大きくは変わらない。Node.js 116 件・Chrome 7 スイートが通過。GPU 診断では内部指数 66 の従来半径、249 と 1,079 の指数付き半径を実際に転送し、固定小数点 CPU と全画素一致を確認。縮小公開版の脱出画面、ホイール操作、両 Worker をローカルで検証した（未配信）。
- **残課題**：周期に入らない参照の高精度評価や、特殊関数の中心差分の CPU 負荷は残る。前回の調査では動的なゼータ式で描画完了約 169 ms のうち局所モデルが約 164 ms を占めたが、これはヤコビ行列の自動微分とは別の経路なので変更していない。他の実 GPU・OS は未計測。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline c8eee3c --backend native --cases deep-ad-sine-no-bla,deep-ad-sine,deep-ad-sine-long,deep-ad-tricorn,deep-ad-tail-normal-exp,deep-ad-tail-escape,deep-ad-tail-mixed,deep-ad-tail-extreme,deep-ad-tail-control --rounds 9 --warmup 2`。大画面は `--workload 4 --rounds 5`、ソフトウェア GPU は `--backend swift`。生のペアと検証は[第 12 追試の記録](benchmarks/rendering-deep-ad-2026-12-22.json)。

## 第 11 追試の変更と検証（基準 `53be9ca`）

- **対象**：高倍率のビットマップによる最近接・最遠・最初の捕捉。第 10 追試はビットマップ平均だけを短縮し、これらの配色は全軌道を転送して CPU で集計していた。
- **変更**：差分範囲内で各訪問のアルファ値と画像内外が変わらないことを確認する。隣接する最大 4 テクセルをまたいでも同じアルファなら、最近接の先着、可視な最遠の後着、指定反復以後の最初の捕捉を従来どおり決められる。UV が変わる場合は選んだ一点だけ、同じ反復で脱出する場合は Smooth と象限に使う終点も読み戻す。UV 量子化・SS の色合成は従来の倍精度演算を維持する。非脱出で 1,000 回反復する際の標本あたりの転送は 8,016 → 8 バイト（量子化まで一定）または 16 バイト。脱出で可変 UV の場合は 24 バイト。
- **安全側の判断**：異なるアルファや画像の内外が混じる場合、差分範囲や脱出反復を GPU で検証できない場合は、今までどおり全軌道を読み戻す。短い軌道も従来どおり。軌道の反復数自体は削らない。旧版で定数になる集合内の Canvas と、実際に複数色になる脱出画角は区別する。

Apple M5、Chrome 159.0.8154.113 / Metal。160×90、10¹³ 倍、最大 1,000 反復。ウォームアップ 2 対・計測 9 対の中央値。完了時間には GPU の読み戻しと CPU 集計を含み、Canvas 合成は含まない。

| 条件 | 描画完了（ms） | GPU 計算（ms） |
| --- | ---: | ---: |
| 最近接・履歴式、2×2 SS | 1045.1 → 8.3 | 42.2 → 6.7 |
| 最遠・履歴式、2×2 SS | 1065.4 → 16.8 | 46.1 → 12.8 |
| 最初の捕捉・Julia、2×2 SS | 1011.7 → 8.3 | 43.0 → 6.8 |
| 脱出あり・UV 境界、最終画像が二色 | 193.0 → 4.0 | 3.36 → 1.70 |
| 脱出あり・開始反復 150 の最初の捕捉、2×2 SS | 797.3 → 12.2 | 13.35 → 6.16 |
| 同一アルファのテクセル境界 | 246.8 → 2.3 | 4.68 → 0.85 |
| 異なるアルファの境界（従来経路） | 258.8 → 258.1 | 4.72 → 4.64 |
| 同じ中心・倍率の通常 Mandelbrot（脱出画角の対照） | 0.8 → 0.8 | 0.34 → 0.34 |
| 同じ中心・倍率の通常 Mandelbrot、2×2 SS（対照） | 2.0 → 2.0 | 1.44 → 1.44 |

- **大画面**：320×180 では最遠・2×2 SS が 4338.7 → 37.4 ms、脱出ありの UV 境界が 780.7 → 12.1 ms、最初の捕捉・2×2 SS が 3231.6 → 26.0 ms（各 5 対）。
- **SwiftShader**：原寸・3 対で最近接・2×2 SS は 1111.0 → 69.3 ms、脱出ありの UV 境界は 200.4 → 15.0 ms、同一アルファの境界は 258.4 → 5.2 ms。脱出ありの GPU 計算単体は 9.6 → 12.0 ms と増えたが、転送・CPU 集計を含む全体は短縮した。
- **試作と棄却条件**：最初の一点転送版で同じ物理テクセルを厳守すると、アルファが等しい境界も未確定となり 252.4 ms。隣接アルファの確認を加えて 2.2 ms（5 対）。UV が変わらない標本でも一点を転送する版から量子化確認を加えると、最近接 SS2 は 14.9 → 12.0 ms（別の 7 対、最終表の基準とは異なる）。異なるアルファを同一視する近似は採用していない。
- **画像・内部値**：Metal と SwiftShader 各 57 条件・87,497 画素で旧 GPU と RGBA、反復、象限、Smooth、トラップ値（対照の周期ラベルを含む）が一致。固定小数点 CPU との既存の差も増えていない。Julia・4×4 SS・10¹⁰⁰ 倍・長い履歴・画像内外・互いに異なるアルファ・GPU が全点の再読み戻しを要求した場合を含む。脱出する二色の小画面では読み戻しが 21,180,576 → 79,032 バイトで、CPU 参照の RGBA とも一致。
- **実アプリ**：Chrome のファイル選択から PNG を読み込んだ。1000×700 のビューポート、Canvas Scale 50%、290×322 の Render time は、脱出する二色の画像で 1354 → 26 ms（最初の 2 対を除く 5 対）、最遠で 1898 → 26 ms（3 対）。Canvas Scale 25%、145×161 の最初の捕捉・2×2 SS は 1474 → 21 ms（3 対）。読み込み後とホイール操作後の新旧 Canvas の RGBA は一致。
- **以前のパーマリンク**：10²¹ 倍は 42.5 → 42.4 ms、10³⁸ 倍は 70.2 → 70.2 ms（各 5 対）。GPU 計算もほぼ同じ。 実アプリの各 3 対も新旧 RGBA が一致。
- **回帰と公開用バンドル**：Node.js 113 件、Chrome 7 スイートが通過。ローカルで縮小・公開用バンドルから二色のビットマップ描画、ホイール再描画、両 Worker の動作を確認した（未配信）。
- **残課題**：異なるアルファをまたぐ画角、多くの軌道が参照から外れる画角、脱出するビットマップ平均、三角／放物線の軌道トラップ、長い CPU 補正が残る周期表示・特殊関数、通常 Mandelbrot との全条件の同速は未達。他の実 GPU・OS は未計測。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline 53be9ca --backend native --cases deep-trap-bitmap-nearest,deep-trap-bitmap-farthest,deep-trap-bitmap-capture-first,deep-trap-bitmap-escaped-uv,deep-trap-bitmap-escaped-first-ss2,deep-trap-bitmap-quantization-edge,deep-trap-bitmap-alpha-edge,deep-trap-bitmap-fallback-edge,deep-trap-standard-zero-im,deep-trap-standard-zero-im-ss2 --max-iter 1000 --rounds 9 --warmup 2`。大画面は `--workload 4 --rounds 5`、ソフトウェア GPU は `--backend swift`。二色の脱出ケースは `z+0.04991*c`、中心 (0.1, 0)、4096×2 の画像で最終 UV 量子化が列 1001 の色境界をまたぐ。画像の生成条件・生のペア・画質差は[第 11 追試の記録](benchmarks/rendering-deep-bitmap-visits-2026-12-22.json)。

## 第 10 追試の変更と検証（基準 `9338e49`）

- **対象**：高倍率の Orbit Trap で、平均、最近接、最遠、最初の捕捉、TIA のうち安全に共有できる画角。従来は各標本の軌道全点を GPU から転送し、CPU で全点を走査していた。最大 1,000 反復の完走時で標本あたり 8,016 バイト。
- **変更**：距離の閾値、最初の捕捉の反復、ビットマップ表示範囲・セル、TIA の分母の条件、最終配色の丸めをまたがない差分上限を参照から求める。GPU がすべての標本の軌道をその範囲内と確認できた場合だけ、CPU で参照色を一度計算して共用する。標本あたり 8 バイト。参照の全点が脱出境界から十分離れている場合は、GPU 上の脱出確認も差分上限の検査にまとめた。どちらも軌道の反復自体は省かない。
- **フォールバック**：未確定の標本が一つでもあれば、全点を転送する従来経路に戻す。数値距離の対象は点・リング／円・十字・線分・正方形。ビットマップは平均のみ。TIA は脱出しない参照だけを対象とし、脱出後の補正は変更していない。

Apple M5、Chrome 159.0.8154.113 / Metal。160×90、10¹³ 倍、最大 1,000 反復、ウォームアップ 2 対・計測 9 対の中央値。完了時間は GPU からの読み戻し・CPU 集計を含み、Canvas への合成を含まない。

| 条件 | 描画完了（ms） | GPU 計算（ms） |
| --- | ---: | ---: |
| 平均・リング | 257.6 → 6.1 | 11.4 → 4.2 |
| 平均・Julia、2×2 SS | 1058.3 → 16.4 | 45.6 → 12.8 |
| 平均・ビットマップ、2×2 SS | 1150.7 → 16.4 | 46.0 → 13.0 |
| 平均・回転線分 | 250.6 → 6.2 | 11.5 → 4.4 |
| 最近接・点 | 228.3 → 6.3 | 11.0 → 4.5 |
| 最遠・点 | 257.8 → 5.7 | 11.4 → 4.5 |
| 最初の捕捉 | 235.3 → 6.2 | 11.4 → 4.4 |
| TIA | 235.9 → 6.4 | 11.6 → 4.4 |
| 同じ中心・倍率・解像度の通常 Mandelbrot（対照） | 1.2 → 1.3 | 0.34 → 0.34 |

- **大画面**：320×180 では平均リングが 1021.1 → 8.9 ms、ビットマップ平均・2×2 SS が 4828.1 → 36.6 ms、TIA が 948.3 → 16.1 ms（各 5 対）。
- **別計測**：同じ倍率・解像度の通常 Mandelbrot・2×2 SS は 4.1 → 4.3 ms（7 対）。SwiftShader の原寸は平均リング 289.8 → 20.7 ms、TIA 268.9 → 21.5 ms（各 3 対）。
- **試作と棄却条件**：まず平均・最遠・TIA の読み戻しを削減し、その後、最近接・最初の捕捉と回転形状に拡張。脱出境界の確認を事前にまとめる試作は、読み戻し削減済みの SwiftShader で平均リング 37.6 → 27.5 ms、平均ビットマップ 97.0 → 67.5 ms。丸めが変わり得る閾値・画像境界、分母の切り替わりでの共有は棄却し、同じ容量の従来転送を確認。GPU 集計の単精度の近似値で従来の結果を置き換えてはいない。
- **実アプリ**：1000×700 のビューポート、Canvas Scale 50%、原寸 290×322。Render time は平均リング 1996 → 41 ms、TIA 1601 → 55 ms（各 5 対）。最初の捕捉は 1867.5 → 37.5 ms（2 対）。全ペアの RGBA が一致し、ホイール後の新旧画像も一致した。
- **画質**：Metal・SwiftShader の各 34 条件、46,547 画素で旧 GPU の RGBA と内部値に一致。固定小数点 CPU との既存差も増えていない。Julia、2×2 / 4×4 SS、10¹⁰⁰ 倍、帯の分割、画像セルと数値閾値、GPU が共有を棄却して全点を読み直す条件を含む。
- **以前のパーマリンク**：10²¹ 倍は 42.4 → 43.1 ms、10³⁸ 倍は 70.1 → 70.0 ms（各 5 対）。GPU 計算はほぼ不変で、実アプリ各 3 対の RGBA は全画素一致。規定の縮小版と両 Worker をローカルで確認（未配信）。Node.js 111 件・Chrome 7 スイートが通過。
- **残課題**：差分が大きい画角、パラボラ・三角形など未対応形状、平均以外のビットマップ、脱出する TIA、特殊関数、全モードでの通常 Mandelbrot 同速は未達。他の実 GPU・OS は未計測。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline 9338e49 --backend native --cases deep-trap-average-history,deep-trap-average-julia-ss2,deep-trap-farthest-history,deep-trap-average-bitmap,deep-trap-nearest-point,deep-trap-capture-first,deep-trap-average-rotated-line,deep-trap-tia-history,deep-trap-standard-control --max-iter 1000 --rounds 9 --warmup 2`。大画面は `--workload 4 --rounds 5`、ソフトウェア GPU は `--backend swift`。生の測定・画像差は[第 10 追試の記録](benchmarks/rendering-deep-trap-sharing-2026-12-22.json)。

## 第 9 追試の変更と検証（基準 `b27ec31`）

- **新しい指定パーマリンク**：`(Re(z) - i*|Im(z)|)^2 + c`、約 1.32874×10³⁸ 倍、2,000 反復、通常配色、脱出半径 4、Smooth ON、SS OFF。1174×936、DPR 1、Canvas Scale 50% の実画面は 377×440。第 8 追試の 10²¹ 倍とは異なる中心・倍率で、入力の固定小数点をそのまま復元した。
- **ボトルネック**：既存の省桁経路の精度範囲を超え、摂動後に全 165,880 画素を 273 ビットの固定小数点 GPU で最初から再計算していた。この場面は画素の CPU 補正ではなく、GPU の長い桁演算が支配的だった。
- **先頭区間の共有**：全画素が同じ折り返し側に留まり、脱出しないことを誤差込みで確認できる区間では、参照の座標差を 2 次まで展開する。今回、GPU は先頭 831 反復を計算済みの状態から、156 ビットで続行した。先頭を省略した分を含む誤差を後半で追い、脱出反復・象限・Smooth を確定できない 316 画素（0.19%）だけを従来の 273 ビットで再計算した。画素の CPU 補正は 0。途中の折り返し側が保証できない区間は共有しない。

Apple M5、Chrome 159.0.8154.113。Metal 原寸はウォームアップ 2 対・計測 9 対。他条件は 5 対。表の完了時間には GPU の読戻しと補正が含まれ、Canvas への合成は含まない。

| 条件 | 描画完了（ms） | GPU 計算（ms） |
| --- | ---: | ---: |
| 新パーマリンク、377×440 | 255.9 → 70.8 | 247.7 → 57.8 |
| 同じ中心・倍率、754×880 | 990.0 → 245.9 | 975.5 → 219.5 |
| 同じ画面の通常 Mandelbrot（対照） | 1.2 → 1.2 | 0.18 → 0.18 |
| 旧パーマリンク、約 1.71×10²¹ 倍（対照） | 40.9 → 40.4 | 34.9 → 34.9 |
| SwiftShader、新パーマリンク | 2162.6 → 747.8 | 2152.3 → 730.7 |

- **実アプリ**：新旧パーマリンクを交互に 9 対開き、初めの 2 対を除く中央値で Render time は 283 → 97 ms、ナビゲーションから最終 Canvas 描画までは 338.0 → 158.5 ms。9 対とも原寸の最終 RGBA 165,880 画素が完全一致。ホイール拡大後も新旧の RGBA と WebGPU 描画を確認。縮小公開版のアプリも同じ原寸画像を描画し、両 Worker の起動を確認した（未配信）。
- **全画素の固定小数点 CPU 参照**：原寸 165,880 画素の脱出反復・象限は、新旧 GPU とも CPU に一致。同じ 733 画素が非脱出。Smooth は Metal で 13 画素、SwiftShader で 6 画素だけ CPU と最大 1 段階の既存差があり、変更後も増えていない。近接ズーム、中心移動、異なる画面サイズ、複数帯、反復上限、Smooth OFF、2×2 SS の対照を含む 9 条件・1,593,287 画素ずつで、Metal・SwiftShader とも旧版と一致。Node.js 回帰 110 件、Chrome 7 スイートを通過。
- **試作**：195 ビットで最初から反復すると約 84% を元の桁数でやり直し、完了時間は 351.5 ms に悪化。先頭共有後は、195 ビットが 99.8 ms、169 ビットが 83.4 ms、156 ビットが 72.0 ms。143 ビットは再計算が 5,763 画素に増えて 77.2 ms だったため採用しなかった（各 5 対）。
- **範囲と残課題**：新経路は元の省桁範囲より深い、初期値が 0 の虚部折り返し二次式の通常配色・SS なしに限定。共有区間や精度の条件を満たさなければ従来の方法を使う。別の式・描画モードへの拡張、通常 Mandelbrot との同速は未達。他の実 GPU・OS は未確認。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline b27ec31 --backend native --cases extreme-fold-permalink,extreme-fold-permalink-mandelbrot,deep-fold-permalink,deep-fold-imag,deep-fold-inside --rounds 9 --warmup 2`。大画面は `--cases extreme-fold-permalink --workload 4 --rounds 5`。SwiftShader は `--backend swift --cases extreme-fold-permalink,deep-fold-permalink --rounds 5 --warmup 2`。固定座標、生のペア測定、差分は[第 9 追試の記録](benchmarks/rendering-extreme-fold-permalink-2026-12-22.json)。[WebGPU 描画診断](http://localhost:3030/test/test.html?suite=gpu-rendering-diagnostics) の `extreme-fold-permalink` からも開ける。

## 第 8 追試の変更と検証（基準 `58b4245`）

- **対象は指定パーマリンクそのもの**。`(Re(z) - i*|Im(z)|)^2 + c`、約 1.71308×10²¹ 倍、1,000 反復、脱出半径 4、通常配色、Smooth ON、SS OFF。中心と倍率は元の固定小数点の整数から復元した。1174×936 のビューポート、DPR 1、Canvas Scale 50% では CSS 377×439.906、描画バッファ 377×440。
- **ボトルネック**：旧版の摂動は画面の多くで参照から離れ、全 165,880 画素を 234 ビットの固定小数点 GPU で再計算した。この条件では変更前後とも CPU の画素補正は 0。CPU は参照軌道 1 本だけを作った。
- **変更**：32,768 画素以上で参照の長い帯は、格子状の 64 標本で先に確認する。全標本で摂動が未確定のときは帯全体の摂動処理を省く。次に 130 ビットの GPU 演算で反復し、座標・複素積の丸め誤差を追って脱出、象限、Smooth を保証できる画素だけ採用。残る画素は元の桁数で再計算する。指定画面では 1,125 画素（0.68%）だけ再計算した。全画面を再投入したときも後続の結果を別画素に上書きしないよう、投入時の並びと補正リストを区別した。

Apple M5、Chrome 159.0.8154.113。Metal の原寸ベンチマークはウォームアップ 2 対・計測 9 対、実アプリは 2 対を除く 7 対の中央値。ベンチマーク完了は読み戻し・補正まで、実アプリの画面完成は Canvas への合成までを含む。

| 条件 | 描画完了（ms） | GPU 計算（ms） |
| --- | ---: | ---: |
| 指定パーマリンク、377×440 | 101.4 → 41.5 | 93.8 → 35.1 |
| 同じ中心・倍率、754×880（5 対） | 373.1 → 148.0 | 360.9 → 135.0 |
| 同じ画面の通常 Mandelbrot（対照） | 1.2 → 1.2 | 0.18 → 0.18 |
| SwiftShader、指定パーマリンク（5 対） | 1001.0 → 563.0 | 991.4 → 553.9 |

- **実アプリ**：Render time は 122 → 66 ms、ナビゲーションから最終 Canvas 描画までは 175.1 → 121.4 ms。新旧 9 対とも最終画像の RGBA 全画素が完全一致。ホイールによる拡大後も WebGPU で描画し、同じ座標の RGBA が一致。縮小・公開用のバンドルと両 Worker でも描画を確認した（未配信）。
- **直接 CPU 参照**：原寸 165,880 画素の反復・象限が、旧版・新版とも固定小数点 CPU に完全一致。非発散は 420 画素で一致。Smooth は Metal の同じ 10 画素、SwiftShader の同じ 3 画素だけで CPU と最大 1 段階の差。いずれも新たな差はない。近接ズーム、中心移動、別解像度、複数帯、反復数、Smooth OFF、2×2 SS を含む 9 条件・1,593,287 画素ずつで、Metal・SwiftShader とも旧 GPU と一致。Node.js 109 件、Chrome 7 スイートも通過。
- **不採用**：130 ビットだけで全画面の摂動を残す案は 48.3 ms。疎な確認を加えた最終版は 41.5 ms。117 ビット版は原寸の画像に差がなかったが、再計算が 12,829 画素となり 44.6 ms。誤差判定を省いて桁数だけを落とす方式は採用しない。
- **範囲と残課題**：省桁は必要精度 70〜95 ビット、128 反復以上、脱出半径 2 以上、初期値 0 の通常配色・虚部折り返し二次式・SS なしに限定。濃い再計算がない画角や、Julia・軌道配色・他式・他倍率には適用していない。同じ座標の通常 Mandelbrot との速度差は残り、他の実 GPU・OS は未計測。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline 58b4245 --backend native --cases deep-fold-permalink,deep-fold-permalink-mandelbrot,deep-fold-imag,deep-fold-inside --max-iter 1000 --rounds 9 --warmup 2`。SwiftShader は `--backend swift --cases deep-fold-permalink --rounds 5 --warmup 2`、大画面は `--workload 4 --rounds 5`。生のペア結果・整数座標・画像差は[第 8 追試の記録](benchmarks/rendering-deep-fold-permalink-2026-12-22.json)。[WebGPU 描画診断](http://localhost:3030/test/test.html?suite=gpu-rendering-diagnostics) の `deep-fold-permalink` からも同じ中心・倍率を開ける。

## 第 7 追試の変更と検証（基準 `5d765e0`）

- **高倍率の Orbit Period**：GPU は引き続き全反復の脱出・誤差を確認し、CPU には周期判定で使う末尾最大 192 点だけを転送する。参照が脱出した場合は終点のみ。さらに参照の末尾について、最短周期が成立する余裕と、短い周期が不成立になる余裕を求める。全候補が不成立なら、各候補が不成立になる余裕を求める。GPU が各標本の差分をこの範囲内と確認したときだけ周期を共有する。閾値に近い軌道や保証できない標本は従来の個別判定・CPU 補正に戻す。
- **高倍率の Orbit Trap・指定反復**：捕捉の指定点までと通常配色用の脱出終点だけを転送。CPU は捕捉点までは脱出だけを確認し、指定点の距離・UV を既存処理で一度評価する。指定点より前に脱出した場合は従来どおり。捕捉点そのもので脱出する場合はその点を記録する。平均・TIA など全軌道が要る配色や Buddhabrot の密度は転送を削らない。

Apple M5、Chrome 159.0.8154.110 / Metal。10¹³ 倍、最大 1,000 反復、ウォームアップ 2 対・計測 7 対の中央値。全体時間は読み戻しと CPU 処理を含み、Canvas 合成は含まない。周期は 160×120、指定反復は 160×90。

| 対象 | 描画完了（ms） | GPU 計算（ms） |
| --- | ---: | ---: |
| 周期・可変遅延 | 263.6 → 8.1 | 14.6 → 6.4 |
| 周期・Julia、2×2 SS | 1036.3 → 20.1 | 61.6 → 15.9 |
| 周期・Sine | 272.9 → 28.2 | 11.6 → 4.6 |
| 周期・可変遅延、末尾転送のみ | 260.3 → 43.0 | 15.7 → 6.7 |
| 指定反復・リング | 256.8 → 11.8 | 10.9 → 4.9 |
| 指定反復・ビットマップ、2×2 SS | 1097.7 → 37.8 | 45.9 → 13.5 |
| 指定反復・Julia、2×2 SS | 1127.3 → 33.2 | 43.0 → 7.7 |
| 最後の反復を指定（対照） | 259.2 → 267.9 | 11.2 → 11.2 |

- **最終反復の対照**：個別の中央値には差があるが、各ペアの時間比の中央値は 2.9% 短縮で、GPU の中央値は両版 11.23 ms。大きな改善や退行は確認していない。
- **転送量**：1,000 回を完走した標本あたり、周期は 8,016 バイトから 1,544 バイト、一括確定時は 8 バイト。指定反復 5 の捕捉は 64 バイト。画素単位の色計算も、決定に使う点だけを読む。
- **大画面**：320×240 の周期は可変遅延が 1039.4 → 10.9 ms、Julia・2×2 SS が 4260.2 → 44.3 ms。320×180 のビットマップ捕捉は 4068.4 → 103.4 ms（各 5 対）。
- **長い履歴**：2,449 反復の周期は 645.2 → 31.4 ms。末尾転送だけでは 642.6 → 72.0 ms（各 5 対）。
- **SwiftShader**：可変遅延の周期は 297.5 → 30.9 ms、ビットマップ捕捉は 1154.1 → 118.4 ms（各 3 対）。他の実 GPU・OS は未確認。
- **画像・密度**：Metal の 28 条件・44,042 画素で旧 GPU と RGBA・周期・トラップ値・密度が一致。閾値近傍、強制個別判定、末尾 192 / 193 点、逃げた反復での捕捉、Julia、1e100 倍、固定シードの Buddhabrot 系を含む。固定小数点 CPU と元から異なる出力は増えていない。
- **SwiftShader の画像**：28 条件・44,042 画素で旧版と一致。
- **実アプリ**：高倍率の周期配色と指定反復をパーマリンクで復元。ホイール操作と捕捉反復の変更後に WebGPU の投入と Canvas の再描画を確認。
- **公開用バンドル**：縮小後のアプリと両 Worker の実行を Chrome で確認。
- **回帰**：Node.js 109 件と Chrome 7 スイート。周期が変わり得る閾値では一括確定できないこと、指定反復で初めて脱出する場合、GPU の読戻し容量を既存テストで確認。
- **試行と残課題**：共通の距離ループで捕捉時に直接終了する試作は、最終反復を取る条件の完了時間が悪化した。反復上限を短くするだけの案でも最終反復の退行が残った。採用版は捕捉前の距離計算を省き、捕捉時は既存の距離・UV 計算を共用した。一括確定できない場合は個別判定が残る。平均トラップなど全軌道が必要な配色、特殊関数と通常配色には今回の高速化を適用していない。全式・全モード・全倍率の通常 Mandelbrot 同速は未達。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline 5d765e0 --backend native --cases deep-tail-period-history,deep-tail-period-julia-ss2,deep-tail-period-sine,deep-tail-period-transfer-only --max-iter 1000 --rounds 7 --warmup 2`。指定反復は `--cases deep-capture-history,deep-capture-history-bitmap,deep-capture-julia-ss2,deep-capture-last`。条件と画像差、途中の試作は[第 7 追試の記録](benchmarks/rendering-deep-orbit-transfer-2026-12-22.json)。

## 第 6 追試の変更と検証（基準 `9378bb7`）

- **高倍率の通常描画・Julia**：長い動的履歴を使うとき、隣り合う 64 レーンの履歴をひとまとめにし、連続する反復でも近い領域を読む。反復数・差分・再開前後の履歴値は変更しない。GPU の末尾グループは実際のレーン数だけを使う。この配置は実 GPU、32,768 画素以上、作業領域 1,024 レーン以上に限定し、2,048 反復以下の private 履歴、小画面と SwiftShader は従来どおり。
- **高倍率の一時バッファ**：出力、読み戻し、参照、履歴を同じデバイス内で短時間だけ再利用する。通常描画・Julia のほか Orbit Trap、Orbit Period、Buddhabrot 系の軌道バッチも同じ枠を使う。同時描画が同じバッファを借りることはない。読み戻しに失敗したバッファや GPU が処理中に中断したバッファは再利用しない。アイドル時の保持はデバイスあたり最大 96 MiB・約 1 秒。リサイズで新しく確保する前に不要な旧バッファを必要に応じて解放する。

Apple M5、Chrome 159.0.8154.110 / Metal。320×180、最大 2,449 反復、ウォームアップ 2 対・計測 7 対の中央値。全体時間には GPU の読み戻し・CPU 補正を含み、Canvas への合成を含まない。

| 対象 | 描画完了（ms） | GPU 計算（ms） |
| --- | ---: | ---: |
| 10⁴⁵ 倍・通常配色の可変遅延 | 24.8 → 21.2 | 20.0 → 18.4 |
| 10⁴⁵ 倍・通常、2×2 SS | 84.7 → 75.3 | 80.6 → 73.4 |
| 10⁴⁵ 倍・Julia、2×2 SS | 84.7 → 75.5 | 80.5 → 73.1 |
| 10⁶ 倍・非線形の可変遅延 | 24.1 → 20.5 | 20.1 → 18.3 |
| 固定小数点補正、2×2 SS（対照） | 7.9 → 7.9 | 2.2 → 2.2 |

- **160×90**：2,449 反復の 10⁴⁵ 倍の可変遅延は 10.8 → 9.0 ms、Julia・2×2 SS は 26.7 → 24.4 ms。GPU の配置は変えておらず、主に確保コストの短縮。既定反復数や軌道配色は差が小さく、深い Anti-Buddhabrot は 2.1 → 2.1 ms。
- **GPU 配置だけの比較**：一時バッファ再利用を固定すると、320×180・2×2 SS の GPU 計算は 32 レーンで 81.1 → 74.6 ms、64 レーンで 80.7 → 73.2 ms、128 レーンで 80.7 → 75.8 ms。160×90 の短縮は画角によって混在したため、従来配置を維持した。
- **SwiftShader**：配置は変更せず再利用のみ。160×90・2,449 反復の可変遅延は 246.0 → 245.3 ms、Julia・2×2 SS は 857.3 → 834.3 ms（3 対）。他の実 GPU・OS は未確認。
- **画像と実アプリ**：Metal・SwiftShader とも各 21 条件・200,468 画素で、旧 GPU の出力および再描画と一致。1e6〜1e350 倍、2,048 / 2,049 回の履歴切り替え、奇数幅と末尾レーン、Julia、終点付き、軌道配色、固定種の Buddhabrot 系を検証。大画面の固定小数点 CPU 参照は 580 標本、差がある 2 標本は両版で同じ。アプリでは高倍率のパーマリンクとホイール後の WebGPU・Canvas 更新、縮小バンドルではアプリと両 Worker の動作を確認。
- **回帰**：Node.js 107 件、Chrome 7 スイート。連続フレームでの確保回数、同時描画の分離、GPU 投入後の Stop、読み戻し失敗からの復帰、リサイズ時の旧バッファ破棄を確認。
- **不採用・残課題**：中程度の private 履歴も storage に移す試作は完了時間が増えた。実部・虚部の読み出しを WGSL 生成時に共用する試作は安定した改善がなかった。最初の描画、CPU の参照準備や軌道配色の補正、特殊関数、全ズーム・全式の通常 Mandelbrot 同速は今回の変更では達成していない。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline 9378bb7 --backend native --cases deep-long-history,deep-long-history-ss2,deep-julia-history-ss2,medium-history,deep-smooth-ss --max-iter 2449 --workload 4 --rounds 7 --warmup 2`。条件・ペアごとの実測・画像差は[第 6 追試の記録](benchmarks/rendering-deep-history-2026-12-22.json)。

## 第 5 追試の変更と検証（基準 `60b59c7`）

- **WebGPU のゼータ関数**：`zeta(c+2)` や `zeta(c*c-3)` のように、定数と画素のパラメーター `c` だけで決まる呼び出しは、元の WGSL 式を一度計算し、軌道の反復で共用する。引数に `z`、反復番号や履歴が入る呼び出しは移動しない。収束式・遅延評価や計算予算を持つフォーム、階乗と混在する式は従来どおり。Orbit Trap は標本ごとに初期化し、脱出と配色の走査で共用する。CPU 側の反復・色・補正条件は変更していない。

Apple M5、Chrome 159.0.8154.110 / Metal。ウォームアップ 2 対、計測 7 対。描画完了の中央値は読み戻しと必要な CPU 補正を含み、Canvas への合成を含まない。通常・Julia は 960×540、Buddhabrot 系は 640×360・10 万サンプル、Orbit Trap は 640×360、Orbit Period は 800×600。

| 対象 | 描画完了（ms） |
| --- | ---: |
| 通常・ゼータ | 17.9 → 2.9 |
| 通常・ゼータ、2×2 SS | 76.2 → 7.9 |
| Julia・ゼータ | 19.5 → 2.8 |
| Buddhabrot・ゼータ | 13.7 → 1.9 |
| Anti-Buddhabrot・ゼータ | 24.7 → 2.5 |
| ビットマップ Orbit Trap・ゼータ、2×2 SS | 34.6 → 9.1 |
| Orbit Period・ゼータ | 94.1 → 94.4 |
| 通常 Mandelbrot（対照） | 1.4 → 1.4 |
| Newton · Zeta Zeros（対象外） | 85.1 → 86.7 |

最大反復は通常・Julia が 384、Buddhabrot 系が 256、トラップと周期が 128。

- **周期**：計算パスは 2.5 → 0.9 ms。補正画素数・判定は変えず、完了時間は CPU 補正に支配される。
- **大画面**：1920×1080 では通常ゼータが 69.7 → 10.7 ms、Julia が 77.3 → 10.2 ms（5 対）。
- **中倍率・極深倍率**：160×90 の 10⁶ 倍では 2.7 → 2.7 ms、10⁴⁵ 倍では 2.4 → 2.5 ms（5 対）。参照軌道や CPU 補正の高速化ではない。
- **SwiftShader**：通常ゼータは 878.7 → 44.3 ms、Julia は 918.3 → 44.3 ms（最大 128 反復、3 対）。他の実機 GPU は未確認。
- **画像**：Metal で通常・Julia、Supersampling、中倍率・深倍率、Orbit Trap 全 6 配色モード、Orbit Period、固定シードの Buddhabrot / Anti-Buddhabrot を含む **35 条件・382,479 画素**。旧 GPU と RGBA、反復・滑らかさ・象限・必要な脱出終点、周期・密度の各配列が一致した。CPU 参照に元からあった差は増えていない。
- **SwiftShader の画像**：35 条件・382,479 画素が旧 GPU の出力配列・RGBA と一致した。
- **実アプリ**：カスタム式をパーマリンクで復元し、通常配色と周期配色でホイール操作後の WebGPU 投入・Canvas 再描画を確認。通常配色の画像が更新され、周期配色は比較範囲で同じ色のまま。
- **不採用**：ゼータ零点 Newton の差分評価を共有する案は 87.9 → 173.6 ms、対数を別 GPU バッファから読む案は 82.9 → 122.3 ms。16 反復を超える画素だけの間接投入は自動再計算・チェックポイント再開ともに短縮しなかった。ワークグループ形状、Bernoulli 項・Bessel 多項式の展開は有意差がない。階乗引数の拡張では脱出終点が変わり、Buddhabrot の RGBA が 27 画素変わったため見送った。
- **残課題**：軌道値ごとにゼータを再評価する Newton は普通の二次式と大きな差が残る。CPU 補正が支配する Orbit Period、参照軌道を失う深い倍率も今回の対象外。新しい最適化は品質を保持できるケースについてのみ行う。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline 60b59c7 --backend native --cases formula-invariant-zeta,formula-invariant-zeta-ss2,julia-invariant-zeta,formula-invariant-zeta-buddha,formula-invariant-zeta-anti-buddha,formula-zeta-newton,mandelbrot-direct --rounds 7 --warmup 2`。トラップと周期は `--cases formula-invariant-zeta-trap,formula-invariant-zeta-period,orbit-trap-bitmap,orbit-period-labels --max-iter 128`。詳細条件・ペアの実測・画像差は[第 5 追試の記録](benchmarks/rendering-invariant-zeta-2026-12-22.json)。

## 第 4 追試の変更と検証（基準 `82d15c8`）

- **カスタム式のビットマップ Orbit Trap**：複数標本の最近接で、トラップと描画の脱出閾値が共通、初期点が脱出円内、自律式かつ収束式ではない場合に両方を同じ走査で計算する。最小距離が 0 になった場合は、同じ軌道の続きで脱出だけ調べる。初期点が外、単一標本、平均や最遠など他のトラップモード、収束式・履歴式、標準二次式の高精度経路は従来どおり。量子化・色の合成順は変更しない。SwiftShader では一本化版が遅くなるため、従来と同じ WGSL を生成する。

Apple M5・Chrome 159.0.8154.110 / Metal。表は 640×360、最大 1000 反復、ウォームアップ 2 対。採用案は 9 対、境界条件のガード後は 7 対、標準二次式の対照は 5 対を計測。中央値は GPU の計算と読み戻しを含む。

| ビットマップ Orbit Trap | 完了（ms） |
| --- | ---: |
| Sine・2×2 SS | 21.5 → 15.9 |
| Exponential・2×2 SS | 31.6 → 21.8 |
| Sine・4×4 SS | 84.5 → 61.0 |
| Julia・Sine・2×2 SS | 3.6 → 2.8 |
| 通常二次式・2×2 SS（対照） | 12.5 → 12.5 |

- **大画面**：1280×720・2×2 SS で Sine が 76.9 → 56.0 ms、Exponential が 101.0 → 74.4 ms（5 対）。 SwiftShader の 640×360・2×2 SS は Sine が 802.2 → 812.4 ms、Exponential が 1015.2 → 1052.4 ms（5 対）。
- **画像**：実 GPU では全 6 モード、Julia、履歴・反復番号依存、4×4 SS、中倍率を含む 24 画面・1,249,395 画素で旧 GPU の RGBA と完全一致し、既存の倍精度 CPU との差も変わらない。 SwiftShader も 24 画面・369,903 画素が旧 GPU と完全一致。 脱出半径が極端に大きい画面と初期点が脱出円外の画面を追加した最終版の 26 条件も一致した。 実アプリでは、パーマリンク復元、ビットマップ選択、ホイールズーム、リセット後の WebGPU 描画と Canvas 更新を確認した。
- **不採用**：Anti-Buddhabrot の固定点で残りの色寄与をまとめる試作は Sine が 8.1 → 9.9 ms。ワークグループ単位の振り分けと、間接投入・脱出長の再利用は今回のカスタム式で明確な短縮がなかった。非脱出を収縮円板で確定する案は Sine、Cosine、Exponential の密度・RGBA を変えた。高倍率二次式の固定小数点 GPU 補正を 4×4 / 8×8 SS に広げる案も、既存の摂動再試行より遅かった。これらの変更は残していない。SwiftShader での一本化も Exponential が 986.9 → 1134.5 ms に退行したため不採用。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline 82d15c8 --backend native --cases sine-trap-bitmap,exponential-trap-bitmap,sine-trap-bitmap-ss4,julia-sine-trap-bitmap,orbit-trap-bitmap --max-iter 1000 --rounds 9 --warmup 2`。大画面は `--workload 4 --rounds 5`。[第 4 追試の記録](benchmarks/rendering-fused-trap-2026-12-22.json)に条件・画像差・不採用の計測を記録した。

## 第 3 追試の変更と検証（基準 `f470548`）

- **三角式の Orbit Period**：実 GPU の非 Julia の Sine、Cosine、Tangent のみ、128 回を過ぎても直近 4 位相のいずれかへ戻りかけている画素は最大 384 回まで続ける。短周期を確定する収縮・脱出条件は変更していない。未確定画素は引き続き CPU で補正する。余分な GPU 時間より CPU 補正の削減が大きい。Exponential、Julia、SwiftShader と深い倍率の判定は従来どおり。
- **Orbit Trap**：距離 0 に達した最近接、最初の捕捉、指定反復の捕捉は、最終値と UV が変わらない時点でトラップの評価を打ち切る。最近接と UV を持たない最遠では、自律式の軌道がビット完全一致した場合も繰り返さない。画像の最遠は同距離の最後の訪問を採用するため、この省略をしない。平均・TIA の軌道は全点を維持する。履歴や反復番号に依存する式では周期を理由に反復を省略しない。標準二次式では上位・下位両成分が一致したときだけ非脱出とし、単一標本で非脱出色が確定した場合はトラップ評価も省く。2×2 SS の色の合成順は従来どおり。

実機は Apple M5、Chrome 159.0.8154.110 / Metal。表は周期 800×600、Orbit Trap 640×360。最大 1000 反復、ウォームアップ 2 対、計測 9 対。完了時間は GPU の計算・読み戻し・必要な CPU 補正を含む。

| ケース | 最大 1000 反復の完了（ms） |
| --- | ---: |
| Sine・周期 | 183.6 → 124.4 |
| Cosine・周期 | 301.7 → 229.8 |
| Tangent・周期 | 180.7 → 151.3 |
| 通常 Mandelbrot・周期（対照） | 19.6 → 19.8 |
| Sine・ビットマップ Orbit Trap / 2×2 SS | 42.8 → 21.6 |
| Exponential・ビットマップ Orbit Trap / 2×2 SS | 56.5 → 30.3 |
| 通常 Mandelbrot・ビットマップ Orbit Trap / 2×2 SS | 17.0 → 12.6 |

- **大画面**：周期 1600×1200 は Sine が 586.9 → 355.2 ms、Cosine が 1183.1 → 789.0 ms。Orbit Trap 1280×720・2×2 SS は Sine が 161.9 → 76.7 ms、Exponential が 213.4 → 101.4 ms（各 5 対）。 SwiftShader のビットマップ Orbit Trap・2×2 SS は Sine が 3679.5 → 882.5 ms、Exponential が 4440.4 → 1099.7 ms（5 対）。
- **画像**：Orbit Trap は 6 モード、Julia、履歴式、中倍率を含む 20 画面・1,139,560 画素で旧 GPU と RGBA 完全一致。倍精度 CPU と旧 GPU にあった色差は増えていない。 周期表示は、画角・SS・反復上限を変えた 9 画面・2,041,369 画素で CPU と旧 GPU の RGBA・周期配列に一致。 Cosine の既定画面の CPU 補正は 72,531 → 51,919 画素。 実アプリで周期配色のホイールズーム、Orbit Trap のパーマリンク復元・ビットマップ選択・ズーム・リセットを確認した。
- **不採用**：隣接点の差から終盤の収縮を直接見積もる版は三角式の補正件数が減らなかった。Exponential でも反復を選択的に延長する版は GPU 時間が 21.9 → 38.8 ms に増え、完了が改善しなかった。Julia の既定条件にも延長の効果はなかった。
- **残課題**：Cosine の CPU 補正残りは主に誤差拡大 24,161 と判定上限 27,719 画素。Exponential はそれぞれ 74,224 と 34,606 画素のまま。次の比較は誤差で落ちた画素と長周期・非周期を分ける。Orbit Trap は配色用と脱出用で同じ軌道を別々に走査するため、精度と停止条件を保った走査の共通化が候補。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline f470548 --backend native --cases custom-period-labels,cosine-period-labels,tangent-period-labels,exponential-period-labels,sine-trap-bitmap,exponential-trap-bitmap,orbit-trap-bitmap --max-iter 1000 --rounds 9 --warmup 2`。大画面は `--workload 4 --rounds 5`。条件と画像差は[第 3 追試の記録](benchmarks/rendering-trap-period-2026-12-22.json)。

## 第 2 追試の変更と検証（基準 `3e2cb7f`）

- **Tricorn**：各サブピクセルが共役になる行を固定小数点 GPU で共用する。Worker が使う倍精度座標も厳密に共役なときだけ補正後の結果をコピーし、丸めで倍精度が異なる行は個別に補正する。非対称 Julia で共役を仮定しない。
- **折り返し二次式・Tricorn**：8 回を過ぎて脱出した画素は、固定小数点の丸めと二乗で拡大する誤差を追い、脱出が明白な場合だけ GPU で確定する。脱出が曖昧な画素と確定できない周期は CPU に残す。通常 Mandelbrot と深い倍率には適用しない。SwiftShader の折り返し式も従来の補正を維持する。
- **Newton（立方根）**：同じプリセット式だけ、最大 48 回の収束判定を GPU に残す。複素微分で誤差を上から追い、誤差込みの残差が閾値を下回ったときだけ周期 0 とする。極や反復上限で確かめられない画素は CPU に戻す。他の収束式、通常配色には適用しない。

Apple M5（Chrome 159.0.8154.110 / Metal）で 800×600、最大 1000 反復、2 ウォームアップ対・9 計測対。時間は読み戻しと CPU 補正を含む中央値。画素数は同じ条件の実測例で、共用して描画しない対称行は数えない。

| ケース | 描画完了（ms） | CPU 補正画素 |
| --- | ---: | ---: |
| Newton（立方根） | 109.7 → 33.8 | 222,969 → 14,480 |
| Tricorn | 58.9 → 38.1 | 36,716 → 3,175 |
| Tricorn・2×2 SS | 172.1 → 103.0 | 38,286 → 5,757 |
| Tricorn・Julia | 33.5 → 11.9 | 7,160 → 0 |
| Burning Ship | 75.6 → 71.5 | 49,750 → 31,879 |
| Burning Ship・2×2 SS | 212.5 → 212.3 | 50,912 → 35,910 |
| 通常 Mandelbrot | 17.9 → 18.3 | — |

- **大画面・別バックエンド**：1600×1200 の実 GPU は Tricorn・2×2 SS が 548.1 → 349.6 ms、Newton が 211.5 → 78.6 ms（5 対）。SwiftShader の同じ小画面では Tricorn が 106.8 → 72.8 ms、Newton が 116.7 → 39.8 ms、Burning Ship が 200.8 → 199.3 ms（5 対）。他の実 GPU・OS は未測定。
- **画像**：正負・部分固定の Julia、Newton の極付近・反復上限 8、Burning Ship と虚部のみ折り返す式を含む 13 画面・3,122,478 画素。全画素の RGBA・周期配列は旧 GPU 版と倍精度 CPU の両方に一致。Newton の極近傍では今回の GPU 判定でもすべて CPU 補正。SwiftShader の 5 画面も両参照と全画素一致。実アプリでは Tricorn、Newton、Burning Ship の周期配色を開き、ホイール操作後も WebGPU の投入と Canvas 更新を確認。画面のラベル有無、Worker 返却、中断は別の回帰テストで扱う。
- **不採用**：固定小数点の完全一致周期スキップは Burning Ship・2×2 SS で 213.9 → 213.5 ms にとどまった。ゼータの対数表は Newton・ゼータ零点で 86.2 → 121.5 ms に退行。Sine / Cosine の周期候補 8 までの拡張と Exponential の誤差追跡半径の拡張は GPU 時間を増やした。折り返し式・Newton の CPU 補正帯の細分化でも実用上の改善は得られなかった。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline 3e2cb7f --backend native --cases newton-period-labels,tricorn-period-labels,tricorn-period-supersampled,julia-tricorn-period-labels,burning-ship-period-labels,burning-ship-period-supersampled,orbit-period-labels --rounds 9 --warmup 2`。大画面は `--workload 4 --rounds 5`。条件と比較の詳細は[第 2 追試の記録](benchmarks/rendering-orbit-period-2026-12-22.json)。

## 第 1 追試の変更と検証（基準 `275ebeb`）

2026-12-22 追試。Orbit Period の Exponential は、誤差の拡大が CPU 補正の主因だった。**補正は 265,278 → 108,858 画素、800×600 の完了時間は 321.5 → 265.6 ms**。同条件の通常 Mandelbrot の周期表示は 19.9 ms。未確定画素を近似で埋めず、CPU 補正は残している。次は末尾が周期 9 以上の軌道と、128 回で判定できない境界を補正理由別に切り分ける。

- **通常配色・Julia**：三角・指数関数を使う自律式だけ、GPU が軌道のチェックポイントとのビット完全一致を毎反復調べる。反復番号・履歴に依存する式、収束式、標準二次式の扱いは変更しない。通常描画の二乗を極形式から積へ広く置き換える試行は、境界の内外が変化したため不採用。
- **Orbit Period**：Exponential の実 2×2 微分を合成し、誤差の向きと二次の剰余を追う。周期 1〜8 は、脱出半径内で一周の写像が縮み、末尾の 3 周までに許容誤差へ収まり、別の短周期と区別できる場合のみ GPU で確定。それ以外は CPU へ戻す。4 式共通で、次の点が誤差込みでも脱出していればその場で確定。特殊化した式の CPU 補正は帯を小分けして待ち時間を抑える。
- **補正の内訳**（Exponential、800×600、最大 1000 反復、SS なし）：変更前は誤差拡大 257,722、128 回の上限 7,526、脱出境界 30。変更後はそれぞれ 74,224、34,606、28。NaN/Inf などは 0。ラベルの有無で同じ。上限を 256 回にする試行では補正件数はさらに減ったが、GPU 時間が増え、完了は速くならなかった。
- **画像**：同じ全画素の CPU 参照に対して Sine、Cosine、Tangent、Exponential、Julia-Sine の RGBA と周期配列が一致。非対称な Julia-Exponential（95×63、2×2 SS、32 回）も一致。深い倍率 3 画面の 7,424 標本は高精度参照と非発散・反復値・象限が一致し、Smooth の最大差は順に 0・0・1。通常配色の Exponential、Julia、SS などを含む 5 画面（各 320×240）は変更前後の合成 RGBA が完全一致。これは CPU との全画素一致を意味しない。例：通常 Exponential、SS なしでは CPU と両 GPU 版の差がともに RGBA 940、内外 132 画素。
- **性能**（Apple M5、macOS arm64、Chrome 159.0.8154.110、Metal、ウォームアップ 2 対）：800×600・1000 反復の通常配色は Sine 5.4 → 3.6 ms、Exponential 11.8 → 9.5 ms。通常 Mandelbrot の同じ直接経路は 1.9 → 1.9 ms。1600×1200 では Sine 12.7 → 9.3 ms、Exponential 18.2 → 14.6 ms。周期表示では Exponential の GPU 計算単体は増えたが、CPU 補正込みの完了は短縮。CPU 参照が必須の境界、特殊関数、履歴式、極深部などに差が残る。
- **高倍率の二次式・2×2 SS**：実 GPU の通常配色で `z² ± k*c`（整数 2 ≤ |k| ≤ 8）には既存の桁配列による GPU 再計算を使える。未確定画素の 4 標本はレーンを分けて評価し、同じ標本順で合成。別参照から f32 の軌道へ継ぐ試作は合成色の差が増えたため不採用。倍率 1e45、`z^2+2*c`、中心 (0,0.5)、160×90、256 反復では **8.6 → 4.9 ms**（11 対）。全 57,600 標本を固定小数点で直接計算した画像に対し、内外と反復数の不一致は 0、象限差は 1 → 0、Smooth は 3 画素で最大差 1、合成 RGBA は両版とも 1 画素差。変更前後の合成 RGBA 差は 0。未確定標本の CPU 呼び出しは 3,520 → 4。
- **機種別の判断**：SwiftShader でも重い行列判定を使う試作は Exponential 周期表示が 419.4 → 702.2 ms と退行した。ソフトウェア GPU には円板の判定と CPU 補正を残し、再計測は 399.6 → 371.0 ms（5 対）。実 GPU での計測は Apple M5 のみ。他 OS・端末で同じ効果は未確認。
- **検証範囲**：通常配色の全 47 プリセット×SS なし・2×2（各 65×47、192 反復、計 94 画面）で、変更前後の反復・象限・Smooth・終点の各チャンネルが完全一致。実 GPU の登録済みベンチマーク 56 条件は全件完走し、後から変更した経路は個別に再計測した。任意式・任意座標・全倍率の同速を示す結果ではない。
- **再現**：`node test/renderPerformanceBenchmark.mjs --baseline 275ebeb --backend native --cases period-size-mandelbrot,period-size-direct,period-size-sine,exponential-direct,orbit-period-labels,exponential-period-labels --rounds 7 --warmup 2`。大きい画面は `--workload 4 --rounds 9`。実 UI の通常倍率では `period-size-direct`（直接二次式）、`period-size-mandelbrot` は専用の摂動経路を同サイズで測る。`test/test.html?suite=gpu-rendering-diagnostics` の `reasons` は Worker 転送前の補正画素数。SS では最初の未確定標本の理由で 1 画素と数える。計測値と設定は[追試の記録](benchmarks/rendering-followup-2026-12-22.json)にまとめた。

## 作業を始めるとき

1. リポジトリ直下で `git status --short --branch` と `git diff --stat` を確認する。最初の記録時の HEAD は `ece12ed` で、描画本体・テストとも未コミットの変更を含む。特に [customQuadraticGpu.mjs](../customQuadraticGpu.mjs) は当時未追跡で、高精度 GPU 描画に必要。別の作業ツリーに移す場合は未追跡ファイルも確認する。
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
| [WebGPU 描画診断](http://localhost:3030/test/test.html?suite=gpu-rendering-diagnostics) | 高倍率 3 画面の標本、実 GPU の高倍率二次式 1 画面全体、14 条件の周期と色、補正画素数。最後に PASS と JSON が出るまで待つ |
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

## 前回の性能計測の再現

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

## 実装の入口と前回の検証候補

| 優先 | 着眼点 | 変更前に見る箇所と検証方法 |
| --- | --- | --- |
| 1 | 周期判定 | [orbitPeriodWebGPU.mjs](../orbitPeriodWebGPU.mjs) の `contractionBound`、`customIteration`、`refineOnCpu`。前回は 4 式で最長 128 回、周期 1〜4 を推定。Exponential の分類結果と今回の周期 1〜8 判定は冒頭を参照。短周期以外も CPU に残る。[orbitPeriod.mjs](../orbitPeriod.mjs) の末尾 3 周の判定と照合する |
| 2 | 特殊関数・通常倍率 | [mandelbrotCustomWebGPU.mjs](../mandelbrotCustomWebGPU.mjs) の出力圧縮、[wgslCompiler.mjs](../wgslCompiler.mjs) の式生成。終点が必要な配色、大きい反復上限、収束式の SS を分けて検証する。Zeta の加算順を変えた試行は画素差が出たため不採用 |
| 3 | 参照軌道からの離脱 | [customDeepZoom.mjs](../customDeepZoom.mjs)、[customDeepWebGPU.mjs](../customDeepWebGPU.mjs)、[customQuadraticGpu.mjs](../customQuadraticGpu.mjs) で参照追加、固定小数点再計算、CPU 補正を区別する。949 bit は CPU 差分の境界。GPU は指数を分離するが、式・メモリ・反復数による制限が残る。二次式の固定小数点再計算は最大 273 小数ビットから余裕 48 ビットを引いた範囲に限る |
| 4 | 自動生成の適用条件 | [customPerturbation.mjs](../customPerturbation.mjs) の `buildBla` は履歴や比較を含む式を除外する。[customLocalModel.mjs](../customLocalModel.mjs) の中心差分モデルは履歴式に使えない。GPU の深い倍率の式判定には最大 100,000 反復の条件もある。`medium-branch,medium-history,medium-zeta` で分岐・履歴・特殊関数を比較する |
| 5 | 軌道を使うモード | [customOrbitGpu.mjs](../customOrbitGpu.mjs)、[orbitTrapBitmapWebGPU.mjs](../orbitTrapBitmapWebGPU.mjs)、[buddhabrotWebGPU.mjs](../buddhabrotWebGPU.mjs)。省略した途中点が配色や密度に必要か確認する。Buddhabrot の周期による早期終了と脱出情報の圧縮は前回の条件で有意な短縮がなく不採用 |

次回の記録には、対象式・座標・解像度・反復数・配色・SS、実際の経路、補正画素数、変更前後の中央値、画像差と未検証の環境を残す。
