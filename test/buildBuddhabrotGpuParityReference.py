from pathlib import Path
from subprocess import check_output

# Buddhabrot の GPU 回帰テストで使う過去版の比較元を生成する。
# アプリの動作や配信には不要。生成した比較元は回帰テストの後で削除できる。
root = Path(__file__).resolve().parents[1]
output = root / 'test' / 'fixtures' / 'gpu-prototypes'
output.mkdir(parents=True, exist_ok=False)

def renderer_at(revision):
    source = check_output(['git', 'show', f'{revision}:buddhabrotWebGPU.mjs'], cwd=root, text=True)
    return source.replace("from './", "from '../../../").replace("import('./", "import('../../../")

# 途中描画を追加する直前の版と最終画像を比較する。比較元にも現在の座標変換を適用する。
parity_reference = renderer_at('90748b1')
parity_reference = parity_reference.replace(
    'vec2<f32>(u.samplingCenterX, u.samplingCenterY) + radius * vec2<f32>(cos(angle), sin(angle))',
    'vec2<f32>(u.samplingCenterX + radius * cos(angle), u.samplingCenterY - radius * sin(angle))',
)
parity_reference = parity_reference.replace(
    '(rpy - halfH) * invDenom_local + u.samplingCenterY',
    'u.samplingCenterY - (rpy - halfH) * invDenom_local',
)
parity_reference = parity_reference.replace(
    '((${displayCoordinates.imag}) - u.centerY)', '(u.centerY - (${displayCoordinates.imag}))',
)
parity_reference = parity_reference.replace('params.center?.y ?? 0.0', '0 - (params.center?.y ?? 0)')
parity_reference = parity_reference.replace('samplingCenter?.y ?? 0.0', '0 - (samplingCenter?.y ?? 0)')
(output / 'parity-reference.mjs').write_text(parity_reference)
print(output / "parity-reference.mjs")
