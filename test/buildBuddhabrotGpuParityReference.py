from io import BytesIO
from pathlib import Path
from subprocess import check_output
from tarfile import open as open_tar

# Buddhabrot の GPU 回帰テストで使う過去版の比較元を生成する。
# アプリの動作や配信には不要。生成した比較元は回帰テストの後で削除できる。
root = Path(__file__).resolve().parents[1]
output = root / 'test' / 'fixtures' / 'gpu-prototypes'
# 現在と同じ標本列を使い始めた版。それより前の版は別の軌道を描くので、密度を比べられない。
REVISION = '7e93f26'

names = check_output(['git', 'ls-tree', '--name-only', REVISION], cwd=root, text=True).splitlines()
modules = [name for name in names if name.endswith(('.mjs', '.js'))]
archive = check_output(['git', 'archive', '--format=tar', REVISION, *modules], cwd=root)
output.mkdir(parents=True, exist_ok=False)
# 描画処理が読み込むファイルも同じ版にそろえ、その後の変更で比較元が動かなくなることを防ぐ。
with open_tar(fileobj=BytesIO(archive)) as tar:
    for name in modules:
        (output / name).write_bytes(tar.extractfile(name).read())
(output / 'parity-reference.mjs').write_text("export { BuddhabrotWebGPU } from './buddhabrotWebGPU.mjs'\n")
print(output / 'parity-reference.mjs')
