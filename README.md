# Introduction to Heuristics Contest NN solution

Introduction to Heuristics Contest向けの、教師データ生成、学習、評価、C++提出コード生成をまとめたリポジトリです。解法の説明は記事を参照してください。

## 必要環境

- Python 3.12
- RustとCargo
- C++23に対応したg++
- curl
- unzip
- PyTorch 2.8.0
- CUDA GPU。CPUでも実行できますが、学習には時間がかかります

## セットアップ

```bash
git clone https://github.com/thun-c/intro-heuristics-nn-solution.git
cd intro-heuristics-nn-solution
curl -L https://img.atcoder.jp/intro-heuristics/tools.zip -o tools.zip
unzip tools.zip
rm tools.zip
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
pytest
```

`python -m pip install -e ".[dev]"`を実行すると、仮想環境の`.venv/bin/`に`ih-generate`、`ih-train`、`ih-evaluate`、`ih-export`が作られます。仮想環境を有効化している間は、`./`や`.venv/bin/`を付けずに実行できます。

## コマンド

どのコマンドでも、`-h`または`--help`を付けるとオプション一覧を表示できます。表で「必須」としたオプションにはデフォルト値がありません。

### `ih-generate`

コンテスト入力を生成します。`--kind train`では各入力に対して教師探索を実行し、学習用データも生成します。`--kind selection`ではcheckpointの選択や評価に使う、教師行動を含まない入力を生成します。

| オプション | 意味 | デフォルト値 |
|---|---|---|
| `--config PATH` | データ数、seed、教師探索反復数、並列数などを記載した設定ファイル | 必須 |
| `--output PATH` | 生成した入力、学習データ、`manifest.json`などの保存先 | 必須 |
| `--kind train\|selection` | `train`は教師付き学習データ、`selection`は評価用入力を生成 | `train` |
| `--smoke` | 入力数を最大4件にし、`train`の教師探索を20,000反復へ減らす | 無効 |

### `ih-train`

教師付き学習データでNNを学習し、未使用のselection入力に対する貪欲スコアが最も高いcheckpointを保存します。主な生成物は`best.pt`、各epochの結果を記録した`metrics.jsonl`、完了情報を記録した`completed.json`です。

| オプション | 意味 | デフォルト値 |
|---|---|---|
| `--config PATH` | 学習条件を記載した設定ファイル | 必須 |
| `--data PATH` | `ih-generate --kind train`で作った学習データ | 必須 |
| `--selection-data PATH` | `ih-generate --kind selection`で作った評価用入力 | 必須 |
| `--run-dir PATH` | checkpoint、学習履歴、固定した設定の保存先 | 必須 |
| `--device cpu\|cuda` | 学習に使うdevice | 設定ファイルの`training.device` |
| `--max-epochs N` | 設定ファイルのepoch数を上限`N`へ減らす | 指定なし。設定ファイルの`training.epochs`を使用 |

### `ih-evaluate`

学習済みcheckpointを指定したビーム幅で評価し、各入力のスコアと平均スコアをJSONへ保存します。ビーム幅1は貪欲法です。

| オプション | 意味 | デフォルト値 |
|---|---|---|
| `--checkpoint PATH` | 評価するcheckpoint | 必須 |
| `--data PATH` | `ih-generate --kind selection`で作った評価用入力 | 必須 |
| `--output PATH` | 評価結果JSONの保存先 | 必須 |
| `--beam-sizes N [N ...]` | 評価するビーム幅。空白区切りで複数指定可能 | `1 104` |
| `--device cpu\|cuda` | 推論に使うdevice | `cpu` |

### `ih-export`

学習済みcheckpointをAOTI形式へ変換し、NNのデータを埋め込んだ単一のC++提出コードを生成します。既定では生成したC++のcompileまで実行します。

| オプション | 意味 | デフォルト値 |
|---|---|---|
| `--checkpoint PATH` | C++へ埋め込むcheckpoint | 必須 |
| `--output PATH` | 生成するC++ sourceの保存先 | 必須 |
| `--work-dir PATH` | AOTI package、metadata、compile結果などの作業用ディレクトリ | 必須 |
| `--template PATH` | 埋め込み先となるC++ template | `templates/submission.cpp.in` |
| `--expected-checkpoint-sha256 HASH` | checkpointのSHA-256が指定値と一致することを生成前に確認 | 指定なし |
| `--aoti-dir PATH` | 新しくAOTI変換せず、`PATH/f.pt2`と`PATH/g.pt2`を使用 | 指定なし。checkpointから生成 |
| `--skip-compile` | 生成後のC++ compileを省略 | 無効 |

## smoke test

最初は4入力、教師探索20,000反復、CPU学習1 epochで一連の処理を確認します。この設定では提出用の重みは作れません。

```bash
ih-generate --config configs/small.json --output data/smoke_train \
  --kind train --smoke
ih-generate --config configs/small.json --output data/smoke_selection \
  --kind selection --smoke
ih-train --config configs/small.json \
  --data data/smoke_train --selection-data data/smoke_selection \
  --run-dir runs/smoke --device cpu --max-epochs 1
ih-evaluate --checkpoint runs/smoke/best.pt \
  --data data/smoke_selection --output artifacts/smoke_eval.json \
  --beam-sizes 1 --device cpu
```

## 128入力で試す

`configs/small.json`は入力数だけを128へ減らし、教師seed、教師探索反復数、epoch、loss、augmentationを最終条件と同じにしています。教師探索は1入力につき2回、それぞれ298,529,882反復するため、smoke testより大幅に時間がかかります。

```bash
ih-generate --config configs/small.json --output data/train128 --kind train
ih-generate --config configs/small.json --output data/selection128 --kind selection
ih-train --config configs/small.json \
  --data data/train128 --selection-data data/selection128 \
  --run-dir runs/train128
ih-evaluate --checkpoint runs/train128/best.pt \
  --data data/selection128 --output artifacts/train128_eval.json \
  --beam-sizes 1 96 --device cuda
```

GPUを使わない場合は、`ih-train`へ`--device cpu`を追加し、`ih-evaluate`の`--device cuda`を`--device cpu`へ変更してください。

## 最終条件を再現する

`configs/final_65536.json`は、65,536入力、各入力2教師、学習120 epochの最終条件です。教師データ生成には非常に長いCPU時間が必要です。`dataset.workers`は同時実行数だけを変えるため、手元のCPUに合わせて減らしても生成結果は変わりません。

```bash
ih-generate --config configs/final_65536.json \
  --output data/train65536 --kind train
ih-generate --config configs/final_65536.json \
  --output data/selection128 --kind selection
ih-train --config configs/final_65536.json \
  --data data/train65536 --selection-data data/selection128 \
  --run-dir runs/train65536
```

最終学習済みcheckpointは`checkpoints/final_seed0.pt`にも収録しています。

## checkpointから提出コードを作る

収録済みcheckpointから提出コードを再生成する場合は、PyTorchのCPU wheelを使う専用環境を作ります。

```bash
bash scripts/setup_export_env.sh
source .venv-export/bin/activate
ih-export \
  --checkpoint checkpoints/final_seed0.pt \
  --expected-checkpoint-sha256 812a72817032dbf8ad98222528677a4e6439ec756a916618860102af51906a16 \
  --work-dir artifacts/final_export \
  --output submissions/final_beam104.cpp
```

`setup_export_env.sh`にコマンドライン引数はありません。`bash`の直後にある`scripts/setup_export_env.sh`は引数ではなく、実行するscriptのパスです。このscriptは`.venv-export`を作り、PyTorch 2.8.0のCPU wheel、NumPy 2.5.1、このリポジトリのPython packageをinstallします。

使用するPythonは環境変数`PYTHON_BIN`で変更できます。デフォルト値は`python3.12`です。

```bash
PYTHON_BIN=/path/to/python3.12 bash scripts/setup_export_env.sh
```

続く`ih-export`は、checkpointの検査、AOTI変換、圧縮、C++への埋め込み、C++ compileまで実行します。生成後にC++を手修正する工程はありません。

バイト単位の一致を確認した環境は、Ubuntu 24.04.3、Python 3.12.3、PyTorch 2.8.0+cpu、NumPy 2.5.1、g++ 13.3.0、GNU Binutils 2.42です。OSやcompilerが異なる場合、AOTI package内のbinaryが変化するため、generatorは最終提出コードとの不一致を検出して停止します。

収録済みの最終提出コードは`submissions/final_beam104.cpp`、埋め込み前の読みやすいtemplateは`templates/submission.cpp.in`です。
