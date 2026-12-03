# vMF-CLIP: Learning Hyperspherical Concentrations through Feature Norms

[English](README.md) | 日本語

AAAI 2027 論文 *"vMF-CLIP: Learning Hyperspherical Concentrations through Feature Norms"*（Shota Sato, Hajime Kiyama, Tosho Hirasawa, Mamoru Komachi）のコードです。

vMF-CLIP では、画像とテキストの埋め込みを単位超球面上の von Mises–Fisher（vMF）分布として扱います。
L2 正規化した特徴の向きを平均方向とし、通常の CLIP では捨ててしまう正規化前のノルムを集中度 κ に変換します。
画像とテキストのペアは 2 つの vMF 分布の確率積カーネル（PPK）でスコアを付け、その log-PPK に対して CLIP と同じ双方向の対照学習を行います。
学習された集中度はペアごとの逆温度として働き、学習時には hard negative の勾配を調整し、推論時には検索分布を鋭くします。

## ディレクトリ構成

```
vmf-clip/
├── vMF_CLIP/     # vMF-CLIP の損失を組み込んだ open_clip のフォーク（パッケージ名は vmf_clip）
├── Open_CLIP/    # 手を加えていない open_clip（OpenCLIP ベースラインの学習用）
├── scripts/      # 学習の実行スクリプトと、WIT-EN の評価プールを作るスクリプト
├── reproduce/    # 論文の表・図・付録の結果を出すスクリプト（reproduce/README.ja.md を参照）
├── baselines/    # 付録 H の ProLIP、PCME++、ProbVLM
├── lib/          # reproduce/ から使う内部ライブラリ
├── data/         # データセットの置き場所（data/README.md を参照）
├── results/      # 同梱している小さな集計結果（c0 sweep など）
├── logs/         # 学習結果（チェックポイント）
└── outputs/      # 評価結果
```

vMF-CLIP の損失は `vMF_CLIP/src/vmf_clip/loss.py` にあります（ノルム → c → κ の変換、PPK スコア、対照損失）。
正規化前のノルムは `model.py` から取り出しています。

## インストール

Python 3.10 と CUDA の使える GPU が必要です。

```bash
python -m venv .env && source .env/bin/activate
pip install -r requirements.txt
```

フォークは `PYTHONPATH` 経由で読み込みます。設定は各スクリプトが行うので、手作業で設定する必要はありません。

## データ

| データセット | 用途 | 置き場所 |
|---|---|---|
| CC3M（WebDataset） | 学習、キャリブレーション | `data/cc3m/` |
| COCO val2017 | 評価 | `data/coco/` |
| Flickr30k | 評価 | `data/nlphuji___flickr30k` |
| WIT-EN | 評価 | `data/wit/`（`scripts/build_wit_testset.py` で作成） |

細かい配置と WIT-EN の評価プールについては `data/README.md` を見てください。

## 学習

どの実行も論文と同じ設定です（CC3M、ViT-B/32、AdamW、学習率 5e-4、バッチサイズ 128、30 エポック、1 実行につき GPU 1 枚）。

```bash
cd scripts
./train_paper_models_3seeds.sh        # vMF-CLIP（c0 = 0.3）、seed 0/1/2
./train_openclip_baseline_3seeds.sh   # OpenCLIP ベースライン、seed 0/1/2
cd ..
```

チェックポイントは `logs/<実行名>/checkpoints/epoch_30.pt` に保存されます。
付録でのみ使う実行（ほかのバックボーン、c0 の sweep、NormTemp、バッチサイズ 1024）は [reproduce/README.ja.md](reproduce/README.ja.md#学習) にまとめています。

## 結果の再現

まず共通の前処理（埋め込みのキャッシュ、キャリブレーション用の基準値、ベンチマークの CSV）を一度だけ実行し、あとは見たい表や図のスクリプトを実行します。

```bash
python reproduce/prepare.py
```

| 本文 | スクリプト |
|---|---|
| Table 1（検索性能と集中度の対照実験） | `python reproduce/table1.py` |
| Table 2（データセット別の R@10 と 95% 信頼区間） | `python reproduce/table2_per_dataset.py` |
| Table 3（top-1 検証の AUROC） | `python reproduce/table3.py` |
| Table 4（モダリティ別の分解） | `python reproduce/table4.py` |
| Figure 2（ノルム別の Failure@10 の例） | `python reproduce/figure2.py` |
| Figure 3（κ → η̄ → H → R@10 の連鎖） | `python reproduce/figure3.py` |
| Figure 4（c0 の sweep、ΔR@10） | `python reproduce/figure4.py` |

付録の結果にもすべてスクリプトがあります。
その一覧、キャリブレーションの決まり、環境変数、論文とコードの対応表は [reproduce/README.ja.md](reproduce/README.ja.md) にあります。

## 引用

TBA

## ライセンス

`reproduce/`、`lib/`、`scripts/`、`baselines/` の新しいコードは MIT ライセンスで公開しています（`LICENSE`）。
`vMF_CLIP/` と `Open_CLIP/` は元の open_clip のライセンスのままです（`vMF_CLIP/LICENSE`）。
ベースラインの上流のコードはこのリポジトリには含めていません（`baselines/README.md` を参照）。
`data/` と `results/` は MIT ライセンスの対象外です。詳しくは `data/README.md` を見てください。
