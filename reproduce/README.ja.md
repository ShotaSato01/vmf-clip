# 論文の再現：詳細

[English](README.md) | 日本語

論文と付録の結果を出すための学習とスクリプトを、すべてここにまとめています。
インストール、データ、本文の表と図については、トップの [README](../README.ja.md) を見てください。
学習コマンド（`cd scripts` から `cd ..` まで）は `scripts/` で、それ以外はすべてリポジトリの直下で実行します。

## 学習

特に断りがなければ、どの実行も同じ設定です。CC3M、AdamW、学習率 5e-4、weight decay 0.1、バッチサイズ 128、cosine スケジュール、warmup 10,000 ステップ、30 エポック、1 実行につき GPU 1 枚。
`MODEL` を指定しなければ ViT-B/32 を使います。
実行スクリプトは毎エポックのチェックポイントを保存します（`--save-frequency 1`）。付録 F ではこれが必要です。

```bash
cd scripts

# 本文：vMF-CLIP（c0 = 0.3）と OpenCLIP ベースライン、seed 0/1/2
./train_paper_models_3seeds.sh
./train_openclip_baseline_3seeds.sh

# Table 1・付録 C：大きいバックボーン（各 1 seed）
MODEL=ViT-B-16 TARGET_CONFIDENCE=0.3 SEED=0 ./train_vmf_clip.sh
MODEL=ViT-B-16 SEEDS="0" ./train_openclip_baseline_3seeds.sh
MODEL=ViT-L-14 TARGET_CONFIDENCE=0.3 SEED=0 ./train_vmf_clip.sh
MODEL=ViT-L-14 SEEDS="0" ./train_openclip_baseline_3seeds.sh

# Figure 4・付録 D：(c_i, c_t) ∈ {0.1,0.3,0.5,0.7,0.9}^2 の 5×5 sweep
./train_ci_ct_grid.sh

# Table 1・付録 G：NormTemp ベースライン（ノルムで cosine をスケールするだけのもの、seed 0/1/2）
NORMTEMP=1 SEED=0 ./train_vmf_clip.sh
NORMTEMP=1 SEED=1 ./train_vmf_clip.sh
NORMTEMP=1 SEED=2 ./train_vmf_clip.sh

# 付録 C：バッチサイズ 1024（seed 0、学習率 5e-4 と 1.4e-3、両モデル）
./train_batch1024.sh

cd ..
```

付録 H の確率的ベースライン（ProLIP、PCME++、ProbVLM）には別の実行スクリプトがあります。[baselines/README.md](../baselines/README.md) を見てください。

実行名は `vmf_clip_vit_b32_cc3m_c03_seed{S}`、`openclip_vit_b32_cc3m_baseline_seed{S}`、`vmf_clip_vit_b16_cc3m_c03_seed0`、`vmf_clip_vit_b32_cc3m_ciXX_ctYY_seed0`、`normtemp_vit_b32_cc3m_c03_seed{S}` などです。
評価スクリプトはこの名前を前提にしています。パスはすべて、後述の環境変数で変えられます。

**OpenCLIP ベースライン**：フォーク側の損失は PPK の目的関数なので、ベースラインは `Open_CLIP/` にある元の open_clip で学習する必要があります（実行スクリプトは標準でそうしています）。
評価では、どちらのチェックポイントもフォークから読み込みます。モデルの構造は同じです。

**Figure 2・付録 A のチェックポイント**：`reproduce/figure2.py` と `reproduce/appendix_a.py` は、OpenCLIP の 1 回分の学習結果 `logs/Open_CLIP_shared_baseline/checkpoints/epoch_30.pt` を使います。
これは 3 seed の実験とは別に、同じ設定（seed 0）で学習したものです。
GPU での学習にはビット単位の再現性がないため、学習し直すと統計的な傾向は再現できますが、重みそのものは一致しません。

## 共通の前処理

```bash
python reproduce/prepare.py
```

埋め込みのキャッシュ、キャリブレーション用の基準値、ベンチマークの CSV を作ります。すでに出力があるステップは飛ばします。

**キャリブレーション**：評価時の基準ノルム n̄（つまりすべての κ）は、seed とモダリティごとに、学習に使っていない CC3M の検証データ 12,000 ペアでの平均に固定しています。この平均は、学習済みのエンコーダで一度だけ計算します。
報告している結果には、テストデータから計算した統計量は一切使っていません。
`prepare.py` はこの基準値を `results/calibration/cc3m_norms_{openclip,vmf}_seed{N}.json` に書き出します。
ファイル名やディレクトリ名に含まれる `train_calib` は、このやり方を指しています。
同じスクリプトで、評価セットごとにキャリブレーションした場合（`calib_source = eval`）も計算し、論文で述べている頑健性を確かめています。

## スクリプト

計算の重い段階があるスクリプトは、その出力を保存しておき、次からは計算を飛ばします（`--force` で計算し直します）。

### 本文

| 図表 | スクリプト |
|---|---|
| Table 1（検索性能と集中度の対照実験） | `table1.py`。NormTemp の行は `appendix_g.py`、ViT-B/16 と ViT-L/14 の欄は `appendix_c.py` |
| Table 2（データセット別の R@10、Δ と 95% 信頼区間） | `table2_per_dataset.py` |
| Table 3（top-1 検証の AUROC） | `table3.py` |
| Table 4（モダリティ別の分解） | `table4.py` |
| Figure 1 | 手描きの図なのでスクリプトはありません |
| Figure 2（ノルムが最も低い・高い Failure@10 の例） | `figure2.py` |
| Figure 3（κ → η̄_q → H → R@10 の連鎖。クエリごとに dH/dη̄_q < 0 も確認） | `figure3.py` |
| Figure 4（c0 の sweep、OpenCLIP との ΔR@10） | `figure4.py`（付録 D の結果を使います） |

### 付録

| 節 | 結果 | スクリプト | 必要なもの |
|---|---|---|---|
| A | ノルムの十分位ごとの失敗の深刻度 | `appendix_a.py` | Figure 2 のチェックポイント |
| A | ノルムとの等価性と probe | `appendix_a_probes.py` | キャッシュ |
| A | 集中度と実際のばらつき | `appendix_a_dispersion.py [--skip-aug]` | データ拡張の処理に GPU が必要 |
| B | r_d(κ(c0)) の表と、実際の類似度での条件の確認 | `appendix_b.py [--run-extremes]` | キャッシュ |
| B | 検索エントロピーへの介入（λ の sweep） | `appendix_b_entropy_interventions.py` | キャッシュ |
| C | ViT-B/16、ViT-L/14 | `appendix_c.py --openclip-ckpt ... --vmf-ckpt ... --tag vit_b16` | バックボーンの学習結果 |
| C | ゼロショット分類 | `appendix_c_zeroshot.py` | GPU。データセットは torchvision が自動でダウンロード |
| C | 大きいバッチでの学習 | `appendix_c_batch1024.py` | バッチサイズ 1024 の学習結果 |
| D | c_i × c_t の sweep（ヒートマップと領域ごとの分析） | `appendix_d.py [--run-grid]` | sweep の学習結果 |
| E | データセット別の R@1/5/10 と検証の表 | `appendix_e.py` | キャッシュ |
| E | 統計的有意性（paired bootstrap） | `table2_per_dataset.py` | キャッシュ |
| F | 学習中の温度 | `appendix_f.py` | 毎エポックのチェックポイント |
| F | 集中度ごとの学習の進み方（表と図） | `appendix_f_dynamics.py` | 毎エポックのチェックポイント。reliability の図を作るには、先に `appendix_h_calibration.py` を実行 |
| G | NormTemp ベースライン | `appendix_g.py` | NormTemp の学習結果 |
| H | pair η による追加の予測力 | `appendix_h.py` | キャッシュ |
| H | 確率的ベースライン | `appendix_h_prob_baselines.py` | [baselines/](../baselines/README.md) の結果 |
| H | vMF-CLIP への MC Dropout の適用 | `appendix_h_mcdropout_vmf.py` | GPU、1 seed あたり約 25 分 |
| H | キャリブレーションと selective prediction | `appendix_h_calibration.py` | キャッシュ |
| H | 誤りの分解 | `appendix_h_error_decomposition.py` | キャッシュ |

「キャッシュ」は `prepare.py` の出力のことです。キャッシュだけで動くスクリプトは CPU で実行できます。

## 論文とコードの対応

| 論文 | コード |
|---|---|
| 正規化前のノルム n | `vMF_CLIP/src/vmf_clip/model.py`：`out_dict["image_norm"/"text_norm"]` |
| c = c0·r/(c0·r+(1−c0))、r = n/n̄ | `loss.py: norm_to_confidence`。同値な式 c = n/(n+β)、β = n̄(1−c0)/c0 の形で実装。n̄ は学習中はバッチ平均ノルムの EMA、評価時は CC3M で計算した固定値 |
| κ = c(d−c²)/(1−c²) | `loss.py: confidence_to_kappa`。評価側は `lib/table1_ablation.py: norm_to_kappa` |
| log C_d(κ) の近似 | `loss.py: log_c_vmf_approx` |
| PPK スコア | `loss.py: ppk_vmf_logits` |
| 対照学習の目的関数 | `loss.py: ClipLoss.forward` |
| ペアの感度 η | `lib/train_calib/recompute_train_calib_from_cache.py: pair_eta_approx` |
| Φ | `lib/table2_confidence_core.py: pair_phi` と `lib/rfunc.py` |
| エントロピーの微分の符号の確認 | `reproduce/figure3.py` |

`vmf_clip_train/params.py` に追加した学習のオプション：`--target-confidence`（c0、既定値 0.3）、`--image-target-confidence` / `--text-target-confidence`（sweep 用）、`--beta-ema-decay`（0.99）、`--kappa-max`（1e4）。

## open_clip のフォーク

`vMF_CLIP/` は [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip)（`main`、`4.0.0.dev0`）をフォークして、`src/` と `LICENSE` だけを残したものです。
pip で入れた `open_clip` と競合しないように、パッケージ名を `open_clip` → `vmf_clip`、`open_clip_train` → `vmf_clip_train` に変えています。
import 行を除くと、元のコードと違うのは `src/vmf_clip/{loss.py, model.py, factory.py, task/clip_task.py}` と `src/vmf_clip_train/params.py` の 5 ファイルだけです。次のコマンドで確かめられます。

```bash
R='^[[:space:]]*\(from\|import\) '
diff -rq -I "$R" Open_CLIP/src/open_clip       vMF_CLIP/src/vmf_clip
diff -rq -I "$R" Open_CLIP/src/open_clip_train vMF_CLIP/src/vmf_clip_train
```

## 環境変数

| 変数 | 意味 | 既定値 |
|---|---|---|
| `VMF_CLIP_DATA_ROOT` | データセットの置き場所 | `<repo>/data` |
| `VMF_CLIP_RESULTS_DIR` | train-calib 系スクリプトの出力先 | `<repo>/outputs/train_calib` |
| `VMF_CLIP_FIGURES_DIR` | 図の出力先 | `<repo>/outputs/figures` |
| `VMF_CLIP_CACHE_DIR` | 埋め込みのキャッシュ | `<repo>/outputs/table2_confidence/embedding_cache` |
| `VMF_CLIP_SEED_CKPT` | vMF-CLIP のチェックポイント（`{seed}` を含むテンプレート） | `<repo>/logs/vmf_clip_vit_b32_cc3m_c03_seed{seed}/checkpoints/epoch_30.pt` |
| `VMF_CLIP_OPENCLIP_SEED_CKPT` | OpenCLIP のチェックポイント（`{seed}` を含むテンプレート） | `<repo>/logs/openclip_vit_b32_cc3m_baseline_seed{seed}/checkpoints/epoch_30.pt` |
| `VMF_CLIP_OPENCLIP_CKPT` | `figure2.py` のチェックポイント（`appendix_a.py` では `--model-path`） | `<repo>/logs/Open_CLIP_shared_baseline/checkpoints/epoch_30.pt` |
| `VMF_CLIP_NORMTEMP_SEED_CKPT` | NormTemp のチェックポイント | `<repo>/logs/normtemp_vit_b32_cc3m_c03_seed{seed}/checkpoints/epoch_30.pt` |
| `VMF_CLIP_SEED_RUN` / `VMF_CLIP_OPENCLIP_SEED_RUN` | 毎エポックのチェックポイントがある実行ディレクトリ（付録 F） | `<repo>/logs/<既定の実行名>` |
| `VMF_CLIP_BS1024_LOGS_DIR` | バッチサイズ 1024 の学習結果の置き場所 | `<repo>/logs` |
| `VMF_CLIP_RELIABILITY_CSV` | `appendix_f_dynamics.py` が読む reliability のデータ | `appendix_h_calibration.py` の出力 |
| `VMF_CLIP_PROB_BASELINES_DIR` | 確率的ベースラインの結果 | `<repo>/outputs/prob_baselines` |
| `VMF_CLIP_PROLIP_SEED_CKPT` | ProLIP のチェックポイント | `baselines/prolip/README.md` を参照 |
| `VMF_CLIP_DEVICE` | ベースラインのスクリプトで使うデバイス | 利用可能なら `cuda` |
| `VMF_CLIP_C0` | 評価時の c0（設定できるスクリプトのみ） | `0.3` |
| `DATA_DIR`、`LOGS_DIR`、`GPUS`、`SEED`、`MODEL` など | 学習スクリプトの設定 | 各スクリプトの冒頭を参照 |
