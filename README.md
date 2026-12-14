# p2shogi v9

やねうら王をベースにした将棋の思考エンジン (USI) です。評価関数は独自の NNUE (p2nnue) を使います。

USI では `id name p2shogi v9` / `id author pekoshi` と名乗ります。

## ダウンロード

| ファイル | 中身 |
|---|---|
| [p2shogi_v9_windows_avx2.zip](https://github.com/pekoshi/p2shogi/releases/download/v9/p2shogi_v9_windows_avx2.zip) (約 200MB) | エンジン本体 (`p2shogi_v9.exe` と `eval/` 一式)。展開してそのまま使えます |
| [top3q-102_f32_checkpoint.zip](https://github.com/pekoshi/p2shogi/releases/download/top3q-102/top3q-102_f32_checkpoint.zip) (約 1.0GB) | 学習の出発点の checkpoint (追試・学習用) |

リリースの一覧: https://github.com/pekoshi/p2shogi/releases (各リリースに SHA-256 も置いています)

## 特徴

- 評価関数 p2nnue: HalfKA_hm + 利き (threat) 入力 + 玉周りの補助入力 (KH)、LayerStack 8 本、L1 1024。
- 序盤専用の評価関数 OPN (進行度 bucket 0 だけを担当)。
- 探索パラメータは SPSA で調整し、エンジンの既定値に焼き込み済みです。対局時に探索の option を指定する必要はありません。
- 千日手の評価値 (`DrawValueBlack` / `DrawValueWhite`) の既定は -2 / -2 (中立) です。

## 棋力の目安

- floodgate (`p2shogi_v9_nobook_nnue_i7700_4T`、定跡なし、Core i7-7700 の 4 スレッド): 2026-11-23 時点でレート 4248。
- やねうら王系の強豪エンジンとの同ノード比較では、まだ互角に届いていません。

## 使い方

[v9 のリリース](https://github.com/pekoshi/p2shogi/releases/tag/v9) の zip を展開すると、次の構成になります。

```
p2shogi_v9/
  p2shogi_v9.exe
  eval/
    nn.bin        本体の評価関数
    opn.bin       序盤用の評価関数
    kh.bin        玉周りの補助入力の表
    kh.bin.json   kh.bin の付属情報 (kh.bin と一緒に置く)
    progress.bin  進行度 (LayerStack の bucket 選択に使う)
```

将棋所や ShogiGUI などに `p2shogi_v9.exe` を登録してください。`eval` フォルダが exe と同じ場所にあれば、追加の設定は不要です。

- `Threads` の既定は 4、定跡は既定で使いません。
- 動作には AVX2 対応の CPU が必要です。

## よく聞かれる設定

### 定跡を使う

既定では定跡を使いません (`USI_OwnBook` = false)。定跡を使うときは、次の option を設定してください。`BookFile2` / `BookFile3` 以外は、やねうら王と同じ option です。

| option | 既定値 | 説明 |
|---|---|---|
| `USI_OwnBook` | false | true にすると、エンジン側の定跡を使います。 |
| `BookDir` | book | 定跡ファイルを置くフォルダです。exe からの相対パスか、絶対パスで指定します。 |
| `BookFile` | standard_book.db | `BookDir` の中の定跡ファイル名を選びます (一覧から選ぶ形式)。やねうら王形式の `user_book1.db` などを置いて選んでください。 |
| `BookFile2` / `BookFile3` | (空) | 1 本目で見つからなかったときに引く 2 本目・3 本目の定跡です。こちらはファイルのパスを直接書けます。空なら使いません。 |
| `BookMoves` | 16 | 何手目まで定跡を使うかです。 |
| `BookEvalDiff` | 30 | 定跡の候補のうち、最善の手との評価値の差がこの範囲の手からも選びます。0 なら最善の手だけを指します。 |
| `BookDepthLimit` | 16 | 定跡に登録された探索深さがこれより浅い手は使いません。深さを記録していない定跡 (ペタショック形式など) では 0 にしてください。 |
| `BookOnTheFly` | false | true にすると、定跡を一度にメモリへ読まず、必要なときにファイルから読みます。大きな定跡で起動を速くしたいときに使います。 |

例 (エンジンの exe と同じ場所の `book` フォルダに `user_book1.db` を置いた場合):

```
USI_OwnBook   = true
BookDir       = book
BookFile      = user_book1.db
BookMoves     = 40
```

### 千日手の扱い (千日手を打開するか)

千日手をどのくらい嫌うかは、`DrawValueBlack` と `DrawValueWhite` で決めます。どちらもやねうら王と同じ option で、使い方も同じです (dlshogi 系のエンジンにも同じ名前の option がありますが、0〜1000 の勝率で指定するもので意味が違います)。

| option | 既定値 | 説明 |
|---|---|---|
| `DrawValueBlack` | -2 | エンジンが**先手**のとき、千日手を何点とみなすか (エンジン側から見た評価値、歩 1 枚 ≒ 100) |
| `DrawValueWhite` | -2 | エンジンが**後手**のとき、千日手を何点とみなすか |

- 値を**マイナスに大きく**するほど、千日手を嫌って打開します。たとえば -50 にすると、千日手を -50 点とみなすので、「千日手を避けた手の評価が -50 より良ければ打開する (プラスの手なら必ず打開し、マイナスでも -50 以内なら打開する)」動きになります。
- 値を**プラス**にすると、千日手を歓迎します (受け入れやすくなります)。
- 既定の -2 / -2 は、ほぼ中立です。先手と後手で同じ値にすると、どちらの手番でも同じ条件で打開します。
- 先手番で千日手を避けたい大会ルール (後手番の千日手は勝ち扱い、など) では、先手だけを大きくマイナスにする、といった使い分けができます。

例 (千日手をはっきり打開させたい場合):

```
DrawValueBlack = -50
DrawValueWhite = -50
```

## ビルド

Windows + llvm-mingw (clang 23) で確認しています。

```
cd source
make -j4 normal COMPILER="clang++ -static" YANEURAOU_EDITION=YANEURAOU_ENGINE_P2NNUE \
  EXTRA_CPPFLAGS="(下の define)"
```

公開版の exe は次の define で作り、100 万ノードの実戦局面 60 個で PGO をかけています。

```
-DP2_ARCH_1024 -DP2_L1_MAIN=15 -DP2_THREAT_PROFILE=0 -DP2_MATE1PLY_NOEFFECT -DP2_THREAT_OUT=64
-DUSE_LAZY_EVALUATE -DP2_THREAT_LZ -DP2_OPN -DP2_OPN_F2 -DP2_KH -DP2_OPN_R2 -DP2_LZ_IDXV2=1
-DP2_LZ_ROWPF=1 -DP2_SRCH_BUNDLE_A -DP2_LZ_D1FAST -DP2_TR_STORE32 -DP2_ACC_PIECEWISE -DP2_FC0_PF
-DP2_FT_KS=3 -DP2_FT_OUT16=5 -DP2_FT_SPARSE16 -DP2_FC1_PREC -DP2_BUCKET_OFFSET -DP2_OPTIMISM
```

## 資料

`docs/` に、仕組みの解説と、自分で評価関数を作る・機構を足すための資料があります。

| 資料 | 中身 |
|---|---|
| [docs/OVERVIEW.md](docs/OVERVIEW.md) | 全体像、経緯、到達点 (入口) |
| [docs/TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md) | 技術解説 (評価関数・探索・SPSA・計測の方法と教訓) |
| [docs/TRAINING_FROM_SCRATCH.md](docs/TRAINING_FROM_SCRATCH.md) | 評価関数を一から作る手順 |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | 公開版の net を作った手順の追試 |
| [docs/MECHANISMS_GUIDE.md](docs/MECHANISMS_GUIDE.md) | 独自機構ごとの解説 (場所・オン/オフ・計測・失敗) |
| [docs/CHANGES_FROM_UPSTREAM_engine.md](docs/CHANGES_FROM_UPSTREAM_engine.md) | やねうら王からの変更点 |
| [docs/SPEEDUPS_STORY.md](docs/SPEEDUPS_STORY.md)、 [docs/speedups/](docs/speedups/) | 高速化の読み物と個別仕様 |
| [docs/FUTURE_WORK.md](docs/FUTURE_WORK.md) | 今後の課題 |

学習・変換に使う python スクリプトは [pekoshi/rshogi](https://github.com/pekoshi/rshogi/tree/p2shogi/tools/python) の `p2shogi` ブランチ `tools/python/` にあります。

## 関連リポジトリ

- 学習器: [pekoshi/bullet-shogi](https://github.com/pekoshi/bullet-shogi) の `p2shogi` ブランチ (nodchip 氏の bullet-shogi の fork)
- 学習器が使う `rshogi-core`: [pekoshi/rshogi](https://github.com/pekoshi/rshogi) (ラム将棋 SH11235/rshogi の fork)

## ライセンス

GPLv3 です (`LICENSE`)。やねうら王 (GPLv3) の派生物です。

## 謝辞

- やねうら王 (yaneurao 氏) と、その元になった Stockfish
- 進行度ファイル `progress.bin` は NAGISA v3.1 に同梱のものです
- 学習データ: DL 水匠の評価で付け直した公開データ (dlsuisho-ponkotsu-distilled)
- 学習器: bullet-shogi (nodchip 氏)
- ラム将棋 (SH11235 氏)

元のやねうら王の README は `README_YaneuraOu.md` にあります。
