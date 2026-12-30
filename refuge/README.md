# 避難所 — AlphaRed（静的 + WASM クローン UI）

本館（`psense.lib.net`）の部屋が混雑している際のバックアップとして案内する、`PS.cgi` / `PDINPUT.cgi` / `PDINPUT2.cgi` 忠実クローン UI です。ブラウザ上の Web Worker で `nc2000-engine`（`castle-free`）と `nc2000-bot`（`BlindAgent` / `AlphaRed`）の本番フルパワー WASM を直接動かします。

- **GitHub Pages 公開先**：`https://puniu3.github.io/nc2000-engine/`（`.github/workflows/pages-refuge.yml` で自動ビルド・配信）
  - **パーティ強さ計測・対戦ログ解析**：`https://puniu3.github.io/nc2000-engine/?evaluate`（`evaluate.js` / `evaluate-core.js` / `evaluate-analysis.js` / `evaluate-worker.js` / `evaluate.css`、城フリー・`policy-v13` 本番フル予算固定（対戦 Adaptive 243k / 選出 720k）・最大並列自動実行・PSテキスト/JSON貼付・生プロトコルログ `.jsonl` / 完全 `.json` ダンプ入出力・自己完結 HTML ログ・拡張 CSV・選出/技/KO/イベント集計・`NC2` 棋譜リプレイ＆`nc2000-analysis-v1` 局面AI解析（対戦 300k / 選出 720k 固定））
- **Fail Loud 原則**：非対応ブラウザ・`file://` 直開き・通信失敗・メモリ不足等の環境問題時は簡易モックへフォールバックせず、平易な日本語で原因と対処法を明示して停止します。

## 設計原則

- **見た目・ワークフロー不変**：`BGCOLOR="snow"`・`Goldenrod` 見出し・`<table BORDER>`・先発ラジオ＋控えチェック（`ポケモン選択`）・`<select name="MOVE">`＋`決定`・`データ`／`ログを見る`・`PDINPUT.cgi` 手打ち画面（`新規パーティ作成` / `一括変更`）を本家そのままの文言・遷移で再現。
- **パーティ持ち込み**：
  1. `新規パーティ作成` / `一括変更`（本家と同一フォームで手打ち、`localStorage` に `PD0` 形式で永続保存）
  2. `保存用ＨＴＭＬから再現`（本館の `保存用ＨＴＭＬ表示` および `wait2.cgi` の EUC-JP/UTF-8 HTML ファイルを読み込み、双方向に `保存用ＨＴＭＬ表示` 出力も可能）
  3. `レンタルパーティの使用`（`data/team-pool-v5/team-pool.json` 由来の NC2000 レンタル構築）

## ビルド・更新手順

WASM パッケージ（`refuge/pkg/`、gitignored）をビルド：

```bash
PATH="$(dirname "$(rustup which rustc)"):$PATH" \
  wasm-pack build crates/refuge-wasm --target web --release --no-pack --out-dir ../../refuge/pkg
```

静的データ（`refuge/data.js`）を再生成・整合検証：

```bash
python3 tools/build-refuge-data.py
python3 tools/build-refuge-data.py --check
```

## 構成

- `crates/refuge-wasm/`：`nc2000-engine` (`Ruleset::castle_free()`) + `nc2000-bot` (`BlindAgent`) + 城日本語ログフォーマッタ
- `refuge/worker.js` / `refuge/wasm-backend.js`：Web Worker 経由で WASM を非同期実行（環境不備・異常時は Fail Loud で原因と対処を明示）
- `refuge/app.js` / `refuge/pd0.js` / `refuge/index.html`：城忠実 UI および 26 フィールド `PD0` コーデック

## 匿名対戦ログ収集

公開ページ（`puniu3.github.io`）で対戦が終了した際に、1 試合 1 回だけ匿名の勝敗・ターン数・PS プロトコルログ（トレーナー名・ニックネーム非含有）を Google フォーム経由でスプレッドシートへ記録します（`localhost`・テスト・`?evaluate` では送信しません）。

- **集計スプレッドシート（閲覧専用）**：`https://docs.google.com/spreadsheets/d/1PoqjqpuSWO95Cx5-pOz4RpYDjLRqF-GPNplhYxOUlWg/edit?usp=sharing`
- **CSV エクスポート**：`https://docs.google.com/spreadsheets/d/1PoqjqpuSWO95Cx5-pOz4RpYDjLRqF-GPNplhYxOUlWg/export?format=csv`
- **運用ホスト自動同期**：`nc2000-bot` が 1 日 1 回（24 時間ごと）上記 CSV を無加工のまま `<log_dir>/refuge/matches.csv` にスナップショット保存し（`<log_dir>/castle/` ログとは混ぜない）、直近 7 日の戦績集計（Discord プロフィール・`status.json`）に自動で合算します。
- **ローカル集計・取得**：

```bash
python3 tools/fetch-refuge-logs.py
python3 tools/fetch-refuge-logs.py --days 7 --out-jsonl /tmp/refuge-logs.jsonl
```
