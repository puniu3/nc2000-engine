# 避難所（静的 + WASM クローン UI モック）

本館（`psense.lib.net`）の部屋が混雑している際のバックアップとして案内する、`PS.cgi` / `PDINPUT.cgi` / `PDINPUT2.cgi` 忠実クローン UI の静的プロトタイプです。

## 設計原則

- **見た目・ワークフロー不変**：`BGCOLOR="snow"`・`Goldenrod` 見出し・`<table BORDER>`・先発ラジオ＋控えチェック（`ポケモン選択`）・`<select name="MOVE">`＋`決定`・`データ`／`ログを見る`・`PDINPUT.cgi` 手打ち画面（`新規パーティ作成` / `一括変更`）を本家そのままの文言・遷移で再現。
- **パーティ持ち込み**：
  1. `新規パーティ作成` / `一括変更`（本家と同一フォームで手打ち、`localStorage` に `PD0` 形式で永続保存）
  2. `保存用ＨＴＭＬから再現`（本館の `保存用ＨＴＭＬ表示` および `wait2.cgi` の EUC-JP/UTF-8 HTML ファイルを読み込み、双方向に `保存用ＨＴＭＬ表示` 出力も可能）
  3. `レンタルパーティの使用`（`data/team-pool-v5/team-pool.json` 由来の NC2000 レンタル構築）

## ローカル確認

ビルド不要でそのまま開けます：

```bash
open refuge/index.html
```

静的データ（`refuge/data.js`）を再生成する場合：

```bash
python3 tools/build-refuge-data.py
```

## WASM 本番エンジン差し替え境界

`refuge/mock-engine.js`（`createMockMatch` → `selectTeams` / `submitPlayerOption` / `getSnapshot`）を `crates/engine` + `crates/bot` の WASM ラッパーに差し替えるだけで、UI（`refuge/app.js`）を変更せず本番化できる構成になっています。
