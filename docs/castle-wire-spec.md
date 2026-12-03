# Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`) Declarative Wire Specification

> **Status**: Authoritative clean-room specification for the standalone `castle-wire` crate (revised after primary-source cross-model audit).
> Extracted empirically from the 737 real EUC-JP archive logs (`data/pbs-castle-logs/logs/`), 15 live `PS.cgi` captures (`crates/bot-cli/tests/fixtures/castle_live_v1/`), 11 live protocol probes (`crates/engine/tests/fixtures/castle/probe12*.manifest.json`), and Gate B oracle (`tools/pbs-shadow-replay.py`).

---

## 1. Scope & Architectural Boundary

`castle-wire` is a **pure, I/O-free, standalone wire codec and parser** for Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`).

- **Zero engine/bot dependencies**: Must NOT depend on `nc2000-engine`, `nc2000-bot`, TCP sockets, threads, clocks, or mutable global state.
- **Zero game-mechanics simulation**: Per `AGENTS.md`, all Gen 2 / Castle battle mechanics and belief rules live exclusively in `crates/bot` (`ProtocolAgent`, `ProtocolTracker`, `Observer`, `Belief`). `castle-wire` performs faithful surface-level decoding, structural normalization of `PS.cgi` HTML quirks, canonical PS protocol emission, and verified form encoding—never boost math, turn-counter deduction, Baton Pass inheritance, item-ID disguise inference (e.g., `にがいきのみ` stays `"Bitter Berry"` on `-enditem`; `Observer` maps it to `iceberry`), or search.
- **Two symmetric pure functional directions**:
  1. **Decode (`Wire / HTML -> State`)**:
     - `decode_http(&[u8]) -> Result<HttpWire, WireError>`
     - `decode_page(&HttpWire, &RoomUrl, &Vocab) -> PageState`
     - `decode_pdat(&str, &Vocab) -> Result<PdatState, ParseError>`
     - `decode_llog(&str, Option<&PreviewRoster>, &LlogOptions, &Vocab) -> Result<LlogState, ParseError>`
     - `sync_llog(&LlogCursor, &LlogState, &TurnForm) -> Result<LlogSync, SyncError>`
  2. **Encode (`(State, ActionCommit) -> HttpOp`)**:
     - `commit_action(&PageState, &ActionCommit, &RoomContext) -> Result<HttpOp, CommitError>`
     - `resolve_pdinput_return(&HttpWire, &str, &RoomUrl) -> Result<HttpOp, CommitError>`
     - `encode_pd0_cookie(&[TeamSlotSpec], &Vocab) -> Result<String, CodecError>`
     - `verify_battle_post_accepted(&PageState, &BattleSubmitKey) -> bool`
     - `verify_select_post_outcome(&PageState) -> SelectPostOutcome`

---

## 2. Vocabulary & Text Normalization (`Vocab`)

### 2.1 Minimal Static Data

`Vocab` is constructed explicitly from JSON (`data/i18n-ja.json` + `data/gen2stadium2.json`) or via `Vocab::embedded()`, extracting **only**:
- **Species**: `id`, English `name`, Dex `num`, `baseStats.hp`, whether `types` contains `"Ghost"` (solely for `Curse` self vs foe target), and JP name from `i18n-ja.json`.
- **Moves**: `id`, English `name`, Dex `num`, base `pp`, `noPPBoosts`, `target`, and JP name from `i18n-ja.json`.
- **Items**: `id`, English `name` (fallback to `id` when an item alias such as `surfmail`..`miragemail` or `sportball` has no dex entry), JP name from `i18n-ja.json`, and `PDINPUT.cgi` numeric code (§3.4).
- **Types**: JP type names from `i18n-ja.json` (`types`) plus Kanji variants (`炎`→`Fire`, `水`→`Water`, `電気`→`Electric`, `草`→`Grass`, `氷`→`Ice`, `格闘`→`Fighting`, `毒`→`Poison`, `地面`→`Ground`, `飛行`→`Flying`, `虫`→`Bug`, `岩`→`Rock`, `悪`→`Dark`, `鋼`→`Steel`) for Conversion 2 (`タイプを自分に貼り付けた`).
- **Stats**: JP stat names (`こうげき`/`攻撃`→`atk`, `ぼうぎょ`/`防御`→`def`, `とくこう`/`特攻`→`spa`, `とくぼう`/`特防`→`spd`, `すばやさ`/`素早さ`→`spe`, `めいちゅう`/`めいちゅうりつ`/`命中`/`命中率`→`accuracy`, `かいひ`/`かいひりつ`/`回避`/`回避率`→`evasion`).

### 2.2 Character Normalization Rules

| Operation | Exact Rule | Used For |
| :--- | :--- | :--- |
| `fold_fullwidth_ascii` | Map `U+FF01..=U+FF5E` to ASCII `0x21..=0x7E`; map `U+3000` (ideographic space) to `' '`. | Numbers, `LV`, `HP`, `[PP]`, `[cur/max]`, banner normalization, option parsing. |
| `norm_key(s, keep_gender)` | Fold `U+FF10..=U+FF19`, `U+FF21..=U+FF3A`, `U+FF41..=U+FF5A` to ASCII; unify dash/minus glyphs (`U+2212 −`, `U+FF0D －`, `U+2015 ―`, `U+2010 ‐`, `U+2013 –`, `U+2014 —`, `U+002D -`) to `ー` (`U+30FC`); strip all whitespace and item markers (`◯`, `○`, `●`); strip `♂`/`♀` iff `!keep_gender`. | Species, move, item, type, and stat dictionary lookups. |
| `norm_trainer_compare(s)` | Decode `&nbsp;` → `' '`, run `fold_fullwidth_ascii`, collapse runs of whitespace to single ASCII `' '` and trim. Preserves `U+2212 −` and all non-fullwidth Japanese characters identically on both header and banner. | Winner banner comparison & trainer name equality checks. |

### 2.3 Trainer Name Preservation Invariant (Trap 7)

- Real trainer names in the 737-log corpus include `しのぶ`, `オレの心`, `燃える炎のように`, `ここか、祭りの場所は`, `0-4中`, `117`, `MISSINGNO`, and regression cases include `A−1` and `DRAW`.
- **Header storage**: Trainer names parsed from preview/LLOG headers preserve their original characters (HTML tags stripped, entities decoded, outer whitespace trimmed). Never run `norm_key` on stored trainer names.
- **LLOG matching**: Because `PS.cgi` prints the exact trainer name in `<IMG ALT="<Player>の">` and `<B><Player></B>は...を繰り出した！`, `LLOG` matching compares exact raw player names against the un-mutated body text (do NOT replace `U+2212` across raw player names before matching `ALT` or switch prefixes!).

### 2.4 Species Lookup & Nidoran Safety

To prevent `ニドラン♂` (`nidoranm`) and `ニドラン♀` (`nidoranf`) from ever colliding while still parsing gender-suffixed species (`カビゴン♂`, `ニドラン♂♂`):
1. Compute `k = norm_key(raw, keep_gender = true)`.
2. Look up `k` in `species_by_jp`. If found, return it.
3. Strip **at most one** trailing `'♂'` or `'♀'` from `k` and look up again.
4. Gender extraction:
   - `nidoranm` → `"M"`, `nidoranf` → `"F"`.
   - Otherwise inspect whether the species text contains `'♂'` → `"M"`, `'♀'` → `"F"`, else `""`.
- **Zero silent fallback**: An unrecognized species returns `Err` / `None`, never a default species.

### 2.5 Mandatory Japanese Vocabulary Aliases

In addition to `data/i18n-ja.json` (skipping `hiddenpower<type>` sub-entries so `めざめるパワー` always maps to `hiddenpower`), `Vocab` registers these Castle/PBS spelling variants:

- **Moves**: `めざめるパワー`→`hiddenpower`, `オウムがえし`/`オウム返し`→`mirrormove`, `はっぱカッター`→`razorleaf`, `10まんボルト`→`thunderbolt`, `テクスチャー2`→`conversion2`, `とびひざげり`→`highjumpkick`, `とびげり`→`jumpkick`, `だいばくはつ`→`explosion`, `じばく`→`selfdestruct`, `のしかかり`→`bodyslam`, `すてみタックル`→`doubleedge`, `ばくれつパンチ`→`dynamicpunch`, `くろいまなざし`→`meanlook`, `クモのす`→`spiderweb`, `こうそくスピン`→`rapidspin`, `しんぴのまもり`→`safeguard`, `しろいきり`→`mist`, `ひかりのかべ`→`lightscreen`, `リフレクター`→`reflect`, `やどりぎのタネ`→`leechseed`, `まきびし`→`spikes`, `いやしのすず`→`healbell`, `ほろびのうた`→`perishsong`, `みちづれ`→`destinybond`, `はらだいこ`→`bellydrum`, `いたみわけ`→`painsplit`.
- **Items**: `くろいめがね`→`blackglasses`, `きのみ`→`berry`, `おうごんのみ`/`おうごんのきのみ`→`goldberry`, `きのみジュース`→`berryjuice`, `きせきのみ`/`きせきのきのみ`→`miracleberry`, `はっかのみ`/`はっかのきのみ`→`mintberry`, `まひなおしのみ`/`まひなおしのきのみ`→`przcureberry`, `どくけしのみ`/`どくけしのきのみ`→`psncureberry`, `にがいきのみ`→`bitterberry`, `こおったきのみ`/`こおりなおしのみ`/`こおりなおしのきのみ`→`iceberry`, `やけたきのみ`/`やけどなおしのみ`/`やけどなおしのきのみ`→`burntberry`, `ふしぎなきのみ`/`ふしぎのきのみ`→`mysteryberry`, `はかいのいでんし`→`berserkgene`, `たべのこし`→`leftovers`, `ひかりのこな`→`brightpowder`, `せんせいのツメ`→`quickclaw`, `きあいのハチマキ`→`focusband`, `みずたまリボン`→`polkadotbow`, `ピンクのリボン`→`pinkbow`, `はながらメール`/`はながらボール`→`mail`, `パークボール`/`コンペボール`→`sportball`, `なみのりメール`→`surfmail`, `みずいろメール`→`litebluemail`, `にがおえメール`→`portraitmail`, `ラブリーメール`→`lovelymail`, `ブイメール`→`eonmail`, `へんしんメール`→`morphmail`, `あおぞらメール`→`blueskymail`, `おんぷメール`→`musicmail`, `まぼろしメール`→`miragemail`.

---

## 3. HTTP/1.0 Wire Framing, URLs & `PD0` Cookie Codec

### 3.1 Room URLs & Origin Safety

- `RoomUrl::parse(raw)`:
  - If `raw` contains `"://"`: parse with `url::Url`, **reject any scheme other than `http`**, require non-empty host, strip query and fragment, derive uppercase room tag from `/PBS/_/<TAG>/` (default `"ROOM"`).
  - Otherwise map Castle aliases `第1`/`第一`/`第１`→`C` through `第6`/`第六`/`第６`→`H`, fold fullwidth ASCII letters `Ａ..Ｚ`/`ａ..ｚ`→`A..Z`; if single ASCII letter, build `http://psense.lib.net/PBS/_/<LETTER>/PS.cgi`, else return `Err`.
- `same_origin(a, b)`: true iff both parse as `http://` URLs with identical `(lowercase_host, port_or_80)`.
- `url_with_action(base, action)`: replace query cleanly with `ACTION=<action>` and clear fragment.

### 3.2 Strict HTTP/1.0 Response Decoding (`decode_http`)

Input: raw TCP response bytes `&[u8]`.
1. Reject empty input (`WireError::Empty`).
2. Find header terminator: choose the **earliest** occurrence of `\r\n\r\n` (len 4) or `\n\n` (len 2). Reject if neither exists (`WireError::MissingHeaderTerminator`). This guarantees LF-only headers terminate before any `\r\n\r\n` inside the HTML body.
3. Status line (first line of headers):
   - First whitespace token MUST start with `"HTTP/"` (reject non-HTTP status lines).
   - Second whitespace token MUST parse as `u16` status code.
4. Headers (`name: value`, case-insensitive name):
   - Collect all `Set-Cookie` values in order.
   - Record `Location` value (trimmed).
   - Detect `Transfer-Encoding` containing `chunked` (ASCII case-insensitive).
   - Parse every `Content-Length` as `usize`; reject malformed numbers (`WireError::MalformedContentLength`) and reject **conflicting** duplicate `Content-Length` headers (`WireError::ConflictingContentLength`).
5. Body framing (3 cases):
   - If `chunked`: decode chunked transfer encoding strictly (`<hex-size>[;ext]\r?\n<data>\r?\n...0\r?\n`); reject truncated or malformed chunks.
   - Else if `Content-Length` present: reject if `body.len() < expected` (`WireError::TruncatedBody`), and slice strictly to `&body[..expected]` (never deliver trailing bytes beyond declared `Content-Length`).
   - Else (HTTP/1.0 close-delimited default): consume all remaining bytes after the header terminator through EOF, preserving any blank lines inside the body.
6. Status & empty-body validation:
   - If `status_code >= 400`, return `Err(WireError::HttpStatus(status_code))`.
   - If `status_code == 200 && body.is_empty()`, return `Err(WireError::EmptyOkBody)`.
7. Decode body bytes via `EUC-JP` (`encoding_rs::EUC_JP::decode`), recording `had_encoding_errors: bool`.

### 3.3 EUC-JP Form Encoding (`encode_euc_jp_percent`, `encode_form_euc_jp`)

- Encode UTF-8 string to EUC-JP bytes.
- Unescaped bytes: ASCII alphanumeric and `-`, `_`, `.`, `*`.
- Space (`0x20`) → `+`.
- All other bytes → `%XX` (uppercase hex).
- Form pairs join as `k1=v1&k2=v2`.

### 3.4 `PD0` 26-Field Cookie Codec (`encode_pd0_cookie`)

- Standard Castle saved party (`PD0`, selected by `PDINPUT.cgi` `CBAN=1`) requires **6** ordered records (`encode_pd0_cookie` enforces `team.len() == 6`; `encode_pd0_records` supports `1..=6` for probe/unit usage).
- Format: `1_x_<rec_0>_x_<rec_1>_x_..._x_<rec_{n-1}>`.
- Each record has **26** `_`-separated fields:
  1. `sp_num` (Gen 2 Dex number)
  2. `level` (`1..=100`)
  3–6. `atk_dv`, `def_dv`, `spe_dv`, `spc_dv` in uppercase hex `0..=F` (`(iv / 2).min(15)`, default IV = `31` → `F`; `spc` reads `spa` falling back to `spd`)
  7–11. `do_hp`, `do_atk`, `do_def`, `do_spe`, `do_spc` in decimal `0..=63` (`(ev / 4).min(63)`, default EV = `255` → `63`)
  12–15. `move_code[0..4]`: `mv_num + 1` (or `0` for empty slot; `hiddenpower*` collapses to `hiddenpower`). Reject duplicate non-zero move codes within a mon.
  16–19. `move_pp[0..4]`: `base_pp + (base_pp / 5) * pp_up` (or `0` for empty slot).
  20–23. `pp_up[0..4]`: `0` if `noPPBoosts` or move is `sketch`/`struggle` (or empty slot), else `3`.
  24. `max_hp`: `(((base_hp + hp_dv) * 2 + do_hp) * level) / 100 + level + 10`, where `hp_dv = ((atk_dv & 1) << 3) | ((def_dv & 1) << 2) | ((spe_dv & 1) << 1) | (spc_dv & 1)`.
  25. `"0"` (fixed field).
  26. `item_code`: exact `PDINPUT.cgi` numeric code (`""`→`0`, `masterball`→`2`, `ultraball`→`3`, `brightpowder`→`4`, `greatball`→`5`, `pokeball`→`6`, `moonstone`→`9`, `firestone`→`23`, `thunderstone`→`24`, `waterstone`→`25`, `luckypunch`→`31`, `leafstone`→`35`, `metalpowder`→`36`, `quickclaw`→`74`, `psncureberry`→`75`, `softsand`→`77`, `sharpbeak`→`78`, `przcureberry`→`79`, `burntberry`→`80`, `iceberry`→`81`, `poisonbarb`→`82`, `kingsrock`→`83`, `bitterberry`→`84`, `mintberry`→`85`, `silverpowder`→`89`, `mysticwater`→`96`, `twistedspoon`→`97`, `blackbelt`→`99`, `blackglasses`→`103`, `pinkbow`→`105`, `stick`→`106`, `nevermeltice`→`108`, `magnet`→`109`, `miracleberry`→`110`, `spelltag`→`114`, `miracleseed`→`118`, `thickclub`→`119`, `focusband`→`120`, `hardstone`→`126`, `charcoal`→`139`, `berryjuice`→`140`, `scopelens`→`141`, `metalcoat`→`144`, `dragonfang`→`145`, `leftovers`→`147`, `mysteryberry`→`151`, `dragonscale`→`152`, `berserkgene`→`153`, `heavyball`→`158`, `mail`/`flowermail`→`159`, `levelball`→`160`, `lureball`→`161`, `fastball`→`162`, `lightball`→`164`, `friendball`→`165`, `moonball`→`166`, `loveball`→`167`, `sunstone`→`170`, `polkadotbow`→`171`, `upgrade`→`173`, `berry`→`174`, `goldberry`→`175`, `sportball`/`parkball`→`178`, `surfmail`→`182`, `litebluemail`→`183`, `portraitmail`→`184`, `lovelymail`→`185`, `eonmail`→`186`, `morphmail`→`187`, `blueskymail`→`188`, `musicmail`→`189`, `miragemail`→`190`). Reject unknown items; **never** rewrite `bitterberry` (`84`) to `iceberry` (`81`).

---

## 4. Forgiving `PS.cgi` HTML Structural Tokenizer (`html`)

Real `PS.cgi` emits malformed 1990s HTML observed directly in `castle_live_v1/*.html`:
- Commented-out controls and debug comments: `<!--<input Type="CHECKBOX" Name='LANG' Value="e">...-->`, `<!--0  0  0 0 1//-->`.
- Omitted closing tags: `</td>` between the two `<TD VALIGN="middle">` roster cells (`09_llog_turn0_live.html`), `</option>` on every battle `<select>` (`07_battle_turn0.html`, `11_forced_switch_multi.html`), `</form>` (`03_entry_occupied.html`).
- Server typos: `</>` (closes a `<td>` cell) and `</rt>` (closes a `<tr>` row) in `PDAT` header (`08_pdat_live.html`), `Aaction="PS.cgi"` (`03_entry_occupied.html`), `Size= "8"` (space after `=`), `MaxaxLength="24"`.

### Mandatory Front-End Invariants

1. **Universal Comment Stripping**: Every HTML entry point MUST tokenize through the shared HTML front-end, which discards **all** `<!-- ... -->` comments (including unterminated `<!--` to EOF—never leak commented markup as active text).
2. **Tag & Attribute Lexer**:
   - Case-insensitive tag and attribute names.
   - Attributes support double-quoted (`"..."`), single-quoted (`'...'`), unquoted (`value=1`), optional whitespace around `=` (`Size= "8"`), and boolean attributes (`CHECKED`, `NOWRAP`, `BORDER`).
   - Malformed end tags: `</>` is parsed as an anonymous cell-close token; `</rt>` is parsed as a row-close alias for `</tr>`. Neither leaks into text content.
   - HTML entities decoded in text and attribute values: `&nbsp;` → `' '`, `&amp;` → `'&'`, `&lt;` → `'<'`, `&gt;` → `'>'`, `&quot;` → `'"'`.
3. **Implicit Element Boundaries** (zero cross-tag regex bleeding):
   - **Table cells vs rows**:
     - **Cell boundary**: `<td` / `<th` starts a new cell (implicitly closing any open cell in the current row); `</td>`, `</th>`, `</>` close ONLY the active cell (NOT the row!).
     - **Row boundary**: `<tr` starts a new row (implicitly closing any open cell and row); `</tr>`, `</rt>`, `</table>` close the active cell AND active row.
   - **Forms**: Each `<form>` collects controls (`<input>`, `<select>`/`<option>`) up to `</form>` or the next `<form>` (so `06_preview_select.html`'s `SELECT` form and `CANCEL` form remain distinct!). Also allow bare `<input>`/`<select>` outside `<form>` (synthetic snippets) to be collected into an implicit fallback form.
   - **Select options**: Inside `<select>`, each `<option>` implicitly ends at the next `<option>`, `</select>`, or `</form>`. Option label is the text of that option up to newline or next tag, whitespace-collapsed.
   - **Paragraph blocks (`<p align=...>`)**: Inside `LLOG`, each `<p>` closes at `</p>`, next `<p>`, or `<hr>`. Inner lines split on **both** `<br>`/`<br/>` AND raw `\r?\n` (Trap 5).

---

## 5. Page Classification, Parsing & Form Contracts (`HTML -> PageState`)

### 5.1 Classification Priority (`decode_page`)

`decode_page(wire: &HttpWire, request_url: &RoomUrl, vocab: &Vocab) -> PageState` evaluates strictly in this order on the tokenized (comment-stripped) response:

1. **HTTP Redirect (`301` | `302` with non-empty `Location`)**:
   - Resolve `Location` relative to `request_url`.
   - If `Location` (ASCII lower) contains `"pdinput.cgi"` → `PageState::RedirectPdinput { location, sim }` (decode `sim` query parameter from EUC-JP percent encoding).
   - Else if `Location` (ASCII lower) contains `"ps.html"` → `PageState::Finished { reason: FinishedReason::RedirectPsHtml, outcome_banner: None }`.
   - Else → `PageState::RedirectOther { location }`.
2. **Server Error**: `<title>` or `<h1>` text equals `"ERROR!"` (case-insensitive, trimmed) → `PageState::ServerError { message }` (cleaned text following `<h1>ERROR!</h1>` up to `<hr>`/`</body>`/EOF).
3. **Match Finished**:
   - Official end banner: a single `<font>` element whose `color` attribute is `goldenrod` or `black` (case-insensitive) whose text contains whole-word `WIN`, `WIN!`, `LOSE`, `LOSE!`, `DRAW`, `DRAW!`, `ＷＩＮ`, `ＬＯＳＥ`, or `ＤＲＡＷ` (never crossing `</font>`, never matching substring `CLOSE`).
   - OR active `<a>` / text contains `PS.CGI?ACTION=END` (case-insensitive).
   - → `PageState::Finished { reason: FinishedReason::MatchEndPage, outcome_banner }`.
4. **Waiting States**:
   - Body text contains `エントリーしました` or `エントリー完了しました` AND page has no `<input name="ACTION">` → `PageState::WaitingEntry`.
   - Body text contains `入力終了、相手の入力を待って下さい` → `PageState::WaitingSelect`.
   - Body text contains `入力が完了しました` AND page has no `<input name="ACTION">` → `PageState::SelectDone`.
   - Body text contains `相手の入力を待っています` OR `<title>` contains `入力待ち` → `PageState::WaitingTurn`.
5. **Known `<input name="ACTION" value="...">` Forms** (checked in exact order `ENTORY`, `CHECK`, `SELECT`, `BATONN`, `CHANGE`, `INPUT`, case-insensitive; bound to the specific `<form>` containing that `ACTION` input):
   - `"ENTORY"` → `PageState::Entry(EntryForm)`
     - Detect P1 waiting: `<font>` or text matching `<name>さんがエントリーしています。` → `p1_waiting = true, p1_name = Some(name)`.
     - Extract advertised `host_lturn: Option<u16>` (from JP text `ターン制限[:：]? N` / `最大ターン[:：]? N` / `Nターン制限` or `<input name="L_TURN" value="N">`).
     - Record declared form `<input>` names (`NAME`, `PASS`, `MSG`, `L_TURN`, `TLIMIT`, etc.).
   - `"CHECK"` → `PageState::PreviewCheck(CheckForm)`
     - Parse 2-side preview roster (`PreviewRoster`, `Option` if partial test snippet) + optional `host_lturn`.
     - Extract declared form controls belonging to the `CHECK` form: radio `SENTE` values (`"1"..="6"`) and checkbox names (`"P1"..="P6"`).
   - `"SELECT"` → `PageState::PreviewSelect(SelectConfirmForm)`
     - Extract hidden confirmation inputs belonging to the `SELECT` form (`ACTION=SELECT`, `SENTE`, `P{slot}=1`, etc., excluding any separate `CANCEL` form) and the confirmation status table (`confirmed_mons`).
   - `"BATONN"` | `"CHANGE"` | `"INPUT"` → `PageState::BattleTurn(TurnForm)` with `phase = Batonn | Change | Input`.
6. **`<meta http-equiv="refresh">` Fallbacks**:
   - Text contains `エントリー待ち` and `対戦者を待っています` → `PageState::WaitingEntry`.
   - Text contains `使用ポケモン選択`, text or a `<input type="submit" value="...">` control contains `更新`, and no `<input name="ACTION">` → `PageState::WaitingSelect`.
7. **Form Select Recovery** (only when `<input name="ACTION">` is absent):
   - If `decode_battle_turn` yields non-empty `options` AND `<input name="NOW">` is present (with non-empty or empty value; specifically `has_now_input == true` and `!now_token.is_empty()` OR all move options present):
     - Require `has_now_input == true` (so a random `<select name="MOVE">` without `NOW` does not false-trigger, while a Turn-0 `INPUT` form with `<input name="NOW" value="">` IS recoverable!).
     - If every option is `OptionKind::Switch` → `TurnPhase::Change` (note: without `<input name="ACTION">`, `CHANGE` vs `BATONN` is syntactically indistinguishable from `<select>` alone; recovery conservatively picks `Change` and records `recovered_from = Some("form_select_recovery")`).
     - Else → `TurnPhase::Input` with `recovered_from = Some("form_select_recovery")`.
8. **Fallback**: `PageState::Unknown`.

### 5.2 Team Preview Roster Parsing (`PreviewRoster`)

Applies to both `ACTION=CHECK` pages (`05_preview_check.html`) and `LLOG` headers (`09_llog_turn0_live.html`, all 737 archive logs):
- **Player names**: Row with 3 cells where the middle cell has `rowspan="2"` (e.g. `<td>P1</td><td rowspan="2">VS</td><td>P2</td>`). Trim tags/outer spaces while preserving exact player name characters.
- **Two roster cells**: The two `<td>` cells with `valign="middle"` (case-insensitive), bounded by implicit cell closing (handles omitted `</td>`).
- **Lines inside each cell**: Prefer `<tt>...</tt>` items when present; otherwise split on `<br>`.
- **Per-mon fields**:
  - `item_flag`: raw line contains `◯`, `○`, or `●`.
  - `level`: folded `LV\s*(\d+)` (case-insensitive), default `50`.
  - `species_part`: text before `<b>` or `LV\s*\d+`, tags stripped.
  - `species_id`: `vocab.lookup_species(species_part)` (`Err` if unknown).
  - `gender`: per §2.4.
  - `species`: canonical English display name from `Vocab`.

### 5.3 Battle Turn Form Parsing (`TurnForm`)

- `has_now_input: bool`, `now_token: String`: from `<input name="NOW" value="...">` (`""` on Turn 0).
- `options` from `<select name="MOVE">`:
  - `W<n>` (`OptionKind::Move`, `slot_index = n`, 1-based move slot): fold fullwidth ASCII (`［１６］` → `[16]`); parse `pp` from literal bracket pattern `\[\s*(\d+)\s*\]`; lookup `move_id` from text before `[`.
  - `C<n>` (`OptionKind::Switch`, `slot_index = n`, **1-based index into the selected brought party** `1..=picked.len()`, NOT the 6-mon preview roster!): fold fullwidth ASCII (`［２３／２６６］` → `[23/266]`); parse `(hp, max_hp)` from literal bracket pattern `\[\s*(\d+)\s*/\s*(\d+)\s*\]`; lookup `species_id` from text before `[`; parse status after `]` as `OptionStatus`:
    - If `hp == Some(0)` → `OptionStatus::Explicit("fnt")`.
    - Else if explicit JP status text (`どく`/`まひ`/`ねむり`/`こおり`/`やけど`/`猛毒`/`ひんし`) → `OptionStatus::Explicit(code)`.
    - Else if suffix contains `●` (generic Castle `INPUT` masked status dot) → `OptionStatus::MaskedDot` (consumers MUST preserve prior known status rather than treating it as healthy!).
    - Else → `OptionStatus::None`.
  - `A` (`OptionKind::Auto`, e.g. `たたかう`).
  - Anything else → `OptionKind::Other`.
  - **Playability rule**: `Move` is playable iff `pp != Some(0)`; `Switch` is playable iff `hp != Some(0)`; `Auto` is always playable; `Other` is never playable.
- `options_signature()`: `options.iter().map(|o| format!("{}={}", o.value, o.label)).collect::<Vec<_>>().join("|")` (preserves both value AND label in display order so PP/HP changes register as state transitions).
- `active_sides: [ActiveSideSummary; 2]` from the top status `<table>`:
  - Locate the first 2-cell row where BOTH cells match `<known_species> ... L(\d+)` (parsed strictly per-row, per-cell so preceding trainer-name rows never bleed into species cells).
  - Next 2-cell row matching `HP <cur>/<max>` (halfwidth or fullwidth `ＨＰ`, `/` or `／`) in both cells populates `hp`, `max_hp`.
  - Immediately following 2-cell row populates `status` (`通常` / blank → `""`, `ひんし`/`瀕死`/`FNT`→`"fnt"`, `ねむり`/`眠`→`"slp"`, `まひ`/`麻痺`→`"par"`, `こおり`/`氷`/`凍`→`"frz"`, `やけど`/`火傷`→`"brn"`, `猛毒`/`もうどく`→`"tox"`, `どく`/`毒`→`"psn"`) and sets `status_parsed = true`.

### 5.4 `PDAT` Parsing (`decode_pdat`)

- Parse table rows through the shared forgiving table parser (handles `</>` closing move-4 cell and `</rt>` closing the header row, and strips all HTML comments).
- Each data row has 9 cells: `[level, species, hp/max_hp, status, mv1, mv2, mv3, mv4, item]`.
  - Accept rows where cell 0 parses as `u8` level (folded) and cell 2 parses as `<i32> / <i32>` (allowing `/` or `／`).
  - **Zero-HP faint override**: If `hp <= 0`, `status` is ALWAYS `"fnt"` even when the `PDAT` status cell is blank (verified in `probe12i` Dugtrio `0／141`).
  - Move cells (`4..=7`): match `^(.+?)\s*\(\s*(\d+)\s*\)$` (folded); skip empty `(0)` slots (e.g., `probe12c` Blissey/Magikarp).
  - Item cell (`8`): `""` or `なし` → `""`, else `vocab.lookup_item`.
- Extract `foe_remaining: Option<usize>` from `相手の残り[：:]\s*(\d+)` (folded).
- Also provide a pure adapter `decode_pdat_flat_rows(&[String], &Vocab)` for probe manifest flattened `PDAT` text arrays (`| 50 | | ミュウ | ...`).

### 5.5 Outcome Banner Resolution (`resolve_outcome`)

- Comment-stripped HTML only!
- Inspect `<font color="GoldenRod|Black">...</font>` banners first:
  - Normalize banner text via `norm_trainer_compare`.
  - If ends with `WIN!` or `WIN`: extract trimmed `winner` prefix.
    - Exact match against `norm_trainer_compare(bot_name)` → `MatchOutcome::Win` (evaluated BEFORE `DRAW` so trainer `"DRAW"` winning `"DRAW ＷＩＮ！"` resolves to `Win`).
    - Else exact match against `norm_trainer_compare(foe_name)` or non-empty `winner` → `MatchOutcome::Lose`.
  - Else if ends with `LOSE!` or `LOSE`: extract trimmed `loser` prefix; exact match against `bot_name` → `MatchOutcome::Lose`, exact match against `foe_name` → `MatchOutcome::Win`, else `MatchOutcome::Lose`.
  - Else if banner equals `DRAW` or `DRAW!` (case-insensitive) → `MatchOutcome::Draw`.
- Fallback when `<font>` banner is absent: exact `"<bot> WIN!"` / `"<foe> WIN!"` / standalone token `DRAW`/`DRAW!`, else `MatchOutcome::Undecided`.

---

## 6. Pure Action Commit -> HTTP Operation (`(PageState, ActionCommit, RoomContext) -> HttpOp`)

`RoomContext` carries `{ room_url: RoomUrl, trainer_name: String, password: String }`.

### 6.1 Form-Declared vs Client-Added Fields

Real `PS.cgi` relies on cookies for authentication on `CHECK`, `SELECT`, and battle forms (so those HTML `<form>` tags omit `<input name="NAME">` and `<input name="PASS">`), and `ENTORY` forms omit `<input name="TEAM">` while `PS.cgi` accepts `TEAM=0` alongside form fields. Therefore:
- **Form-declared controls** (`ACTION`, `SENTE`, `P1..P6`, `MOVE`, `NOW`, `MSG`, `L_TURN`, `TLIMIT`): MUST match the submitted `<form>`'s declared control names and legal values (excluding separate forms such as `SELECT`'s `CANCEL` form).
- **Client auth/mode fields** (`NAME`, `PASS`, and `TEAM=0` on `ENTORY`): explicitly attached by the wire encoder per `PS.cgi` CGI contract.

### 6.2 Pure Transition Table

| `PageState` | `ActionCommit` | Validation | Resulting `HttpOp` |
| :--- | :--- | :--- | :--- |
| `Entry(form)` | `EnterRoom { mode, msg, tlimit, lturn }` | `Host` + `form.p1_waiting` → `Err(RoomOccupied)`; `Join` + `!form.p1_waiting` → `Ok(HttpOp::Wait { reason: WaitingForHost })`. | If joining (`p1_waiting`): `POST room_url` form `ACTION=ENTORY, NAME, PASS, TEAM=0`. If hosting: `POST room_url` form `ACTION=ENTORY, NAME, PASS, MSG, TLIMIT, L_TURN, TEAM=0`. |
| `RedirectPdinput { location, sim }` | `RegisterParty { slot }` | `slot >= 1` (`CBAN=1` selects `PD0` cookie); `same_origin(room_url, location)` MUST hold (else `Err(CrossOriginRedirect)`). | `POST <location without query/fragment>` raw body `ACTION=RE&CBAN={slot}&PD=&sim={euc_jp(sim)}&CH=on&submit=%B7%E8%C4%EA`. |
| `RedirectOther { location }` | `FollowRedirect` | `same_origin(room_url, location)` MUST hold. | `GET location`. |
| `PreviewCheck(form)` | `SubmitPreview { picked: Vec<usize> }` | `1 <= picked.len() <= 3` (standard NC2000 = 3; supports 1v1/2v2 probes), all distinct, `< roster_len` (when roster present); if `form` declared `SENTE`/`P*` controls, verify `SENTE` allows `picked[0]+1` and `P{slot+1}` exists for every bench pick `picked[1..]`. | `POST room_url` form `ACTION=CHECK, NAME, PASS, SENTE={picked[0]+1}` + `[("P{slot+1}", "1") for slot in &picked[1..]]`. |
| `PreviewSelect(form)` | `ConfirmPreview { picked: Vec<usize> }` | `1 <= picked.len() <= 3`, all distinct; if `form.hidden_fields` includes `SENTE` or `P*`, verify they match `picked` exactly (else `Err(SelectConfirmationMismatch)`). | `POST room_url` form `ACTION=SELECT, NAME, PASS, SENTE={picked[0]+1}` + `[("P{slot+1}", "1") for slot in &picked[1..]]`. |
| `BattleTurn(form)` | `SubmitTurn { option_value }` | `option_value` MUST exist in `form.options` AND be playable (`Move` with `pp != Some(0)`, `Switch` with `hp != Some(0)`, or `Auto`). | `POST room_url` form `ACTION={INPUT\|CHANGE\|BATONN}, NAME, PASS, MOVE={option_value}, NOW={form.now_token}`. |
| Non-finished state | `Withdraw` | Allowed on `Entry` / `Waiting*` / `Preview*` / `BattleTurn` / `Redirect*`. | `POST room_url` form `ACTION=TAIJOU, NAME, PASS`. |
| `Finished { reason: MatchEndPage, .. }` | `ResetStaleTitle` | Pre-entry stale result reset. | `GET url_with_action(room_url, "TITLE")`. |
| Any | `FetchCompanion(Pdat \| Llog)` | Built via `url_with_action`. | `GET url_with_action(room_url, "PDAT" \| "LLOG")`. |
| `Waiting*` / `SelectDone` | `Poll` | Always legal. | `GET room_url`. |
| Any mismatched pair | — | Always rejected. | `Err(CommitError::IncompatibleState { .. })`. |

### 6.3 `PDINPUT` Return Resolution & Post Acceptance

- **`resolve_pdinput_return(wire: &HttpWire, pdinput_post_url: &str, room_url: &RoomUrl) -> Result<HttpOp, CommitError>`**:
  - If `!wire.location.trim().is_empty()`: resolve `wire.location` relative to `pdinput_post_url` (NOT `room_url`, since `PDINPUT.cgi` can live in `/_/` while `PS.cgi` lives in `/PBS/_/K/`), enforce `same_origin(room_url, resolved)`, and return `Ok(HttpOp::Get { url: resolved })`.
  - Else: return `Ok(HttpOp::Get { url: room_url.as_str().to_string() })`.
- **`verify_battle_post_accepted(resp_page: &PageState, prev_key: &BattleSubmitKey) -> bool`**:
  - `WaitingTurn` or `Finished` → `true`.
  - `BattleTurn(next)` → `next.submit_key() != *prev_key` (where `BattleSubmitKey = (phase, now_token, options_signature)`).
  - Any other page → `false`.
- **`verify_select_post_outcome(resp_page: &PageState) -> SelectPostOutcome`**:
  - `PreviewSelect(_)`, `ServerError { .. }`, or `Unknown` (including empty bodies) → `SelectPostOutcome::Rejected`.
  - `RedirectOther { .. }` or `RedirectPdinput { .. }` → `SelectPostOutcome::FollowRedirect` (caller must follow redirect before deciding whether `SELECT` was consumed).
  - Any other confirmed post-`SELECT` page → `SelectPostOutcome::Accepted`.

---

## 7. `LLOG` Grammar, Landmines & Canonical Protocol Emission

`decode_llog` executes a **3-stage pure pipeline**:
1. **Structural segmentation**: strip comments → detect first `GoldenRod|Black` `WIN`/`DRAW` banner and truncate post-WIN tail (T9) → strip trailing archive (`PS.html` `戻る`) and in-game (`ps.cgi?action=pdat` `データ` / `ps.cgi?action=slog` `戻る`) footers (T8) → split on `<hr>` → parse header (`parts[0]`, falling back to `preview_fallback`) → drop trailing empty `<hr>` segments → tokenize each `<p align=...>` block into `(align_side, alt_side, lines[(text, bolds)])`.
2. **Declarative event parsing + named landmine passes (`Vec<CastleEvent>`)**: parse every non-empty line into a typed `CastleEvent` variant, resolving owning sides (including Pain Split / Leech Seed dual-HP blocks, Present reversed heal, Roar/Encore inverted `ALT`, confusion cross-block self-hit) **before** running the Focus Band / final-Boom T1 pass!
3. **Deterministic canonical protocol emitter (`LlogState`)**: fold normalized `CastleEvent`s into standard PS protocol lines + summary fields (`players`, `rosters`, `opening_leads`, `turns_seen`, `active_slot`, `appeared`, `last_hp`, `last_cur_hp`, `fainted`, `item_override`, `outcome_banner`, `traps_seen`, `events`, `unknown_lines`).

### 7.1 Explicit Canonical Emission Rules

- **Side precedence**: Default owning side of a block is `eff_side = block.alt_side.or(block.align)` (so a right-aligned block with `ALT="<p1>の"` belongs to P1).
- **Turn boundaries**:
  - Emit `|poke|p1|...`, `|poke|p2|...`, `|teampreview|3` from header.
  - Process Turn 0 (`parts[1]`): lead switches (`|switch|`), switch-in Berserk Gene (`|-enditem|...|Berserk Gene`), switch-in boosts/confusion. If `parts.len() >= 2`, emit `|turn|1`.
  - For each turn `t_idx` in `1..=n_turns` (`parts[t_idx + 1]`):
    - Emit turn events.
    - Flush pending Hyper Beam recharge at end of turn.
    - If `t_idx < n_turns` OR `opts.emit_next_turn_on_tail`: emit `|upkeep` then `|turn|{t_idx + 1}`.
    - Else (`t_idx == n_turns && !opts.emit_next_turn_on_tail`, i.e. mid-turn forced switch or completed archive): if `saw_eot_phase` emit `|upkeep`.
- **Move targets**: `Curse` targets actor iff actor is NOT Ghost-type; moves whose dex `target` is in `{"self", "all", "allySide", "allyTeam", "adjacentAllyOrSelf"}` target actor; all other moves target `active[1 - actor]` (fallback `actor`).
- **HP token formatting & status preservation**:
  - `cur <= 0` → `"{0}/{max} fnt"` (or `"0 fnt"` if `max` unknown).
  - `cur > 0` → `"{cur}/{max}[ {st}]"` or `"{cur}/?[ {st}]"` where `st` is the tracked wire status (`""` if healthy).
  - On `|switch|` / `|drag|`: if HP is empty (`""`) and `st != ""`, immediately follow with `|-status|<ident>|<st>|[silent]`.
- **Explicit `[from]` tags**:
  - `|-heal|`: `|[from] item: Leftovers`, `|[from] item: Gold Berry`, `|[from] item: Berry Juice`, `|[from] item: Berry`, `|[from] drain` (Leech Seed healer), `|[from] move: Rest`.
  - `|-damage|`: `|[from] psn`, `|[from] brn`, `|[from] confusion`, `|[from] Spikes`, `|[from] Sandstorm`, `|[from] Curse`, `|[from] Nightmare`, `|[from] Leech Seed`, `|[from] Recoil`, `|[from] highjumpkick`, `|[from] move: Substitute`, `|[from] move: Belly Drum`, `|[from] move: Bind|[partiallytrapped]`.

### 7.2 Complete Real-World Landmine Catalog

| ID | Landmine | Exact Declarative Rule |
| :--- | :--- | :--- |
| **T1** | Focus Band / False Swipe `HP X→0` & mirrored dual-HP lookahead | Inspect **side-resolved** `CastleEvent`s in the turn: an `HpChange { side, slot, new_hp: 0 }` with NO subsequent `Faint { side, slot }` before a subsequent `HpChange { side, slot }` (same resolved side & slot—fixes mirrored Tyranitar Leech Seed!) or `MoveDecl` represents survival at `1 HP` (`effective_new = 1`, increments `trap1_hp_zero_survive`), **EXCEPT** on the final turn of a `WIN`-bannered log when `cur_move` is `selfdestruct`/`explosion`, `cur_actor == 1 - side`, and `side` has no later non-faint activity in the turn (PS.cgi omits victim's `は倒れた。。` before `WIN!`; emit `|faint|`, increment `trap1_final_boom_omitted_faint`). |
| **T2** | Sketch printed as Attract | `<B>Sp</B>の<B>メロメロ</B>！` followed in the same `<P>` block (or first 2 lines of the next same-side `<P>` block) by `をスケッチした！` rewrites to move `sketch` (increments `trap2_sketch_attract_misprint`). |
| **T3** | Present heal reversed arrow & wrong `ALT` | When `cur_move == present` and an HP line appears inside the **same** `<P>` block as `<B>プレゼント</B>！` (`li > 0`), the HP line belongs to `1 - cur_actor` and the arrow is reversed (`real_old = new_hp, real_new = old_hp`); emit `|-heal|` (increments `trap3_present_reversed_heal`). |
| **T4** | Weather `<P ALIGN="center">` | Weather start/upkeep/end lines have `ALIGN="center"` and no `ALT`; parse regardless of `eff_side` (increments `trap4_center_weather`). |
| **T5** | Curse / Nightmare raw newline | Block line-splitting splits on `<br>` AND `\r?\n` (increments `trap5_curse_nightmare_newline`). |
| **T6** | Roar / Whirlwind & Encore wrong `ALT` | `が戦闘にひきずりだされた！` and `はアンコールをうけた！` carry the attacker's `ALT`; target side is `1 - cur_actor` (fallback `1 - eff_side`; increments `trap6_roar_encore_alt`). |
| **T7** | Special trainer names & Leech Seed miss | Match switch lines and `ALT` against exact raw header player names (checking `align` side first; increments `trap7_player_has_ha` when player name contains `は`). When `cur_move == leechseed` and line contains `うまくきまらなかった`, emit `|-fail|<actor>` and increment `trap7_leech_seed_miss`. |
| **T8** | In-game vs archive `LLOG` footers | Strip both `<p align=right><a href="ps.html">戻る</a></p>` and `<p align=right><a href="ps.cgi?action=pdat">データ</a>[／/]<a href="ps.cgi?action=slog">戻る</a></p>` (arbitrary whitespace/attributes/case) BEFORE `<hr>` splitting so no phantom turn is created. |
| **T9** | Post-WIN double-POST tail | Truncate `LLOG` strictly at the **first** official `GoldenRod|Black` `WIN`/`DRAW` banner (`post_win_truncated = true` when non-footer content followed). |
| **T10** | Confusion self-hit across `<P>` blocks | `はわけもわからず自分を攻撃した！` arms `pending_confusion_self_hit = Some(side)` across `<P>` block boundaries until consumed by the next HP drop or cleared by a move/switch. |
| **T11** | Dual-HP single `<P>` blocks | Pain Split (`おたがいの体力をわかちあった`): 1st HP = `cur_actor`, 2nd HP = `1 - cur_actor`, emit `|-sethp|...|[from] move: Pain Split`. Leech Seed (`たいりょくをうばう`): 1st HP = `eff_side` victim (`|-damage|...|[from] Leech Seed`), 2nd HP = `1 - eff_side` healer (`|-heal|...|[from] drain`). |
| **T12** | Disabled + Encored move abort | `<B>Sp</B>の<B>Move</B>！` immediately followed in the same `<P>` block by `は封じられている！` emits ONLY `|cant|<ident>|Disable` (no `|move|`, no `pending_hyperbeam`). |
| **T13** | Hyper Beam recharge flush | Arm `pending_hyperbeam` on `hyperbeam`; clear on `immune`, `miss`, `fail`, `Protect`, or actor faint; flush `|-mustrecharge|<ident>` before next switch/move/cant-move or at end of turn while actor is active and alive. |
| **T14** | Called moves, headerless 2-turn charges & live Safeguard spelling | `sleeptalk`, `metronome`, `mirrormove` tag the actor's immediately following move with `|[from] move: <Caller>`. Two-turn charge messages (`のまわりを空気がうずまく`, `ひかりを吸収`/`ひかりをきゅうしゅう`, `空高く飛び上がった`/`そらたかく`/`空に飛び立った`, `穴を掘った`/`あなをほった`/`地中に潜った`/`ちちゅうにもぐった`, `首をひっこめた`/`くびをひっこめた`, `激しい光に包まれた`/`激しい光が包む`/`ひかりにつつまれた`) emit `|move|...|[still]` (with caller tag if called) + `|-prepare|`. Safeguard start also accepts live `PS.cgi` spelling `しんぴのヴェールにつつまれた` / `しんぴのベールにつつまれた`. |
| **T15** | Switch-out `tox`→`psn`, Destiny Bond HP=0, & EOT forced-switch `|upkeep|` | Switching/dragging out resets wire `tox`→`psn`. `をみちづれにした！` emits `|-activate|<actor>|move: Destiny Bond` AND sets `last_cur_hp[1 - s][ts] = Some(0)`. On the last turn segment when `!emit_next_turn_on_tail`, emit `|upkeep` iff `saw_eot_phase` (screens end, weather upkeep/end, sandstorm damage, perish countdown, leftovers, natural non-fire thaw, encore end). |
| **T16** | `max_hp` confirmation & `known_max_hp` lifetime | Seed `max_hp` from caller-supplied `opts.known_max_hp`. Otherwise confirm `max_hp` ONLY from (a) first HP event when `has_turn_zero && old_hp >= new_hp` within Gen 2 legal `[lo, hi]` bounds (`lo = (2*base*lv)/100 + lv + 10`, `hi = ((2*base + 30 + 64)*lv)/100 + lv + 10`), (b) Rest full heal within bounds, or (c) any `new_hp > confirmed_max_hp` within bounds. Updating `known_max_hp` on a later turn may backfill earlier `|switch|` denominators, which `sync_llog` surfaces deterministically via `rebuilt = true`. |

### 7.3 Incremental Sync (`sync_llog`)

`LlogCursor` stores `{ players, rosters, opening_leads: [Option<usize>; 2], emitted_lines, turns_seen }`.
1. **Identity check**: `players` trimmed equal, both rosters match `(species_id, level)` element-for-element, AND whenever both `cursor.opening_leads[s]` and `next.opening_leads[s]` are `Some`, they MUST match (prevents cross-game collision between identical-roster rematches with different leads!). Else `Err(SyncError::IdentityMismatch)`.
2. **Form staleness check**: let `min_turns = form.now_token.trim().parse::<u16>().unwrap_or(0) + u16::from(form.phase.is_force_switch())`; if `next.turns_seen < min_turns` → `Err(SyncError::StaleForForm)`.
3. **Non-shrinking check**: if `next.turns_seen < cursor.turns_seen || next.lines.len() < cursor.emitted_lines.len()` → `Err(SyncError::Shrunk)`.
4. **Prefix delta & legitimate rebuilds**:
   - If `next.lines.starts_with(&cursor.emitted_lines)` → `LlogSync { delta: next.lines[cursor.emitted_lines.len()..], rebuilt: false }`.
   - Else (e.g., provisional EOT `|upkeep` before a mid-turn Perish replacement switch, provisional Focus Band turned into final-Explosion KO once `WIN!` arrives, or newly backfilled `known_max_hp`) → `LlogSync { delta: next.lines, rebuilt: true }`.
   - **Fixed-evidence `<hr>`-slice invariant**: When slicing completed turns at `<hr>` boundaries with fixed `known_max_hp` and `emit_next_turn_on_tail = true` (prior to terminal WIN-banner Explosion override), `next.lines` MUST extend `cursor.emitted_lines` strictly with `rebuilt == false`.

---

## 8. Standalone CLI & Real-Log E2E Verification Contract

### 8.1 Standalone Binary (`castle-wire`)

Provides deterministic JSON / PS protocol stdout with non-zero exit on parse/contract error:
- `castle-wire decode-http [--file PATH]`
- `castle-wire decode-page --room-url URL [--status 200] [--location STR] [--euc-jp] [--file PATH]`
- `castle-wire decode-pdat [--euc-jp] [--file PATH]`
- `castle-wire decode-llog [--emit-next-turn] [--euc-jp] [--format json|ps] [--file PATH]`
- `castle-wire commit --room-url URL --name NAME --pass PASS --commit-json JSON [--euc-jp] [--file PATH]`
- `castle-wire encode-pd0 [--file TEAM_JSON]`
- `castle-wire verify-corpus --dir DIR [--incremental] [--strict]` (emits ONE compact structured JSON summary line to stdout; returns non-zero if any parse error, unknown event, or fixed-evidence incremental prefix violation occurs)

### 8.2 Mandatory E2E Verification Gates

1. **737 Real Archive Logs (`data/pbs-castle-logs/logs/*.html`)**:
   - 0 decode errors, 0 `CastleEvent::Unknown` across all 96,295 lines.
   - Turn-by-turn `<hr>` slicing (injecting live `データ／戻る` footer, excluding post-final-Boom WIN rewrite) passes `sync_llog` with `rebuilt == false` on every completed turn boundary.
   - Differential parity against `tools/pbs-shadow-replay.py` across all 711 unique trajectories: exact match on `players`, `turns`, `outcome_kind`, `winner_side`, `post_win_truncated`, `traps_seen`, and per-mon `picked`/`fainted`/`cur_hp`/`max_hp` (verified directly against `parse_and_replay_log`'s `sides` and report).
2. **15 Live Captured HTML Fixtures (`castle_live_v1/*.html`)**:
   - Note: `12_llog_midgame_live.html` and `14_llog_final_win.html` are byte-identical (both include the final `WIN!` banner); nonterminal midgame `LLOG` transitions are tested by slicing `12`/`14` and the 737 logs before the terminal banner.
   - Every fixture decodes to the expected `PageState` / `PdatState` / `LlogState`.
   - Every actionable form page (`01`, `03`, `05`, `06`, `07`, `10`, `11`, `13`) passes `decode_page -> commit_action -> HttpOp`, verifying that every form-declared field & value in `HttpOp` matches the submitted `<form>`'s actual HTML controls (separating form-declared controls from client-added `NAME`/`PASS`/`TEAM`).
3. **11 Probe Manifests (`crates/engine/tests/fixtures/castle/probe12*.manifest.json`)**:
   - Every `INPUT` / `CHANGE` / `BATONN` option list (adapted to `<select name="MOVE">`) and every non-null flattened `PDAT` array (`decode_pdat_flat_rows`) decodes cleanly and passes `commit_action`.
4. **Adversarial & Mutation Robustness**:
   - Arbitrary `<!-- ... -->` comment injection into all page types (including preview, outcome, PDAT, LLOG), fullwidth/halfwidth & dash variants, missing closing tags, typo tags (`</>`,`</rt>`,`Aaction=`), conflicting/truncated/EOF-delimited HTTP framing, special trainer names (`DRAW`, `A−1`, `は`/`の`), mirrored dual-HP Leech Seed, and cross-origin redirect rejection.
