//! Stateless Gym Leader's Castle (`PS.cgi`) HTML / PDAT parser and Japanese vocabulary.
//! Zero battle state, zero game rules, zero silent species fallbacks.

use std::collections::HashMap;
use std::sync::OnceLock;

use encoding_rs::EUC_JP;
use regex::Regex;
use serde::Serialize;
use url::Url;

use crate::assets::{i18n_ja, raw_dex_json};
use crate::castle::http::HttpResponse;

pub struct JpDict {
    /// Normalized JP name (fullwidth ASCII folded, dashes -> `ー`, `♂`/`♀` preserved) -> species id.
    pub species_by_jp: HashMap<String, String>,
    /// Canonical English species display name by species id (`"Snorlax"`, `"Porygon2"`, ...).
    pub species_name_by_id: HashMap<String, String>,
    /// Normalized JP name -> move id.
    pub moves_by_jp: HashMap<String, String>,
    /// Canonical English move display name by move id (`"Body Slam"`, `"Thunderbolt"`, ...).
    pub move_name_by_id: HashMap<String, String>,
    /// Normalized JP name -> item id.
    pub items_by_jp: HashMap<String, String>,
    /// Canonical English item display name by item id (`"Leftovers"`, `"Mint Berry"`, ...).
    pub item_name_by_id: HashMap<String, String>,
}

impl JpDict {
    /// Look up species id while handling BOTH `ニドラン♂`/`ニドラン♀` AND trailing gender symbols
    /// like `カビゴン♂` or `サンダース♀` without ever colliding Nidoran-M and Nidoran-F.
    pub fn lookup_species(&self, raw: &str) -> Option<&str> {
        let key = norm_jp_keep_gender(raw);
        if let Some(id) = self.species_by_jp.get(&key) {
            return Some(id.as_str());
        }
        // Strip ONE trailing gender symbol (e.g. `カビゴン♂` -> `カビゴン`, `ニドラン♂♂` -> `ニドラン♂`).
        let trimmed = key
            .strip_suffix('♂')
            .or_else(|| key.strip_suffix('♀'));
        if let Some(t) = trimmed {
            if let Some(id) = self.species_by_jp.get(t) {
                return Some(id.as_str());
            }
        }
        None
    }

    pub fn lookup_move(&self, raw: &str) -> Option<&str> {
        let key = norm_jp(raw);
        self.moves_by_jp.get(&key).map(String::as_str)
    }

    pub fn lookup_item(&self, raw: &str) -> Option<&str> {
        let key = norm_jp(raw);
        self.items_by_jp.get(&key).map(String::as_str)
    }

    pub fn species_display<'a>(&'a self, id: &'a str) -> &'a str {
        self.species_name_by_id
            .get(id)
            .map(String::as_str)
            .unwrap_or(id)
    }

    pub fn move_display<'a>(&'a self, id: &'a str) -> &'a str {
        self.move_name_by_id
            .get(id)
            .map(String::as_str)
            .unwrap_or(id)
    }

    pub fn item_display<'a>(&'a self, id: &'a str) -> &'a str {
        self.item_name_by_id
            .get(id)
            .map(String::as_str)
            .unwrap_or(id)
    }
}

pub fn jp_dict() -> &'static JpDict {
    static DICT: OnceLock<JpDict> = OnceLock::new();
    DICT.get_or_init(|| {
        let i18n = i18n_ja();
        let raw_dex = raw_dex_json();

        let mut species_by_jp = HashMap::new();
        for (id, jp) in &i18n.species {
            species_by_jp.insert(norm_jp_keep_gender(jp), id.clone());
        }
        let mut species_name_by_id = HashMap::new();
        if let Some(obj) = raw_dex.get("species").and_then(|v| v.as_object()) {
            for (id, entry) in obj {
                if let Some(name) = entry.get("name").and_then(|v| v.as_str()) {
                    species_name_by_id.insert(id.clone(), name.to_string());
                }
            }
        }

        let mut moves_by_jp = HashMap::new();
        for (id, jp) in &i18n.moves {
            if id.starts_with("hiddenpower") && id != "hiddenpower" {
                continue;
            }
            moves_by_jp.insert(norm_jp(jp), id.clone());
        }
        for (jp, id) in [
            ("めざめるパワー", "hiddenpower"),
            ("オウムがえし", "mirrormove"),
            ("オウム返し", "mirrormove"),
            ("はっぱカッター", "razorleaf"),
            ("10まんボルト", "thunderbolt"),
            ("テクスチャー2", "conversion2"),
            ("とびひざげり", "highjumpkick"),
            ("とびげり", "jumpkick"),
            ("だいばくはつ", "explosion"),
            ("じばく", "selfdestruct"),
            ("のしかかり", "bodyslam"),
            ("すてみタックル", "doubleedge"),
            ("ばくれつパンチ", "dynamicpunch"),
            ("くろいまなざし", "meanlook"),
            ("クモのす", "spiderweb"),
            ("こうそくスピン", "rapidspin"),
            ("しんぴのまもり", "safeguard"),
            ("しろいきり", "mist"),
            ("ひかりのかべ", "lightscreen"),
            ("リフレクター", "reflect"),
            ("やどりぎのタネ", "leechseed"),
            ("まきびし", "spikes"),
            ("いやしのすず", "healbell"),
            ("ほろびのうた", "perishsong"),
            ("みちづれ", "destinybond"),
            ("はらだいこ", "bellydrum"),
            ("いたみわけ", "painsplit"),
        ] {
            moves_by_jp.insert(norm_jp(jp), id.to_string());
        }
        let mut move_name_by_id = HashMap::new();
        if let Some(obj) = raw_dex.get("moves").and_then(|v| v.as_object()) {
            for (id, entry) in obj {
                if let Some(name) = entry.get("name").and_then(|v| v.as_str()) {
                    move_name_by_id.insert(id.clone(), name.to_string());
                }
            }
        }

        // Complete Castle / PBS item vocabulary (aligned with tools/pbs-shadow-replay.py).
        let mut items_by_jp = HashMap::new();
        for (id, jp) in &i18n.items {
            items_by_jp.insert(norm_jp(jp), id.clone());
        }
        for (jp, id) in [
            ("くろいめがね", "blackglasses"),
            ("きのみ", "berry"),
            ("おうごんのみ", "goldberry"),
            ("おうごんのきのみ", "goldberry"),
            ("きのみジュース", "berryjuice"),
            ("きせきのみ", "miracleberry"),
            ("きせきのきのみ", "miracleberry"),
            ("はっかのみ", "mintberry"),
            ("はっかのきのみ", "mintberry"),
            ("まひなおしのみ", "przcureberry"),
            ("まひなおしのきのみ", "przcureberry"),
            ("どくけしのみ", "psncureberry"),
            ("どくけしのきのみ", "psncureberry"),
            ("にがいきのみ", "bitterberry"),
            ("こおったきのみ", "iceberry"),
            ("こおりなおしのみ", "iceberry"),
            ("こおりなおしのきのみ", "iceberry"),
            ("やけたきのみ", "burntberry"),
            ("やけどなおしのみ", "burntberry"),
            ("やけどなおしのきのみ", "burntberry"),
            ("ふしぎなきのみ", "mysteryberry"),
            ("ふしぎのきのみ", "mysteryberry"),
            ("はかいのいでんし", "berserkgene"),
            ("たべのこし", "leftovers"),
            ("ひかりのこな", "brightpowder"),
            ("せんせいのツメ", "quickclaw"),
            ("きあいのハチマキ", "focusband"),
            ("みずたまリボン", "polkadotbow"),
            ("ピンクのリボン", "pinkbow"),
            ("はながらメール", "mail"),
            ("はながらボール", "mail"),
            ("パークボール", "sportball"),
            ("コンペボール", "sportball"),
            ("なみのりメール", "surfmail"),
            ("みずいろメール", "litebluemail"),
            ("にがおえメール", "portraitmail"),
            ("ラブリーメール", "lovelymail"),
            ("ブイメール", "eonmail"),
            ("へんしんメール", "morphmail"),
            ("あおぞらメール", "blueskymail"),
            ("おんぷメール", "musicmail"),
            ("まぼろしメール", "miragemail"),
        ] {
            items_by_jp.insert(norm_jp(jp), id.to_string());
        }
        let mut item_name_by_id = HashMap::new();
        if let Some(obj) = raw_dex.get("items").and_then(|v| v.as_object()) {
            for (id, entry) in obj {
                if let Some(name) = entry.get("name").and_then(|v| v.as_str()) {
                    item_name_by_id.insert(id.clone(), name.to_string());
                }
            }
        }

        JpDict {
            species_by_jp,
            species_name_by_id,
            moves_by_jp,
            move_name_by_id,
            items_by_jp,
            item_name_by_id,
        }
    })
}

pub fn strip_html_tags(s: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"<[^>]*>").unwrap());
    re.replace_all(s, "").into_owned()
}

pub fn strip_html_comments(s: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?s)<!--.*?-->").unwrap());
    re.replace_all(s, "").into_owned()
}

/// Fold fullwidth ASCII/digits (`０-９`, `Ａ-Ｚ`, `ａ-ｚ`, `！`..`～`) to ASCII.
pub fn fold_fullwidth_ascii(s: &str) -> String {
    s.chars()
        .map(|c| match c as u32 {
            0xFF01..=0xFF5E => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            0x3000 => ' ',
            _ => c,
        })
        .collect()
}

fn norm_jp_inner(s: &str, keep_gender: bool) -> String {
    let stripped = strip_html_tags(s);
    let mut out = String::with_capacity(stripped.len());
    for ch in stripped.chars() {
        let ch = match ch as u32 {
            0xFF10..=0xFF19 | 0xFF21..=0xFF3A | 0xFF41..=0xFF5A => {
                char::from_u32(ch as u32 - 0xFEE0).unwrap_or(ch)
            }
            _ => ch,
        };
        match ch {
            '\u{2212}' | '\u{ff0d}' | '\u{2015}' | '\u{2010}' | '\u{2013}' | '\u{2014}' | '-' => {
                out.push('ー')
            }
            '◯' | '○' | '●' | '\u{3000}' => {}
            '♂' | '♀' if !keep_gender => {}
            c if c.is_whitespace() => {}
            c => out.push(c),
        }
    }
    out
}

/// Normalize Japanese move/item strings (folds fullwidth digits/letters & dashes, strips spaces/markers).
pub fn norm_jp(s: &str) -> String {
    norm_jp_inner(s, false)
}

/// Normalize Japanese species strings while preserving `♂`/`♀` (prevents Nidoran-M/F collision).
pub fn norm_jp_keep_gender(s: &str) -> String {
    norm_jp_inner(s, true)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PageKind {
    RedirectPdinput { location: String, sim: String },
    RedirectOther { location: String },
    Finished { reason: String },
    Error { error_text: String },
    WaitingEntry,
    WaitingSelect,
    SelectDone,
    WaitingTurn,
    Entory { p1_waiting: bool, p1_name: Option<String> },
    TeamPreviewCheck,
    TeamPreviewSelect,
    BattleInput,
    BattleChange,
    BattleBatonn,
    Unknown,
}

#[derive(Clone, Debug)]
pub struct ClassifiedPage {
    pub kind: PageKind,
    pub html: String,
    pub recovered_from: Option<String>,
}

pub fn classify_page(res: &HttpResponse, room_url: &str) -> ClassifiedPage {
    let loc = res.location.trim();
    let html = res.html.clone();
    let base = Url::parse(room_url).ok();

    if matches!(res.status_code, 301 | 302) && !loc.is_empty() {
        let resolved = base
            .as_ref()
            .and_then(|b| b.join(loc).ok())
            .map(|u| u.to_string())
            .unwrap_or_else(|| loc.to_string());
        if loc.to_ascii_lowercase().contains("pdinput.cgi") {
            let sim = Url::parse(&resolved)
                .ok()
                .and_then(|u| extract_query_param_euc_jp(&u, "sim"))
                .unwrap_or_default();
            return ClassifiedPage {
                kind: PageKind::RedirectPdinput {
                    location: resolved,
                    sim,
                },
                html,
                recovered_from: None,
            };
        }
        if loc.to_ascii_lowercase().contains("ps.html") {
            return ClassifiedPage {
                kind: PageKind::Finished {
                    reason: "redirect_ps_html".to_string(),
                },
                html,
                recovered_from: None,
            };
        }
        return ClassifiedPage {
            kind: PageKind::RedirectOther { location: resolved },
            html,
            recovered_from: None,
        };
    }

    let active_html = strip_html_comments(&html);

    static RE_ERR_TITLE: OnceLock<Regex> = OnceLock::new();
    static RE_ERR_BODY: OnceLock<Regex> = OnceLock::new();
    static RE_ACTION_ANY: OnceLock<Regex> = OnceLock::new();
    static RE_WAIT_ENTRY: OnceLock<Regex> = OnceLock::new();
    static RE_WAIT_TURN_TITLE: OnceLock<Regex> = OnceLock::new();
    static RE_ENTORY_WAIT: OnceLock<Regex> = OnceLock::new();
    static RE_META_REFRESH: OnceLock<Regex> = OnceLock::new();
    static RE_END_BANNER: OnceLock<Regex> = OnceLock::new();

    let re_err_title = RE_ERR_TITLE
        .get_or_init(|| Regex::new(r"(?i)<(?:title|h1)>\s*ERROR!\s*</(?:title|h1)>").unwrap());
    let re_err_body = RE_ERR_BODY
        .get_or_init(|| Regex::new(r"(?is)<h1>\s*ERROR!\s*</h1>\s*(.*?)(?:<hr|</body|$)").unwrap());
    let re_action_any =
        RE_ACTION_ANY.get_or_init(|| Regex::new(r#"(?i)name\s*=\s*["']?ACTION["']?\b"#).unwrap());
    let re_wait_entry =
        RE_WAIT_ENTRY.get_or_init(|| Regex::new(r"エントリー(?:完了)?しました").unwrap());
    let re_wait_turn_title = RE_WAIT_TURN_TITLE
        .get_or_init(|| Regex::new(r"(?i)<title\b[^>]*>[^<]*入力待ち[^<]*</title>").unwrap());
    let re_entory_wait = RE_ENTORY_WAIT
        .get_or_init(|| Regex::new(r"(?i)<font[^>]*>\s*([^<\s]+?)さんがエントリーしています。").unwrap());
    let re_meta_refresh = RE_META_REFRESH
        .get_or_init(|| Regex::new(r#"(?i)<meta\b[^>]*http-equiv\s*=\s*["']?\s*refresh"#).unwrap());
    // Match official Castle end banner strictly inside ONE `<font Color="GoldenRod|Black">`
    // element with whole-word WIN/LOSE/DRAW tokens (never crosses `</font>` or matches `CLOSE`).
    let re_end_banner = RE_END_BANNER.get_or_init(|| {
        Regex::new(r#"(?is)<font[^>]*color\s*=\s*["']?(?:goldenrod|black)["']?[^>]*>[^<]*(?:ＷＩＮ|ＬＯＳＥ|ＤＲＡＷ|\bWIN!|\bWIN\b|\bLOSE\b|\bDRAW\b)[^<]*</font>"#).unwrap()
    });

    if re_err_title.is_match(&active_html) {
        let err_text = re_err_body
            .captures(&active_html)
            .and_then(|c| c.get(1))
            .map(|m| {
                strip_html_tags(m.as_str())
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_else(|| "ERROR".to_string());
        return ClassifiedPage {
            kind: PageKind::Error {
                error_text: err_text,
            },
            html,
            recovered_from: None,
        };
    }

    if re_end_banner.is_match(&active_html)
        || active_html.to_ascii_uppercase().contains("PS.CGI?ACTION=END")
    {
        return ClassifiedPage {
            kind: PageKind::Finished {
                reason: "match_end_page".to_string(),
            },
            html,
            recovered_from: None,
        };
    }

    if re_wait_entry.is_match(&active_html) && !re_action_any.is_match(&active_html) {
        return ClassifiedPage {
            kind: PageKind::WaitingEntry,
            html,
            recovered_from: None,
        };
    }
    if active_html.contains("入力終了、相手の入力を待って下さい") {
        return ClassifiedPage {
            kind: PageKind::WaitingSelect,
            html,
            recovered_from: None,
        };
    }
    if active_html.contains("入力が完了しました") && !re_action_any.is_match(&active_html) {
        return ClassifiedPage {
            kind: PageKind::SelectDone,
            html,
            recovered_from: None,
        };
    }
    if active_html.contains("相手の入力を待っています") || re_wait_turn_title.is_match(&active_html) {
        return ClassifiedPage {
            kind: PageKind::WaitingTurn,
            html,
            recovered_from: None,
        };
    }

    if let Some(action_val) = extract_known_action_value(&active_html) {
        let kind = match action_val {
            "ENTORY" => {
                let p1_name = re_entory_wait
                    .captures(&active_html)
                    .and_then(|c| c.get(1))
                    .map(|m| m.as_str().trim().to_string());
                PageKind::Entory {
                    p1_waiting: p1_name.is_some(),
                    p1_name,
                }
            }
            "CHECK" => PageKind::TeamPreviewCheck,
            "SELECT" => PageKind::TeamPreviewSelect,
            "BATONN" => PageKind::BattleBatonn,
            "CHANGE" => PageKind::BattleChange,
            "INPUT" => PageKind::BattleInput,
            _ => PageKind::Unknown,
        };
        if kind != PageKind::Unknown {
            return ClassifiedPage {
                kind,
                html,
                recovered_from: None,
            };
        }
    }

    if re_meta_refresh.is_match(&active_html) {
        if active_html.contains("エントリー待ち") && active_html.contains("対戦者を待っています")
        {
            return ClassifiedPage {
                kind: PageKind::WaitingEntry,
                html,
                recovered_from: None,
            };
        }
        if active_html.contains("使用ポケモン選択")
            && active_html.contains("更新")
            && !re_action_any.is_match(&active_html)
        {
            return ClassifiedPage {
                kind: PageKind::WaitingSelect,
                html,
                recovered_from: None,
            };
        }
    }

    let bt = parse_battle_turn_html(&active_html);
    if !bt.options.is_empty() && !bt.now_val.is_empty() {
        let all_switches = bt.options.iter().all(|o| o.kind == OptionKind::Switch);
        let kind = if all_switches {
            PageKind::BattleChange
        } else {
            PageKind::BattleInput
        };
        return ClassifiedPage {
            kind,
            html,
            recovered_from: Some("form_select_recovery".to_string()),
        };
    }

    ClassifiedPage {
        kind: PageKind::Unknown,
        html,
        recovered_from: None,
    }
}

fn extract_query_param_euc_jp(url: &Url, target_key: &str) -> Option<String> {
    let query = url.query()?;
    for pair in query.split('&') {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if k == target_key {
            let bytes = v.as_bytes();
            let mut raw = Vec::with_capacity(bytes.len());
            let mut i = 0;
            while i < bytes.len() {
                if bytes[i] == b'+' {
                    raw.push(b' ');
                    i += 1;
                } else if bytes[i] == b'%' && i + 2 < bytes.len() {
                    if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                        if let Ok(b) = u8::from_str_radix(hex, 16) {
                            raw.push(b);
                            i += 3;
                            continue;
                        }
                    }
                    raw.push(bytes[i]);
                    i += 1;
                } else {
                    raw.push(bytes[i]);
                    i += 1;
                }
            }
            let (decoded, _, _) = EUC_JP.decode(&raw);
            return Some(decoded.into_owned());
        }
    }
    None
}

fn extract_input_values(active_html: &str, target_name: &str) -> Vec<String> {
    static RE_INPUT_TAG: OnceLock<Regex> = OnceLock::new();
    static RE_ATTR: OnceLock<Regex> = OnceLock::new();
    let re_input = RE_INPUT_TAG
        .get_or_init(|| Regex::new(r#"(?i)<input\b((?:"[^"]*"|'[^']*'|[^>"'])*)>"#).unwrap());
    let re_attr = RE_ATTR.get_or_init(|| {
        Regex::new(r#"([A-Za-z_:][\w:.-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))"#).unwrap()
    });

    let mut found = Vec::new();
    for tag in re_input.captures_iter(active_html) {
        let attrs = &tag[1];
        let mut matched_name = false;
        let mut val: Option<String> = None;
        for a in re_attr.captures_iter(attrs) {
            let k = &a[1];
            let v = a
                .get(2)
                .or_else(|| a.get(3))
                .or_else(|| a.get(4))
                .map(|m| m.as_str())
                .unwrap_or("");
            if k.eq_ignore_ascii_case("name") && v.eq_ignore_ascii_case(target_name) {
                matched_name = true;
            } else if k.eq_ignore_ascii_case("value") {
                val = Some(v.trim().to_string());
            }
        }
        if matched_name {
            if let Some(v) = val {
                found.push(v);
            }
        }
    }
    found
}

fn extract_known_action_value(active_html: &str) -> Option<&'static str> {
    let vals: Vec<String> = extract_input_values(active_html, "ACTION")
        .into_iter()
        .map(|v| v.to_ascii_uppercase())
        .collect();
    for &known in &["ENTORY", "CHECK", "SELECT", "BATONN", "CHANGE", "INPUT"] {
        if vals.iter().any(|v| v == known) {
            return Some(known);
        }
    }
    None
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PreviewMonInfo {
    pub species: String,
    pub species_id: String,
    pub species_jp_norm: String,
    pub level: u8,
    pub gender: String,
    pub item_flag: bool,
}

#[derive(Clone, Debug)]
pub struct ParsedPreview {
    pub p1_name: String,
    pub p2_name: String,
    pub p1_mons: Vec<PreviewMonInfo>,
    pub p2_mons: Vec<PreviewMonInfo>,
}

/// Parse roster header from either `CHECK` preview page or `LLOG` header (`parts[0]`).
pub fn parse_team_preview_html(html: &str) -> Result<ParsedPreview, String> {
    static RE_NAMES: OnceLock<Regex> = OnceLock::new();
    static RE_VALIGN_OPEN: OnceLock<Regex> = OnceLock::new();
    static RE_TD_END: OnceLock<Regex> = OnceLock::new();
    let re_names = RE_NAMES.get_or_init(|| {
        Regex::new(r#"(?is)<tr[^>]*>\s*<t[dh][^>]*>\s*(.*?)\s*</t[dh]>\s*<td[^>]*rowspan\s*=\s*["']?2["']?[^>]*>.*?</td>\s*<t[dh][^>]*>\s*(.*?)\s*</t[dh]>\s*</tr>"#).unwrap()
    });
    let re_valign_open = RE_VALIGN_OPEN.get_or_init(|| {
        Regex::new(r#"(?i)<td[^>]*valign\s*=\s*["']?middle["']?[^>]*>"#).unwrap()
    });
    let re_td_end = RE_TD_END.get_or_init(|| Regex::new(r"(?i)</t[dh]>|</tr>|</table>").unwrap());

    let mut p1_name = "P1".to_string();
    let mut p2_name = "P2".to_string();
    if let Some(c) = re_names.captures(html) {
        let n1 = strip_html_tags(&c[1]).trim().to_string();
        let n2 = strip_html_tags(&c[2]).trim().to_string();
        if !n1.is_empty() {
            p1_name = n1;
        }
        if !n2.is_empty() {
            p2_name = n2;
        }
    }

    // PS.cgi omits `</TD>` between the two `<TD VALIGN="middle">` roster cells, so locate
    // each opening tag start offset rather than consuming the next `<TD` in a non-greedy regex.
    let opens: Vec<(usize, usize)> = re_valign_open
        .find_iter(html)
        .map(|m| (m.start(), m.end()))
        .collect();
    if opens.len() < 2 {
        return Err(format!(
            "preview header missing 2 roster cells (found {})",
            opens.len()
        ));
    }
    let slice_cell = |idx: usize| -> &str {
        let start = opens[idx].1;
        let next_open = opens.get(idx + 1).map(|(s, _)| *s).unwrap_or(html.len());
        let region = &html[start..next_open];
        match re_td_end.find(region) {
            Some(m) => &region[..m.start()],
            None => region,
        }
    };

    let p1_mons = parse_preview_cell(slice_cell(0))?;
    let p2_mons = parse_preview_cell(slice_cell(1))?;
    if p1_mons.is_empty() || p2_mons.is_empty() {
        return Err(format!(
            "empty parsed roster (p1={}, p2={})",
            p1_mons.len(),
            p2_mons.len()
        ));
    }
    Ok(ParsedPreview {
        p1_name,
        p2_name,
        p1_mons,
        p2_mons,
    })
}

fn parse_preview_cell(cell: &str) -> Result<Vec<PreviewMonInfo>, String> {
    static RE_TT: OnceLock<Regex> = OnceLock::new();
    static RE_BR: OnceLock<Regex> = OnceLock::new();
    static RE_LV: OnceLock<Regex> = OnceLock::new();
    static RE_SPLIT: OnceLock<Regex> = OnceLock::new();
    let re_tt = RE_TT.get_or_init(|| Regex::new(r"(?is)<tt>(.*?)</tt>").unwrap());
    let re_br = RE_BR.get_or_init(|| Regex::new(r"(?i)<br\s*/?>").unwrap());
    let re_lv = RE_LV.get_or_init(|| Regex::new(r"(?i)LV\s*(\d+)").unwrap());
    let re_split = RE_SPLIT.get_or_init(|| Regex::new(r"(?i)<b>|LV\s*\d+").unwrap());

    let dict = jp_dict();
    let raw_lines: Vec<String> = {
        let tt_hits: Vec<String> = re_tt
            .captures_iter(cell)
            .map(|c| c[1].replace(['\r', '\n'], "").trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !tt_hits.is_empty() {
            tt_hits
        } else {
            re_br
                .split(cell)
                .map(|s| s.replace(['\r', '\n'], "").trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        }
    };

    let mut mons = Vec::with_capacity(raw_lines.len());
    for line in raw_lines {
        let folded = fold_fullwidth_ascii(&line);
        let item_flag = line.contains('◯') || line.contains('○') || line.contains('●');
        let level = re_lv
            .captures(&folded)
            .and_then(|c| c[1].parse::<u8>().ok())
            .unwrap_or(50);
        let before_lv = re_split.split(&folded).next().unwrap_or(&folded);
        let before_lv_plain = strip_html_tags(before_lv);
        let sp_id = dict
            .lookup_species(&before_lv_plain)
            .ok_or_else(|| format!("unknown species in preview cell: `{before_lv_plain}`"))?
            .to_string();
        // For Nidoran-M / Nidoran-F, gender is intrinsic to species; otherwise inspect ♂/♀.
        let gender = if sp_id == "nidoranm" {
            "M"
        } else if sp_id == "nidoranf" {
            "F"
        } else if before_lv_plain.contains('♂') {
            "M"
        } else if before_lv_plain.contains('♀') {
            "F"
        } else {
            ""
        }
        .to_string();
        let species = dict.species_display(&sp_id).to_string();
        let species_jp_norm = if sp_id == "nidoranm" || sp_id == "nidoranf" {
            norm_jp_keep_gender(&before_lv_plain)
                .trim_end_matches(|c| {
                    // If rendered as `ニドラン♂♂`, keep one `♂`
                    (sp_id == "nidoranm" && c == '♂') || (sp_id == "nidoranf" && c == '♀')
                })
                .to_string()
                + if sp_id == "nidoranm" { "♂" } else { "♀" }
        } else {
            norm_jp(&before_lv_plain)
        };
        mons.push(PreviewMonInfo {
            species,
            species_id: sp_id,
            species_jp_norm,
            level,
            gender,
            item_flag,
        });
    }
    Ok(mons)
}

pub fn parse_status_text(raw: &str) -> String {
    let s = strip_html_tags(raw)
        .replace([' ', '\t', '\r', '\n', '\u{3000}', '[', ']'], "");
    if s.is_empty() || s == "通常" {
        return String::new();
    }
    if s.contains("ひんし") || s.contains("瀕死") || s.contains("FNT") {
        return "fnt".to_string();
    }
    if s.contains("ねむり") || s.contains("眠") {
        return "slp".to_string();
    }
    if s.contains("まひ") || s.contains("麻痺") {
        return "par".to_string();
    }
    if s.contains("こおり") || s.contains("氷") || s.contains("凍") {
        return "frz".to_string();
    }
    if s.contains("やけど") || s.contains("火傷") {
        return "brn".to_string();
    }
    if s.contains("猛毒") || s.contains("もうどく") {
        return "tox".to_string();
    }
    if s.contains("どく") || s.contains("毒") {
        return "psn".to_string();
    }
    String::new()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OptionKind {
    Move,
    Switch,
    Auto,
    Other,
}

#[derive(Clone, Debug, Serialize)]
pub struct PbsOption {
    pub value: String,
    pub label: String,
    pub kind: OptionKind,
    pub slot_index: usize,
    pub move_id: Option<String>,
    pub pp: Option<i32>,
    pub species_id: Option<String>,
    pub hp: Option<i32>,
    pub max_hp: Option<i32>,
    pub status: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ActiveSideSummary {
    pub species_id: Option<String>,
    pub gender: String,
    pub level: u8,
    pub hp: Option<i32>,
    pub max_hp: Option<i32>,
    pub status: String,
    pub status_parsed: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ParsedBattleTurn {
    pub now_val: String,
    pub options: Vec<PbsOption>,
    pub sides: [ActiveSideSummary; 2],
}

pub fn parse_battle_turn_html(html: &str) -> ParsedBattleTurn {
    let active_html = strip_html_comments(html);

    static RE_SELECT: OnceLock<Regex> = OnceLock::new();
    static RE_OPT: OnceLock<Regex> = OnceLock::new();
    static RE_PP: OnceLock<Regex> = OnceLock::new();
    static RE_HP_OPT: OnceLock<Regex> = OnceLock::new();
    static RE_TR_OPEN: OnceLock<Regex> = OnceLock::new();
    static RE_TD_OPEN: OnceLock<Regex> = OnceLock::new();
    static RE_TD_END: OnceLock<Regex> = OnceLock::new();
    static RE_TR_END: OnceLock<Regex> = OnceLock::new();
    static RE_HP_ROW: OnceLock<Regex> = OnceLock::new();
    static RE_ST_ROW: OnceLock<Regex> = OnceLock::new();
    static RE_LV: OnceLock<Regex> = OnceLock::new();

    let re_select = RE_SELECT.get_or_init(|| {
        Regex::new(r#"(?is)<select[^>]*name\s*=\s*["']?MOVE["']?[^>]*>(.*?)</select>"#).unwrap()
    });
    let re_opt = RE_OPT.get_or_init(|| {
        Regex::new(r#"(?i)<option[^>]*value\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))[^>]*>([^<\r\n]*)"#).unwrap()
    });
    let re_pp = RE_PP.get_or_init(|| Regex::new(r"\[\s*(\d+)\s*\]").unwrap());
    let re_hp_opt = RE_HP_OPT.get_or_init(|| Regex::new(r"\[\s*(\d+)\s*[/／]\s*(\d+)\s*\]").unwrap());
    let re_tr_open = RE_TR_OPEN.get_or_init(|| Regex::new(r"(?i)<tr\b[^>]*>").unwrap());
    let re_tr_end = RE_TR_END.get_or_init(|| Regex::new(r"(?i)</tr>|</table>").unwrap());
    let re_td_open = RE_TD_OPEN.get_or_init(|| Regex::new(r"(?i)<t[dh]\b[^>]*>").unwrap());
    let re_td_end = RE_TD_END.get_or_init(|| Regex::new(r"(?i)</t[dh]>|</tr>|</table>").unwrap());
    let re_hp_row = RE_HP_ROW.get_or_init(|| {
        Regex::new(r"(?is)<tr[^>]*>\s*<td[^>]*>\s*(?:<[^>]+>\s*)*(?:ＨＰ|HP)\s*(\d+)\s*[/／]\s*(\d+)\s*(?:<[^>]+>\s*)*</td>\s*<td[^>]*>\s*(?:<[^>]+>\s*)*(?:ＨＰ|HP)\s*(\d+)\s*[/／]\s*(\d+)\s*(?:<[^>]+>\s*)*</td>\s*</tr>").unwrap()
    });
    let re_st_row = RE_ST_ROW.get_or_init(|| {
        Regex::new(r"(?is)^\s*<tr[^>]*>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>\s*</tr>").unwrap()
    });
    let re_lv = RE_LV.get_or_init(|| Regex::new(r"(?i)L(\d+)").unwrap());

    let dict = jp_dict();
    let now_val = extract_input_values(&active_html, "NOW")
        .into_iter()
        .next()
        .unwrap_or_default();

    let mut options = Vec::new();
    if let Some(sel) = re_select.captures(&active_html) {
        for cap in re_opt.captures_iter(&sel[1]) {
            let val = cap
                .get(1)
                .or_else(|| cap.get(2))
                .or_else(|| cap.get(3))
                .map(|m| m.as_str().trim().to_ascii_uppercase())
                .unwrap_or_default();
            let label = cap[4].split_whitespace().collect::<Vec<_>>().join(" ");
            let label_folded = fold_fullwidth_ascii(&label);
            if let Some(rest) = val.strip_prefix('W') {
                if let Ok(slot_index) = rest.parse::<usize>() {
                    let pp = re_pp
                        .captures(&label_folded)
                        .and_then(|c| c[1].parse::<i32>().ok());
                    let before_bracket = label_folded.split('[').next().unwrap_or(&label_folded);
                    let move_id = dict.lookup_move(before_bracket).map(str::to_string);
                    options.push(PbsOption {
                        value: val,
                        label,
                        kind: OptionKind::Move,
                        slot_index,
                        move_id,
                        pp,
                        species_id: None,
                        hp: None,
                        max_hp: None,
                        status: String::new(),
                    });
                    continue;
                }
            }
            if let Some(rest) = val.strip_prefix('C') {
                if let Ok(slot_index) = rest.parse::<usize>() {
                    let (hp, max_hp) = re_hp_opt
                        .captures(&label_folded)
                        .map(|c| (c[1].parse::<i32>().ok(), c[2].parse::<i32>().ok()))
                        .unwrap_or((None, None));
                    let before_bracket = label_folded.split('[').next().unwrap_or(&label_folded);
                    let species_id = dict.lookup_species(before_bracket).map(str::to_string);
                    let after_hp = label_folded.split(']').nth(1).unwrap_or("");
                    let status = if hp == Some(0) {
                        "fnt".to_string()
                    } else {
                        parse_status_text(after_hp)
                    };
                    options.push(PbsOption {
                        value: val,
                        label,
                        kind: OptionKind::Switch,
                        slot_index,
                        move_id: None,
                        pp: None,
                        species_id,
                        hp,
                        max_hp,
                        status,
                    });
                    continue;
                }
            }
            if val == "A" {
                options.push(PbsOption {
                    value: val,
                    label,
                    kind: OptionKind::Auto,
                    slot_index: 0,
                    move_id: None,
                    pp: None,
                    species_id: None,
                    hp: None,
                    max_hp: None,
                    status: String::new(),
                });
                continue;
            }
            options.push(PbsOption {
                value: val,
                label,
                kind: OptionKind::Other,
                slot_index: 0,
                move_id: None,
                pp: None,
                species_id: None,
                hp: None,
                max_hp: None,
                status: String::new(),
            });
        }
    }

    let mut sides = [
        ActiveSideSummary {
            level: 50,
            ..Default::default()
        },
        ActiveSideSummary {
            level: 50,
            ..Default::default()
        },
    ];
    // Parse each table row and its cells independently (never crossing `</td>` or `</tr>`)
    // so preceding trainer-name rows cannot bleed into P1's species cell.
    let tr_opens: Vec<(usize, usize)> = re_tr_open
        .find_iter(&active_html)
        .map(|m| (m.start(), m.end()))
        .collect();
    for (ti, &(_, row_start)) in tr_opens.iter().enumerate() {
        let next_tr = tr_opens
            .get(ti + 1)
            .map(|(s, _)| *s)
            .unwrap_or(active_html.len());
        let row_region = &active_html[row_start..next_tr];
        let row_inner = match re_tr_end.find(row_region) {
            Some(m) => &row_region[..m.start()],
            None => row_region,
        };
        let td_opens: Vec<(usize, usize)> = re_td_open
            .find_iter(row_inner)
            .map(|m| (m.start(), m.end()))
            .collect();
        if td_opens.len() != 2 {
            continue;
        }
        let mut cells = [String::new(), String::new()];
        for ci in 0..2 {
            let c_start = td_opens[ci].1;
            let next_td = td_opens
                .get(ci + 1)
                .map(|(s, _)| *s)
                .unwrap_or(row_inner.len());
            let cell_region = &row_inner[c_start..next_td];
            let cell_inner = match re_td_end.find(cell_region) {
                Some(m) => &cell_region[..m.start()],
                None => cell_region,
            };
            cells[ci] = fold_fullwidth_ascii(&strip_html_tags(cell_inner))
                .trim()
                .to_string();
        }
        if re_lv.is_match(&cells[0]) && re_lv.is_match(&cells[1]) {
            let sp0 = dict
                .lookup_species(re_lv.split(&cells[0]).next().unwrap_or(&cells[0]))
                .map(str::to_string);
            let sp1 = dict
                .lookup_species(re_lv.split(&cells[1]).next().unwrap_or(&cells[1]))
                .map(str::to_string);
            if sp0.is_none() || sp1.is_none() {
                continue;
            }
            let sps = [sp0, sp1];
            for (s, sp_id) in sps.into_iter().enumerate() {
                let cell = &cells[s];
                if let Some(lv) = re_lv.captures(cell).and_then(|c| c[1].parse::<u8>().ok()) {
                    sides[s].level = lv;
                }
                let before_l = re_lv.split(cell).next().unwrap_or(cell);
                sides[s].gender = match sp_id.as_deref() {
                    Some("nidoranm") => "M",
                    Some("nidoranf") => "F",
                    _ if before_l.contains('♂') => "M",
                    _ if before_l.contains('♀') => "F",
                    _ => "",
                }
                .to_string();
                sides[s].species_id = sp_id;
            }
            break;
        }
    }
    if let Some(hr) = re_hp_row.captures(&active_html) {
        sides[0].hp = fold_fullwidth_ascii(&hr[1]).parse::<i32>().ok();
        sides[0].max_hp = fold_fullwidth_ascii(&hr[2]).parse::<i32>().ok();
        sides[1].hp = fold_fullwidth_ascii(&hr[3]).parse::<i32>().ok();
        sides[1].max_hp = fold_fullwidth_ascii(&hr[4]).parse::<i32>().ok();
        let after = &active_html[hr.get(0).unwrap().end()..];
        if let Some(sr) = re_st_row.captures(after) {
            sides[0].status = parse_status_text(&sr[1]);
            sides[1].status = parse_status_text(&sr[2]);
            sides[0].status_parsed = true;
            sides[1].status_parsed = true;
        }
    }

    ParsedBattleTurn {
        now_val,
        options,
        sides,
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct PdatMove {
    pub move_id: String,
    pub pp: i32,
}

#[derive(Clone, Debug, Serialize)]
pub struct PdatMon {
    pub species_id: Option<String>,
    pub level: u8,
    pub gender: String,
    pub status: String,
    pub hp: i32,
    pub max_hp: i32,
    pub item: String,
    pub moves: Vec<PdatMove>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ParsedPdat {
    pub mons: Vec<PdatMon>,
    pub foe_remaining: Option<usize>,
}

pub fn parse_pdat_html(html: &str) -> ParsedPdat {
    static RE_ROW: OnceLock<Regex> = OnceLock::new();
    static RE_MV: OnceLock<Regex> = OnceLock::new();
    static RE_REM: OnceLock<Regex> = OnceLock::new();
    let re_row = RE_ROW.get_or_init(|| {
        Regex::new(r"(?is)<tr[^>]*>\s*<td[^>]*>\s*(\d+)\s*</td>\s*<td[^>]*>\s*([^<]+?)\s*</td>\s*<td[^>]*>\s*(\d+)\s*[/／]\s*(\d+)\s*</td>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>\s*</tr>").unwrap()
    });
    let re_mv = RE_MV.get_or_init(|| Regex::new(r"^(.+?)\s*\(\s*(\d+)\s*\)$").unwrap());
    let re_rem = RE_REM.get_or_init(|| Regex::new(r"相手の残り[：:]\s*(\d+)").unwrap());

    let clean = strip_html_comments(html);
    let dict = jp_dict();
    let mut mons = Vec::new();
    for c in re_row.captures_iter(&clean) {
        let level = c[1].parse::<u8>().unwrap_or(50);
        let raw_name = c[2].trim();
        let species_id = dict.lookup_species(raw_name).map(str::to_string);
        let gender = match species_id.as_deref() {
            Some("nidoranm") => "M",
            Some("nidoranf") => "F",
            _ if raw_name.contains('♂') => "M",
            _ if raw_name.contains('♀') => "F",
            _ => "",
        }
        .to_string();
        let hp = c[3].parse::<i32>().unwrap_or(0);
        let max_hp = c[4].parse::<i32>().unwrap_or(1);
        let status = if hp <= 0 {
            "fnt".to_string()
        } else {
            parse_status_text(&c[5])
        };
        let mut moves = Vec::new();
        for idx in 6..=9 {
            let cell = fold_fullwidth_ascii(&strip_html_tags(&c[idx])).trim().to_string();
            if let Some(mc) = re_mv.captures(&cell) {
                if let (Some(mid), Ok(pp)) = (
                    dict.lookup_move(&mc[1]),
                    mc[2].parse::<i32>(),
                ) {
                    moves.push(PdatMove {
                        move_id: mid.to_string(),
                        pp,
                    });
                }
            }
        }
        let raw_item = norm_jp(&c[10]);
        let item = if raw_item.is_empty() || raw_item == "なし" {
            String::new()
        } else {
            dict.lookup_item(&raw_item).unwrap_or("").to_string()
        };
        mons.push(PdatMon {
            species_id,
            level,
            gender,
            status,
            hp,
            max_hp,
            item,
            moves,
        });
    }
    let foe_remaining = re_rem
        .captures(&clean)
        .and_then(|c| c[1].parse::<usize>().ok());
    ParsedPdat {
        mons,
        foe_remaining,
    }
}

/// Detect an explicit room turn limit (`L_TURN`) advertised in `PS.cgi` HTML when joining as P2.
pub fn parse_room_turn_limit(html: &str) -> Option<u16> {
    let active_html = fold_fullwidth_ascii(&strip_html_comments(html));
    static RE_JP: OnceLock<Regex> = OnceLock::new();
    let re_jp = RE_JP.get_or_init(|| {
        Regex::new(r"(?:ターン制限|最大ターン)[：:\s]*(\d+)|(\d+)\s*ターン制限").unwrap()
    });
    if let Some(c) = re_jp.captures(&active_html) {
        let s = c.get(1).or_else(|| c.get(2)).map(|m| m.as_str())?;
        return s.parse::<u16>().ok();
    }
    extract_input_values(&active_html, "L_TURN")
        .into_iter()
        .find_map(|v| v.parse::<u16>().ok())
}

/// Resolve match outcome from the official `<font Color="GoldenRod|Black">` end banner
/// (with fallback to normalized full-page text). Exact-matches winner name rather than
/// substring-matching so a bot name that is a suffix of the foe name cannot false-match.
pub fn resolve_bot_outcome(html: &str, bot_name: &str, foe_name: Option<&str>) -> String {
    static RE_BANNER: OnceLock<Regex> = OnceLock::new();
    let re_banner = RE_BANNER.get_or_init(|| {
        Regex::new(r#"(?is)<font[^>]*color\s*=\s*["']?(?:goldenrod|black)["']?[^>]*>([^<]*)</font>"#)
            .unwrap()
    });
    let norm_name = |s: &str| {
        fold_fullwidth_ascii(s)
            .replace("&nbsp;", " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let bot_norm = norm_name(bot_name);
    let foe_norm = foe_name.map(norm_name);

    for cap in re_banner.captures_iter(html) {
        let banner = norm_name(&strip_html_tags(&cap[1]));
        if let Some(winner) = banner
            .strip_suffix("WIN!")
            .or_else(|| banner.strip_suffix("WIN"))
            .map(str::trim)
        {
            if !bot_norm.is_empty() && winner == bot_norm {
                return "WIN".to_string();
            }
            if foe_norm.as_deref().is_some_and(|f| !f.is_empty() && winner == f) {
                return "LOSE".to_string();
            }
            if !winner.is_empty() && !bot_norm.is_empty() {
                return "LOSE".to_string();
            }
        }
        if banner.eq_ignore_ascii_case("DRAW") || banner.eq_ignore_ascii_case("DRAW!") {
            return "DRAW".to_string();
        }
    }

    // Fallback when banner font tag is absent
    let text = norm_name(&strip_html_tags(html));
    let bot_win = !bot_norm.is_empty() && text.contains(&format!("{bot_norm} WIN!"));
    let foe_win = foe_norm
        .as_deref()
        .is_some_and(|f| !f.is_empty() && text.contains(&format!("{f} WIN!")));
    if bot_win && !foe_win {
        "WIN".to_string()
    } else if foe_win && !bot_win {
        "LOSE".to_string()
    } else if text.contains("DRAW!") || text.split_whitespace().any(|w| w == "DRAW") {
        "DRAW".to_string()
    } else {
        "END".to_string()
    }
}
