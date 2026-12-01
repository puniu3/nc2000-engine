//! Castle (`PS.cgi`) HTML parsers, Japanese normalization/dictionaries,
//! page classifier with continuation recovery, and outcome resolution.

use std::collections::HashMap;
use std::sync::OnceLock;

use regex::Regex;
use serde::Serialize;
use url::Url;

use crate::assets::{i18n_ja, raw_dex_json};
use crate::castle::http::HttpResponse;

pub struct JpDict {
    pub species_by_jp: HashMap<String, String>,
    pub moves_by_jp: HashMap<String, String>,
    pub items_by_jp: HashMap<String, String>,
}

pub fn jp_dict() -> &'static JpDict {
    static DICT: OnceLock<JpDict> = OnceLock::new();
    DICT.get_or_init(|| {
        let i18n = i18n_ja();
        let mut species_by_jp = HashMap::new();
        for (id, jp) in &i18n.species {
            species_by_jp.insert(norm_jp(jp), id.clone());
        }
        let mut moves_by_jp = HashMap::new();
        for (id, jp) in &i18n.moves {
            if id.starts_with("hiddenpower") && id != "hiddenpower" {
                continue;
            }
            moves_by_jp.insert(norm_jp(jp), id.clone());
        }
        moves_by_jp.insert(norm_jp("めざめるパワー"), "hiddenpower".to_string());

        let mut items_by_jp = HashMap::new();
        for (id, jp) in &i18n.items {
            items_by_jp.insert(norm_jp(jp), id.clone());
        }
        for (jp, id) in [
            ("おうごんのきのみ", "goldberry"),
            ("まひなおしのきのみ", "przcureberry"),
            ("どくけしのきのみ", "psncureberry"),
            ("はっかのきのみ", "mintberry"),
            ("きせきのきのみ", "miracleberry"),
            ("ふしぎのきのみ", "mysteryberry"),
            ("こおりなおしのきのみ", "iceberry"),
            ("やけどなおしのきのみ", "burntberry"),
        ] {
            items_by_jp.insert(norm_jp(jp), id.to_string());
        }
        JpDict {
            species_by_jp,
            moves_by_jp,
            items_by_jp,
        }
    })
}

pub fn strip_html_tags(s: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"<[^>]*>").unwrap());
    re.replace_all(s, "").into_owned()
}

pub fn norm_jp(s: &str) -> String {
    let stripped = strip_html_tags(s);
    let mut out = String::with_capacity(stripped.len());
    for ch in stripped.chars() {
        match ch {
            '\u{2212}' | '\u{ff0d}' | '\u{2015}' | '\u{2010}' | '\u{2013}' | '\u{2014}' | '-' => {
                out.push('ー')
            }
            '◯' | '○' | '●' | '♂' | '♀' | '\u{3000}' => {}
            c if c.is_whitespace() => {}
            c => out.push(c),
        }
    }
    out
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
                .and_then(|u| {
                    u.query_pairs()
                        .find(|(k, _)| k == "sim")
                        .map(|(_, v)| v.into_owned())
                })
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

    static RE_ERR_TITLE: OnceLock<Regex> = OnceLock::new();
    static RE_ERR_BODY: OnceLock<Regex> = OnceLock::new();
    static RE_ACTION_ANY: OnceLock<Regex> = OnceLock::new();
    static RE_WAIT_ENTRY: OnceLock<Regex> = OnceLock::new();
    static RE_ENTORY_WAIT: OnceLock<Regex> = OnceLock::new();
    static RE_META_REFRESH: OnceLock<Regex> = OnceLock::new();

    let re_err_title = RE_ERR_TITLE
        .get_or_init(|| Regex::new(r"(?i)<(?:title|h1)>\s*ERROR!\s*</(?:title|h1)>").unwrap());
    let re_err_body = RE_ERR_BODY
        .get_or_init(|| Regex::new(r"(?is)<h1>\s*ERROR!\s*</h1>\s*(.*?)(?:<hr|</body|$)").unwrap());
    let re_action_any =
        RE_ACTION_ANY.get_or_init(|| Regex::new(r#"(?i)name\s*=\s*"?ACTION"?"#).unwrap());
    let re_wait_entry =
        RE_WAIT_ENTRY.get_or_init(|| Regex::new(r"エントリー(?:完了)?しました").unwrap());
    let re_entory_wait = RE_ENTORY_WAIT
        .get_or_init(|| Regex::new(r"(?i)<font[^>]*>\s*([^<\s]+?)さんがエントリーしています。").unwrap());
    let re_meta_refresh = RE_META_REFRESH
        .get_or_init(|| Regex::new(r#"(?i)<meta\b[^>]*http-equiv\s*=\s*["']?\s*refresh"#).unwrap());

    if re_err_title.is_match(&html) {
        let err_text = re_err_body
            .captures(&html)
            .and_then(|c| c.get(1))
            .map(|m| strip_html_tags(m.as_str()).split_whitespace().collect::<Vec<_>>().join(" "))
            .unwrap_or_else(|| "ERROR".to_string());
        return ClassifiedPage {
            kind: PageKind::Error {
                error_text: err_text,
            },
            html,
            recovered_from: None,
        };
    }

    if html.contains("ＷＩＮ！")
        || html.contains("ＬＯＳＥ")
        || html.contains("ＤＲＡＷ")
        || html.to_ascii_uppercase().contains("PS.CGI?ACTION=END")
    {
        return ClassifiedPage {
            kind: PageKind::Finished {
                reason: "match_end_page".to_string(),
            },
            html,
            recovered_from: None,
        };
    }

    if re_wait_entry.is_match(&html) && !re_action_any.is_match(&html) {
        return ClassifiedPage {
            kind: PageKind::WaitingEntry,
            html,
            recovered_from: None,
        };
    }
    if html.contains("入力終了、相手の入力を待って下さい") {
        return ClassifiedPage {
            kind: PageKind::WaitingSelect,
            html,
            recovered_from: None,
        };
    }
    if html.contains("入力が完了しました") && !re_action_any.is_match(&html) {
        return ClassifiedPage {
            kind: PageKind::SelectDone,
            html,
            recovered_from: None,
        };
    }
    if html.contains("相手の入力を待っています") || html.contains("入力待ち") {
        return ClassifiedPage {
            kind: PageKind::WaitingTurn,
            html,
            recovered_from: None,
        };
    }

    if let Some(action_val) = extract_action_value(&html) {
        let kind = match action_val.as_str() {
            "ENTORY" => {
                let p1_name = re_entory_wait
                    .captures(&html)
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

    // Castle-specific refresh waiting pages (observed on Room K)
    if re_meta_refresh.is_match(&html) {
        if html.contains("エントリー待ち") && html.contains("対戦者を待っています") {
            return ClassifiedPage {
                kind: PageKind::WaitingEntry,
                html,
                recovered_from: None,
            };
        }
        if html.contains("使用ポケモン選択")
            && html.contains("更新")
            && !re_action_any.is_match(&html)
        {
            return ClassifiedPage {
                kind: PageKind::WaitingSelect,
                html,
                recovered_from: None,
            };
        }
    }

    // Continuation recovery: inspect <select Name="MOVE"> if page had unexpected wrapping
    let bt = parse_battle_turn_html(&html);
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

fn extract_action_value(html: &str) -> Option<String> {
    static RE1: OnceLock<Regex> = OnceLock::new();
    static RE2: OnceLock<Regex> = OnceLock::new();
    let re1 = RE1.get_or_init(|| {
        Regex::new(r#"(?i)name\s*=\s*"?ACTION"?\s+value\s*=\s*"?([A-Za-z0-9_]+)"?"#).unwrap()
    });
    let re2 = RE2.get_or_init(|| {
        Regex::new(r#"(?i)value\s*=\s*"?([A-Za-z0-9_]+)"?\s+name\s*=\s*"?ACTION"?"#).unwrap()
    });
    if let Some(c) = re1.captures(html) {
        return Some(c[1].to_ascii_uppercase());
    }
    if let Some(c) = re2.captures(html) {
        return Some(c[1].to_ascii_uppercase());
    }
    None
}

#[derive(Clone, Debug, Serialize)]
pub struct PreviewMonInfo {
    pub species: String,
    pub species_id: String,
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

pub fn parse_team_preview_html(html: &str) -> ParsedPreview {
    static RE_NAMES: OnceLock<Regex> = OnceLock::new();
    static RE_VALIGN: OnceLock<Regex> = OnceLock::new();
    let re_names = RE_NAMES.get_or_init(|| {
        Regex::new(r#"(?is)<tr[^>]*>\s*<t[dh][^>]*>\s*([^<]*?)\s*</t[dh]>\s*<td[^>]*ROWSPAN\s*=\s*"?2"?[^>]*>.*?</td>\s*<t[dh][^>]*>\s*([^<]*?)\s*</t[dh]>\s*</tr>"#).unwrap()
    });
    let re_valign = RE_VALIGN.get_or_init(|| {
        Regex::new(r#"(?is)<td[^>]*VAlign\s*=\s*"?middle"?[^>]*>(.*?)(?:</td>|<td|</tr>)"#).unwrap()
    });

    let mut p1_name = "P1".to_string();
    let mut p2_name = "P2".to_string();
    if let Some(c) = re_names.captures(html) {
        p1_name = c[1].trim().to_string();
        p2_name = c[2].trim().to_string();
    }

    let cells: Vec<&str> = re_valign
        .captures_iter(html)
        .filter_map(|c| c.get(1).map(|m| m.as_str()))
        .collect();
    let p1_mons = cells.first().map(|c| parse_preview_cell(c)).unwrap_or_default();
    let p2_mons = cells.get(1).map(|c| parse_preview_cell(c)).unwrap_or_default();

    ParsedPreview {
        p1_name,
        p2_name,
        p1_mons,
        p2_mons,
    }
}

fn parse_preview_cell(cell: &str) -> Vec<PreviewMonInfo> {
    static RE_BR: OnceLock<Regex> = OnceLock::new();
    static RE_LV: OnceLock<Regex> = OnceLock::new();
    static RE_SPLIT: OnceLock<Regex> = OnceLock::new();
    let re_br = RE_BR.get_or_init(|| Regex::new(r"(?i)<br\s*/?>").unwrap());
    let re_lv = RE_LV.get_or_init(|| Regex::new(r"(?i)LV\s*(\d+)").unwrap());
    let re_split = RE_SPLIT.get_or_init(|| Regex::new(r"(?i)<b>|LV\s*\d+").unwrap());

    let dict = jp_dict();
    let raw_dex = raw_dex_json();
    let mut mons = Vec::new();

    for raw_line in re_br.split(cell) {
        let line = raw_line.replace(['\r', '\n'], "").trim().to_string();
        if line.is_empty() {
            continue;
        }
        let item_flag = line.contains('◯') || line.contains('○') || line.contains('●');
        let level = re_lv
            .captures(&line)
            .and_then(|c| c[1].parse::<u8>().ok())
            .unwrap_or(50);
        let before_lv = re_split.split(&line).next().unwrap_or(&line);
        let gender = if before_lv.contains('♂') {
            "M"
        } else if before_lv.contains('♀') {
            "F"
        } else {
            ""
        }
        .to_string();
        let jp_name = norm_jp(before_lv);
        let sp_id = dict
            .species_by_jp
            .get(&jp_name)
            .cloned()
            .unwrap_or_else(|| "pikachu".to_string());
        let species = raw_dex
            .get("species")
            .and_then(|m| m.get(&sp_id))
            .and_then(|s| s.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("Pikachu")
            .to_string();
        mons.push(PreviewMonInfo {
            species,
            species_id: sp_id,
            level,
            gender,
            item_flag,
        });
    }
    mons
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
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ActiveSideSummary {
    pub species_id: Option<String>,
    pub gender: String,
    pub level: u8,
    pub hp: Option<i32>,
    pub max_hp: Option<i32>,
    pub status: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ParsedBattleTurn {
    pub now_val: String,
    pub options: Vec<PbsOption>,
    pub sides: [ActiveSideSummary; 2],
}

pub fn parse_battle_turn_html(html: &str) -> ParsedBattleTurn {
    static RE_NOW1: OnceLock<Regex> = OnceLock::new();
    static RE_NOW2: OnceLock<Regex> = OnceLock::new();
    static RE_SELECT: OnceLock<Regex> = OnceLock::new();
    static RE_OPT: OnceLock<Regex> = OnceLock::new();
    static RE_PP: OnceLock<Regex> = OnceLock::new();
    static RE_HP_OPT: OnceLock<Regex> = OnceLock::new();
    static RE_MON_ROW: OnceLock<Regex> = OnceLock::new();
    static RE_HP_ROW: OnceLock<Regex> = OnceLock::new();
    static RE_ST_ROW: OnceLock<Regex> = OnceLock::new();
    static RE_LV: OnceLock<Regex> = OnceLock::new();

    let re_now1 =
        RE_NOW1.get_or_init(|| Regex::new(r#"(?i)name\s*=\s*"?NOW"?\s+value\s*=\s*"?([^"\s>]*)"?"#).unwrap());
    let re_now2 =
        RE_NOW2.get_or_init(|| Regex::new(r#"(?i)value\s*=\s*"?([^"\s>]*)"?\s+name\s*=\s*"?NOW"?"#).unwrap());
    let re_select =
        RE_SELECT.get_or_init(|| Regex::new(r#"(?is)<select[^>]*name\s*=\s*"?MOVE"?[^>]*>(.*?)</select>"#).unwrap());
    let re_opt =
        RE_OPT.get_or_init(|| Regex::new(r#"(?i)<option[^>]*value\s*=\s*"?([^"\s>]+)"?[^>]*>([^<\r\n]*)"#).unwrap());
    let re_pp = RE_PP.get_or_init(|| Regex::new(r"\[\s*(\d+)\s*\]").unwrap());
    let re_hp_opt = RE_HP_OPT.get_or_init(|| Regex::new(r"\[\s*(\d+)\s*/\s*(\d+)\s*\]").unwrap());
    let re_mon_row = RE_MON_ROW.get_or_init(|| {
        Regex::new(r"(?is)<TR[^>]*>\s*<TD[^>]*>\s*([^<>]*?L\d+[^<>]*?)\s*</TD>\s*<TD[^>]*>\s*([^<>]*?L\d+[^<>]*?)\s*</TD>\s*</TR>").unwrap()
    });
    let re_hp_row = RE_HP_ROW.get_or_init(|| {
        Regex::new(r"(?is)<TR[^>]*>\s*<TD[^>]*>\s*(?:ＨＰ|HP)\s*(\d+)\s*/\s*(\d+)\s*</TD>\s*<TD[^>]*>\s*(?:ＨＰ|HP)\s*(\d+)\s*/\s*(\d+)\s*</TD>\s*</TR>").unwrap()
    });
    let re_st_row = RE_ST_ROW.get_or_init(|| {
        Regex::new(r"(?is)^\s*<TR[^>]*>\s*<TD[^>]*>(.*?)</TD>\s*<TD[^>]*>(.*?)</TD>\s*</TR>").unwrap()
    });
    let re_lv = RE_LV.get_or_init(|| Regex::new(r"(?i)L(\d+)").unwrap());

    let dict = jp_dict();
    let now_val = re_now1
        .captures(html)
        .or_else(|| re_now2.captures(html))
        .map(|c| c[1].to_string())
        .unwrap_or_default();

    let mut options = Vec::new();
    if let Some(sel) = re_select.captures(html) {
        for cap in re_opt.captures_iter(&sel[1]) {
            let val = cap[1].trim().to_ascii_uppercase();
            let label = cap[2].split_whitespace().collect::<Vec<_>>().join(" ");
            if let Some(rest) = val.strip_prefix('W') {
                if let Ok(slot_index) = rest.parse::<usize>() {
                    let pp = re_pp.captures(&label).and_then(|c| c[1].parse::<i32>().ok());
                    let before_bracket = label.split('[').next().unwrap_or(&label);
                    let move_id = dict.moves_by_jp.get(&norm_jp(before_bracket)).cloned();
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
                    });
                    continue;
                }
            }
            if let Some(rest) = val.strip_prefix('C') {
                if let Ok(slot_index) = rest.parse::<usize>() {
                    let (hp, max_hp) = re_hp_opt
                        .captures(&label)
                        .map(|c| (c[1].parse::<i32>().ok(), c[2].parse::<i32>().ok()))
                        .unwrap_or((None, None));
                    let before_bracket = label.split('[').next().unwrap_or(&label);
                    let species_id = dict.species_by_jp.get(&norm_jp(before_bracket)).cloned();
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
    if let Some(mr) = re_mon_row.captures(html) {
        for s in 0..2 {
            let cell = strip_html_tags(&mr[s + 1]).trim().to_string();
            if let Some(lv) = re_lv.captures(&cell).and_then(|c| c[1].parse::<u8>().ok()) {
                sides[s].level = lv;
            }
            let before_l = re_lv.split(&cell).next().unwrap_or(&cell);
            sides[s].gender = if before_l.contains('♂') {
                "M"
            } else if before_l.contains('♀') {
                "F"
            } else {
                ""
            }
            .to_string();
            sides[s].species_id = dict.species_by_jp.get(&norm_jp(before_l)).cloned();
        }
    }
    if let Some(hr) = re_hp_row.captures(html) {
        sides[0].hp = hr[1].parse::<i32>().ok();
        sides[0].max_hp = hr[2].parse::<i32>().ok();
        sides[1].hp = hr[3].parse::<i32>().ok();
        sides[1].max_hp = hr[4].parse::<i32>().ok();
        let after = &html[hr.get(0).unwrap().end()..];
        if let Some(sr) = re_st_row.captures(after) {
            sides[0].status = parse_status_text(&sr[1]);
            sides[1].status = parse_status_text(&sr[2]);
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

    let dict = jp_dict();
    let mut mons = Vec::new();
    for c in re_row.captures_iter(html) {
        let level = c[1].parse::<u8>().unwrap_or(50);
        let raw_name = c[2].trim();
        let gender = if raw_name.contains('♂') {
            "M"
        } else if raw_name.contains('♀') {
            "F"
        } else {
            ""
        }
        .to_string();
        let species_id = dict.species_by_jp.get(&norm_jp(raw_name)).cloned();
        let hp = c[3].parse::<i32>().unwrap_or(0);
        let max_hp = c[4].parse::<i32>().unwrap_or(1);
        let status = if hp <= 0 {
            "fnt".to_string()
        } else {
            parse_status_text(&c[5])
        };
        let mut moves = Vec::new();
        for idx in 6..=9 {
            let cell = strip_html_tags(&c[idx]).trim().to_string();
            if let Some(mc) = re_mv.captures(&cell) {
                if let (Some(mid), Ok(pp)) = (
                    dict.moves_by_jp.get(&norm_jp(&mc[1])),
                    mc[2].parse::<i32>(),
                ) {
                    moves.push(PdatMove {
                        move_id: mid.clone(),
                        pp,
                    });
                }
            }
        }
        let raw_item = norm_jp(&c[10]);
        let item = if raw_item.is_empty() || raw_item == "なし" {
            String::new()
        } else {
            dict.items_by_jp.get(&raw_item).cloned().unwrap_or_default()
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
        .captures(html)
        .and_then(|c| c[1].parse::<usize>().ok());
    ParsedPdat {
        mons,
        foe_remaining,
    }
}

/// Normalize fullwidth ASCII letters/digits (`ＷＩＮ！` -> `WIN!`) for outcome parsing.
fn normalize_ascii_fullwidth(s: &str) -> String {
    s.chars()
        .map(|c| match c as u32 {
            0xFF01..=0xFF5E => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            0x3000 => ' ',
            _ => c,
        })
        .collect()
}

/// Detect an explicit room turn limit (`L_TURN`) advertised in `PS.cgi` HTML when joining as P2.
pub fn parse_room_turn_limit(html: &str) -> Option<u16> {
    static RE_JP: OnceLock<Regex> = OnceLock::new();
    static RE_INPUT: OnceLock<Regex> = OnceLock::new();
    let re_jp = RE_JP.get_or_init(|| {
        Regex::new(r"(?:ターン制限|最大ターン)[：:\s]*(\d+)|(\d+)\s*ターン制限").unwrap()
    });
    let re_input = RE_INPUT.get_or_init(|| {
        Regex::new(r#"(?i)name\s*=\s*"?L_TURN"?[^>]*value\s*=\s*"?(\d+)"?"#).unwrap()
    });
    if let Some(c) = re_jp.captures(html) {
        let s = c.get(1).or_else(|| c.get(2)).map(|m| m.as_str())?;
        return s.parse::<u16>().ok();
    }
    if let Some(c) = re_input.captures(html) {
        return c[1].parse::<u16>().ok();
    }
    None
}

pub fn resolve_bot_outcome(html: &str, bot_name: &str, foe_name: Option<&str>) -> String {
    let text = normalize_ascii_fullwidth(&strip_html_tags(html));
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.contains("DRAW!") || collapsed.split_whitespace().any(|w| w == "DRAW") {
        return "DRAW".to_string();
    }
    let check_win = |name: &str| -> bool {
        let n = normalize_ascii_fullwidth(name).trim().to_string();
        if n.is_empty() {
            return false;
        }
        let target = format!("{n} WIN!");
        collapsed.contains(&target)
    };
    let bot_win = check_win(bot_name);
    let foe_win = foe_name.map(check_win).unwrap_or(false);
    if bot_win == foe_win {
        "END".to_string()
    } else if bot_win {
        "WIN".to_string()
    } else {
        "LOSE".to_string()
    }
}
