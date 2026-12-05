//! Pure `HTML / HttpWire -> PageState / PdatState / MatchOutcome` decoders.
//!
//! All HTML entry points pass through `html::tokenize` (universal comment stripping,
//! implicit tag closing, entity decoding). Zero battle rules or global mutable state.

use std::fmt;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::html::{
    extract_font_spans, extract_forms, extract_h1_and_after, extract_links, extract_tables,
    extract_title, extract_tt_or_br_lines, has_meta_refresh, plain_text, tokenize, HtmlForm, Token,
};
use crate::vocab::{fold_fullwidth_ascii, norm_key, norm_trainer_compare, Vocab};
use crate::wire::{decode_query_param_euc_jp, HttpWire, RoomUrl};

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ParseError(pub String);

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ParseError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TurnPhase {
    /// Regular turn move/switch selection (`ACTION=INPUT`).
    Input,
    /// Post-faint forced replacement switch (`ACTION=CHANGE`).
    Change,
    /// Mid-turn Baton Pass switch (`ACTION=BATONN`).
    Batonn,
}

impl TurnPhase {
    pub fn is_force_switch(self) -> bool {
        matches!(self, Self::Change | Self::Batonn)
    }

    pub fn action_name(self) -> &'static str {
        match self {
            Self::Input => "INPUT",
            Self::Change => "CHANGE",
            Self::Batonn => "BATONN",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishedReason {
    RedirectPsHtml,
    MatchEndPage,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OutcomeBanner {
    Win { winner: String },
    Lose { loser: String },
    Draw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum MatchOutcome {
    Win,
    Lose,
    Draw,
    Undecided,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreviewMon {
    pub species: String,
    pub species_id: String,
    pub species_jp_norm: String,
    pub level: u8,
    pub gender: String,
    pub item_flag: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreviewRoster {
    pub p1_name: String,
    pub p2_name: String,
    pub p1_mons: Vec<PreviewMon>,
    pub p2_mons: Vec<PreviewMon>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntryForm {
    pub p1_waiting: bool,
    pub p1_name: Option<String>,
    pub host_lturn: Option<u16>,
    pub declared_inputs: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckForm {
    pub roster: Option<PreviewRoster>,
    pub host_lturn: Option<u16>,
    pub sente_values: Vec<String>,
    pub bench_checkboxes: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectConfirmForm {
    pub hidden_fields: Vec<(String, String)>,
    pub confirmed_mons: Vec<PdatMon>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OptionKind {
    Move,
    Switch,
    Auto,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "status", rename_all = "snake_case")]
pub enum OptionStatus {
    None,
    Explicit(String),
    /// Generic `●` status dot displayed on Castle `INPUT` bench options (exact ailment masked).
    MaskedDot,
}

impl OptionStatus {
    pub fn explicit_str(&self) -> Option<&str> {
        match self {
            Self::Explicit(s) => Some(s.as_str()),
            Self::None | Self::MaskedDot => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveOption {
    pub value: String,
    pub label: String,
    pub kind: OptionKind,
    /// For `Move`: 1-based move slot (`W1..W4`).
    /// For `Switch`: 1-based index into the selected brought party (`C1..C3`), NOT the 6-mon preview roster.
    pub slot_index: usize,
    pub move_id: Option<String>,
    pub pp: Option<i32>,
    pub species_id: Option<String>,
    pub hp: Option<i32>,
    pub max_hp: Option<i32>,
    pub status: OptionStatus,
}

impl MoveOption {
    pub fn is_playable(&self) -> bool {
        match self.kind {
            OptionKind::Move => self.pp.is_none_or(|p| p > 0),
            OptionKind::Switch => self.hp.is_none_or(|h| h > 0),
            OptionKind::Auto => true,
            OptionKind::Other => false,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveSideSummary {
    pub species_id: Option<String>,
    pub gender: String,
    pub level: u8,
    pub hp: Option<i32>,
    pub max_hp: Option<i32>,
    pub status: String,
    pub status_parsed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BattleSubmitKey {
    pub phase: TurnPhase,
    pub now_token: String,
    pub options_signature: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnForm {
    pub phase: TurnPhase,
    pub has_now_input: bool,
    pub now_token: String,
    pub options: Vec<MoveOption>,
    pub active_sides: [ActiveSideSummary; 2],
    pub recovered_from: Option<String>,
}

impl TurnForm {
    pub fn playable_options(&self) -> Vec<&MoveOption> {
        self.options.iter().filter(|o| o.is_playable()).collect()
    }

    pub fn options_signature(&self) -> String {
        self.options
            .iter()
            .map(|o| format!("{}={}", o.value, o.label))
            .collect::<Vec<_>>()
            .join("|")
    }

    pub fn submit_key(&self) -> BattleSubmitKey {
        BattleSubmitKey {
            phase: self.phase,
            now_token: self.now_token.clone(),
            options_signature: self.options_signature(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "page", rename_all = "snake_case")]
pub enum PageState {
    RedirectPdinput { location: String, sim: String },
    RedirectOther { location: String },
    Finished {
        reason: FinishedReason,
        outcome_banner: Option<OutcomeBanner>,
    },
    ServerError { message: String },
    WaitingEntry,
    WaitingSelect,
    SelectDone,
    WaitingTurn,
    Entry(EntryForm),
    PreviewCheck(CheckForm),
    PreviewSelect(SelectConfirmForm),
    BattleTurn(TurnForm),
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdatMove {
    pub move_id: String,
    pub pp: i32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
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

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdatState {
    pub mons: Vec<PdatMon>,
    pub foe_remaining: Option<usize>,
}

pub fn parse_status_text(raw: &str) -> String {
    let folded = fold_fullwidth_ascii(raw);
    let s: String = folded
        .chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '[' | ']' | '\u{3000}'))
        .collect();
    if s.is_empty() || s == "通常" {
        return String::new();
    }
    if s.contains("ひんし") || s.contains("瀕死") || s.eq_ignore_ascii_case("FNT") {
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

pub(crate) fn parse_official_banner_from_tokens(tokens: &[Token]) -> Option<OutcomeBanner> {
    for span in extract_font_spans(tokens) {
        let Some(color) = span.color.as_deref() else {
            continue;
        };
        if !matches!(color, "goldenrod" | "black") {
            continue;
        }
        if let Some(banner) = parse_banner_text(&span.text) {
            return Some(banner);
        }
    }
    None
}

pub(crate) fn parse_banner_text(raw: &str) -> Option<OutcomeBanner> {
    let norm = norm_trainer_compare(raw);
    if norm.is_empty() {
        return None;
    }
    // 1. Exact trailing WIN / LOSE / DRAW tokens (never matches `CLOSE` or `WITHDRAW!`).
    if let Some(prefix) = norm
        .strip_suffix("WIN!")
        .or_else(|| norm.strip_suffix("WIN"))
    {
        if prefix.is_empty() || prefix.ends_with(char::is_whitespace) {
            return Some(OutcomeBanner::Win {
                winner: prefix.trim().to_string(),
            });
        }
    }
    if let Some(prefix) = norm
        .strip_suffix("LOSE!")
        .or_else(|| norm.strip_suffix("LOSE"))
    {
        if prefix.is_empty() || prefix.ends_with(char::is_whitespace) {
            return Some(OutcomeBanner::Lose {
                loser: prefix.trim().to_string(),
            });
        }
    }
    if norm.eq_ignore_ascii_case("DRAW") || norm.eq_ignore_ascii_case("DRAW!") {
        return Some(OutcomeBanner::Draw);
    }

    // 2. Whole-word result token inside an official banner (e.g. `DRAW! (turn limit)`).
    static RE_WORD: OnceLock<Regex> = OnceLock::new();
    let re_word = RE_WORD.get_or_init(|| Regex::new(r"(?i)\b(WIN|LOSE|DRAW)\b").unwrap());
    let cap = re_word.captures(&norm)?;
    let word = cap[1].to_ascii_uppercase();
    let before = norm[..cap.get(0)?.start()].trim();
    match word.as_str() {
        "WIN" => Some(OutcomeBanner::Win {
            winner: before.to_string(),
        }),
        "LOSE" => Some(OutcomeBanner::Lose {
            loser: before.to_string(),
        }),
        "DRAW" => Some(OutcomeBanner::Draw),
        _ => None,
    }
}

/// Normalized structural features extracted from comment-stripped `PS.cgi` HTML.
///
/// Centralizing control text (`submit_values`), form actions, headings, banners, and
/// `<meta http-equiv="refresh">` prevents classification drift where visible-only
/// `plain_text()` misses `<input type="submit" value="...">` or button labels.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageFeatures {
    pub title: String,
    pub h1: Option<(String, String)>,
    pub text: String,
    pub has_any_action: bool,
    pub action_values: Vec<String>,
    pub input_names: Vec<String>,
    pub select_names: Vec<String>,
    pub submit_values: Vec<String>,
    pub has_meta_refresh: bool,
    pub has_action_end_link: bool,
    pub banner: Option<OutcomeBanner>,
}

impl PageFeatures {
    /// True iff `needle` appears in visible body text OR any submit/button control value.
    pub fn has_control_text(&self, needle: &str) -> bool {
        self.text.contains(needle) || self.submit_values.iter().any(|v| v.contains(needle))
    }

    /// True iff the page is a `PS.cgi` `ERROR!` document (`<title>` or `<h1>`).
    pub fn is_server_error(&self) -> bool {
        self.title.eq_ignore_ascii_case("ERROR!")
            || self
                .h1
                .as_ref()
                .is_some_and(|(h1, _)| h1.eq_ignore_ascii_case("ERROR!"))
    }
}

/// Extract normalized structural features from raw `PS.cgi` HTML.
pub fn extract_page_features(html: &str) -> PageFeatures {
    let tokens = tokenize(html);
    let (features, _) = extract_page_features_from_tokens(&tokens);
    features
}

fn extract_page_features_from_tokens(tokens: &[Token]) -> (PageFeatures, Vec<HtmlForm>) {
    use std::collections::BTreeSet;

    let title = extract_title(tokens);
    let h1 = extract_h1_and_after(tokens);
    let text = plain_text(tokens);
    let forms = extract_forms(tokens);
    let has_meta_refresh = has_meta_refresh(tokens);
    let banner = parse_official_banner_from_tokens(tokens);
    let has_action_end_link = extract_links(tokens)
        .iter()
        .any(|l| l.href.to_ascii_uppercase().contains("PS.CGI?ACTION=END"))
        || text.to_ascii_uppercase().contains("PS.CGI?ACTION=END");

    let mut action_set = BTreeSet::new();
    let mut input_set = BTreeSet::new();
    let mut select_set = BTreeSet::new();
    let mut submit_set = BTreeSet::new();
    let mut has_any_action = false;

    for f in &forms {
        for inp in &f.inputs {
            if inp.name.eq_ignore_ascii_case("ACTION") {
                has_any_action = true;
                let v = inp.value.trim().to_ascii_uppercase();
                if !v.is_empty() {
                    action_set.insert(v);
                }
            }
            if !inp.name.is_empty() {
                input_set.insert(inp.name.to_ascii_uppercase());
            }
            if matches!(inp.input_type.as_str(), "submit" | "button") && !inp.value.trim().is_empty()
            {
                submit_set.insert(inp.value.trim().to_string());
            }
        }
        for sel in &f.selects {
            if !sel.name.is_empty() {
                select_set.insert(sel.name.to_ascii_uppercase());
            }
        }
    }

    for t in tokens {
        if let Token::StartTag { name, attrs, .. } = t {
            if name == "button" {
                let btn_ty = Token::attr(attrs, "type")
                    .unwrap_or("submit")
                    .trim()
                    .to_ascii_lowercase();
                if matches!(btn_ty.as_str(), "" | "submit" | "button") {
                    if let Some(val) = Token::attr(attrs, "value") {
                        let trimmed = val.trim();
                        if !trimmed.is_empty() {
                            submit_set.insert(trimmed.to_string());
                        }
                    }
                }
            }
        }
    }

    let features = PageFeatures {
        title,
        h1,
        text,
        has_any_action,
        action_values: action_set.into_iter().collect(),
        input_names: input_set.into_iter().collect(),
        select_names: select_set.into_iter().collect(),
        submit_values: submit_set.into_iter().collect(),
        has_meta_refresh,
        has_action_end_link,
        banner,
    };
    (features, forms)
}

/// Compute a deterministic, PII-free structural fingerprint for a `PS.cgi` response.
///
/// Independent of trainer names, HP numbers, move labels, and timestamps; groups
/// structurally identical HTML pages for fixture promotion and anomaly deduplication.
pub fn structural_fingerprint(wire: &HttpWire, request_url: &RoomUrl, vocab: &Vocab) -> String {
    let page = decode_page(wire, request_url, vocab);
    let page_tag = match &page {
        PageState::RedirectPdinput { .. } => "redirect_pdinput",
        PageState::RedirectOther { .. } => "redirect_other",
        PageState::Finished {
            reason: FinishedReason::RedirectPsHtml,
            ..
        } => "finished_redirect",
        PageState::Finished {
            reason: FinishedReason::MatchEndPage,
            ..
        } => "finished_page",
        PageState::ServerError { .. } => "server_error",
        PageState::WaitingEntry => "waiting_entry",
        PageState::WaitingSelect => "waiting_select",
        PageState::SelectDone => "select_done",
        PageState::WaitingTurn => "waiting_turn",
        PageState::Entry(f) => {
            if f.p1_waiting {
                "entry_occupied"
            } else {
                "entry_empty"
            }
        }
        PageState::PreviewCheck(_) => "preview_check",
        PageState::PreviewSelect(_) => "preview_select",
        PageState::BattleTurn(f) => match f.phase {
            TurnPhase::Input => "battle_input",
            TurnPhase::Change => "battle_change",
            TurnPhase::Batonn => "battle_batonn",
        },
        PageState::Unknown => "unknown",
    };
    if matches!(wire.status_code, 301 | 302) && !wire.location.trim().is_empty() {
        return format!("http={}|page={page_tag}", wire.status_code);
    }
    let feat = extract_page_features(&wire.html);
    let err_flag = u8::from(feat.is_server_error());
    let ref_flag = u8::from(feat.has_meta_refresh);
    let end_flag = u8::from(feat.has_action_end_link);
    let ban_flag = match &feat.banner {
        Some(OutcomeBanner::Win { .. }) => "win",
        Some(OutcomeBanner::Lose { .. }) => "lose",
        Some(OutcomeBanner::Draw) => "draw",
        None => "none",
    };
    format!(
        "http={}|page={page_tag}|err={err_flag}|refresh={ref_flag}|end={end_flag}|banner={ban_flag}|actions={}|inputs={}|selects={}|submits={}",
        wire.status_code,
        feat.action_values.join(","),
        feat.input_names.join(","),
        feat.select_names.join(","),
        feat.submit_values.len(),
    )
}

/// Classify and parse a `PS.cgi` HTTP response into a typed `PageState`.
pub fn decode_page(wire: &HttpWire, request_url: &RoomUrl, vocab: &Vocab) -> PageState {
    let loc = wire.location.trim();
    if matches!(wire.status_code, 301 | 302) && !loc.is_empty() {
        let resolved = request_url
            .resolve_relative(loc)
            .unwrap_or_else(|_| loc.to_string());
        let low = loc.to_ascii_lowercase();
        if low.contains("pdinput.cgi") {
            let sim = Url::parse(&resolved)
                .ok()
                .and_then(|u| decode_query_param_euc_jp(&u, "sim"))
                .unwrap_or_default();
            return PageState::RedirectPdinput {
                location: resolved,
                sim,
            };
        }
        if low.contains("ps.html") {
            return PageState::Finished {
                reason: FinishedReason::RedirectPsHtml,
                outcome_banner: None,
            };
        }
        return PageState::RedirectOther { location: resolved };
    }

    let tokens = tokenize(&wire.html);
    let (feat, forms) = extract_page_features_from_tokens(&tokens);

    // 2. Server Error
    if feat.is_server_error() {
        let message = feat
            .h1
            .map(|(_, after)| after)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "ERROR".to_string());
        return PageState::ServerError { message };
    }

    // 3. Match Finished
    if feat.banner.is_some() || feat.has_action_end_link {
        return PageState::Finished {
            reason: FinishedReason::MatchEndPage,
            outcome_banner: feat.banner,
        };
    }

    // 4. Waiting states
    if (feat.text.contains("エントリーしました") || feat.text.contains("エントリー完了しました"))
        && !feat.has_any_action
    {
        return PageState::WaitingEntry;
    }
    if feat.text.contains("入力終了、相手の入力を待って下さい") {
        return PageState::WaitingSelect;
    }
    if feat.text.contains("入力が完了しました") && !feat.has_any_action {
        return PageState::SelectDone;
    }
    if feat.text.contains("相手の入力を待っています") || feat.title.contains("入力待ち") {
        return PageState::WaitingTurn;
    }

    // 5. Known `<input name="ACTION" value="...">` forms (exact priority order)
    if let Some((action_val, form)) = find_known_action_form(&forms) {
        match action_val {
            "ENTORY" => {
                let p1_name = extract_entory_p1_name(&tokens, &feat.text);
                let host_lturn = parse_room_turn_limit_from_tokens(&tokens, &forms, &feat.text);
                let declared_inputs = form
                    .inputs
                    .iter()
                    .filter(|i| !i.name.is_empty())
                    .map(|i| i.name.clone())
                    .collect();
                return PageState::Entry(EntryForm {
                    p1_waiting: p1_name.is_some(),
                    p1_name,
                    host_lturn,
                    declared_inputs,
                });
            }
            "CHECK" => {
                let roster = decode_preview_from_tokens(&tokens, vocab).ok();
                let host_lturn = parse_room_turn_limit_from_tokens(&tokens, &forms, &feat.text);
                let sente_values = form
                    .inputs
                    .iter()
                    .filter(|i| i.name.eq_ignore_ascii_case("SENTE") && !i.value.is_empty())
                    .map(|i| i.value.clone())
                    .collect();
                let bench_checkboxes = form
                    .inputs
                    .iter()
                    .filter(|i| {
                        i.input_type == "checkbox"
                            && i.name
                                .strip_prefix(['P', 'p'])
                                .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
                    })
                    .map(|i| i.name.to_ascii_uppercase())
                    .collect();
                return PageState::PreviewCheck(CheckForm {
                    roster,
                    host_lturn,
                    sente_values,
                    bench_checkboxes,
                });
            }
            "SELECT" => {
                let hidden_fields = form
                    .inputs
                    .iter()
                    .filter(|i| !i.name.is_empty() && i.input_type == "hidden")
                    .map(|i| (i.name.to_ascii_uppercase(), i.value.clone()))
                    .collect();
                let confirmed_mons = parse_pdat_rows_from_tokens(&tokens, vocab);
                return PageState::PreviewSelect(SelectConfirmForm {
                    hidden_fields,
                    confirmed_mons,
                });
            }
            "BATONN" => {
                return PageState::BattleTurn(decode_battle_turn_from_tokens(
                    &tokens,
                    Some(form),
                    TurnPhase::Batonn,
                    vocab,
                ));
            }
            "CHANGE" => {
                return PageState::BattleTurn(decode_battle_turn_from_tokens(
                    &tokens,
                    Some(form),
                    TurnPhase::Change,
                    vocab,
                ));
            }
            "INPUT" => {
                return PageState::BattleTurn(decode_battle_turn_from_tokens(
                    &tokens,
                    Some(form),
                    TurnPhase::Input,
                    vocab,
                ));
            }
            _ => {}
        }
    }

    // 6. `<meta http-equiv="refresh">` fallbacks
    if feat.has_meta_refresh {
        if feat.text.contains("エントリー待ち") && feat.text.contains("対戦者を待っています")
        {
            return PageState::WaitingEntry;
        }
        if feat.text.contains("使用ポケモン選択")
            && feat.has_control_text("更新")
            && !feat.has_any_action
        {
            return PageState::WaitingSelect;
        }
    }

    // 7. Form select recovery (ONLY when `<input name="ACTION">` is absent!)
    if !feat.has_any_action {
        let mut recovered = decode_battle_turn_from_tokens(&tokens, None, TurnPhase::Input, vocab);
        if !recovered.options.is_empty() && recovered.has_now_input {
            let all_switches = recovered
                .options
                .iter()
                .all(|o| o.kind == OptionKind::Switch);
            recovered.phase = if all_switches {
                TurnPhase::Change
            } else {
                TurnPhase::Input
            };
            recovered.recovered_from = Some("form_select_recovery".to_string());
            return PageState::BattleTurn(recovered);
        }
    }

    PageState::Unknown
}

fn find_known_action_form(forms: &[HtmlForm]) -> Option<(&'static str, &HtmlForm)> {
    for &known in &["ENTORY", "CHECK", "SELECT", "BATONN", "CHANGE", "INPUT"] {
        for form in forms {
            if form
                .input_values("ACTION")
                .iter()
                .any(|v| v.eq_ignore_ascii_case(known))
            {
                return Some((known, form));
            }
        }
    }
    None
}

fn extract_entory_p1_name(tokens: &[Token], full_text: &str) -> Option<String> {
    let extract_line_prefix = |s: &str| -> Option<String> {
        let idx = s.find("さんがエントリーしています。")?;
        let before = &s[..idx];
        let line = before.rsplit(['\r', '\n']).next().unwrap_or(before);
        let name = line.split_whitespace().collect::<Vec<_>>().join(" ");
        (!name.is_empty()).then_some(name)
    };
    for span in extract_font_spans(tokens) {
        if let Some(name) = extract_line_prefix(&span.text) {
            return Some(name);
        }
    }
    extract_line_prefix(full_text)
}

/// Parse roster header from `CHECK` preview page or `LLOG` header (`parts[0]`).
pub fn decode_preview(html: &str, vocab: &Vocab) -> Result<PreviewRoster, ParseError> {
    let tokens = tokenize(html);
    decode_preview_from_tokens(&tokens, vocab)
}

pub(crate) fn decode_preview_from_tokens(
    tokens: &[Token],
    vocab: &Vocab,
) -> Result<PreviewRoster, ParseError> {
    let tables = extract_tables(tokens);

    let mut p1_name = "P1".to_string();
    let mut p2_name = "P2".to_string();
    'find_names: for tbl in &tables {
        for row in &tbl.rows {
            if row.cells.len() == 3
                && row.cells[1]
                    .attr("rowspan")
                    .is_some_and(|v| v.trim() == "2")
            {
                let n1 = row.cells[0].text().trim().to_string();
                let n2 = row.cells[2].text().trim().to_string();
                if !n1.is_empty() {
                    p1_name = n1;
                }
                if !n2.is_empty() {
                    p2_name = n2;
                }
                break 'find_names;
            }
        }
    }

    let mut valign_cells = Vec::new();
    for tbl in &tables {
        for row in &tbl.rows {
            for cell in &row.cells {
                if cell
                    .attr("valign")
                    .is_some_and(|v| v.trim().eq_ignore_ascii_case("middle"))
                {
                    valign_cells.push(cell);
                }
            }
        }
    }
    if valign_cells.len() < 2 {
        return Err(ParseError(format!(
            "preview header missing 2 roster cells (found {})",
            valign_cells.len()
        )));
    }

    let p1_mons = parse_preview_cell(&valign_cells[0].tokens, vocab)?;
    let p2_mons = parse_preview_cell(&valign_cells[1].tokens, vocab)?;
    if p1_mons.is_empty() || p2_mons.is_empty() {
        return Err(ParseError(format!(
            "empty parsed roster (p1={}, p2={})",
            p1_mons.len(),
            p2_mons.len()
        )));
    }

    Ok(PreviewRoster {
        p1_name,
        p2_name,
        p1_mons,
        p2_mons,
    })
}

fn parse_preview_cell(tokens: &[Token], vocab: &Vocab) -> Result<Vec<PreviewMon>, ParseError> {
    static RE_LV: OnceLock<Regex> = OnceLock::new();
    let re_lv = RE_LV.get_or_init(|| Regex::new(r"(?i)LV\s*(\d+)").unwrap());

    let raw_lines = extract_tt_or_br_lines(tokens);
    let mut mons = Vec::with_capacity(raw_lines.len());
    for line in raw_lines {
        let item_flag = line.contains('◯') || line.contains('○') || line.contains('●');
        let folded = fold_fullwidth_ascii(&line);
        let level = re_lv
            .captures(&folded)
            .and_then(|c| c[1].parse::<u8>().ok())
            .unwrap_or(50);
        let before_lv = re_lv.split(&folded).next().unwrap_or(&folded);
        let sp_id = vocab
            .lookup_species(before_lv)
            .ok_or_else(|| ParseError(format!("unknown species in preview cell: `{before_lv}`")))?
            .to_string();
        let gender = if sp_id == "nidoranm" {
            "M"
        } else if sp_id == "nidoranf" {
            "F"
        } else if before_lv.contains('♂') {
            "M"
        } else if before_lv.contains('♀') {
            "F"
        } else {
            ""
        }
        .to_string();
        let species = vocab.species_display(&sp_id).to_string();
        let species_jp_norm = if sp_id == "nidoranm" || sp_id == "nidoranf" {
            let base = norm_key(before_lv, true);
            let stripped = base.trim_end_matches(|c| {
                (sp_id == "nidoranm" && c == '♂') || (sp_id == "nidoranf" && c == '♀')
            });
            format!("{stripped}{}", if sp_id == "nidoranm" { "♂" } else { "♀" })
        } else {
            norm_key(before_lv, false)
        };
        mons.push(PreviewMon {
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

/// Parse a battle/forced-switch HTML page into `TurnForm`.
pub fn decode_battle_turn(html: &str, phase: TurnPhase, vocab: &Vocab) -> TurnForm {
    let tokens = tokenize(html);
    decode_battle_turn_from_tokens(&tokens, None, phase, vocab)
}

fn decode_battle_turn_from_tokens(
    tokens: &[Token],
    target_form: Option<&HtmlForm>,
    phase: TurnPhase,
    vocab: &Vocab,
) -> TurnForm {
    static RE_PP: OnceLock<Regex> = OnceLock::new();
    static RE_HP_OPT: OnceLock<Regex> = OnceLock::new();
    static RE_LV: OnceLock<Regex> = OnceLock::new();
    static RE_HP_CELL: OnceLock<Regex> = OnceLock::new();

    let re_pp = RE_PP.get_or_init(|| Regex::new(r"\[\s*(\d+)\s*\]").unwrap());
    let re_hp_opt = RE_HP_OPT.get_or_init(|| Regex::new(r"\[\s*(\d+)\s*/\s*(\d+)\s*\]").unwrap());
    let re_lv = RE_LV.get_or_init(|| Regex::new(r"(?i)L(\d+)").unwrap());
    let re_hp_cell =
        RE_HP_CELL.get_or_init(|| Regex::new(r"(?i)^HP\s*(\d+)\s*/\s*(\d+)$").unwrap());

    let forms = extract_forms(tokens);
    let form_ref: Option<&HtmlForm> = target_form.or_else(|| {
        forms.iter().find(|f| {
            f.selects
                .iter()
                .any(|s| s.name.eq_ignore_ascii_case("MOVE"))
        })
    });

    // Bind `NOW` and `MOVE` strictly to the SAME form (never borrow across sibling forms).
    let mut has_now_input = false;
    let mut now_token = String::new();
    if let Some(f) = form_ref {
        if let Some(inp) = f.inputs.iter().find(|i| i.name.eq_ignore_ascii_case("NOW")) {
            has_now_input = true;
            now_token = inp.value.clone();
        }
    }

    let mut options = Vec::new();
    let move_select = form_ref.and_then(|f| {
        f.selects
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case("MOVE"))
    });

    if let Some(sel) = move_select {
        for opt in &sel.options {
            let val = opt.value.trim().to_ascii_uppercase();
            let label = opt.label.clone();
            let folded = fold_fullwidth_ascii(&label);

            if let Some(rest) = val.strip_prefix('W') {
                if let Ok(slot_index) = rest.parse::<usize>() {
                    let pp = re_pp
                        .captures(&folded)
                        .and_then(|c| c[1].parse::<i32>().ok());
                    let before_bracket = folded.split('[').next().unwrap_or(&folded);
                    let move_id = vocab.lookup_move(before_bracket).map(str::to_string);
                    options.push(MoveOption {
                        value: val,
                        label,
                        kind: OptionKind::Move,
                        slot_index,
                        move_id,
                        pp,
                        species_id: None,
                        hp: None,
                        max_hp: None,
                        status: OptionStatus::None,
                    });
                    continue;
                }
            }
            if let Some(rest) = val.strip_prefix('C') {
                if let Ok(slot_index) = rest.parse::<usize>() {
                    let (hp, max_hp) = re_hp_opt
                        .captures(&folded)
                        .map(|c| (c[1].parse::<i32>().ok(), c[2].parse::<i32>().ok()))
                        .unwrap_or((None, None));
                    let before_bracket = folded.split('[').next().unwrap_or(&folded);
                    let species_id = vocab.lookup_species(before_bracket).map(str::to_string);
                    let after_hp = folded.split(']').nth(1).unwrap_or("");
                    let status = if hp == Some(0) {
                        OptionStatus::Explicit("fnt".to_string())
                    } else {
                        let st = parse_status_text(after_hp);
                        if !st.is_empty() {
                            OptionStatus::Explicit(st)
                        } else if after_hp.contains('●') {
                            OptionStatus::MaskedDot
                        } else {
                            OptionStatus::None
                        }
                    };
                    options.push(MoveOption {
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
                options.push(MoveOption {
                    value: val,
                    label,
                    kind: OptionKind::Auto,
                    slot_index: 0,
                    move_id: None,
                    pp: None,
                    species_id: None,
                    hp: None,
                    max_hp: None,
                    status: OptionStatus::None,
                });
                continue;
            }
            options.push(MoveOption {
                value: val,
                label,
                kind: OptionKind::Other,
                slot_index: 0,
                move_id: None,
                pp: None,
                species_id: None,
                hp: None,
                max_hp: None,
                status: OptionStatus::None,
            });
        }
    }

    let mut active_sides = [
        ActiveSideSummary {
            level: 50,
            ..Default::default()
        },
        ActiveSideSummary {
            level: 50,
            ..Default::default()
        },
    ];

    let tables = extract_tables(tokens);
    'find_status: for tbl in &tables {
        for (ri, row) in tbl.rows.iter().enumerate() {
            if row.cells.len() != 2 {
                continue;
            }
            let c0 = fold_fullwidth_ascii(&row.cells[0].text()).trim().to_string();
            let c1 = fold_fullwidth_ascii(&row.cells[1].text()).trim().to_string();
            if !(re_lv.is_match(&c0) && re_lv.is_match(&c1)) {
                continue;
            }
            let b0 = re_lv.split(&c0).next().unwrap_or(&c0);
            let b1 = re_lv.split(&c1).next().unwrap_or(&c1);
            let sp0 = vocab.lookup_species(b0).map(str::to_string);
            let sp1 = vocab.lookup_species(b1).map(str::to_string);
            if sp0.is_none() || sp1.is_none() {
                continue;
            }
            for (s, (cell_txt, before_l, sp_id)) in
                [(&c0, b0, sp0), (&c1, b1, sp1)].into_iter().enumerate()
            {
                if let Some(lv) = re_lv.captures(cell_txt).and_then(|c| c[1].parse::<u8>().ok()) {
                    active_sides[s].level = lv;
                }
                active_sides[s].gender = match sp_id.as_deref() {
                    Some("nidoranm") => "M",
                    Some("nidoranf") => "F",
                    _ if before_l.contains('♂') => "M",
                    _ if before_l.contains('♀') => "F",
                    _ => "",
                }
                .to_string();
                active_sides[s].species_id = sp_id;
            }
            // Look for immediately following HP row and optional Status row in the same table.
            for hi in (ri + 1)..tbl.rows.len() {
                if tbl.rows[hi].cells.len() != 2 {
                    continue;
                }
                let h0 = fold_fullwidth_ascii(&tbl.rows[hi].cells[0].text())
                    .trim()
                    .to_string();
                let h1 = fold_fullwidth_ascii(&tbl.rows[hi].cells[1].text())
                    .trim()
                    .to_string();
                if let (Some(cap0), Some(cap1)) = (re_hp_cell.captures(&h0), re_hp_cell.captures(&h1))
                {
                    active_sides[0].hp = cap0[1].parse::<i32>().ok();
                    active_sides[0].max_hp = cap0[2].parse::<i32>().ok();
                    active_sides[1].hp = cap1[1].parse::<i32>().ok();
                    active_sides[1].max_hp = cap1[2].parse::<i32>().ok();
                    if let Some(st_row) = tbl.rows.get(hi + 1) {
                        if st_row.cells.len() == 2 {
                            active_sides[0].status = parse_status_text(&st_row.cells[0].text());
                            active_sides[1].status = parse_status_text(&st_row.cells[1].text());
                            active_sides[0].status_parsed = true;
                            active_sides[1].status_parsed = true;
                        }
                    }
                    break;
                }
            }
            break 'find_status;
        }
    }

    TurnForm {
        phase,
        has_now_input,
        now_token,
        options,
        active_sides,
        recovered_from: None,
    }
}

/// Parse a `PS.cgi?ACTION=PDAT` HTML document into `PdatState`.
pub fn decode_pdat(html: &str, vocab: &Vocab) -> Result<PdatState, ParseError> {
    let tokens = tokenize(html);
    let mons = parse_pdat_rows_from_tokens(&tokens, vocab);
    let text = fold_fullwidth_ascii(&plain_text(&tokens));
    static RE_REM: OnceLock<Regex> = OnceLock::new();
    let re_rem = RE_REM.get_or_init(|| Regex::new(r"相手の残り:\s*(\d+)").unwrap());
    let foe_remaining = re_rem
        .captures(&text)
        .and_then(|c| c[1].parse::<usize>().ok());
    Ok(PdatState {
        mons,
        foe_remaining,
    })
}

fn parse_pdat_rows_from_tokens(tokens: &[Token], vocab: &Vocab) -> Vec<PdatMon> {
    let tables = extract_tables(tokens);
    let mut mons = Vec::new();
    for tbl in tables {
        for row in tbl.rows {
            if row.cells.len() != 9 {
                continue;
            }
            let cells: Vec<String> = row.cells.iter().map(|c| c.text()).collect();
            if let Some(mon) = parse_pdat_9cells(&cells, vocab) {
                mons.push(mon);
            }
        }
    }
    mons
}

fn parse_pdat_9cells(cells: &[String], vocab: &Vocab) -> Option<PdatMon> {
    if cells.len() != 9 {
        return None;
    }
    static RE_HP: OnceLock<Regex> = OnceLock::new();
    static RE_MV: OnceLock<Regex> = OnceLock::new();
    let re_hp = RE_HP.get_or_init(|| Regex::new(r"^(-?\d+)\s*/\s*(\d+)$").unwrap());
    let re_mv = RE_MV.get_or_init(|| Regex::new(r"^(.+?)\s*\(\s*(\d+)\s*\)$").unwrap());

    let lv_str = fold_fullwidth_ascii(&cells[0]).trim().to_string();
    let level = lv_str.parse::<u8>().ok()?;

    let hp_str = fold_fullwidth_ascii(&cells[2])
        .replace('\u{2212}', "-")
        .trim()
        .to_string();
    let hp_cap = re_hp.captures(&hp_str)?;
    let hp = hp_cap[1].parse::<i32>().ok()?;
    let max_hp = hp_cap[2].parse::<i32>().ok()?.max(1);

    let raw_name = cells[1].trim();
    let species_id = vocab.lookup_species(raw_name).map(str::to_string);
    let gender = match species_id.as_deref() {
        Some("nidoranm") => "M",
        Some("nidoranf") => "F",
        _ if raw_name.contains('♂') => "M",
        _ if raw_name.contains('♀') => "F",
        _ => "",
    }
    .to_string();

    // Zero-HP faint override (Probe 12I Dugtrio `0／141` with blank status cell).
    let status = if hp <= 0 {
        "fnt".to_string()
    } else {
        parse_status_text(&cells[3])
    };

    let mut moves = Vec::new();
    for cell in &cells[4..8] {
        let folded = fold_fullwidth_ascii(cell).trim().to_string();
        if let Some(mc) = re_mv.captures(&folded) {
            let name_part = mc[1].trim();
            if !name_part.is_empty() {
                if let (Some(mid), Ok(pp)) = (vocab.lookup_move(name_part), mc[2].parse::<i32>()) {
                    moves.push(PdatMove {
                        move_id: mid.to_string(),
                        pp,
                    });
                }
            }
        }
    }

    let raw_item = norm_key(&cells[8], false);
    let item = if raw_item.is_empty() || raw_item == "なし" {
        String::new()
    } else {
        vocab.lookup_item(&raw_item).unwrap_or("").to_string()
    };

    Some(PdatMon {
        species_id,
        level,
        gender,
        status,
        hp,
        max_hp,
        item,
        moves,
    })
}

/// Adapter for flattened `PDAT` text rows stored in `probe12*.manifest.json` (`steps[].pdat`).
/// Example row: `"| 50 | | ミュウ | | 206／206 | | | | はねる(64) | | バトンタッチ(64) | | じこさいせい(32) | | まもる(16) | | |"`.
pub fn decode_pdat_flat_rows(rows: &[String], vocab: &Vocab) -> Result<PdatState, ParseError> {
    static RE_REM: OnceLock<Regex> = OnceLock::new();
    let re_rem = RE_REM.get_or_init(|| Regex::new(r"相手の残り:\s*(\d+)").unwrap());

    let mut mons = Vec::new();
    let mut foe_remaining = None;
    for row in rows {
        let folded = fold_fullwidth_ascii(row);
        if foe_remaining.is_none() {
            if let Some(c) = re_rem.captures(&folded) {
                foe_remaining = c[1].parse::<usize>().ok();
            }
        }
        let trimmed = row.trim();
        if !trimmed.starts_with('|') {
            continue;
        }
        // Split `"| c0 | | c1 | ... | c8 |"` into individual pipe-framed cells.
        let mut cells: Vec<String> = Vec::new();
        let parts: Vec<&str> = trimmed.split('|').collect();
        // Format `| a | | b |` has cell contents at odd indices 1, 3, 5, ...
        let mut idx = 1usize;
        while idx + 1 < parts.len() {
            cells.push(parts[idx].trim().to_string());
            idx += 2;
        }
        if cells.len() == 9 {
            if let Some(mon) = parse_pdat_9cells(&cells, vocab) {
                mons.push(mon);
            }
        }
    }
    Ok(PdatState {
        mons,
        foe_remaining,
    })
}

/// Detect explicit room turn limit (`L_TURN`) advertised in `PS.cgi` HTML.
pub fn parse_room_turn_limit(html: &str) -> Option<u16> {
    let tokens = tokenize(html);
    let forms = extract_forms(&tokens);
    let text = plain_text(&tokens);
    parse_room_turn_limit_from_tokens(&tokens, &forms, &text)
}

fn parse_room_turn_limit_from_tokens(
    _tokens: &[Token],
    forms: &[HtmlForm],
    text: &str,
) -> Option<u16> {
    static RE_JP: OnceLock<Regex> = OnceLock::new();
    let re_jp = RE_JP.get_or_init(|| {
        Regex::new(r"(?:ターン制限|最大ターン)[:\s]*(\d+)|(\d+)\s*ターン制限").unwrap()
    });
    let folded = fold_fullwidth_ascii(text);
    if let Some(c) = re_jp.captures(&folded) {
        let s = c.get(1).or_else(|| c.get(2)).map(|m| m.as_str())?;
        return s.parse::<u16>().ok();
    }
    for f in forms {
        for v in f.input_values("L_TURN") {
            if let Ok(n) = fold_fullwidth_ascii(v).trim().parse::<u16>() {
                return Some(n);
            }
        }
    }
    None
}

/// Resolve match outcome from an official end banner (comment-stripped).
pub fn resolve_outcome(html: &str, bot_name: &str, foe_name: Option<&str>) -> MatchOutcome {
    let tokens = tokenize(html);
    let bot_norm = norm_trainer_compare(bot_name);
    let foe_norm = foe_name.map(norm_trainer_compare);

    if let Some(banner) = parse_official_banner_from_tokens(&tokens) {
        return resolve_banner_outcome(&banner, &bot_norm, foe_norm.as_deref());
    }

    let text = norm_trainer_compare(&plain_text(&tokens));
    let has_whole_winner = |haystack: &str, name: &str| -> bool {
        if name.is_empty() {
            return false;
        }
        let needle = format!("{name} WIN!");
        let mut start = 0usize;
        while let Some(rel) = haystack[start..].find(&needle) {
            let abs = start + rel;
            let before_ok = abs == 0
                || haystack[..abs]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_whitespace);
            let after_idx = abs + needle.len();
            let after_ok = after_idx == haystack.len()
                || haystack[after_idx..]
                    .chars()
                    .next()
                    .is_some_and(char::is_whitespace);
            if before_ok && after_ok {
                return true;
            }
            start = abs + 1;
        }
        false
    };
    let bot_win = has_whole_winner(&text, &bot_norm);
    let foe_win = foe_norm.as_deref().is_some_and(|f| has_whole_winner(&text, f));
    if bot_win && !foe_win {
        MatchOutcome::Win
    } else if foe_win && !bot_win {
        MatchOutcome::Lose
    } else {
        let mut raw_draw = String::new();
        for t in &tokens {
            match t {
                Token::Text(s) => raw_draw.push_str(s),
                Token::StartTag { .. } | Token::EndTag { .. } => raw_draw.push(' '),
            }
        }
        let mut draw_text = norm_trainer_compare(&raw_draw);
        for name in [Some(bot_norm.as_str()), foe_norm.as_deref()]
            .into_iter()
            .flatten()
        {
            draw_text = scrub_trainer_name_occurrences(&draw_text, name);
        }
        if draw_text
            .split_whitespace()
            .any(|w| w.eq_ignore_ascii_case("DRAW") || w.eq_ignore_ascii_case("DRAW!"))
        {
            MatchOutcome::Draw
        } else {
            MatchOutcome::Undecided
        }
    }
}

/// Replace whole-word occurrences of `name` with spaces so trainer names
/// containing `DRAW` (e.g., `Captain DRAW Club`) cannot falsely trigger the
/// plain-text `DRAW` fallback without disturbing substrings of other words.
fn scrub_trainer_name_occurrences(haystack: &str, name: &str) -> String {
    if name.is_empty() {
        return haystack.to_string();
    }
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0usize;
    while let Some(rel) = haystack[cursor..].find(name) {
        let abs = cursor + rel;
        let end = abs + name.len();
        let before_ok = abs == 0
            || !haystack[..abs]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric());
        let after_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '!');
        if before_ok && after_ok {
            out.push_str(&haystack[cursor..abs]);
            out.push(' ');
            cursor = end;
        } else {
            let next_char_len = haystack[abs..]
                .chars()
                .next()
                .map(char::len_utf8)
                .unwrap_or(1);
            out.push_str(&haystack[cursor..abs + next_char_len]);
            cursor = abs + next_char_len;
        }
    }
    out.push_str(&haystack[cursor..]);
    out
}

pub fn resolve_banner_outcome(
    banner: &OutcomeBanner,
    bot_norm: &str,
    foe_norm: Option<&str>,
) -> MatchOutcome {
    match banner {
        OutcomeBanner::Win { winner } => {
            if !bot_norm.is_empty() && winner == bot_norm {
                MatchOutcome::Win
            } else if foe_norm.is_some_and(|f| !f.is_empty() && winner == f)
                || (!winner.is_empty() && !bot_norm.is_empty())
            {
                MatchOutcome::Lose
            } else {
                MatchOutcome::Undecided
            }
        }
        OutcomeBanner::Lose { loser } => {
            if !bot_norm.is_empty() && loser == bot_norm {
                MatchOutcome::Lose
            } else if foe_norm.is_some_and(|f| !f.is_empty() && loser == f) {
                MatchOutcome::Win
            } else if !loser.is_empty() {
                MatchOutcome::Lose
            } else {
                MatchOutcome::Undecided
            }
        }
        OutcomeBanner::Draw => MatchOutcome::Draw,
    }
}
