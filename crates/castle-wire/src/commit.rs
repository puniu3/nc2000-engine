//! Pure `(PageState, ActionCommit, RoomContext) -> Result<HttpOp, CommitError>` encoder.
//!
//! Validates every commit against the parsed page's actual form controls, same-origin
//! security constraints, and option playability before producing a wire HTTP operation.

use std::collections::HashSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use url::Url;

use crate::page::{BattleSubmitKey, FinishedReason, PageState};
use crate::wire::{
    encode_euc_jp_percent, encode_form_pairs_euc_jp, resolve_url_relative, HttpWire, RoomUrl,
    WireError,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoomContext {
    pub room_url: RoomUrl,
    pub trainer_name: String,
    pub password: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EntryMode {
    Host,
    Join,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CompanionKind {
    Pdat,
    Llog,
}

impl CompanionKind {
    pub fn action_str(self) -> &'static str {
        match self {
            Self::Pdat => "PDAT",
            Self::Llog => "LLOG",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "commit", rename_all = "snake_case")]
pub enum ActionCommit {
    EnterRoom {
        mode: EntryMode,
        #[serde(default)]
        msg: String,
        #[serde(default)]
        tlimit: u32,
        #[serde(default)]
        lturn: u16,
    },
    RegisterParty {
        /// 1-based saved cookie slot (`CBAN=1` selects `PD0`).
        slot: u8,
    },
    FollowRedirect,
    SubmitPreview {
        /// 0-based indices (`[lead, bench1, bench2]`, 1..=3 distinct slots).
        picked: Vec<usize>,
    },
    ConfirmPreview {
        /// 0-based indices (`[lead, bench1, bench2]`, 1..=3 distinct slots).
        picked: Vec<usize>,
    },
    SubmitTurn {
        option_value: String,
    },
    Withdraw,
    ResetStaleTitle,
    FetchCompanion {
        kind: CompanionKind,
    },
    Poll,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitReason {
    WaitingForHost,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum HttpOp {
    Get {
        url: String,
    },
    PostForm {
        url: String,
        fields: Vec<(String, String)>,
        encoded_body: String,
    },
    PostRaw {
        url: String,
        body: String,
    },
    Wait {
        reason: WaitReason,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectPostOutcome {
    Accepted,
    FollowRedirect,
    Rejected,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum CommitError {
    IncompatibleState { commit: &'static str, page: &'static str },
    RoomOccupied { p1_name: Option<String> },
    CrossOriginRedirect { target: String },
    InvalidPartySlot(u8),
    InvalidPreviewPick(String),
    PreviewControlMismatch(String),
    SelectConfirmationMismatch(String),
    IllegalBattleOption(String),
    Wire(WireError),
}

impl fmt::Display for CommitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IncompatibleState { commit, page } => {
                write!(f, "commit `{commit}` is not valid on page `{page}`")
            }
            Self::RoomOccupied { p1_name } => {
                write!(f, "cannot host: room already occupied by {p1_name:?}")
            }
            Self::CrossOriginRedirect { target } => {
                write!(f, "refused cross-origin or non-HTTP target `{target}`")
            }
            Self::InvalidPartySlot(s) => write!(f, "invalid PDINPUT party slot {s} (must be >= 1)"),
            Self::InvalidPreviewPick(m) => write!(f, "invalid preview pick: {m}"),
            Self::PreviewControlMismatch(m) => write!(f, "preview form control mismatch: {m}"),
            Self::SelectConfirmationMismatch(m) => {
                write!(f, "SELECT confirmation mismatch: {m}")
            }
            Self::IllegalBattleOption(m) => write!(f, "illegal battle option: {m}"),
            Self::Wire(e) => write!(f, "wire error: {e}"),
        }
    }
}

impl std::error::Error for CommitError {}

impl From<WireError> for CommitError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

fn page_tag(page: &PageState) -> &'static str {
    match page {
        PageState::RedirectPdinput { .. } => "redirect_pdinput",
        PageState::RedirectOther { .. } => "redirect_other",
        PageState::Finished { .. } => "finished",
        PageState::ServerError { .. } => "server_error",
        PageState::WaitingEntry => "waiting_entry",
        PageState::WaitingSelect => "waiting_select",
        PageState::SelectDone => "select_done",
        PageState::WaitingTurn => "waiting_turn",
        PageState::Entry(_) => "entry",
        PageState::PreviewCheck(_) => "preview_check",
        PageState::PreviewSelect(_) => "preview_select",
        PageState::BattleTurn(_) => "battle_turn",
        PageState::Unknown => "unknown",
    }
}

fn post_form_op(url: &RoomUrl, fields: Vec<(String, String)>) -> HttpOp {
    let encoded_body = encode_form_pairs_euc_jp(&fields);
    HttpOp::PostForm {
        url: url.as_str().to_string(),
        fields,
        encoded_body,
    }
}

fn validate_pick_indices(picked: &[usize], roster_len: Option<usize>) -> Result<(), CommitError> {
    if picked.is_empty() || picked.len() > 3 {
        return Err(CommitError::InvalidPreviewPick(format!(
            "expected 1..=3 picked slots, got {}",
            picked.len()
        )));
    }
    let mut seen = HashSet::new();
    for &idx in picked {
        if !seen.insert(idx) {
            return Err(CommitError::InvalidPreviewPick(format!(
                "duplicate slot index {idx}"
            )));
        }
        if let Some(len) = roster_len {
            if idx >= len {
                return Err(CommitError::InvalidPreviewPick(format!(
                    "slot index {idx} out of bounds for roster len {len}"
                )));
            }
        }
    }
    Ok(())
}

fn build_preview_fields(
    action: &str,
    picked: &[usize],
    ctx: &RoomContext,
) -> Vec<(String, String)> {
    let mut fields = vec![
        ("ACTION".to_string(), action.to_string()),
        ("NAME".to_string(), ctx.trainer_name.clone()),
        ("PASS".to_string(), ctx.password.clone()),
        ("SENTE".to_string(), (picked[0] + 1).to_string()),
    ];
    for &bench_idx in &picked[1..] {
        fields.push((format!("P{}", bench_idx + 1), "1".to_string()));
    }
    fields
}

/// Pure function mapping `(PageState, ActionCommit, RoomContext)` into a validated `HttpOp`.
pub fn commit_action(
    page: &PageState,
    commit: &ActionCommit,
    ctx: &RoomContext,
) -> Result<HttpOp, CommitError> {
    match commit {
        ActionCommit::FetchCompanion { kind } => {
            let url = ctx.room_url.with_action(kind.action_str())?;
            Ok(HttpOp::Get { url })
        }
        ActionCommit::Withdraw => match page {
            PageState::Finished { .. } => Err(CommitError::IncompatibleState {
                commit: "withdraw",
                page: page_tag(page),
            }),
            _ => Ok(post_form_op(
                &ctx.room_url,
                vec![
                    ("ACTION".to_string(), "TAIJOU".to_string()),
                    ("NAME".to_string(), ctx.trainer_name.clone()),
                    ("PASS".to_string(), ctx.password.clone()),
                ],
            )),
        },
        ActionCommit::Poll => match page {
            PageState::WaitingEntry
            | PageState::WaitingSelect
            | PageState::SelectDone
            | PageState::WaitingTurn => Ok(HttpOp::Get {
                url: ctx.room_url.as_str().to_string(),
            }),
            _ => Err(CommitError::IncompatibleState {
                commit: "poll",
                page: page_tag(page),
            }),
        },
        ActionCommit::ResetStaleTitle => match page {
            PageState::Finished {
                reason: FinishedReason::MatchEndPage,
                ..
            } => Ok(HttpOp::Get {
                url: ctx.room_url.with_action("TITLE")?,
            }),
            _ => Err(CommitError::IncompatibleState {
                commit: "reset_stale_title",
                page: page_tag(page),
            }),
        },
        ActionCommit::EnterRoom {
            mode,
            msg,
            tlimit,
            lturn,
        } => {
            let PageState::Entry(form) = page else {
                return Err(CommitError::IncompatibleState {
                    commit: "enter_room",
                    page: page_tag(page),
                });
            };
            if *mode == EntryMode::Host && form.p1_waiting {
                return Err(CommitError::RoomOccupied {
                    p1_name: form.p1_name.clone(),
                });
            }
            if *mode == EntryMode::Join && !form.p1_waiting {
                return Ok(HttpOp::Wait {
                    reason: WaitReason::WaitingForHost,
                });
            }
            if form.p1_waiting {
                Ok(post_form_op(
                    &ctx.room_url,
                    vec![
                        ("ACTION".to_string(), "ENTORY".to_string()),
                        ("NAME".to_string(), ctx.trainer_name.clone()),
                        ("PASS".to_string(), ctx.password.clone()),
                        ("TEAM".to_string(), "0".to_string()),
                    ],
                ))
            } else {
                Ok(post_form_op(
                    &ctx.room_url,
                    vec![
                        ("ACTION".to_string(), "ENTORY".to_string()),
                        ("NAME".to_string(), ctx.trainer_name.clone()),
                        ("PASS".to_string(), ctx.password.clone()),
                        ("MSG".to_string(), msg.clone()),
                        ("TLIMIT".to_string(), tlimit.to_string()),
                        ("L_TURN".to_string(), lturn.to_string()),
                        ("TEAM".to_string(), "0".to_string()),
                    ],
                ))
            }
        }
        ActionCommit::RegisterParty { slot } => {
            let PageState::RedirectPdinput { location, sim } = page else {
                return Err(CommitError::IncompatibleState {
                    commit: "register_party",
                    page: page_tag(page),
                });
            };
            if *slot == 0 {
                return Err(CommitError::InvalidPartySlot(*slot));
            }
            if !ctx.room_url.same_origin_url(location) {
                return Err(CommitError::CrossOriginRedirect {
                    target: location.clone(),
                });
            }
            let post_url = Url::parse(location)
                .map(|mut u| {
                    u.set_query(None);
                    u.set_fragment(None);
                    u.to_string()
                })
                .map_err(|e| WireError::InvalidUrl(format!("{location}: {e}")))?;
            let body = format!(
                "ACTION=RE&CBAN={slot}&PD=&sim={}&CH=on&submit=%B7%E8%C4%EA",
                encode_euc_jp_percent(sim)
            );
            Ok(HttpOp::PostRaw {
                url: post_url,
                body,
            })
        }
        ActionCommit::FollowRedirect => {
            let PageState::RedirectOther { location } = page else {
                return Err(CommitError::IncompatibleState {
                    commit: "follow_redirect",
                    page: page_tag(page),
                });
            };
            if !ctx.room_url.same_origin_url(location) {
                return Err(CommitError::CrossOriginRedirect {
                    target: location.clone(),
                });
            }
            Ok(HttpOp::Get {
                url: location.clone(),
            })
        }
        ActionCommit::SubmitPreview { picked } => {
            let PageState::PreviewCheck(form) = page else {
                return Err(CommitError::IncompatibleState {
                    commit: "submit_preview",
                    page: page_tag(page),
                });
            };
            let roster_len = form
                .roster
                .as_ref()
                .map(|r| r.p1_mons.len().max(r.p2_mons.len()));
            validate_pick_indices(picked, roster_len)?;
            let sente_val = (picked[0] + 1).to_string();
            if !form.sente_values.is_empty() && !form.sente_values.contains(&sente_val) {
                return Err(CommitError::PreviewControlMismatch(format!(
                    "SENTE={sente_val} not in declared radio values {:?}",
                    form.sente_values
                )));
            }
            if !form.bench_checkboxes.is_empty() {
                for &b in &picked[1..] {
                    let key = format!("P{}", b + 1);
                    if !form.bench_checkboxes.contains(&key) {
                        return Err(CommitError::PreviewControlMismatch(format!(
                            "checkbox `{key}` not in declared controls {:?}",
                            form.bench_checkboxes
                        )));
                    }
                }
            }
            Ok(post_form_op(
                &ctx.room_url,
                build_preview_fields("CHECK", picked, ctx),
            ))
        }
        ActionCommit::ConfirmPreview { picked } => {
            let PageState::PreviewSelect(form) = page else {
                return Err(CommitError::IncompatibleState {
                    commit: "confirm_preview",
                    page: page_tag(page),
                });
            };
            validate_pick_indices(picked, None)?;
            // If server echoed hidden confirmation controls (`SENTE`, `P{slot}=1`), verify exact match!
            let declared_sente = form
                .hidden_fields
                .iter()
                .find(|(k, _)| k == "SENTE")
                .map(|(_, v)| v.as_str());
            let want_sente = (picked[0] + 1).to_string();
            if let Some(ds) = declared_sente {
                if ds != want_sente {
                    return Err(CommitError::SelectConfirmationMismatch(format!(
                        "server SELECT form confirms SENTE={ds}, commit wanted {want_sente}"
                    )));
                }
            }
            let declared_bench: HashSet<&str> = form
                .hidden_fields
                .iter()
                .filter(|(k, v)| {
                    k.strip_prefix('P')
                        .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
                        && v == "1"
                })
                .map(|(k, _)| k.as_str())
                .collect();
            if declared_sente.is_some() || !declared_bench.is_empty() {
                let want_bench: HashSet<String> =
                    picked[1..].iter().map(|&b| format!("P{}", b + 1)).collect();
                let want_refs: HashSet<&str> = want_bench.iter().map(String::as_str).collect();
                if declared_bench != want_refs {
                    return Err(CommitError::SelectConfirmationMismatch(format!(
                        "server SELECT form confirms bench {declared_bench:?}, commit wanted {want_bench:?}"
                    )));
                }
            }
            Ok(post_form_op(
                &ctx.room_url,
                build_preview_fields("SELECT", picked, ctx),
            ))
        }
        ActionCommit::SubmitTurn { option_value } => {
            let PageState::BattleTurn(form) = page else {
                return Err(CommitError::IncompatibleState {
                    commit: "submit_turn",
                    page: page_tag(page),
                });
            };
            let want = option_value.trim().to_ascii_uppercase();
            let matching: Vec<_> = form.options.iter().filter(|o| o.value == want).collect();
            let Some(&opt) = matching.first() else {
                return Err(CommitError::IllegalBattleOption(format!(
                    "`{option_value}` not found in form options"
                )));
            };
            if let Some(bad) = matching.iter().find(|o| !o.is_playable()) {
                return Err(CommitError::IllegalBattleOption(format!(
                    "`{want}` (`{}`) is not playable",
                    bad.label
                )));
            }
            Ok(post_form_op(
                &ctx.room_url,
                vec![
                    ("ACTION".to_string(), form.phase.action_name().to_string()),
                    ("NAME".to_string(), ctx.trainer_name.clone()),
                    ("PASS".to_string(), ctx.password.clone()),
                    ("MOVE".to_string(), opt.value.clone()),
                    ("NOW".to_string(), form.now_token.clone()),
                ],
            ))
        }
    }
}

/// Resolve the return navigation after posting to `PDINPUT.cgi` against `pdinput_post_url`
/// (which may live in a different directory than `room_url`), enforcing same-origin.
pub fn resolve_pdinput_return(
    wire: &HttpWire,
    pdinput_post_url: &str,
    room_url: &RoomUrl,
) -> Result<HttpOp, CommitError> {
    let loc = wire.location.trim();
    if loc.is_empty() {
        return Ok(HttpOp::Get {
            url: room_url.as_str().to_string(),
        });
    }
    let next = resolve_url_relative(pdinput_post_url, loc)?;
    if !room_url.same_origin_url(&next) {
        return Err(CommitError::CrossOriginRedirect { target: next });
    }
    Ok(HttpOp::Get { url: next })
}

/// Verify whether a battle POST response transitioned away from an error or identical form.
pub fn verify_battle_post_accepted(resp_page: &PageState, prev_key: &BattleSubmitKey) -> bool {
    match resp_page {
        PageState::WaitingTurn | PageState::Finished { .. } => true,
        PageState::BattleTurn(next) => next.submit_key() != *prev_key,
        _ => false,
    }
}

/// Classify a `SELECT` POST response (`RedirectOther`/`RedirectPdinput` must be followed before marking consumed;
/// `Unknown` / empty bodies do not prove `SELECT` was consumed and must be retried).
pub fn verify_select_post_outcome(resp_page: &PageState) -> SelectPostOutcome {
    match resp_page {
        PageState::PreviewSelect(_) | PageState::ServerError { .. } | PageState::Unknown => {
            SelectPostOutcome::Rejected
        }
        PageState::RedirectOther { .. } | PageState::RedirectPdinput { .. } => {
            SelectPostOutcome::FollowRedirect
        }
        _ => SelectPostOutcome::Accepted,
    }
}
