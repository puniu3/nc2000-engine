//! Standalone clean-room pure wire codec and parser for Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`).
//!
//! Specification: `docs/castle-wire-spec.md`.
//!
//! Two symmetric pure directions:
//! 1. Decode (`Wire / HTML -> State`): `decode_http`, `decode_page`, `decode_preview`,
//!    `decode_battle_turn`, `decode_pdat`, `decode_pdat_flat_rows`, `resolve_outcome`,
//!    `decode_llog`, `sync_llog`.
//! 2. Encode (`(State, ActionCommit) -> HttpOp`): `commit_action`, `resolve_pdinput_return`,
//!    `encode_pd0_cookie`, `encode_pd0_records`, `verify_battle_post_accepted`,
//!    `verify_select_post_outcome`.

pub mod commit;
pub mod html;
pub mod llog;
pub mod page;
pub mod vocab;
pub mod wire;

pub use commit::{
    commit_action, resolve_pdinput_return, verify_battle_post_accepted, verify_select_post_outcome,
    ActionCommit, CommitError, CompanionKind, EntryMode, HttpOp, RoomContext, SelectPostOutcome,
    WaitReason,
};
pub use llog::{
    decode_llog, preview_protocol_lines, sync_llog, BerryCureKind, CastleEvent, DamageSource,
    HealSource, HpChangeKind, LlogCursor, LlogOptions, LlogState, LlogSync, SyncError, TurnEvents,
};
pub use page::{
    decode_battle_turn, decode_page, decode_pdat, decode_pdat_flat_rows, decode_preview,
    extract_page_features, parse_room_turn_limit, parse_status_text, resolve_banner_outcome,
    resolve_outcome, structural_fingerprint, ActiveSideSummary, BattleSubmitKey, CheckForm,
    EntryForm, FinishedReason, MatchOutcome, MoveOption, OptionKind, OptionStatus, OutcomeBanner,
    PageFeatures, PageState, ParseError, PdatMon, PdatMove, PdatState, PreviewMon, PreviewRoster,
    SelectConfirmForm, TurnForm, TurnPhase,
};
pub use vocab::{fold_fullwidth_ascii, norm_key, norm_trainer_compare, pdinput_item_code, toid, Vocab};
pub use wire::{
    decode_euc_jp, decode_http, decode_query_param_euc_jp, encode_euc_jp_percent,
    encode_form_euc_jp, encode_form_pairs_euc_jp, encode_pd0_cookie, encode_pd0_records,
    http_origin, resolve_url_relative, same_origin, url_with_action, CodecError, HttpWire,
    RoomUrl, TeamSlotSpec, WireError,
};
