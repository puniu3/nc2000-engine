//! Pure, I/O-free finite-state machine for the Gym Leader's Castle polling loop.
//!
//! Isolates all lifecycle phase transitions, bounded retry budgets, redirect loop
//! guards, and battle-POST idempotency from TCP I/O, timers, and logging so the
//! state machine can be exhaustively model-checked offline.

use castle_wire::{BattleSubmitKey, FinishedReason, PageState, SelectPostOutcome};

pub const MAX_ENTRY_ATTEMPTS: u32 = 3;
pub const MAX_POST_RETRIES: u32 = 3;
pub const MAX_SELECT_RETRIES: u32 = 5;
pub const MAX_REDIRECT_STREAK: u32 = 10;
pub const MAX_PDINPUT_ATTEMPTS: u32 = 6;
pub const MAX_STALE_TITLE_RESETS: u32 = 2;
pub const MAX_UNKNOWN_STREAK: u32 = 15;
pub const MAX_ERROR_STREAK: u32 = 10;

/// Coarse match lifecycle phase replacing scattered `entered` / `match_started` booleans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunnerPhase {
    /// Before room entry has been confirmed by the server.
    PreEntry,
    /// Entered the room (waiting for opponent or completing pre-match entry).
    WaitingOpponent,
    /// Match has started (Team Preview confirmed / WaitingSelect / BattleTurn).
    InMatch,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingPost {
    pub submit_key: BattleSubmitKey,
    pub option_value: String,
    pub attempts: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishedDecision {
    ResetStaleTitle,
    FinishMatch { emit_entry_failed: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RedirectDecision {
    Follow { throttle: bool, streak: u32 },
    AbortLoop { streak: u32, emit_entry_failed: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServerErrorDecision {
    FailRoomOccupied,
    AbortMaxErrors { streak: u32, emit_entry_failed: bool },
    RetryPoll { streak: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryDecision {
    FinishAlreadyEntered,
    FailEntryRejected,
    SubmitEntry { joined_as_p2: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PdinputDecision {
    Proceed { attempt: u32 },
    AbortMaxRetries { attempt: u32, emit_entry_failed: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckDecision {
    Proceed {
        attempt: u32,
        needs_poll_sleep: bool,
        newly_entered: bool,
    },
    AbortMaxRetries {
        attempt: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectDecision {
    SubmitConfirm {
        attempt: u32,
        newly_entered: bool,
    },
    WaitAlreadySent {
        newly_entered: bool,
    },
    AbortMaxRetries {
        attempt: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BattleTurnDecision {
    SkipAlreadySubmitted {
        newly_entered: bool,
    },
    RetryPending {
        pending: PendingPost,
        newly_entered: bool,
    },
    AbortPostRetryExhausted {
        pending: PendingPost,
    },
    DecideFresh {
        newly_entered: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnknownDecision {
    RetryPoll { streak: u32 },
    AbortMaxUnknown { streak: u32, emit_entry_failed: bool },
}

/// Pure finite-state machine governing a single Castle match lifecycle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunnerFsm {
    phase: RunnerPhase,
    joined_as_p2: bool,
    preview_sent: bool,
    last_submitted_key: Option<BattleSubmitKey>,
    pending_retry: Option<PendingPost>,
    entry_attempts: u32,
    select_attempts: u32,
    check_attempts: u32,
    redirect_streak: u32,
    pdinput_attempts: u32,
    stale_title_resets: u32,
    unknown_streak: u32,
    error_streak: u32,
}

impl Default for RunnerFsm {
    fn default() -> Self {
        Self::new()
    }
}

impl RunnerFsm {
    pub fn new() -> Self {
        Self {
            phase: RunnerPhase::PreEntry,
            joined_as_p2: false,
            preview_sent: false,
            last_submitted_key: None,
            pending_retry: None,
            entry_attempts: 0,
            select_attempts: 0,
            check_attempts: 0,
            redirect_streak: 0,
            pdinput_attempts: 0,
            stale_title_resets: 0,
            unknown_streak: 0,
            error_streak: 0,
        }
    }

    pub fn phase(&self) -> RunnerPhase {
        self.phase
    }

    pub fn is_entered(&self) -> bool {
        self.phase != RunnerPhase::PreEntry
    }

    pub fn is_in_match(&self) -> bool {
        self.phase == RunnerPhase::InMatch
    }

    pub fn joined_as_p2(&self) -> bool {
        self.joined_as_p2
    }

    pub fn mark_match_started(&mut self) {
        self.phase = RunnerPhase::InMatch;
    }

    /// True iff shutting down on `page` should withdraw from an empty/waiting room
    /// (`ACTION=TAIJOU`). Never withdraws once a match has started.
    pub fn should_withdraw_on_shutdown(&self, page: &PageState) -> bool {
        let confirmed_waiting = self.is_entered() || matches!(page, PageState::WaitingEntry);
        confirmed_waiting && !self.is_in_match()
    }

    fn reset_transient_streaks(&mut self) {
        self.error_streak = 0;
        self.unknown_streak = 0;
        self.redirect_streak = 0;
    }

    fn mark_entered(&mut self) -> bool {
        if self.phase == RunnerPhase::PreEntry {
            self.phase = RunnerPhase::WaitingOpponent;
            true
        } else {
            false
        }
    }

    pub fn on_finished(&mut self, reason: FinishedReason, decisions: u32) -> FinishedDecision {
        if !self.is_entered()
            && !self.is_in_match()
            && decisions == 0
            && reason == FinishedReason::MatchEndPage
            && self.stale_title_resets < MAX_STALE_TITLE_RESETS
        {
            self.stale_title_resets += 1;
            return FinishedDecision::ResetStaleTitle;
        }
        FinishedDecision::FinishMatch {
            emit_entry_failed: !self.is_entered(),
        }
    }

    pub fn on_redirect_other(&mut self) -> RedirectDecision {
        self.redirect_streak += 1;
        if self.redirect_streak > MAX_REDIRECT_STREAK {
            return RedirectDecision::AbortLoop {
                streak: self.redirect_streak,
                emit_entry_failed: !self.is_entered(),
            };
        }
        RedirectDecision::Follow {
            throttle: self.redirect_streak > 2,
            streak: self.redirect_streak,
        }
    }

    pub fn on_server_error(&mut self, message: &str) -> ServerErrorDecision {
        self.error_streak += 1;
        if !self.is_entered() && message.contains("入室") {
            return ServerErrorDecision::FailRoomOccupied;
        }
        if self.error_streak >= MAX_ERROR_STREAK {
            return ServerErrorDecision::AbortMaxErrors {
                streak: self.error_streak,
                emit_entry_failed: !self.is_entered(),
            };
        }
        ServerErrorDecision::RetryPoll {
            streak: self.error_streak,
        }
    }

    /// Called when an `Entry` page is decoded and `commit_action` produced an executable `HttpOp`.
    pub fn on_entry_page(&mut self, p1_waiting: bool) -> EntryDecision {
        self.error_streak = 0;
        self.unknown_streak = 0;
        if self.is_entered() {
            return EntryDecision::FinishAlreadyEntered;
        }
        self.entry_attempts += 1;
        if self.entry_attempts > MAX_ENTRY_ATTEMPTS {
            return EntryDecision::FailEntryRejected;
        }
        if p1_waiting {
            self.joined_as_p2 = true;
        }
        EntryDecision::SubmitEntry {
            joined_as_p2: self.joined_as_p2,
        }
    }

    /// Called when an `Entry` page is decoded and we are waiting for host (no entry POST sent).
    pub fn on_entry_wait(&mut self) {
        self.error_streak = 0;
        self.unknown_streak = 0;
    }

    pub fn on_redirect_pdinput(&mut self) -> PdinputDecision {
        self.redirect_streak = 0;
        self.pdinput_attempts += 1;
        if self.pdinput_attempts > MAX_PDINPUT_ATTEMPTS {
            return PdinputDecision::AbortMaxRetries {
                attempt: self.pdinput_attempts,
                emit_entry_failed: !self.is_entered(),
            };
        }
        PdinputDecision::Proceed {
            attempt: self.pdinput_attempts,
        }
    }

    pub fn on_waiting_entry(&mut self) -> bool {
        self.reset_transient_streaks();
        self.mark_entered()
    }

    pub fn on_preview_check(&mut self) -> CheckDecision {
        self.reset_transient_streaks();
        self.check_attempts += 1;
        if self.check_attempts > MAX_SELECT_RETRIES {
            return CheckDecision::AbortMaxRetries {
                attempt: self.check_attempts,
            };
        }
        let newly_entered = self.mark_entered();
        CheckDecision::Proceed {
            attempt: self.check_attempts,
            needs_poll_sleep: self.check_attempts > 1,
            newly_entered,
        }
    }

    pub fn on_preview_select(&mut self) -> SelectDecision {
        self.reset_transient_streaks();
        let newly_entered = self.mark_entered();
        self.phase = RunnerPhase::InMatch;
        if self.preview_sent {
            return SelectDecision::WaitAlreadySent { newly_entered };
        }
        self.select_attempts += 1;
        if self.select_attempts > MAX_SELECT_RETRIES {
            return SelectDecision::AbortMaxRetries {
                attempt: self.select_attempts,
            };
        }
        SelectDecision::SubmitConfirm {
            attempt: self.select_attempts,
            newly_entered,
        }
    }

    pub fn on_select_post_outcome(&mut self, outcome: SelectPostOutcome) {
        if outcome == SelectPostOutcome::Accepted {
            self.preview_sent = true;
        }
    }

    pub fn on_waiting_match(&mut self) -> bool {
        self.reset_transient_streaks();
        let newly_entered = self.mark_entered();
        self.phase = RunnerPhase::InMatch;
        newly_entered
    }

    pub fn on_battle_turn(&mut self, submit_key: &BattleSubmitKey) -> BattleTurnDecision {
        self.reset_transient_streaks();
        let newly_entered = self.mark_entered();
        self.phase = RunnerPhase::InMatch;

        if self.last_submitted_key.as_ref() == Some(submit_key) {
            return BattleTurnDecision::SkipAlreadySubmitted { newly_entered };
        }
        if let Some(mut pending) = self.pending_retry.take() {
            if pending.submit_key == *submit_key {
                if pending.attempts >= MAX_POST_RETRIES {
                    return BattleTurnDecision::AbortPostRetryExhausted { pending };
                }
                pending.attempts += 1;
                return BattleTurnDecision::RetryPending {
                    pending,
                    newly_entered,
                };
            }
        }
        BattleTurnDecision::DecideFresh { newly_entered }
    }

    pub fn on_battle_post_accepted(&mut self, submit_key: BattleSubmitKey) {
        self.last_submitted_key = Some(submit_key);
        self.pending_retry = None;
    }

    pub fn on_battle_post_rejected(&mut self, pending: PendingPost) {
        self.pending_retry = Some(pending);
    }

    pub fn on_unknown_page(&mut self) -> UnknownDecision {
        self.unknown_streak += 1;
        if self.unknown_streak >= MAX_UNKNOWN_STREAK {
            return UnknownDecision::AbortMaxUnknown {
                streak: self.unknown_streak,
                emit_entry_failed: !self.is_entered(),
            };
        }
        UnknownDecision::RetryPoll {
            streak: self.unknown_streak,
        }
    }
}
