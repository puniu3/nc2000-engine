# Castle wire conformance tests

Run `cargo test -p castle-wire` for the offline suite. It exercises the public Rust API and Cargo-built CLI using all 15 HTML captures and all 11 probe manifests. The 239 recorded form submissions include forced switches and Baton Pass. The probe checks also cover the 47 available PDAT responses.

When `data/pbs-castle-logs/logs/` contains HTML logs, the same command checks the strict CLI summary and replays each completed turn from a growing HTML prefix with a live navigation footer and fixed HP evidence. The differential test uses Python 3 and the repository's Gate B oracle to compare the final state of every unique trajectory, including unknown HP values and individual roster slots. A missing archive skips those three checks.

## Resolved adversarial regressions

All 17 adversarial boundary regressions below have been fixed and run unconditionally as part of `cargo test -p castle-wire`:

| Spec | Observed behavior | Reproduction |
| --- | --- | --- |
| §5.1 | A form with an explicit `ACTION=CANCEL`, `NOW`, and a move select becomes a recovered battle turn. Recovery requires an absent action. | [Page tests](boundaries.rs) |
| §§4–6 | A battle form takes `NOW` from a different form. A separate case shows it can submit a switch advertised exclusively by another form. | [Page tests](boundaries.rs) |
| §6.2 | A SELECT form confirming only the lead accepts a submission that adds a bench member. | [Commit tests](boundaries.rs) |
| §6.2 | `Poll` accepts both `Unknown` and `ServerError`. `ResetStaleTitle` accepts the redirect-to-PS.html finish reason. | [Commit tests](boundaries.rs) |
| §5.5 | Without a banner, `WITHDRAW!` produces a draw and `JOAN WIN!` produces a win for trainer `AN`. | [Outcome tests](boundaries.rs) |
| §5.1 | A black banner reading `DRAW! (turn limit)` leaves the page unclassified. | [Outcome tests](boundaries.rs) |
| §5.1 | An occupied entry page advertising trainer `A&nbsp;B` returns the host name `B`. | [Entry test](boundaries.rs) |
| §4 | An option label includes the text after a newline or a `<br>`, changing its submission signature. | [Option test](boundaries.rs) |
| §5.4 | A signed PDAT HP reading of `－１／２９２` drops the Pokémon's entire row. The specified row has −1 HP and fainted status. | [PDAT test](boundaries.rs) |
| §7.2 T14 | An explicit Fly declaration followed by the charge message emits a move line missing `[still]`. | [LLOG tests](llog.rs) |
| §7.2 T9 | A second result banner after the first is discarded, but `post_win_truncated` stays false. | [LLOG tests](llog.rs) |
| §§5.1, 8.1 | On a 301 or 302 without a Location header, the CLI discards the supplied HTML. `decode-page` reports unknown and `commit` rejects a valid turn. | [CLI tests](cli.rs) |
| §8.1 | With one unknown event, plain `verify-corpus` reports `ok=true` and exits successfully. The strict invocation reports the failure. | [CLI tests](cli.rs) |
