# Bot Strength, Search & Belief Reference

Authoritative snapshot of `crates/bot` playing-strength mechanisms, certified benchmarks, measured-null dead ends, and open structural frontiers on `HEAD` (`policy-v5` / `castle-policy-v5`). Consult live code under [`crates/bot/src/`](../crates/bot/src/) rather than gitignored scratch archives (`findings/`, `tmp/`, `.git/sota/`).

---

## 1. Shipped Architecture (`policy-v5` / `castle-policy-v5`)

### 1.1 Budgets & Adaptive Stopping ([`data/live-search.json`](../data/live-search.json), [`data/search-profiles.json`](../data/search-profiles.json), [`adaptive_budget.rs`](../crates/bot/src/adaptive_budget.rs))
- **Live battle budget**: `AdaptiveBattleBudget` (`battle.adaptive = 243,000` cap, `13,500`-iteration checkpoints, `0.01` reward gap, UCB `c = 0.4`). Stops immediately on a public singleton or after two consecutive checkpoints agree on the same leader with every rival below the Bayesian root LP cutoff and trailing by `>= 0.01` on fresh `bayesian_equilibrium().action_values`, with the non-mix early-stop guard scoped to `EndgameRegime::Normal` (so settled `SafeWin` roots stop cleanly). See [adaptive budget saturation study](search-budget-saturation.md).
- **Live Team Preview budget**: Runs `SteppedCfPreview` directly on `CompactBattle` at `unknownPreview = 720,000` (no pre-baked preview table; optional server-side cache in [`tools/preview-cache.js`](../tools/preview-cache.js)).
- **Profile baseline**: `blind` (`c = 0.4`, `27,000` iterations) for `?evaluate`, `?fork`, and offline probes; `open` is retired except historical kifu/fork replay.

### 1.2 In-Battle Search, Neural Leaf & Endgame Solvers ([`smmcts.rs`](../crates/bot/src/smmcts.rs), [`accounting.rs`](../crates/bot/src/accounting.rs), [`compact_az.rs`](../crates/bot/src/compact_az.rs), [`relay.rs`](../crates/bot/src/relay.rs), [`linear.rs`](../crates/bot/src/linear.rs), [`bounds.rs`](../crates/bot/src/bounds.rs))
- **Production settlement (`LeafSettlementMode::CfValuePuct`)**:
  - **Root (`depth == 0`)**: Prior-free UCB1 (`c = 0.4`) with pure MC (`lam = 0.0`) backup.
  - **Interior (`depth >= 1`)**: Gen-1 universal species-free **`P_net`** PUCT (`28/32 -> 48 -> 32`, [`compact_az_weights.rs`](../crates/bot/src/compact_az_weights.rs)) gated by `compact_interior_noop_mask`.
  - **Value leaf (`n0 + n1 >= 4`)**: 0-rollout 0-ULP antisymmetric **192-dim Siamese `CF-V_net v3`** ([`compact_cf_weights.rs`](../crates/bot/src/compact_cf_weights.rs), [`tempo.rs`](../crates/bot/src/tempo.rs)), encoding 3×3 tempo/damage + bench/item/hazard/move-presence features (`Spikes`, `Rapid Spin`, `Endure`/`Reversal`, `Focus Band`, `Destiny Bond`, `Leech Seed`, `Phaze`, `cb.turn == 1`).
  - **Hybrid Endgame Guard (`n0 + n1 <= 3`)**: Switches leaves to 8-turn `CompactBattle` `BlindSpotLeaf` playout + Schur-Bellman / Toeplitz stage-game valuation (`compact_linear_diff`, `compact_rollout_linear_pick` in [`linear.rs`](../crates/bot/src/linear.rs), including weather-dependent `Moonlight`/`Morning Sun`/`Synthesis` heals).
- **Setup-Relay simultaneous-move Bellman subgame ([`relay.rs`](../crates/bot/src/relay.rs))**: Prices multi-turn `Substitute` + boost + `Baton Pass` chains (`n0 + n1 >= 4`, 0-ULP no-op on `1v1`) via `RelayCache` (`512 × 4`) and tree-initiated rollout continuation (`+1.4%`, `0.514 ± 0.009`, `z = +3.05` over `1,600` CRN games on `belief-pool-v3`).
- **Certified exact/interval solver ([`exact.rs`](../crates/bot/src/exact.rs), [`bounds.rs`](../crates/bot/src/bounds.rs), [`stall.rs`](../crates/bot/src/stall.rs))**: Integer-damage-quotiented lazy interval solver (`BoundSolver`) with pointwise matrix dominance pruning and `TwoSidedHeal` resource-DAG scheduling (`?solver` door).
- **Gym Leader's Castle (`castle-free`)**: Shares 100% of this single-spine search/evaluator stack with unlimited turns (`L_TURN = 0`); see [`docs/castle-bot-design.md`](castle-bot-design.md).

### 1.3 Live Team Preview (`SteppedCfPreview`, [`preview_search.rs`](../crates/bot/src/preview_search.rs))
- **Two-stage Control-Variate Trajectory-Calibrated Double-Oracle (`TrajCalibConfig`, `720k` total)**:
  1. **`TrajCalib` (`calib_frac = 0.65` = `468k` iters)**: Paired CRN stratified trajectories (`turn1_iters = 128`, `iters_per_turn = 128`, `rb_max_alive = 3`, `rb_eval_iters = 64`) fitting a `Present19` GLS Ridge control-variate residual (`lambda = 4/45/70`, `per_world_delta = false`) over Stage-1 `CF-V_net v3` Turn-1 scores.
  2. **Stage-2 Persistent Turn-1 PUCT (`35%` = `252k` iters)**: `Coarse + Double-Oracle + Polish` on `support_k = 12` (`union_raw_support = true`, `full_opp_readout = true`) with 16-draw Rubin Bayesian Bootstrap (`bootstrap_dust = 0.15`) and LCB-gated Mixed Nash readout.
- Bit-identically slice-invariant across the `TrajCalib -> Stage-2` boundary, zero hidden-info leakage, WASM32-safe, and natively consumes opt-in `BeliefPrior` & `PickPrior` (`e528f632`).

### 1.4 Public Root Masks & Bayesian Root LP ([`mask.rs`](../crates/bot/src/mask.rs), [`root_policy.rs`](../crates/bot/src/root_policy.rs), [`endgame_root.rs`](../crates/bot/src/endgame_root.rs))
- **Turn-order-independent public root pruning (`use_public_exclusions`)**: Masks only actions proven useless or self-forfeiting from public and own-certain facts (public Self-KO / Sleep-Clause forfeits, awake/frozen/Rest-wake-turn [`dde5bb91`] `Sleep Talk`/`Snore`, safe full-HP heals, weak/redundant `Substitute`/`Belly Drum`/self-boosts/`Spikes`, full-switch-in immunities), while preserving intentional wait turns (`destiny_bond`, `perishsong == 1`, residual/recovery waits, `encore`) via `wait_exempt`.
- **Bayesian root LP & `policy-v5` latch (`d6402318`, [`policy_readout_tests.rs`](../crates/bot/src/blind/policy_readout_tests.rs))**:
  - Forced switches use UCB1 visit allocation and mean tie-breaking; flat `(visits, mean)` ties break deterministically toward `Move` before `Switch`.
  - Exact column-generation Bayesian root LP runs over actions admitted by the one-way latch **`lp_admission_visits(max_v)` capped at `EQ_VISIT_CAP = 3375`** (`= 27,000 / 8`, eliminating the `1/8` UCB1 limit-cycle oscillation where refuted secondary moves repeatedly fell out of `actions`, jumped back to inflated `global_means`, and blocked early-stopping), with conservative cell shrinkage, `active_cols` unconditionally admitting reply columns observed `>= 16` times on every admitted row even when `col_n[j] < 96`, `override_value` LCB gating (`MIN_MIX_MARGIN = 0.02`), and `SafeWin` / `FastWin` / `ComebackLoss` + Spikes/status-aware `tactical_desperation_bonus`.

### 1.5 Imperfect-Information Reconstruction & Belief ([`belief.rs`](../crates/bot/src/belief.rs), [`observe.rs`](../crates/bot/src/observe.rs), [`hp_evidence.rs`](../crates/bot/src/hp_evidence.rs))
- **Player observation boundary**: All product paths reconstruct roots strictly through [`ObservedPosition`](../crates/bot/src/position.rs) / [`LocalPlayer`](../crates/bot/src/player.rs) with symmetric hidden timers ([`player_state.rs`](../crates/bot/src/player_state.rs)), `|teamsize|` pick-count tracking ([`import.rs`](../crates/bot/src/import.rs)), live Hidden Power narrowing, and deductive passive-item exclusions.
- **Pool trust & off-pool synthesis**: While `Belief::alive` is non-empty over [`data/belief-pool-v3/belief-pool.json`](../data/belief-pool-v3/belief-pool.json) (`527` entries), filtering and Turn-0 preview are exact. After contradiction, `Belief` activates near-pool soft shell repair, quantile-coupled `FallbackCandPool` synthesis, bundled zero-prior Gen 2 species coverage ([`belief_supplement_v1.json`](../crates/bot/src/belief_supplement_v1.json)), and EV/IV spread synthesis validated against revealed moves, items, and public HP buckets (independent party-sampling RNG stream).
- **Opt-in priors**: `BeliefPrior` ([`prior.rs`](../crates/bot/src/prior.rs)) and `PickPrior` ([`pick_prior.rs`](../crates/bot/src/pick_prior.rs)) are inert by default; see [`docs/community-belief-prior-design.md`](community-belief-prior-design.md).
- **World subsampling & canonical Quick Claw keys ([`blind.rs`](../crates/bot/src/blind.rs), [`smmcts.rs`](../crates/bot/src/smmcts.rs))**: `MAX_SUBSAMPLED_WORLDS = 24`. Dead-claw search-key quotienting (`quick_claw_observable_fast` + `BattleSearchCache::any_quick_claw`) omits `quick_claw_roll` when no surviving picked Pokémon holds `Quick Claw` and strips stale `QUICK_CLAW_ACTION_SPEED` (`65535`) on idle requests; idle roots share one root `Node`, `det_cache`, and `RootTypeStats` across sampled `quick_claw_roll` draws (`+22` Elo over `1,200` CRN games on `--claw-min 1`).

---

## 2. Certified Benchmarks & Theoretical Ceiling Audit

### 2.1 `policy-v4` (`CF-V_net v3` + `720k/128i` `SteppedCfPreview`, `fa124302` / `c6cf04a8`)
- **In-battle `CF-V_net v3` vs shipped `BlindSpotLeaf` (`adaptive 243k`, `576`g)**: `331W–245L` (`57.47%`, 95% CI `[53.82%, 61.28%]`, **`+52.3 Elo`**, `z = +4.05`); unseen `belief-pool-v3` `118W–74L` (`61.46%`, `+81.1 Elo`, `z = +3.81`, `+15.2 Elo` over `v2`).
- **`policy-v4` (`720k, 0.65, 128i/128t1`) vs `policy-v3` (`240k, 0.40, 32i/64t1`) at `adaptive 243k` (`1,392`g)**:
  - Pooled H2H (`432`g): `53.01% ± 2.15 pp` (`z = +1.40`; Pilot `m1–m3` `53.65%`, unseen `bp3` MW20 `52.50%`).
  - Official 15-arm exploitability (`960`g): mean attacker WR **`54.79% -> 48.54%` (`-6.25 ± 2.72 pp`, `z = -2.30`, `p = 0.021`)**, worst-case `87.50% -> 71.88%` (`-15.62 pp`), 6-context mean max-excess cut more than in half (`+14.06 pp -> +6.25 pp`).
  - Team Preview median latency (`720k` vs `240k`): native `2.32 s` vs `0.84 s`; Node WASM `5.83 s` vs `2.07 s`.

### 2.2 `policy-v5` (`EQ_VISIT_CAP = 3375` Latch & Hardening, `d6402318` / `0cd8b76a` / `b2b5da55`)
- **Identical-seed 24g trace shift (`policy-v4 -> policy-v5`)**: `avg_iters` **`166.4k -> 129.9k` (`-22.0%`)**, `full_243k` `61.3% -> 40.5%`, `early_54k` `31.3% -> 44.6%`, `pinned_1_8` **`25.1% -> 7.0%`** (`3.6×` cut), all 4 focal 2×2 mixed-Nash boards preserved.
- **Direct CRN duels vs exact `policy-v4` (`768`g `adaptive 243k`)**: `team-pool-v4` (`384`g) `49.74% ± 2.23%` (`-1.8 Elo`), unseen shell-disjoint `bp3` (`384`g) `49.22% ± 1.97%` (`-5.4 Elo`), combined `49.48% ± 1.49%` (`-3.6 Elo`, 95% CI `[-24.5, +17.2]`) with **`-18–22%` mean / `-25–33%` P50** move-time speedup.
- **High-precision non-degradation proof (`510/512` real `policy-v4` `adaptive 243k` games, `21,797` decisions, `1,781` disagreements `tv >= 0.01`, `28,496` paired CRN `27k` continuations)**:
  - Disagreement-only TV-weighted delta: **`+0.44 ± 0.40 pp`** (`z = +1.09`).
  - First-order full-game Elo impact: `team-pool-v4` (`256`g) `+5.00 Elo` (`[-3.36, +13.36]`), unseen `bp3` (`254`g) `+1.52 Elo` (`[-6.56, +9.61]`), combined **`+3.27 Elo` (95% CI `[-2.55, +9.08 Elo]`, `z = +1.10`)** — rules out `>= 3 Elo` loss at 95% CI while delivering `-18–22%` mean speedup.

### 2.3 `policy-v4` Theoretical Ceiling Audit (`918fcea5`, [`ceiling_audit.rs`](../crates/bot/examples/ceiling_audit.rs), `1,712` CRN games + `437` exact `BoundSolver` endgames)
- **Probe 1 — In-battle budget scaling vs `adaptive 243k` (`team-pool-v4`, shared `27k` preview)**: Flat across a `27×` range — `27k` (`256`g) `49.22%` (`-5.4 Elo`), `81k` (`256`g) `50.78%` (`+5.4 Elo`), `243k` fixed (`384`g) `48.44%` (`-10.9 Elo`), `729k` fixed (`252`g) `48.81%` (`-8.3 Elo`). Pure in-battle depth with fixed `CF-V_net v3 + P_net` is saturated by `27k–81k` and adaptive stopping incurs zero strength loss.
- **Probe 2A — Exact `BoundSolver` `<= 2v1` endgame regret (`437` states across `288` games)**: Tight certified subset (`val_width <= 0.05`, `N = 57`): policy regret **`[0.01 pp, 1.12 pp]`** (mid **`0.57 pp`**, identical to clairvoyant `Open-Picks`; `1v1` mid `0.38 pp`, `2v1` mid `0.65 pp`; `0/437` with `v4_loss_lo > 2 pp`). `<= 2v1` endgames sit at the mathematical Nash ceiling (`< 1 pp`).
- **Probe 3 — Hidden-information upper bounds (`243k` fixed, `256`g each)**:
  - **3A In-pool clairvoyant (`open-picks` vs `v4`)**: `49.61% ± 2.63%` (`-2.7 Elo`, `z = -0.15`) → in-pool information gap is statistically zero (`~0 Elo`).
  - **3B Off-pool cold-start (`open-sets` vs `v4-offpool`, opponent shell stripped from `belief-pool-v3`)**: `55.47% ± 2.79%` (**`+38.2 Elo`**, 95% CI `[0.0, +77.2]`, `z = +1.96`) → genuine `~+38 Elo` theoretical headroom on off-pool belief calibration.

---

## 3. Measured-Null & Rejected Directions (Do Not Repeat)

| Candidate / Lever | Measured Result | Why It Fails / Stays Off |
| :--- | :--- | :--- |
| **Heuristic rollout status/switch rules** (removed `rollout_status` / `rollout_switch`, `cb6d485d`) | `0.493 ± 0.023` (status, `1,600` CRN) / `0.466 ± 0.032` (switch, `800` CRN); combined `0.505 ± 0.019` (`2,400` CRN) | Tree lookahead + leaf eval recover setup value; heuristic rollout switches surrender tempo. |
| **Deterministic rollout overrides** (removed `BlindSpotBoth` mode) | `-10.0%` (`0.450` vs `0.550`, `160` paired games on `setup_gauntlet`) vs `BlindSpotLeaf` | Hard `if-then` overrides inside fixed 8-turn rollouts over-fire and distort expectations. |
| **`O(0.1)` static `eval.rs` tweaks & Spikes-zombie leaf reduction** (`exchange_scheme`, `spikes_no_arbitrage`, `phaze_boost_writedown`, `spikes_zombie`) | `spikes_zombie` `0.498 ± 0.017` (`2,400` CRN); `phaze_boost_writedown` `0.5000` (`480` CRN); `spikes_no_arbitrage` `0.4875` (`240` CRN @ `9k`) | Search + `linear.rs` + Bayesian root LP already reject `98.2%` (`160/163`) of voluntary switch-outs on `HP <= 1/8` Spikes roots; small leaf tweaks sit inside seed noise. |
| **Locked-pair finite-PP endurance Bellman & `< 3`-PP shadow pricing** | `0.498 ± 0.015` (`3,200` CRN on `team-pool-v2`), `0.507 ± 0.021` (`--heal-min 6`) | Gating on already-depleted PP (`< 3`) stays inert during early/midgame stall; real Gen 2 stall is an `n0 + n1 >= 4` multi-mon progress cycle. |
| **Blanket switch-loop penalties** | Breaks `0.71–0.89` Q-value zero-Spikes double-counter pivots | Prediction-bleed loops are already caught by deep search + Bayesian root LP. |
| **Raising `MAX_SUBSAMPLED_WORLDS > 24`** (`world_budget_probe`) | `K = 4..192` flip rates `<=` seed noise; `K = 64` vs `24` off-pool `0.5208 ± 0.0712` (`96`g) | `24` quantile-coupled worlds saturate root resolution under current `FallbackCandPool` diversity. |
| **Merging internal idle nodes across active `Quick Claw` rolls** (`unseen_claw_idle`) | `383W–417L` (`0.479 ± 0.031`, `800` CRN on `--claw-min 1`) | Pooling `0/1` turn-order flips into low-visit internal decoupled-UCB stats injects selection variance; share only idle roots and quotient dead/stale claw state. |
| **Reply reweighting / forced root reply probes, `depth4` cutoff, unconditional terminal backup (`uncond`)** (`1551a26b` / `95293242` / `2d29f0b3`) | Reweight+probes `60W–68L` (`46.88%`, `81k`) and `-0.15` to `-0.44 pp` on `48` sampled decisions (`243k/729k`); `depth4` `47.27%` (`9k`); `uncond` `54.30%` @ `9k` → `50.00%` @ `27k` | Forced reply probes hurt equal-budget allocation; `depth4` substitutes optimistic `rollout_switch=false` values; stacking `max`-shrinkage across terminal plies inflates backed values. *(Note: `2d29f0b3` separately identified a `> 32`-entry deep-backup overflow affecting depth `>= 17`.)* |
| **Retired architectures & micro-optimizations** | Residual NN/TPU (`tpu/`, `bot::value`), 30-tree ensemble, WASM `simd128` `WordHasher`, `BellmanCache` SIMD, dirty bitmasks | Dual-engine drift, per-iteration overhead, or failed the 5% [`web/tests/portable-perf.mjs`](../web/tests/portable-perf.mjs) gate. |
| **External preview grounding (`Turn1-V_net` & Stage-3 `CF-P_net` rollouts on `SteppedCfPreview`)** | `4,632` live `243k` CRN games: `P2A` (`Turn1-V_net v3` + Stage-2 blend) `-2.83 ± 1.96 pp`; pooled `CF-P_net` (`P1+P2B+P2c`, `3,400` disclosed games) `+0.25 ± 0.80 pp` (`z = +0.31`) | Static 0-ply `Turn1-V_net` added unseen-shell pruning errors, while re-evaluating only surviving Stage-3 `<= 4×4` subgames missed `0%`-mass comps already pruned in Stage 1/2 (`TrajCalib` solved this instead). |
| **`TrajCalib` `Present23` / `TypeWall` / `DmgWall` basis expansion & residual Turn-1 NN** | 30 variants LOOCV over `5,438` `96k` games: all degraded/tied `Base19` unseen MW RMSE (`0.38231`); existing `kind=11` shards (`m=8`) sat at binomial noise floor (`0.1974` vs `0.1984`) | `CF-V_net v3` already encodes 3×3 damage & walling; `dmg_frac < 0.20` false-positives on Reversal/status mons; deeper `128i/128t1` `TrajCalib` fixed target attenuation directly. |
| **Complex `SteppedCfPreview` levers (`CF-P_net` in `TrajCalib`, `v^2` readout, `k=16/do=2`, sample-split EB, `per_world_delta=true`)** | `12,688` `9k` CRN games (8-arm ablation) + `384`g `W=2`: `CF-P_net` `-2.0` to `-3.0 pp`; `v^2` `-1.67 pp`; `k=16` `+1.23` to `+2.08 pp` exploit; `per_world_delta` `-4.69 ± 4.13 pp` | Policy mismatch with in-battle Gen-1 `P_net`, Stage-2 cell visit dilution (`144 -> 256` cells), and variance amplification; plain `720k, 0.65, 128i/128t1` dominated every lever. |
| **Gen-2 `P_net v2` Expert Iteration on `CF-V_net v3` (`+20 ctx / +12 act`)** (`fbcc5e23`) | Gate 0 offline `-0.0310` nats / `+3.59 pp` Top-1 on shell-disjoint `dev-val`, but Gate 1 live (`9,080` CRN games): `9k` `50.08%`, `27k` `49.87%`, `adaptive 243k` `50.40% ± 1.76 pp` (`+2.8 Elo`, `1.031×` ms), end-to-end preview+battle `42.97%` | Root (`depth == 0`) is prior-free UCB1 and interior Gen-1 `P_net` (`47.9%` Top-1 / `73.4%` Top-2) already saturates `CF-V_net v3` guidance; echoing `CF-V_net`'s own preferences in `TrajCalib` degrades preview calibration. Keep Gen-1 `P_net`. |
| **`v1-B`: unblocked `KAPPA_SEARCH = 16` `search_q` on `< max_v / 8` actions** | Aborted at `48`g (`0–7` decisive pairs, `35.4%`, **`-105 Elo`**, `z = -3.14`), still `35.1%` pinned at `1/8` | Under-searched moves have severe shallow-subtree bias (`+9.7 pp` swing from `271 -> 9,511` visits); applying `min_j` at low visits starves good moves in the cradle. Early optimistic `global_means` is essential. |
| **`verify_mixed_override` (`A`) on top of `policy-v5`** (`211bb323`) | Trigger-conditioned maximal-coupling CRN counterfactual (`1,024` `policy-v5` `adaptive 243k` games, `47,304` decisions, `278` shifted triggers `tv >= 0.01`, `6,672` paired rollouts): **`+0.19 Elo` (95% CI `[-0.25, +0.63 Elo]`, `z = +0.86`)** | Rare trigger (`0.59%` of turns, `2.26%` of one move/player-game); phantom-mix catches were partly offset by nudging genuine 2×2 mixes across `MIN_MIX_MARGIN` into pure moves. |
| **Single-slot "okimono" wide-species mutations on `team-pool-v4`** ([`policy-v5-okimono-wide-screen.md`](reports/policy-v5-okimono-wide-screen.md)) | `11,224` live battles + `53,200` `720k` previews across 4 stages (9-arm knockout → `639` 113-species×L50/L55 wide screen → `22` Stage-1 / `4` Stage-2 `cf_party_ab` → `1,568`g frozen LIVE cert): **`0` promotions**; sole finalist `aya-m-hera50` collapsed to **`+0.82 ± 2.47 pp` (`z = +0.33`, `736g/arm`)** and **`-2.08 ± 4.09 pp`** on `P_strong10` (`InΔ = -12.9 pp`) | Observational hitchhiker lists were dominated by Link-2 specialists and Link-3 bench-deterrence false positives (`pb-6 s2 Machamp55` exact `1:1` `Δ_fight +8.40` / `Δ_adapt -9.38 pp`), and surviving single-slot swaps hit Link-4 over-pick cannibalization. `team-pool-v4` is locally saturated against single-slot swaps; future party gains require multi-slot/new-shell designs. |

---

## 4. Open Structural Frontiers

1. **Off-pool cold-start belief calibration (`~+38 Elo` measured upper bound)**:
   - Probe 3B established a real `+38.2 Elo` (`95% CI [0.0, +77.2]`) ceiling against `open-sets` when the opponent shell is absent from `belief-pool-v3`. Always evaluate against `OpenAgent` oracle controls and held-out human rosters via [`belief_probe.rs`](../crates/bot/examples/belief_probe.rs) — never rely on `BlindAgent`-vs-`BlindAgent` self-play alone (`offpool_fallback_gauntlet`), raw spectator reveal counts, or hard Gen 2 damage-roll / speed-tie exclusions.
2. **Unmeasured Wave-2 ceiling bounds (`3v3`/`3v2` evaluator bias & unilateral exploitability)**:
   - Wave 2 probes in [`ceiling_audit.rs`](../crates/bot/examples/ceiling_audit.rs) remain open to quantify (a) `3v3`/`3v2` `CF-V_net v3` evaluator bias against an independent `8r BlindSpotLeaf 243k` reference (Probe 2B) and (b) in-battle unilateral exploitability via `Shadow-BR` (Probe 4A) and clairvoyant `Live-Policy BR` (Probe 4B).
3. **Long-horizon `n0 + n1 >= 4` multi-mon stall & recovery-PP cycles**:
   - [`eval::compact_side_score`](../crates/bot/src/eval.rs) pools all 12 move slots into `w.pp * (sum_pp / sum_max_pp)`, `linear.rs` assumes infinite PP (`GAMMA = 0.985`) on `n0 + n1 <= 3`, and `CF-V_net v3` evaluates `n0 + n1 >= 4` leaves at 0-rollout depth. Any endurance lever must gate on stagnation (low mutual break hazard) over `n0 + n1 >= 4` multi-mon cycles rather than already-depleted `1v1` PP.
   - Separately, any future `kind=11` Turn-1 lead-swap NN training must first measure true signal RMS with replicated CRN blocks (`m >> 8`) before training.

---

## 5. Screening, Profiling & Epoch Discipline

- **Strength screening order**:
  1. Inspect concrete boards and single-seed flip noise (`node tools/diagnose-position.js`, `cargo run --release -p nc2000-bot --example setup_gauntlet`, `combo_gauntlet`, `belief_probe`, `ceiling_audit`).
  2. For low-trigger-rate policy changes (`p_trig << 1`, where full-game duels suffer `1/p_trig^2` variance blowup), use **Trigger-Conditioned Maximal-Coupling CRN Counterfactuals**: filter strictly on pre-outcome policy shift `tv = 0.5 * L1(pol_after, pol_before) >= tv_min` (zero outcome peeking), evaluate only `supp(p_+) ∪ supp(p_-)` with paired CRN continuations against the exact simultaneous opponent policy, and report both `delta_cond` and first-order full-game impact `sum(tv * delta_cond) / (2N)` with game-cluster-robust SEs and a deterministic bound on skipped `tv < tv_min` turns.
  3. Run paired CRN duels (`arena --crn-seeds` or `ceiling_audit duel` on `barn`) across both `team-pool-v4` and strictly shell-disjoint unseen `belief-pool-v3`.
- **Performance profiling (always measure current `HEAD`)**:
  - Native throughput: `cargo run --release -p nc2000-bot --example perf_probe`
  - Multi-turn live hotspot flamegraph: `cargo run --release -p nc2000-bot --example profile_blind -- <RECORDED_GAMES> tmp/blind.svg`
  - Portable WASM/browser gate: `node web/tests/portable-perf.mjs`
- **Epoch discipline**: Follow [`AGENTS.md`](../AGENTS.md) §2 (`replay::ENGINE_EPOCH`, `compiled_preview::POLICY_EPOCH` / `CASTLE_POLICY_EPOCH`).
