# Single-Slot Relative Hitchhiker ("Okimono") Validation & Wide-Species Mutation Campaign (`team-pool-v4`, 2026-11-30)

- **Date**: 2026-11-30
- **Policy Stack**: `policy-v5` (`CF-V_net v3` 192-dim adaptive PUCT `243k` with `EQ_VISIT_CAP = 3375` latch + `SteppedCfPreview 720k` [`65%` `128i/128t1` `Present19` `TrajCalib` + `35%` persistent Turn-1 Double-Oracle], `c = 0.4`, strict live preview)
- **Target Pool**: Shipped 10-shell (`15`-team) equal-weight Strong Generalist Pool [`data/team-pool-v4/team-pool.json`](../../data/team-pool-v4/team-pool.json) (`P_strong10`), cross-checked against certified 7-shell Nash `p_clean7` and full 32-shell [`data/team-pool-v4/environment-pool-32.json`](../../data/team-pool-v4/environment-pool-32.json)
- **Total Campaign Compute**: **`11,224` full-budget live battles** (`4,242` Stage-0 knockout + `2,696` Stage-1 `cf_party_ab` + `2,718` Stage-2 3-stratum `cf_party_ab` + `1,568` Stage-3 frozen `NASH_PREVIEW_CACHE=0` LIVE certification) + **`53,200` `720k` live previews** (`25,680` Stage-1 wide screen + `27,520` across Stages 0/1/2), dispatched on `barn` (`mini1` + `mini2` + Colab `CPU-HM`/`V5E1`)
- **Verdict**: **Measured Null — `0` Promotions into `data/team-pool-v4/`** (the sole Stage-2 survivor, `aya-m-hera50`, collapsed to `+0.82 ± 2.47 pp`, `z = +0.33` across `736g/arm` in strict frozen certification, failing `G1_strong10` at `-2.08 ± 4.09 pp` and showing Link-4 over-pick cannibalization at `InΔ = -12.9 pp`)
- **Raw Audit Trail (gitignored)**: `target/nash-work/{okimono-val-v5,okimono-wide-v5,okimono-stage1-v5,okimono-stage2-v5,aya-hera50-cert-v5}/`

---

## 1. Executive Summary

Following `policy-v5` search/evaluator saturation ([`BOT-STRENGTH-HANDOFF.md`](../BOT-STRENGTH-HANDOFF.md)), we tested whether meaningful playing-strength headroom remained in **single-slot party evolution** on `team-pool-v4` by targeting observational low-pick / negative-stratified-win-rate "relative hitchhiker" (*okimono*) slots with an exhaustive competitive species sweep (all 113 `belief-pool-v3` species × `{L50, L55}`).

Four key empirical conclusions emerged:

1. **Observational "hitchhiker" signals suffer severe false positives without counterfactual knockout**:
   - Re-auditing `64,400` historical `policy-v4` LIVE games with non-CRN cluster-robust `z_cl` and per-opponent pick decomposition exposed multi-arm CRN seed duplication (`23×–26×` in `s3d`/`s6c`) and hidden local specialists (`pb87-c5 s3 Miltank50` at `65–68%` pick vs `pb-131`; `pb-6 s4 Umbreon50` at `63.3%` pick and `+56.9 pp` InWR vs `ayagen`).
   - Direct inert-dummy knockout (`Magikarp [Splash]`, `0.0%` pick on `360/360` audited previews) proved **Link-3 bench deterrence** in live play: knocking out `pb-6 s2 Machamp55` gained `+8.40 ± 7.61 pp` in self-play fighting (`Δ_fight`) that was **cancelled 1:1 by opponent team-preview adaptation (`Δ_adapt = -9.38 ± 4.93 pp`, `tv_opp = 0.72`, net `ΔU = -0.98 ± 5.84 pp`)**. Only **3 of 7** candidate slots (`sample-12 s4 Umbreon50`, `ayagen-m-zap50 s6 Alakazam55`, `pb-6 s4 Umbreon50`) passed knockout as genuine low-decoy targets (`ΔU_KO ≈ 0`).
2. **Wide competitive screening (`639` candidates) is fast and structurally informative, but Winner's Curse dominates single-slot margins**:
   - Screening all `113` `belief-pool-v3` species at both L50 and L55 across the 3 validated slots (`639` legal normalized candidates, `25,680` `720k` previews) pruned `382` dead `< 10%` picks and `13` OOD `> 42%` minor traps immediately, revealing strong level-structure preferences (`ayagen s6` strongly favors L55 [`70` active L55 vs `25` L50]; `sample-12 s4` and `pb-6 s4` favor L50 [`57–59` L50 vs `21–25` L55]).
   - Advancing `22` finalists to Stage-1 `cf_party_ab` (`2,696` core battles, `--skip-term3`) surfaced `4` positive leaders (`+6.25` to `+17.50 pp`). Under independent-seed Stage-2 3-stratum certification (`2,718` battles across `P_strong10` + 10 disjoint holdouts), **`3 / 4` collapsed immediately** (`-0.70`, `-1.70`, `-4.04 pp`), leaving only `aya_heracross50` (`+12.93 ± 5.54 pp` on Panel A, `-3.52 ± 6.12 pp` on Panel B, `+4.71 ± 4.13 pp` 20-shell EqW).
3. **Final frozen zero-leakage LIVE certification (`1,568` games) rigorously rejected `aya-m-hera50`**:
   - Across `368` independent CRN pairs (`736g/arm`) on `P_strong10` (`240g`) + `p_clean7` (`240g`) + `environment-pool-32` (`256g`), `aya-m-hera50` scored **`+0.82 ± 2.47 pp` (`z = +0.33`)**, **`-2.08 ± 4.09 pp`** on `P_strong10` (`-4.63 ± 4.31 pp` non-self 9 shells), **`+0.47 ± 4.24 pp`** on `p_clean7`, **`+3.91 ± 4.49 pp`** on `env32`, and **`45.83% ± 5.54%`** (`96g` standalone) / **`47.66% ± 4.65%`** (`128g` pooled) direct H2H vs `ayagen-m-zap50`.
   - Zero-Hitchhiker decomposition revealed **Link-4 over-pick cannibalization**: `s6 Heracross50` was picked `26.1%` (leading `11.5%`), yet lost **`InΔ = -12.9 pp`** on `P_strong10` (`-15.0 pp` non-self) and **`-7.5 pp`** on `p_clean7` (`InWR 46.9%` vs `OutWR 52.2%` overall), displacing `Suicune50` (`39.3% → 21.5%`) in Tier-1 matchups while `ayagen-m-zap50` itself already posted `55.56%` non-self vs `P_strong10` and `51.43%` vs `p_clean7`.
4. **Conclusion**: Like `policy-v2` before it ([`cf-party-ab-v4-exploration.md`](./cf-party-ab-v4-exploration.md)), **`team-pool-v4`'s 10 shipped shells are locally saturated against single-slot relative-hitchhiker replacement under `policy-v5`**.

---

## 2. Four-Link Causal Audit & Stage-0 Inert-Dummy Knockout (`4,242` Battles)

For replacing slot $s$ with $s'$ to yield a genuine net improvement ($U(T[s \to s']) > U(T)$), four causal links must all hold:
1. **Link 1 (Statistical reality)**: Non-CRN cluster-robust signal (`z_cl`), not seed-duplication or multiple-testing noise.
2. **Link 2 (No local specialist role)**: Not a low-average-pick counter that carries specific critical matchups.
3. **Link 3 (Low bench deterrence / `Term 3`)**: Removing $s$ does not surrender opponent preview-distortion value (`Δ_adapt` / `Term 3`).
4. **Link 4 (Non-cannibalizing net gain)**: The bot does not over-pick $s'$ at the expense of the core 5 (`InΔ > 0` and net `ΔU > 0`).

To test Links 2–3 directly before mutating any slot, we ran a **9-arm inert-dummy knockout** (`s → Magikarp L50/L55 [Splash]`, no item, WASM-legal, `0.00%` pick verified across `360/360` `K=4` `preview-dist` audits) via `cf_party_ab` (`--alloc neyman --preview-reps 2 --decompose-adapt`, `K = 8` clusters × `10` `P_strong10` opponents, `180/180` chunks, `2,642` core + `1,600` adapt = `4,242` battles, `5,760` previews):

| Arm | Target Shell & Knocked-Out Slot | `ΔU_KO ± SE` (`z`) | `Δ_fight ± SE` | `Δ_adapt ± SE` | `Term 3 ± SE` | `tv_opp` | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `ctrl_pillar_pb6_s5` | *Control (pillar)*: `pb-6 s5 Cloyster50` | **`-9.38 ± 5.07 pp`** (`-1.85`) | `-8.75 ± 5.91` | `-0.62 ± 4.51` | `+0.00 ± 2.02` | `0.70` | Pillar control verified |
| `ctrl_spec_pb87_s3` | *Control (specialist)*: `pb87-c5 s3 Miltank50` | `+0.82 ± 5.54 pp` (`+0.15`) | `+5.82 ± 6.82` | `-5.00 ± 3.85` | `-2.93 ± 2.53` | `0.51` | Reject (Link 2: `68%` vs `pb-131` + Link 3 decoy) |
| `ko_pb6_s2` | `pb-6 s2 Machamp55` | `-0.98 ± 5.84 pp` (`-0.17`) | `+8.40 ± 7.61` | **`-9.38 ± 4.93`** | `-0.98 ± 1.69` | **`0.72`** | **Reject (textbook Link 3 1:1 cancellation)** |
| `ko_pb87_s6` | `pb87-c5 s6 Marowak50` | `-4.92 ± 6.01 pp` (`-0.82`) | `-3.05 ± 6.96` | `-1.88 ± 4.13` | `+1.95 ± 2.76` | `0.67` | Reject (active breaker vs `pb63`/`rraikou`) |
| `ko_apex_c3r_s4` | `apex-c3r s4 Heracross50` | **`-11.25 ± 4.49 pp`** (`-2.51`) | `-24.38 ± 6.50` | `+13.12 ± 3.83` | `+0.00 ± 1.95` | `0.51` | Reject (core contributor on `c3r`) |
| `ko_apex_c5_s4` | `apex-c5 s4 Heracross50` | `+3.20 ± 5.16 pp` (`+0.62`) | `+1.95 ± 5.78` | `+1.25 ± 3.85` | `+1.95 ± 2.81` | `0.47` | Reject (shared shell with `c3r`, combined `-4.02 pp`) |
| **`ko_s12_s4`** | **`sample-12 s4 Umbreon50`** | **`-0.55 ± 5.34 pp`** (`-0.10`) | `+0.70 ± 6.21` | `-1.25 ± 3.66` | `+1.95 ± 1.88` | **`0.47`** | **Validated low-decoy target** |
| **`ko_ayagen_s6`** | **`ayagen-m-zap50 s6 Alakazam55`** | **`+0.23 ± 5.57 pp`** (`+0.04`) | `+2.11 ± 6.64` | `-1.88 ± 3.20` | `-1.95 ± 1.88` | **`0.48`** | **Validated low-decoy target** |
| **`ko_pb6_s4`** | **`pb-6 s4 Umbreon50`** | **`+1.95 ± 5.16 pp`** (`+0.38`) | `-1.48 ± 6.90` | `+3.44 ± 4.00` | `+1.95 ± 2.71` | `0.56` | **Validated target** *(note: `-34.8 pp` vs `ayagen`)* |

---

## 3. Stage-1 Wide Competitive Screen (`639` Candidates) & `cf_party_ab` (`2,696` Battles)

### 3.1 Exhaustive 113-Species × `{L50, L55}` Preview Screen (`25,680` `720k` Previews)
Using unit-weighted donor movesets from `team-pool-v4`, `environment-pool-32`, and `belief-pool-v3` (normalized via `training-v3` and validated through WASM `Validator` + JP NC2000 legality; only `6` illegal L50 Tyranitar/Dragonite entries excluded), we ran `K = 2` exact `720k` `SteppedCfPreview` across `P_strong10` (`65/65` chunks, `12,840` unique keys):

| Target Slot | Legal Candidates | Dead (`< 10%` pick) | OOD Minor Traps (`> 42%`) | Active (`>= 10%`) L50 | Active (`>= 10%`) L55 |
|---|---:|---:|---:|---:|---:|
| `sample-12 s4` | `213` | `135` | `2` | `57` | `21` |
| `ayagen-m-zap50 s6` | `213` | `118` | `9` | `25` | `70` |
| `pb-6 s4` | `213` | `129` | `2` | `59` | `25` |
| **Total** | **`639`** | **`382`** | **`13`** | **`141`** | **`116`** |

### 3.2 Stage-1 `cf_party_ab` Finalist Screen (`22` Candidates, `2,696` Core Battles)
Twenty-two diverse sweet-spot finalists (`8` `sample-12`, `7` `ayagen`, `7` `pb-6`) were screened on `P_strong10` (`K = 4`, `--alloc neyman --preview-reps 2 --skip-term3`, `220/220` chunks, `2,696` core battles, `14,080` previews). Top 6 results:

| Candidate | Parent (`Slot`) | Mutation | Stage-1 `ΔU ± SE` (`z`) | Opp W/L | Core Battles | Stage 2? |
|---|---|---|---:|---:|---:|:---:|
| **`aya_heracross50`** | `ayagen-m-zap50` (`s6`) | `Heracross L50 @ Focus Band [Megahorn/Endure/Curse/Reversal]` | **`+17.50 ± 5.68 pp`** (`+3.08`) | `8/1` | `142` | **Yes** |
| **`aya_moltres55`** | `ayagen-m-zap50` (`s6`) | `Moltres L55 @ Charcoal [Fire Blast/HP Grass/Sunny Day/Rest]` | **`+13.75 ± 6.33 pp`** (`+2.17`) | `9/0` | `132` | **Yes** |
| **`pb6_eggy50`** | `pb-6` (`s4`) | `Exeggutor L50 @ Mint Berry [Psychic/Leech Seed/Sleep Powder/Exp]` | `+10.00 ± 7.97 pp` (`+1.25`) | `5/2` | `134` | **Yes** |
| **`s12_machamp50`** | `sample-12` (`s4`) | `Machamp L50 @ Scope Lens [Cross Chop/Rock Slide/Sleep Talk/Rest]` | `+6.25 ± 6.57 pp` (`+0.95`) | `5/2` | `124` | **Yes** |
| `aya_steelix55` | `ayagen-m-zap50` (`s6`) | `Steelix L55` | `+4.69 ± 7.97 pp` (`+0.59`) | `5/4` | `122` | No |
| `s12_suicune50` | `sample-12` (`s4`) | `Suicune L50` | `+3.75 ± 7.11 pp` (`+0.53`) | `4/4` | `122` | No |

*(Remaining 16 finalists spanned `+3.44 pp` down to `-10.94 pp`.)*

---

## 4. Stage-2 Independent 3-Stratum Certification (`2,718` Battles)

All 4 finalists were re-tested on fresh independent seeds (`2026120200+`) with full 3-stratum unbiased estimation (**Term 3 included** + `--decompose-adapt`, `--preview-reps 2`, `120/120` chunks, `1,740` core + `978` adapt = `2,718` battles, `7,680` previews) across **Panel A** (`P_strong10`, `K = 8`) and **Panel B** (10 disjoint holdout shells from `environment-pool-32`, `K = 4`):

| Candidate | Panel A (`P_strong10`, `K=8`) | Panel A `t1` / `t3` / `Δ_fg` / `Δ_ad` | Panel B (10 Holdouts, `K=4`) | 20-Shell EqW `ΔU ± SE` (`z`) | Stage 3? |
|---|---:|---|---:|---:|:---:|
| **`aya_heracross50`** | **`+12.93 ± 5.54 pp`** (`+2.33`, `7/2`) | `+10.00` / `+2.93` / `+18.55` / `-5.62` | `-3.52 ± 6.12 pp` (`-0.57`, `5/4`) | `+4.71 ± 4.13 pp` (`+1.14`) | **Yes** |
| `aya_moltres55` | `-0.16 ± 4.18 pp` (`-0.04`, `4/5`) | `+0.62` / `+0.00` / `-5.16` / `+5.00` | `-1.25 ± 6.25 pp` (`-0.20`, `3/5`) | `-0.70 ± 3.76 pp` (`-0.19`) | Reject |
| `pb6_eggy50` | `-4.02 ± 4.71 pp` (`-0.85`, `4/4`) | `-5.00` / `+0.98` / `+0.35` / `-4.38` | `-4.06 ± 8.08 pp` (`-0.50`, `3/6`, `t3=-7.81`) | `-4.04 ± 4.68 pp` (`-0.86`) | Reject |
| `s12_machamp50` | `-4.10 ± 4.08 pp` (`-1.01`, `4/4`) | `-3.12` / `-0.98` / `-4.73` / `+0.62` | `+0.70 ± 9.28 pp` (`+0.08`, `5/5`) | `-1.70 ± 5.07 pp` (`-0.34`) | Reject |

---

## 5. Stage-3 Final Frozen Zero-Leakage LIVE Certification (`1,568` Games)

Before any promotion into `data/team-pool-v4/`, `aya-m-hera50` (`ayagen-m-zap50` `s6 Alakazam55 → Heracross50 @ Focus Band [Megahorn/Endure/Curse/Reversal]`, verified clean under WASM `gen2stadium2` + `castle` + `training-v3` with `0` changes) was evaluated against `ayagen-m-zap50` under strict zero-leakage **`NASH_PREVIEW_CACHE=0` LIVE `policy-v5`** (`98/98` chunks, fresh SHA-256 seed domain `"nc2000-policy-v5-aya-hera50-frozen-cert-20261130"`, matched CRN mirrored seat pairs, exact disclosed `I1` mixtures):

- **Integrity Audit**: `98/98` `policy-v5` manifests, `1,568/1,568` games, **`3,136/3,136` `preview.source == "live"`**, `0` belief errors, `0` caps, `0` ties, `0` CRN seed mismatches, `0` `rowSeat` mismatches, mean length `27.27` turns.
- **Pre-Registered Promotion Gates (all required)**:
  - `G1_strong10`: `P_strong10` (`240g/arm`) `Δ > 0`, `z >= 1.65`, `InΔ > 0` → **FAIL**
  - `G2_pclean7`: `p_clean7` (`240g/arm`) `Δ >= 0` → PASS
  - `G3a_env32`: `environment-pool-32` (`256g/arm`) `Δ >= -2.0 pp` → PASS
  - `G3b_combined`: Combined `B1+B2+B3` (`736g/arm`) `Δ > +3.0 pp`, `z >= 1.96` → **FAIL**

### 5.1 Headline Results (`aya-m-hera50` vs `ayagen-m-zap50`)

| Block | Games/Arm | `aya-m-hera50` | `ayagen-m-zap50` | CRN `Δ ± SE` (`z`) | Shell W-L-T | `s6 Hera50` Pick / `InWR` / `InΔ` / `OutΔ` |
|---|---:|---:|---:|---:|---:|---:|
| **B1: `P_strong10` (all 10)** | `240g` | `52.08%` | `54.17%` | **`-2.08 ± 4.09 pp`** (`-0.51`) | `4-6-0` | `25.8%` / `53.2%` / **`-12.9 pp`** / `+1.7 pp` |
| ↳ B1 non-self (9 rivals) | `216g` | `50.93%` | `55.56%` | **`-4.63 ± 4.31 pp`** (`-1.07`) | `3-6-0` | `27.8%` / `51.7%` / **`-15.0 pp`** / `-0.6 pp` |
| **B2: `p_clean7` (STRAT120)** | `240g` | `51.90%` | `51.43%` | **`+0.47 ± 4.24 pp`** (`+0.11`) | `3-4-0` | `16.7%` / `42.5%` / **`-7.5 pp`** / `+2.0 pp` |
| **B3: `environment-pool-32`** | `256g` | `48.83%` | `44.92%` | **`+3.91 ± 4.49 pp`** (`+0.87`) | `15-12-5` | `35.2%` / `44.4%` / `+4.4 pp` / `+3.6 pp` |
| ↳ B3 Cut-22 (outside `strong10`) | `176g` | `50.57%` | `47.16%` | `+3.41 ± 5.62 pp` (`+0.61`) | `10-8-4` | `38.1%` / `43.3%` / `+1.5 pp` / `+4.6 pp` |
| **Combined B1+B2+B3 (`368` pairs)** | **`736g`** | **`50.82%`** | **`50.00%`** | **`+0.82 ± 2.47 pp`** (`+0.33`) | — | `26.1%` / `46.9%` (`192`) / **`-3.65 pp`** / `+2.39 pp` |
| **B4: Direct H2H (standalone / pooled)** | `96g` / `128g` | `45.83%` / `47.66%` | `54.17%` / `52.34%` | `z = -0.75` / `-0.50` | — | — |

*(CRN 368-pair difference histogram: `-1.0: 18`, `-0.5: 89`, `0.0: 149`, `+0.5: 93`, `+1.0: 19` — symmetric null around `0`.)*

### 5.2 Mechanism of Rejection (Winner's Curse + Link-4 Cannibalization)
- **Consistency with Stage-2 20-shell estimate**: Stage 2's 20-shell EqW estimate (`+4.71 ± 4.13 pp`) and Stage 3's 736g combined estimate (`+0.82 ± 2.47 pp`) differ by `3.89 ± 4.81 pp` (`z = 0.81`). Stage 2 Panel A's `+12.93 pp` was a classic max-order-statistic spike across `4` finalists × `2` panels.
- **Link-4 over-pick cannibalization**: Converting `ayagen` from a 2-L55 shell (`Gar55 + Zam55`) to a 1-L55 shell (`Gar55` only) shifted `Gengar55` picks from `53.5% → 67.3%` and compressed `Suicune50` from `39.3% → 21.5%`, while `s6 Heracross50` (`26.1%` pick, `11.5%` lead) underperformed whenever picked against Tier-1 opponents (`InΔ = -12.9 pp` on `P_strong10`, `-7.5 pp` on `p_clean7`, overall `InWR 46.9%` vs `OutWR 52.2%`; losses concentrated vs `rraikou` `-20.8 pp`, `pb-6` `-16.7 pp`, and `pb-131` `-12.5 pp`).
- **Strength of incumbent `ayagen-m-zap50` under `policy-v5`**: `ayagen-m-zap50` already achieved `55.56%` non-self vs `P_strong10` and `51.43%` vs `p_clean7`, with `s6 Alakazam55` active at `26.1%` (higher than old `policy-v4` logs' `18.1%`).

---

## 6. Takeaways for Future Party Evolution

1. **Do not repeat single-slot okimono sweeps on `team-pool-v4`**: Both `policy-v2` ([`cf-party-ab-v4-exploration.md`](./cf-party-ab-v4-exploration.md), `0/30` promoted) and `policy-v5` (this study, `0/639` promoted across `11,224` battles) confirm that single-slot hitchhiker mutations on the curated 10-shell pool are locally saturated within `~±2.5 pp`.
2. **Always gate screening campaigns with (a) knockout Link-2/3 validation, (b) 3-stratum `Term 3` estimation, and (c) frozen zero-leakage `NASH_PREVIEW_CACHE=0` confirmation**: Skipping any single gate would have falsely promoted a `-2.08 pp` `P_strong10` / `-12.9 pp` `InΔ` candidate into production.
3. **If pursuing future party-strength gains**, target **multi-slot structural redesigns / new shells** (e.g., co-evolving synergy cores + level splits + items together) or **metagame-targeted counter shells**, rather than isolated single-slot swaps on already-mature shells.
