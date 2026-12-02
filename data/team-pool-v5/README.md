# `team-pool-v5` (Curated 10-Shell Anti-Cycling Strong Generalist Bot Pool — `policy-v8` / `castle-policy-v8`)

Curated under production **`policy-v8`** / **`castle-policy-v8`** across **`33,316` strict LIVE games** (`720k` `SteppedCfPreview` + unified `243k` `SteppedRootDo`, `0` belief mismatches).

## Design Summary

- **Bot Playable Pool**: [`data/team-pool-v5/team-pool.json`](./team-pool.json) and matching [`data/team-pool-v5/flagship-mixture.json`](./flagship-mixture.json) — **10 broadly strong, anti-cycling NC2000 generalist shells** drawn with **equal probability (`1/10 = 10.0%` per shell, `13` total teams, exact weight sum `1.000000`)**.
- **Anti-Cycling Ecosystem Verification**: Combines **5 New-World-immune retained pillars** from `team-pool-v4` with **5 promoted New-World archetypes** (`pb-3`, `s0053-lefties-hpi`, `mjj-2020-rraikou`, `mjj-2023-ukethdr`, `mjj-2014-thdrcomb`), verified across a complete `24 × 24` Old+New ecosystem round-robin (`4,416` games) to eliminate the "New World smallpox" vulnerability of `team-pool-v4`:
  - Full `24`-shell ecosystem EV: **`49.31% → 52.40%` (`+3.09 pp`)**
  - vs New-World 14 archetypes: **`48.82% → 52.81%` (`+3.99 pp`)**
  - vs `24 × 24` exact Nash equilibrium: **`47.16% → 49.14%` (`+1.98 pp`)**
  - Worst-case opponent exploitability across all 24 shells: **`+7.50 pp → +5.00 pp`**
- **Targeted Replicated Camouflage (`6/6`-same-item & `6/6`-same-`HP_IV`)**: Applied strictly to the **3 clusters** with independently replicated CRN rent (`pb-3` `80/20` [`+11.88 ± 4.73 pp, z = +2.51`], `pb63-m-gar55` `50/50` [`D_CAMO = +7.50 pp`], `rraikou-m-cune50` `80/20` [Castle `#2`, `57.5%`]). Null/negative camo candidates (`s0053-c2` `-12.50 pp, z = -2.26`; `thdr-c1` `-8.00 pp`; `mjj20-c1` `-1.25 pp`; `uke-c1` `D_SUPER = 0.00 pp`) were honestly pruned to clean singletons.
- **Cross-Ruleset Legality & Stealth**: All `13/13` teams pass native `PsStadium2` + `CastleFree` (`CastleJpEvents`) validation, `training-v3` normalization, exact `6/6` Turn-0 `(species, level, gender, item, maxhp)` Castle stealth, and exact full-set support in [`data/belief-pool-v3/belief-pool.json`](../belief-pool-v3/belief-pool.json).
- **Full Report**: [`docs/reports/policy-v8-team-pool-v5.md`](../../docs/reports/policy-v8-team-pool-v5.md).

## Curated 10-Shell Equal-Weight Pool (`13` Teams, `1/10` per Shell)

| Rank | Shell (`variantCluster`) | Origin | Mode | Members & Exact `drawWeight` | Key `policy-v8` Evidence |
|---:|---|---|---|---|---|
| 1 | **`pb-3`** | **NEW** | **Camo `80/20`** (`6/6` items & `HP_IV`) | `pb-3` (`0.080`) + `pb3-c2-rtalklax-boomgar-3atkstar` (`0.020`) | `#1` All23 `60.33%` (`vsNew 64.9%`, Nash `#1` `24.5%`), B1/B2 `53.1% PS / 57.5% Cas`, B3 camo CRN **`+11.88 ± 4.73 pp (z = +2.51)`** |
| 2 | **`pb-131`** | Kept | Upgraded Singleton | `pb131-c3r-fbhera-magzap-refcloy` (`0.100`) | `#2` All23 `55.98%` (`vsNew 57.6%`, Nash `14.1%`, worst matchup `37.5%`) |
| 3 | **`mjj-2020-rraikou`** | **NEW** | Clean Base Singleton | `mjj-2020-rraikou` (`0.100`) | `#3` All23 `53.53%` (`vsNew 54.8%`), B3 bare `56.25%` |
| 4 | **`mjj-2014-thdrcomb`** | **NEW** | Clean Base Singleton | `mjj-2014-thdrcomb` (`0.100`) | `#5` All23 `52.45%` (`vsNew 55.8%`), CertHold20 `71.6%`; adds Venusaur (Sleep Powder/Leech Seed/Synthesis) + Sandstorm Steelix |
| 5 | **`s0053-lefties-hpi`** | **NEW** | Clean Base Singleton | `s0053-lefties-hpi` (`0.100`) | `#6` All23 `52.17%` (`vsNew 53.4%`, Nash `#2` `17.2%`); adds Suicune55 + Zap55@Leftovers |
| 6 | **`mjj-2023-ukethdr`** | **NEW** | Clean Base Singleton | `mjj-2023-ukethdr` (`0.100`) | `#7` All23 `51.63%`, B1 `52.5%`, Hold20 `71.2%`; adds Blissey@QuickClaw (Heal Bell) + Misdreavus |
| 7 | **`pb-87`** | Kept | Upgraded Singleton | `pb87-c5-fblax-dpzap-crunchttar` (`0.100`) | `#9` All23 `51.09%` (`vsNew 54.9%`, `+9.8 pp` vs New World) |
| 8 | **`rraikou-m-cune50`** | Kept | **Camo `80/20`** (`6/6` items & `HP_IV`) | `rraikou-m-cune50` (`0.080`) + `rraikou-c1-roarkou-roarcune-fblax` (`0.020`) | Nash `11.65%`, Castle `#2` `57.5%`, All23 `50.54%` |
| 9 | **`pb-6`** | Kept | Clean Base Singleton | `pb-6` (`0.100`) | Nash `6.13%`, All23 `49.73%`, counters `pb63` & `pb-87` |
| 10 | **`pb63-m-gar55`** | Kept | **Camo `50/50`** (`6/6` items & `HP_IV`) | `pb63-c3-restlax-4atkgar-wwzap` (`0.050`) + `pb63-c3b-sdlax-4atkgar-dpzap` (`0.050`) | Nash `#3` `16.03%`, `policy-v8` `D_CAMO = +7.50 pp / D_SUPER = +7.50 pp`, keystone counter to `pb-3` (`75%`) & `pb-131` (`62.5%`) |
