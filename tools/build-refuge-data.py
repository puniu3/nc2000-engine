#!/usr/bin/env python3
"""Generate refuge/data.js from authoritative engine/bot data and castle-wire item codes."""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEX_PATH = ROOT / "data" / "gen2stadium2.json"
I18N_PATH = ROOT / "data" / "i18n-ja.json"
POOL_PATH = ROOT / "data" / "team-pool-v5" / "team-pool.json"
VOCAB_RS_PATH = ROOT / "crates" / "castle-wire" / "src" / "vocab.rs"
OUT_PATH = ROOT / "refuge" / "data.js"

# Authoritative PDINPUT.cgi numeric item codes (mirrors crates/castle-wire/src/vocab.rs).
PDINPUT_ITEM_CODES = {
    "": 0,
    "masterball": 2,
    "ultraball": 3,
    "brightpowder": 4,
    "greatball": 5,
    "pokeball": 6,
    "moonstone": 9,
    "firestone": 23,
    "thunderstone": 24,
    "waterstone": 25,
    "luckypunch": 31,
    "leafstone": 35,
    "metalpowder": 36,
    "quickclaw": 74,
    "psncureberry": 75,
    "softsand": 77,
    "sharpbeak": 78,
    "przcureberry": 79,
    "burntberry": 80,
    "iceberry": 81,
    "poisonbarb": 82,
    "kingsrock": 83,
    "bitterberry": 84,
    "mintberry": 85,
    "silverpowder": 89,
    "mysticwater": 96,
    "twistedspoon": 97,
    "blackbelt": 99,
    "blackglasses": 103,
    "pinkbow": 105,
    "stick": 106,
    "nevermeltice": 108,
    "magnet": 109,
    "miracleberry": 110,
    "spelltag": 114,
    "miracleseed": 118,
    "thickclub": 119,
    "focusband": 120,
    "hardstone": 126,
    "charcoal": 139,
    "berryjuice": 140,
    "scopelens": 141,
    "metalcoat": 144,
    "dragonfang": 145,
    "leftovers": 147,
    "mysteryberry": 151,
    "dragonscale": 152,
    "berserkgene": 153,
    "heavyball": 158,
    "mail": 159,
    "levelball": 160,
    "lureball": 161,
    "fastball": 162,
    "lightball": 164,
    "friendball": 165,
    "moonball": 166,
    "loveball": 167,
    "sunstone": 170,
    "polkadotbow": 171,
    "upgrade": 173,
    "berry": 174,
    "goldberry": 175,
    "sportball": 178,
    "surfmail": 182,
    "litebluemail": 183,
    "portraitmail": 184,
    "lovelymail": 185,
    "eonmail": 186,
    "morphmail": 187,
    "blueskymail": 188,
    "musicmail": 189,
    "miragemail": 190,
}

EXTRA_ITEM_JP = {
    "mail": "はながらメール",
    "sportball": "パークボール",
    "surfmail": "なみのりメール",
    "litebluemail": "みずいろメール",
    "portraitmail": "にがおえメール",
    "lovelymail": "ラブリーメール",
    "eonmail": "ブイブイメール",
    "morphmail": "へんしんメール",
    "blueskymail": "あおぞらメール",
    "musicmail": "おんぷメール",
    "miragemail": "まぼろしメール",
    "masterball": "マスターボール",
    "ultraball": "ハイパーボール",
    "greatball": "スーパーボール",
    "pokeball": "モンスターボール",
    "heavyball": "ヘビーボール",
    "levelball": "レベルボール",
    "lureball": "ルアーボール",
    "fastball": "スピードボール",
    "friendball": "フレンドボール",
    "moonball": "ムーンボール",
    "loveball": "ラブラブボール",
    "moonstone": "つきのいし",
    "firestone": "ほのおのいし",
    "thunderstone": "かみなりのいし",
    "waterstone": "みずのいし",
    "leafstone": "リーフのいし",
    "sunstone": "たいようのいし",
}

MOVE_ALIASES = {
    "めざめるパワー": "hiddenpower",
    "オウムがえし": "mirrormove",
    "オウム返し": "mirrormove",
    "はっぱカッター": "razorleaf",
    "10まんボルト": "thunderbolt",
    "テクスチャー2": "conversion2",
    "とびひざげり": "highjumpkick",
    "とびげり": "jumpkick",
    "だいばくはつ": "explosion",
    "じばく": "selfdestruct",
    "のしかかり": "bodyslam",
    "すてみタックル": "doubleedge",
    "ばくれつパンチ": "dynamicpunch",
    "くろいまなざし": "meanlook",
    "クモのす": "spiderweb",
    "こうそくスピン": "rapidspin",
    "しんぴのまもり": "safeguard",
    "しろいきり": "mist",
    "ひかりのかべ": "lightscreen",
    "リフレクター": "reflect",
    "やどりぎのタネ": "leechseed",
    "まきびし": "spikes",
    "いやしのすず": "healbell",
    "ほろびのうた": "perishsong",
    "みちづれ": "destinybond",
    "はらだいこ": "bellydrum",
    "いたみわけ": "painsplit",
}

ITEM_ALIASES = {
    "くろいめがね": "blackglasses",
    "きのみ": "berry",
    "おうごんのみ": "goldberry",
    "おうごんのきのみ": "goldberry",
    "きのみジュース": "berryjuice",
    "きせきのみ": "miracleberry",
    "きせきのきのみ": "miracleberry",
    "はっかのみ": "mintberry",
    "はっかのきのみ": "mintberry",
    "まひなおしのみ": "przcureberry",
    "まひなおしのきのみ": "przcureberry",
    "どくけしのみ": "psncureberry",
    "どくけしのきのみ": "psncureberry",
    "にがいきのみ": "bitterberry",
    "こおったきのみ": "iceberry",
    "こおりなおしのみ": "iceberry",
    "こおりなおしのきのみ": "iceberry",
    "やけたきのみ": "burntberry",
    "やけどなおしのみ": "burntberry",
    "やけどなおしのきのみ": "burntberry",
    "ふしぎなきのみ": "mysteryberry",
    "ふしぎのきのみ": "mysteryberry",
    "はかいのいでんし": "berserkgene",
    "たべのこし": "leftovers",
    "ひかりのこな": "brightpowder",
    "せんせいのツメ": "quickclaw",
    "きあいのハチマキ": "focusband",
    "みずたまリボン": "polkadotbow",
    "ピンクのリボン": "pinkbow",
    "はながらメール": "mail",
    "はながらボール": "mail",
    "パークボール": "sportball",
    "コンペボール": "sportball",
    "なみのりメール": "surfmail",
    "みずいろメール": "litebluemail",
    "にがおえメール": "portraitmail",
    "ラブリーメール": "lovelymail",
    "ブイメール": "eonmail",
    "へんしんメール": "morphmail",
    "あおぞらメール": "blueskymail",
    "おんぷメール": "musicmail",
    "まぼろしメール": "miragemail",
    "flowermail": "mail",
    "parkball": "sportball",
}

# Mirrors crates/engine/src/battle/mod.rs::castle_canonical_hp_dvs.
CASTLE_CANONICAL_HP_DVS = {
    "fighting": (12, 12),
    "flying": (12, 13),
    "poison": (12, 14),
    "ground": (12, 15),
    "rock": (13, 12),
    "bug": (13, 13),
    "ghost": (13, 14),
    "steel": (13, 15),
    "fire": (14, 12),
    "water": (14, 13),
    "grass": (14, 14),
    "electric": (14, 15),
    "psychic": (15, 12),
    "ice": (15, 13),
    "dragon": (15, 14),
    "dark": (15, 15),
}

CANONICAL_ITEM_ALIASES = {
    "flowermail": "mail",
    "parkball": "sportball",
}


def toid(s: str) -> str:
    return "".join(ch.lower() for ch in s if ch.isalnum())


def extract_gender_mode(entry: dict) -> str:
    # Gen 2 gender thresholds based on Attack DV (0..15):
    # "N" = genderless, "M" = always male, "F" = always female,
    # or female cutoff (atkDv <= cutoff -> F, else M).
    g = entry.get("gender")
    if g in ("N", "M", "F"):
        return g
    ratio = entry.get("genderRatio")
    if not ratio:
        return "7"  # 50/50 -> atkDv <= 7 is F
    f_ratio = ratio.get("F", 0.5)
    if f_ratio <= 0:
        return "M"
    if f_ratio >= 1:
        return "F"
    if abs(f_ratio - 0.125) < 0.02:
        return "1"
    if abs(f_ratio - 0.25) < 0.02:
        return "3"
    if abs(f_ratio - 0.5) < 0.02:
        return "7"
    if abs(f_ratio - 0.75) < 0.02:
        return "11"
    return "7"


def convert_set(s: dict) -> dict:
    raw_ivs = s.get("ivs")
    ivs = raw_ivs or {}
    evs = s.get("evs") or {}
    atk_dv = min(15, int(ivs.get("atk", 31)) // 2)
    def_dv = min(15, int(ivs.get("def", 31)) // 2)
    spe_dv = min(15, int(ivs.get("spe", 31)) // 2)
    spc_iv = ivs.get("spa", ivs.get("spd", 31))
    spc_dv = min(15, int(spc_iv) // 2)

    all_max_ivs = not raw_ivs or all(int(v) in (30, 31) for v in ivs.values())
    moves = []
    typed_hp = None
    for mv in (s.get("moves") or [])[:4]:
        mid = toid(mv)
        if mid.startswith("hiddenpower"):
            suffix = mid[len("hiddenpower"):]
            if suffix in CASTLE_CANONICAL_HP_DVS and typed_hp is None:
                typed_hp = CASTLE_CANONICAL_HP_DVS[suffix]
            mid = "hiddenpower"
        moves.append(mid)
    if all_max_ivs and typed_hp is not None:
        atk_dv, def_dv = typed_hp
        spe_dv, spc_dv = 15, 15

    ko = f"{atk_dv:X}{def_dv:X}{spe_dv:X}{spc_dv:X}"
    dos = [
        min(63, int(evs.get("hp", 255)) // 4),
        min(63, int(evs.get("atk", 255)) // 4),
        min(63, int(evs.get("def", 255)) // 4),
        min(63, int(evs.get("spe", 255)) // 4),
        min(63, int(evs.get("spa", evs.get("spd", 255))) // 4),
    ]
    raw_item_id = toid(s.get("item") or "")
    item_id = CANONICAL_ITEM_ALIASES.get(raw_item_id, raw_item_id)
    return {
        "speciesId": toid(s.get("species") or s.get("name") or ""),
        "level": int(s.get("level", 50)),
        "itemId": item_id,
        "moves": moves,
        "ko": ko,
        "dos": dos,
    }


def build_js() -> tuple[str, list, list, list, list]:
    dex = json.loads(DEX_PATH.read_text(encoding="utf-8"))
    i18n = json.loads(I18N_PATH.read_text(encoding="utf-8"))
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))

    species_list = []
    for sid, entry in dex["species"].items():
        num = int(entry.get("num", 0))
        if num <= 0 or num > 251:
            continue
        bs = entry["baseStats"]
        jp = i18n["species"].get(sid, entry.get("name", sid))
        species_list.append(
            {
                "id": sid,
                "num": num,
                "jp": jp,
                "bs": [
                    int(bs["hp"]),
                    int(bs["atk"]),
                    int(bs["def"]),
                    int(bs["spa"]),
                    int(bs["spd"]),
                    int(bs["spe"]),
                ],
                "types": entry.get("types", ["Normal"]),
                "gm": extract_gender_mode(entry),
            }
        )
    species_list.sort(key=lambda x: x["num"])

    moves_list = []
    for mid, entry in dex["moves"].items():
        if mid.startswith("hiddenpower") and mid != "hiddenpower":
            continue
        num = int(entry.get("num", 0))
        if num <= 0 or num > 251:
            continue
        jp = i18n["moves"].get(mid, entry.get("name", mid))
        if mid == "hiddenpower":
            jp = "めざめるパワー"
        no_pp = bool(entry.get("noPPBoosts", False)) or mid in ("sketch", "struggle")
        acc = entry.get("accuracy", 100)
        acc_val = 0 if acc is True else int(acc)
        moves_list.append(
            {
                "id": mid,
                "num": num,
                "jp": jp,
                "pp": int(entry.get("pp", 5)),
                "noPp": 1 if no_pp else 0,
                "type": entry.get("type", "Normal"),
                "bp": int(entry.get("basePower", 0)),
                "acc": acc_val,
                "pri": int(entry.get("priority", 0)),
            }
        )
    moves_list.sort(key=lambda x: x["num"])

    # Authentic Gym Leader's Castle names that override generic labels in i18n-ja.json.
    CASTLE_ITEM_JP_OVERRIDES = {
        "mail": "はながらメール",
        "sportball": "パークボール",
        "eonmail": "ブイブイメール",
    }

    items_list = []
    for iid, code in sorted(PDINPUT_ITEM_CODES.items(), key=lambda kv: kv[1]):
        if iid == "":
            continue
        jp = (
            CASTLE_ITEM_JP_OVERRIDES.get(iid)
            or i18n["items"].get(iid)
            or EXTRA_ITEM_JP.get(iid)
            or iid
        )
        items_list.append({"id": iid, "code": code, "jp": jp})

    # Curate unique shells from team-pool-v5 for Rental parties.
    seen_clusters = set()
    rentals = []
    for t in pool["teams"]:
        cluster = t.get("variantCluster") or t["id"]
        if cluster in seen_clusters:
            continue
        seen_clusters.add(cluster)
        mons = [convert_set(s) for s in t["sets"][:6]]
        rentals.append(
            {
                "id": t["id"],
                "title": f"【NC2000レンタル】{t['id']}",
                "comment": "一撃無し２０００ルール（避難所レンタル構築）",
                "mons": mons,
            }
        )

    # Expose AlphaRed's full live team pool (public species + level only; no hidden moves/items).
    # Camo variants sharing a variantCluster receive concise A/B/... suffixes on the same shell number.
    cluster_counts: dict[str, int] = {}
    for t in pool["teams"]:
        c = t.get("variantCluster") or t["id"]
        cluster_counts[c] = cluster_counts.get(c, 0) + 1

    cluster_no: dict[str, int] = {}
    cluster_seen: dict[str, int] = {}
    bot_pool = []
    for t in pool["teams"]:
        c = t.get("variantCluster") or t["id"]
        if c not in cluster_no:
            cluster_no[c] = len(cluster_no) + 1
        occ = cluster_seen.get(c, 0)
        cluster_seen[c] = occ + 1
        suffix = chr(ord("A") + occ) if cluster_counts[c] > 1 else ""
        pool_mons = [
            {
                "speciesId": toid(s["species"]),
                "level": int(s.get("level", 50)),
            }
            for s in t["sets"][:6]
        ]
        bot_pool.append(
            {
                "id": t["id"],
                "label": f"No.{cluster_no[c]}{suffix}",
                "mons": pool_mons,
            }
        )

    payload = {
        "species": species_list,
        "moves": moves_list,
        "items": items_list,
        "moveAliases": MOVE_ALIASES,
        "itemAliases": ITEM_ALIASES,
        "rentals": rentals,
        "botPool": bot_pool,
    }

    js = (
        "// Auto-generated by tools/build-refuge-data.py — do not hand-edit.\n"
        "(function (root) {\n"
        "  const DATA = "
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + ";\n"
        "  if (typeof module !== 'undefined' && module.exports) module.exports = DATA;\n"
        "  else root.REFUGE_DATA = DATA;\n"
        "})(typeof globalThis !== 'undefined' ? globalThis : this);\n"
    )
    return js, species_list, moves_list, items_list, rentals


def verify_vocab_item_codes() -> None:
    src = VOCAB_RS_PATH.read_text(encoding="utf-8")
    m = re.search(r"pub fn pdinput_item_code\(item_id: &str\) -> Option<u16> \{(.*?)\n\}", src, re.S)
    if not m:
        raise RuntimeError(f"pdinput_item_code not found in {VOCAB_RS_PATH}")
    rs_codes: dict[str, int] = {}
    for arm in re.finditer(r'((?:"[^"]*"\s*\|\s*)*"[^"]*")\s*=>\s*(\d+)', m.group(1)):
        code = int(arm.group(2))
        keys = re.findall(r'"([^"]*)"', arm.group(1))
        # First key in each arm is the canonical item id.
        rs_codes[keys[0]] = code
    if rs_codes != PDINPUT_ITEM_CODES:
        only_rs = sorted(set(rs_codes.items()) - set(PDINPUT_ITEM_CODES.items()))
        only_py = sorted(set(PDINPUT_ITEM_CODES.items()) - set(rs_codes.items()))
        raise RuntimeError(
            f"PDINPUT_ITEM_CODES drift vs {VOCAB_RS_PATH.relative_to(ROOT)}: "
            f"only_rs={only_rs}, only_py={only_py}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify refuge/data.js and PDINPUT_ITEM_CODES are up to date without writing.",
    )
    args = parser.parse_args()

    verify_vocab_item_codes()
    js, species_list, moves_list, items_list, rentals = build_js()

    if args.check:
        if not OUT_PATH.exists():
            print(f"ERROR: {OUT_PATH.relative_to(ROOT)} does not exist", file=sys.stderr)
            sys.exit(1)
        current = OUT_PATH.read_text(encoding="utf-8")
        if current != js:
            print(
                f"ERROR: {OUT_PATH.relative_to(ROOT)} is out of date. Run: python3 tools/build-refuge-data.py",
                file=sys.stderr,
            )
            sys.exit(1)
        byte_len = len(js.encode("utf-8"))
        print(
            f"ok {OUT_PATH.relative_to(ROOT)}: "
            f"{len(species_list)} species, {len(moves_list)} moves, "
            f"{len(items_list)} items, {len(rentals)} rentals ({byte_len} bytes)"
        )
        return

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(js, encoding="utf-8")
    byte_len = len(js.encode("utf-8"))
    print(
        f"wrote {OUT_PATH.relative_to(ROOT)}: "
        f"{len(species_list)} species, {len(moves_list)} moves, "
        f"{len(items_list)} items, {len(rentals)} rentals ({byte_len} bytes)"
    )


if __name__ == "__main__":
    main()
