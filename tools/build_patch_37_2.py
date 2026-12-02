"""Generate Patch 37.2.0.258741 card database and overlay from existing 37.0.2 cards.json,
HearthstoneJSON Build 258741 (enUS + zhCN), and HearthSim/hsdata@79371753e30a CardDefs.Bacon.xml.

Preserves the exact order and CardId indices (0..3982) of the original 3,983 records,
updates changed fields/pools in place, and appends 305 new solo-mode cards at the end
(total 4,288 records).

Usage:
    python -X utf8 tools/build_patch_37_2.py --src-dir <DIR_WITH_JSON_AND_XML>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CARDS_PATH = ROOT / "crates" / "taverngym" / "data" / "cards.json"
OVERLAY_OUT = ROOT / "tools" / "overlays" / "37.2.json"

HSDATA_COMMIT = "79371753e30a"
CLIENT_VERSION = "37.2.0.258741"
SERVER_PATCH = "37.2"

RACES = [
    "BEAST",
    "DEMON",
    "DRAGON",
    "ELEMENTAL",
    "MECHANICAL",
    "MURLOC",
    "PIRATE",
    "QUILBOAR",
    "UNDEAD",
    "ABERRATION",
    "NAGA",
    "ALL",
]
RACES_SET = set(RACES)

SUBSET_TAGS = {
    1591: "DRAGON",
    1592: "MURLOC",
    1593: "DEMON",
    1594: "BEAST",
    1595: "MECHANICAL",
    1596: "PIRATE",
    1688: "ELEMENTAL",
    2013: "QUILBOAR",
    2272: "NAGA",
    2347: "UNDEAD",
    4757: "ABERRATION",
}

# Rotated-out Naga heroes and last-game-warband Timewarp spells (excluded per docs/TIMEWARP.md)
ROTATED_NAGA_HEROES = {"BG22_HERO_007", "BG23_HERO_304"}
EXCLUDED_TIMEWARP_IDS = {"BG34_Treasure_902", "BG34_Treasure_966"}

# Non-BG37 solo cards newly required in 37.2 that are absent from 37.0.2 cards.json
EXTRA_NEW_IDS = {
    "BGFYM_009",
    "BGFYM_009_G",
    "BG28_590",
    "BG28_590_G",
    "BG36_305",
}

# Tokens / referenced cards whose existence in the final table must be guaranteed
REQUIRED_REACHABLE_IDS = {
    "BG36_305",
    "BGFYM_002t",
    "BGFYM_009",
    "BGFYM_009_G",
    "BG28_590",
    "BG28_590_G",
    "BG37_330t",
    "BG37_330_Gt",
    "BG37_Giant_910t",
    "BG37_Giant_910t2",
    "BG37_HERO_300",
    "BG37_HERO_300p",
    "BG37_HERO_301",
    "BG37_HERO_301p",
    "BG37_890",
    "BG37_891",
    "BG37_892",
    "BG37_893",
    "BG37_894",
    "BGS_Treasures_030",
    "BG26_175",
    "BG28_897",
    "BG_TTN_401",
    "BG_ICC_026t",
    "UNG_999t2t1",
    "BG36_520t",
    "BG36_303",
    "BG36_624",
    "BG28_814",
    "BG33_817",
    "BG35_149",
}

TAG_RE = re.compile(r"<[^>]+>")


def clean(text: str | None) -> str:
    t = TAG_RE.sub("", text or "").replace("[x]", "").replace("\xa0", " ")
    t = t.replace("-\n", "- ").replace("\n", " ")
    return re.sub(r" {2,}", " ", t).strip()


def split_variants(text: str) -> list[str]:
    if text.count("@") == 1:
        first, second = text.split("@", 1)
        return [first.strip(), second.strip()]
    head = text[:5]
    for m in re.finditer(r"\d+", text):
        for cut in range(m.end(), m.start(), -1):
            if m.start() >= 8 and text[cut : cut + 5] == head:
                return [text[: m.start()].strip(), text[cut:].strip()]
    return [text, ""]


def set_texts(c: dict[str, Any]) -> None:
    en, en_alt = split_variants(c["text"])
    zh, zh_alt = split_variants(c.get("text_zh") or "")
    nums = lambda t: re.findall(r"\d+", t)
    if zh_alt and nums(zh) != nums(en) and nums(zh_alt) == nums(en):
        zh, zh_alt = zh_alt, zh
    if zh_alt == zh:
        zh_alt = ""
    c["text"], c["text_zh"] = en, zh
    for k, v in (("text_alt", en_alt), ("text_alt_zh", zh_alt)):
        if v:
            c[k] = v
        else:
            c.pop(k, None)


def parse_bacon_xml(xml_path: Path) -> dict[str, dict[int, int]]:
    entities: dict[str, dict[int, int]] = {}
    for _, elem in ET.iterparse(xml_path, events=("end",)):
        if elem.tag != "Entity":
            continue
        cid = elem.attrib.get("CardID", "")
        if cid:
            tags: dict[int, int] = {}
            for t in elem.findall("Tag"):
                val = t.attrib.get("value")
                if val is not None:
                    try:
                        tags[int(t.attrib["enumID"])] = int(val)
                    except ValueError:
                        pass
            entities[cid] = tags
        elem.clear()
    return entities


def map_kind(c: dict[str, Any], tags: dict[int, int]) -> str | None:
    ctype = c.get("type")
    if ctype == "MINION":
        return "minion"
    if ctype == "BATTLEGROUND_SPELL":
        return "tavern_spell"
    if ctype == "SPELL":
        return "spell"
    if ctype == "HERO":
        return "hero"
    if ctype == "HERO_POWER":
        return "hero_power"
    if ctype == "BATTLEGROUND_TRINKET":
        return "trinket_greater" if c.get("spellSchool") == "GREATER_TRINKET" else "trinket_lesser"
    if ctype == "BATTLEGROUND_QUEST_REWARD":
        return "quest_reward"
    return None


def races_of(c: dict[str, Any]) -> list[str]:
    rs = c.get("races") or ([c["race"]] if c.get("race") else [])
    return [r for r in rs if r in RACES_SET]


def subsets_of(tags: dict[int, int]) -> list[str]:
    return [r for tid, r in SUBSET_TAGS.items() if tags.get(tid) == 1]


def is_duos(cid: str, c: dict[str, Any], tags: dict[int, int]) -> bool:
    return (
        bool(c.get("isBattlegroundsDuosExclusive"))
        or cid.startswith("BGDUO_")
        or tags.get(3457) == 1
        or tags.get(3519) == 1
    )


def build_keywords(kind: str, c: dict[str, Any], tags: dict[int, int], text_en: str) -> list[str]:
    kws = set(c.get("mechanics") or [])
    if kind == "minion" and "Start of Combat:" in text_en:
        kws.add("START_OF_COMBAT")
    if tags.get(4983) == 1:
        kws.add("RESILIENT")
    if tags.get(4607) == 1:
        kws.add("BACON_MISSION")
    # Preserve CLEAVE if card text indicates adjacent damage
    if kind == "minion" and "Also damages adjacent minions" in text_en:
        kws.add("CLEAVE")
    return sorted(kws)


def render(db: dict[str, Any]) -> str:
    lines = ['{"meta":' + json.dumps(db["meta"], ensure_ascii=False) + ',"cards":[']
    body = [json.dumps(c, ensure_ascii=False, separators=(",", ":")) for c in db["cards"]]
    lines.append(",\n".join(body))
    lines.append("]}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Patch 37.2 cards.json & overlay.")
    ap.add_argument(
        "--src-dir",
        required=True,
        help="Directory containing cards_enUS.json, cards_zhCN.json, and CardDefs_Bacon_258741.xml",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = Path(args.src_dir)
    en_raw = json.loads((src / "cards_enUS.json").read_text(encoding="utf-8"))
    zh_raw = json.loads((src / "cards_zhCN.json").read_text(encoding="utf-8"))
    xml_tags = parse_bacon_xml(src / "CardDefs_Bacon_258741.xml")

    en_by_id = {c["id"]: c for c in en_raw}
    zh_by_id = {c["id"]: c for c in zh_raw}
    en_by_dbf = {c["dbfId"]: c for c in en_raw if "dbfId" in c}

    db = json.loads(CARDS_PATH.read_text(encoding="utf-8"))
    old_count = len(db["cards"])
    by_id = {c["id"]: c for c in db["cards"]}

    # Determine target solo pools from XML + HearthstoneJSON
    target_minion: set[str] = set()
    target_tier7: set[str] = set()
    target_spell: set[str] = set()
    target_hero: set[str] = set()
    target_timewarp: set[str] = set()

    for cid, tags in xml_tags.items():
        c = en_by_id.get(cid)
        if not c or is_duos(cid, c, tags):
            continue
        ctype = tags.get(202, 0)
        tier = tags.get(1440, 0)
        subs = subsets_of(tags)
        if tags.get(1456) == 1 and ctype == 4 and not c.get("battlegroundsNormalDbfId"):
            if races_of(c) != ["NAGA"]:
                if tier == 7:
                    target_tier7.add(cid)
                elif 1 <= tier <= 6:
                    target_minion.add(cid)
        if tags.get(3081) == 1 and ctype == 42 and subs != ["NAGA"]:
            target_spell.add(cid)
        if ctype == 3 and tags.get(1491) == 1 and cid not in ROTATED_NAGA_HEROES and not c.get("battlegroundsSkinParentId"):
            target_hero.add(cid)
        if (
            tags.get(4408) == 1
            and ctype in (4, 42, 5)
            and not c.get("battlegroundsNormalDbfId")
            and subs != ["NAGA"]
            and cid not in EXCLUDED_TIMEWARP_IDS
        ):
            target_timewarp.add(cid)
            gdbf = c.get("battlegroundsPremiumDbfId")
            if gdbf and gdbf in en_by_dbf:
                target_timewarp.add(en_by_dbf[gdbf]["id"])

    # Identify exact new solo cards to append (sorted by id, preserving 0..old_count-1)
    new_ids: list[str] = []
    for c in en_raw:
        cid = c["id"]
        if cid in by_id:
            continue
        tags = xml_tags.get(cid, {})
        if c.get("type") == "ENCHANTMENT" or c.get("battlegroundsSkinParentId") or is_duos(cid, c, tags):
            continue
        if cid.startswith("BG37_") or cid in EXTRA_NEW_IDS:
            if map_kind(c, tags) is not None:
                new_ids.append(cid)
    new_ids.sort()

    overlay_cards: dict[str, dict[str, Any]] = {}
    overlay_pools: dict[str, dict[str, list[str]]] = {
        p: {"add": [], "remove": []} for p in ("minion", "tier7", "spell", "hero", "timewarp")
    }
    overlay_new: list[dict[str, Any]] = []

    def pools_for(cid: str, existing_pools: list[str]) -> list[str]:
        out = [p for p in existing_pools if p not in ("minion", "tier7", "spell", "hero", "timewarp")]
        for pname, pset in (
            ("minion", target_minion),
            ("tier7", target_tier7),
            ("hero", target_hero),
            ("spell", target_spell),
            ("timewarp", target_timewarp),
        ):
            if cid in pset:
                out.append(pname)
        return out

    # 1. Update existing 3,983 cards in place (NEVER changing their order!)
    for entry in db["cards"]:
        cid = entry["id"]
        c = en_by_id.get(cid)
        if not c:
            continue
        z = zh_by_id.get(cid, {})
        tags = xml_tags.get(cid, {})
        changes: dict[str, Any] = {}

        # Pool membership updates
        old_pools = list(entry.get("pools") or [])
        new_pools = pools_for(cid, old_pools)
        if set(old_pools) != set(new_pools):
            for pname in ("minion", "tier7", "spell", "hero", "timewarp"):
                was = pname in old_pools
                now = pname in new_pools
                if now and not was:
                    overlay_pools[pname]["add"].append(cid)
                elif was and not now:
                    overlay_pools[pname]["remove"].append(cid)
            entry["pools"] = new_pools

        # Raw pool_tag
        new_ptag = tags.get(1456, 0)
        if entry.get("pool_tag", 0) != new_ptag:
            entry["pool_tag"] = new_ptag
            changes["pool_tag"] = new_ptag

        # Update fields only for cards active in 37.2 or changed in Build 258741
        # (preserve historical trinket/quest data untouched if unchanged)
        is_active = (
            bool(set(new_pools) & {"minion", "tier7", "spell", "hero", "timewarp"})
            or (entry.get("normal") and entry["normal"] in (target_minion | target_tier7 | target_timewarp))
            or cid in {"BGFYM_000", "BGFYM_000_G", "BGFYM_002t", "BGFYM_002t_G", "BGFYM_011", "BGFYM_011_G"}
            or entry["kind"] == "hero_power"
        )

        # gives_stats (XML tag 4254) on all tavern spells
        if entry["kind"] in ("tavern_spell", "spell"):
            gs = tags.get(4254) == 1
            if gs:
                entry["gives_stats"] = True
                changes["gives_stats"] = True
            else:
                entry.pop("gives_stats", None)

        if is_active:
            new_tier = c.get("techLevel") or 0
            new_atk = c.get("attack") or 0
            new_hp = c.get("health") or 0
            new_armor = c.get("armor") or 0
            new_cost = c.get("cost") or 0
            new_races = races_of(c)
            new_text = clean(c.get("text"))
            new_text_zh = clean(z.get("text"))

            if entry["tier"] != new_tier and entry["kind"] in ("minion", "tavern_spell"):
                entry["tier"] = new_tier
                changes["tier"] = new_tier
            if entry["kind"] == "minion":
                if entry["atk"] != new_atk:
                    entry["atk"] = new_atk
                    changes["atk"] = new_atk
                if entry["hp"] != new_hp:
                    entry["hp"] = new_hp
                    changes["hp"] = new_hp
                if sorted(entry["races"]) != sorted(new_races):
                    entry["races"] = new_races
                    changes["races"] = new_races
            if entry["kind"] == "hero" and entry["armor"] != new_armor:
                entry["armor"] = new_armor
                changes["armor"] = new_armor
            if entry["kind"] in ("tavern_spell", "spell", "hero_power", "minion") and entry["cost"] != new_cost:
                if entry["kind"] != "minion" or "timewarp" in new_pools or cid.startswith("BG37_"):
                    entry["cost"] = new_cost
                    changes["cost"] = new_cost

            # Keywords (preserve existing keywords like CLEAVE, add RESILIENT/BACON_MISSION/changed combat kws)
            old_kws = set(entry.get("keywords") or [])
            new_kws = set(build_keywords(entry["kind"], c, tags, new_text))
            # Preserve CLEAVE if previously present
            if "CLEAVE" in old_kws:
                new_kws.add("CLEAVE")
            if old_kws != new_kws:
                entry["keywords"] = sorted(new_kws)
                changes["keywords"] = sorted(new_kws)

            # Text updates
            if entry["text"] != new_text or entry.get("text_zh", "") != new_text_zh:
                entry["text"] = new_text
                entry["text_zh"] = new_text_zh
                set_texts(entry)
                changes["text"] = entry["text"]
                changes["text_zh"] = entry["text_zh"]

            # Timewarp metadata (tw_types, tw_weight)
            if "timewarp" in new_pools:
                tw_t = subsets_of(tags)
                tw_w = tags.get(4479, 100)
                if entry.get("tw_types") != tw_t:
                    entry["tw_types"] = tw_t
                    changes["tw_types"] = tw_t
                if entry.get("tw_weight") != tw_w:
                    entry["tw_weight"] = tw_w
                    changes["tw_weight"] = tw_w

            # Spell lobby_req from BACON_SUBSET_*
            if "spell" in new_pools:
                lreq = [r for r in subsets_of(tags) if r != "NAGA"]
                if lreq:
                    if entry.get("lobby_req") != lreq:
                        entry["lobby_req"] = lreq
                        changes["lobby_req"] = lreq
                elif "lobby_req" in entry:
                    entry.pop("lobby_req")
                    changes["lobby_req"] = []

            # Mark reachable for active pool cards and their golden forms
            if set(new_pools) & {"minion", "tier7", "spell", "hero"}:
                entry["reachable"] = True

        if changes:
            overlay_cards[cid] = changes

    # 2. Append 305 new cards at the end (preserving all original 0..3982 CardIds!)
    for cid in new_ids:
        c = en_by_id[cid]
        z = zh_by_id.get(cid, {})
        tags = xml_tags.get(cid, {})
        kind = map_kind(c, tags)
        assert kind is not None, f"unmapped kind for {cid}"
        text_en = clean(c.get("text"))
        text_zh = clean(z.get("text"))
        gdbf = c.get("battlegroundsPremiumDbfId")
        ndbf = c.get("battlegroundsNormalDbfId")
        golden_id = en_by_dbf[gdbf]["id"] if gdbf and gdbf in en_by_dbf else ""
        normal_id = en_by_dbf[ndbf]["id"] if ndbf and ndbf in en_by_dbf else ""
        # Ensure golden_id/normal_id point only to cards in the final table
        all_final_ids = set(by_id) | set(new_ids)
        if golden_id not in all_final_ids:
            golden_id = ""
        if normal_id not in all_final_ids:
            normal_id = ""

        in_pools = pools_for(cid, [])
        assoc = [r for r in (c.get("battlegroundsAssociatedRaces") or []) if r in RACES_SET]
        entry: dict[str, Any] = {
            "id": cid,
            "dbf": c["dbfId"],
            "kind": kind,
            "name": c.get("name") or cid,
            "name_zh": z.get("name") or "",
            "tier": c.get("techLevel") or 0,
            "atk": (c.get("attack") or 0) if kind == "minion" else 0,
            "hp": (c.get("health") or 0) if kind in ("minion", "hero") else 0,
            "armor": (c.get("armor") or 0) if kind == "hero" else 0,
            "cost": c.get("cost") or 0,
            "races": races_of(c) if kind == "minion" else [],
            "assoc": assoc,
            "keywords": build_keywords(kind, c, tags, text_en),
            "golden": golden_id,
            "normal": normal_id,
            "pools": in_pools,
            "text": text_en,
            "text_zh": text_zh,
            "pool_tag": tags.get(1456, 0),
            "reachable": True,
        }
        if kind == "hero":
            hp_dbf = c.get("heroPowerDbfId")
            bud_dbf = c.get("battlegroundsBuddyDbfId")
            entry["hero_power"] = en_by_dbf[hp_dbf]["id"] if hp_dbf and hp_dbf in en_by_dbf else ""
            entry["buddy"] = en_by_dbf[bud_dbf]["id"] if bud_dbf and bud_dbf in en_by_dbf and en_by_dbf[bud_dbf]["id"] in all_final_ids else ""
        if kind in ("tavern_spell", "spell") and tags.get(4254) == 1:
            entry["gives_stats"] = True
        if "spell" in in_pools:
            lreq = [r for r in subsets_of(tags) if r != "NAGA"]
            if lreq:
                entry["lobby_req"] = lreq
        if "timewarp" in in_pools:
            entry["tw_types"] = subsets_of(tags)
            entry["tw_weight"] = tags.get(4479, 100)
        set_texts(entry)
        db["cards"].append(entry)
        overlay_new.append(entry)

    # 3. Verify invariants
    final_by_id = {c["id"]: c for c in db["cards"]}
    missing_req = sorted(REQUIRED_REACHABLE_IDS - set(final_by_id))
    if missing_req:
        sys.exit(f"ERROR: missing required referenced cards: {missing_req}")

    # Verify original 3,983 order is untouched
    orig_ids = [c["id"] for c in json.loads(CARDS_PATH.read_text(encoding="utf-8"))["cards"]]
    new_prefix = [c["id"] for c in db["cards"][:old_count]]
    assert orig_ids == new_prefix, "Original CardId order mutated!"

    # Update meta
    db["meta"] = {
        "client_version": CLIENT_VERSION,
        "server_patch": SERVER_PATCH,
        "source": f"incremental upgrade from 37.0.2 + HearthstoneJSON 258741 + hsdata XML {HSDATA_COMMIT}",
        "count": len(db["cards"]),
        "overlay": "tools/overlays/37.2.json",
        "hsdata_commit": HSDATA_COMMIT,
    }

    counts = {
        p: sum(1 for c in db["cards"] if p in c.get("pools", []))
        for p in ("minion", "tier7", "hero", "spell", "trinket", "timewarp")
    }
    print(f"Old count: {old_count}, Appended: {len(new_ids)}, New total: {len(db['cards'])}")
    print(f"Pool counts: {counts}")
    print(f"Updated existing entries: {len(overlay_cards)}")

    if args.dry_run:
        print("Dry run complete; no files written.")
        return

    overlay = {
        "meta": db["meta"],
        "pools": overlay_pools,
        "cards": overlay_cards,
        "append": overlay_new,
    }
    OVERLAY_OUT.write_text(json.dumps(overlay, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    CARDS_PATH.write_text(render(db), encoding="utf-8")
    print(f"Wrote {OVERLAY_OUT} and {CARDS_PATH}")


if __name__ == "__main__":
    main()
