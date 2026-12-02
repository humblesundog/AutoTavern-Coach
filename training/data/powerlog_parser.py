"""Hearthstone Battlegrounds Power.log parser (offline batch & streaming incremental).

Parses official client GameState/PowerTaskList lines (CREATE_GAME, FULL_ENTITY,
SHOW_ENTITY, TAG_CHANGE) without memory injection or external APIs.
Gracefully tolerates unknown/new-patch CardIDs by preserving raw IDs and tags.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

_LINE_PREFIX_RE = re.compile(
    r"^[DW]\s+(?P<ts>\d{2}:\d{2}:\d{2}\.\d+)\s+(?P<src>GameState|PowerTaskList)\.\w+\(\)\s+-\s+(?P<body>.*)$"
)
_CREATE_GAME_RE = re.compile(r"^CREATE_GAME\b")
_PLAYER_HDR_RE = re.compile(
    r"^Player\s+EntityID=(?P<eid>\d+)\s+PlayerID=(?P<pid>\d+)\s+GameAccountId=(?P<acct>.*)$"
)
_FULL_ENTITY_RE = re.compile(
    r"^FULL_ENTITY\s+-\s+(?:Creating|Updating)\s+(?:ID=(?P<id1>\d+)|\[.*?id=(?P<id2>\d+).*?\])\s+CardID=(?P<card>\S*)"
)
_SHOW_ENTITY_RE = re.compile(
    r"^SHOW_ENTITY\s+-\s+Updating\s+Entity=(?:(?P<id1>\d+)|\[.*?id=(?P<id2>\d+).*?\])\s+CardID=(?P<card>\S*)"
)
_TAG_VALUE_RE = r"(?P<val>\S.*)"
_TAG_LINE_RE = re.compile(r"^tag=(?P<tag>[A-Z0-9_]+)\s+value=" + _TAG_VALUE_RE)
_TAG_CHANGE_RE = re.compile(
    r"^TAG_CHANGE\s+Entity=(?P<entity>\[.*?\]|\S+)\s+tag=(?P<tag>[A-Z0-9_]+)\s+value=" + _TAG_VALUE_RE
)
_ENTITY_ID_IN_BRACKET_RE = re.compile(r"\bid=(\d+)\b")

KEYWORD_TAGS = (
    "TAUNT",
    "DIVINE_SHIELD",
    "POISONOUS",
    "VENOMOUS",
    "WINDFURY",
    "MEGA_WINDFURY",
    "REBORN",
    "STEALTH",
    "DEATHRATTLE",
    "BATTLECRY",
    "MAGNETIC",
    "CLEAVE",
    "RESILIENT",
    "MISSION",
)

TAG_ALIASES = {
    "KEYWORD_RESILIENT": "RESILIENT",
    "BACON_MISSION": "MISSION",
    "4607": "MISSION",
    "BACON_CHRONUM": "CHRONUM",
    "BACON_TIMEWARP_ACTIVE": "BACON_IN_TIMEWARP",
}

RACE_ID_MAP = {
    "14": "MURLOC",
    "15": "DEMON",
    "17": "MECH",
    "18": "ELEMENTAL",
    "20": "BEAST",
    "23": "PIRATE",
    "24": "DRAGON",
    "26": "ALL",
    "43": "QUILBOAR",
    "92": "NAGA",
    "11": "UNDEAD",
    "126": "ABERRATION",
}


def _parse_lobby_races(tags: dict[str, str]) -> list[str]:
    ignore = {"", "0", "INVALID", "NONE"}
    races: list[str] = []
    raw = tags.get("BACON_AVAILABLE_RACES", "").strip()
    if raw:
        for tok in re.split(r"[,;|/\s]+", raw):
            t = tok.strip().upper()
            if t in ignore:
                continue
            mapped = RACE_ID_MAP.get(t, t)
            if mapped not in races:
                races.append(mapped)
    for k, v in sorted(tags.items()):
        if k.startswith("BACON_AVAILABLE_RACE_") and v.strip():
            t = v.strip().upper()
            if t in ignore:
                continue
            mapped = RACE_ID_MAP.get(t, t)
            if mapped not in races:
                races.append(mapped)
    return races


@dataclass
class MinionSnapshot:
    entity_id: int
    card_id: str
    atk: int = 0
    hp: int = 0
    golden: bool = False
    tier: int = 1
    zone_pos: int = 0
    keywords: list[str] = field(default_factory=list)
    permanent_atk: int | None = None
    permanent_hp: int | None = None
    magnetic_attachments: list[str] = field(default_factory=list)
    temp_enchantments: list[str] = field(default_factory=list)
    mission_progress: int | None = None
    race: str | None = None


@dataclass
class OpponentSnapshot:
    player_id: int
    hero_card_id: str = ""
    health: int = 30
    armor: int = 0
    tier: int = 1
    placement: int = 0
    board: list[MinionSnapshot] = field(default_factory=list)


@dataclass
class TurnSnapshot:
    turn: int
    phase: str  # "recruit" | "combat"
    gold: int = 0
    tier: int = 1
    health: int = 30
    armor: int = 0
    hero_card_id: str = ""
    board: list[MinionSnapshot] = field(default_factory=list)
    hand: list[MinionSnapshot] = field(default_factory=list)
    shop: list[MinionSnapshot] = field(default_factory=list)
    trinkets: list[str] = field(default_factory=list)
    hero_power_card_id: str = ""
    hero_power_exhausted: bool = False
    hero_power_activations: int = 0
    next_opponent_id: int = 0
    opponents: list[OpponentSnapshot] = field(default_factory=list)
    chronum: int = 0
    in_timewarp: bool = False


@dataclass
class ParsedMatch:
    match_id: str
    patch_version: str = "unknown"
    mmr_estimate: int = 0
    local_player_id: int = 1
    local_hero: str = ""
    final_placement: int = 0
    lobby_races: list[str] = field(default_factory=list)
    turns: list[TurnSnapshot] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _to_int(v: str, default: int = 0) -> int:
    try:
        return int(v)
    except (ValueError, TypeError):
        return default


def _parse_entity_ref(raw: str, name_to_eid: dict[str, int]) -> int | None:
    if raw.isdigit():
        return int(raw)
    if raw == "GameEntity":
        return 1
    m = _ENTITY_ID_IN_BRACKET_RE.search(raw)
    if m:
        return int(m.group(1))
    return name_to_eid.get(raw)


class PowerLogParser:
    """Stateful streaming parser for Hearthstone Battlegrounds Power.log."""

    def __init__(self, patch_version: str = "37.2", mmr_estimate: int = 0):
        self.patch_version = patch_version
        self.mmr_estimate = mmr_estimate
        self.matches: list[ParsedMatch] = []
        self._reset_game()

    def _reset_game(self) -> None:
        self._in_game = False
        self._entities: dict[int, dict] = {}
        self._player_eid_to_pid: dict[int, int] = {}
        self._pid_to_eid: dict[int, int] = {}
        self._name_to_eid: dict[str, int] = {}
        self._current_entity_id: int | None = None
        self._turn = 0
        self._phase = "recruit"
        self._local_pid = 1
        self._turns: list[TurnSnapshot] = []
        self._raw_hash = hashlib.sha1()
        self._combat_opponent_pid = 0
        self._permanent_stats: dict[int, tuple[int, int]] = {}
        self._entity_created_phase: dict[int, str] = {}
        self._hero_power_activations = 0

    def feed_lines(self, lines: Iterable[str]) -> list[ParsedMatch]:
        """Feed log lines incrementally; returns any newly completed matches."""
        completed_before = len(self.matches)
        for line in lines:
            self.feed_line(line)
        return self.matches[completed_before:]

    def finalize(self) -> list[ParsedMatch]:
        """Flush an in-progress match at EOF (useful for partial logs or live snapshots)."""
        if self._in_game and self._entities:
            self._capture_snapshot()
            self._commit_match()
        return self.matches

    def current_snapshot(self) -> TurnSnapshot | None:
        if not self._in_game or not self._entities:
            return None
        return self._build_snapshot()

    def feed_line(self, raw_line: str) -> None:
        line = raw_line.rstrip("\r\n")
        m = _LINE_PREFIX_RE.match(line)
        if not m:
            return
        if m.group("src") != "GameState":
            return
        body = m.group("body").strip()
        if not body:
            return

        if _CREATE_GAME_RE.match(body):
            if self._in_game and self._entities:
                self._capture_snapshot()
                self._commit_match()
            self._reset_game()
            self._in_game = True
            self._entities[1] = {"id": 1, "card_id": "", "tags": {}}
            self._current_entity_id = 1
            self._raw_hash.update(line.encode("utf-8", errors="ignore"))
            return

        if not self._in_game:
            return

        self._raw_hash.update(body.encode("utf-8", errors="ignore"))

        # Indented tag under current entity
        tm = _TAG_LINE_RE.match(body)
        if tm and self._current_entity_id is not None:
            ent = self._entities.setdefault(
                self._current_entity_id, {"id": self._current_entity_id, "card_id": "", "tags": {}}
            )
            self._apply_tag(ent, tm.group("tag"), tm.group("val"))
            return

        pm = _PLAYER_HDR_RE.match(body)
        if pm:
            eid = int(pm.group("eid"))
            pid = int(pm.group("pid"))
            self._player_eid_to_pid[eid] = pid
            self._pid_to_eid[pid] = eid
            self._entities.setdefault(eid, {"id": eid, "card_id": "", "tags": {"PLAYER_ID": str(pid)}})
            self._current_entity_id = eid
            return

        fm = _FULL_ENTITY_RE.match(body)
        if fm:
            eid = int(fm.group("id1") or fm.group("id2"))
            cid = fm.group("card") or ""
            is_new = eid not in self._entities
            ent = self._entities.setdefault(eid, {"id": eid, "card_id": cid, "tags": {}})
            if is_new:
                self._entity_created_phase[eid] = self._phase
            if cid:
                ent["card_id"] = cid
            self._current_entity_id = eid
            return

        sm = _SHOW_ENTITY_RE.match(body)
        if sm:
            eid = int(sm.group("id1") or sm.group("id2"))
            cid = sm.group("card") or ""
            ent = self._entities.setdefault(eid, {"id": eid, "card_id": cid, "tags": {}})
            if cid:
                ent["card_id"] = cid
            self._current_entity_id = eid
            return

        tcm = _TAG_CHANGE_RE.match(body)
        if tcm:
            self._current_entity_id = None
            eid = _parse_entity_ref(tcm.group("entity"), self._name_to_eid)
            if eid is None:
                return
            ent = self._entities.setdefault(eid, {"id": eid, "card_id": "", "tags": {}})
            self._apply_tag(ent, tcm.group("tag"), tcm.group("val"))
            return

    def _apply_tag(self, ent: dict, tag: str, val: str) -> None:
        tag = TAG_ALIASES.get(tag, tag)
        if tag != "BACON_AVAILABLE_RACES":
            val = val.split(maxsplit=1)[0]
        prev_val = ent["tags"].get(tag)
        ent["tags"][tag] = val
        eid = ent["id"]

        if eid == 1 and tag == "TURN":
            new_turn = _to_int(val, self._turn)
            if new_turn > self._turn:
                if self._turn > 0:
                    self._capture_snapshot()
                self._turn = new_turn
                self._phase = "recruit"
        elif eid == 1 and tag == "STEP":
            if val in ("MAIN_COMBAT", "COMBAT"):
                # Snapshot all minions' pre-combat permanent stats before transitioning to combat
                for meid, ment in self._entities.items():
                    mtags = ment["tags"]
                    if mtags.get("CARDTYPE") == "MINION":
                        matk = _to_int(mtags.get("ATK", "0"))
                        mhp = max(0, _to_int(mtags.get("HEALTH", "0")) - _to_int(mtags.get("DAMAGE", "0")))
                        self._permanent_stats[meid] = (matk, mhp)
                if self._turn > 0:
                    self._capture_snapshot()
                self._phase = "combat"
            elif val in ("MAIN_READY", "MAIN_ACTION"):
                self._phase = "recruit"
        elif eid == 1 and tag == "STATE" and val == "COMPLETE":
            self._capture_snapshot()
            self._commit_match()
        elif tag == "LOCAL_PLAYER" and val == "1":
            pid = self._player_eid_to_pid.get(eid)
            if pid is not None:
                self._local_pid = pid
        elif tag == "NEXT_OPPONENT_PLAYER_ID":
            if self._player_eid_to_pid.get(eid) == self._local_pid:
                self._combat_opponent_pid = _to_int(val, 0)
        elif tag == "BACON_HERO_POWER_ACTIVATED":
            ctrl = _to_int(ent["tags"].get("CONTROLLER", "0"))
            if ctrl == self._local_pid or self._player_eid_to_pid.get(eid) == self._local_pid:
                self._hero_power_activations = max(self._hero_power_activations, _to_int(val, 0))
        elif tag == "EXHAUSTED" and val == "1" and prev_val != "1":
            if (
                ent["tags"].get("CARDTYPE") == "HERO_POWER"
                and _to_int(ent["tags"].get("CONTROLLER", "0")) == self._local_pid
            ):
                self._hero_power_activations += 1

        if self._phase == "recruit" and tag in ("ATK", "HEALTH", "DAMAGE", "CARDTYPE"):
            if ent["tags"].get("CARDTYPE") == "MINION":
                atk = _to_int(ent["tags"].get("ATK", "0"))
                hp = max(0, _to_int(ent["tags"].get("HEALTH", "0")) - _to_int(ent["tags"].get("DAMAGE", "0")))
                self._permanent_stats[eid] = (atk, hp)

    def _entity_to_minion(
        self,
        ent: dict,
        magnetic_map: dict[int, list[str]] | None = None,
        temp_ench_map: dict[int, list[str]] | None = None,
    ) -> MinionSnapshot:
        tags = ent["tags"]
        eid = ent["id"]
        kws = [k for k in KEYWORD_TAGS if tags.get(k) == "1"]
        atk = _to_int(tags.get("ATK", "0"))
        hp = max(0, _to_int(tags.get("HEALTH", "0")) - _to_int(tags.get("DAMAGE", "0")))
        perm_atk, perm_hp = self._permanent_stats.get(eid, (atk, hp))
        race = tags.get("CARDRACE")
        progress = tags.get("TAG_SCRIPT_DATA_NUM_1", "")
        return MinionSnapshot(
            entity_id=eid,
            card_id=ent["card_id"] or tags.get("CARD_ID", ""),
            atk=atk,
            hp=hp,
            golden=tags.get("PREMIUM") == "1" or ent["card_id"].endswith("_G"),
            tier=max(1, _to_int(tags.get("TECH_LEVEL", "1"), 1)),
            zone_pos=_to_int(tags.get("ZONE_POSITION", "0")),
            keywords=kws,
            permanent_atk=perm_atk,
            permanent_hp=perm_hp,
            magnetic_attachments=list((magnetic_map or {}).get(eid, [])),
            temp_enchantments=list((temp_ench_map or {}).get(eid, [])),
            mission_progress=int(progress) if "MISSION" in kws and progress.isdecimal() else None,
            race=RACE_ID_MAP.get(race, race) if race else None,
        )

    def _build_snapshot(self) -> TurnSnapshot:
        local_pid = self._local_pid
        local_peid = self._pid_to_eid.get(local_pid)
        local_ptags = self._entities.get(local_peid, {}).get("tags", {}) if local_peid else {}
        game_tags = self._entities.get(1, {}).get("tags", {})

        board: list[MinionSnapshot] = []
        hand: list[MinionSnapshot] = []
        shop: list[MinionSnapshot] = []
        trinkets: list[str] = []
        opp_boards: dict[int, list[MinionSnapshot]] = {}
        hero_by_pid: dict[int, dict] = {}
        hero_power_ent: dict | None = None
        magnetic_map: dict[int, list[str]] = {}
        temp_ench_map: dict[int, list[str]] = {}

        # First pass: collect ATTACHED enchantments (magnetic vs temporary combat) & local hero power
        for ent in self._entities.values():
            tags = ent["tags"]
            ctype = tags.get("CARDTYPE", "")
            zone = tags.get("ZONE", "")
            ctrl = _to_int(tags.get("CONTROLLER", "0"))
            cid = ent["card_id"] or tags.get("CARD_ID", "")

            if ctype == "HERO_POWER" and zone == "PLAY" and ctrl == local_pid:
                hero_power_ent = ent
            attached_to = _to_int(tags.get("ATTACHED", "0"))
            if attached_to > 0 and zone in ("PLAY", ""):
                is_temp = (
                    tags.get("COMBAT_ONLY") == "1"
                    or tags.get("ONE_TURN_EFFECT") == "1"
                    or self._entity_created_phase.get(ent["id"]) == "combat"
                )
                is_mag = (
                    tags.get("MAGNETIC") == "1"
                    or tags.get("BACON_MAGNETIC_ATTACHMENT") == "1"
                    or "MAGNET" in cid.upper()
                )
                if is_temp:
                    if cid and self._phase == "combat":
                        temp_ench_map.setdefault(attached_to, []).append(cid)
                elif is_mag:
                    if cid:
                        magnetic_map.setdefault(attached_to, []).append(cid)

        for ent in self._entities.values():
            tags = ent["tags"]
            ctype = tags.get("CARDTYPE", "")
            zone = tags.get("ZONE", "")
            ctrl = _to_int(tags.get("CONTROLLER", "0"))
            cid = ent["card_id"]

            if ctype == "HERO" and zone == "PLAY" and ctrl > 0:
                hero_by_pid[ctrl] = ent
            elif ctype in ("BATTLEGROUND_TRINKET", "TRINKET") and zone == "PLAY" and ctrl == local_pid:
                if cid:
                    trinkets.append(cid)
            elif ctype in ("MINION", "BATTLEGROUND_SPELL", "SPELL"):
                if zone == "PLAY" and ctrl == local_pid:
                    board.append(self._entity_to_minion(ent, magnetic_map, temp_ench_map))
                elif zone == "HAND" and ctrl == local_pid:
                    hand.append(self._entity_to_minion(ent, magnetic_map, temp_ench_map))
                elif zone == "PLAY" and ctrl != local_pid and ctrl > 0:
                    # Distinguish tavern shop (Bob/BaconShop controller=0 or shop tag) vs opponent board
                    if tags.get("IS_SHOP_OFFER") == "1" or ctrl == 99:
                        shop.append(self._entity_to_minion(ent, magnetic_map, temp_ench_map))
                    else:
                        opp_boards.setdefault(ctrl, []).append(self._entity_to_minion(ent, magnetic_map, temp_ench_map))
                elif zone == "TAVERN" or (zone == "PLAY" and tags.get("IS_SHOP_OFFER") == "1"):
                    shop.append(self._entity_to_minion(ent, magnetic_map, temp_ench_map))

        board.sort(key=lambda m: (m.zone_pos, m.entity_id))
        hand.sort(key=lambda m: (m.zone_pos, m.entity_id))
        shop.sort(key=lambda m: (m.zone_pos, m.entity_id))

        my_hero = hero_by_pid.get(local_pid, {})
        my_htags = my_hero.get("tags", {})
        my_hp = _to_int(my_htags.get("HEALTH", "30"), 30) - _to_int(my_htags.get("DAMAGE", "0"))
        my_armor = _to_int(my_htags.get("ARMOR", "0"))

        opponents: list[OpponentSnapshot] = []
        for pid, peid in sorted(self._pid_to_eid.items()):
            if pid == local_pid:
                continue
            ptags = self._entities.get(peid, {}).get("tags", {})
            hent = hero_by_pid.get(pid, {})
            htags = hent.get("tags", {})
            ob = sorted(opp_boards.get(pid, []), key=lambda m: (m.zone_pos, m.entity_id))
            opponents.append(
                OpponentSnapshot(
                    player_id=pid,
                    hero_card_id=hent.get("card_id", ""),
                    health=_to_int(htags.get("HEALTH", "30"), 30) - _to_int(htags.get("DAMAGE", "0")),
                    armor=_to_int(htags.get("ARMOR", "0")),
                    tier=max(1, _to_int(ptags.get("PLAYER_TECH_LEVEL", "1"), 1)),
                    placement=_to_int(ptags.get("PLAYER_LEADERBOARD_PLACE", "0")),
                    board=ob,
                )
            )

        hp_tags = hero_power_ent.get("tags", {}) if hero_power_ent else {}
        hp_card_id = hero_power_ent.get("card_id", "") if hero_power_ent else ""
        hp_exhausted = hp_tags.get("EXHAUSTED") == "1"
        hp_activations = max(
            self._hero_power_activations,
            _to_int(hp_tags.get("BACON_HERO_POWER_ACTIVATED", "0")),
            _to_int(local_ptags.get("BACON_HERO_POWER_ACTIVATED", "0")),
        )

        return TurnSnapshot(
            turn=max(1, self._turn),
            phase=self._phase,
            gold=_to_int(local_ptags.get("RESOURCES", "3"), 3)
            - _to_int(local_ptags.get("RESOURCES_USED", "0")),
            tier=max(1, _to_int(local_ptags.get("PLAYER_TECH_LEVEL", "1"), 1)),
            health=my_hp,
            armor=my_armor,
            hero_card_id=my_hero.get("card_id", ""),
            board=board,
            hand=hand,
            shop=shop,
            trinkets=trinkets,
            hero_power_card_id=hp_card_id,
            hero_power_exhausted=hp_exhausted,
            hero_power_activations=hp_activations,
            next_opponent_id=self._combat_opponent_pid,
            opponents=opponents,
            chronum=_to_int(local_ptags.get("CHRONUM", "0")),
            in_timewarp=(
                local_ptags.get("BACON_IN_TIMEWARP") == "1"
                or game_tags.get("BACON_IN_TIMEWARP") == "1"
            ),
        )

    def _capture_snapshot(self) -> None:
        if self._turn <= 0:
            return
        snap = self._build_snapshot()
        # Deduplicate same (turn, phase) by replacing with latest state
        if self._turns and self._turns[-1].turn == snap.turn and self._turns[-1].phase == snap.phase:
            self._turns[-1] = snap
        else:
            self._turns.append(snap)

    def _commit_match(self) -> None:
        local_peid = self._pid_to_eid.get(self._local_pid)
        ptags = self._entities.get(local_peid, {}).get("tags", {}) if local_peid else {}
        placement = _to_int(ptags.get("PLAYER_LEADERBOARD_PLACE", "0"))
        local_hero = self._turns[-1].hero_card_id if self._turns else ""
        match_id = self._raw_hash.hexdigest()[:16]
        game_tags = self._entities.get(1, {}).get("tags", {})
        lobby_races = _parse_lobby_races(game_tags)
        self.matches.append(
            ParsedMatch(
                match_id=match_id,
                patch_version=self.patch_version,
                mmr_estimate=self.mmr_estimate,
                local_player_id=self._local_pid,
                local_hero=local_hero,
                final_placement=placement,
                lobby_races=lobby_races,
                turns=list(self._turns),
            )
        )
        self._in_game = False


def parse_power_log_file(
    path: str | Path,
    patch_version: str = "37.2",
    mmr_estimate: int = 0,
) -> list[ParsedMatch]:
    parser = PowerLogParser(patch_version=patch_version, mmr_estimate=mmr_estimate)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        parser.feed_lines(f)
    return parser.finalize()
