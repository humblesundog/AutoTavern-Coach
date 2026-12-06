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
    r"^[DW]\s+(?P<ts>\d{2}:\d{2}:\d{2}\.\d+)\s+(?P<src>GameState|PowerTaskList|ChoiceCardMgr|PowerProcessor)\.(?P<method>\w+)\(\)\s+-\s+(?P<body>.*)$"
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

_CHOICE_HEAD_RE = re.compile(r"^id=(\d+) .*\bChoiceType=(\w+)\b")
_MENU_ENTITY_RE = re.compile(r"\bid=(\d+)\b.*?\bcardId=([^\s\]]*)")
_OPTION_RE = re.compile(r"^option (\d+) type=(\w+) .*?\berror=(\S+)")
_TARGET_RE = re.compile(r"^(target|subOption) (\d+) .*?\berror=(\S+)")


def _menu_entity(body: str) -> dict:
    match = _MENU_ENTITY_RE.search(body)
    if not match:
        return {}
    pos = re.search(r"\bzonePos=(\d+)", body)
    return {"entity_id": int(match[1]), "card_id": match[2], "zone_pos": int(pos[1]) if pos else 0}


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

SUBSET_TAG_TO_RACE = {
    "BACON_SUBSET_MURLOC": "MURLOC",
    "BACON_SUBSET_MURLOCS": "MURLOC",
    "BACON_SUBSET_DEMON": "DEMON",
    "BACON_SUBSET_DEMONS": "DEMON",
    "BACON_SUBSET_MECH": "MECH",
    "BACON_SUBSET_MECHS": "MECH",
    "BACON_SUBSET_ELEMENTAL": "ELEMENTAL",
    "BACON_SUBSET_ELEMENTALS": "ELEMENTAL",
    "BACON_SUBSET_BEAST": "BEAST",
    "BACON_SUBSET_BEASTS": "BEAST",
    "BACON_SUBSET_PIRATE": "PIRATE",
    "BACON_SUBSET_PIRATES": "PIRATE",
    "BACON_SUBSET_DRAGON": "DRAGON",
    "BACON_SUBSET_DRAGONS": "DRAGON",
    "BACON_SUBSET_QUILBOAR": "QUILBOAR",
    "BACON_SUBSET_QUILBOARS": "QUILBOAR",
    "BACON_SUBSET_NAGA": "NAGA",
    "BACON_SUBSET_NAGAS": "NAGA",
    "BACON_SUBSET_UNDEAD": "UNDEAD",
    "BACON_SUBSET_UNDEADS": "UNDEAD",
    "BACON_SUBSET_ABERRATION": "ABERRATION",
    "BACON_SUBSET_ABERRATIONS": "ABERRATION",
}


def _is_nonzero_account(acct: str) -> bool:
    nums = [int(n) for n in re.findall(r"(?:hi|lo)=(\d+)", acct)]
    return any(n != 0 for n in nums)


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
    unplayable: bool = False
    permanent_atk: int | None = None
    permanent_hp: int | None = None
    magnetic_attachments: list[str] = field(default_factory=list)
    temp_enchantments: list[str] = field(default_factory=list)
    mission_progress: int | None = None
    race: str | None = None
    card_type: str | None = None


@dataclass
class OpponentSnapshot:
    player_id: int
    hero_card_id: str = ""
    health: int = 30
    armor: int = 0
    tier: int = 1
    placement: int = 0
    board: list[MinionSnapshot] = field(default_factory=list)
    observed_turn: int | None = None
    observation_source: str | None = None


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
    pending_choice: dict | None = None
    client_options: list[dict] | None = None
    options_id: int | None = None
    lobby_races: list[str] = field(default_factory=list)
    hero_powers: list[dict] = field(default_factory=list)
    live_options_required: bool = False
    upgrade_price: int | None = None
    refresh_price: int | None = None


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
        self._dummy_pids: set[int] = set()
        self._has_explicit_local = False
        self._name_to_eid: dict[str, int] = {}
        self._current_entity_id: int | None = None
        self._game_turn = 0
        self._local_turn = 0
        self._turn = 0
        self._phase = "recruit"
        self._local_pid = 1
        self._turns: list[TurnSnapshot] = []
        self._raw_hash = hashlib.sha1()
        self._combat_opponent_pid = 0
        self._combat_opp_boards: dict[int, list[MinionSnapshot]] = {}
        self._combat_opp_turns: dict[int, int] = {}
        self._choice: dict | None = None
        self._options: list[dict] = []
        self._options_id: int | None = None
        self._options_complete = False
        self._option: dict | None = None
        self._permanent_stats: dict[int, tuple[int, int]] = {}
        self._entity_created_phase: dict[int, str] = {}
        self._hero_power_activations = 0
        self._lobby_subsets: list[str] = []
        self._latest_local_placement = 0
        self._game_completed = False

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

    def decision_marker(self) -> tuple[int, int, str, int] | None:
        """Identify the current completed local request without building a snapshot."""
        if not self._in_game or self._phase == "combat":
            return None
        if self._choice and self._choice["complete"]:
            return (len(self.matches), self._turn, "choice", self._choice["id"])
        if self._options_id is not None and self._options_complete:
            return (len(self.matches), self._turn, "actions", self._options_id)
        return None

    def current_snapshot(self) -> TurnSnapshot | None:
        if not self._in_game or not self._entities:
            return None
        return self._build_snapshot()

    def feed_line(self, raw_line: str) -> None:
        line = raw_line.rstrip("\r\n")
        m = _LINE_PREFIX_RE.match(line)
        if not m:
            return
        method = m.group("method")
        body = m.group("body").strip()
        if self._in_game and method != "DebugPrintOptions" and self._options_id is not None and self._options:
            self._options_complete = True
        if self._in_game and method != "DebugPrintEntityChoices" and self._choice:
            if self._choice["type"] == "MULLIGAN" and self._choice["options"]:
                self._choice["options"].sort(key=lambda option: option["zone_pos"])
                self._choice["complete"] = True
        if self._in_game and m.group("src") == "ChoiceCardMgr":
            if method == "WaitThenShowChoices" and self._choice and body == f'id={self._choice["id"]} BEGIN':
                self._choice["complete"] = True
            return
        if m.group("src") != "GameState":
            return
        if self._in_game and self._read_decision_log(method, body):
            return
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
            if self._game_completed and self.matches:
                tcm = _TAG_CHANGE_RE.match(body)
                if tcm and tcm.group("tag") == "PLAYER_LEADERBOARD_PLACE":
                    eid = _parse_entity_ref(tcm.group("entity"), self._name_to_eid)
                    if eid is not None and self._is_local_hero_or_player(eid):
                        pl = _to_int(tcm.group("val").split(maxsplit=1)[0], 0)
                        if 1 <= pl <= 8:
                            self.matches[-1].final_placement = pl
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
            acct = pm.group("acct").strip()
            self._player_eid_to_pid[eid] = pid
            self._pid_to_eid[pid] = eid
            if _is_nonzero_account(acct):
                if not self._has_explicit_local:
                    self._local_pid = pid
            elif pid >= 8 or "hi=0 lo=0" in acct:
                self._dummy_pids.add(pid)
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
            raw_ent = tcm.group("entity")
            tag = tcm.group("tag")
            val = tcm.group("val")
            eid = _parse_entity_ref(raw_ent, self._name_to_eid)
            if eid is None:
                local_peid = self._pid_to_eid.get(self._local_pid)
                if (
                    local_peid is not None
                    and "#" in raw_ent
                    and not self._name_to_eid
                ):
                    self._name_to_eid[raw_ent] = local_peid
                    eid = local_peid
                elif tag == "BACON_CURRENT_COMBAT_PLAYER_ID":
                    cpid = _to_int(val.split(maxsplit=1)[0], 0)
                    if cpid > 0 and cpid != self._local_pid:
                        self._combat_opponent_pid = cpid
                    return
                else:
                    return
            ent = self._entities.setdefault(eid, {"id": eid, "card_id": "", "tags": {}})
            self._apply_tag(ent, tag, val)
            return

    def _is_local_hero_or_player(self, eid: int) -> bool:
        if self._player_eid_to_pid.get(eid) == self._local_pid:
            return True
        local_peid = self._pid_to_eid.get(self._local_pid)
        if local_peid is not None:
            hero_eid = _to_int(self._entities.get(local_peid, {}).get("tags", {}).get("HERO_ENTITY", "0"))
            if hero_eid > 0 and eid == hero_eid:
                return True
        ent = self._entities.get(eid, {})
        tags = ent.get("tags", {})
        return tags.get("CARDTYPE") == "HERO" and _to_int(tags.get("CONTROLLER", "0")) == self._local_pid and _to_int(tags.get("PLAYER_ID", "0")) == self._local_pid

    def _read_decision_log(self, method: str, body: str) -> bool:
        if method == "DebugPrintOptions":
            if body.startswith("id="):
                self._options_id = _to_int(body[3:].split()[0])
                self._options = []
                self._option = None
                self._options_complete = False
                return True
            match = _OPTION_RE.match(body)
            if match:
                self._option = {
                    "index": int(match[1]), "type": match[2], "error": match[3],
                    **_menu_entity(body), "targets": [], "complex": False,
                }
                self._options.append(self._option)
            elif self._option is not None and (target := _TARGET_RE.match(body)):
                entity = {**_menu_entity(body), "error": target[3]}
                if target[1] == "subOption":
                    self._option["complex"] = True
                    self._option.setdefault("sub_options", []).append({
                        **entity, "index": int(target[2]), "targets": [],
                    })
                else:
                    subjects = self._option.get("sub_options")
                    (subjects[-1] if subjects else self._option)["targets"].append(entity)
            return True
        if method == "DebugPrintEntityChoices":
            if (head := _CHOICE_HEAD_RE.match(body)):
                bounds = re.search(r"CountMin=(\d+) CountMax=(\d+)", body)
                self._choice = {
                    "id": int(head[1]), "type": head[2], "options": [], "complete": False,
                    "count_min": int(bounds[1]) if bounds else None,
                    "count_max": int(bounds[2]) if bounds else None,
                }
                self._options_id = None
            elif self._choice and body.startswith("Source="):
                self._choice["source"] = _menu_entity(body).get("card_id")
            elif self._choice and body.startswith("Entities["):
                entity = _menu_entity(body)
                if entity:
                    self._choice["options"].append(entity)
            return True
        if method in ("SendOption", "SendChoices", "DebugPrintEntitiesChosen"):
            self._options_id = None
            if method != "SendOption" and self._choice and body.startswith(f'id={self._choice["id"]} '):
                self._choice = None
            return True
        return False

    def _record_combat_opp_board(self) -> None:
        if self._combat_opponent_pid <= 0 or not self._dummy_pids:
            return
        if self._combat_opp_turns.get(self._combat_opponent_pid) == self._turn:
            return
        opp_board = [
            self._entity_to_minion(ent)
            for ent in self._entities.values()
            if ent["tags"].get("CARDTYPE") in ("MINION", "BATTLEGROUND_SPELL")
            and ent["tags"].get("ZONE") == "PLAY"
            and _to_int(ent["tags"].get("CONTROLLER", "0")) in self._dummy_pids
        ]
        if opp_board:
            opp_board.sort(key=lambda m: (m.zone_pos, m.entity_id))
            self._combat_opp_boards[self._combat_opponent_pid] = opp_board
            self._combat_opp_turns[self._combat_opponent_pid] = self._turn

    def _snapshot_pre_combat_stats(self) -> None:
        for meid, ment in self._entities.items():
            mtags = ment["tags"]
            if mtags.get("CARDTYPE") == "MINION":
                matk = _to_int(mtags.get("ATK", "0"))
                mhp = max(0, _to_int(mtags.get("HEALTH", "0")) - _to_int(mtags.get("DAMAGE", "0")))
                self._permanent_stats[meid] = (matk, mhp)

    def _apply_tag(self, ent: dict, tag: str, val: str) -> None:
        tag = TAG_ALIASES.get(tag, tag)
        if tag != "BACON_AVAILABLE_RACES":
            val = val.split(maxsplit=1)[0]
        prev_val = ent["tags"].get(tag)
        ent["tags"][tag] = val
        eid = ent["id"]

        if tag in SUBSET_TAG_TO_RACE and val == "1":
            race = SUBSET_TAG_TO_RACE[tag]
            if race not in self._lobby_subsets:
                self._lobby_subsets.append(race)

        is_real_bg = bool(self._dummy_pids)
        local_peid = self._pid_to_eid.get(self._local_pid)

        if tag == "BACON_DUMMY_PLAYER" and val == "1":
            pid = self._player_eid_to_pid.get(eid)
            if pid is not None:
                self._dummy_pids.add(pid)
                if self._game_turn > 0 and self._turn == self._game_turn:
                    self._turn = (self._game_turn + 1) // 2
                    self._phase = "recruit" if self._game_turn % 2 == 1 else "combat"
        elif eid == 1 and tag == "TURN":
            new_turn = _to_int(val, self._game_turn or self._turn)
            if is_real_bg:
                if new_turn > self._game_turn:
                    self._options_id = None
                    self._choice = None
                    self._game_turn = new_turn
                    if new_turn % 2 == 1:
                        recruit_turn = (new_turn + 1) // 2
                        if recruit_turn > self._turn:
                            if self._turn > 0:
                                self._capture_snapshot()
                            self._turn = recruit_turn
                        self._phase = "recruit"
                    else:
                        self._snapshot_pre_combat_stats()
                        if self._turn > 0:
                            self._capture_snapshot()
                        self._phase = "combat"
            else:
                self._game_turn = max(self._game_turn, new_turn)
                if new_turn > self._turn:
                    if self._turn > 0:
                        self._capture_snapshot()
                    self._turn = new_turn
                    self._phase = "recruit"
        elif local_peid is not None and eid == local_peid and tag == "TURN":
            lt = _to_int(val, self._local_turn)
            if lt > self._local_turn:
                self._local_turn = lt
                if is_real_bg and lt > self._turn:
                    if self._turn > 0:
                        self._capture_snapshot()
                    self._turn = lt
                    self._phase = "recruit"
        elif eid == 1 and tag == "STEP":
            if val in ("MAIN_COMBAT", "COMBAT"):
                self._snapshot_pre_combat_stats()
                if self._turn > 0:
                    self._capture_snapshot()
                self._phase = "combat"
            elif val in ("MAIN_START", "MAIN_ACTION") and is_real_bg and self._phase == "combat":
                self._record_combat_opp_board()
                if val == "MAIN_ACTION" and self._turn > 0:
                    self._capture_snapshot()
            elif val in ("MAIN_READY", "MAIN_ACTION") and not (is_real_bg and self._game_turn % 2 == 0):
                self._phase = "recruit"
        elif eid == 1 and tag == "STATE" and val == "COMPLETE":
            self._capture_snapshot()
            self._commit_match()
        elif tag == "LOCAL_PLAYER" and val == "1":
            pid = self._player_eid_to_pid.get(eid)
            if pid is not None:
                self._local_pid = pid
                self._has_explicit_local = True
                self._dummy_pids.discard(pid)
        elif tag == "NEXT_OPPONENT_PLAYER_ID":
            if self._is_local_hero_or_player(eid):
                self._combat_opponent_pid = _to_int(val, 0)
        elif tag == "BACON_CURRENT_COMBAT_PLAYER_ID":
            cpid = _to_int(val, 0)
            if cpid > 0 and cpid != self._local_pid:
                self._combat_opponent_pid = cpid
        elif tag == "PLAYER_LEADERBOARD_PLACE":
            if self._is_local_hero_or_player(eid):
                pl = _to_int(val, 0)
                if 1 <= pl <= 8:
                    self._latest_local_placement = pl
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
            unplayable=tags.get("LITERALLY_UNPLAYABLE") == "1",
            permanent_atk=perm_atk,
            permanent_hp=perm_hp,
            magnetic_attachments=list((magnetic_map or {}).get(eid, [])),
            temp_enchantments=list((temp_ench_map or {}).get(eid, [])),
            mission_progress=int(progress) if "MISSION" in kws and progress.isdecimal() else None,
            race=RACE_ID_MAP.get(race, race) if race else None,
            card_type=tags.get("CARDTYPE"),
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
        hero_powers: list[dict] = []
        magnetic_map: dict[int, list[str]] = {}
        temp_ench_map: dict[int, list[str]] = {}
        button_costs: dict[str, int] = {}

        # First pass: collect ATTACHED enchantments (magnetic vs temporary combat) & local hero power
        for ent in self._entities.values():
            tags = ent["tags"]
            ctype = tags.get("CARDTYPE", "")
            zone = tags.get("ZONE", "")
            ctrl = _to_int(tags.get("CONTROLLER", "0"))
            cid = ent["card_id"] or tags.get("CARD_ID", "")

            if ctype == "GAME_MODE_BUTTON" and zone == "PLAY" and ctrl == local_pid and "COST" in tags:
                button_costs[cid] = max(0, _to_int(tags["COST"]))
            if ctype == "HERO_POWER" and zone == "PLAY" and ctrl == local_pid:
                hero_power_ent = ent
                if cid:
                    power = {"entity_id": ent["id"], "card_id": cid, "exhausted": tags.get("EXHAUSTED") == "1"}
                    if cid == "BG37_HERO_300p":
                        tier = _to_int(tags.get("TAG_SCRIPT_DATA_NUM_1"), 0)
                        if 1 <= tier <= 6:
                            power["discover_tier"] = tier
                    hero_powers.append(power)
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

            if ctype == "HERO":
                hpid = _to_int(tags.get("PLAYER_ID", "0"))
                if hpid > 0:
                    hero_by_pid[hpid] = ent
                elif zone == "PLAY" and ctrl > 0:
                    hero_by_pid.setdefault(ctrl, ent)
            elif ctype in ("BATTLEGROUND_TRINKET", "TRINKET") and zone == "PLAY" and ctrl == local_pid:
                if cid:
                    trinkets.append(cid)
            elif ctype in ("MINION", "BATTLEGROUND_SPELL", "SPELL"):
                if zone == "PLAY" and ctrl == local_pid:
                    board.append(self._entity_to_minion(ent, magnetic_map, temp_ench_map))
                elif zone == "HAND" and ctrl == local_pid:
                    hand.append(self._entity_to_minion(ent, magnetic_map, temp_ench_map))
                elif zone == "TAVERN" or (zone == "PLAY" and tags.get("IS_SHOP_OFFER") == "1"):
                    shop.append(self._entity_to_minion(ent, magnetic_map, temp_ench_map))
                elif zone == "PLAY" and ctrl != local_pid and ctrl > 0:
                    if ctrl in self._dummy_pids or ctrl == 99:
                        if self._phase == "combat" and self._dummy_pids and self._combat_opponent_pid > 0:
                            opp_boards.setdefault(self._combat_opponent_pid, []).append(
                                self._entity_to_minion(ent, magnetic_map, temp_ench_map)
                            )
                        else:
                            shop.append(self._entity_to_minion(ent, magnetic_map, temp_ench_map))
                    else:
                        opp_boards.setdefault(ctrl, []).append(
                            self._entity_to_minion(ent, magnetic_map, temp_ench_map)
                        )

        board.sort(key=lambda m: (m.zone_pos, m.entity_id))
        hand.sort(key=lambda m: (m.zone_pos, m.entity_id))
        shop.sort(key=lambda m: (m.zone_pos, m.entity_id))
        for ob_list in opp_boards.values():
            ob_list.sort(key=lambda m: (m.zone_pos, m.entity_id))

        hero_eid_ref = _to_int(local_ptags.get("HERO_ENTITY", "0"))
        my_hero = self._entities.get(hero_eid_ref, {}) if hero_eid_ref > 0 else {}
        if not my_hero or my_hero.get("card_id") == "TB_BaconShop_HERO_PH":
            my_hero = hero_by_pid.get(local_pid, my_hero)
        my_htags = my_hero.get("tags", {})
        my_hp = _to_int(my_htags.get("HEALTH", "30"), 30) - _to_int(my_htags.get("DAMAGE", "0"))
        my_armor = _to_int(my_htags.get("ARMOR", "0"))
        my_tier = max(1, _to_int(my_htags.get("PLAYER_TECH_LEVEL") or local_ptags.get("PLAYER_TECH_LEVEL"), 1))
        my_next_opp = _to_int(
            my_htags.get("NEXT_OPPONENT_PLAYER_ID") or local_ptags.get("NEXT_OPPONENT_PLAYER_ID"),
            self._combat_opponent_pid,
        )
        next_opp_out = (
            my_next_opp
            if (self._phase == "recruit" and my_next_opp > 0 and my_next_opp != local_pid)
            else self._combat_opponent_pid
        )

        opp_pids = sorted(
            {pid for pid in hero_by_pid if pid != local_pid and pid not in self._dummy_pids}
            | {pid for pid in self._pid_to_eid if pid != local_pid and pid not in self._dummy_pids}
        )
        opponents: list[OpponentSnapshot] = []
        for pid in opp_pids:
            peid = self._pid_to_eid.get(pid)
            ptags = self._entities.get(peid, {}).get("tags", {}) if peid else {}
            hent = hero_by_pid.get(pid, {})
            htags = hent.get("tags", {})
            live_board = opp_boards.get(pid, [])
            recorded = self._combat_opp_boards.get(pid)
            observed_turn = self._combat_opp_turns.get(pid)
            observation_source = "combat_log" if recorded else None
            board_observation = recorded or live_board
            if live_board and recorded is None and not self._dummy_pids:
                observed_turn = max(1, self._turn)
                observation_source = "visible_entities"
            opponents.append(
                OpponentSnapshot(
                    player_id=pid,
                    hero_card_id=hent.get("card_id", ""),
                    health=_to_int(htags.get("HEALTH", "30"), 30) - _to_int(htags.get("DAMAGE", "0")),
                    armor=_to_int(htags.get("ARMOR", "0")),
                    tier=max(1, _to_int(htags.get("PLAYER_TECH_LEVEL") or ptags.get("PLAYER_TECH_LEVEL"), 1)),
                    placement=_to_int(htags.get("PLAYER_LEADERBOARD_PLACE") or ptags.get("PLAYER_LEADERBOARD_PLACE"), 0),
                    board=board_observation,
                    observed_turn=observed_turn,
                    observation_source=observation_source,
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

        choice = self._choice or {}
        timewarp_choice = choice.get("source") in ("BG34_BlackMarket", "BG37_HERO_301p")
        hero_choice = choice.get("type") == "MULLIGAN" and bool(self._dummy_pids)
        phase = "timewarp" if timewarp_choice else "hero_select" if hero_choice else self._phase
        gold = max(
            0,
            _to_int(local_ptags.get("RESOURCES", "3"), 3)
            + _to_int(local_ptags.get("TEMP_RESOURCES", "0"))
            - _to_int(local_ptags.get("RESOURCES_USED", "0")),
        )
        chronum = _to_int(local_ptags.get("CHRONUM", "0"))
        if timewarp_choice and "RESOURCES" in local_ptags:
            chronum = chronum or gold
        return TurnSnapshot(
            turn=max(1, self._turn),
            phase=phase,
            gold=0 if timewarp_choice else gold,
            tier=my_tier,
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
            next_opponent_id=next_opp_out,
            opponents=opponents,
            chronum=chronum,
            pending_choice=self._choice,
            client_options=self._options if self._options_id is not None and self._options_complete else None,
            options_id=self._options_id,
            lobby_races=_parse_lobby_races(game_tags) or list(self._lobby_subsets),
            hero_powers=hero_powers,
            live_options_required=bool(self._dummy_pids or self._choice or self._options_id is not None),
            upgrade_price=button_costs.get(f"TB_BaconShopTechUp{my_tier + 1:02}_Button"),
            refresh_price=button_costs.get("TB_BaconShop_8p_Reroll_Button"),
            in_timewarp=(
                timewarp_choice or local_ptags.get("BACON_IN_TIMEWARP") == "1"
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

    def _is_battlegrounds_match(self) -> bool:
        for ent in self._entities.values():
            for k in ent["tags"]:
                if k == "PLAYER_TECH_LEVEL" or k.startswith("BACON_"):
                    return True
        return False

    def _commit_match(self) -> None:
        if not self._is_battlegrounds_match():
            self._in_game = False
            self._game_completed = False
            return
        local_peid = self._pid_to_eid.get(self._local_pid)
        ptags = self._entities.get(local_peid, {}).get("tags", {}) if local_peid else {}
        hero_eid = _to_int(ptags.get("HERO_ENTITY", "0"))
        htags = self._entities.get(hero_eid, {}).get("tags", {}) if hero_eid > 0 else {}
        placement = (
            _to_int(ptags.get("PLAYER_LEADERBOARD_PLACE", "0"))
            or _to_int(htags.get("PLAYER_LEADERBOARD_PLACE", "0"))
            or self._latest_local_placement
        )
        local_hero = self._turns[-1].hero_card_id if self._turns else ""
        match_id = self._raw_hash.hexdigest()[:16]
        game_tags = self._entities.get(1, {}).get("tags", {})
        lobby_races = _parse_lobby_races(game_tags) or list(self._lobby_subsets)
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
        self._game_completed = True


def parse_power_log_file(
    path: str | Path,
    patch_version: str = "37.2",
    mmr_estimate: int = 0,
) -> list[ParsedMatch]:
    parser = PowerLogParser(patch_version=patch_version, mmr_estimate=mmr_estimate)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        parser.feed_lines(f)
    return parser.finalize()
