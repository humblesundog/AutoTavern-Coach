import json
from dataclasses import asdict
from pathlib import Path

import taverngym

from training.coach.advisor import snapshot_to_game
from training.data.log_watcher import resolve_latest_power_log
from training.data.powerlog_parser import PowerLogParser


def _gs(body: str) -> str:
    return f"D 21:46:13.0000000 GameState.DebugPrintPower() - {body}\n"


def _ptl(body: str) -> str:
    return f"D 21:46:13.0000000 PowerTaskList.DebugPrintPower() - {body}\n"


def test_logged_vanessa_power_discovers_the_current_tier():
    parser = PowerLogParser()
    parser.feed_lines(map(_gs, [
        "CREATE_GAME",
        "GameEntity EntityID=1",
        "    tag=CARDTYPE value=GAME",
        "Player EntityID=5 PlayerID=1 GameAccountId=[hi=0 lo=1]",
        "    tag=CARDTYPE value=PLAYER",
        "    tag=RESOURCES value=7",
        "FULL_ENTITY - Creating ID=42 CardID=BG37_HERO_300p",
        "    tag=CARDTYPE value=HERO_POWER",
        "    tag=CONTROLLER value=1",
        "    tag=ZONE value=PLAY",
        "TAG_CHANGE Entity=GameEntity tag=TURN value=5",
        "TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION",
        "TAG_CHANGE Entity=42 tag=TAG_SCRIPT_DATA_NUM_1 value=3",
    ]))
    snapshot = parser.current_snapshot()
    assert snapshot is not None
    assert snapshot.hero_powers[0]["discover_tier"] == 3

    game = snapshot_to_game(asdict(snapshot))
    action = dict(taverngym.layout())["A_HERO_POWER"]
    assert game.legal_mask(0)[action]
    game.step(0, action)
    options = json.loads(game.view(0))["me"]["pending"]["options"]
    assert len(options) == 3
    assert {option["tier"] for option in options} == {3}

    parser.feed_line(_gs("TAG_CHANGE Entity=42 tag=TAG_SCRIPT_DATA_NUM_1 value=1"))
    game = snapshot_to_game(asdict(parser.current_snapshot()))
    game.step(0, action)
    assert {o["tier"] for o in json.loads(game.view(0))["me"]["pending"]["options"]} == {1}


def test_real_bg_client_parser_handles_rotating_pids_bob_shop_and_late_placement():
    parser = PowerLogParser(patch_version="37.2.0.258741")
    lines = [
        _gs("CREATE_GAME"),
        _gs("    GameEntity EntityID=1"),
        _gs("        tag=CARDTYPE value=GAME"),
        _gs("    Player EntityID=5 PlayerID=2 GameAccountId=[hi=144115211015832391 lo=130388939]"),
        _gs("        tag=CONTROLLER value=2"),
        _gs("        tag=CARDTYPE value=PLAYER"),
        _gs("        tag=PLAYER_ID value=2"),
        _gs("        tag=HERO_ENTITY value=25"),
        _gs("    Player EntityID=6 PlayerID=10 GameAccountId=[hi=0 lo=0]"),
        _gs("        tag=CONTROLLER value=10"),
        _gs("        tag=CARDTYPE value=PLAYER"),
        _gs("        tag=PLAYER_ID value=10"),
        _gs("        tag=BACON_DUMMY_PLAYER value=1"),
        # PowerTaskList duplicates should be ignored
        _ptl("CREATE_GAME"),
        _gs("FULL_ENTITY - Creating ID=82 CardID=TB_BaconShop_HERO_43_SKIN_C"),
        _gs("    tag=CARDTYPE value=HERO"),
        _gs("    tag=CONTROLLER value=2"),
        _gs("    tag=PLAYER_ID value=2"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("    tag=HEALTH value=30"),
        _gs("    tag=ARMOR value=7"),
        _gs("    tag=PLAYER_TECH_LEVEL value=3"),
        _gs("FULL_ENTITY - Creating ID=183 CardID=BG37_HERO_301"),
        _gs("    tag=CARDTYPE value=HERO"),
        _gs("    tag=CONTROLLER value=10"),
        _gs("    tag=PLAYER_ID value=5"),
        _gs("    tag=ZONE value=SETASIDE"),
        _gs("    tag=HEALTH value=30"),
        _gs("    tag=PLAYER_TECH_LEVEL value=3"),
        _gs("    tag=PLAYER_LEADERBOARD_PLACE value=2"),
        _gs("TAG_CHANGE Entity=TestPlayer#5500 tag=HERO_ENTITY value=82"),
        _gs("TAG_CHANGE Entity=TestPlayer#5500 tag=TURN value=1"),
        _gs("TAG_CHANGE Entity=GameEntity tag=TURN value=1"),
        _gs("TAG_CHANGE Entity=TestPlayer#5500 tag=RESOURCES value=5"),
        _gs("TAG_CHANGE Entity=TestPlayer#5500 tag=RESOURCES_USED value=2"),
        _gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION"),
        _gs("TAG_CHANGE Entity=[entityName=摩洛克 id=82 zone=PLAY cardId=TB_BaconShop_HERO_43_SKIN_C player=2] tag=NEXT_OPPONENT_PLAYER_ID value=5"),
        _gs("TAG_CHANGE Entity=[entityName=摩洛克 id=82 zone=PLAY cardId=TB_BaconShop_HERO_43_SKIN_C player=2] tag=DAMAGE value=5"),
        # Opponent hero bare name must NOT overwrite local HERO_ENTITY or local_peid
        _gs("TAG_CHANGE Entity=伊特努丝 tag=RESOURCES value=9"),
        _gs("TAG_CHANGE Entity=伊特努丝 tag=HERO_ENTITY value=183"),
        _gs("FULL_ENTITY - Creating ID=301 CardID=BG_CFM_315"),
        _gs("    tag=CARDTYPE value=MINION"),
        _gs("    tag=CONTROLLER value=2"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("    tag=ATK value=2"),
        _gs("    tag=HEALTH value=2"),
        _gs("    tag=ZONE_POSITION value=1"),
        _gs("FULL_ENTITY - Creating ID=302 CardID=BG36_110"),
        _gs("    tag=CARDTYPE value=MINION"),
        _gs("    tag=CONTROLLER value=10"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("    tag=ATK value=3"),
        _gs("    tag=HEALTH value=3"),
        _gs("    tag=ZONE_POSITION value=1"),
        _gs("    tag=BACON_SUBSET_ABERRATION value=1"),
    ]
    parser.feed_lines(lines)
    snap = parser.current_snapshot()
    assert snap is not None
    assert snap.turn == 1
    assert snap.phase == "recruit"
    assert snap.hero_card_id == "TB_BaconShop_HERO_43_SKIN_C"
    assert snap.gold == 3
    assert snap.tier == 3
    assert snap.health == 25 and snap.armor == 7
    assert len(snap.board) == 1 and snap.board[0].card_id == "BG_CFM_315"
    assert len(snap.shop) == 1 and snap.shop[0].card_id == "BG36_110"
    assert len(snap.opponents) == 1 and snap.opponents[0].player_id == 5

    # Ensure skin fallback builds a valid TavernGym Game
    g = snapshot_to_game({
        "turn": snap.turn,
        "tier": snap.tier,
        "gold": snap.gold,
        "health": snap.health,
        "armor": snap.armor,
        "hero_card_id": snap.hero_card_id,
        "board": [{"card_id": m.card_id, "atk": m.atk, "hp": m.hp} for m in snap.board],
        "hand": [],
        "shop": [{"card_id": m.card_id, "atk": m.atk, "hp": m.hp} for m in snap.shop],
        "next_opponent_id": 5,
        "opponents": [{"player_id": 5, "hero_card_id": "BG37_HERO_301", "tier": 3, "board": []}],
    })
    assert g.turn >= 1

    # Combat turn spawns opponent minions under dummy controller=10 before MAIN_ACTION
    parser.feed_lines([
        _gs("TAG_CHANGE Entity=GameEntity tag=TURN value=2"),
        _gs("TAG_CHANGE Entity=TestPlayer#5500 tag=BACON_CURRENT_COMBAT_PLAYER_ID value=2"),
        _gs("TAG_CHANGE Entity=伊特努丝 tag=BACON_CURRENT_COMBAT_PLAYER_ID value=5"),
        _gs("TAG_CHANGE Entity=302 tag=ZONE value=SETASIDE"),
        _gs("FULL_ENTITY - Creating ID=501 CardID=BG_CFM_315"),
        _gs("    tag=CARDTYPE value=MINION"),
        _gs("    tag=CONTROLLER value=10"),
        _gs("    tag=ZONE value=PLAY"),
        _gs("    tag=ATK value=4"),
        _gs("    tag=HEALTH value=4"),
        _gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION"),
    ])
    combat_snap = parser.current_snapshot()
    assert combat_snap is not None and combat_snap.phase == "combat"
    assert len(combat_snap.opponents[0].board) == 1

    # Complete match with late placement tag arriving after STATE=COMPLETE
    parser.feed_lines([
        _gs("TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE"),
        _gs("TAG_CHANGE Entity=[entityName=摩洛克 id=82 zone=PLAY cardId=TB_BaconShop_HERO_43_SKIN_C player=2] tag=PLAYER_LEADERBOARD_PLACE value=2"),
    ])
    matches = parser.matches
    assert len(matches) == 1
    assert matches[0].local_player_id == 2
    assert matches[0].final_placement == 2
    assert matches[0].lobby_races == ["ABERRATION"]


def test_resolve_latest_power_log_picks_newest_session(tmp_path: Path):
    old_dir = tmp_path / "Hearthstone_2026_12_01_10_00_00"
    new_dir = tmp_path / "Hearthstone_2026_12_03_21_44_05"
    old_dir.mkdir()
    new_dir.mkdir()
    old_log = old_dir / "Power.log"
    new_log = new_dir / "Power.log"
    old_log.write_text("old", encoding="utf-8")
    new_log.write_text("new", encoding="utf-8")
    # Ensure mtime strictly newer on new_log
    import os
    os.utime(old_log, (1000, 1000))
    os.utime(new_log, (2000, 2000))

    assert resolve_latest_power_log(tmp_path) == new_log


def test_standard_constructed_match_is_skipped():
    parser = PowerLogParser(patch_version="37.2.0.258741")
    parser.feed_lines([
        _gs("CREATE_GAME"),
        _gs("    GameEntity EntityID=1"),
        _gs("        tag=CARDTYPE value=GAME"),
        _gs("    Player EntityID=2 PlayerID=1 GameAccountId=[hi=1 lo=2]"),
        _gs("        tag=PLAYER_ID value=1"),
        _gs("    Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=0]"),
        _gs("        tag=PLAYER_ID value=2"),
        _gs("TAG_CHANGE Entity=GameEntity tag=TURN value=1"),
        _gs("TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE"),
    ])
    assert parser.finalize() == []


def test_snapshot_to_game_caps_overflow_hand_without_crashing():
    from training.coach.advisor import snapshot_to_game_with_slot_map

    # Patch 37.2 allows 11+ cards in hand (reproduced from real Dec 3 Power.log line 452551).
    hand_ids = [
        "BG37_182", "BG37_039", "BG37_876", "BG37_042", "BG31_819",
        "BG28_518", "BG34_330", "BG34_638t", "BG34_635t", "BG37_890",
        "BG37_Giant_402",
    ]
    snap = {
        "turn": 9,
        "phase": "recruit",
        "gold": 10,
        "tier": 4,
        "health": 25,
        "armor": 0,
        "hero_card_id": "TB_BaconShop_HERO_34",
        "board": [],
        "shop": [],
        "hand": [
            {"entity_id": 6000 + i, "card_id": cid, "atk": 3, "hp": 3, "zone_pos": i + 1}
            for i, cid in enumerate(hand_ids)
        ],
    }
    game, slots = snapshot_to_game_with_slot_map(snap)
    assert len(slots["hand"]) == 10
    assert slots["hand_dropped"] == 1
    assert any(game.legal_mask(0))
