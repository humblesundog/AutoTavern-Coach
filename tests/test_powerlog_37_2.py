import json
from dataclasses import asdict
from pathlib import Path

import pytest

from training.data.powerlog_parser import PowerLogParser, parse_power_log_file


def _line(body):
    return f"D 19:01:00.001 GameState.DebugPrintPower() - {body}\n"


@pytest.mark.parametrize("mission_tag", ["BACON_MISSION", "4607"])
def test_parse_37_2_keywords_and_timewarp(mission_tag):
    parser = PowerLogParser()
    parser.feed_lines(map(_line, [
        "CREATE_GAME",
        "tag=TURN value=6",
        "tag=BACON_AVAILABLE_RACES value=14, 126, 20",
        "Player EntityID=2 PlayerID=1 GameAccountId=[hi=1 lo=1]",
        "tag=LOCAL_PLAYER value=1",
        "tag=BACON_CHRONUM value=2",
        "Player EntityID=3 PlayerID=2 GameAccountId=[hi=1 lo=2]",
        "tag=CHRONUM value=9",
        "TAG_CHANGE Entity=GameEntity tag=BACON_TIMEWARP_ACTIVE value=1",
        "FULL_ENTITY - Creating ID=20 CardID=BG37_Test_A",
        "tag=CARDTYPE value=MINION",
        "tag=ZONE value=PLAY",
        "tag=CONTROLLER value=1",
        "tag=KEYWORD_RESILIENT value=1",
        "tag=CARDRACE value=126",
        f"tag={mission_tag} value=1",
        "tag=TAG_SCRIPT_DATA_NUM_1 value=0",
        "FULL_ENTITY - Creating ID=21 CardID=BG37_Test_B",
        "tag=CARDTYPE value=MINION",
        "tag=ZONE value=HAND",
        "tag=CONTROLLER value=1",
        "tag=TAG_SCRIPT_DATA_NUM_1 value=4",
        "TAG_CHANGE Entity=21 tag=RESILIENT value=1",
    ]))

    snap = parser.current_snapshot()
    assert (snap.turn, snap.chronum, snap.in_timewarp) == (6, 2, True)
    assert snap.board[0].keywords == ["RESILIENT", "MISSION"]
    assert snap.board[0].race == "ABERRATION"
    assert snap.board[0].mission_progress == 0
    assert snap.hand[0].keywords == ["RESILIENT"]
    assert snap.hand[0].mission_progress is None

    parser.feed_line(_line("TAG_CHANGE Entity=20 tag=RESILIENT value=1"))
    parser.feed_line(_line("TAG_CHANGE Entity=20 tag=TAG_SCRIPT_DATA_NUM_1 value=3"))
    parser.feed_line(_line("TAG_CHANGE Entity=2 tag=CHRONUM value=0"))
    parser.feed_line(_line("TAG_CHANGE Entity=GameEntity tag=BACON_IN_TIMEWARP value=0"))
    parser.feed_line(_line("TAG_CHANGE Entity=2 tag=BACON_TIMEWARP_ACTIVE value=1"))
    assert parser.current_snapshot().in_timewarp is True
    parser.feed_line(_line("TAG_CHANGE Entity=2 tag=BACON_IN_TIMEWARP value=0"))

    match, = parser.finalize()
    assert match.patch_version == "37.2"
    assert match.lobby_races == ["MURLOC", "ABERRATION", "BEAST"]
    turn, = json.loads(json.dumps(match.to_dict()))["turns"]
    assert turn["chronum"] == 0
    assert turn["in_timewarp"] is False
    assert turn["board"][0]["keywords"] == ["RESILIENT", "MISSION"]
    assert turn["board"][0]["mission_progress"] == 3


def test_existing_sample_log_remains_compatible():
    sample = Path(__file__).resolve().parents[1] / "training" / "data" / "sample_power.log"
    legacy, = parse_power_log_file(sample, patch_version="37.0.2")
    current, = parse_power_log_file(sample)

    assert legacy.patch_version == "37.0.2"
    assert current.patch_version == "37.2"
    assert legacy.match_id == current.match_id
    assert legacy.lobby_races == ["MECH", "BEAST", "DRAGON", "MURLOC", "UNDEAD"]
    assert len(legacy.turns) >= 2
    assert legacy.turns == current.turns
    for snap in legacy.turns:
        assert snap.chronum == 0
        assert snap.in_timewarp is False
        for minion in snap.board + snap.hand + snap.shop:
            assert minion.mission_progress is None
    assert asdict(legacy.turns[-1])["hero_power_card_id"] == "TB_BaconShop_HP_035"
