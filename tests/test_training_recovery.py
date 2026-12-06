from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pytest
import taverngym
import torch

from training.coach.advisor import (
    CoachAdvisor,
    _confirmed_live_actions,
    snapshot_to_game_with_slot_map,
)
from training.data.powerlog_parser import PowerLogParser
from training.rl.league import PFSPPool


def test_opponent_reload_after_eviction():
    pool = PFSPPool(max_size=2)
    model = torch.nn.Linear(1, 1, bias=False)
    for iteration in range(2):
        with torch.no_grad():
            model.weight.fill_(iteration)
        pool.add_snapshot(model, iteration)
    pool.rng = SimpleNamespace(choice=lambda *args, **kwargs: 1)
    opponent, first = pool.sample_opponent(model, torch.device("cpu"))
    assert first == "iter_00001"
    assert opponent.weight.item() == 1

    with torch.no_grad():
        model.weight.fill_(2)
    pool.add_snapshot(model, 2)
    opponent, second = pool.sample_opponent(model, torch.device("cpu"))
    assert second == "iter_00002"
    assert opponent.weight.item() == 2


def test_timewarp_waits_for_begin_and_restores_real_offer():
    p = PowerLogParser()
    lines = [
        "GameState.DebugPrintPower() - CREATE_GAME",
        "GameState.DebugPrintEntityChoices() - id=3 Player=Tester TaskList=1 ChoiceType=GENERAL CountMin=1 CountMax=1",
        "GameState.DebugPrintEntityChoices() - Source=[id=50 zone=PLAY zonePos=0 cardId=BG34_BlackMarket player=1]",
        "GameState.DebugPrintEntityChoices() - Entities[0]=[id=51 zone=SETASIDE zonePos=0 cardId=BG37_HeroPowerSpell_003 player=1]",
        "GameState.DebugPrintEntityChoices() - Entities[1]=[id=52 zone=SETASIDE zonePos=0 cardId=BG34_Giant_066 player=1]",
        "ChoiceCardMgr.WaitThenShowChoices() - id=3 WAIT for taskList 1",
    ]
    for line in lines:
        p.feed_line(f"D 01:00:00.0000000 {line}")
    waiting = asdict(p.current_snapshot())
    assert not waiting["pending_choice"]["complete"]
    assert snapshot_to_game_with_slot_map(waiting)[1]["choice_kind"] is None

    p.feed_line("D 01:00:01.0000000 ChoiceCardMgr.WaitThenShowChoices() - id=3 BEGIN")
    snapshot = {**asdict(p.current_snapshot()), "turn": 6, "chronum": 2}
    g, slot_map = snapshot_to_game_with_slot_map(snapshot)
    pending = json.loads(g.view(0))["me"]["pending"]
    assert slot_map["choice_kind"] == "timewarp"
    assert pending["chronum"] == 2
    assert [c["id"] for c in pending["options"]] == ["BG37_HeroPowerSpell_003", "BG34_Giant_066"]

    p.feed_line("D 01:00:02.0000000 GameState.SendChoices() - id=3 ChoiceType=GENERAL")
    assert p.current_snapshot().pending_choice is None


def test_valeera_timewarp_uses_separate_budgets_and_keeps_second_purchase():
    offers = ("BG37_HeroPowerSpell_003", "BG37_Giant_806", "BG34_Treasure_609", "BG37_Giant_522", "BG34_Giant_591")
    snapshot = {
        "phase": "timewarp", "turn": 6, "tier": 3, "gold": 0, "chronum": 2, "recruit_gold": 9,
        "pending_choice": {"type": "GENERAL", "source": "BG34_BlackMarket", "complete": True,
                           "count_min": 1, "count_max": 1, "options": [{"card_id": card} for card in offers]},
    }
    choose = dict(taverngym.layout())["A_CHOOSE"]
    for start in (3, 4):
        g, _ = snapshot_to_game_with_slot_map(snapshot)
        g.step(0, choose + start)
        pending = json.loads(g.view(0))["me"]["pending"]
        assert pending["chronum"] == 1
        assert [option["id"] for option in pending["options"]] == [card for i, card in enumerate(offers) if i != start]
        assert [bool(g.legal_mask(0)[choose + i]) for i in range(4)] == [False, False, True, True]
        g.step(0, choose + 3)
        player = json.loads(g.view(0))["me"]
        assert player["pending"] is None and player["gold"] == 9
        assert {card["id"] for card in player["hand"]} == set(offers[3:])

    g, _ = snapshot_to_game_with_slot_map({**snapshot, "gold": 9, "chronum": 0})
    assert not any(g.legal_mask(0)[choose:choose + 5])


def test_client_requires_exact_shop_target_and_rejects_locked_hand():
    snapshot = {
        "gold": 3,
        "shop": [{"entity_id": 11, "card_id": "BG20_100"}],
        "hand": [{"entity_id": 13, "card_id": "BG37_Giant_887", "unplayable": True}],
        "live_options_required": True,
        "client_options": [
            {"type": "POWER", "error": "NONE", "card_id": "TB_BaconShop_DragBuy",
             "targets": [{"entity_id": 12, "error": "NONE"}, {"entity_id": 11, "error": "INVALID"}]},
            {"type": "POWER", "error": "NONE", "entity_id": 13, "targets": []},
        ],
    }
    g, slots = snapshot_to_game_with_slot_map(snapshot)
    view = json.loads(g.view(0))
    assert view["me"]["hand"][0]["locked"] != 0
    advisor = CoachAdvisor()
    assert not _confirmed_live_actions(advisor, g, snapshot, view, slots)
    snapshot["client_options"][0]["targets"][1]["error"] = "NONE"
    allowed = _confirmed_live_actions(advisor, g, snapshot, view, slots)
    assert [advisor._describe_action(a, view)[1]["kind"] for a in allowed] == ["buy"]


@pytest.mark.parametrize("pressure_opponents", [False, True])
def test_complete_episode_batch_accounts_for_all_learner_terminals(tmp_path, pressure_opponents):
    from training.config import get_preset
    from training.rl.ppo_trainer import PPOTrainer

    cfg = get_preset("smoke")
    cfg.device = "cpu"
    cfg.ppo.run_dir = str(tmp_path / "cohort")
    cfg.ppo.complete_episode_batches = True
    cfg.ppo.pressure_opponents = pressure_opponents
    cfg.ppo.rollout_steps = 2048
    cfg.ppo.n_games = 2
    cfg.ppo.controlled_seats = 3
    cfg.ppo.learner_seats = 1
    trainer = PPOTrainer(cfg, card_cache_path=tmp_path / "cards.pt")
    trainer.iteration = 1
    batch, stats = trainer._collect_rollout()
    assert stats["episodes_done"] == 2
    assert stats["orphan_terminals"] == stats["truncated_episodes"] == 0
    assert batch is not None and np.all(batch.placements.numpy() >= 0)



def test_unknown_hero_power_cannot_authorize_another_power():
    snapshot = {
        "gold": 10,
        "hero_powers": [
            {"entity_id": 100, "card_id": "UNKNOWN_POWER"},
            {"entity_id": 101, "card_id": "BG37_HERO_300p"},
        ],
        "live_options_required": True,
        "client_options": [
            {"type": "POWER", "error": "NONE", "entity_id": 100, "card_id": "UNKNOWN_POWER", "targets": []},
            {"type": "POWER", "error": "INVALID", "entity_id": 101, "card_id": "BG37_HERO_300p", "targets": []},
        ],
    }
    g, slots = snapshot_to_game_with_slot_map(snapshot)
    view = json.loads(g.view(0))
    advisor = CoachAdvisor()
    assert not _confirmed_live_actions(advisor, g, snapshot, view, slots)
    snapshot["client_options"][1]["error"] = "NONE"
    allowed = _confirmed_live_actions(advisor, g, snapshot, view, slots)
    assert [advisor._describe_action(a, view)[1]["kind"] for a in allowed] == ["hero_power"]



def test_targeted_play_keeps_only_client_confirmed_recipient():
    snapshot = {
        "turn": 8,
        "gold": 1,
        "board": [
            {"entity_id": 11, "card_id": "BG29_611"},
            {"entity_id": 12, "card_id": "BG29_611"},
        ],
        "hand": [{"entity_id": 13, "card_id": "BG29_503"}],
        "live_options_required": True,
        "client_options": [{
            "type": "POWER", "entity_id": 13, "error": "NONE", "card_id": "BG29_503",
            "targets": [{"entity_id": 11, "error": "INVALID"}, {"entity_id": 12, "error": "NONE"}],
        }],
    }
    g, slots = snapshot_to_game_with_slot_map(snapshot)
    allowed = _confirmed_live_actions(CoachAdvisor(), g, snapshot, json.loads(g.view(0)), slots)
    assert allowed
    assert set(slots["target_choices"]) == allowed
    for _, targets in slots["target_choices"].values():
        assert {item["entity_id"] for item in targets.values()} == {12}


def test_complete_episode_resume_matches_uninterrupted_run(tmp_path):
    from training.config import get_preset
    from training.rl.ppo_trainer import PPOTrainer

    def new_trainer(name):
        cfg = get_preset("smoke")
        cfg.device = "cpu"
        cfg.ppo.run_dir = str(tmp_path / name)
        cfg.ppo.complete_episode_batches = True
        cfg.ppo.rollout_steps = 2048
        cfg.ppo.n_games = 1
        cfg.ppo.controlled_seats = 3
        cfg.ppo.learner_seats = 1
        cfg.ppo.total_iterations = 2
        cfg.ppo.eval_interval = 0
        cfg.ppo.save_interval = 1
        cfg.ppo.snapshot_interval = 1
        return PPOTrainer(cfg, card_cache_path=tmp_path / "cards.pt")

    uninterrupted = new_trainer("plain")
    expected = uninterrupted.train(resume=None)
    new_trainer("resumed").train(max_iterations=1, resume=None)
    interrupted = new_trainer("resumed")
    actual = interrupted.train()
    assert actual["total_steps"] == expected["total_steps"]
    for key in ("rollout_seed", "opponent_id", "orphan_terminals"):
        assert actual["last_metrics"][key] == expected["last_metrics"][key]
    for name, tensor in interrupted.model.state_dict().items():
        torch.testing.assert_close(tensor, uninterrupted.model.state_dict()[name], rtol=0, atol=0)



def test_position_worker_replaces_queued_snapshot():
    from threading import Event

    from training.coach.runtime import LatestPositioningWorker

    worker = LatestPositioningWorker()
    started, release, finished = Event(), Event(), Event()
    published = []

    def first():
        started.set()
        assert release.wait(3)
        return {"id": 1}

    def publish(result):
        published.append(result["id"])
        if result["id"] == 3:
            finished.set()

    worker.submit(first, publish)
    assert started.wait(3)
    worker.submit(lambda: {"id": 2}, publish)
    worker.submit(lambda: {"id": 3}, publish)
    release.set()
    assert finished.wait(3)
    assert published == [1, 3]



def test_search_loss_does_not_treat_uncompared_actions_as_negatives():
    from training.scripts.search_warmstart import conditional_search_loss

    logits = torch.tensor([[0.0, 1.0, 50.0]], requires_grad=True)
    compared = torch.tensor([[True, True, False]])
    acceptable = torch.tensor([[True, False, False]])
    loss = conditional_search_loss(logits, compared, acceptable)
    loss.backward()
    assert logits.grad[0, 0] < 0
    assert logits.grad[0, 1] > 0
    assert logits.grad[0, 2] == 0



def test_hidden_holmes_board_does_not_override_client_power_error():
    from training.coach.advisor import analyze_snapshot_state

    snapshot = {
        "turn": 2,
        "gold": 0,
        "hero_card_id": "BG23_HERO_303",
        "hero_powers": [{"entity_id": 42, "card_id": "BG23_HERO_303p2", "exhausted": False}],
        "live_options_required": True,
        "client_options": [{
            "type": "POWER", "entity_id": 42, "error": "NONE", "card_id": "BG23_HERO_303p2",
            "targets": [],
        }],
    }
    game, slots = snapshot_to_game_with_slot_map(snapshot)
    view = json.loads(game.view(0))
    advisor = CoachAdvisor()
    from training.data.obs_parser import ObsLayout
    action = ObsLayout.from_engine().a_hero_power
    assert not game.legal_mask(0)[action]
    assert action in _confirmed_live_actions(advisor, game, snapshot, view, slots)
    assert slots["client_only_actions"] == {action}
    advice = analyze_snapshot_state(advisor, snapshot)["advice"]
    assert [(r["action"], r["source"]) for r in advice["recommendations"]] == [(action, "client_confirmed")]
    snapshot["client_options"][0]["error"] = "REQ_YOUR_TURN"
    assert action not in _confirmed_live_actions(advisor, game, snapshot, view, slots)


def test_holmes_choice_uses_only_last_combat_evidence():
    from training.coach.advisor import analyze_snapshot_state
    from training.data.obs_parser import ObsLayout

    advisor = CoachAdvisor()
    opponent = {
        "player_id": 2,
        "observed_turn": 1,
        "board": [{"card_id": "BG20_100"}],
    }
    snapshot = {
        "turn": 3,
        "phase": "recruit",
        "hero_card_id": "BG23_HERO_303",
        "live_options_required": True,
        "next_opponent_id": 2,
        "opponents": [opponent],
        "pending_choice": {
            "complete": True,
            "source": "BG23_HERO_303p2",
            "type": "GENERAL",
            "count_min": 1,
            "count_max": 1,
            "options": [{"card_id": "BG20_100"}, {"card_id": "BG_CFM_315"}],
        },
    }
    stale = analyze_snapshot_state(advisor, snapshot)["advice"]
    assert stale["phase_suppressed"] and not stale["recommendations"]
    assert "侦探答案" in stale["suppressed_reason_zh"]

    opponent["observed_turn"] = 2
    known = analyze_snapshot_state(advisor, snapshot)["advice"]
    assert not known["phase_suppressed"]
    assert known["recommendations"][0]["action"] == ObsLayout.from_engine().a_choose
    assert known["recommendations"][0]["source"] == "observed_warband"

    opponent["board"].append({"card_id": "BG_CFM_315"})
    ambiguous = analyze_snapshot_state(advisor, snapshot)["advice"]
    assert ambiguous["phase_suppressed"] and not ambiguous["recommendations"]


def test_board_activation_requires_its_own_client_option():
    from training.data.obs_parser import ObsLayout

    layout = ObsLayout.from_engine()
    options = [
        {"type": "POWER", "entity_id": eid, "error": "NONE", "card_id": card, "targets": []}
        for eid, card in [(11, "BG37_321"), (12, "BG37_Giant_911")]
    ]
    snapshot = {
        "turn": 7,
        "gold": 5,
        "board": [dict(entity_id=opt["entity_id"], card_id=opt["card_id"]) for opt in options],
        "live_options_required": True,
        "client_options": options,
    }
    advisor = CoachAdvisor()
    game, slots = snapshot_to_game_with_slot_map(snapshot)
    view = json.loads(game.view(0))
    chameleon, amalgam = layout.a_activate, layout.a_activate + 1
    assert all(game.legal_mask(0)[a] for a in (chameleon, amalgam))
    assert not {chameleon, amalgam} & _confirmed_live_actions(advisor, game, snapshot, view, slots)

    options.extend([dict(options[0]), {**options[1], "targets": [{"entity_id": 11, "error": "NONE"}]}])
    assert {chameleon, amalgam} <= _confirmed_live_actions(advisor, game, snapshot, view, slots)
    assert {record["entity_id"] for record in slots["target_choices"][amalgam][1].values()} == {11}


def test_unmasked_identity_rebuilds_hero_power_choices_in_client_order():
    options = ["TB_BaconShop_HP_061", "TB_BaconShop_HP_103", "BG20_HERO_242p"]
    snapshot = {"turn": 11, "pending_choice": {
        "type": "GENERAL", "source": "EBG_Spell_037", "complete": True,
        "count_min": 1, "count_max": 1, "options": [{"card_id": card} for card in options],
    }}
    game, slots = snapshot_to_game_with_slot_map(snapshot)
    pending = json.loads(game.view(0))["me"]["pending"]
    assert slots["choice_kind"] == "hero_power"
    assert [option["id"] for option in pending["options"]] == options


def test_scarab_keeps_targets_separate_for_each_client_sub_option():
    from training.coach.advisor import _remap_recommendation_slots, _resolve_recommended_target
    from training.data.obs_parser import ObsLayout

    parser = PowerLogParser()
    for message in (
        "DebugPrintPower() - CREATE_GAME",
        "DebugPrintOptions() - id=3",
        "DebugPrintOptions() -   option 6 type=POWER mainEntity=[id=40 cardId=BG27_084] error=NONE",
        "DebugPrintOptions() -     subOption 0 entity=[id=41 cardId=BG27_084t2] error=NONE",
        "DebugPrintOptions() -       target 0 entity=[id=12 cardId=BG37_321] error=NONE",
        "DebugPrintOptions() -     subOption 1 entity=[id=42 cardId=BG27_084t] error=NONE",
        "DebugPrintOptions() -       target 0 entity=[id=11 cardId=BG_CFM_315] error=NONE",
        "DebugPrintPower() - TAG_CHANGE Entity=GameEntity tag=TURN value=7",
    ):
        parser.feed_line(f"D 01:00:00.0000000 GameState.{message}")
    options = parser.current_snapshot().client_options
    assert not options[0]["targets"]
    assert [sub["targets"][0]["entity_id"] for sub in options[0]["sub_options"]] == [12, 11]

    snapshot = {
        "turn": 7,
        "gold": 5,
        "board": [{"entity_id": 11, "card_id": "BG_CFM_315"}, {"entity_id": 12, "card_id": "BG37_321"}],
        "hand": [{"entity_id": 39, "card_id": "UNKNOWN"}, {"entity_id": 40, "card_id": "BG27_084"}],
        "client_options": options,
        "live_options_required": True,
    }
    layout = ObsLayout.from_engine()
    advisor = CoachAdvisor()
    game, slots = snapshot_to_game_with_slot_map(snapshot)
    view = json.loads(game.view(0))
    action = layout.a_play
    assert action in _confirmed_live_actions(advisor, game, snapshot, view, slots)
    _, choices = slots["compound_choices"][action]
    assert {choose - layout.a_choose: (sub["index"], next(iter(targets.values()))["entity_id"])
            for choose, (sub, (_, targets)) in choices.items()} == {0: (1, 11), 1: (0, 12)}
    label, target = advisor._describe_action(action, view)
    mock = SimpleNamespace(
        recommend=lambda _, **kwargs: {"recommendations": [{"action": min(kwargs["allowed_actions"])}]},
        card_name_zh=advisor.card_name_zh,
    )
    remapped = _remap_recommendation_slots([{"action": action, "label_zh": label, "target": target}], slots)
    rec = _resolve_recommended_target(mock, remapped[0], slots)
    assert rec["target"]["hand_idx"] == 1
    assert rec["target"]["sub_option"] == {"index": 1, "card_id": "BG27_084t"}
    assert rec["target"]["cast_target"]["entity_id"] == 11
    assert rec["label_zh"].count("→") == 2


def test_opening_suite_only_captures_first_decision_with_full_legal_mask():
    import taverngym

    from training.data.obs_parser import ObsLayout
    from training.scripts.strategy_suite import _candidates

    game = taverngym.Game(46781)
    for seat in range(game.num_players):
        game.bot_play(seat)
    layout = ObsLayout.from_engine()
    legal = game.legal_mask(0)
    candidates = _candidates(game, 0, layout, "opening")
    assert candidates == [action for action, enabled in enumerate(legal) if enabled]
    assert layout.a_buy in candidates and layout.a_refresh in candidates
    game.step(0, layout.a_freeze)
    assert not _candidates(game, 0, layout, "opening")


def test_search_correction_requires_a_fresh_paired_confirmation(monkeypatch):
    from training.scripts import strategy_suite

    screening = np.tile([5, 2, 3], (12, 1))
    confirmation = np.tile([5, 4], (24, 1))
    calls = []

    def paired(game, seat, actions, trials, rng, layout):
        calls.append((actions, trials))
        return screening if len(calls) == 1 else confirmation

    monkeypatch.setattr(strategy_suite, "_paired_placements", paired)
    label = strategy_suite._confirmed_correction(None, 0, [3, 7, 9], 12, None, None)
    assert calls == [([3, 7, 9], 12), ([3, 7], 24)]
    assert label["actions"] == [3, 7] and label["acceptable"] == [7]

    calls.clear()
    confirmation[:] = [4, 5]
    assert strategy_suite._confirmed_correction(None, 0, [3, 7, 9], 12, None, None) is None

    calls.clear()
    layout = object()
    confirmation[:] = [5, 4]
    pressure = np.tile([3, 5], (12, 1))

    def cross_checked(game, seat, actions, trials, rng, pressure_layout):
        if pressure_layout is layout:
            return pressure
        return paired(game, seat, actions, trials, rng, pressure_layout)

    monkeypatch.setattr(strategy_suite, "_paired_placements", cross_checked)
    assert strategy_suite._confirmed_correction(None, 0, [3, 7, 9], 12, None, None, layout) is None

    calls.clear()
    def policy(_game, _seat):
        return 3

    own_policy_outcomes = np.tile([5, 4], (16, 1))

    def confirm_same_turn(game, seat, actions, trials, rng, pressure_layout, *, current_turn_policy=None):
        if current_turn_policy is policy:
            assert actions == [3, 7] and trials == 16
            return own_policy_outcomes
        return paired(game, seat, actions, trials, rng, pressure_layout)

    monkeypatch.setattr(strategy_suite, "_paired_placements", confirm_same_turn)
    label = strategy_suite._confirmed_correction(None, 0, [3, 7, 9], 12, None, None, own_turn_policy=policy)
    assert label["policy_confirmation_trials"] == 16
    assert label["policy_confirmation_gain_lower_bound"] > 0


def test_midturn_correction_replays_model_actions_without_ending_turn():
    import taverngym

    from training.data.obs_parser import ObsLayout
    from training.scripts.strategy_suite import _advance_recruit_policy

    game = taverngym.Game(46781)
    for seat in range(game.num_players):
        game.bot_play(seat)
    layout = ObsLayout.from_engine()
    replay = iter((layout.a_buy, layout.a_play, layout.a_end))

    def recommend(_, **kwargs):
        action = next(replay)
        assert action in kwargs["allowed_actions"]
        return {"recommendations": [{"action": action}]}

    advisor = SimpleNamespace(recommend=recommend)
    assert _advance_recruit_policy(game, 0, 2, layout, advisor)
    assert json.loads(game.state_json())["players"][0]["actions_this_turn"] == 2
    assert not _advance_recruit_policy(game, 0, 1, layout, advisor)
    assert game.turn == 1 and game.needs_action(0)


def test_recruit_eval_suppresses_moves_without_mutating_engine_masks():
    from training.data.obs_parser import ObsLayout
    from training.eval.arena import _recruit_action_mask

    layout = ObsLayout.from_engine()
    mask = np.zeros((3, layout.n_actions), dtype=bool)
    mask[0, [layout.a_end, layout.a_move + 1]] = True
    mask[1, layout.a_buy] = True

    recruit_mask = _recruit_action_mask(mask, layout)

    assert np.array_equal(recruit_mask[:, :layout.a_move], mask[:, :layout.a_move])
    assert not recruit_mask[:, layout.a_move:].any()
    assert mask[0, layout.a_move + 1]


def test_logged_action_overlap_requires_the_same_branch_and_target():
    from training.scripts.audit_replay import _matches_submission

    rec = {"action": 18, "target": {"sub_option": {"index": 1}, "cast_target": {"entity_id": 42}}}
    assert _matches_submission(rec, 18, 1, 42)
    assert not _matches_submission(rec, 18, 0, 42)
    assert not _matches_submission(rec, 18, 1, 43)
    assert not _matches_submission(rec, 19, 1, 42)


def test_replay_translates_a_targeted_hero_power_submission():
    from training.data.obs_parser import ObsLayout
    from training.scripts.audit_replay import _SUBMITTED, _submitted_action

    layout = ObsLayout.from_engine()
    log = "GameState.SendOption() - selectedOption=2 selectedSubOption=-1 selectedTarget=17 selectedPosition=0"
    match = _SUBMITTED.search(log)
    data = {"client_options": [{"index": 2, "type": "POWER", "entity_id": 12, "error": "NONE",
                                "targets": [{"entity_id": 17, "error": "NONE"}]}]}
    slots = {"hero_powers": [{"entity_id": 12}], "board": [], "shop": [], "hand": []}
    assert _submitted_action(match, data, slots, layout) == ("targeted_hero_power", layout.a_hero_power)


def test_pair_replay_keeps_frozen_policy_in_the_original_recruit_turn():
    import taverngym

    from training.data.obs_parser import ObsLayout
    from training.scripts.strategy_suite import _paired_placements

    game = taverngym.Game(46781)
    for seat in range(game.num_players):
        game.bot_play(seat)
    layout = ObsLayout.from_engine()
    requests = []

    def finish_turn(branch, seat):
        requests.append((branch.turn, seat))
        return layout.a_end

    _paired_placements(game, 0, [layout.a_end, layout.a_buy], 1, np.random.default_rng(17),
                       current_turn_policy=finish_turn)
    assert requests == [(1, 0)]


def test_undiscounted_episode_returns_keep_placement_signal_at_the_opening():
    from training.rl.rollout_buffer import AsyncSlotRolloutBuffer

    def first_return(gamma, gae_lambda):
        buffer = AsyncSlotRolloutBuffer(n_slots=1, gamma=gamma, gae_lambda=gae_lambda)
        for _ in range(160):
            buffer.add_step(np.array([0]), np.zeros((1, 2)), np.zeros((1, 2)), np.ones((1, 1)),
                            np.array([0]), np.array([0.0]), np.array([0.0]))
        buffer.apply_outcomes(np.array([True]), np.array([1.0]), np.array([True]), np.array([1]),
                              require_placement=True)
        batch = buffer.build_batch()
        assert batch is not None and batch.returns[-1] == 1
        return float(batch.returns[0])

    assert first_return(1.0, 1.0) == pytest.approx(1.0)
    assert first_return(0.995, 0.95) == pytest.approx((0.995 * 0.95) ** 159)


def test_bench_lethal_probability_uses_distinct_combat_trials(monkeypatch):
    from training.eval import bench_eval

    def preview(cmd):
        request = json.loads(cmd)
        assert request["n"] == 64 and request["details"] is True
        return json.dumps({"trials": [
            {"winner": 1, "damage_taken": 11, "truncated": False},
            {"winner": 1, "damage_taken": 6, "truncated": False},
            {"winner": 2, "damage_taken": 0, "truncated": True},
        ]})

    monkeypatch.setattr(bench_eval, "load_bench_game", lambda _: SimpleNamespace(debug=preview))
    prediction = bench_eval._solve_bench_task(None, {"category": "combat", "scenario": "B5"},
                                             {"state": "example", "health": 9, "cap": 10}, combat_sims=64)
    assert prediction == {"answer": 0.5}


def test_replay_aligns_choice_entity_with_the_pre_submit_menu(tmp_path):
    from training.scripts.audit_replay import audit_replay

    messages = [
        "GameState.DebugPrintPower() - CREATE_GAME",
        "GameState.DebugPrintPower() - Player EntityID=2 PlayerID=1 GameAccountId=[hi=1 lo=1]",
        "GameState.DebugPrintPower() - TAG_CHANGE Entity=2 tag=LOCAL_PLAYER value=1",
        "GameState.DebugPrintPower() - TAG_CHANGE Entity=2 tag=RESOURCES value=2",
        "GameState.DebugPrintPower() - TAG_CHANGE Entity=GameEntity tag=TURN value=6",
        "GameState.DebugPrintEntityChoices() - id=3 Player=Tester TaskList=1 ChoiceType=GENERAL CountMin=1 CountMax=1",
        "GameState.DebugPrintEntityChoices() - Source=[id=50 zone=PLAY zonePos=0 cardId=BG34_BlackMarket player=1]",
        "GameState.DebugPrintEntityChoices() - Entities[0]=[id=51 zone=SETASIDE zonePos=0 cardId=BG37_HeroPowerSpell_003 player=1]",
        "GameState.DebugPrintEntityChoices() - Entities[1]=[id=52 zone=SETASIDE zonePos=0 cardId=BG34_Giant_066 player=1]",
        "ChoiceCardMgr.WaitThenShowChoices() - id=3 BEGIN",
        "GameState.SendChoices() - id=3 ChoiceType=GENERAL",
        "GameState.SendChoices() -   m_chosenEntities[0]=[id=51 zone=SETASIDE zonePos=0 cardId=BG37_HeroPowerSpell_003 player=1]",
    ]
    log = tmp_path / "Power.log"
    log.write_text("\n".join(f"D 01:00:00.0000000 {message}" for message in messages), encoding="utf-8")
    assert audit_replay(log)["submitted_choices"]["timewarp"] == {"submitted": 1, "translated": 1, "confirmed": 1}


def test_spendable_gold_includes_temporary_resource():
    p = PowerLogParser()
    for line in (
        "CREATE_GAME", "Player EntityID=2 PlayerID=1 GameAccountId=[hi=1 lo=1]",
        "TAG_CHANGE Entity=2 tag=LOCAL_PLAYER value=1",
        "TAG_CHANGE Entity=2 tag=RESOURCES value=9",
        "TAG_CHANGE Entity=2 tag=RESOURCES_USED value=1",
        "TAG_CHANGE Entity=2 tag=TEMP_RESOURCES value=2",
    ):
        p.feed_line(f"D 01:00:00.0000000 GameState.DebugPrintPower() - {line}")
    assert p.current_snapshot().gold == 10
