"""Compare initial Timewarp purchases with the same policy finishing the whole visit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import taverngym

try:
    from tavernbench.tavernbench.engine import reseeded
except ModuleNotFoundError:
    from tavernbench.engine import reseeded
from training.coach.advisor import CoachAdvisor
from training.data.obs_parser import ObsLayout
from training.scripts.strategy_suite import _finish, _load_advisor
from training.scripts.video_decisions import read_rows


def _choices(game, seat: int, pending: dict, layout: ObsLayout, allow_leave: bool) -> list[int]:
    legal = game.legal_mask(seat)
    if pending["kind"] == "timewarp":
        leave = layout.a_choose + len(pending["options"])
        offers = [action for action in range(layout.a_choose, leave) if legal[action]]
        if (allow_leave or not offers) and leave < layout.a_play and legal[leave]:
            offers.append(leave)
        return offers
    return [action for action in range(layout.a_choose, layout.a_play) if legal[action]]


def _pending(game, seat: int) -> dict | None:
    return json.loads(game.view(seat))["me"].get("pending")


def _pick(game, seat: int, choices: list[int], model: CoachAdvisor) -> int:
    if len(choices) == 1:
        return choices[0]
    result = model.recommend(game, seat=seat, allowed_actions=set(choices), top_k=1, include_combat=False)
    recs = result["recommendations"]
    if not recs or recs[0]["action"] not in choices:
        raise ValueError("Model did not return a legal pending choice")
    return recs[0]["action"]


def complete_visit(game, seat: int, initial: int, model: CoachAdvisor, layout: ObsLayout,
                   *, allow_leave: bool = False) -> dict:
    """Apply the selected first offer and resolve purchases and nested choices in place."""
    start_turn = game.turn
    pending = _pending(game, seat)
    if not pending or pending["kind"] != "timewarp" or initial not in _choices(game, seat, pending, layout, allow_leave):
        raise ValueError("Expected an affordable initial Timewarp action")
    visits = []
    left_explicitly = False
    nested_choices = 0
    action = initial
    for _ in range(layout.n_actions):
        if pending["kind"] == "timewarp":
            index = action - layout.a_choose
            if index < len(pending["options"]):
                visits.append(pending["options"][index]["id"])
            else:
                left_explicitly = True
        else:
            nested_choices += 1
        game.step(seat, action)
        pending = _pending(game, seat)
        if not pending or game.turn != start_turn or game.is_over():
            return {"purchases": visits, "left_explicitly": left_explicitly, "nested_choices": nested_choices}
        choices = _choices(game, seat, pending, layout, allow_leave)
        if not choices:
            raise ValueError(f"Cannot resolve pending choice {pending['kind']!r} during Timewarp")
        action = _pick(game, seat, choices, model)
    raise ValueError("Timewarp did not terminate within the action limit")


def _paired_visits(game, seat: int, actions: list[int], model: CoachAdvisor, layout: ObsLayout,
                   trials: int, rng: np.random.Generator, *, pressure: bool, allow_leave: bool) -> tuple[np.ndarray, list[int]]:
    outcomes = np.zeros((trials, len(actions)), dtype=np.int8)
    for i, salt in enumerate(rng.integers(1, 1 << 62, size=trials)):
        seeded = reseeded(game, int(salt))
        for j, action in enumerate(actions):
            branch = seeded.copy()
            complete_visit(branch, seat, action, model, layout, allow_leave=allow_leave)
            outcomes[i, j] = _finish(branch, seat, layout=layout if pressure else None)
    return outcomes[(outcomes > 0).all(axis=1)], (outcomes == 0).sum(axis=0).tolist()


def compare_visits(cases: Path, checkpoint: Path, *, seed: int, count: int, screen_trials: int,
                   confirm_trials: int, pressure: bool = False, allow_leave: bool = False) -> dict:
    model = _load_advisor(checkpoint)
    layout = ObsLayout.from_engine()
    screen_seed, confirm_seed = np.random.SeedSequence(seed).spawn(2)
    screen_rng, confirm_rng = np.random.default_rng(screen_seed), np.random.default_rng(confirm_seed)
    source_hash = taverngym.build_info()["source_hash"]
    results = []
    for _, fixture in read_rows(cases):
        if len(results) >= count:
            break
        if fixture.get("kind") != "timewarp" or fixture["source_hash"] != source_hash:
            raise ValueError("Expected same-engine Timewarp strategy fixtures")
        seat = fixture["seat"]
        game = taverngym.Game.from_json(json.dumps(fixture["state"]))
        pending = _pending(game, seat)
        if not pending or pending["kind"] != "timewarp":
            raise ValueError("Fixture does not start with an open Timewarp visit")
        choices = _choices(game, seat, pending, layout, allow_leave)
        if len(choices) < 2:
            continue
        baseline = _pick(game, seat, choices, model)
        actions = [baseline, *[action for action in choices if action != baseline]]
        result = {"fixture_seed": fixture["seed"], "turn": game.turn,
                  "example_baseline_visit": complete_visit(game.copy(), seat, baseline, model, layout,
                                                           allow_leave=allow_leave)}
        screen, screen_invalid = _paired_visits(game, seat, actions, model, layout, screen_trials, screen_rng,
                                                pressure=pressure, allow_leave=allow_leave)
        result["screen_valid_trials"] = len(screen)
        result["screen_invalid_by_action"] = screen_invalid
        names = [option["id"] for option in pending["options"]] + ["leave"]
        if len(screen) >= max(2, int(np.ceil(0.9 * screen_trials))):
            means = screen.mean(axis=0)
            candidate = actions[int(means.argmin())]
            result["screen_mean_placements"] = means.tolist()
            result["screen_actions"] = [names[action - layout.a_choose] for action in actions]
            result["example_candidate_visit"] = complete_visit(game.copy(), seat, candidate, model, layout,
                                                                allow_leave=allow_leave)
            if candidate != baseline:
                confirm, confirm_invalid = _paired_visits(game, seat, [baseline, candidate], model, layout, confirm_trials,
                                                          confirm_rng, pressure=pressure, allow_leave=allow_leave)
                result["confirm_valid_trials"] = len(confirm)
                result["confirm_invalid_by_action"] = confirm_invalid
                if len(confirm) == confirm_trials:
                    gains = confirm[:, 0] - confirm[:, 1]
                    result["confirmed_mean_gain"] = float(gains.mean())
                    margin = 1.96 * gains.std(ddof=1) / np.sqrt(len(gains))
                    result["approximate_ci95"] = [float(gains.mean() - margin), float(gains.mean() + margin)]
        results.append(result)
    if not results:
        raise ValueError("No eligible Timewarp fixtures")
    verified = [result for result in results if "confirmed_mean_gain" in result]
    return {"source_hash": source_hash, "checkpoint": str(checkpoint), "seed": seed,
            "screen_trials": screen_trials, "confirm_trials": confirm_trials, "pressure": pressure,
            "allow_voluntary_leave": allow_leave, "post_visit_player_policy": "native",
            "cases": len(results), "changed_and_evaluated": len(verified),
            "confirmed_positive": sum(result["approximate_ci95"][0] > 0 for result in verified),
            "confirmed_negative": sum(result["approximate_ci95"][1] < 0 for result in verified),
            "cases_detail": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--screen-trials", type=int, default=8)
    parser.add_argument("--confirm-trials", type=int, default=24)
    parser.add_argument("--pressure", action="store_true", help="Use two pressure-rule seats after the Timewarp visit")
    parser.add_argument("--allow-leave", action="store_true", help="Include voluntary leave as a policy choice")
    args = parser.parse_args()
    if args.count < 1 or min(args.screen_trials, args.confirm_trials) < 2:
        parser.error("Positive case count and at least two trials are required")
    if args.output.exists():
        raise FileExistsError(args.output)
    report = compare_visits(args.cases, args.checkpoint, seed=args.seed, count=args.count,
                            screen_trials=args.screen_trials, confirm_trials=args.confirm_trials, pressure=args.pressure,
                            allow_leave=args.allow_leave)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({key: value for key, value in report.items() if key != "cases_detail"}))


if __name__ == "__main__":
    main()
