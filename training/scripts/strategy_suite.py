"""Construct 37.2 simulator strategy cases with paired, reseeded placement rollouts."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from functools import partial
import hashlib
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
from training.eval.arena import DEFAULT_ACTION_CAPS
from training.rl.pressure import pressure_action

RecruitPolicy = Callable[[taverngym.Game, int], int | None]


def _load_advisor(path: Path) -> CoachAdvisor:
    if not path.is_file():
        raise FileNotFoundError(path)
    advisor = CoachAdvisor(path)
    if not advisor.has_model:
        raise ValueError(f"No model loaded from {path}")
    return advisor


def _finish(
    game: taverngym.Game, seat: int, *, layout: ObsLayout | None = None,
    current_turn_policy: RecruitPolicy | None = None, policy_turn: int | None = None,
) -> int:
    pressure_seats = {(seat + 1) % game.num_players: "tempo", (seat + 2) % game.num_players: "economy"}
    while not game.is_over() and not game.placements()[seat]:
        ready = [p for p in range(game.num_players) if game.needs_action(p)]
        if not ready:
            return 0
        for p in ready:
            if not game.needs_action(p):
                continue
            if current_turn_policy is not None and p == seat and game.turn == policy_turn:
                action = current_turn_policy(game, p)
                if action is not None:
                    game.step(p, action)
                    continue
            if layout is not None and p in pressure_seats:
                mask = np.frombuffer(game.legal_mask(p), dtype=np.uint8).astype(bool)
                game.step(p, pressure_action(game, p, mask, layout, pressure_seats[p]))
            else:
                game.bot_play(p)
    return 0 if game.turn_limit_end or game.truncated_combats else game.placements()[seat]


def _candidates(game: taverngym.Game, seat: int, layout: ObsLayout, kind: str) -> list[int]:
    legal = game.legal_mask(seat)
    view = json.loads(game.view(seat))["me"]
    pending = view["pending"]
    if kind == "opening":
        if game.turn != 1 or pending:
            return []
        if json.loads(game.state_json())["players"][seat]["actions_this_turn"] != 0:
            return []
        actions = [a for a, enabled in enumerate(legal) if enabled]
        return actions if legal[layout.a_refresh] and any(
            legal[a] for a in range(layout.a_buy, layout.a_sell)
        ) else []
    if kind == "timewarp":
        if not pending or pending.get("kind") != "timewarp":
            return []
        actions = [a for a in range(layout.a_choose, layout.a_play) if legal[a]]
        return actions if len(actions) >= 3 else []
    if pending or int(view["gold"]) < 2:
        return []
    actions = [a for a in (layout.a_end, layout.a_upgrade, layout.a_refresh) if legal[a]]
    buys = [
        (i, item) for i, item in enumerate(view["shop"])
        if legal[layout.a_buy + i]
    ]
    if buys:
        best_shop = max(buys, key=lambda row: (
            row[1].get("tier", 0), row[1].get("atk", 0) + row[1].get("hp", 0)
        ))[0]
        actions.append(layout.a_buy + best_shop)
    return actions if len(actions) >= 3 else []


def _paired_placements(
    game, seat, actions, trials, rng, pressure_layout=None, *, current_turn_policy: RecruitPolicy | None = None,
) -> np.ndarray:
    outcomes = np.zeros((trials, len(actions)))
    for i, salt in enumerate(rng.integers(1, 1 << 62, size=trials)):
        seeded = reseeded(game, int(salt))
        for j, action in enumerate(actions):
            branch = seeded.copy()
            branch.step(seat, action)
            outcomes[i, j] = _finish(
                branch, seat, layout=pressure_layout, current_turn_policy=current_turn_policy, policy_turn=game.turn,
            )
    return outcomes[(outcomes > 0).all(axis=1)]


def _label(
    game: taverngym.Game, seat: int, actions: list[int], trials: int, rng, *,
    pressure_layout: ObsLayout | None = None, require_discrimination: bool = True,
) -> dict | None:
    outcomes = _paired_placements(game, seat, actions, trials, rng, pressure_layout)
    if len(outcomes) < max(2, int(0.9 * trials)):
        return None
    means = outcomes.mean(axis=0)
    best = means.argmin()
    differences = outcomes - outcomes[:, [best]]
    lower = differences.mean(axis=0) - 1.96 * differences.std(axis=0, ddof=1) / np.sqrt(len(outcomes))
    acceptable = [action for action, bound in zip(actions, lower, strict=True) if bound <= 0.2]
    if require_discrimination and len(acceptable) == len(actions):
        return None
    return {
        "actions": actions,
        "acceptable": acceptable,
        "mean_placement": means.tolist(),
        "valid_trials": len(outcomes),
    }


def _correction_candidates(game, seat, layout, advisor) -> list[int]:
    legal = game.legal_mask(seat)
    view = json.loads(game.view(seat))
    if view["phase"] != "recruit" or view["me"]["pending"]:
        return []
    allowed = {action for action in range(layout.a_move) if legal[action]}
    if len(allowed) < 2:
        return []
    recs = advisor.recommend(game, seat=seat, allowed_actions=allowed, top_k=3, include_combat=False)["recommendations"]
    if not recs:
        return []
    choices = [rec["action"] for rec in recs]
    alternatives = [layout.a_upgrade, layout.a_refresh, layout.a_end, int(game.bot_action(seat))]
    alternatives.extend(_candidates(game, seat, layout, "strategy"))
    return list(dict.fromkeys(choices + [action for action in alternatives if action in allowed]))


def _recruit_policy_action(game, seat, layout, advisor) -> int | None:
    allowed = {index for index, legal in enumerate(game.legal_mask(seat)) if legal and index < layout.a_move}
    recs = advisor.recommend(game, seat=seat, top_k=1, allowed_actions=allowed, include_combat=False)["recommendations"]
    return recs[0]["action"] if recs else None


def _advance_recruit_policy(game, seat, depth, layout, advisor) -> bool:
    """Reach a later decision using the same frozen policy that is being checked."""
    turn = game.turn
    if depth == 0:
        return True
    for _ in range(depth):
        if not game.needs_action(seat) or game.turn != turn:
            return False
        action = _recruit_policy_action(game, seat, layout, advisor)
        if action is None or action == layout.a_end:
            return False
        game.step(seat, action)
    return game.needs_action(seat) and game.turn == turn


def _confirmed_correction(
    game, seat, actions, trials, rng, pressure_layout, cross_check_layout=None, *,
    own_turn_policy: RecruitPolicy | None = None,
) -> dict | None:
    screen = _paired_placements(game, seat, actions, trials, rng, pressure_layout)
    if len(screen) < max(2, int(0.9 * trials)):
        return None
    means = screen.mean(axis=0)
    best = int(means.argmin())
    if not best or means[0] - means[best] < 0.25:
        return None

    compared = [actions[0], actions[best]]
    repeats = max(24, trials)
    confirm = _paired_placements(game, seat, compared, repeats, rng, pressure_layout)
    if len(confirm) != repeats:
        return None
    gains = confirm[:, 0] - confirm[:, 1]
    lower = gains.mean() - 1.645 * gains.std(ddof=1) / np.sqrt(len(gains))
    if lower <= 0.25:
        return None
    label = {
        "actions": compared,
        "acceptable": [compared[1]],
        "mean_placement": confirm.mean(axis=0).tolist(),
        "valid_trials": len(confirm),
        "screening_trials": len(screen),
        "confirmation_gain_lower_bound": float(lower),
    }
    if cross_check_layout is not None:
        pressure_trials = 12
        cross = _paired_placements(game, seat, compared, pressure_trials, rng, cross_check_layout)
        if len(cross) != pressure_trials:
            return None
        cross_gains = cross[:, 0] - cross[:, 1]
        cross_lower = cross_gains.mean() - 1.645 * cross_gains.std(ddof=1) / np.sqrt(pressure_trials)
        if cross_lower <= 0:
            return None
        label["pressure_confirmation_trials"] = pressure_trials
        label["pressure_confirmation_gain_lower_bound"] = float(cross_lower)
    if own_turn_policy is not None:
        policy_trials = 16
        policy_pairs = _paired_placements(
            game, seat, compared, policy_trials, rng, pressure_layout, current_turn_policy=own_turn_policy,
        )
        if len(policy_pairs) != policy_trials:
            return None
        gains = policy_pairs[:, 0] - policy_pairs[:, 1]
        policy_lower = gains.mean() - 1.645 * gains.std(ddof=1) / np.sqrt(policy_trials)
        if policy_lower <= 0:
            return None
        label["policy_confirmation_trials"] = policy_trials
        label["policy_confirmation_gain_lower_bound"] = float(policy_lower)
    return label


def generate(
    path: Path, *, seed: int, count: int, trials: int, max_games: int, kind: str = "strategy",
    candidate_models: tuple[Path, ...] = (), pressure_rollouts: bool = False, confirm_pressure: bool = False,
    midturn_corrections: bool = False, confirm_own_turn: bool = False,
) -> dict:
    layout = ObsLayout.from_engine()
    rng = np.random.default_rng(seed)
    contract = taverngym.build_info()["source_hash"]
    if kind == "correction" and len(candidate_models) != 1:
        raise ValueError("Correction mining requires one frozen candidate checkpoint")
    if confirm_pressure and (kind != "correction" or pressure_rollouts):
        raise ValueError("Cross-profile confirmation requires a native correction search")
    if midturn_corrections and kind != "correction":
        raise ValueError("Mid-turn replay is only available for correction mining")
    if confirm_own_turn and kind != "correction":
        raise ValueError("Frozen policy confirmation requires correction mining")
    advisors = [_load_advisor(model) for model in candidate_models]
    own_turn_policy = partial(_recruit_policy_action, layout=layout, advisor=advisors[0]) if confirm_own_turn else None
    model_hash = None
    if kind == "correction":
        with candidate_models[0].open("rb") as source:
            model_hash = hashlib.file_digest(source, "sha256").hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    with path.open("x", encoding="utf-8") as out:
        for index, game_seed in enumerate(rng.integers(1, 1 << 62, size=max_games)):
            game = taverngym.Game(int(game_seed), config_json=json.dumps({"turn_action_caps": DEFAULT_ACTION_CAPS}))
            if kind == "opening":
                desired_turn = 1
            elif kind == "timewarp":
                desired_turn = (6, 9)[index % 2]
            else:
                desired_turn = 4 + index % 9
            captured = False
            correction_seat = index % game.num_players
            recruit_depth = index // game.num_players % 4 if midturn_corrections else 0
            correction_examined = False
            while not game.is_over() and game.turn <= desired_turn:
                ready = [seat for seat in range(game.num_players) if game.needs_action(seat)]
                if not ready:
                    break
                for seat in ready:
                    if game.turn > desired_turn or game.is_over():
                        break
                    if not game.needs_action(seat):
                        continue
                    if game.turn == desired_turn:
                        if kind == "correction":
                            if seat != correction_seat or correction_examined:
                                game.bot_play(seat)
                                continue
                            correction_examined = True
                            if not _advance_recruit_policy(game, seat, recruit_depth, layout, advisors[0]):
                                break
                            actions = _correction_candidates(game, seat, layout, advisors[0])
                        else:
                            actions = _candidates(game, seat, layout, kind)
                        if actions:
                            counts["examined"] += 1
                            pressure = layout if pressure_rollouts else None
                            if kind == "correction":
                                label = _confirmed_correction(
                                    game, seat, actions, trials, rng, pressure,
                                    cross_check_layout=layout if confirm_pressure else None,
                                    own_turn_policy=own_turn_policy,
                                )
                            else:
                                for advisor in advisors:
                                    recs = advisor.recommend(game, seat=seat, top_k=1, include_combat=False)["recommendations"]
                                    if recs and recs[0]["action"] not in actions:
                                        actions.append(recs[0]["action"])
                                label = _label(
                                    game, seat, actions, trials, rng, pressure_layout=pressure,
                                    require_discrimination=kind != "opening",
                                )
                            if label is not None:
                                row = {
                                    "source_hash": contract,
                                    "seed": int(game_seed),
                                    "turn": game.turn,
                                    "kind": kind,
                                    "rollout_opponents": "tempo_economy" if pressure_rollouts else "native",
                                    "seat": seat,
                                    "state": json.loads(game.state_json()),
                                    **label,
                                }
                                if model_hash is not None:
                                    row["candidate_model_sha256"] = model_hash
                                    row["recruit_depth"] = recruit_depth
                                out.write(json.dumps(row) + "\n")
                                out.flush()
                                counts["cases"] += 1
                                captured = True
                                break
                    if game.turn == desired_turn:
                        if kind == "correction" and correction_examined:
                            break
                        game.step(seat, game.bot_action(seat))
                    else:
                        game.bot_play(seat)
                if captured or correction_examined:
                    break
            if counts["cases"] >= count:
                break
    return dict(counts)


def score(path: Path, model: Path, *, full_policy: bool = False) -> dict:
    advisor = _load_advisor(model)
    counts: Counter = Counter()
    with path.open(encoding="utf-8") as source:
        rows = (json.loads(line) for line in source if line.strip())
        _score_rows(advisor, rows, counts, full_policy=full_policy)
    regret = counts.pop("total_regret", 0.0)
    regret_cases = counts.get("regret_cases", 0)
    return {**counts, "average_simulated_placement_regret": round(regret / regret_cases, 4) if regret_cases else None}


def _score_rows(advisor: CoachAdvisor, rows, counts: Counter, *, full_policy: bool = False) -> None:
    layout = ObsLayout.from_engine()
    for row in rows:
        if row["source_hash"] != taverngym.build_info()["source_hash"]:
            raise ValueError("Strategy suite source hash differs from the running engine")
        game = taverngym.Game.from_json(json.dumps(row["state"]))
        result = advisor.recommend(
            game, seat=row["seat"], top_k=1, allowed_actions=set(row["actions"]),
            include_combat=False,
        )
        recs = result["recommendations"]
        correct = bool(recs and recs[0]["action"] in row["acceptable"])
        counts["cases"] += 1
        counts["correct"] += correct
        if recs:
            selected = row["actions"].index(recs[0]["action"])
            means = row["mean_placement"]
            regret = means[selected] - min(means)
            counts["total_regret"] += regret
            counts["regret_cases"] += 1
            counts["top_simulated_option"] += abs(regret) < 1e-8
        if row["turn"] >= 8:
            counts["late_cases"] += 1
            counts["late_correct"] += correct
        if full_policy:
            allowed = set(range(layout.a_move)) if row.get("kind") == "correction" else None
            full = advisor.recommend(
                game, seat=row["seat"], top_k=1, allowed_actions=allowed, include_combat=False,
            )["recommendations"]
            action = full[0]["action"] if full else None
            if action is None:
                outcome = "no_action"
            elif action in row["acceptable"]:
                outcome = "acceptable"
            elif action in row["actions"]:
                outcome = "compared_but_not_acceptable"
            else:
                outcome = "outside_compared_actions"
            counts[f"full_policy_{outcome}"] += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--full-policy", action="store_true",
                    help="Compare policy choices over the deployment action set against the labelled subset")
    ap.add_argument("--candidate-model", type=Path, action="append", default=[],
                    help="Include this model's preferred legal action when generating cases; repeat for each model")
    ap.add_argument("--kind", choices=["strategy", "timewarp", "opening", "correction"], default="strategy")
    ap.add_argument("--pressure-rollouts", action="store_true", help="Use tempo and economy opponents in simulated continuations")
    ap.add_argument("--confirm-pressure", action="store_true",
                    help="Confirm native correction labels again against tempo and economy opponents")
    ap.add_argument("--midturn-corrections", action="store_true",
                    help="Also mine choices after the frozen model has made up to three earlier actions")
    ap.add_argument("--confirm-own-turn", action="store_true",
                    help="Also confirm candidates with the frozen model finishing the current recruit turn")
    ap.add_argument("--seed", type=int, default=37_200)
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--trials", type=int, default=32)
    ap.add_argument("--max-games", type=int, default=480)
    args = ap.parse_args()
    if args.count < 1 or args.trials < 2 or args.max_games < 1:
        ap.error("Count and maximum games must be positive; trials must be at least 2")
    if args.model and args.candidate_model:
        ap.error("--candidate-model is available when generating cases")
    if args.kind == "correction" and not args.model and len(args.candidate_model) != 1:
        ap.error("--kind correction requires exactly one --candidate-model")
    result = score(args.path, args.model, full_policy=args.full_policy) if args.model else generate(
        args.path, seed=args.seed, count=args.count, trials=args.trials, max_games=args.max_games, kind=args.kind,
        candidate_models=tuple(args.candidate_model), pressure_rollouts=args.pressure_rollouts,
        confirm_pressure=args.confirm_pressure,
        midturn_corrections=args.midturn_corrections,
        confirm_own_turn=args.confirm_own_turn,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
