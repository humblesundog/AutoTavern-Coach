"""Ingest real Hearthstone Power.log replays and run compliant offline real-meta evaluation/fine-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import taverngym

from training.coach.advisor import CoachAdvisor, snapshot_to_game
from training.config import get_preset
from training.data.match_store import MatchStore
from training.data.powerlog_parser import parse_power_log_file
from training.rl.league import OpponentLibraryAdapter
from training.rl.ppo_trainer import PPOTrainer


def ingest_logs(
    store: MatchStore,
    log_targets: list[str],
    patch_version: str,
    mmr_estimate: int = 0,
) -> dict[str, Any]:
    files: list[Path] = []
    for raw in log_targets:
        if raw.lower() == "auto":
            raise ValueError("Pass explicit Power.log files verified for the selected patch")
        file = Path(raw)
        if not file.is_file():
            raise ValueError(f"Expected a Power.log file, got {file}")
        files.append(file)

    seen: set[Path] = set()
    ingested_matches = 0
    ingested_opps = 0
    for fp in files:
        rp = fp.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        for match in parse_power_log_file(rp, patch_version=patch_version, mmr_estimate=mmr_estimate):
            res = store.ingest_match(match)
            ingested_matches += 1
            ingested_opps += int(res.get("opponent_boards_added", 0))
    return {"files_scanned": len(seen), "matches_ingested": ingested_matches, "opponent_boards_added": ingested_opps}


def _policy_action(advisor: CoachAdvisor, g: taverngym.Game, loop_count: int = 0) -> int:
    if not advisor.has_model:
        return int(g.bot_action(0))
    mask = np.frombuffer(g.legal_mask(0), dtype=np.uint8).astype(bool)
    legal = np.flatnonzero(mask)
    if legal.size == 0:
        return 0
    f_b, c_b = g.observe(0)
    f_np = np.frombuffer(f_b, dtype="<f4").copy()
    c_np = np.frombuffer(c_b, dtype="<i4").copy()
    logits_np, _, _ = advisor.infer(f_np, c_np, mask)
    layout = dict(taverngym.layout())
    # Guard against Freeze/Move loops when evaluating deterministic argmax rollouts
    if loop_count >= 3:
        non_loop = [int(a) for a in legal if a != layout["A_FREEZE"] and a < layout["A_MOVE"]]
        if non_loop:
            return int(max(non_loop, key=lambda a: logits_np[a]))
    return int(legal[int(np.argmax(logits_np[legal]))])


def _play_through_recruit_turn(
    advisor: CoachAdvisor,
    g: taverngym.Game,
    target_turn: int,
    max_actions_per_turn: int = 35,
) -> dict[str, Any] | None:
    """Advance game through end of `target_turn` recruit and return seat 0's end-of-recruit view."""
    cur_turn = g.turn
    steps_in_turn = 0
    end_action = dict(taverngym.layout())["A_END"]

    def _safe_step_seat0() -> None:
        nonlocal cur_turn, steps_in_turn
        if g.turn != cur_turn:
            cur_turn = g.turn
            steps_in_turn = 0
        steps_in_turn += 1
        if steps_in_turn > max_actions_per_turn:
            mask = np.frombuffer(g.legal_mask(0), dtype=np.uint8).astype(bool)
            act = end_action if mask[end_action] else int(g.bot_action(0))
        else:
            act = _policy_action(advisor, g, loop_count=max(0, steps_in_turn - 4))
        g.step(0, act)

    while not g.is_over() and g.turn < target_turn:
        acted = False
        for p in range(g.num_players):
            if g.needs_action(p):
                acted = True
                if p == 0:
                    _safe_step_seat0()
                else:
                    g.step(p, g.bot_action(p))
        if not acted:
            break
    if g.is_over() or g.turn != target_turn:
        return None

    # Now finish spending gold during target_turn recruit; snapshot right before combat/turn advance
    end_recruit_view = json.loads(g.view(0))["me"]
    while not g.is_over() and g.turn == target_turn:
        if g.needs_action(0):
            v = json.loads(g.view(0))
            if v["phase"] != "recruit":
                break
            _safe_step_seat0()
            v_after = json.loads(g.view(0))
            if v_after["phase"] != "recruit" or g.turn != target_turn:
                end_recruit_view = v["me"]
                break
            end_recruit_view = v_after["me"]
        else:
            progressed = False
            for p in range(1, g.num_players):
                if g.needs_action(p):
                    g.step(p, g.bot_action(p))
                    progressed = True
            if not progressed:
                break
    return end_recruit_view


def evaluate_vs_real_library(
    ckpt_path: str | Path,
    library_jsonl: str | Path,
    n_samples: int = 24,
    seed: int = 123,
) -> dict[str, Any]:
    """Bench an AI checkpoint's end-of-recruit board vs real ladder opponent boards from Power.log."""
    adapter = OpponentLibraryAdapter(
        library_jsonl, require_combat_observation=True, patch_version=taverngym.game_version(),
    )
    if adapter.total_entries == 0:
        return {"evaluated": 0, "library_entries": 0, "avg_win_vs_real_ladder": None, "reason": "empty_opponent_library"}

    advisor = CoachAdvisor(ckpt_path, device="cpu")
    rng = np.random.default_rng(seed)
    wins: list[float] = []
    covered_turns = sorted(turn for turn in adapter.by_turn if 3 <= turn <= 9)

    for i in range(n_samples if covered_turns else 0):
        target_turn = int(rng.choice(covered_turns))
        rec_opp = adapter.sample_board(target_turn, rng, exact_turn=True)
        if not rec_opp or not rec_opp.get("board"):
            continue
        g = taverngym.Game(seed + i)
        v0 = _play_through_recruit_turn(advisor, g, target_turn=target_turn)
        if v0 is None:
            continue
        snap = {
            "turn": target_turn,
            "tier": v0["tier"],
            "gold": v0["gold"],
            "health": v0["health"],
            "armor": v0["armor"],
            "hero_card_id": (v0.get("hero") or {}).get("id", "TB_BaconShop_HERO_34"),
            "board": [
                {"card_id": m["id"], "atk": m["atk"], "hp": m["hp"], "golden": m.get("golden", False)}
                for m in v0.get("board", [])
            ],
            "hand": [],
            "shop": [],
            "next_opponent_id": 1,
            "opponents": [
                {
                    "player_id": 1,
                    "tier": rec_opp.get("tier", target_turn),
                    "hero_card_id": rec_opp.get("hero_card_id") or "TB_BaconShop_HERO_34",
                    "board": rec_opp["board"],
                }
            ],
        }
        cg = snapshot_to_game(snap)
        odds = advisor.combat_odds(cg, seat=0, opp_seat=1, sims=128)
        wins.append(odds["win"])

    return {
        "evaluated": len(wins),
        "library_entries": adapter.total_entries,
        "covered_turns": covered_turns,
        "avg_win_vs_real_ladder": round(float(np.mean(wins)), 4) if wins else None,
    }


@torch.inference_mode()
def _real_library_value_diagnostic(
    trainer: PPOTrainer,
    adapter: OpponentLibraryAdapter,
    n_samples: int = 8,
    seed: int = 777,
) -> dict[str, float]:
    """Measure the difference between combat odds and the terminal-placement value head."""
    if adapter.total_entries == 0:
        return {"cal_samples": 0, "cal_loss": 0.0}
    rng = np.random.default_rng(seed)
    adv_helper = CoachAdvisor(device="cpu")
    feats, cards, masks, targets = [], [], [], []
    covered_turns = sorted(turn for turn in adapter.by_turn if 3 <= turn <= 8)

    for i in range(n_samples if covered_turns else 0):
        target_turn = int(rng.choice(covered_turns))
        rec_opp = adapter.sample_board(target_turn, rng, exact_turn=True)
        if not rec_opp or not rec_opp.get("board"):
            continue
        g = taverngym.Game(seed + i)
        v0 = _play_through_recruit_turn(adv_helper, g, target_turn=target_turn)
        if v0 is None:
            continue
        snap = {
            "turn": target_turn,
            "tier": v0["tier"],
            "gold": v0["gold"],
            "health": v0["health"],
            "armor": v0["armor"],
            "hero_card_id": (v0.get("hero") or {}).get("id", "TB_BaconShop_HERO_34"),
            "board": [
                {"card_id": m["id"], "atk": m["atk"], "hp": m["hp"], "golden": m.get("golden", False)}
                for m in v0.get("board", [])
            ],
            "hand": [],
            "shop": [],
            "next_opponent_id": 1,
            "opponents": [
                {
                    "player_id": 1,
                    "tier": rec_opp.get("tier", target_turn),
                    "hero_card_id": rec_opp.get("hero_card_id") or "TB_BaconShop_HERO_34",
                    "board": rec_opp["board"],
                }
            ],
        }
        cg = snapshot_to_game(snap)
        odds = adv_helper.combat_odds(cg, seat=0, opp_seat=1, sims=64)
        f_b, c_b = cg.observe(0)
        m_b = cg.legal_mask(0)
        feats.append(np.frombuffer(f_b, dtype="<f4").copy())
        cards.append(np.frombuffer(c_b, dtype="<i4").copy())
        masks.append(np.frombuffer(m_b, dtype=np.uint8).astype(bool))
        # Map combat win-tie advantage into [-1, 1] value scale
        targets.append(float(2.0 * (odds["win"] + 0.5 * odds["tie"]) - 1.0))

    if not feats:
        return {"cal_samples": 0, "cal_loss": 0.0}

    f_t = torch.from_numpy(np.stack(feats)).to(trainer.device, dtype=torch.float32)
    c_t = torch.from_numpy(np.stack(cards)).to(trainer.device)
    m_t = torch.from_numpy(np.stack(masks)).to(trainer.device)
    y_t = torch.tensor(targets, dtype=torch.float32, device=trainer.device)

    was_training = trainer.model.training
    trainer.model.eval()
    try:
        _, val_pred, _ = trainer.model(f_t, c_t, m_t)
        v_loss = F.mse_loss(val_pred, y_t)
    finally:
        trainer.model.train(was_training)
    return {"cal_samples": len(feats), "cal_loss": round(float(v_loss.item()), 5)}


def run_continual_finetune(
    ckpt_path: str | Path,
    library_jsonl: str | Path,
    preset: str = "rtx4060_18m",
    run_dir: str | Path = "runs/s15_37_2_18m_real_ft",
    delta_iterations: int = 10,
    kl_anchor: float = 0.05,
    export_onnx: str | Path | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    ckpt = Path(ckpt_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found for continual fine-tuning: {ckpt}")
    if delta_iterations <= 0:
        raise ValueError("delta_iterations must be > 0")

    cfg = get_preset(preset)
    if device:
        cfg.device = device
    cfg.ppo.run_dir = str(run_dir)
    cfg.ppo.opponent_library_path = str(library_jsonl)
    cfg.ppo.kl_anchor_coef = kl_anchor

    latest_ft = Path(run_dir) / "checkpoints" / "latest.pt"
    resume_target = latest_ft if latest_ft.is_file() else ckpt

    trainer = PPOTrainer(cfg, kl_anchor_ckpt=ckpt)
    trainer.resume_if_available(resume_target)
    target_iters = trainer.iteration + delta_iterations
    trainer.cfg.ppo.total_iterations = target_iters

    summary = trainer.train(max_iterations=target_iters, resume=None)
    if trainer.opp_library.total_entries > 0:
        board_diagnostic = _real_library_value_diagnostic(trainer, trainer.opp_library)
        summary["real_library_calibration"] = {**board_diagnostic, "updates_applied": 0}

    if export_onnx:
        onnx_p = trainer.model.export_onnx(export_onnx)
        summary["onnx_path"] = str(onnx_p)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-match read-only Power.log ingestion & continual fine-tuning")
    ap.add_argument("--logs", nargs="+", required=True, help="Explicit Power.log files verified for this build")
    ap.add_argument("--db", default="data/autotavern.db")
    ap.add_argument("--export-jsonl", default="data/opponent_library_real.jsonl")
    ap.add_argument("--ckpt", default="runs/s15_37_2_18m/checkpoints/best.pt")
    ap.add_argument("--preset", default="rtx4060_18m")
    ap.add_argument("--run-dir", default="runs/s15_37_2_18m_real_ft")
    ap.add_argument("--iterations", type=int, default=0, help=">0 runs delta continual PPO + real-meta calibration")
    ap.add_argument("--kl-anchor", type=float, default=0.05)
    ap.add_argument("--eval-samples", type=int, default=16)
    ap.add_argument("--export-onnx", default="")
    args = ap.parse_args()

    patch = taverngym.game_version()
    store = MatchStore(args.db)
    ingest_res = ingest_logs(store, args.logs, patch_version=patch)
    exp_res = store.export_opponent_library(args.export_jsonl, patch_version=patch)
    print(json.dumps({"ingest": ingest_res, "export": exp_res}, ensure_ascii=False, indent=2))

    if args.eval_samples > 0 and Path(args.ckpt).is_file() and exp_res["exported_boards"] > 0:
        eval_res = evaluate_vs_real_library(args.ckpt, args.export_jsonl, n_samples=args.eval_samples)
        print("Real-ladder eval:", json.dumps(eval_res, ensure_ascii=False))

    if args.iterations > 0:
        summary = run_continual_finetune(
            ckpt_path=args.ckpt,
            library_jsonl=args.export_jsonl,
            preset=args.preset,
            run_dir=args.run_dir,
            delta_iterations=args.iterations,
            kl_anchor=args.kl_anchor,
            export_onnx=args.export_onnx or None,
        )
        print("Fine-tune summary:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
