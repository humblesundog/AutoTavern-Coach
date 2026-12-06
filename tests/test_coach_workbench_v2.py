import json
from pathlib import Path

from fastapi.testclient import TestClient
import taverngym

from backend.server import app
from training.coach.advisor import CoachAdvisor
from training.coach.overlay import WindowRect, compute_button_box, compute_slot_box, load_calibration, save_calibration
from training.config import get_preset
from training.rl.ppo_trainer import PPOTrainer
from training.scripts.finetune_real_meta import evaluate_vs_real_library, run_continual_finetune


def test_advisor_describes_hero_power_and_choice_with_official_zh_names():
    adv = CoachAdvisor(device="cpu")
    layout = dict(taverngym.layout())
    fake_view = {
        "me": {
            "tier": 3,
            "shop": [{"id": "BG_CFM_315", "name": "Alleycat", "name_zh": "雄斑虎"}],
            "board": [{"id": "BG36_110", "name": "Joy", "name_zh": "欢悦"}],
            "hand": [{"id": "BG_CFM_315", "name": "Alleycat", "name_zh": "雄斑虎"}],
            "hero_powers": [{"id": "TB_BaconShop_HP_037a", "name_zh": "蜡油战队"}],
            "pending": {
                "kind": "discover",
                "options": [{"id": "BG_CFM_315", "name_zh": "雄斑虎"}],
            },
        }
    }
    lbl_hp, tgt_hp = adv._describe_action(layout["A_HERO_POWER"], fake_view)
    assert "蜡油战队" in lbl_hp
    assert tgt_hp["kind"] == "hero_power"

    lbl_ch, tgt_ch = adv._describe_action(layout["A_CHOOSE"], fake_view)
    assert "雄斑虎" in lbl_ch
    assert tgt_ch["kind"] == "choose"

    lbl_buy, tgt_buy = adv._describe_action(layout["A_BUY"], fake_view)
    assert "雄斑虎" in lbl_buy
    assert tgt_buy["kind"] == "buy" and tgt_buy["slot"] == 0

    lbl_act, tgt_act = adv._describe_action(layout["A_ACTIVATE"], fake_view)
    assert "欢悦" in lbl_act and "激活" in lbl_act
    assert tgt_act["kind"] == "activate" and tgt_act["slot"] == 0


def test_backend_catalog_names_and_sandbox_autoplay():
    with TestClient(app) as client:
        names = client.get("/api/catalog/names").json()
        assert "BG_CFM_315" in names
        assert names["BG_CFM_315"]["name_zh"]

        sbx = client.post("/api/sandbox/new", json={"seed": 42}).json()
        sid = sbx["session_id"]
        ap_res = client.post(f"/api/sandbox/{sid}/autoplay", json={"mode": "turn", "max_steps": 30}).json()
        assert ap_res["session_id"] == sid
        assert isinstance(ap_res["steps_taken"], list)
        assert len(ap_res["steps_taken"]) >= 1
        assert ap_res["steps_taken"][0]["label_zh"]


def test_overlay_geometry_and_calibration_roundtrip(tmp_path: Path):
    cal_file = tmp_path / "overlay_calibration.json"
    cal = load_calibration(cal_file)
    cal["shop_y"] = 0.375
    save_calibration(cal, cal_file)
    reloaded = load_calibration(cal_file)
    assert reloaded["shop_y"] == 0.375

    win = WindowRect(left=0, top=0, width=2560, height=1440)
    b0 = compute_slot_box(win, reloaded["shop_y"], 0, 5, reloaded["slot_dx"])
    b4 = compute_slot_box(win, reloaded["shop_y"], 4, 5, reloaded["slot_dx"])
    assert b0[0] < b0[2] and b0[1] < b0[3]
    assert b4[0] > b0[2]  # slots ordered left-to-right

    up = compute_button_box(win, reloaded["buttons"]["upgrade"])
    assert up[0] < up[2] and up[1] < up[3]

    # Verify negative multi-monitor coordinates format cleanly for Tk geometry
    neg_win = WindowRect(left=-1920, top=-100, width=1920, height=1080)
    assert f"{neg_win.width}x{neg_win.height}{neg_win.left:+d}{neg_win.top:+d}" == "1920x1080-1920-100"


def test_advisor_timewarp_leave_choice():
    adv = CoachAdvisor(device="cpu")
    layout = dict(taverngym.layout())
    view = {
        "me": {
            "tier": 3,
            "shop": [],
            "board": [],
            "hand": [],
            "pending": {"kind": "timewarp", "options": [{"id": "BG_CFM_315", "name_zh": "雄斑虎"}]},
        }
    }
    lbl, tgt = adv._describe_action(layout["A_CHOOSE"] + 1, view)
    assert "离开时空酒馆" in lbl
    assert tgt["kind"] == "choose"


def test_continual_finetune_resumes_nonzero_iter_and_uses_opp_library(tmp_path: Path):
    base_dir = tmp_path / "base_smoke"
    cfg = get_preset("smoke")
    cfg.device = "cpu"
    cfg.ppo.run_dir = str(base_dir)
    cfg.ppo.total_iterations = 2
    trainer = PPOTrainer(cfg)
    trainer.train(max_iterations=2, resume=None)
    ckpt = base_dir / "checkpoints" / "latest.pt"
    assert ckpt.is_file()

    lib_jsonl = tmp_path / "real_opp.jsonl"
    lib_jsonl.write_text(
        json.dumps({
            "turn": 4,
            "observed_turn": 4,
            "snapshot_turn": 4,
            "observation_source": "combat_log",
            "player_id": 7,
            "patch_version": taverngym.game_version(),
            "tier": 3,
            "hero_card_id": "TB_BaconShop_HERO_34",
            "board": [{"card_id": "BG_CFM_315", "atk": 3, "hp": 3, "golden": False}],
        }) + "\n",
        encoding="utf-8",
    )

    eval_res = evaluate_vs_real_library(ckpt, lib_jsonl, n_samples=2, seed=42)
    assert "avg_win_vs_real_ladder" in eval_res
    assert eval_res["library_entries"] == 1

    ft_dir = tmp_path / "ft_smoke"
    summary = run_continual_finetune(
        ckpt_path=ckpt,
        library_jsonl=lib_jsonl,
        preset="smoke",
        run_dir=ft_dir,
        delta_iterations=1,
        kl_anchor=0.05,
        device="cpu",
    )
    assert summary["iterations_completed"] == 3
    assert summary["real_library_calibration"]["cal_samples"] >= 1
    assert summary["real_library_calibration"]["updates_applied"] == 0
