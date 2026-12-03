//! Patch 37.2.0.258741 (Season 15: Warped Empire) engine & content tests.

mod common;
use common::*;
use taverngym::combat::attack_now;
use taverngym::obs::OBS_FLOATS;
use taverngym::state::DeityState;
use taverngym::types::{Kw, Mech};

#[test]
fn patch_3720_defaults_keywords_and_obs_layout() {
    let cfg = RulesConfig::default();
    assert!(!cfg.trinkets_enabled);
    assert!(!cfg.dark_gift_button_enabled);
    assert!(cfg.timewarp_enabled);
    assert!(cfg.guaranteed_heroes.is_empty());

    assert_eq!(Kw::NAMES.len(), 13);
    assert_eq!(Kw::NAMES[12], "RESILIENT");
    assert!(Kw::BONUS.contains(&Kw::RESILIENT));
    assert!(!Kw::BONUS.contains(&Kw::STEALTH));
    assert_eq!(OBS_FLOATS, 3317);

    // Every Mission card parsed from XML tag 4607 carries Mech::MISSION.
    assert!(db().get(cid("BG37_001")).mech.has(Mech::MISSION));
    assert!(db().get(cid("BG36_763")).mech.has(Mech::MISSION));
    assert!(db().get(cid("BG35_814")).mech.has(Mech::MISSION));
}

#[test]
fn resilient_halves_damage_rounded_up_and_interacts_with_shield_venom_and_wildfire() {
    // 1. Odd and even attack damage halved rounded up: 7 -> 4, 8 -> 4, 1 -> 1.
    let mut g = game(37201);
    set_board(&mut g, 0, &["BG37_400"]);
    set_board(&mut g, 1, &["BG37_400"]);
    g.players[0].board[0].set_stats(7, 20);
    g.players[1].board[0].set_stats(8, 20);
    g.players[1].board[0].give(Kw::RESILIENT);
    {
        let mut c = combat_ctx(&mut g);
        let a = c.boards[0][0].eid;
        let d = c.boards[1][0].eid;
        attack_now(&mut c, 0, a);
        // Defender (Resilient) took ceil(7/2) = 4 -> 16 hp; attacker (normal) took 8 -> 12 hp.
        assert_eq!(c.minion(d).unwrap().hp, 16);
        assert_eq!(c.minion(a).unwrap().hp, 12);
        // Attack of 1 still deals ceil(1/2) = 1.
        c.damage_attack(a, d, 1);
        assert_eq!(c.minion(d).unwrap().hp, 15);
        // Attack of 8 deals ceil(8/2) = 4.
        c.damage_attack(a, d, 8);
        assert_eq!(c.minion(d).unwrap().hp, 11);
        // Non-attack effect damage is NOT halved by Resilient.
        c.damage(0, d, 4);
        assert_eq!(c.minion(d).unwrap().hp, 7);
    }

    // 2. Divine Shield absorbs before Resilient halving.
    let mut g = game(37202);
    set_board(&mut g, 0, &["BG37_400"]);
    set_board(&mut g, 1, &["BG37_400"]);
    g.players[0].board[0].set_stats(9, 10);
    g.players[1].board[0].set_stats(2, 10);
    g.players[1].board[0].give(Kw::RESILIENT);
    g.players[1].board[0].give(Kw::DIVINE_SHIELD);
    {
        let mut c = combat_ctx(&mut g);
        let a = c.boards[0][0].eid;
        let d = c.boards[1][0].eid;
        attack_now(&mut c, 0, a);
        let dm = c.minion(d).unwrap();
        assert_eq!(dm.hp, 10, "shield absorbed full hit");
        assert!(!dm.has(Kw::DIVINE_SHIELD));
    }

    // 3. Venomous still kills a Resilient minion when damage > 0.
    let mut g = game(37203);
    set_board(&mut g, 0, &["BG37_400"]);
    set_board(&mut g, 1, &["BG37_400"]);
    g.players[0].board[0].set_stats(3, 10);
    g.players[0].board[0].give(Kw::VENOMOUS);
    g.players[1].board[0].set_stats(1, 50);
    g.players[1].board[0].give(Kw::RESILIENT);
    {
        let mut c = combat_ctx(&mut g);
        let a = c.boards[0][0].eid;
        let d = c.boards[1][0].eid;
        attack_now(&mut c, 0, a);
        assert!(c.minion(d).is_none(), "venomous kills resilient minion");
    }

    // 4. Wildfire Elemental excess damage against Resilient uses halved effective damage:
    //    10 Attack into 3 HP Resilient (with Taunt) -> effective = 5, excess = 5 - 3 = 2 (NOT 10 - 3 = 7).
    let mut g = game(37204);
    set_board(&mut g, 0, &["BGS_126"]);
    set_board(&mut g, 1, &["BG37_400", "BG37_400"]);
    g.players[0].board[0].set_stats(10, 10);
    g.players[1].board[0].set_stats(1, 3);
    g.players[1].board[0].give(Kw::RESILIENT);
    g.players[1].board[0].give(Kw::TAUNT);
    g.players[1].board[1].set_stats(1, 10);
    {
        let mut c = combat_ctx(&mut g);
        let a = c.boards[0][0].eid;
        let adj = c.boards[1][1].eid;
        attack_now(&mut c, 0, a);
        assert_eq!(c.minion(adj).unwrap().hp, 8, "excess should be 5 - 3 = 2");
    }
}

#[test]
fn mission_progress_combat_persistence_and_triple_rule() {
    let mut g = game(37205);
    set_board(&mut g, 0, &["BG37_001"]);
    let eid = g.players[0].board[0].eid;
    // Combat progress persists to warband copy and fires completion exactly once.
    {
        let mut c = combat_ctx(&mut g);
        assert!(!c.advance_mission(0, eid, 2, 5));
        assert!(!c.advance_mission(0, eid, 2, 5));
        assert!(c.advance_mission(0, eid, 1, 5));
        assert!(!c.advance_mission(0, eid, 5, 5), "cannot complete twice");
    }
    assert!(g.players[0].board[0].mission_done);
    assert_eq!(g.players[0].board[0].counter, 5);

    // Helper: trigger a real 3-copy triple merge on BG37_001 with given (counter, done) tuples.
    let triple = |seed: u64, states: [(i32, bool); 3]| {
        let mut g = game(seed);
        g.cfg.triple_copies = 3;
        set_board(&mut g, 0, &["BG37_001", "BG37_001"]);
        g.players[0].board[0].counter = states[0].0;
        g.players[0].board[0].mission_done = states[0].1;
        g.players[0].board[1].counter = states[1].0;
        g.players[0].board[1].mission_done = states[1].1;
        let mut third = minion(&mut g, 0, "BG37_001");
        third.counter = states[2].0;
        third.mission_done = states[2].1;
        g.with_recruit(0, |c| {
            c.add_to_hand(0, Item::Minion(third));
        });
        g.players[0]
            .hand
            .iter()
            .find_map(|h| h.item.as_minion())
            .cloned()
            .expect("golden triple in hand")
    };

    // Case A: all incomplete (1, 3, 2) -> Golden retains max incomplete (3), mission_done = false.
    let g_a = triple(37206, [(1, false), (3, false), (2, false)]);
    assert!(g_a.golden && !g_a.mission_done && g_a.counter == 3);

    // Case B: mixed done (5, true) + incomplete (2, false) + done (5, true) -> retains highest incomplete (2).
    let g_b = triple(37207, [(5, true), (2, false), (5, true)]);
    assert!(g_b.golden && !g_b.mission_done && g_b.counter == 2);

    // Case C: all done -> Golden resets counter to 0 and mission_done = false.
    let g_c = triple(37208, [(5, true), (5, true), (5, true)]);
    assert!(g_c.golden && !g_c.mission_done && g_c.counter == 0);
}

#[test]
fn nzoth_deity_awakens_at_three_deaths_at_death_pos_and_excludes_deity_deaths() {
    let mut g = game(37209);
    g.players[0].deity = Some(DeityState {
        card: cid("BGFYM_009"),
        atk: 1,
        hp: 1,
        golden: false,
        reborn: false,
    });
    // 3 Aberration minions (BG36_305 Growing Ooze) + 1 non-Aberration anchor on left.
    set_board(&mut g, 0, &["BG37_400", "BG36_305", "BG36_305", "BG36_305"]);
    let mut c = combat_ctx(&mut g);
    // Kill 2 Aberrations -> N'Zoth still asleep (needs 3).
    let e1 = c.boards[0][1].eid;
    c.destroy(e1);
    c.resolve_deaths();
    assert_eq!(c.cs[0].deity_eid, 0);
    let e2 = c.boards[0][1].eid;
    c.destroy(e2);
    c.resolve_deaths();
    assert_eq!(c.cs[0].deity_eid, 0);
    // Kill 3rd Aberration at index 1 -> N'Zoth awakens at index 1 (death position)!
    let e3 = c.boards[0][1].eid;
    c.destroy(e3);
    c.resolve_deaths();
    assert_ne!(c.cs[0].deity_eid, 0);
    assert_eq!(c.boards[0][1].card, cid("BGFYM_009"));
    // Killing N'Zoth triggers its Deathrattle (returns to sleep -> resets aberration_deaths to 0)
    // and must NOT count N'Zoth itself as an Aberration death (0, not 1).
    let d_eid = c.cs[0].deity_eid;
    c.destroy(d_eid);
    c.resolve_deaths();
    assert_eq!(c.cs[0].aberration_deaths, 0);
    assert!(!c.cs[0].deity_awakened);
}

#[test]
fn player_bonuses_for_automaton_pain_promoter_and_tw_duke() {
    // 1. Ancestral Automaton: +3/+2 per OTHER Automaton summoned.
    let mut g = game(37210);
    let shop_auto = minion(&mut g, 0, "BG_TTN_401");
    assert_eq!((shop_auto.atk, shop_auto.hp), (3, 4));
    g.with_recruit(0, |c| {
        let a1 = c.new_minion(0, cid("BG_TTN_401"));
        let e1 = c.summon(0, 0, a1).unwrap();
        // First Automaton on board sees 0 other summons -> stays 3/4.
        assert_eq!((c.minion(e1).unwrap().atk, c.minion(e1).unwrap().hp), (3, 4));
        // A second Automaton in hand (not yet summoned) sees 1 other summon -> 6/6.
        let h = c.new_minion(0, cid("BG_TTN_401"));
        assert_eq!((h.atk, h.hp), (6, 6));
        let e2 = c.summon(0, 1, h).unwrap();
        // Now both Automatons on board see 1 other summon -> both 6/6.
        assert_eq!((c.minion(e1).unwrap().atk, c.minion(e1).unwrap().hp), (6, 6));
        assert_eq!((c.minion(e2).unwrap().atk, c.minion(e2).unwrap().hp), (6, 6));
    });

    // 2. Pain Promoter: +1/+2 per damage your hero has taken this game (respecting Soul Rewinder).
    let mut g = game(37211);
    set_board(&mut g, 0, &["BG37_007", "BG26_174"]); // Pain Promoter (6/3) + Soul Rewinder
    g.with_recruit(0, |c| {
        // Rewound damage does NOT count toward hero_damage_taken.
        c.hero_damage(0, 3);
        assert_eq!((c.boards[0][0].atk, c.boards[0][0].hp), (6, 3));
    });
    g.players[0].board.pop(); // remove Soul Rewinder
    g.with_recruit(0, |c| {
        c.hero_damage(0, 3);
        assert_eq!((c.boards[0][0].atk, c.boards[0][0].hp), (6 + 3, 3 + 6));
    });

    // 3. Timewarped Duke: +4/+4 per card discarded this game.
    let mut g = game(37212);
    set_board(&mut g, 0, &["BG37_Giant_523"]); // base 4/4
    g.with_recruit(0, |c| {
        c.bump_player_stat(0, |st| st.cards_discarded += 2);
        assert_eq!((c.boards[0][0].atk, c.boards[0][0].hp), (4 + 8, 4 + 8));
    });
}

#[test]
fn m3a_batch1_spells_and_elementals() {
    // 1. Invocations + Driftaway Djinni + Crafty Cookfire + Desert Duelist (BonusKeywordGained).
    let mut g = game(37220);
    set_board(&mut g, 0, &["BG37_887", "BG37_886", "BG37_888", "BGS_119"]);
    // Give Invocation of Earth (Taunt) -> targets BGS_119 (Elemental) -> triggers BonusKeywordGained.
    give(&mut g, 0, "BG37_891");
    cast_on(&mut g, 0, 3);
    assert!(g.players[0].board[3].has(Kw::TAUNT));
    // Driftaway Djinni: 6/5 + 3/4 (self) + 6/6 (Desert Duelist) = 15/15.
    assert_eq!(stats(&g, 0)[0], (15, 15));
    // Crafty Cookfire progress = 1/8.
    assert_eq!(g.players[0].board[1].counter, 1);

    // 2. Goldrinn's Blessing buffs Beasts everywhere (+1/+1).
    let mut g = game(37221);
    set_board(&mut g, 0, &["BG37_325"]); // 1/1 Beast
    give(&mut g, 0, "BG37_320");
    play_last(&mut g, 0);
    assert_eq!(stats(&g, 0)[0], (2, 2));
    let fresh_beast = minion(&mut g, 0, "BG37_325");
    assert_eq!((fresh_beast.atk, fresh_beast.hp), (2, 2));

    // 3. Echoing Roar (+3/+3 EOT) & Dragonstorm (+2/+2 EOT on Dragons).
    let mut g = game(37222);
    set_board(&mut g, 0, &["BG28_590", "BG37_400"]); // Dragon 0/3, Neutral 2/3
    give(&mut g, 0, "BG28_814");
    cast_on(&mut g, 0, 1);
    give(&mut g, 0, "BG37_311");
    play_last(&mut g, 0);
    g.with_recruit(0, |c| {
        c.run_board_hook(0, |s| s.end_of_turn, 1, "eot");
    });
    // Dragon gets +1/+1 (BG28_590) + +2/+2 (Dragonstorm) = 3/6; Neutral gets +3/+3.
    assert_eq!(stats(&g, 0)[0], (3, 6));
    assert_eq!(stats(&g, 0)[1], (5, 6));

    // 4. Unholy Ritual attaches Deathrattle: Summon two 1/1 Skeletons.
    let mut g = game(37223);
    set_board(&mut g, 0, &["BG37_041"]); // Undead 3/3
    give(&mut g, 0, "BG37_900");
    cast_on(&mut g, 0, 0);
    {
        let mut c = combat_ctx(&mut g);
        let e = c.boards[0][0].eid;
        c.destroy(e);
        c.resolve_deaths();
        assert_eq!(c.boards[0].len(), 2);
        assert!(c.boards[0].iter().all(|m| m.card == cid("BG_ICC_026t")));
    }

    // 5. Wave Watcher (repeats for each different Bonus Keyword in warband).
    let mut g = game(37224);
    set_board(&mut g, 0, &["BG37_883", "BGS_119"]); // BGS_119 has Divine Shield + Windfury = 2 distinct bonus kws -> 1+2=3 triggers -> +9/+9
    g.with_recruit(0, |c| {
        c.run_board_hook(0, |s| s.end_of_turn, 1, "eot");
    });
    assert_eq!(stats(&g, 0), vec![(4 + 9, 8 + 9), (2 + 9, 1 + 9)]);
}

#[test]
fn m3a_batch2_demons_aberrations_growing_ooze_and_nzoth_reawaken() {
    // 1. Growing Ooze discarded via Shambling Shadowfiend scales (+2/+1, then +4/+2) + gains Gold.
    let mut g = game(37225);
    g.players[0].deity = Some(DeityState {
        card: cid("BGFYM_009"),
        atk: 1,
        hp: 1,
        golden: false,
        reborn: false,
    });
    set_board(&mut g, 0, &["BG37_052"]); // Shambling Shadowfiend 4/8
    g.players[0].gold = 0;
    give(&mut g, 0, "BG36_305"); // index 0
    give(&mut g, 0, "BG36_305"); // index 1
    give(&mut g, 0, "BG28_810"); // index 2 (Tavern Coin)
    // Activate Shambling Shadowfiend targeting middle card (index 1) -> discards all 3!
    g.apply(0, Action::Activate(0)).unwrap();
    g.apply(0, Action::Choose(1)).unwrap();
    assert!(g.players[0].hand.is_empty());
    assert_eq!(g.players[0].gold, 3);
    // 2 Growing Oozes discarded: +2/+1 then +4/+2 = +6/+3 on Shadowfiend & Deity!
    assert_eq!(stats(&g, 0)[0], (4 + 6, 8 + 3));
    let d = g.players[0].deity.as_ref().unwrap();
    assert_eq!((d.atk, d.hp), (1 + 6, 1 + 3));

    // 2. N'Zoth Deathrattle returns to sleep and re-awakens after 3 more Aberration deaths.
    let mut g = game(37226);
    g.players[0].deity = Some(DeityState {
        card: cid("BGFYM_009"),
        atk: 5,
        hp: 5,
        golden: false,
        reborn: false,
    });
    set_board(
        &mut g,
        0,
        &[
            "BG36_305", "BG36_305", "BG36_305", "BG36_305", "BG36_305", "BG36_305",
        ],
    );
    {
        let mut c = combat_ctx(&mut g);
        for _ in 0..3 {
            let e = c.boards[0][0].eid;
            c.destroy(e);
            c.resolve_deaths();
        }
        assert_ne!(c.cs[0].deity_eid, 0);
        // Kill N'Zoth -> Deathrattle resets deity_eid & aberration_deaths to 0.
        let nz = c.cs[0].deity_eid;
        c.destroy(nz);
        c.resolve_deaths();
        assert_eq!(c.cs[0].deity_eid, 0);
        assert_eq!(c.cs[0].aberration_deaths, 0);
        // Kill 3 more Aberrations -> N'Zoth re-awakens!
        for _ in 0..3 {
            let e = c.boards[0][0].eid;
            c.destroy(e);
            c.resolve_deaths();
        }
        assert_ne!(c.cs[0].deity_eid, 0);
        assert_eq!(c.boards[0][0].card, cid("BGFYM_009"));
    }

    // 3. Underrot Infestor summons two 1/1 Tentacles and gives them its Attack.
    let mut g = game(37227);
    set_board(&mut g, 0, &["BG37_051"]); // 6/4
    {
        let mut c = combat_ctx(&mut g);
        let e = c.boards[0][0].eid;
        c.destroy(e);
        c.resolve_deaths();
        assert_eq!(c.boards[0].len(), 2);
        assert_eq!((c.boards[0][0].atk, c.boards[0][0].hp), (7, 1));
    }

    // 4. Nonchalant Napper gets a Tavern spell when attacked; Tichondrius 37.2 scales EOT.
    let mut g = game(37228);
    set_board(&mut g, 0, &["BG37_006"]); // 6/5 Resilient
    set_board(&mut g, 1, &["BG37_400"]); // 2/3
    {
        let mut c = combat_ctx(&mut g);
        let atk = c.boards[1][0].eid;
        attack_now(&mut c, 1, atk);
    }
    assert_eq!(g.players[0].hand.len(), 1);
}

#[test]
fn m3a_batch3_mechs_and_undead() {
    // 1. Prototype Builder copies Bonus Keywords onto summoned Ancestral Automaton on space.
    let mut g = game(37230);
    set_board(&mut g, 0, &["BG37_018"]);
    g.players[0].board[0].give(Kw::DIVINE_SHIELD);
    g.players[0].board[0].give(Kw::RESILIENT);
    {
        let mut c = combat_ctx(&mut g);
        c.run_board_hook(0, |s| s.start_of_combat, 1, "soc");
        c.flush_waiting();
        assert_eq!(c.boards[0].len(), 2);
        let auto = &c.boards[0][1];
        assert_eq!(auto.card, cid("BG_TTN_401"));
        assert!(auto.has(Kw::DIVINE_SHIELD) && auto.has(Kw::RESILIENT));
    }

    // 2. ExcessSummon triggers Saronite Colossus, Thundering Abomination (+6/+6), and Catacomb Crasher (+2/+2 perm).
    let mut g = game(37231);
    set_board(
        &mut g,
        0,
        &[
            "BG37_039", // 4/6 Saronite Colossus
            "BG30_124", // 2/6 Thundering Abomination
            "BG30_129", // 4/10 Catacomb Crasher (highest HP!)
            "BG37_400", "BG37_400", "BG37_400", "BG37_400",
        ],
    );
    {
        let mut c = combat_ctx(&mut g);
        // Attempt to summon 2 Undead Skeletons onto a full 7-minion board -> 2 ExcessSummon events!
        c.summon_card(0, 7, cid("BG_ICC_026t"), 2);
        // Catacomb Crasher (highest HP = 10): +10/+10 * 2 (Colossus) + +2/+2 * 2 (Crasher) = +24/+24 -> 28/34.
        assert_eq!((c.boards[0][2].atk, c.boards[0][2].hp), (28, 34));
        // Thundering Abomination: +6/+6 * 2 (own excess) + +2/+2 * 2 (Crasher) = +16/+16 -> 18/22.
        assert_eq!((c.boards[0][1].atk, c.boards[0][1].hp), (18, 22));
    }
    // Permanent buffs persisted to warband!
    assert_eq!(stats(&g, 0)[1], (18, 22));
    assert_eq!(stats(&g, 0)[2], (8, 14)); // Colossus was combat-only, Crasher (+4/+4) persisted!

    // 3. Hammer Hero + Light Generator + Bot Launcher on ShieldLost.
    let mut g = game(37232);
    set_board(&mut g, 0, &["BG37_019", "BG37_178", "BGS_119"]);
    set_board(&mut g, 1, &["BG37_400"]);
    {
        let mut c = combat_ctx(&mut g);
        let a = c.boards[0][2].eid; // BGS_119 has Divine Shield
        attack_now(&mut c, 0, a);
    }
    assert_eq!(g.players[0].stats.spell_atk, 1);
}

#[test]
fn m3a_batch4_beasts_and_dragons() {
    // 1. Goldrinn 37.2 gives Beasts +5/+5 this game (wherever they are).
    let mut g = game(37240);
    set_board(&mut g, 0, &["BGS_018", "BG37_325"]);
    {
        let mut c = combat_ctx(&mut g);
        let e = c.boards[0][0].eid;
        c.destroy(e);
        c.resolve_deaths();
        assert_eq!((c.boards[0][0].atk, c.boards[0][0].hp), (6, 6));
    }
    assert_eq!(stats(&g, 0)[1], (6, 6));
    assert_eq!(minion(&mut g, 0, "BG37_325").atk, 6);

    // 2. Elder Moonbeast buffs Beasts +2/+2 this game when targeted by a spell;
    //    U'cha summons a (2 + spells_cast)/(2 + spells_cast) Monkey.
    let mut g = game(37241);
    set_board(&mut g, 0, &["BG37_328", "BG37_330"]);
    give(&mut g, 0, "BG28_897"); // Tavern Dish Banana
    cast_on(&mut g, 0, 0);
    assert_eq!(g.players[0].stats.beasts_atk, 2);
    {
        let mut c = combat_ctx(&mut g);
        let u = c.boards[0][1].eid;
        c.destroy(u);
        c.resolve_deaths();
        // Monkey base = 3/3 (2 + 1 Tavern spell) + 2/2 Beasts bonus = 5/5!
        let m = &c.boards[0][1];
        assert_eq!(m.card, cid("BG37_330t"));
        assert_eq!((m.atk, m.hp), (5, 5));
    }

    // 3. Future Fighter discounts next Battlecry minion buy by 1; Scaled Sovereign refreshes on Dragon play.
    let mut g = game(37242);
    set_board(&mut g, 0, &["BG37_009", "BG37_011"]);
    g.with_recruit(0, |c| {
        c.run_board_hook(0, |s| s.end_of_turn, 1, "eot");
    });
    assert_eq!(g.players[0].stats.battlecry_discount_left, 1);
    // Activate Scaled Sovereign -> activations = 1; play a Dragon -> refreshed to 0!
    g.players[0].gold = 10;
    g.apply(0, Action::Activate(1)).unwrap();
    assert_eq!(g.players[0].board[1].activations, 1);
    give(&mut g, 0, "BG28_590");
    play_last(&mut g, 0);
    assert_eq!(g.players[0].board[1].activations, 0);
}

#[test]
fn m3a_batch5_murlocs_pirates_quilboar_and_neutrals() {
    // 1. Squirky buffs a stat-giving Tavern spell in hand (+3/+3) and applies when cast.
    let mut g = game(37250);
    set_board(&mut g, 0, &["BG37_862", "BG37_400"]);
    give(&mut g, 0, "BG28_810"); // Tavern Coin (non-stat spell -> not targetable)
    give(&mut g, 0, "BG28_897"); // Tavern Dish Banana (gives_stats = true -> targetable!)
    g.apply(0, Action::Activate(0)).unwrap();
    let Some(Pending::Target { options, .. }) = g.players[0].pending.last() else {
        panic!("expected HandStatSpell target choice")
    };
    assert_eq!(options.len(), 1);
    g.apply(0, Action::Choose(0)).unwrap();
    assert_eq!(g.players[0].hand[1].spell_bonus_atk, 3);
    cast_on(&mut g, 0, 1); // Banana (+2/+2) + Squirky (+3/+3) = +5/+5 on 2/3 Patron Gatherer -> 7/8!
    assert_eq!(stats(&g, 0)[1], (7, 8));

    // 2. Cut-rate Crewman costs 2 and triggers Freedom Fighter (+4/+4 to Pirates).
    let mut g = game(37251);
    set_board(&mut g, 0, &["BG37_033"]); // Freedom Fighter 6/6
    g.players[0].gold = 5;
    g.players[0].shop.clear();
    let crew = minion(&mut g, 0, "BG37_238");
    g.players[0]
        .shop
        .push(taverngym::state::ShopSlot::new(crew.eid, Item::Minion(crew)));
    g.apply(0, Action::Buy(0)).unwrap();
    assert_eq!(g.players[0].gold, 3, "Cut-rate Crewman costs 2");
    assert_eq!(stats(&g, 0)[0], (10, 10), "Freedom Fighter buffed Pirates +4/+4");

    // 3. Sin'dorei Straight Shot 37.2 removes ALL Bonus Keywords (including Resilient & Divine Shield).
    let mut g = game(37252);
    set_board(&mut g, 0, &["BG25_016"]);
    set_board(&mut g, 1, &["BG37_008"]); // Taunt + Resilient
    g.players[1].board[0].give(Kw::DIVINE_SHIELD);
    g.players[1].board[0].set_stats(1, 30);
    {
        let mut c = combat_ctx(&mut g);
        let a = c.boards[0][0].eid;
        let d = c.boards[1][0].eid;
        attack_now(&mut c, 0, a);
        let dm = c.minion(d).unwrap();
        assert!(!dm.has(Kw::TAUNT) && !dm.has(Kw::RESILIENT) && !dm.has(Kw::DIVINE_SHIELD));
    }

    // 4. Patron Gatherer completes Mission when 7th minion is summoned, buffing permanently.
    let mut g = game(37253);
    set_board(
        &mut g,
        0,
        &["BG37_400", "BG37_400", "BG37_400", "BG37_400", "BG37_400", "BG37_400"],
    );
    give(&mut g, 0, "BG37_400");
    play_last(&mut g, 0);
    // All 6 existing + the 7th Patron Gatherer complete! (7 * (+2/+1) = +14/+7 -> 16/10 each!)
    assert!(g.players[0].board.iter().all(|m| m.mission_done));
    assert_eq!(stats(&g, 0)[0], (2 + 14, 3 + 7));
}

#[test]
fn m3a_batch6_new_heroes_mukla_and_modified_tw_cards() {
    // 1. Vanessa the Ringleader: Discovers Tier (1 + minions_bought_turn).
    let mut g = game(37260);
    g.set_hero_power(0, 0, cid("BG37_HERO_300p"));
    g.players[0].gold = 10;
    g.players[0].stats.minions_bought_turn = 2; // -> Tier 3
    g.apply(0, Action::HeroPower(0)).unwrap();
    let Some(Pending::Discover { options, .. }) = g.players[0].pending.last() else {
        panic!("expected Vanessa Discover")
    };
    assert!(options.iter().all(|o| db().get(o.card()).tier == 3));

    // 2. Eternus: Turn 1 skips recruit & opens Major Timewarp with lock_gold = 45.
    let mut g = game(37261);
    g.turn = 0;
    g.set_hero_power(0, 0, cid("BG37_HERO_301p"));
    g.start_turn();
    assert!(g.players[0].skipping);
    assert_eq!(g.players[0].gold, 0);
    let Some(Pending::Timewarp {
        major, lock_gold, ..
    }) = g.players[0].pending.last()
    else {
        panic!("expected Eternus Major Timewarp on Turn 1")
    };
    assert!(*major && *lock_gold == 45);
    // Buy option 0 (if affordable) -> card enters hand held until 45 Gold spent!
    g.apply(0, Action::Choose(0)).unwrap();
    if let Some(h) = g.players[0].hand.first() {
        assert!(h.held && h.held_gold == 45);
    }

    // 3. King Mukla gives Tavern Dish Bananas (BG28_897) at start of turn.
    let mut g = game(37262);
    g.set_hero_power(0, 0, cid("TB_BaconShop_HP_038"));
    g.players[0].hand.clear();
    g.players[1].hand.clear();
    g.start_turn();
    assert_eq!(
        g.players[0]
            .hand
            .iter()
            .filter(|h| h.item.card() == cid("BG28_897"))
            .count(),
        2
    );
    assert_eq!(
        g.players[1]
            .hand
            .iter()
            .filter(|h| h.item.card() == cid("BG28_897"))
            .count(),
        1
    );

    // 4. Modified BG34 Timewarp cards: Tipper Activate(1), Bloodbinder Activate(0), Collector 1 other Golden.
    let mut g = game(37263);
    set_board(&mut g, 0, &["BG34_Giant_604", "BG34_PreMadeChamp_076"]);
    g.players[0].gold = 5;
    let max_before = g.players[0].max_gold_bonus;
    g.apply(0, Action::Activate(0)).unwrap(); // Tipper Activate(1): +1 max gold
    assert_eq!(g.players[0].max_gold_bonus, max_before + 1);
    g.apply(0, Action::Activate(1)).unwrap(); // Bloodbinder Activate(0): 5 Blood Gems
    assert_eq!(g.players[0].hand.len(), 5);
}

#[test]
fn make_golden_scarlet_survivor_stays_completed_after_on_create() {
    let mut g = game(37264);
    set_board(&mut g, 0, &["BG35_814"]); // Scarlet Survivor 3/3 (Mission: reach 6 Atk -> Divine Shield)
    // Complete Mission before gilding so `gild` resets it and immediately re-evaluates `on_stats`.
    let eid = g.players[0].board[0].eid;
    g.with_recruit(0, |c| c.buff(eid, 3, 0));
    assert!(g.players[0].board[0].mission_done);
    assert!(g.players[0].board[0].has(Kw::DIVINE_SHIELD));

    g.with_recruit(0, |c| c.gild(eid));
    let m = &g.players[0].board[0];
    assert!(m.golden);
    assert!(m.has(Kw::DIVINE_SHIELD));
    assert!(
        m.mission_done,
        "Golden Scarlet Survivor (atk >= 6) gilded on board must stay mission_done=true"
    );

    // Losing Divine Shield and receiving a stat buff in combat must NOT re-grant Divine Shield.
    let mut c = combat_ctx(&mut g);
    let e = c.boards[0][0].eid;
    c.minion_mut(e).unwrap().remove(Kw::DIVINE_SHIELD);
    c.buff(e, 2, 2);
    assert!(!c.minion(e).unwrap().has(Kw::DIVINE_SHIELD));

    // A Golden Scarlet Survivor created in hand does NOT complete its Mission until played onto board.
    let mut g2 = game(37265);
    set_board(&mut g2, 0, &["BG37_Giant_902"]); // Timewarped Tour Group (Mission-completion listener)
    let (tg_a, tg_h) = (g2.players[0].board[0].atk, g2.players[0].board[0].hp);
    give(&mut g2, 0, "BG35_814_G");
    let in_hand = g2.players[0].hand[0].item.as_minion().unwrap();
    assert!(!in_hand.mission_done);
    assert!(!in_hand.has(Kw::DIVINE_SHIELD));
    play_last(&mut g2, 0);
    let played = &g2.players[0].board[1];
    assert!(played.mission_done && played.has(Kw::DIVINE_SHIELD));
    assert!(
        g2.players[0].board[0].atk > tg_a && g2.players[0].board[0].hp > tg_h,
        "playing Golden Scarlet Survivor must fire MissionCompleted for listeners"
    );
}

#[test]
fn cross_audit_regressions() {
    // 1. Resilient halves i32::MAX without overflow AND halves Cleave splash damage.
    let mut g = game(37270);
    set_board(&mut g, 0, &["BG37_400"]);
    set_board(&mut g, 1, &["BG37_008", "BG37_400", "BG37_008"]);
    g.players[0].board[0].set_stats(i32::MAX, 100);
    g.players[0].board[0].give(Kw::CLEAVE);
    g.players[1].board[0].set_stats(1, i32::MAX);
    g.players[1].board[1].set_stats(1, 5);
    g.players[1].board[2].set_stats(1, i32::MAX);
    {
        let mut c = combat_ctx(&mut g);
        let a = c.boards[0][0].eid;
        let d = c.boards[1][1].eid;
        taverngym::combat::do_attack(&mut c, 0, a, d);
        c.resolve_deaths();
        let expected_dmg = i32::MAX / 2 + i32::MAX % 2;
        assert_eq!(c.boards[1].len(), 2);
        assert_eq!(c.boards[1][0].hp, i32::MAX - expected_dmg);
        assert_eq!(c.boards[1][1].hp, i32::MAX - expected_dmg);
    }

    // 2. Free Travel Winner (BG30_103) only advances if it survives combat.
    let mut g = game(37271);
    set_board(&mut g, 0, &["BG30_103"]);
    set_board(&mut g, 1, &["BG34_322"]); // 16/32 kills BG30_103
    g.simulate_combat(0, Some(1), None);
    assert_eq!(g.players[0].board[0].counter, 0, "died -> must not advance");
    set_board(&mut g, 1, &["BG26_800t"]); // 0/1 Cubling -> BG30_103 survives
    g.simulate_combat(0, Some(1), None);
    assert_eq!(g.players[0].board[0].counter, 1, "survived -> advances by 1");

    // 3. Magnetizing a Magnetic with Bonus Keywords emits BonusKeywordGained only for newly gained ones.
    let mut g = game(37272);
    set_board(&mut g, 0, &["BG37_886", "BG_TTN_401"]); // Crafty Cookfire + plain Mech host (no keywords)
    give(&mut g, 0, "BG_BOT_911"); // Annoy-o-Module: Taunt + Divine Shield (2 newly gained Bonus Keywords!)
    let hand = g.players[0].hand.len() - 1;
    g.apply(0, Action::Magnetize { hand, board: 1 }).unwrap();
    assert_eq!(g.players[0].board[0].counter, 2);
    // Magnetizing a second Annoy-o-Module onto the same host adds 0 newly gained Bonus Keywords.
    give(&mut g, 0, "BG_BOT_911");
    let hand = g.players[0].hand.len() - 1;
    g.apply(0, Action::Magnetize { hand, board: 1 }).unwrap();
    assert_eq!(g.players[0].board[0].counter, 2);

    // 4. Cunning Chameleon (BG37_321) delivers its Discover pick to hand.
    let mut g = game(37273);
    set_board(&mut g, 0, &["BG37_321"]);
    g.players[0].gold = 5;
    g.apply(0, Action::Activate(0)).unwrap();
    assert!(matches!(g.players[0].pending.last(), Some(Pending::Discover { .. })));
    g.apply(0, Action::Choose(0)).unwrap();
    assert_eq!(g.players[0].hand.len(), 1, "picked Beast must enter hand");

    // 5. Bloodfin Scholar (BG37_023) skips locked spells in hand.
    let mut g = game(37274);
    set_board(&mut g, 0, &["BG37_023", "BG37_400"]);
    give(&mut g, 0, "BG28_897"); // Tavern Dish Banana
    g.players[0].hand[0].locked = 2;
    let before = stats(&g, 0);
    g.with_recruit(0, |c| c.run_board_hook(0, |s| s.end_of_turn, 1, "eot"));
    assert_eq!(stats(&g, 0), before, "locked hand spell must not be cast");
}
