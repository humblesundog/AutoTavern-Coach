//! Patch 37.2 Timewarped Tavern integration tests.

mod common;
use common::*;
use taverngym::debug::live_text;
use taverngym::script::{Shown, flag, script};

fn board_text(g: &mut Game, index: usize) -> Option<String> {
    let minion = g.players[0].board[index].clone();
    g.with_recruit(0, |c| {
        let shown = Shown {
            side: 0,
            card: minion.card,
            golden: minion.golden,
            minion: Some(&minion),
            data: 0,
        };
        live_text(c, &shown).map(|text| text.0)
    })
}

#[test]
fn catalog_cards_and_golden_forms_all_have_scripts() {
    let catalog = [
        "BG34_Giant_201",
        "BG34_Giant_324",
        "BG34_Giant_331",
        "BG34_Giant_362",
        "BG34_Giant_585",
        "BG34_Treasure_610",
        "BG37_170",
        "BG37_176",
        "BG37_181",
        "BG37_515",
        "BG37_516",
        "BG37_Giant_170",
        "BG37_Giant_171",
        "BG37_Giant_172",
        "BG37_Giant_230",
        "BG37_Giant_231",
        "BG37_Giant_232",
        "BG37_Giant_233",
        "BG37_Giant_300",
        "BG37_Giant_301",
        "BG37_Giant_302",
        "BG37_Giant_303",
        "BG37_Giant_304",
        "BG37_Giant_305",
        "BG37_Giant_306",
        "BG37_Giant_307",
        "BG37_Giant_400",
        "BG37_Giant_401",
        "BG37_Giant_402",
        "BG37_Giant_500",
        "BG37_Giant_502",
        "BG37_Giant_503",
        "BG37_Giant_520",
        "BG37_Giant_521",
        "BG37_Giant_522",
        "BG37_Giant_523",
        "BG37_Giant_524",
        "BG37_Giant_525",
        "BG37_Giant_526",
        "BG37_Giant_528",
        "BG37_Giant_529",
        "BG37_Giant_531",
        "BG37_Giant_532",
        "BG37_Giant_533",
        "BG37_Giant_534",
        "BG37_Giant_535",
        "BG37_Giant_801",
        "BG37_Giant_805",
        "BG37_Giant_806",
        "BG37_Giant_810",
        "BG37_Giant_811",
        "BG37_Giant_812",
        "BG37_Giant_815",
        "BG37_Giant_816",
        "BG37_Giant_820",
        "BG37_Giant_822",
        "BG37_Giant_823",
        "BG37_Giant_825",
        "BG37_Giant_826",
        "BG37_Giant_830",
        "BG37_Giant_831",
        "BG37_Giant_835",
        "BG37_Giant_836",
        "BG37_Giant_880",
        "BG37_Giant_882",
        "BG37_Giant_885",
        "BG37_Giant_886",
        "BG37_Giant_887",
        "BG37_Giant_889",
        "BG37_Giant_891",
        "BG37_Giant_892",
        "BG37_Giant_893",
        "BG37_Giant_894",
        "BG37_Giant_895",
        "BG37_Giant_896",
        "BG37_Giant_897",
        "BG37_Giant_899",
        "BG37_Giant_900",
        "BG37_Giant_901",
        "BG37_Giant_902",
        "BG37_Giant_910",
        "BG37_Giant_911",
        "BG37_HeroPowerSpell_000",
        "BG37_HeroPowerSpell_001",
        "BG37_HeroPowerSpell_003",
        "BG37_HeroPowerSpell_004",
        "BG37_HeroPowerSpell_005",
    ];
    assert_eq!(catalog.len(), 87);
    let mut missing = Vec::new();
    for id in catalog {
        let card = cid(id);
        let def = db().get(card);
        assert!(def.pools.timewarp, "{id} is missing from the Timewarp pool");
        if script(card).is_none() {
            missing.push(id);
            continue;
        }
        if def.is_minion() {
            let golden = db().golden_of(card);
            assert_ne!(golden, card, "{id} has no Golden card");
            assert!(script(golden).is_some(), "{id} has no Golden script");
        }
    }
    assert!(missing.is_empty(), "missing Timewarp scripts: {missing:?}");
}

#[test]
fn muscle_o_tron_completes_its_mission_once_with_the_printed_multiplier() {
    for (id, multiplier) in [("BG37_170", 2), ("BG37_170_G", 3)] {
        let mut g = game(37210);
        set_board(&mut g, 0, &[id, "BG37_Giant_532"]);
        let magnet = "BG37_Giant_532";
        let mag = db().get(cid(magnet));
        let initial = stats(&g, 0)[0];

        give(&mut g, 0, magnet);
        g.apply(0, Action::Magnetize { hand: 0, board: 1 }).unwrap();
        assert_eq!(
            board_text(&mut g, 0),
            None,
            "another host cannot progress the Mission"
        );

        for left in [2, 1, 0] {
            give(&mut g, 0, magnet);
            g.apply(0, Action::Magnetize { hand: 0, board: 0 }).unwrap();
            assert_eq!(g.players[0].board[0].mission_done, left == 0);
            if left > 0 {
                let text = board_text(&mut g, 0).unwrap();
                assert!(text.contains(&format!("({left} left!)")), "{id}: {text}");
            }
        }
        let mission_stats = (
            (initial.0 + 3 * mag.atk) * multiplier,
            (initial.1 + 3 * mag.hp) * multiplier,
        );
        assert_eq!(stats(&g, 0)[0], mission_stats);
        assert!(g.players[0].board[0].has(Kw::RESILIENT));

        give(&mut g, 0, magnet);
        g.apply(0, Action::Magnetize { hand: 0, board: 0 }).unwrap();
        assert_eq!(
            stats(&g, 0)[0],
            (mission_stats.0 + mag.atk, mission_stats.1 + mag.hp),
            "the completed Mission fires only once"
        );
    }
}

#[test]
fn cutlassier_counts_only_successful_hand_additions_and_completes_once() {
    for (id, bonus) in [("BG37_516", 5), ("BG37_516_G", 10)] {
        let mut g = game(37211);
        set_board(&mut g, 0, &[id, "BG_ICC_026t"]);
        g.cfg.hand_size = 1;
        give(&mut g, 0, "BG28_897");
        assert!(
            g.with_recruit(0, |c| c.give_card(0, cid("BG28_897")))
                .is_none()
        );
        assert!(board_text(&mut g, 0).unwrap().contains("(14 left!)"));
        cast_on(&mut g, 0, 1);
        for _ in 1..14 {
            give(&mut g, 0, "BG28_897");
            cast_on(&mut g, 0, 1);
        }
        assert!(!g.players[0].board[0].mission_done);
        assert!(board_text(&mut g, 0).unwrap().contains("(1 left!)"));
        assert_eq!(g.with_recruit(0, |c| c.spell_extra(0)), (0, 0));
        give(&mut g, 0, "BG28_897");
        assert!(g.players[0].board[0].mission_done);
        assert_eq!(g.with_recruit(0, |c| c.spell_extra(0)), (bonus, bonus));
        cast_on(&mut g, 0, 1);
        give(&mut g, 0, "BG28_897");
        assert_eq!(g.with_recruit(0, |c| c.spell_extra(0)), (bonus, bonus));
    }
}

#[test]
fn hardlight_gains_attack_for_each_friendly_shield_hit() {
    for (id, multiplier) in [("BG37_176", 1), ("BG37_176_G", 2)] {
        let mut g = game(37212);
        set_board(&mut g, 0, &[id, "BG_ICC_026t"]);
        set_board(&mut g, 1, &["BG_ICC_026t"]);
        let mut c = combat_ctx(&mut g);
        let hardlight = c.boards[0][0].eid;
        let friendly = c.boards[0][1].eid;
        let enemy = c.boards[1][0].eid;
        let printed_attack = c.boards[0][0].atk;
        assert!(c.boards[0][0].has(Kw::DIVINE_SHIELD), "{id}");
        c.give_kw(friendly, Kw::DIVINE_SHIELD);
        c.minion_mut(friendly).unwrap().shield_hits = 2;
        c.give_kw(enemy, Kw::DIVINE_SHIELD);

        assert_eq!(c.damage(friendly, enemy, 8), 0);
        assert_eq!(c.damage(enemy, friendly, 4), 0);
        assert!(c.minion(friendly).unwrap().has(Kw::DIVINE_SHIELD));
        assert_eq!(
            c.minion(hardlight).unwrap().atk,
            printed_attack + 4 * multiplier
        );
        assert_eq!(c.damage(enemy, friendly, 7), 0);
        assert!(!c.minion(friendly).unwrap().has(Kw::DIVINE_SHIELD));
        assert_eq!(c.damage(enemy, hardlight, 3), 0);
        assert_eq!(
            c.minion(hardlight).unwrap().atk,
            printed_attack + 14 * multiplier
        );
    }
}

#[test]
fn endurer_grants_resilient_until_next_turn_with_separate_golden_limit() {
    for (id, limit) in [("BG37_Giant_811", 3), ("BG37_Giant_811_G", 6)] {
        let mut g = game(37213);
        set_board(
            &mut g,
            0,
            &[
                id,
                "BG_ICC_026t",
                "BG_ICC_026t",
                "BG_ICC_026t",
                "BG_ICC_026t",
                "BG_ICC_026t",
                "BG_ICC_026t",
            ],
        );
        for target in 0..=limit {
            give(&mut g, 0, "BG20_GEM");
            cast_on(&mut g, 0, target);
            assert_eq!(
                g.players[0].board[target].has(Kw::RESILIENT),
                target < limit
            );
        }
        let mut c = combat_ctx(&mut g);
        let defender = c.boards[0][0].eid;
        assert_eq!(c.damage_attack(0, defender, 5), 3);
        drop(c);
        end_turn_all(&mut g);
        assert!(g.players[0].board.iter().all(|m| !m.has(Kw::RESILIENT)));

        give(&mut g, 0, "BG20_GEM");
        cast_on(&mut g, 0, 0);
        assert!(g.players[0].board[0].has(Kw::RESILIENT));
    }
}

#[test]
fn story_grants_all_bonus_keywords_that_recyclebot_copies_on_sell() {
    for (id, count) in [("BG37_Giant_170", 1), ("BG37_Giant_170_G", 2)] {
        let mut g = game(37214);
        set_board(&mut g, 0, &[id]);
        let printed_stats = stats(&g, 0)[0];
        give(&mut g, 0, "BG37_Giant_889");
        cast_on(&mut g, 0, 0);
        for keyword in Kw::BONUS {
            assert!(g.players[0].board[0].bonus_kw.has(keyword), "{keyword:?}");
        }
        g.apply(0, Action::Sell(0)).unwrap();
        assert_eq!(g.players[0].hand.len(), count);
        for hand in &g.players[0].hand {
            let satellite = hand.item.as_minion().unwrap();
            assert!(db().get(satellite.card).name.contains("Satellite"));
            assert_eq!((satellite.atk, satellite.hp), printed_stats);
            for keyword in Kw::BONUS {
                assert!(satellite.has(keyword), "{keyword:?}");
            }
        }
    }
}

#[test]
fn amalgadon_summons_the_printed_number_of_plants_and_respects_board_capacity() {
    for (id, count) in [("BG37_Giant_900", 2), ("BG37_Giant_900_G", 4)] {
        for (other_count, expected_plants) in [(0, count), (6, 1)] {
            let mut g = game(37215);
            let mut cards = vec![id];
            cards.extend(std::iter::repeat_n("BG_ICC_026t", other_count));
            set_board(&mut g, 0, &cards);
            let mut c = combat_ctx(&mut g);
            let eid = c.boards[0][0].eid;
            c.destroy(eid);
            c.resolve_deaths();

            let plants: Vec<_> = c.boards[0]
                .iter()
                .filter(|m| m.card == cid("UNG_999t2t1"))
                .collect();
            assert_eq!(plants.len(), expected_plants);
            assert!(plants.iter().all(|m| (m.atk, m.hp) == (1, 1)));
            assert_eq!(c.boards[0].len(), other_count + expected_plants);
        }
    }
}

#[test]
fn fruit_vendor_uses_its_activation_once_and_doubles_the_bananas() {
    for (id, count) in [("BG37_Giant_301", 3), ("BG37_Giant_301_G", 6)] {
        let mut g = game(37216);
        set_board(&mut g, 0, &[id]);
        let gold = g.players[0].gold;
        g.apply(0, Action::Activate(0)).unwrap();
        assert_eq!(g.players[0].gold, gold);
        assert_eq!(g.players[0].hand.len(), count);
        assert!(
            g.players[0]
                .hand
                .iter()
                .all(|h| h.item.card() == cid("BG28_897"))
        );
        assert!(g.apply(0, Action::Activate(0)).is_err());
    }
}

#[test]
fn telescope_discovers_the_most_common_type_with_an_attached_dark_gift() {
    let mut g = game(37217);
    g.turn = 6;
    g.players[0].tier = 6;
    let race = Races::ALL
        .iter()
        .find(|race| {
            g.lobby_races.intersects(*race)
                && g.universe
                    .iter()
                    .filter(|c| db().get(**c).races == *race)
                    .count()
                    >= 3
        })
        .unwrap();
    let example = *g
        .universe
        .iter()
        .find(|c| db().get(**c).races == race)
        .unwrap();
    set_board(&mut g, 0, &[db().get(example).id.as_str()]);
    give(&mut g, 0, "BG37_Giant_882");
    play_last(&mut g, 0);

    let Some(Pending::Discover { options, .. }) = g.players[0].pending.last() else {
        panic!("expected a Dark Gift Discover");
    };
    assert_eq!(options.len(), 3);
    for item in options {
        let minion = item.as_minion().unwrap();
        assert!(minion.races.intersects(race));
        assert_eq!(minion.attached.len(), 1);
        assert!(g.gift_universe.contains(&minion.attached[0]));
    }
    let offered_gift = options[0].as_minion().unwrap().attached[0];
    g.apply(0, Action::Choose(0)).unwrap();
    let chosen = g.players[0].hand[0].item.as_minion().unwrap();
    assert!(chosen.attached.contains(&offered_gift));
}

#[test]
fn all_five_power_spells_cast_on_purchase_and_set_only_the_second_power() {
    for (spell_id, power) in [
        ("BG37_HeroPowerSpell_000", "Lucky Roll"),
        ("BG37_HeroPowerSpell_001", "Double Time"),
        ("BG37_HeroPowerSpell_003", "Growing Collection"),
        ("BG37_HeroPowerSpell_004", "Alternate Timeline"),
        ("BG37_HeroPowerSpell_005", "Cloning Gallery"),
    ] {
        let mut g = game(37218);
        let primary = g.players[0].hero_power().unwrap();
        let spell = cid(spell_id);
        assert!(script(spell).unwrap().has_flag(flag::CAST_ON_BUY));
        g.turn = 6;
        let cost = db().get(spell).cost;
        g.players[0].pending.push(Pending::Timewarp {
            options: vec![(Item::spell(spell), cost)],
            chronum: cost,
            major: false,
            lock_gold: 0,
        });

        g.apply(0, Action::Choose(0)).unwrap();
        assert_eq!(g.players[0].hero_power(), Some(primary));
        assert_eq!(g.players[0].powers.len(), 2);
        let secondary = g.players[0].powers[1].card;
        assert_eq!(db().get(secondary).name, power);
        assert!(script(secondary).is_some(), "{power} has no script");
        assert!(g.players[0].hand.is_empty());
        if power == "Lucky Roll" {
            let gold = g.players[0].gold;
            g.apply(0, Action::HeroPower(1)).unwrap();
            let roll = g.players[0].gold - gold + db().get(secondary).cost;
            assert!((1..=6).contains(&roll));
            assert!(g.apply(0, Action::HeroPower(1)).is_err());
        }
    }
}

#[test]
fn breakout_battlecry_and_deathrattle_speed_up_the_same_lockbox() {
    for (id, sooner) in [("BG37_Giant_230", 1), ("BG37_Giant_230_G", 2)] {
        let mut g = game(37219);
        let lockbox = cid("BG36_520t");
        let lockbox_turns = |g: &Game| {
            g.players[0]
                .hand
                .iter()
                .filter_map(|h| match h.item {
                    Item::Spell { card, data } if card == lockbox => Some(data),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        for left in [5, 5 - sooner] {
            give(&mut g, 0, id);
            play_last(&mut g, 0);
            assert_eq!(lockbox_turns(&g), [left]);
        }
        {
            let mut c = combat_ctx(&mut g);
            let breakout = c.boards[0][0].eid;
            c.destroy(breakout);
            c.resolve_deaths();
        }
        assert_eq!(lockbox_turns(&g), [5 - 2 * sooner]);
    }
}

#[test]
fn outpourer_casts_one_or_two_elemental_invocations_only_on_elemental_plays() {
    for (id, count) in [("BG37_Giant_835", 1), ("BG37_Giant_835_G", 2)] {
        let mut g = game(37220);
        g.cfg.record_log = true;
        set_board(&mut g, 0, &[id]);
        give(&mut g, 0, "BG_ICC_026t");
        play_last(&mut g, 0);
        assert_eq!(g.players[0].stats.spells_cast, 0);

        let log_start = g.log.len();
        give(&mut g, 0, "BGS_115");
        play_last(&mut g, 0);
        let casts: Vec<_> = g.log[log_start..]
            .iter()
            .filter(|line| line.contains("casts Invocation of"))
            .collect();
        assert_eq!(casts.len(), count);
        assert!(casts.iter().all(|line| line.contains("Sellemental")));
    }
}

#[test]
fn replicator_discards_the_two_rightmost_cards_and_summons_the_same_form() {
    for id in ["BG37_515", "BG37_515_G"] {
        let mut g = game(37221);
        set_board(&mut g, 0, &[id]);
        let kept = "BG_ICC_026t";
        for card in [kept, "BG28_897", "BG20_GEM"] {
            give(&mut g, 0, card);
        }
        {
            let mut c = combat_ctx(&mut g);
            let replicator = c.boards[0][0].eid;
            c.destroy(replicator);
            c.resolve_deaths();
            assert_eq!(c.boards[0].len(), 1);
            assert_eq!(c.boards[0][0].card, cid(id));
            assert_ne!(c.boards[0][0].eid, replicator);
        }
        assert_eq!(g.players[0].stats.cards_discarded, 2);
        assert_eq!(g.players[0].hand.len(), 1);
        assert_eq!(g.players[0].hand[0].item.card(), cid(kept));
    }
}

#[test]
fn golden_nightmare_gives_another_undead_the_golden_summoning_deathrattle() {
    for id in ["BG37_Giant_822", "BG37_Giant_822_G"] {
        let mut g = game(37222);
        set_board(&mut g, 0, &[id, "BG_ICC_026t", "BG36_345"]);
        let mut c = combat_ctx(&mut g);
        let nightmare = c.boards[0][0].eid;
        let undead = c.boards[0][1].eid;
        let typeless = c.boards[0][2].eid;
        c.destroy(nightmare);
        c.resolve_deaths();
        assert_eq!(c.minion(undead).unwrap().gained_dr.len(), 1);
        assert!(c.minion(typeless).unwrap().gained_dr.is_empty());

        c.destroy(undead);
        c.resolve_deaths();
        assert_eq!(c.boards[0].len(), 2);
        assert!(c.boards[0].iter().any(|m| m.card == cid(id)));
    }
}

#[test]
fn graverobber_summons_the_sacrificed_minion_only_until_next_turn() {
    for (id, count) in [("BG37_Giant_825", 1), ("BG37_Giant_825_G", 2)] {
        let mut g = game(37223);
        let target = "BG_ICC_026t";
        set_board(&mut g, 0, &[id, target]);
        g.apply(0, Action::Activate(0)).unwrap();
        g.apply(0, Action::Choose(0)).unwrap();
        assert_eq!(g.players[0].board.len(), 1);

        {
            let mut c = combat_ctx(&mut g);
            let graverobber = c.boards[0][0].eid;
            c.destroy(graverobber);
            c.resolve_deaths();
            assert_eq!(c.boards[0].len(), count);
            assert!(c.boards[0].iter().all(|m| m.card == cid(target)));
        }
        end_turn_all(&mut g);
        let mut c = combat_ctx(&mut g);
        let graverobber = c.boards[0][0].eid;
        c.destroy(graverobber);
        c.resolve_deaths();
        assert!(c.boards[0].is_empty());
    }
}

#[test]
fn scroll_and_piggy_bank_keep_their_purchase_turn_state() {
    use taverngym::content::timewarp;
    use taverngym::state::Item;

    let mut g = game(37224);
    let scroll = cid("BG34_Treasure_610");
    let bank = cid("BG37_Giant_880");
    g.with_recruit(0, |c| {
        timewarp::bought(c, 0, Item::spell(scroll));
        timewarp::bought(c, 0, Item::spell(bank));
    });
    assert_eq!(g.players[0].hand.len(), 2);
    assert_eq!(g.players[0].hand[0].item.card(), scroll);
    let scroll_id = g.players[0].hand[0].hid;
    assert_eq!(g.players[0].hand[1].item.card(), bank);

    end_turn_all(&mut g);
    let replacement = g.players[0]
        .hand
        .iter()
        .find(|h| h.hid == scroll_id)
        .unwrap();
    let definition = taverngym::cards::db().get(replacement.item.card());
    assert!(definition.pools.timewarp && definition.tier == 3 && definition.cost == 2);
    if let Some(m) = replacement.item.as_minion() {
        assert_eq!(m.eid, scroll_id);
    }

    let target = g.players[0]
        .hand
        .iter()
        .find(|h| h.item.card() == bank)
        .unwrap();
    let Item::Spell { data, .. } = target.item else {
        panic!("expected Piggy Bank spell");
    };
    let shown = g.with_recruit(0, |c| {
        live_text(
            c,
            &Shown {
                side: 0,
                card: bank,
                golden: false,
                minion: None,
                data,
            },
        )
    });
    assert!(shown.unwrap().0.starts_with("Gain 3 Gold."));
    let gold = g.players[0].gold;
    assert_eq!(g.players[0].hand.last().unwrap().item.card(), bank);
    play_last(&mut g, 0);
    assert_eq!(g.players[0].gold, gold + 3);
}

#[test]
fn tumor_gains_discarded_minion_keywords_and_stats() {
    for (id, mult) in [("BG37_Giant_525", 1), ("BG37_Giant_525_G", 2)] {
        let mut g = game(37225);
        set_board(&mut g, 0, &[id]);
        let (base_atk, base_hp) = (g.players[0].board[0].atk, g.players[0].board[0].max_hp);
        // Give a buffed minion with Divine Shield + Windfury + Resilient in hand and discard it.
        let mut fodder = g.with_recruit(0, |c| c.new_minion(0, cid("BG_ICC_026t")));
        fodder.atk = 7;
        fodder.max_hp = 9;
        fodder.hp = 9;
        fodder.kw.0 |= Kw::DIVINE_SHIELD.0 | Kw::WINDFURY.0 | Kw::RESILIENT.0;
        g.with_recruit(0, |c| {
            c.add_to_hand(0, taverngym::state::Item::Minion(fodder));
            c.add_to_hand(0, taverngym::state::Item::spell(cid("BG28_810")));
            let spell_hid = c.g.players[0].hand[1].hid;
            let minion_hid = c.g.players[0].hand[0].hid;
            let _ = taverngym::recruit::discard_card(c, 0, spell_hid); // spell should not trigger Tumor
            let _ = taverngym::recruit::discard_card(c, 0, minion_hid); // minion should trigger Tumor
        });
        let tumor = &g.players[0].board[0];
        assert_eq!(tumor.atk, base_atk + 7 * mult);
        assert_eq!(tumor.max_hp, base_hp + 9 * mult);
        assert!(tumor.has(Kw::DIVINE_SHIELD));
        assert!(tumor.has(Kw::WINDFURY));
        assert!(tumor.has(Kw::RESILIENT));
    }
}

#[test]
fn voidpriest_copies_discarded_cards_up_to_turn_cap() {
    for (id, cap) in [("BG37_Giant_529", 3usize), ("BG37_Giant_529_G", 6usize)] {
        let mut g = game(37226);
        set_board(&mut g, 0, &[id]);
        // Discard cap + 1 spells in one turn; first `cap` return a copy, the extra one does not.
        for i in 0..=cap {
            g.with_recruit(0, |c| {
                c.add_to_hand(0, taverngym::state::Item::spell(cid("BG28_810")));
                let hid = c.g.players[0].hand.last().unwrap().hid;
                let _ = taverngym::recruit::discard_card(c, 0, hid);
            });
            let expected = if i < cap { i + 1 } else { cap };
            assert_eq!(g.players[0].hand.len(), expected);
        }
        // Next turn resets the per-turn counter.
        end_turn_all(&mut g);
        g.players[0].hand.clear();
        g.with_recruit(0, |c| {
            let m = c.new_minion(0, cid("BG_ICC_026t"));
            c.add_to_hand(0, taverngym::state::Item::Minion(m));
            let hid = c.g.players[0].hand[0].hid;
            let _ = taverngym::recruit::discard_card(c, 0, hid);
        });
        assert_eq!(g.players[0].hand.len(), 1);
        assert_eq!(g.players[0].hand[0].item.card(), cid("BG_ICC_026t"));
    }
}

#[test]
fn tw_3720_cross_audit_regressions() {
    // 1. Timewarped Emissary (BG37_Giant_524) only triggers on spells aimed at itself.
    let mut g = game(37290);
    set_board(&mut g, 0, &["BG37_Giant_524", "BG37_400"]);
    g.players[0].hand.clear();
    give(&mut g, 0, "BG28_897"); // Banana
    let other_eid = g.players[0].board[1].eid;
    g.with_recruit(0, |c| c.you_cast(0, cid("BG28_897"), 0, other_eid, 0));
    assert_eq!(g.players[0].hand.len(), 1, "spell on another minion must not trigger Emissary");

    // 2. Timewarped Mycologist (BG37_Giant_805) Discover gives only 1 copy, not 2.
    let mut g = game(37291);
    set_board(&mut g, 0, &["BG37_Giant_805"]);
    g.players[0].hand.clear();
    g.apply(0, Action::Activate(0)).unwrap();
    g.apply(0, Action::Choose(0)).unwrap();
    assert_eq!(g.players[0].hand.len(), 1, "Mycologist must not duplicate the Discovered spell");

    // 3. Timewarped Tour Group (BG37_Giant_902) does not double-trigger from its own Mission completion.
    let mut g = game(37292);
    set_board(&mut g, 0, &["BG37_Giant_902"]);
    let (a0, h0) = (g.players[0].board[0].atk, g.players[0].board[0].hp);
    g.with_recruit(0, |c| {
        let eid = c.boards[0][0].eid;
        c.complete_mission(0, eid);
    });
    assert_eq!(
        (g.players[0].board[0].atk, g.players[0].board[0].hp),
        (a0, h0),
        "Tour Group must ignore its own Mission completion"
    );

    // 4. Timewarped Wallow (BG37_Giant_892) uses tier.max(4) at Tier 4 (no Tier 5/6 leak).
    let mut g = game(37293);
    g.players[0].tier = 4;
    set_board(&mut g, 0, &["BG37_Giant_892"]);
    g.players[0].hand.clear();
    end_turn_all(&mut g);
    assert!(
        g.players[0]
            .hand
            .iter()
            .all(|h| db().get(h.item.card()).tier <= 4),
        "Tier 4 Wallow must only discover/grant up to Tier 4 minions"
    );
}
