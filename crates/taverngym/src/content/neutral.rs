//! Neutral minions (phase 1).

use super::*;

fn spell_stats(c: &mut Ctx, side: Side, a: i32, h: i32) {
    if let Some(p) = c.player(side) {
        p.stats.spell_atk = p.stats.spell_atk.saturating_add(a);
        p.stats.spell_hp = p.stats.spell_hp.saturating_add(h);
    }
}

pub fn scripts() -> Vec<(&'static str, Script)> {
    vec![
        // Intrepid Botanist (Patch 37.2): Choose One - Tavern spells give an extra +2 (+4) Attack
        // this game; or +2 (+4) Health.
        (
            "BG32_237",
            Script {
                choose_one: true,
                battlecry: Some(|c, me, _| {
                    if me.opt_a() {
                        spell_stats(c, me.side, 2 * me.g(), 0);
                    }
                    if me.opt_b() {
                        spell_stats(c, me.side, 0, 2 * me.g());
                    }
                }),
                ..E
            },
        ),
        // Decoy Conjurer: Activate (2): steal the 1 (2) highest-Attack minions in the Tavern.
        (
            "BG36_354",
            Script {
                activate: Some((2, TargetSpec::None, |c, me, _| {
                    let Some(p) = c.owner[me.side] else { return };
                    for _ in 0..me.g() {
                        if c.g.players[p].hand.len() >= c.g.cfg.hand_size {
                            return;
                        }
                        let keyed: Vec<(EntityId, i64)> = c.g.players[p]
                            .shop
                            .iter()
                            .filter_map(|s| s.item.as_minion().map(|m| (s.sid, m.atk as i64)))
                            .collect();
                        let Some(sid) = c.pick_max(keyed) else { return };
                        if let Some(m) = c.take_from_shop(me.side, sid) {
                            c.add_to_hand(me.side, Item::Minion(m));
                        }
                    }
                })),
                ..E
            },
        ),
        // Iron Groundskeeper: Battlecry: get 2 (4) Fortify.
        (
            "BG27_000",
            Script {
                battlecry: Some(|c, me, _| give_n(c, me.side, "BG28_503", 2 * me.g() as usize)),
                ..E
            },
        ),
        // Disguised Graverobber: Battlecry: destroy a friendly Undead to get 1 (2) plain copies.
        (
            "BG28_303",
            Script {
                battlecry: Some(|c, me, t| {
                    let Some(card) = c.minion(t).map(|m| db().normal_of(m.card)) else {
                        return;
                    };
                    c.destroy(t);
                    c.resolve_deaths();
                    for _ in 0..me.g() {
                        c.give_card(me.side, card);
                    }
                }),
                battlecry_target: TargetSpec::FriendlyRaceOther(Races::UNDEAD),
                ..E
            },
        ),
        // Fruit Vendor: Activate (1): get 2 (4) Tavern Dish Bananas.
        (
            "BG36_346",
            Script {
                activate: Some((1, TargetSpec::None, |c, me, _| {
                    give_n(c, me.side, "BG28_897", 2 * me.g() as usize)
                })),
                ..E
            },
        ),
        // Sin'dorei Straight Shot (Patch 37.2): Rally: remove all Bonus Keywords from the target.
        (
            "BG25_016",
            Script {
                rally: Some(|c, _, t| {
                    if let Some(m) = c.minion_mut(t) {
                        for k in BONUS_KWS {
                            m.remove(k);
                        }
                        m.shield_hits = 0;
                    }
                }),
                ..E
            },
        ),
        // Humon'gozz: Tavern spells give an extra +1/+2 (+2/+4) (`Ctx::spell_extra`).
        ("BG32_341", E),
        // Heroic Underdog: Rally: gain the target's Attack (double).
        (
            "BG34_604",
            Script {
                rally: Some(|c, me, t| {
                    if let Some(a) = c.minion(t).map(|m| m.atk) {
                        c.buff(me.eid, a.saturating_mul(me.g()), 0);
                    }
                }),
                ..E
            },
        ),
        // Rodeo Performer: Battlecry: Discover 1 (2) Tavern spells.
        (
            "BG28_550",
            Script {
                battlecry: Some(|c, me, _| {
                    let tier = c.tier(me.side);
                    for _ in 0..me.g() {
                        c.discover_spell(me.side, me.card, 3, |d| d.tier <= tier);
                    }
                }),
                ..E
            },
        ),
        // Cataclysmic Harbinger: end of turn, get 1 (2) copies of the last Tavern spell cast.
        (
            "BG35_123",
            Script {
                end_of_turn: Some(|c, me| {
                    give_last_tavern_spell(c, me.side, me.g());
                }),
                ..E
            },
        ),
        // Balinda Stonehearth: spells on friendly minions cast twice (three times)
        // (`spell_cast_times`).
        ("BG35_883", E),
        // ------------------------------------------------------------------ Patch 37.2 Neutrals
        // Deadly Spore: Venomous.
        ("BGS_131", E),
        // Patron Gatherer: Mission: Fill your warband to give your minions +2/+1 (+4/+2) permanently.
        (
            "BG37_400",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Summoned { side, .. } if *side == me.side)
                        && c.boards[me.side].len() >= c.g.cfg.board_size
                        && c.complete_mission(me.side, me.eid)
                    {
                        for t in c.friendly(me.side) {
                            c.buff_perm(me.side, t, 2 * me.g(), me.g());
                        }
                    }
                }),
                listens: ev::SUMMONED,
                ..E
            },
        ),
        // Free Travel Winner: Mission: Once this minion survives combat, get 1 (2) Triple Rewards.
        // Uses a player-level `persistent_event` watcher for `ev::DIED` (like Timewarped Winner)
        // because the dying minion is removed from `boards` before `Event::Died` is dispatched.
        (
            "BG30_103",
            Script {
                start_of_combat: Some(|c, me| {
                    if let Some(m) = c.minion(me.eid)
                        && !m.mission_done
                    {
                        let base = db().normal_of(me.card);
                        if let Some(p) = c.player_ref(me.side)
                            && !p.effects.iter().any(|fx| fx.card == base)
                        {
                            c.add_player_effect(me.side, base, 1);
                        }
                        if let Some(wm) = c.warband_minion_mut(me.side, me.eid) {
                            wm.counter = 1;
                        }
                    }
                }),
                persistent_event: Some(|c, me, e| {
                    if let Event::Died {
                        side, eid, card, ..
                    } = e
                        && *side == me.side
                        && c.combat
                        && db().normal_of(*card) == me.card
                        && let Some(wm) = c.warband_minion_mut(me.side, *eid)
                    {
                        wm.counter = 0;
                    }
                }),
                persistent_listens: ev::DIED,
                start_of_turn: Some(|c, me| {
                    let survived = c
                        .minion(me.eid)
                        .is_some_and(|m| !m.mission_done && m.counter == 1);
                    if let Some(m) = c.minion_mut(me.eid) {
                        m.counter = 0;
                    }
                    if survived && c.complete_mission(me.side, me.eid) {
                        for _ in 0..me.g() {
                            give_triple_reward(c, me.side);
                        }
                    }
                }),
                ..E
            },
        ),
        // Obsessive Artisan: Mission: Buy 5 cards to Discover 1 (2) Tier 4 minions. (5 left!)
        (
            "BG37_001",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Bought { side, .. } if *side == me.side)
                        && c.advance_mission(me.side, me.eid, 1, 5)
                    {
                        for _ in 0..me.g() {
                            c.discover_minion(me.side, me.card, 3, |d| d.tier == 4);
                        }
                    }
                }),
                listens: ev::BOUGHT,
                shown: Some(|_, sh| vec![5, 4, (5 - sh.counter()).max(0)]),
                ..E
            },
        ),
        // Reef Explorer: Battlecry: Discover 1 (2) minions of a type you don't control.
        (
            "BG23_016",
            Script {
                battlecry: Some(|c, me, _| {
                    let tier = c.tier(me.side);
                    let mut controlled = Races::NONE;
                    for m in c.boards[me.side].iter().filter(|m| m.alive()) {
                        if m.races != Races::ALL {
                            controlled = controlled.union(m.races);
                        }
                    }
                    // Missing lobby types that actually have at least one eligible minion at <= tier.
                    let missing: Vec<Races> = Races::ALL
                        .iter()
                        .filter(|&r| {
                            !controlled.intersects(r)
                                && c.g.universe.iter().any(|card| {
                                    let d = db().get(*card);
                                    d.tier <= tier
                                        && d.races != Races::ALL
                                        && d.races.intersects(r)
                                })
                        })
                        .collect();
                    if missing.is_empty() {
                        return;
                    }
                    if me.golden {
                        // Golden: "Discover 2 minions of a type you don't control" (one chosen missing type).
                        let chosen = *c.g.rng.pick(&missing).unwrap();
                        for _ in 0..2 {
                            c.discover_minion(me.side, me.card, 3, |d| {
                                d.tier <= tier
                                    && d.races != Races::ALL
                                    && d.races.intersects(chosen)
                            });
                        }
                    } else {
                        let missing_mask = missing
                            .iter()
                            .copied()
                            .fold(Races::NONE, |acc, r| acc.union(r));
                        c.discover_minion(me.side, me.card, 3, |d| {
                            d.tier <= tier
                                && d.races != Races::ALL
                                && d.races.intersects(missing_mask)
                        });
                    }
                }),
                ..E
            },
        ),
        // Temple Keeper: Activate (0): Give another minion 2 (4) random Bonus Keywords until next turn.
        (
            "BG37_312",
            Script {
                activate: Some((0, TargetSpec::FriendlyOther, |c, me, t| {
                    for _ in 0..2 * me.g() {
                        let have = c.minion(t).map_or(Kw::NONE, |m| m.kw);
                        let missing: Vec<Kw> =
                            BONUS_KWS.iter().copied().filter(|k| !have.has(*k)).collect();
                        let pool = if missing.is_empty() {
                            BONUS_KWS.to_vec()
                        } else {
                            missing
                        };
                        if let Some(&k) = c.g.rng.pick(&pool) {
                            c.give_kw_temp(t, k);
                        }
                    }
                })),
                ..E
            },
        ),
        // Hog Watcher: Battlecry: Get 1 (2) Blood Gems that also give a Quilboar Divine Shield.
        (
            "BG33_888",
            Script {
                battlecry: Some(|c, me, _| {
                    give_n(c, me.side, "BG20_GEM_DivineShield", me.g() as usize)
                }),
                ..E
            },
        ),
        // Eclectic Musician: At the end of your turn, give a friendly minion of each type +3/+3
        // (+6/+6) and improve this.
        (
            "BG37_318",
            Script {
                end_of_turn: Some(|c, me| {
                    let k = 3i32.saturating_mul(
                        me.g()
                            .saturating_add(c.minion(me.eid).map_or(0, |m| m.counter)),
                    );
                    for (t, _) in one_minion_per_type(c, me.side, |_| true) {
                        c.buff(t, k, k);
                    }
                    c.counter_perm(me.side, me.eid, me.g());
                }),
                flags: flag::IMPROVES,
                shown: Some(|_, sh| {
                    let k = 3i32.saturating_mul(sh.g().saturating_add(sh.counter()));
                    vec![k, k]
                }),
                ..E
            },
        ),
        // Kangor's Apprentice: Deathrattle: Summon plain copies of your first 2 (4) Mechs that died this combat.
        (
            "BGS_012",
            Script {
                deathrattle: Some(|c, me| {
                    let cards: Vec<CardId> = c.cs[me.side]
                        .dead
                        .iter()
                        .filter(|d| d.races.intersects(Races::MECH))
                        .take((2 * me.g()) as usize)
                        .map(|d| d.card)
                        .collect();
                    for (i, card) in cards.into_iter().enumerate() {
                        c.summon_card(me.side, me.pos + i, card, 1);
                    }
                }),
                ..E
            },
        ),
        // Mantid Queen: Venomous. Start of Combat: For each of your minion types, gain +5/+5 and a
        // random Bonus Keyword (twice).
        (
            "BG22_402",
            Script {
                start_of_combat: Some(|c, me| {
                    let n = distinct_type_count(c, me.side);
                    for _ in 0..n.saturating_mul(me.g()) {
                        c.buff(me.eid, 5, 5);
                        give_random_bonus_keyword(c, me.eid);
                    }
                }),
                ..E
            },
        ),
    ]
}
