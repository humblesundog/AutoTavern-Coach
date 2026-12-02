//! Murloc minions (hand-zone mechanics live here: summon from hand, while-in-hand triggers).

use super::*;

pub fn scripts() -> Vec<(&'static str, Script)> {
    vec![
        // Murcules: a kill rewards one random minion in hand (not the leftmost).
        (
            "BG27_023",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Killed { side, killer, .. }
                        if *side == me.side && *killer == me.eid)
                    {
                        let hand = c.hand_minions(me.side);
                        if !hand.is_empty() {
                            let target = hand[c.g.rng.below(hand.len())].0;
                            c.buff(target, 3 * me.g(), 3 * me.g());
                        }
                    }
                }),
                listens: ev::KILLED,
                ..E
            },
        ),
        // Flighty Scout: SoC if in hand, summon a copy (golden: with double stats).
        (
            "BG32_330",
            Script {
                hand_start_of_combat: Some(flighty_scout),
                ..E
            },
        ),
        // Expert Aviator: Rally summon the highest-Attack hand Murloc (golden: 2) for this combat
        // (36.6.3: Murlocs only).
        (
            "BG34_140",
            Script {
                rally: Some(|c, me, _| {
                    let pos = c.pos_right_of(me.eid);
                    for (i, hid) in c
                        .highest_attack_in_hand(me.side, me.g() as usize, |r| {
                            r.intersects(Races::MURLOC)
                        })
                        .into_iter()
                        .enumerate()
                    {
                        c.summon_from_hand(me.side, hid, pos + i);
                    }
                }),
                ..E
            },
        ),
        // Diremuck Forager: SoC summon the highest-Attack Murloc(s) from hand for this combat; the
        // Murloc is chosen when there is space.
        (
            "BG27_556",
            Script {
                start_of_combat: Some(|c, me| {
                    for _ in 0..me.g() {
                        c.when_space(
                            me.side,
                            crate::engine::SpaceReq::FromHandBest(Races::MURLOC),
                        );
                    }
                }),
                ..E
            },
        ),
        // Bream Counter: while in hand, after you play a Murloc, gain +6/+6 (golden +12/+12).
        (
            "BG26_137",
            Script {
                on_event: Some(bream_counter),
                listens: ev::PLAYED,
                listens_in_hand: true,
                ..E
            },
        ),
        // Costume Enthusiast: SoC gain the Attack of the highest-Attack hand minion (golden 2x).
        (
            "BG34_142",
            Script {
                start_of_combat: Some(|c, me| {
                    let best = c
                        .hand_minions(me.side)
                        .into_iter()
                        .map(|(_, a, _)| a)
                        .max()
                        .unwrap_or(0);
                    c.buff(me.eid, best.saturating_mul(me.g()), 0);
                }),
                ..E
            },
        ),
        // Choral Mrrrglr: SoC gain the stats of all hand minions (golden: twice).
        (
            "BG26_354",
            Script {
                start_of_combat: Some(|c, me| {
                    let Some(p) = c.player_ref(me.side) else {
                        return;
                    };
                    let used = &c.cs[me.side].from_hand;
                    let (a, h) = p
                        .hand
                        .iter()
                        .filter(|x| !used.contains(&x.hid))
                        .filter_map(|x| x.item.as_minion())
                        .fold((0, 0), |(a, h), m| (a + m.atk, h + m.max_hp));
                    c.buff(me.eid, a.saturating_mul(me.g()), h.saturating_mul(me.g()));
                }),
                ..E
            },
        ),
        // ------------------------------------------------------------------ Patch 37.2 Murlocs
        // Squirky: Activate (0): Choose a Tavern spell in your hand that gives stats.
        // It gives an extra +3/+3 (+6/+6).
        (
            "BG37_862",
            Script {
                activate: Some((0, TargetSpec::HandStatSpell, |c, me, t| {
                    if let Some(h) = c
                        .player(me.side)
                        .and_then(|p| p.hand.iter_mut().find(|h| h.hid == t))
                    {
                        h.spell_bonus_atk = h.spell_bonus_atk.saturating_add(3 * me.g());
                        h.spell_bonus_hp = h.spell_bonus_hp.saturating_add(3 * me.g());
                    }
                })),
                ..E
            },
        ),
        // Greymist Infiltrator: Mission: Once this takes 20 damage, get 1 (2) Big Brann Plays. (20 left!)
        (
            "BG37_863",
            Script {
                on_event: Some(|c, me, e| {
                    if let Event::Damaged { eid, amount, .. } = e
                        && *eid == me.eid
                        && *amount > 0
                        && c.advance_mission(me.side, me.eid, *amount, 20)
                    {
                        give_n(c, me.side, "BGS_Treasures_030", me.g() as usize);
                    }
                }),
                listens: ev::DAMAGED,
                shown: Some(|_, sh| vec![20, (20 - sh.counter()).max(0)]),
                ..E
            },
        ),
        // Apprentice of Sefin: At the end of your turn, gain +2/+2 (+4/+4) and 1 (2) random Bonus Keywords.
        (
            "BG32_332",
            Script {
                end_of_turn: Some(|c, me| {
                    c.buff(me.eid, 2 * me.g(), 2 * me.g());
                    for _ in 0..me.g() {
                        give_random_bonus_keyword(c, me.eid);
                    }
                }),
                ..E
            },
        ),
        // Deepwater Chieftain: Battlecry and Deathrattle: Get 1 (2) Deepwater Clans.
        (
            "BG35_143",
            Script {
                battlecry: Some(|c, me, _| give_n(c, me.side, "BG35_149", me.g() as usize)),
                deathrattle: Some(|c, me| give_n(c, me.side, "BG35_149", me.g() as usize)),
                ..E
            },
        ),
        // Ambitious Recruit: Battlecry: Give a minion in your hand +6/+6 (+12/+12).
        // (Improved by Tavern spells you've cast this turn!)
        (
            "BG37_864",
            Script {
                battlecry: Some(|c, me, _| {
                    let cast = c
                        .player_ref(me.side)
                        .map_or(0, |p| p.stats.tavern_spells_cast_turn);
                    let k = me.g().saturating_mul(6i32.saturating_add(cast));
                    let cands: Vec<EntityId> = c
                        .player_ref(me.side)
                        .map(|p| {
                            p.hand
                                .iter()
                                .filter(|h| h.item.as_minion().is_some())
                                .map(|h| h.hid)
                                .collect()
                        })
                        .unwrap_or_default();
                    if let Some(&hid) = c.g.rng.pick(&cands) {
                        c.buff(hid, k, k);
                    }
                }),
                shown: Some(|c, sh| {
                    let cast = c
                        .player_ref(sh.side)
                        .map_or(0, |p| p.stats.tavern_spells_cast_turn);
                    let k = sh.g().saturating_mul(6i32.saturating_add(cast));
                    vec![k, k]
                }),
                ..E
            },
        ),
        // Gorloc Gardener: After you play 3 minions, get 1 (2) random Tier 3 Tavern spells. (3 left!)
        (
            "BG37_022",
            Script {
                on_event: Some(|c, me, e| {
                    if let Event::Played { side, played, .. } = e
                        && *side == me.side
                        && played.source != me.eid
                    {
                        let fired = c.minion_mut(me.eid).is_some_and(|m| {
                            m.counter += 1;
                            if m.counter >= 3 {
                                m.counter = 0;
                                true
                            } else {
                                false
                            }
                        });
                        if fired {
                            for _ in 0..me.g() {
                                if let Some(sp) = c.random_spell(|d| d.tier == 3) {
                                    c.give_card(me.side, sp);
                                }
                            }
                        }
                    }
                }),
                listens: ev::PLAYED,
                shown: Some(|_, sh| vec![3, 3, (3 - sh.counter()).max(0)]),
                ..E
            },
        ),
        // Bloodfin Scholar: At the end of your turn, cast a copy of the left-most Tavern spell
        // in your hand (twice) (targets this if possible).
        (
            "BG37_023",
            Script {
                end_of_turn: Some(|c, me| {
                    let found = c.player_ref(me.side).and_then(|p| {
                        p.hand.iter().find_map(|h| match h.item {
                            Item::Spell { card, data } if is_tavern_spell_instance(card, data) => {
                                Some((card, data, (h.spell_bonus_atk, h.spell_bonus_hp)))
                            }
                            _ => None,
                        })
                    });
                    let Some((sp_card, data, bonus)) = found else {
                        return;
                    };
                    let spec = script(sp_card).map_or(TargetSpec::None, |s| s.spell_target);
                    for _ in 0..me.g() {
                        let target = if spec == TargetSpec::None {
                            0
                        } else {
                            let legal = c.legal_targets(me.side, spec, 0);
                            if legal.contains(&me.eid) {
                                me.eid
                            } else if let Some(&pick) = c.g.rng.pick(&legal) {
                                pick
                            } else {
                                break;
                            }
                        };
                        let opt = if db().get(sp_card).mech.has(crate::types::Mech::CHOOSE_ONE) {
                            if c.g.rng.chance(1, 2) { 0 } else { 1 }
                        } else {
                            0
                        };
                        let prev = std::mem::replace(&mut c.hand_spell_bonus, bonus);
                        c.cast_spell(me.side, sp_card, data, target, opt);
                        c.hand_spell_bonus = prev;
                    }
                }),
                ..E
            },
        ),
        // Primitive Painter: After you play a card from Tier 3 or below, give your Murlocs +4/+4 (+8/+8).
        (
            "BG33_893",
            Script {
                on_event: Some(|c, me, e| {
                    let ok = match e {
                        Event::Played { side, played, .. } => {
                            *side == me.side
                                && played.source != me.eid
                                && (1..=3).contains(&played.tier)
                        }
                        Event::SpellCast { side, card, .. } if c.cast_from_hand => {
                            let t = db().get(*card).tier;
                            *side == me.side && (1..=3).contains(&t)
                        }
                        _ => false,
                    };
                    if ok {
                        for t in c.friendly_where(me.side, |m| m.is(Races::MURLOC)) {
                            c.buff(t, 4 * me.g(), 4 * me.g());
                        }
                    }
                }),
                listens: ev::PLAYED | ev::SPELL_CAST,
                ..E
            },
        ),
    ]
}

fn flighty_scout(c: &mut Ctx, me: Me) {
    let Some(m) = c
        .player_ref(me.side)
        .and_then(|p| p.hand.iter().find(|h| h.hid == me.eid))
        .and_then(|h| h.item.as_minion())
        .cloned()
    else {
        return;
    };
    let mut copy = m;
    copy.eid = c.g.alloc_eid();
    copy.combat_only = true;
    copy.pool_copies = 0;
    if me.golden {
        let (a, h) = (copy.atk, copy.max_hp);
        copy.set_stats(a.saturating_mul(2), h.saturating_mul(2));
    }
    let pos = c.boards[me.side].len();
    c.summon(me.side, pos, copy);
}

fn bream_counter(c: &mut Ctx, me: Me, e: &Event) {
    let Event::Played { side, played, .. } = e else {
        return;
    };
    // Only while in hand, and only for a different, friendly Murloc.
    if *side != me.side || played.source == me.eid || c.on_board(me.eid) {
        return;
    }
    if played.races.intersects(Races::MURLOC) {
        c.buff(me.eid, 6 * me.g(), 6 * me.g());
    }
}
