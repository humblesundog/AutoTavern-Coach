//! Undead (phase 1).

use super::*;

/// "Your Undead have +a Attack this game (wherever they are)".
fn undead_atk(c: &mut Ctx, side: Side, a: i32) {
    c.bump_player_stat(side, |s| s.undead_atk = s.undead_atk.saturating_add(a));
}

fn discover_undead(c: &mut Ctx, me: Me) {
    let tier = c.tier(me.side);
    for _ in 0..me.g() {
        c.discover_minion(me.side, me.card, 3, |d| {
            d.races.intersects(Races::UNDEAD) && d.tier <= tier
        });
    }
}

pub fn scripts() -> Vec<(&'static str, Script)> {
    vec![
        // Maw Caster: Battlecry: destroy a friendly Undead to Discover an Undead (2).
        (
            "BG32_340",
            Script {
                battlecry: Some(|c, me, t| {
                    if !c
                        .minion(t)
                        .is_some_and(|m| m.alive() && m.is(Races::UNDEAD))
                    {
                        return;
                    }
                    c.destroy(t);
                    c.resolve_deaths();
                    discover_undead(c, me);
                }),
                battlecry_target: TargetSpec::FriendlyRaceOther(Races::UNDEAD),
                ..E
            },
        ),
        // Friendly Geist: Deathrattle: Tavern spells give an extra +1 (+2) Attack this game.
        (
            "BG32_880",
            Script {
                deathrattle: Some(|c, me| {
                    if let Some(p) = c.player(me.side) {
                        p.stats.spell_atk = p.stats.spell_atk.saturating_add(me.g());
                    }
                }),
                ..E
            },
        ),
        // Dead Bellringer: Activate (1): give a different friendly Undead Reborn, then destroy
        // it to gain +4/+4 (+8/+8).
        (
            "BG36_511",
            Script {
                activate: Some((
                    1,
                    TargetSpec::FriendlyRaceOther(Races::UNDEAD),
                    |c, me, t| {
                        if t == 0 {
                            return;
                        }
                        c.give_kw(t, Kw::REBORN);
                        c.destroy(t);
                        c.resolve_deaths();
                        c.buff(me.eid, 4 * me.g(), 4 * me.g());
                    },
                )),
                ..E
            },
        ),
        // Drustfallen Butcher: Avenge (4): get 1 (2) Butcherings.
        (
            "BG32_324",
            Script {
                avenge: Some((4, 4, |c, me| {
                    give_n(c, me.side, "BG28_604", me.g() as usize)
                })),
                ..E
            },
        ),
        // Butchering: destroy a friendly Undead; your Undead have +8 Attack this game. A Tavern
        // spell with a number: the Tavern-spell bonus adds to it, both parts - the spell's missing
        // number is a 0, so a bonus with Health gives your Undead that Health this game as well.
        (
            "BG28_604",
            Script {
                spell: Some(|c, me, t| {
                    if !c
                        .minion(t)
                        .is_some_and(|m| m.alive() && m.is(Races::UNDEAD))
                    {
                        return;
                    }
                    c.destroy(t);
                    c.resolve_deaths();
                    let (ea, eh) = c.spell_extra(me.side);
                    c.bump_player_stat(me.side, |s| {
                        s.undead_atk = s.undead_atk.saturating_add(ea.saturating_add(8));
                        s.undead_hp = s.undead_hp.saturating_add(eh);
                    });
                }),
                spell_target: TargetSpec::FriendlyRace(Races::UNDEAD),
                // "Destroy a friendly Undead. Your Undead have +8 Attack this game (wherever
                // they are)."
                shown: Some(|c, sh| vec![c.spell_extra(sh.side).0.saturating_add(8)]),
                ..E
            },
        ),
        // Eternal Tycoon (back in 36.6.3): Avenge (5): summon an Eternal Knight (golden: a
        // Golden one); it attacks immediately. Queued like the other "summon and attack"
        // effects: it waits for board space.
        (
            "BG34_403",
            Script {
                avenge: Some((5, 5, |c, me| {
                    let knight = cid(ETERNAL_KNIGHT);
                    let card = if me.golden {
                        db().golden_of(knight)
                    } else {
                        knight
                    };
                    let m = c.new_minion(me.side, card);
                    c.when_space(me.side, crate::engine::SpaceReq::AttackNow(m));
                })),
                ..E
            },
        ),
        // Lichling Hoarder: Avenge (3): get 1 (2) plain copies of a minion that started in your
        // warband this combat.
        (
            "BG36_848",
            Script {
                avenge: Some((3, 3, |c, me| {
                    let Some(p) = c.owner[me.side] else { return };
                    let start: Vec<CardId> = c.g.players[p].board.iter().map(|m| m.card).collect();
                    let Some(&card) = c.g.rng.pick(&start) else {
                        return;
                    };
                    for _ in 0..me.g() {
                        c.give_card(me.side, db().normal_of(card));
                    }
                })),
                ..E
            },
        ),
        // Forsaken Weaver: after you cast a Tavern spell, your Undead have +3 (+6) Attack this
        // game.
        (
            "BG34_692",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::SpellCast { side, tavern: true, .. } if *side == me.side)
                    {
                        undead_atk(c, me.side, 3 * me.g());
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        // Snazzy Phantom: after a friendly minion is Reborn, give stats equal to its Attack
        // (double) to your right-most Undead.
        (
            "BG36_515",
            Script {
                on_event: Some(|c, me, e| {
                    let Event::Reborn { side, eid } = e else {
                        return;
                    };
                    if *side != me.side {
                        return;
                    }
                    let Some(a) = c.minion(*eid).map(|m| m.atk) else {
                        return;
                    };
                    let t = c.boards[me.side]
                        .iter()
                        .rev()
                        .find(|m| m.alive() && m.is(Races::UNDEAD))
                        .map(|m| m.eid);
                    if let Some(t) = t {
                        c.buff(t, a.saturating_mul(me.g()), a.saturating_mul(me.g()));
                    }
                }),
                listens: ev::REBORN,
                ..E
            },
        ),
        // ------------------------------------------------------------------ Patch 37.2 Undead
        // Patrolling Gargoyle: Battlecry: Get 1 (2) Unholy Rituals.
        (
            "BG37_041",
            Script {
                battlecry: Some(|c, me, _| give_n(c, me.side, "BG37_900", me.g() as usize)),
                ..E
            },
        ),
        // Crypt Crawler: Mission: Once 18 friendly minions die, your Undead have +10 (+20) Attack
        // this game, wherever they are. (18 left!)
        (
            "BG37_042",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Died { side, .. } if *side == me.side)
                        && c.advance_mission(me.side, me.eid, 1, 18)
                    {
                        undead_atk(c, me.side, 10 * me.g());
                    }
                }),
                listens: ev::DIED,
                shown: Some(|_, sh| vec![18, 10 * sh.g(), (18 - sh.counter()).max(0)]),
                ..E
            },
        ),
        // Graveyard Skulker: Activate (0): Destroy another friendly Undead to gain 2 (4) Gold.
        (
            "BG37_870",
            Script {
                activate: Some((0, TargetSpec::FriendlyRaceOther(Races::UNDEAD), |c, me, t| {
                    c.destroy(t);
                    c.resolve_deaths();
                    c.gain_gold(me.side, 2 * me.g());
                })),
                ..E
            },
        ),
        // Saronite Colossus: Whenever you would summon an excess minion, give your highest-Health
        // minion +10/+10 (+20/+20).
        (
            "BG37_039",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::ExcessSummon { side, .. } if *side == me.side) {
                        let keyed: Vec<(EntityId, i64)> = c.boards[me.side]
                            .iter()
                            .filter(|m| m.alive())
                            .map(|m| (m.eid, m.hp as i64))
                            .collect();
                        if let Some(t) = c.pick_max(keyed) {
                            c.buff(t, 10 * me.g(), 10 * me.g());
                        }
                    }
                }),
                listens: ev::EXCESS_SUMMON,
                ..E
            },
        ),
        // Ossifier: Whenever you cast a spell on this, summon 1 (2) 1/1 Skeletons. (3 times per turn.)
        (
            "BG37_110",
            Script {
                on_event: Some(|c, me, e| {
                    if aimed_at_me(c, me, e) {
                        let ok = c
                            .minion_mut(me.eid)
                            .is_some_and(|m| {
                                if m.counter < 3 {
                                    m.counter += 1;
                                    true
                                } else {
                                    false
                                }
                            });
                        if ok {
                            c.summon_card(me.side, me.pos + 1, cid(SKELETON), me.g() as usize);
                        }
                    }
                }),
                listens: ev::SPELL_CAST,
                start_of_turn: Some(|c, me| {
                    if let Some(m) = c.minion_mut(me.eid) {
                        m.counter = 0;
                    }
                }),
                flags: flag::TURN_USES,
                ..E
            },
        ),
        // Scaretaker: Activate (1): Cast Unholy Ritual on another Undead (twice).
        (
            "BG37_871",
            Script {
                activate: Some((1, TargetSpec::FriendlyRaceOther(Races::UNDEAD), |c, me, t| {
                    for _ in 0..me.g() {
                        c.cast_spell(me.side, cid("BG37_900"), 0, t, 0);
                    }
                })),
                ..E
            },
        ),
        // Thundering Abomination: Whenever you summon an Undead, gain +2/+2 (+4/+4) permanently.
        // (+6/+6 / +12/+12 if it doesn't fit!)
        (
            "BG30_124",
            Script {
                on_event: Some(|c, me, e| match e {
                    Event::Summoned { side, eid }
                        if *side == me.side
                            && *eid != me.eid
                            && c.minion(*eid).is_some_and(|m| m.is(Races::UNDEAD)) =>
                    {
                        c.buff_perm(me.side, me.eid, 2 * me.g(), 2 * me.g());
                    }
                    Event::ExcessSummon { side, races, .. }
                        if *side == me.side && races.intersects(Races::UNDEAD) =>
                    {
                        c.buff_perm(me.side, me.eid, 6 * me.g(), 6 * me.g());
                    }
                    _ => {}
                }),
                listens: ev::SUMMONED | ev::EXCESS_SUMMON,
                ..E
            },
        ),
        // Wintergrasp Ghoul: Deathrattle: Get 1 (2) Tomb Turnings.
        (
            "BG34_694",
            Script {
                deathrattle: Some(|c, me| give_n(c, me.side, "BG34_888", me.g() as usize)),
                ..E
            },
        ),
        // Shackled Shade: Whenever a friendly Deathrattle minion dies, your Undead have +2 (+4)
        // Attack this game (wherever they are).
        (
            "BG37_876",
            Script {
                on_event: Some(|c, me, e| {
                    if let Event::Died { side, eid, .. } = e
                        && *side == me.side
                        && c.cs[*side]
                            .dead
                            .iter()
                            .rev()
                            .find(|d| d.eid == *eid)
                            .is_some_and(|d| d.had_deathrattle)
                    {
                        undead_atk(c, me.side, 2 * me.g());
                    }
                }),
                listens: ev::DIED,
                ..E
            },
        ),
        // Catacomb Crasher: Whenever you would summon an excess minion, give your minions +2/+2
        // (+4/+4) permanently.
        (
            "BG30_129",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::ExcessSummon { side, .. } if *side == me.side) {
                        for eid in c.friendly(me.side) {
                            c.buff_perm(me.side, eid, 2 * me.g(), 2 * me.g());
                        }
                    }
                }),
                listens: ev::EXCESS_SUMMON,
                ..E
            },
        ),
    ]
}
