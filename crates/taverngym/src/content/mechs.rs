//! Mechs: Magnetic Volumizers and the cards that make them.

use super::*;

/// A Volumizer's "this game" bonus when first played or Magnetized.
fn volumizer_bonus(c: &mut Ctx, me: Me) {
    let g = me.g();
    let (a, h) = match db().get(db().normal_of(me.card)).id.as_str() {
        "BG34_170t" => (3 * g, 0),
        "BG34_170t2" => (0, 3 * g),
        _ => (g, g),
    };
    c.bump_player_stat(me.side, |s| {
        s.volumizer_atk = s.volumizer_atk.saturating_add(a);
        s.volumizer_hp = s.volumizer_hp.saturating_add(h);
    });
}

fn volumizer() -> Script {
    Script {
        // Magnetized: `magnetize_onto` runs on_attach. Played: the Played event on itself.
        on_attach: Some(volumizer_bonus),
        on_event: Some(|c, me, e| {
            if matches!(e, Event::Played { eid, .. } if *eid == me.eid) && !c.magnet_play {
                let fresh = c.minion_mut(me.eid).is_some_and(|m| {
                    if m.first_play_reward_used {
                        return false;
                    }
                    // A host played from hand (a copy carrying its Magnetized parts) fires the
                    // bonus of the Volumizer Magnetized last, once per host, at that Volumizer's
                    // own size (five host plays - R,B,G attached +1/+1; B +0/+3; G,B,R,G,R,B +0/+3,
                    // a golden host too).
                    if m.card != me.card && last_volumizer(m) != Some(me.card) {
                        return false;
                    }
                    m.first_play_reward_used = true;
                    true
                });
                if fresh {
                    volumizer_bonus(c, me);
                }
            }
        }),
        listens: ev::PLAYED,
        ..E
    }
}

/// The Volumizer Magnetized to `m` last, if any.
fn last_volumizer(m: &Minion) -> Option<CardId> {
    m.attached
        .iter()
        .rev()
        .copied()
        .find(|a| crate::content::is_volumizer(*a))
}

fn random_volumizer(c: &mut Ctx) -> CardId {
    let i = c.g.rng.below(VOLUMIZERS.len());
    cid(VOLUMIZERS[i])
}

/// Magnetize a new random Volumizer to `host`; returns its card.
pub fn magnetize_volumizer(c: &mut Ctx, side: Side, host: EntityId) -> CardId {
    let card = random_volumizer(c);
    let m = c.new_minion(side, card);
    crate::recruit::magnetize_onto(c, side, host, m);
    card
}

/// "Magnetize a random Volumizer to this. Get a copy (golden: `copies`) of it."
fn magnetize_and_copy(c: &mut Ctx, me: Me, copies: i32) {
    let card = magnetize_volumizer(c, me.side, me.eid);
    for _ in 0..copies {
        c.give_card(me.side, card);
    }
}

fn apexis(c: &mut Ctx, me: Me) {
    let mut mechs = c.friendly_where(me.side, |m| m.is(Races::MECH) && m.eid != me.eid);
    c.g.rng.shuffle(&mut mechs);
    for t in mechs.into_iter().take(me.g() as usize) {
        magnetize_volumizer(c, me.side, t);
    }
}

pub fn scripts() -> Vec<(&'static str, Script)> {
    vec![
        ("BG34_170t", volumizer()),
        ("BG34_170t2", volumizer()),
        ("BG34_170t3", volumizer()),
        // Auto Accelerator: Battlecry: get a random Magnetic Volumizer (2).
        (
            "BG34_170",
            Script {
                battlecry: Some(|c, me, _| give_random_of(c, me.side, &VOLUMIZERS, me.g())),
                ..E
            },
        ),
        // Conveyor Construct: Deathrattle: get a random Magnetic Volumizer (2).
        (
            "BG34_171",
            Script {
                deathrattle: Some(|c, me| give_random_of(c, me.side, &VOLUMIZERS, me.g())),
                ..E
            },
        ),
        // Metal Dispenser: Avenge (4): magnetize a random Volumizer to this; get 1 (2) copies.
        (
            "BG34_176",
            Script {
                avenge: Some((4, 4, |c, me| magnetize_and_copy(c, me, me.g()))),
                ..E
            },
        ),
        // Timewarped Steamer: end of turn, get one (two) of each Magnetic Volumizer.
        (
            "BG34_PreMadeChamp_038",
            Script {
                end_of_turn: Some(|c, me| {
                    for v in VOLUMIZERS {
                        for _ in 0..me.g() {
                            c.give_card(me.side, cid(v));
                        }
                    }
                }),
                ..E
            },
        ),
        // Resourceful Robot: end of turn, magnetize 1 (2) random Volumizers to this; get
        // copies of them.
        (
            "BG36_366",
            Script {
                end_of_turn: Some(|c, me| {
                    for _ in 0..me.g() {
                        magnetize_and_copy(c, me, 1);
                    }
                }),
                ..E
            },
        ),
        // Apexis Guardian: Deathrattle and Rally: magnetize a random Volumizer to another
        // friendly Mech (2 other Mechs).
        (
            "BG34_173",
            Script {
                deathrattle: Some(apexis),
                rally: Some(|c, me, _| apexis(c, me)),
                ..E
            },
        ),
        // Auto Reveille: after you buy 3 cards, Magnetize a random Volumizer to this and get 1
        // (2) copies of it (36.6.3).
        (
            "BG36_367",
            Script {
                on_event: Some(|c, me, e| {
                    if !matches!(e, Event::Bought { side, .. } if *side == me.side) {
                        return;
                    }
                    let Some(m) = c.minion_mut(me.eid) else {
                        return;
                    };
                    m.counter += 1;
                    if m.counter >= 3 {
                        m.counter = 0;
                        let vol = cid(VOLUMIZERS[c.g.rng.below(VOLUMIZERS.len())]);
                        let magnet = c.new_minion(me.side, vol);
                        crate::recruit::magnetize_onto(c, me.side, me.eid, magnet);
                        for _ in 0..me.g() {
                            c.give_card(me.side, vol);
                        }
                    }
                }),
                listens: ev::BOUGHT,
                // "After you buy 3 cards, Magnetize a random Volumizer to this and get a copy
                // of it. (3 left!)"
                shown: Some(|_, sh| vec![3, (3 - sh.counter()).max(0)]),
                ..E
            },
        ),
        // Dr. Boom's Monster (only from Boom's Monster Portrait): Magnetic. Has +2/+2 (+4/+4) for
        // each time you've Magnetized this game, wherever it is (`engine::apply_bonuses`, counted
        // in `recruit::magnetize_onto`). Magnetized to a host it is worth its stats at that moment,
        // like a Volumizer.
        ("BG31_176", E),
        // Volumizer Portrait: get 1 (upgraded: 2) random Volumizers now and every turn start.
        (
            "BG36_MagicItem_423",
            Script {
                on_attach: Some(|c, me| give_random_of(c, me.side, &VOLUMIZERS, 1)),
                start_of_turn: Some(|c, me| give_random_of(c, me.side, &VOLUMIZERS, 1)),
                ..E
            },
        ),
        (
            "BG36_MagicItem_423t",
            Script {
                on_attach: Some(|c, me| give_random_of(c, me.side, &VOLUMIZERS, 2)),
                start_of_turn: Some(|c, me| give_random_of(c, me.side, &VOLUMIZERS, 2)),
                ..E
            },
        ),
        // ------------------------------------------------------------------ Patch 37.2 Mechs
        // Annoy-o-Module: Magnetic, Divine Shield, Taunt.
        ("BG_BOT_911", E),
        // Ancestral Automaton: +3/+2 (+6/+4) per other Automaton summoned (`engine::bonus_of`).
        ("BG_TTN_401", E),
        // Deflect-o-Bot: Divine Shield. Whenever you summon a Mech during combat, gain +2 (+4) Attack and Divine Shield.
        (
            "BGS_071",
            Script {
                on_event: Some(|c, me, e| {
                    if let Event::Summoned { side, eid } = e
                        && c.combat
                        && *side == me.side
                        && *eid != me.eid
                        && c.minion(*eid).is_some_and(|m| m.is(Races::MECH))
                    {
                        c.buff(me.eid, 2 * me.g(), 0);
                        c.give_kw(me.eid, Kw::DIVINE_SHIELD);
                    }
                }),
                listens: ev::SUMMONED,
                ..E
            },
        ),
        // Clunker Junker: Battlecry: Choose a friendly Mech. Discover 1 (2) Mechs to Magnetize to it.
        (
            "BG29_503",
            Script {
                battlecry: Some(|c, me, t| {
                    if t == 0 {
                        return;
                    }
                    c.set_card_data(me.side, me.card, t as i32);
                    let tier = c.tier(me.side);
                    for _ in 0..me.g() {
                        c.discover_minion(me.side, me.card, 3, |d| {
                            d.tier <= tier
                                && d.races.intersects(Races::MECH)
                                && d.mech.has(crate::types::Mech::MAGNETIC)
                        });
                    }
                }),
                battlecry_target: TargetSpec::FriendlyRace(Races::MECH),
                discover_pick: Some(|c, side, source, item| {
                    let host = c.card_data(side, source) as EntityId;
                    if host != 0
                        && c.minion(host).is_some()
                        && let Item::Minion(m) = item
                    {
                        crate::recruit::magnetize_onto(c, side, host, m);
                        return None;
                    }
                    Some(item)
                }),
                ..E
            },
        ),
        // Auto Assembler: Magnetic. Deathrattle: Summon a (Golden) Ancestral Automaton.
        (
            "BG32_172",
            Script {
                deathrattle: Some(|c, me| {
                    let card = if me.golden {
                        db().golden_of(cid("BG_TTN_401"))
                    } else {
                        cid("BG_TTN_401")
                    };
                    c.summon_card(me.side, me.pos, card, 1);
                }),
                ..E
            },
        ),
        // Divine Sparkbot: Taunt, Divine Shield. Deathrattle: Get 1 (2) Sanctifies.
        (
            "BG33_809",
            Script {
                deathrattle: Some(|c, me| give_n(c, me.side, "BG33_817", me.g() as usize)),
                ..E
            },
        ),
        // Scrap Scraper: Deathrattle: Get 1 (2) random Magnetic Mechs.
        (
            "BG26_148",
            Script {
                deathrattle: Some(|c, me| give_random_magnetic(c, me.side, me.g() as usize)),
                ..E
            },
        ),
        // Junk Jouster: After you Magnetize a minion, give your minions +5/+5 (+10/+10).
        (
            "BG34_175",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Magnetized { side, .. } if *side == me.side) {
                        for e in c.friendly(me.side) {
                            c.buff(e, 5 * me.g(), 5 * me.g());
                        }
                    }
                }),
                listens: ev::MAGNETIZED,
                ..E
            },
        ),
        // Prototype Builder: Once you have space each combat, summon a (Golden) Ancestral Automaton.
        // Give it this minion's Bonus Keywords.
        (
            "BG37_018",
            Script {
                start_of_combat: Some(|c, me| {
                    let bkw = c
                        .minion(me.eid)
                        .map(|m| bonus_keywords(m.kw))
                        .unwrap_or(Kw::NONE);
                    let card = if me.golden {
                        db().golden_of(cid("BG_TTN_401"))
                    } else {
                        cid("BG_TTN_401")
                    };
                    let mut m = c.new_minion(me.side, card);
                    m.give(bkw);
                    c.when_space(me.side, crate::engine::SpaceReq::Minion(m));
                }),
                ..E
            },
        ),
        // Bot Launcher: Divine Shield. Mission: Once 5 friendly minions lose Divine Shield,
        // get two (four) random Magnetic Mechs. (5 left!)
        (
            "BG37_180",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::ShieldLost { side, .. } if *side == me.side)
                        && c.advance_mission(me.side, me.eid, 1, 5)
                    {
                        give_random_magnetic(c, me.side, (2 * me.g()) as usize);
                    }
                }),
                listens: ev::SHIELD_LOST,
                shown: Some(|_, sh| vec![5, (5 - sh.counter()).max(0)]),
                ..E
            },
        ),
        // Hammer Hero: After a friendly minion loses Divine Shield, give your minions +1/+1 (+2/+2).
        // After you Magnetize, improve this.
        (
            "BG37_019",
            Script {
                on_event: Some(|c, me, e| match e {
                    Event::ShieldLost { side, .. } if *side == me.side => {
                        let k = me
                            .g()
                            .saturating_add(c.minion(me.eid).map_or(0, |m| m.counter));
                        for eid in c.friendly(me.side) {
                            c.buff(eid, k, k);
                        }
                    }
                    Event::Magnetized { side, .. } if *side == me.side => {
                        c.counter_perm(me.side, me.eid, me.g());
                    }
                    _ => {}
                }),
                listens: ev::SHIELD_LOST | ev::MAGNETIZED,
                flags: flag::IMPROVES,
                shown: Some(|_, sh| {
                    let k = sh.g().saturating_add(sh.counter());
                    vec![k, k]
                }),
                ..E
            },
        ),
        // Defense Mechanism: Taunt. Whenever this is attacked, give 1 (2) different friendly minions Divine Shield.
        (
            "BG37_182",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Attacks { defender, .. } if *defender == me.eid) {
                        let mut cands = c.friendly_where(me.side, |m| {
                            m.eid != me.eid && !m.has(Kw::DIVINE_SHIELD)
                        });
                        c.g.rng.shuffle(&mut cands);
                        for t in cands.into_iter().take(me.g() as usize) {
                            c.give_kw(t, Kw::DIVINE_SHIELD);
                        }
                    }
                }),
                listens: ev::ATTACKS,
                ..E
            },
        ),
        // Surging Sanctifier: After you cast a spell on this, cast Sanctify (twice).
        (
            "BG37_173",
            Script {
                on_event: Some(|c, me, e| {
                    if aimed_at_me(c, me, e) {
                        for _ in 0..me.g() {
                            c.cast_spell(me.side, cid("BG33_817"), 0, 0, 0);
                        }
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        // Light Generator: After a friendly minion loses Divine Shield, your Tavern spells give an extra +1 (+2) Attack this game.
        (
            "BG37_178",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::ShieldLost { side, .. } if *side == me.side) {
                        c.bump_player_stat(me.side, |st| {
                            st.spell_atk = st.spell_atk.saturating_add(me.g());
                        });
                    }
                }),
                listens: ev::SHIELD_LOST,
                ..E
            },
        ),
    ]
}

fn give_random_magnetic(c: &mut Ctx, side: Side, n: usize) {
    let tier = c.tier(side);
    for _ in 0..n {
        if let Some(card) = c.random_minion(|d| {
            d.tier <= tier
                && d.races.intersects(Races::MECH)
                && d.mech.has(crate::types::Mech::MAGNETIC)
        }) {
            c.give_card(side, card);
        }
    }
}

fn bonus_keywords(kw: Kw) -> Kw {
    let mut out = Kw::NONE;
    for k in BONUS_KWS {
        if kw.has(k) {
            out.set(k);
        }
    }
    out
}
