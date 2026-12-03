//! Timewarped Tavern cards for Battlegrounds 37.2.

use super::*;
use crate::cards::CardKind;
use crate::recruit::{discard_card, discardable, give_linked_group};
use crate::script::{Hook, minion_has};

const GOLDRINN: &str = "BG37_320";
const INVOCATIONS: [&str; 4] = ["BG37_890", "BG37_891", "BG37_892", "BG37_893"];

fn spell_supply(c: &mut Ctx, me: Me, card: &str) {
    give_n(c, me.side, card, me.g() as usize);
}

fn cast_goldrinn(c: &mut Ctx, me: Me, count: i32) {
    for _ in 0..count {
        c.you_cast(me.side, cid(GOLDRINN), 0, 0, 0);
    }
}

fn spell_bonus(c: &mut Ctx, side: Side, attack: i32, health: i32) {
    c.bump_player_stat(side, |stats| {
        stats.spell_atk = stats.spell_atk.saturating_add(attack);
        stats.spell_hp = stats.spell_hp.saturating_add(health);
    });
}

fn scale_stats(c: &mut Ctx, target: EntityId, extra: i32) {
    if let Some(m) = c.find_any(target) {
        let (attack, health) = (m.atk.saturating_mul(extra), m.max_hp.saturating_mul(extra));
        c.buff(target, attack, health);
    }
}

fn neighboring_deathrattle_targets(c: &Ctx, me: Me) -> Vec<EntityId> {
    if c.on_board(me.eid) {
        return c.neighbors(me.eid);
    }
    let board = &c.boards[me.side];
    me.pos
        .checked_sub(1)
        .into_iter()
        .chain(std::iter::once(me.pos))
        .filter_map(|index| board.get(index))
        .map(|m| m.eid)
        .collect()
}

fn copy_bonus_keywords(c: &mut Ctx, target: EntityId, keywords: Kw) {
    for keyword in Kw::BONUS {
        if keywords.has(keyword) {
            c.give_kw(target, keyword);
        }
    }
}

fn turn_use(c: &mut Ctx, eid: EntityId, limit: i32) -> bool {
    let Some(m) = c.minion_mut(eid).filter(|m| m.counter < limit) else {
        return false;
    };
    m.counter += 1;
    true
}

fn reset_turn_uses(c: &mut Ctx, me: Me) {
    if let Some(m) = c.minion_mut(me.eid) {
        m.counter = 0;
    }
}

fn discover_timewarp(c: &mut Ctx, me: Me, major: bool, minions_only: bool) {
    for _ in 0..me.g() {
        let cards = timewarp::discover_cards(c, me.side, major, 2, 3, minions_only);
        let options = cards
            .into_iter()
            .map(|card| {
                if db().get(card).kind == CardKind::Minion {
                    Item::Minion(c.new_minion(me.side, card))
                } else {
                    Item::spell(card)
                }
            })
            .collect();
        c.offer_discover(me.side, me.card, options);
    }
}

fn golden_tier_four(c: &mut Ctx, me: Me, _: EntityId) {
    for _ in 0..me.g() {
        let choices = c.minion_options(me.side, 3, |def| def.tier == 4 && def.golden.is_some());
        let options = choices
            .into_iter()
            .map(|card| Item::Minion(c.new_minion(me.side, db().golden_of(card.card()))))
            .collect();
        c.offer_discover(me.side, me.card, options);
    }
}

fn played_race(me: Me, event: &Event, race: Races) -> Option<EntityId> {
    match *event {
        Event::Played { side, eid, played }
            if side == me.side && played.races.intersects(race) && played.source != me.eid =>
        {
            Some(eid)
        }
        _ => None,
    }
}

fn install_power(c: &mut Ctx, me: Me, name: &str) {
    if let Some(card) = hero_power_named(name) {
        c.set_hero_power(me.side, 1, card);
    }
}

fn breakout(c: &mut Ctx, me: Me) {
    lockbox_or_hasten(c, me.side, me.g());
}

fn mount(c: &mut Ctx, me: Me) {
    spell_supply(c, me, "BG37_311");
}

fn assistant_fodder(c: &mut Ctx, me: Me) {
    c.add_fodder(me.side, me.g() as u8, 3);
}

fn hand_discards(c: &Ctx, side: Side) -> Vec<EntityId> {
    c.player_ref(side)
        .into_iter()
        .flat_map(|p| p.hand.iter())
        .filter(|h| discardable(h))
        .map(|h| h.hid)
        .collect()
}

fn deity_stats(c: &Ctx, side: Side) -> Option<(i32, i32)> {
    c.player_ref(side)?.deity.as_ref().map(|d| (d.atk, d.hp))
}

fn gift_gems(c: &mut Ctx, me: Me) {
    give_random_of(
        c,
        me.side,
        &["BG20_GEM_Taunt", "BG20_GEM_DivineShield", "BG20_GEM_Reborn"],
        me.g(),
    );
}

fn smuggle_gems(c: &mut Ctx, me: Me, _: EntityId) {
    for target in c.friendly_where(me.side, |m| m.eid != me.eid) {
        gems_on(c, me.side, target, 2 * me.g());
    }
}

fn copy_minion_stats(c: &mut Ctx, source: EntityId, target: EntityId, factor: i32) {
    if let Some(m) = c.find_any(source) {
        let (attack, health) = (
            m.atk.saturating_mul(factor),
            m.max_hp.saturating_mul(factor),
        );
        c.buff(target, attack, health);
    }
}

fn placed_after(c: &Ctx, me: Me) -> usize {
    if c.on_board(me.eid) {
        c.pos_right_of(me.eid)
    } else {
        me.pos
    }
}

fn discover_type(c: &mut Ctx, me: Me, race: Races, min: u8, max: u8) {
    for _ in 0..me.g() {
        c.discover_minion(me.side, me.card, 3, |d| {
            (min..=max).contains(&d.tier) && (race.is_none() || d.races.intersects(race))
        });
    }
}

fn gifted_discover(c: &mut Ctx, me: Me, race: Races, min: u8, max: u8, count: i32) {
    let turn = c.g.turn;
    let candidates: Vec<CardId> =
        c.g.universe
            .iter()
            .copied()
            .filter(|&card| {
                let d = db().get(card);
                (min..=max).contains(&d.tier)
                    && (race.is_none() || d.races.intersects(race))
                    && c.g.pool.get(card) > 0
                    && crate::recruit::gift_discoverable(d, turn)
            })
            .collect();
    let gifts = window_gifts(c);
    for _ in 0..count {
        let options = gifted_options(c, me.side, &candidates, 3, &gifts, Races::NONE, false);
        c.offer_discover(me.side, me.card, options);
    }
}

fn summoning_spell(c: &mut Ctx, me: Me, target: EntityId) {
    use crate::state::ShopSlot;
    let Some(races) = c.find_any(target).map(|m| m.races) else {
        return;
    };
    if races.is_none() {
        return;
    }
    let race = target_type(c, races);
    let Some(player) = c.owner[me.side] else {
        return;
    };
    for index in 0..c.g.players[player].shop.len() {
        let Some(tier) = c.g.players[player].shop[index]
            .item
            .as_minion()
            .map(|m| m.tier)
        else {
            continue;
        };
        let Some(replacement) = c.draw_pool_minion(me.side, tier, tier, race) else {
            continue;
        };
        let frozen = c.g.players[player].shop[index].frozen;
        let mut slot = ShopSlot::new(replacement.eid, Item::Minion(replacement));
        slot.frozen = frozen;
        let old = std::mem::replace(&mut c.g.players[player].shop[index], slot);
        if let Item::Minion(m) = old.item {
            c.g.pool.return_minion(&m);
        }
    }
}

fn take_gifted_pick(c: &mut Ctx, side: Side, _: CardId, item: Item) -> Option<Item> {
    let gift = item
        .as_minion()?
        .attached
        .iter()
        .copied()
        .find(|&card| db().get(card).kind == CardKind::DarkGift)?;
    // The gift source applies its on-gain hook before announcing the Discover.
    c.take_discover_pick(side, gift, item);
    None
}

fn rite_of_atrocity(c: &mut Ctx, me: Me, target: EntityId) {
    let Some(card) = c.find_any(target).map(Minion::normal_card) else {
        return;
    };
    let def = db().get(card);
    let mut gifts = window_gifts(c);
    gifts.retain(|&gift| gifts::gift_fits(c, me.side, gift, def, def.tier));
    let mut options = Vec::new();
    for index in c.g.rng.sample_indices(gifts.len(), 3) {
        let gift = gifts[index];
        let mut m = c.new_minion(me.side, card);
        m.attach(gift, 0);
        gifts::gift_init(&mut m, gift, c.g.turn);
        options.push(Item::Minion(m));
    }
    c.offer_discover(me.side, me.card, options);
}

fn shop_bounties(c: &mut Ctx, me: Me) {
    let Some(player) = c.owner[me.side] else {
        return;
    };
    for index in 0..c.g.players[player].shop.len() {
        let slot = &c.g.players[player].shop[index];
        if !slot.filled
            || !slot
                .item
                .as_minion()
                .is_some_and(|m| i32::from(m.tier) <= 1 + me.g())
        {
            continue;
        }
        let bounty = cid(c.rng().pick(&BOUNTIES).unwrap());
        let old = std::mem::replace(
            &mut c.g.players[player].shop[index].item,
            Item::spell(bounty),
        );
        if let Item::Minion(m) = old {
            c.g.pool.return_minion(&m);
        }
    }
}

fn traverse(c: &mut Ctx, me: Me) {
    for _ in 0..me.g() {
        let card = cid(c.rng().pick(&CHROMADRAKES).unwrap());
        let eid = c.give_card(me.side, card).unwrap_or(0);
        let previous = c.src.replace(card);
        for _ in 0..c.battlecry_mult(me.side) {
            if let Some(fx) = script(card).and_then(|s| s.battlecry) {
                fx(
                    c,
                    Me {
                        card,
                        eid,
                        golden: false,
                        ..me
                    },
                    0,
                );
                c.bump_player_stat(me.side, |stats| stats.battlecries_triggered += 1);
                c.emit(Event::BattlecryTriggered { side: me.side, eid });
            }
        }
        c.src = previous;
    }
}

fn init_stat_snapshot(m: &mut Minion) {
    m.cycle = m.atk.max(0) as u32;
    m.cycle_turn = m.max_hp.max(0) as u32;
}

fn track_stat_change(c: &mut Ctx, me: Me) -> Option<(i32, i32)> {
    let m = c.minion_mut(me.eid)?;
    let attack = m.atk.saturating_sub(m.cycle as i32).max(0);
    let health = m.max_hp.saturating_sub(m.cycle_turn as i32).max(0);
    init_stat_snapshot(m);
    Some((attack, health))
}

fn sync_stat_snapshot(c: &mut Ctx, me: Me, event: &Event) {
    if matches!(*event, Event::Summoned { side, eid } if side == me.side && eid == me.eid)
        && let Some(m) = c.minion_mut(me.eid)
    {
        init_stat_snapshot(m);
    }
}

fn sergeant_growth(c: &mut Ctx, me: Me) {
    if let Some((attack, _)) = track_stat_change(c, me)
        && attack > 0
    {
        c.counter_perm(me.side, me.eid, me.g());
    }
}

const NIGHTMARE: &str = "BG37_Giant_822";
const GRAVEROBBER: &str = "BG37_Giant_825";
// Mark granted Deathrattles with the card's instance bits, which script dispatch preserves
// but the card database ignores. The ordinary Nightmare hook itself only grants the effect.
const NIGHTMARE_SUMMON: u16 = 1;
const GRAVEROBBER_SUMMON: u16 = 2;

fn nightmare(c: &mut Ctx, me: Me) {
    match me.card.instance_ordinal() {
        NIGHTMARE_SUMMON => summon_n(c, me, NIGHTMARE, 1, me.golden),
        GRAVEROBBER_SUMMON => {
            let Some(value) = c
                .minion(me.eid)
                .filter(|m| m.is_card(GRAVEROBBER))
                .map(|m| m.counter)
                .or_else(|| {
                    c.dead_record(me.side, me.eid)
                        .filter(|m| db().normal_of(m.card) == cid(GRAVEROBBER))
                        .map(|m| m.counter)
                })
                .filter(|&value| value > 0)
            else {
                return;
            };
            c.summon_card(
                me.side,
                placed_after(c, me),
                CardId((value - 1) as u16),
                me.g() as usize,
            );
        }
        _ => {
            if let Some(target) = c.random_friendly_other(me, |m| m.is(Races::UNDEAD))
                && let Some(m) = c.minion_mut(target)
            {
                m.gained_dr.push(me.card.instance(NIGHTMARE_SUMMON));
            }
        }
    }
}

fn rob_grave(c: &mut Ctx, me: Me, target: EntityId) {
    let Some(card) = c.minion(target).map(|m| m.card) else {
        return;
    };
    let reward = if me.golden {
        db().golden_of(cid(NIGHTMARE))
    } else {
        cid(NIGHTMARE)
    };
    if let Some(m) = c.minion_mut(me.eid) {
        m.counter = i32::from(card.0) + 1;
        m.gained_dr.push(reward.instance(GRAVEROBBER_SUMMON));
    }
    c.destroy(target);
    c.resolve_deaths();
}

fn clear_graverobber(c: &mut Ctx, me: Me) {
    if let Some(m) = c.minion_mut(me.eid) {
        m.counter = 0;
        m.gained_dr.retain(|card| {
            card.instance_ordinal() != GRAVEROBBER_SUMMON || db().normal_of(*card) != cid(NIGHTMARE)
        });
    }
}

fn buy_deferred_spell(c: &mut Ctx, me: Me) {
    let item = Item::Spell {
        card: me.card,
        data: c.g.turn as i32 + 1,
    };
    if c.timewarp_purchase[me.side] && c.g.cfg.experimental_mode {
        c.add_timewarp_purchase(me.side, item);
    } else if let Some(p) = c.owner[me.side] {
        if c.g.players[p].hand.len() >= c.g.cfg.hand_size {
            c.g.players[p].hand_queue.push(item);
        } else {
            c.add_to_hand(me.side, item);
        }
    }
}

fn scroll_choice(c: &mut Ctx, side: Side) -> Option<Item> {
    let mut choices = timewarp::discover_cards(c, side, false, 2, 1, false);
    let card = choices.pop()?;
    if db().get(card).is_minion() {
        Some(Item::Minion(c.new_minion(side, card)))
    } else {
        Some(Item::spell(card))
    }
}

fn scroll_turn(c: &mut Ctx, me: Me) {
    let Some(p) = c.owner[me.side] else {
        return;
    };
    let turn = c.g.turn as i32 + 1;
    let indices: Vec<_> = c.g.players[p]
        .hand
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            (h.locked == 0
                && matches!(h.item, Item::Spell { card, data } if card == me.card && data < turn))
            .then_some((i, h.hid))
        })
        .collect();
    for (index, hid) in indices {
        if let Some(mut item) = scroll_choice(c, me.side) {
            if let Item::Minion(m) = &mut item {
                m.eid = hid;
                c.take_pool_copy(m);
            }
            c.g.players[p].hand[index].item = item;
        }
    }
    if !c.g.players[p].hand.iter().any(|h| h.item.card() == me.card)
        && !c.g.players[p]
            .hand_queue
            .iter()
            .any(|i| i.card() == me.card)
    {
        c.g.players[p]
            .effects
            .retain(|effect| effect.card != me.card);
    }
}

fn piggy_amount(turn: u32, born: i32) -> i32 {
    2 + if born > 0 {
        (turn as i32 + 1 - born).max(0)
    } else {
        0
    }
}

fn install_wisdomball(c: &mut Ctx, me: Me, _: EntityId) {
    c.add_turn_data(me.side, me.card, 1);
    if let Some(p) = c.player_ref(me.side)
        && !p.effects.iter().any(|effect| effect.card == me.card)
    {
        c.add_player_effect(me.side, me.card, 1);
    }
}

fn helpful_refresh(c: &mut Ctx, me: Me, event: &Event) {
    if matches!(*event, Event::Refreshed { side, auto: false } if side == me.side)
        && c.turn_data(me.side, me.card) > 0
        && c.rng().chance(1, 2)
    {
        // Reuse the existing helpful-refresh outcome table for one Refresh.
        let knockoff = cid("BG30_802");
        let before = c.card_data(me.side, knockoff);
        c.set_card_data(me.side, knockoff, before + 1);
        helpful::fixup(c, me.side);
    }
}

fn phalanx_bonus(golden: i32, counter: i32) -> i32 {
    2 * golden.saturating_add(counter)
}

fn holmes_guess(c: &mut Ctx, me: Me, _: EntityId) {
    let Some(p) = c.owner[me.side] else {
        return;
    };
    let player = &c.g.players[p];
    let Some(opponent) = player.next_opponent.or_else(|| {
        player
            .next_is_ghost
            .then(|| c.g.eliminated.last().copied())
            .flatten()
    }) else {
        return;
    };
    let board = c.g.fought_board(opponent).clone();
    let correct = c.rng().pick(&board).cloned();
    let tier = c.g.players[opponent].tier;
    let Some(decoy) =
        c.random_minion(|d| d.tier <= tier && !board.iter().any(|m| m.normal_card() == d.cid))
    else {
        return;
    };
    let right = match &correct {
        Some(m) => {
            let mut preview = m.clone();
            preview.eid = c.g.alloc_eid();
            preview.pool_copies = 0;
            preview.pool_parts.clear();
            preview.attacked = false;
            preview.combat_only = false;
            preview
        }
        None => c.new_minion(me.side, cid("BG37_Giant_910t")),
    };
    let wrong = c.new_minion(me.side, decoy);
    let source = me.card;
    c.set_card_data(me.side, source, right.eid as i32);
    let mut options = vec![Item::Minion(right), Item::Minion(wrong)];
    c.rng().shuffle(&mut options);
    c.offer_discover(me.side, source, options);
}

fn resolve_holmes(c: &mut Ctx, side: Side, source: CardId, item: Item) -> Option<Item> {
    let right = c.card_data(side, source) as EntityId;
    c.set_card_data(side, source, 0);
    let m = item.as_minion()?;
    if m.eid == right {
        if m.is_card("BG37_Giant_910t") {
            c.give_card(side, cid("BG37_Giant_910t2"));
        } else {
            let quantity = if db().get(source).is_golden() { 2 } else { 1 };
            for _ in 0..quantity {
                let copy = c.full_copy(m);
                c.add_to_hand(side, Item::Minion(copy));
            }
        }
    }
    None
}

fn select_murloc_to_gild(c: &mut Ctx, me: Me, remaining: i32, first: EntityId) {
    use crate::state::{Continuation, Pending};
    let excluded = if first == 0 { me.eid } else { first };
    let options = c.friendly_where(me.side, |m| {
        m.eid != excluded && m.is(Races::MURLOC) && !m.golden && m.def().golden.is_some()
    });
    if options.is_empty() {
        return;
    }
    let cont = Continuation::Followup {
        card: me.card,
        first: excluded,
        data: remaining,
    };
    if c.combat || c.triggered_battlecries > 0 {
        let target = *c.rng().pick(&options).unwrap();
        c.run_continuation(me.side, cont, target);
    } else if let Some(player) = c.player(me.side) {
        player.pending.push(Pending::Target { options, cont });
    }
}

const RECYCLEBOT: &str = "BG37_Giant_170";

fn snapshot_recyclebot(m: &mut Minion) {
    m.counter = bonus_keywords(m.kw).0 as i32;
}

fn arm_recyclebot(c: &mut Ctx, me: Me) {
    // The sold event carries the sale stats, but the instance is removed before on_sell.
    // The instance counter mirrors its transferable keywords while it is in the warband.
    let card = cid(RECYCLEBOT);
    c.set_card_data(me.side, card, me.data);
    c.set_card_data(me.side, card.instance(1), me.g());
    c.add_player_effect(me.side, card, 1);
}

fn recycle_satellites(c: &mut Ctx, me: Me, event: &Event) {
    let Event::Sold {
        side,
        card,
        atk,
        hp,
        ..
    } = *event
    else {
        return;
    };
    if side != me.side || db().normal_of(card) != me.card {
        return;
    }
    let keywords = Kw(c.card_data(side, me.card) as u32);
    let count = c.card_data(side, me.card.instance(1));
    if let Some(p) = c.player(side) {
        p.effects.retain(|effect| effect.card != me.card);
    }
    for _ in 0..count {
        let mut m = c.new_minion(side, cid("BG31_171t"));
        m.set_stats(atk, hp);
        m.give(keywords);
        c.add_to_hand(side, Item::Minion(m));
    }
}

pub fn scripts() -> Vec<(&'static str, Script)> {
    vec![
        ("BG34_Giant_324", E),
        (
            "BG34_Giant_362",
            Script {
                deathrattle: Some(|c, me| cast_goldrinn(c, me, 2 * me.g())),
                ..E
            },
        ),
        (
            "BG34_Giant_585",
            Script {
                rally: Some(|c, me, _| {
                    for _ in 0..me.g() {
                        if let Some(card) =
                            c.random_minion(|def| def.races.intersects(Races::DRAGON))
                        {
                            c.give_card(me.side, card);
                        }
                    }
                }),
                ..E
            },
        ),
        (
            "BG37_170",
            Script {
                on_event: Some(|c, me, event| {
                    if matches!(*event, Event::Magnetized { side, host, card }
            if side == me.side && host == me.eid && db().get(card).races.intersects(Races::MECH))
                        && c.advance_mission(me.side, me.eid, 1, 3)
                    {
                        scale_stats(c, me.eid, me.g());
                    }
                }),
                listens: ev::MAGNETIZED,
                shown: Some(|_, sh| vec![3, (3 - sh.counter()).max(0)]),
                ..E
            },
        ),
        (
            "BG37_176",
            Script {
                innate: Kw::DIVINE_SHIELD,
                on_event: Some(|c, me, event| {
                    if let Event::ShieldBlocked { side, amount, .. } = *event
                        && side == me.side
                    {
                        c.buff(me.eid, amount.saturating_mul(me.g()), 0);
                    }
                }),
                listens: ev::SHIELD_BLOCKED,
                ..E
            },
        ),
        (
            "BG37_181",
            Script {
                on_event: Some(|c, me, event| {
                    if matches!(*event, Event::ShieldLost { side, eid } if side == me.side && eid != me.eid)
                    {
                        c.give_kw(me.eid, Kw::DIVINE_SHIELD);
                    }
                }),
                listens: ev::SHIELD_LOST,
                ..E
            },
        ),
        (
            "BG37_516",
            Script {
                on_event: Some(|c, me, event| {
                    if event.side() == me.side && c.advance_mission(me.side, me.eid, 1, 15) {
                        let bonus = 5 * me.g();
                        spell_bonus(c, me.side, bonus, bonus);
                    }
                }),
                listens: ev::CARD_ADDED,
                shown: Some(|_, sh| vec![15, 5 * sh.g(), 5 * sh.g(), (15 - sh.counter()).max(0)]),
                ..E
            },
        ),
        (
            "BG37_Giant_171",
            Script {
                end_of_turn: Some(|c, me| {
                    let shields = c
                        .friendly_where(me.side, |m| m.has(Kw::DIVINE_SHIELD))
                        .len();
                    for _ in 0..(1 + shields) * me.g() as usize {
                        c.you_cast(me.side, cid("BG33_817"), 0, 0, 0);
                    }
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_172",
            Script {
                start_of_combat: Some(|c, me| {
                    for target in c.neighbors(me.eid) {
                        if let Some(m) = c.minion_mut(target).filter(|m| m.has(Kw::DIVINE_SHIELD)) {
                            let extra = (1 + me.g()) as u8;
                            m.shield_max = m.shield_max.saturating_add(extra);
                            m.shield_hits = m.shield_hits.max(1).saturating_add(extra);
                        } else {
                            c.give_kw(target, Kw::DIVINE_SHIELD);
                        }
                    }
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_230",
            Script {
                battlecry: Some(|c, me, _| breakout(c, me)),
                deathrattle: Some(breakout),
                rally: Some(|c, me, _| breakout(c, me)),
                ..E
            },
        ),
        ("BG37_Giant_231", E),
        (
            "BG37_Giant_232",
            Script {
                activate: Some((2, TargetSpec::None, golden_tier_four)),
                ..E
            },
        ),
        (
            "BG37_Giant_300",
            Script {
                deathrattle: Some(|c, me| {
                    for target in neighboring_deathrattle_targets(c, me) {
                        for _ in 0..me.g() {
                            c.trigger_battlecry_ext(me.side, target);
                        }
                    }
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_301",
            Script {
                activate: Some((0, TargetSpec::None, |c, me, _| {
                    give_n(c, me.side, "BG28_897", 3 * me.g() as usize)
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_302",
            Script {
                deathrattle: Some(|c, me| spell_supply(c, me, GOLDRINN)),
                ..E
            },
        ),
        (
            "BG37_Giant_303",
            Script {
                on_event: Some(|c, me, event| {
                    if matches!(*event, Event::Attacks { side, attacker, .. }
            if side == me.side && attacker != me.eid && c.minion(attacker).is_some_and(|m| m.is(Races::BEAST)))
                    {
                        cast_goldrinn(c, me, me.g());
                    }
                }),
                listens: ev::ATTACKS,
                ..E
            },
        ),
        (
            "BG37_Giant_304",
            Script {
                battlecry: Some(|c, me, _| assistant_fodder(c, me)),
                rally: Some(|c, me, _| assistant_fodder(c, me)),
                ..E
            },
        ),
        (
            "BG37_Giant_305",
            Script {
                activate: Some((0, TargetSpec::Tavern, |c, me, target| {
                    if let Some(keywords) = c.consume(me.side, me.eid, target, me.g()) {
                        copy_bonus_keywords(c, me.eid, keywords);
                    }
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_306",
            Script {
                activate: Some((0, TargetSpec::FriendlyOther, |c, me, target| {
                    for _ in 0..me.g() {
                        for eid in [me.eid, target] {
                            c.you_cast(me.side, cid("BG28_814"), 0, eid, 0);
                        }
                    }
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_400",
            Script {
                battlecry: Some(|c, me, _| mount(c, me)),
                deathrattle: Some(mount),
                rally: Some(|c, me, _| mount(c, me)),
                ..E
            },
        ),
        (
            "BG37_Giant_401",
            Script {
                activate: Some((3, TargetSpec::None, |c, me, _| {
                    let count = c.end_of_turn_mult(me.side) * me.g() as u32;
                    c.run_board_hook(me.side, |script| script.end_of_turn, count, "end of turn");
                })),
                ..E
            },
        ),
        ("BG37_Giant_402", E),
        (
            "BG37_Giant_500",
            Script {
                on_event: Some(|c, me, event| {
                    let Event::Played { side, eid, played } = *event else {
                        return;
                    };
                    if side != me.side || played.source == me.eid {
                        return;
                    }
                    for _ in 0..me.g() {
                        if c.minion(eid)
                            .is_some_and(|m| minion_has(m, Hook::Deathrattle))
                        {
                            c.trigger_deathrattles(side, eid);
                        }
                        if c.minion(eid).is_some_and(|m| minion_has(m, Hook::Rally)) {
                            c.trigger_rally(side, eid, 0);
                        }
                    }
                }),
                listens: ev::PLAYED,
                ..E
            },
        ),
        (
            "BG37_Giant_502",
            Script {
                activate: Some((
                    1,
                    TargetSpec::AnyRaceOther(Races::DEMON),
                    |c, me, target| {
                        c.buff(target, 0, 15 * me.g());
                        c.give_kw(target, Kw::RESILIENT);
                    },
                )),
                ..E
            },
        ),
        (
            "BG37_Giant_503",
            Script {
                on_event: Some(|c, me, event| {
                    if matches!(*event, Event::SpellCast { side, tavern: true, .. } if side == me.side)
                    {
                        c.add_fodder(me.side, (2 * me.g()) as u8, 1);
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        (
            "BG37_HeroPowerSpell_000",
            Script {
                spell: Some(|c, me, _| install_power(c, me, "Lucky Roll")),
                flags: flag::CAST_ON_BUY,
                ..E
            },
        ),
        (
            "BG37_HeroPowerSpell_001",
            Script {
                spell: Some(|c, me, _| install_power(c, me, "Double Time")),
                flags: flag::CAST_ON_BUY,
                ..E
            },
        ),
        (
            "BG37_HeroPowerSpell_003",
            Script {
                spell: Some(|c, me, _| install_power(c, me, "Growing Collection")),
                flags: flag::CAST_ON_BUY,
                ..E
            },
        ),
        (
            "BG37_HeroPowerSpell_004",
            Script {
                spell: Some(|c, me, _| install_power(c, me, "Alternate Timeline")),
                flags: flag::CAST_ON_BUY,
                ..E
            },
        ),
        (
            "BG37_HeroPowerSpell_005",
            Script {
                spell: Some(|c, me, _| install_power(c, me, "Cloning Gallery")),
                flags: flag::CAST_ON_BUY,
                ..E
            },
        ),
        (
            "BG37_515",
            Script {
                deathrattle: Some(|c, me| {
                    let cards = hand_discards(c, me.side);
                    if cards.len() >= 2 {
                        for hid in cards.into_iter().rev().take(2) {
                            discard_card(c, me.side, hid);
                        }
                        summon_n(c, me, "BG37_515", 1, me.golden);
                    }
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_520",
            Script {
                activate: Some((0, TargetSpec::Hand, |c, me, target| {
                    if discard_card(c, me.side, target).is_some() {
                        for eid in c
                            .friendly_where(me.side, |m| m.is(Races::ABERRATION))
                            .into_iter()
                            .take(me.g() as usize)
                        {
                            c.give_kw(eid, Kw::REBORN);
                        }
                    }
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_522",
            Script {
                activate: Some((1, TargetSpec::None, |c, me, _| {
                    let tier = c.tier(me.side);
                    let cards: Vec<_> = (0..3 * me.g())
                        .filter_map(|_| c.random_spell(|d| d.tier <= tier))
                        .collect();
                    give_linked_group(c, me.side, &cards, me.g() as u8);
                })),
                ..E
            },
        ),
        ("BG37_Giant_523", E),
        (
            "BG37_Giant_524",
            Script {
                on_event: Some(|c, me, event| {
                    if matches!(*event, Event::SpellCast { side, target, .. } if side == me.side && target == me.eid)
                        && turn_use(c, me.eid, 2)
                    {
                        spell_supply(c, me, "BG36_305");
                    }
                }),
                listens: ev::SPELL_CAST,
                start_of_turn: Some(reset_turn_uses),
                flags: flag::TURN_USES,
                ..E
            },
        ),
        (
            "BG37_Giant_526",
            Script {
                activate: Some((0, TargetSpec::None, |c, me, _| {
                    let count = hand_discards(c, me.side)
                        .into_iter()
                        .filter(|&hid| discard_card(c, me.side, hid).is_some())
                        .count() as i32;
                    let bonus = 5 * me.g() * count;
                    for target in c.friendly(me.side) {
                        c.buff(target, bonus, bonus);
                    }
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_528",
            Script {
                deathrattle: Some(|c, me| {
                    let discarded = c.player_ref(me.side).map_or(0, |p| p.stats.cards_discarded);
                    let bonus = (4 * me.g()).saturating_mul(discarded.saturating_add(1));
                    buff_deity(c, me.side, bonus, bonus);
                }),
                shown: Some(|c, sh| {
                    let discarded = c.player_ref(sh.side).map_or(0, |p| p.stats.cards_discarded);
                    let bonus = (4 * sh.g()).saturating_mul(discarded.saturating_add(1));
                    vec![bonus, bonus]
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_531",
            Script {
                deathrattle: Some(|c, me| {
                    if let Some((a, h)) = c.deathrattle_stats(me.side, me.eid) {
                        buff_deity(
                            c,
                            me.side,
                            a.saturating_mul(me.g()),
                            h.saturating_mul(me.g()),
                        );
                    }
                }),
                ..E
            },
        ),
        ("BG37_Giant_532", E),
        (
            "BG37_Giant_533",
            Script {
                activate: Some((2, TargetSpec::None, |c, me, _| {
                    for _ in 0..3 * me.g() {
                        c.discover_minion(me.side, me.card, 3, |d| {
                            d.races.intersects(Races::MECH) && d.kw.has(Kw::MAGNETIC)
                        });
                    }
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_534",
            Script {
                start_of_combat: Some(|c, me| {
                    if let Some((attack, health)) = deity_stats(c, me.side) {
                        c.buff(
                            me.eid,
                            attack.saturating_mul(me.g()),
                            health.saturating_mul(me.g()),
                        );
                    }
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_535",
            Script {
                battlecry: Some(|c, me, _| spell_supply(c, me, "BG36_303")),
                deathrattle: Some(|c, me| spell_supply(c, me, "BG36_303")),
                ..E
            },
        ),
        (
            "BG37_Giant_801",
            Script {
                battlecry: Some(|c, me, _| select_murloc_to_gild(c, me, me.g(), 0)),
                followup: Some(|c, me, target| {
                    if let Some(m) = c.minion_mut(target) {
                        make_golden(m);
                    }
                    if me.data > 1 {
                        select_murloc_to_gild(c, me, me.data - 1, target);
                    }
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_805",
            Script {
                activate: Some((1, TargetSpec::None, |c, me, _| {
                    let tier = c.tier(me.side);
                    for _ in 0..me.g() {
                        c.discover_spell(me.side, me.card, 3, |d| d.tier <= tier);
                    }
                })),
                discover_pick: Some(|c, side, _, pick| {
                    let mut apprentice = c.new_minion(side, cid("BG33_890t"));
                    apprentice.counter = i32::from(pick.card().0) + 1;
                    c.add_to_hand(side, Item::Minion(apprentice));
                    Some(pick)
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_806",
            Script {
                rally: Some(|c, me, _| spell_bonus(c, me.side, me.g(), me.g())),
                ..E
            },
        ),
        (
            "BG37_Giant_810",
            Script {
                on_event: Some(|c, me, event| {
                    gold_counter(c, me, event, 5, |c, me| {
                        for target in c.friendly_where(me.side, |m| m.is(Races::QUILBOAR)) {
                            gems_on(c, me.side, target, me.g());
                        }
                    });
                }),
                listens: ev::GOLD_SPENT,
                shown: Some(|_, sh| vec![5, 5 - sh.counter()]),
                ..E
            },
        ),
        (
            "BG37_Giant_811",
            Script {
                on_event: Some(|c, me, event| {
                    if let Event::GemPlayed { side, target } = *event
                        && side == me.side
                        && turn_use(c, me.eid, 3 * me.g())
                    {
                        c.give_kw_temp(target, Kw::RESILIENT);
                    }
                }),
                listens: ev::GEM_PLAYED,
                start_of_turn: Some(reset_turn_uses),
                flags: flag::TURN_USES,
                ..E
            },
        ),
        (
            "BG37_Giant_812",
            Script {
                battlecry: Some(smuggle_gems),
                activate: Some((0, TargetSpec::None, smuggle_gems)),
                ..E
            },
        ),
        (
            "BG37_Giant_815",
            Script {
                on_event: Some(|c, me, event| {
                    if played_race(me, event, Races::QUILBOAR).is_some() {
                        spell_supply(c, me, BLOOD_GEM);
                        gems_on(c, me.side, me.eid, me.g());
                    }
                }),
                listens: ev::PLAYED,
                ..E
            },
        ),
        (
            "BG37_Giant_816",
            Script {
                battlecry: Some(|c, me, _| gift_gems(c, me)),
                deathrattle: Some(gift_gems),
                ..E
            },
        ),
        (
            "BG37_Giant_823",
            Script {
                on_event: Some(|c, me, event| {
                    if let Event::Died {
                        side, eid, card, ..
                    } = *event
                        && side == me.side
                        && c.dead_record(side, eid).map_or_else(
                            || db().get(card).mech.has(Mech::DEATHRATTLE),
                            |record| record.had_deathrattle,
                        )
                    {
                        spell_bonus(c, side, me.g(), 0);
                    }
                }),
                listens: ev::DIED,
                ..E
            },
        ),
        (
            "BG37_Giant_826",
            Script {
                activate: Some((0, TargetSpec::None, |c, me, _| {
                    let candidates: Vec<_> = c.boards[me.side]
                        .iter()
                        .filter(|m| {
                            m.alive()
                                && m.eid != me.eid
                                && !db().get(m.normal_card()).name.starts_with("Timewarped ")
                        })
                        .map(Minion::normal_card)
                        .collect();
                    if let Some(card) = c.rng().pick(&candidates).copied() {
                        for _ in 0..me.g() {
                            c.give_card(me.side, card);
                        }
                    }
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_830",
            Script {
                battlecry: Some(|c, me, _| spell_supply(c, me, "BG37_894")),
                deathrattle: Some(|c, me| spell_supply(c, me, "BG37_894")),
                ..E
            },
        ),
        (
            "BG37_Giant_831",
            Script {
                activate: Some((1, TargetSpec::None, |c, me, _| {
                    for target in c.tavern_minions(me.side) {
                        scale_stats(c, target, me.g());
                    }
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_835",
            Script {
                on_event: Some(|c, me, event| {
                    if let Some(target) = played_race(me, event, Races::ELEMENTAL) {
                        for _ in 0..me.g() {
                            let card = *c.rng().pick(&INVOCATIONS).unwrap();
                            c.you_cast(me.side, cid(card), 0, target, 0);
                        }
                    }
                }),
                listens: ev::PLAYED,
                ..E
            },
        ),
        (
            "BG37_Giant_836",
            Script {
                activate: Some((0, TargetSpec::FriendlyOther, |c, me, target| {
                    let Some((side, index)) = c.locate(target) else {
                        return;
                    };
                    let keywords = c.boards[side][index].kw;
                    copy_minion_stats(c, target, me.eid, me.g());
                    c.sell_minion(side, index);
                    copy_bonus_keywords(c, me.eid, keywords);
                })),
                ..E
            },
        ),
        (
            "BG34_Giant_324t",
            Script {
                spell: Some(summoning_spell),
                spell_target: TargetSpec::AnyTyped,
                ..E
            },
        ),
        (
            "BG34_Giant_324_Gt",
            Script {
                spell: Some(summoning_spell),
                spell_target: TargetSpec::AnyTyped,
                ..E
            },
        ),
        (
            "BG34_Treasure_610",
            Script {
                spell: Some(|c, me, _| {
                    if c.timewarp_purchase[me.side] {
                        buy_deferred_spell(c, me);
                        if c.player_ref(me.side)
                            .is_some_and(|p| !p.effects.iter().any(|effect| effect.card == me.card))
                        {
                            c.add_player_effect(me.side, me.card, 1);
                        }
                    }
                }),
                flags: flag::CAST_ON_BUY | flag::UNPLAYABLE,
                start_of_turn: Some(scroll_turn),
                ..E
            },
        ),
        (
            "BG37_Giant_233",
            Script {
                on_fill_shop: Some(shop_bounties),
                ..E
            },
        ),
        (
            "BG37_Giant_307",
            Script {
                end_of_turn: Some(traverse),
                ..E
            },
        ),
        (
            "BG37_Giant_521",
            Script {
                on_create: Some(init_stat_snapshot),
                on_event: Some(sync_stat_snapshot),
                listens: ev::SUMMONED,
                on_stats: Some(|c, me| {
                    if let Some((a, h)) = track_stat_change(c, me)
                        && (a > 0 || h > 0)
                    {
                        buff_deity(
                            c,
                            me.side,
                            a.saturating_mul(me.g()),
                            h.saturating_mul(me.g()),
                        );
                    }
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_820",
            Script {
                on_create: Some(init_stat_snapshot),
                on_event: Some(sync_stat_snapshot),
                listens: ev::SUMMONED,
                on_stats: Some(sergeant_growth),
                deathrattle: Some(|c, me| {
                    let progress = c
                        .minion(me.eid)
                        .map(|m| m.counter)
                        .or_else(|| c.dead_record(me.side, me.eid).map(|m| m.counter))
                        .unwrap_or(0);
                    let health = 3 * me.g().saturating_add(progress);
                    for target in c.friendly_where(me.side, |m| m.eid != me.eid) {
                        c.buff(target, 0, health);
                    }
                }),
                flags: flag::IMPROVES,
                shown: Some(|_, sh| vec![3 * sh.g().saturating_add(sh.counter())]),
                ..E
            },
        ),
        (
            "BG37_Giant_822",
            Script {
                deathrattle: Some(nightmare),
                ..E
            },
        ),
        (
            GRAVEROBBER,
            Script {
                activate: Some((0, TargetSpec::FriendlyOther, rob_grave)),
                start_of_turn: Some(clear_graverobber),
                flags: flag::TURN_IN_HAND,
                ..E
            },
        ),
        (
            "BG37_Giant_880",
            Script {
                spell: Some(|c, me, _| {
                    if c.timewarp_purchase[me.side] {
                        buy_deferred_spell(c, me);
                    } else {
                        c.gain_gold(me.side, piggy_amount(c.g.turn, me.data));
                    }
                }),
                shown: Some(|c, sh| vec![piggy_amount(c.g.turn, sh.data)]),
                flags: flag::CAST_ON_BUY,
                ..E
            },
        ),
        (
            "BG37_Giant_882",
            Script {
                spell: Some(|c, me, _| {
                    let race = c.most_common_race(me.side).unwrap_or(Races::NONE);
                    gifted_discover(c, me, race, 1, c.tier(me.side), 1);
                }),
                discover_pick: Some(take_gifted_pick),
                ..E
            },
        ),
        (
            "BG37_Giant_885",
            Script {
                spell: Some(|c, me, _| gifted_discover(c, me, Races::NONE, 6, 6, 2)),
                discover_pick: Some(take_gifted_pick),
                ..E
            },
        ),
        (
            "BG37_Giant_886",
            Script {
                spell_target: TargetSpec::FriendlyOrTavern,
                spell: Some(rite_of_atrocity),
                discover_pick: Some(take_gifted_pick),
                ..E
            },
        ),
        (
            "BG37_Giant_887",
            Script {
                spell: Some(install_wisdomball),
                persistent_event: Some(helpful_refresh),
                persistent_listens: ev::REFRESHED,
                start_of_turn: Some(|c, me| {
                    if let Some(p) = c.player(me.side) {
                        p.effects.retain(|effect| effect.card != me.card);
                    }
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_889",
            Script {
                spell_target: TargetSpec::FriendlyOrTavern,
                spell: Some(|c, _, target| {
                    for keyword in Kw::BONUS {
                        c.give_kw(target, keyword);
                    }
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_891",
            Script {
                activate: Some((2, TargetSpec::None, |c, me, _| {
                    let mut choices: Vec<_> = c.boards[me.side]
                        .iter()
                        .filter(|m| m.alive())
                        .map(|m| (m.atk, m.eid))
                        .collect();
                    c.rng().shuffle(&mut choices);
                    choices.sort_by_key(|&(attack, _)| attack);
                    for (_, target) in choices.into_iter().take(2) {
                        scale_stats(c, target, me.g());
                    }
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_892",
            Script {
                activate: Some((3, TargetSpec::None, |c, me, _| {
                    let race = c.most_common_race(me.side).unwrap_or(Races::NONE);
                    gifted_discover(c, me, race, 4, c.tier(me.side).max(6), me.g());
                })),
                discover_pick: Some(take_gifted_pick),
                ..E
            },
        ),
        (
            "BG37_Giant_893",
            Script {
                activate: Some((0, TargetSpec::None, |c, me, _| {
                    discover_timewarp(c, me, true, false)
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_894",
            Script {
                on_event: Some(|c, me, event| {
                    if matches!(*event, Event::Played { side, played, .. } if side == me.side && played.races.is_none())
                    {
                        c.counter_perm(me.side, me.eid, me.g());
                    }
                }),
                listens: ev::PLAYED,
                deathrattle: Some(|c, me| {
                    let counter = c
                        .minion(me.eid)
                        .map(|m| m.counter)
                        .or_else(|| c.dead_record(me.side, me.eid).map(|m| m.counter))
                        .unwrap_or(0);
                    let amount = phalanx_bonus(me.g(), counter);
                    for (eid, _) in one_minion_per_type(c, me.side, |m| m.eid != me.eid) {
                        c.buff_perm(me.side, eid, amount, amount);
                    }
                }),
                flags: flag::IMPROVES,
                shown: Some(|_, sh| {
                    let amount = phalanx_bonus(sh.g(), sh.counter());
                    vec![amount, amount]
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_895",
            Script {
                start_of_turn: Some(|c, me| {
                    if let Some(m) = c.find_any_mut(me.eid) {
                        m.counter = (m.counter + 1).min(4);
                    }
                }),
                on_sell: Some(|c, me| {
                    let tier = (2 + me.data).min(6) as u8;
                    gifted_discover(c, me, Races::NONE, tier, tier, me.g());
                }),
                on_merge: Some(|m, parts| {
                    m.counter = parts.iter().map(|part| part.counter).max().unwrap_or(0);
                }),
                shown: Some(|_, sh| vec![(2 + sh.counter()).min(6)]),
                discover_pick: Some(take_gifted_pick),
                ..E
            },
        ),
        (
            "BG37_Giant_896",
            Script {
                on_event: Some(|c, me, event| {
                    if let Event::SpellCast {
                        side,
                        card,
                        target,
                        tavern: true,
                        data,
                        opt,
                    } = *event
                        && side == me.side
                        && c.cast_on_friendly
                        && c.card_data(side, cid("BG37_Giant_896")) == 0
                        && let Some((_, i)) = c.locate(target)
                        && let Some(left) = i
                            .checked_sub(1)
                            .and_then(|i| c.boards[side].get(i))
                            .map(|m| m.eid)
                    {
                        let spec = effect_target_spec(card).unwrap_or(TargetSpec::None);
                        if c.legal_targets(side, spec, 0).contains(&left) {
                            let reflect = cid("BG37_Giant_896");
                            c.set_card_data(side, reflect, 1);
                            for _ in 0..me.g() {
                                c.cast_spell(side, card, data, left, opt);
                            }
                            c.set_card_data(side, reflect, 0);
                        }
                    }
                }),
                listens: ev::SPELL_CAST,
                ..E
            },
        ),
        (
            "BG37_Giant_897",
            Script {
                activate: Some((3, TargetSpec::None, |c, me, _| {
                    for _ in 0..me.g() {
                        darkmoon::discover_prize(c, me.side, me.card, 3);
                    }
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_899",
            Script {
                activate: Some((4, TargetSpec::None, |c, me, _| {
                    discover_timewarp(c, me, false, true)
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_900",
            Script {
                deathrattle: Some(|c, me| {
                    summon_n(c, me, "UNG_999t2t1", 2 * me.g() as usize, false)
                }),
                ..E
            },
        ),
        (
            "BG37_Giant_901",
            Script {
                activate: Some((3, TargetSpec::FriendlyOther, |c, me, target| {
                    copy_minion_stats(c, me.eid, target, me.g())
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_902",
            Script {
                on_event: Some(|c, me, event| {
                    if let Event::CardPlayed { side, card, .. } = *event
                        && side == me.side
                    {
                        let tier = db().get(card).tier;
                        let bonus = 2 * me.g();
                        for target in c.friendly_where(side, |m| m.tier >= tier) {
                            c.buff(target, bonus, bonus);
                        }
                    }
                }),
                listens: ev::CARD_PLAYED,
                ..E
            },
        ),
        (
            "BG37_Giant_910",
            Script {
                activate: Some((0, TargetSpec::None, holmes_guess)),
                discover_pick: Some(resolve_holmes),
                ..E
            },
        ),
        (
            "BG37_Giant_910t2",
            Script {
                spell: Some(|c, me, _| c.gain_gold(me.side, 3)),
                ..E
            },
        ),
        (
            "BG37_Giant_911",
            Script {
                activate: Some((1, TargetSpec::FriendlyOther, |c, me, target| {
                    if let Some(races) = c
                        .minion(target)
                        .map(|m| m.races)
                        .filter(|races| !races.is_none())
                    {
                        let race = target_type(c, races);
                        discover_type(c, me, race, 1, c.tier(me.side));
                    }
                })),
                ..E
            },
        ),
        (
            "BG37_Giant_170",
            Script {
                on_create: Some(snapshot_recyclebot),
                on_merge: Some(|m, _| snapshot_recyclebot(m)),
                on_stats: Some(|c, me| {
                    if let Some(m) = c.minion_mut(me.eid) {
                        snapshot_recyclebot(m);
                    }
                }),
                on_event: Some(|c, me, event| {
                    if event.side() == me.side
                        && let Some(m) = c.minion_mut(me.eid)
                    {
                        snapshot_recyclebot(m);
                    }
                }),
                listens: ev::SUMMONED
                    | ev::MAGNETIZED
                    | ev::BONUS_KW_GAINED
                    | ev::PLAYED
                    | ev::SPELL_CAST
                    | ev::SHIELD_LOST,
                start_of_turn: Some(|c, me| {
                    if let Some(m) = c.minion_mut(me.eid) {
                        snapshot_recyclebot(m);
                    }
                }),
                on_sell: Some(arm_recyclebot),
                persistent_event: Some(recycle_satellites),
                persistent_listens: ev::SOLD,
                ..E
            },
        ),
        // Timewarped Tumor: Whenever you discard a minion, gain its Bonus Keywords and stats
        // (Golden: double its stats).
        (
            "BG37_Giant_525",
            Script {
                on_event: Some(|c, me, e| {
                    if matches!(e, Event::Discarded { side, .. } if *side == me.side)
                        && let Some(Item::Minion(m)) = c.last_discarded_item.clone()
                    {
                        for k in BONUS_KWS {
                            if m.has(k) {
                                c.give_kw(me.eid, k);
                            }
                        }
                        c.buff(
                            me.eid,
                            m.atk.saturating_mul(me.g()),
                            m.max_hp.saturating_mul(me.g()),
                        );
                    }
                }),
                listens: ev::DISCARDED,
                ..E
            },
        ),
        // Timewarped Voidpriest: After you discard a card, get a copy of it. (3 (6) times per turn.)
        (
            "BG37_Giant_529",
            Script {
                on_event: Some(|c, me, e| {
                    if !matches!(e, Event::Discarded { side, .. } if *side == me.side) {
                        return;
                    }
                    let limit = 3 * me.g();
                    let ok = c.minion_mut(me.eid).is_some_and(|m| {
                        if m.counter < limit {
                            m.counter += 1;
                            true
                        } else {
                            false
                        }
                    });
                    if !ok {
                        return;
                    }
                    match c.last_discarded_item.clone() {
                        Some(Item::Minion(m)) => {
                            let copy = c.full_copy(&m);
                            c.add_to_hand(me.side, Item::Minion(copy));
                        }
                        Some(Item::Spell { card, data }) => {
                            c.add_to_hand(me.side, Item::Spell { card, data });
                        }
                        None => {}
                    }
                }),
                listens: ev::DISCARDED,
                start_of_turn: Some(reset_turn_uses),
                flags: flag::TURN_USES,
                ..E
            },
        ),
    ]
}
