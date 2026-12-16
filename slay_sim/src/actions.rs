use pyo3::prelude::*;
use pyo3::types::PyDict;
use smallvec::SmallVec;
use sts2_core::map::{MapCoord, MapPointType};
use sts2_core::run_manager::{Phase, RunAction, RunManager};
use sts2_core::runstate::ScreenReward;
use sts2_core::{card_by_uid, Action};

pub fn phase_str(phase: Phase) -> &'static str {
    match phase {
        Phase::MapChoice => "MapChoice",
        Phase::Combat => "Combat",
        Phase::CardReward => "CardReward",
        Phase::BossRelic => "BossRelic",
        Phase::Shop => "Shop",
        Phase::RestSite => "RestSite",
        Phase::Event => "Event",
        Phase::Treasure => "Treasure",
        Phase::Rewards => "Rewards",
        Phase::RunOver => "RunOver",
    }
}

pub fn map_point_type_str(pt: MapPointType) -> &'static str {
    match pt {
        MapPointType::Unassigned => "Unassigned",
        MapPointType::Unknown => "Unknown",
        MapPointType::Monster => "Monster",
        MapPointType::Elite => "Elite",
        MapPointType::Boss => "Boss",
        MapPointType::Shop => "Shop",
        MapPointType::RestSite => "RestSite",
        MapPointType::Treasure => "Treasure",
        MapPointType::Ancient => "Ancient",
    }
}

/// Maps combat-level `RunAction` variants to `sts2_core::Action`.
pub fn run_action_to_combat_action(action: RunAction) -> Option<Action> {
    match action {
        RunAction::PlayCard { hand_idx, target } => Some(Action::PlayCard {
            hand_index: u8::try_from(hand_idx).ok()?,
            target: target.and_then(|t| u8::try_from(t).ok()),
        }),
        RunAction::EndTurn => Some(Action::EndTurn),
        RunAction::DrinkPotion { potion_slot, target } => Some(Action::DrinkPotion {
            potion_slot: u8::try_from(potion_slot).ok()?,
            target: target.and_then(|t| u8::try_from(t).ok()),
        }),
        RunAction::CombatResolveChoice { option } => {
            let selection: SmallVec<[u8; 4]> = match option {
                Some(i) => {
                    let mut v = SmallVec::new();
                    v.push(u8::try_from(i).ok()?);
                    v
                }
                None => SmallVec::new(),
            };
            Some(Action::ResolveChoice { selection })
        }
        RunAction::CombatResolveChoiceTakeFirst { count } => Some(Action::ResolveChoice {
            selection: (0..count).collect(),
        }),
        _ => None,
    }
}

fn annotate_card_extras<'py>(d: &Bound<'py, PyDict>, c: &sts2_core::cards::Card) -> PyResult<()> {
    d.set_item("upgraded", c.upgrade_level())?;
    let (eid, eamt) = c
        .enchantments
        .first()
        .map_or((None, -1), |(e, a)| (Some(e.python_name()), a));
    d.set_item("enchant_id", eid)?;
    d.set_item("enchant_amount", eamt)?;
    let replay =
        c.base_replay_count.max(0) + sts2_core::enchantment_hooks::enchant_play_count_bonus(c);
    d.set_item("replay_count", replay)?;
    if c.card_id == sts2_core::cards::CardId::MadScience {
        let packed = c.combat_var(sts2_core::cards::VarKey::Generic);
        let t_type = if packed != 0 {
            ((packed >> 4) & 0xf) + 1
        } else {
            match c.card_type {
                sts2_core::cards::CardType::Skill => 2,
                sts2_core::cards::CardType::Power => 3,
                _ => 1,
            }
        };
        let t_rider = packed & 0xf;
        d.set_item("tinker_type", t_type)?;
        d.set_item("tinker_rider", t_rider)?;
    }
    Ok(())
}

fn unpicked_offer_pos(rm: &RunManager, idx: usize) -> usize {
    let picked = rm.deck_select_picked();
    if picked.is_empty() {
        idx
    } else {
        (0usize..)
            .filter(|p| !picked.contains(p))
            .nth(idx)
            .unwrap_or(idx)
    }
}

fn find_next_map_point(rm: &RunManager, col: i32) -> Option<(i32, i32, &'static str)> {
    let map = rm.run_state.current_act_map.as_ref()?;
    if rm.pending_ancient_entry() {
        if let Some(start_idx) = map.start {
            let start = map.point(start_idx);
            if start.coord.col == col {
                return Some((start.coord.row, start.coord.col, map_point_type_str(start.point_type)));
            }
        }
        return None;
    }
    if let Some(cur_coord) = rm.run_state.current_room.as_ref().and_then(|r| r.map_coord) {
        if let Some(&cur_idx) = map.grid.get(&cur_coord) {
            let cur_pt = map.point(cur_idx);
            for &child_idx in &cur_pt.children {
                let child = map.point(child_idx);
                if child.coord.col == col {
                    return Some((child.coord.row, child.coord.col, map_point_type_str(child.point_type)));
                }
            }
            if rm.run_state.winged_boots_uses_remaining() {
                if let Some(&idx) = map.grid.get(&MapCoord::new(col, cur_coord.row + 1)) {
                    let pt = map.point(idx);
                    return Some((pt.coord.row, pt.coord.col, map_point_type_str(pt.point_type)));
                }
            }
            if let Some(boss_idx) = map.boss {
                let boss = map.point(boss_idx);
                if boss.coord.col == col && cur_coord.row + 1 == boss.coord.row {
                    return Some((boss.coord.row, boss.coord.col, map_point_type_str(boss.point_type)));
                }
            }
            if let Some(sb_idx) = map.second_boss {
                let sb = map.point(sb_idx);
                if sb.coord.col == col && cur_coord.row + 1 == sb.coord.row {
                    return Some((sb.coord.row, sb.coord.col, map_point_type_str(sb.point_type)));
                }
            }
        }
    } else {
        if let Some(start_idx) = map.start {
            for &child_idx in &map.point(start_idx).children {
                let child = map.point(child_idx);
                if child.coord.col == col {
                    return Some((child.coord.row, child.coord.col, map_point_type_str(child.point_type)));
                }
            }
        }
        // Fallback: look up row 1 (or row 0 for single-lane maps).
        for row in [1, 0] {
            if let Some(&idx) = map.grid.get(&MapCoord::new(col, row)) {
                let pt = map.point(idx);
                return Some((pt.coord.row, pt.coord.col, map_point_type_str(pt.point_type)));
            }
        }
    }
    None
}

/// Converts a legal `RunAction` into a structured Python dictionary enriched with context fields.
pub fn run_action_to_dict<'py>(
    py: Python<'py>,
    rm: &RunManager,
    idx_in_list: usize,
    action: RunAction,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("index", idx_in_list)?;
    match action {
        RunAction::Move { col } => {
            d.set_item("kind", "Move")?;
            d.set_item("col", col)?;
            if let Some((row, c, pt)) = find_next_map_point(rm, col) {
                d.set_item("row", row)?;
                d.set_item("node_col", c)?;
                d.set_item("point_type", pt)?;
            }
        }
        RunAction::PlayCard { hand_idx, target } => {
            d.set_item("kind", "PlayCard")?;
            d.set_item("hand_idx", hand_idx)?;
            d.set_item("target", target)?;
            if let Some(cs) = rm.combat.as_ref() {
                if let Some(&uid) = cs.player.hand.get(hand_idx) {
                    if let Some(card) = card_by_uid(&cs.cards, uid) {
                        d.set_item("card", card.card_id.to_python_name())?;
                        d.set_item("upgraded", card.upgrade_level())?;
                        d.set_item("cost", sts2_core::hooks::effective_card_cost(cs, uid))?;
                    }
                }
            }
        }
        RunAction::EndTurn => {
            d.set_item("kind", "EndTurn")?;
        }
        RunAction::CombatResolveChoice { option } => {
            d.set_item("kind", "CombatResolveChoice")?;
            d.set_item("option", option)?;
            if let (Some(opt_idx), Some(cs)) = (option, rm.combat.as_ref()) {
                if let Some(pc) = cs.pending_choice.as_ref() {
                    if let Some(opt) = pc.options.get(opt_idx) {
                        d.set_item("card", opt.card_id.to_python_name())?;
                        let opt_up = opt
                            .card_uid
                            .and_then(|uid| card_by_uid(&cs.cards, uid))
                            .map_or(u8::from(opt.upgraded), |c| c.upgrade_level());
                        d.set_item("upgraded", opt_up)?;
                        let hand_pos = opt
                            .card_uid
                            .and_then(|uid| cs.player.hand.iter().position(|&h| h == uid));
                        d.set_item("hand_pos", hand_pos)?;
                        d.set_item("source_pile", opt.source_pile.map(|p| format!("{p:?}")))?;
                        if let Some(uid) = opt.card_uid {
                            if let Some(c) = card_by_uid(&cs.cards, uid) {
                                annotate_card_extras(&d, c)?;
                                d.set_item("cost", sts2_core::hooks::effective_card_cost(cs, uid))?;
                            }
                        }
                    }
                }
            }
        }
        RunAction::CombatResolveChoiceTakeFirst { count } => {
            d.set_item("kind", "CombatResolveChoiceTakeFirst")?;
            d.set_item("count", count)?;
        }
        RunAction::DrinkPotion { potion_slot, target } => {
            d.set_item("kind", "DrinkPotion")?;
            d.set_item("potion_slot", potion_slot)?;
            d.set_item("target", target)?;
            if let Some(cs) = rm.combat.as_ref() {
                if let Some(p) = cs.player.potions.get(potion_slot) {
                    d.set_item("potion", p.python_name())?;
                }
            }
        }
        RunAction::PickCardReward { idx } => {
            d.set_item("kind", "PickCardReward")?;
            d.set_item("idx", idx)?;
            if let Some(i) = idx {
                if let Some(cid) = rm.card_reward_options().get(i) {
                    d.set_item("card", cid.to_python_name())?;
                    d.set_item(
                        "upgraded",
                        rm.card_reward_upgraded_flags().get(i).copied().unwrap_or(false),
                    )?;
                    let (eid, eamt) = rm
                        .card_reward_enchantments()
                        .get(i)
                        .and_then(|enc| enc.first())
                        .map_or((None, -1), |(e, a)| (Some(e.python_name()), a));
                    d.set_item("enchant_id", eid)?;
                    d.set_item("enchant_amount", eamt)?;
                }
            }
        }
        RunAction::PickRelicReward => {
            d.set_item("kind", "PickRelicReward")?;
            if let Some(r) = rm.run_state.relic_rewards.last() {
                d.set_item("relic", r.relic_id.to_python_name())?;
            }
        }
        RunAction::SkipRelic => {
            d.set_item("kind", "SkipRelic")?;
        }
        RunAction::PickBossRelic { idx } => {
            d.set_item("kind", "PickBossRelic")?;
            d.set_item("idx", idx)?;
            if let Some(r) = rm.boss_relic_options().get(idx) {
                d.set_item("relic", r.to_python_name())?;
            }
        }
        RunAction::LeaveShop => {
            d.set_item("kind", "LeaveShop")?;
        }
        RunAction::ShopBuyCard { idx } => {
            d.set_item("kind", "ShopBuyCard")?;
            d.set_item("idx", idx)?;
            if let Some(inv) = rm.shop_inventory() {
                if let Some(entry) = inv.cards.iter().chain(inv.colorless_cards.iter()).nth(idx) {
                    let relics = rm.run_state.active_relics();
                    d.set_item("price", inv.cost(&relics, entry.price))?;
                    if let Some(c) = &entry.card {
                        d.set_item("card", c.card_id.to_python_name())?;
                        d.set_item("upgraded", c.upgrade_level())?;
                    }
                }
            }
        }
        RunAction::ShopBuyRelic { idx } => {
            d.set_item("kind", "ShopBuyRelic")?;
            d.set_item("idx", idx)?;
            if let Some(inv) = rm.shop_inventory() {
                if let Some(entry) = inv.relics.get(idx) {
                    let relics = rm.run_state.active_relics();
                    d.set_item("price", inv.cost(&relics, entry.price))?;
                    if let Some(r) = entry.relic_id {
                        d.set_item("relic", r.to_python_name())?;
                    }
                }
            }
        }
        RunAction::ShopBuyPotion { idx } => {
            d.set_item("kind", "ShopBuyPotion")?;
            d.set_item("idx", idx)?;
            if let Some(inv) = rm.shop_inventory() {
                if let Some(entry) = inv.potions.get(idx) {
                    let relics = rm.run_state.active_relics();
                    d.set_item("price", inv.cost(&relics, entry.price))?;
                    if let Some(p) = entry.potion_kind {
                        d.set_item("potion", p.python_name())?;
                    }
                }
            }
        }
        RunAction::ShopRemoveCard { deck_idx } => {
            d.set_item("kind", "ShopRemoveCard")?;
            d.set_item("deck_idx", deck_idx)?;
            if let Some(inv) = rm.shop_inventory() {
                let relics = rm.run_state.active_relics();
                d.set_item("price", inv.cost(&relics, inv.removal_cost))?;
            }
            if let Some(c) = rm.run_state.master_deck.get(deck_idx) {
                d.set_item("card", c.card_id.to_python_name())?;
                annotate_card_extras(&d, c)?;
            }
        }
        RunAction::RestOption { idx } => {
            d.set_item("kind", "RestOption")?;
            d.set_item("idx", idx)?;
            let opts = rm.run_state.rest_site_options();
            if let Some(o) = opts.get(idx) {
                d.set_item("option_id", o.option_id())?;
                d.set_item("enabled", o.enabled())?;
            }
        }
        RunAction::SmithCard { idx } => {
            d.set_item("kind", "SmithCard")?;
            d.set_item("idx", idx)?;
            if let Some((deck_idx, c)) = rm
                .run_state
                .master_deck
                .iter()
                .enumerate()
                .filter(|(_, c)| c.is_upgradable())
                .nth(idx)
            {
                d.set_item("deck_idx", deck_idx)?;
                d.set_item("card", c.card_id.to_python_name())?;
                annotate_card_extras(&d, c)?;
            } else if let Some(pc) = rm.run_state.pending_choice.as_ref() {
                if let Some(opt) = pc.options.get(idx) {
                    d.set_item("card", opt.card_id.to_python_name())?;
                    d.set_item("upgraded", u8::from(opt.upgraded))?;
                }
            }
        }
        RunAction::PotionSwap { discard_slot } => {
            d.set_item("kind", "PotionSwap")?;
            d.set_item("discard_slot", discard_slot)?;
        }
        RunAction::EventChoice { idx } => {
            d.set_item("kind", "EventChoice")?;
            d.set_item("idx", idx)?;
            if let Some(opts) = sts2_content::events::dispatch::present(&rm.run_state) {
                if let Some(opt) = opts.get(idx) {
                    d.set_item("option_id", opt.option_id)?;
                    d.set_item("label", &opt.label)?;
                    d.set_item("enabled", opt.enabled)?;
                }
            }
        }
        RunAction::CollectTreasure => {
            d.set_item("kind", "CollectTreasure")?;
        }
        RunAction::SacrificeCardReward => {
            d.set_item("kind", "SacrificeCardReward")?;
        }
        RunAction::RerollCardReward => {
            d.set_item("kind", "RerollCardReward")?;
        }
        RunAction::RemoveDeckCard { idx } => {
            d.set_item("kind", "RemoveDeckCard")?;
            d.set_item("idx", idx)?;
            let pos = unpicked_offer_pos(rm, idx);
            if let Some(&deck_idx) = rm.run_state.removal_offer_order().get(pos) {
                d.set_item("deck_idx", deck_idx)?;
                if let Some(c) = rm.run_state.master_deck.get(deck_idx) {
                    d.set_item("card", c.card_id.to_python_name())?;
                    annotate_card_extras(&d, c)?;
                }
            }
        }
        RunAction::UpgradeDeckCard { idx } => {
            d.set_item("kind", "UpgradeDeckCard")?;
            d.set_item("idx", idx)?;
            let pos = unpicked_offer_pos(rm, idx);
            if let Some((deck_idx, c)) = rm
                .run_state
                .master_deck
                .iter()
                .enumerate()
                .filter(|(_, c)| c.is_upgradable())
                .nth(pos)
            {
                d.set_item("deck_idx", deck_idx)?;
                d.set_item("card", c.card_id.to_python_name())?;
                annotate_card_extras(&d, c)?;
            }
        }
        RunAction::TransformDeckCard { idx } => {
            d.set_item("kind", "TransformDeckCard")?;
            d.set_item("idx", idx)?;
            let pos = unpicked_offer_pos(rm, idx);
            if let Some(&deck_idx) = rm.transform_eligible_deck_indices().get(pos) {
                d.set_item("deck_idx", deck_idx)?;
                if let Some(c) = rm.run_state.master_deck.get(deck_idx) {
                    d.set_item("card", c.card_id.to_python_name())?;
                    annotate_card_extras(&d, c)?;
                }
            }
        }
        RunAction::ConfirmDeckSelection => {
            d.set_item("kind", "ConfirmDeckSelection")?;
        }
        RunAction::EnchantDeckCard { idx } => {
            d.set_item("kind", "EnchantDeckCard")?;
            d.set_item("idx", idx)?;
            let pos = unpicked_offer_pos(rm, idx);
            if let Some(&deck_idx) = rm.enchant_eligible_deck_indices().get(pos) {
                d.set_item("deck_idx", deck_idx)?;
                if let Some(c) = rm.run_state.master_deck.get(deck_idx) {
                    d.set_item("card", c.card_id.to_python_name())?;
                    annotate_card_extras(&d, c)?;
                }
            }
        }
        RunAction::GrantDeckCard { idx } => {
            d.set_item("kind", "GrantDeckCard")?;
            d.set_item("idx", idx)?;
            if let Some(grant) = rm.run_state.pending_card_grants.first() {
                if let Some(c) = grant.options.get(idx) {
                    d.set_item("card", c.card_id.to_python_name())?;
                    annotate_card_extras(&d, c)?;
                }
            }
        }
        RunAction::BlitzChoice { idx } => {
            d.set_item("kind", "BlitzChoice")?;
            d.set_item("idx", idx)?;
        }
        RunAction::TakeChestRelic { idx } => {
            d.set_item("kind", "TakeChestRelic")?;
            d.set_item("idx", idx)?;
        }
        RunAction::UsePotionOutOfCombat { potion_slot } => {
            d.set_item("kind", "UsePotionOutOfCombat")?;
            d.set_item("potion_slot", potion_slot)?;
            if let Some(p) = rm.run_state.potions.get(potion_slot) {
                d.set_item("potion", p.python_name())?;
            }
        }
        RunAction::DiscardPotion { potion_slot } => {
            d.set_item("kind", "DiscardPotion")?;
            d.set_item("potion_slot", potion_slot)?;
        }
        RunAction::TakeReward { idx } => {
            d.set_item("kind", "TakeReward")?;
            d.set_item("idx", idx)?;
            if let Some(entry) = rm.reward_screen().and_then(|s| s.iter().find(|e| e.index == idx)) {
                annotate_screen_reward(&d, &entry.reward)?;
            }
        }
        RunAction::SkipReward { idx } => {
            d.set_item("kind", "SkipReward")?;
            d.set_item("idx", idx)?;
            if let Some(entry) = rm.reward_screen().and_then(|s| s.iter().find(|e| e.index == idx)) {
                annotate_screen_reward(&d, &entry.reward)?;
            }
        }
        RunAction::ProceedRewards => {
            d.set_item("kind", "ProceedRewards")?;
        }
        RunAction::Unhandled => {
            d.set_item("kind", "Unhandled")?;
        }
        _ => {
            d.set_item("kind", "Other")?;
        }
    }
    Ok(d)
}

fn annotate_screen_reward<'py>(d: &Bound<'py, PyDict>, reward: &ScreenReward) -> PyResult<()> {
    match reward {
        ScreenReward::Gold(amount) => {
            d.set_item("reward_kind", "gold")?;
            d.set_item("amount", *amount)?;
        }
        ScreenReward::Potion(kind) => {
            d.set_item("reward_kind", "potion")?;
            d.set_item("potion", kind.python_name())?;
        }
        ScreenReward::Relic { relic, is_wax } => {
            d.set_item("reward_kind", "relic")?;
            d.set_item("relic", relic.to_python_name())?;
            d.set_item("is_wax", *is_wax)?;
        }
        ScreenReward::ChestRelic(relic) => {
            d.set_item("reward_kind", "chest_relic")?;
            d.set_item("relic", relic.to_python_name())?;
        }
        ScreenReward::SpecialCard(card) => {
            d.set_item("reward_kind", "special_card")?;
            d.set_item("card", card.card_id.to_python_name())?;
            d.set_item("upgraded", card.upgrade_level())?;
        }
        ScreenReward::Card(card_reward) => {
            d.set_item("reward_kind", "card")?;
            d.set_item("n_options", card_reward.options.len())?;
        }
        ScreenReward::CardRemoval(count) => {
            d.set_item("reward_kind", "card_removal")?;
            d.set_item("count", *count)?;
        }
    }
    Ok(())
}
