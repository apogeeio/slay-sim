use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use smallvec::SmallVec;
use sts2_content::cards::preview::{
    calculated_block, calculated_raw_and_kind, calculated_value, ValueKind,
};
use sts2_content::monsters::forecast::forecast_step_intents;
use sts2_core::card_afflictions::CardAfflictionKind;
use sts2_core::card_effects::{
    card_ethereal_inst, card_exhausts_inst, card_innate_inst, card_retain_inst, card_sly_in,
    card_unplayable_inst, osty_dealer_ref,
};
use sts2_core::cards::{Card, CardId, CardTag, CardType, PileKind, VarKey};
use sts2_core::combat_loop::preview_damage_to_player;
use sts2_core::enchantment_hooks::enchant_play_count_bonus;
use sts2_core::fool::played_this_turn;
use sts2_core::hooks::{
    effective_card_cost, modify_block, modify_damage_parts, BlockCtx, CreatureRef, DamageCtx,
    DamageMul, ValueProps,
};
use sts2_core::monster_ai::{MonsterAi, MonsterState, MoveRepeatType, StateId, WeightedBranch};
use sts2_core::monsters::Intent;
use sts2_core::orbs::{focus_bonus, focus_scaled, lightning_orb_bonus, Orb, DARK_ORB_BASE_EVOKE};
use sts2_core::potions::CharacterId;
use sts2_core::powers::PowerKind;
use sts2_core::relic_effects::{dispatch_modify_damage_additive, ModifyDamageCtx};
use sts2_core::relic_status::run_combat_relic_display;
use sts2_core::run_manager::RunAction;
use sts2_core::runstate::RunState;
use sts2_core::{
    blindfold, card_by_uid, card_printed_star_cost, creature_by_id, effective_star_cost_in_combat,
    lookup_card_removable, CombatState, CreatureUid, MonsterKind, Power, PowerUid, RelicKind,
    StepResult,
};

use crate::actions::run_action_to_combat_action;

#[derive(Clone, Debug)]
pub struct AfterstateSummary {
    pub action_idx: usize,
    pub is_stochastic: bool,
    pub rng_delta: u32,
    pub step_result: &'static str,
    pub is_over: bool,
    pub player_won: bool,
    pub player_hp: i32,
    pub player_block: i32,
    pub energy: i32,
    pub stars: i8,
    pub hand_len: usize,
    pub draw_len: usize,
    pub discard_len: usize,
    pub exhaust_len: usize,
    pub total_enemy_hp: i32,
    pub alive_enemies: u8,
    pub pending_choice: bool,
}

pub(crate) fn relic_trigger_armed(
    in_combat: bool,
    combat_rel: Option<&sts2_core::Relic>,
    rs: &RunState,
    rid: sts2_core::relics::RelicId,
) -> bool {
    use sts2_core::relics::RelicId;
    if matches!(rid, RelicId::VenerableTeaSet | RelicId::FakeVenerableTeaSet) {
        if in_combat {
            return combat_rel.is_some_and(|r| r.counter == 1);
        }
        return rs.relic_counters.get(&rid).copied().unwrap_or(0) == 1;
    }
    if !in_combat {
        return false;
    }
    let Some(r) = combat_rel else {
        return false;
    };
    match r.kind {
        RelicKind::DemonTongue
        | RelicKind::MiniRegent
        | RelicKind::Regalite
        | RelicKind::RuinedHelmet
        | RelicKind::Permafrost
        | RelicKind::LavaLamp
        | RelicKind::CentennialPuzzle
        | RelicKind::ConductorsBaton
        | RelicKind::MusicBox => r.counter == 0,
        _ => false,
    }
}

/// Mirror `RelicModel.IsUsedUp` across all 11 overriding relics in `sts2.dll`.
pub(crate) fn relic_is_used_up(rs: &RunState, rid: sts2_core::RelicId, raw_ctr: i32) -> bool {
    match rid {
        sts2_core::RelicId::BoneTea
        | sts2_core::RelicId::TeaOfDiscourtesy
        | sts2_core::RelicId::EmberTea => raw_ctr <= 0,
        sts2_core::RelicId::LizardTail
        | sts2_core::RelicId::MawBank
        | sts2_core::RelicId::SilkenTress => raw_ctr != 0,
        sts2_core::RelicId::SilverCrucible => {
            let used = raw_ctr & 0xff;
            let treasure = (raw_ctr >> 8) & 0xff;
            used >= 3 && treasure > 0
        }
        sts2_core::RelicId::BathRobes => {
            (raw_ctr & sts2_core::relic_effects::v0113_event::BATH_ROBES_USED_HERE) != 0
        }
        sts2_core::RelicId::ToyBox => {
            let relics = if rs.game_version == sts2_core::GameVersion::V0_107_1 {
                4
            } else {
                5
            };
            raw_ctr >= 3 * relics
        }
        sts2_core::RelicId::WongosMysteryTicket => raw_ctr < 0,
        sts2_core::RelicId::WingedBoots => {
            rs.winged_boots_off_path_used >= sts2_core::runstate::RunState::WINGED_BOOTS_MAX_USES
        }
        _ => false,
    }
}

/// Clone `CombatState` and register a synthetic preview card (`proto_shiv_dmg` or
/// `UpgradeInHand`) with a fresh non-colliding `CardUid` so hooks such as
/// `MiniatureCannon`, `MysticLighter`, `Vambrace`, and `effective_card_cost` read
/// the synthetic card's true metadata without aliasing an existing UID.
fn clone_with_synthetic_card(cs: &CombatState, mut card: Card) -> (CombatState, Card) {
    let mut cloned = cs.clone();
    let fresh_uid = sts2_core::CardUid(
        std::num::NonZeroU32::new((cloned.cards.len() as u32) + 1).expect("non-zero card uid"),
    );
    card.uid = fresh_uid;
    cloned.cards.push(card.clone());
    (cloned, card)
}

fn step_result_str(res: StepResult) -> &'static str {
    match res {
        StepResult::Advanced => "Advanced",
        StepResult::PendingChoice => "PendingChoice",
        StepResult::CombatWon => "CombatWon",
        StepResult::CombatLost => "CombatLost",
        StepResult::InvalidTarget => "InvalidTarget",
        StepResult::IllegalPlay => "IllegalPlay",
    }
}

fn orb_tuple(orb: &Orb) -> (&'static str, i32) {
    match *orb {
        Orb::Empty => ("EMPTY", 0),
        Orb::Lightning => ("LIGHTNING", 0),
        Orb::Frost => ("FROST", 0),
        Orb::Dark { stored } => ("DARK", stored),
        Orb::Plasma => ("PLASMA", 0),
        Orb::Glass { current_passive } => ("GLASS", current_passive),
    }
}

fn orb_detailed_tuple(orb: &Orb, focus: i32, lightning_bonus: i32) -> Option<(&'static str, i32, i32)> {
    match *orb {
        Orb::Empty => None,
        Orb::Lightning => Some((
            "LIGHTNING",
            focus_scaled(3, focus) + lightning_bonus,
            focus_scaled(8, focus) + lightning_bonus,
        )),
        Orb::Frost => Some(("FROST", focus_scaled(2, focus), focus_scaled(5, focus))),
        Orb::Dark { stored } => Some((
            "DARK",
            focus_scaled(6, focus),
            stored.saturating_add(DARK_ORB_BASE_EVOKE),
        )),
        Orb::Plasma => Some(("PLASMA", 1, 2)),
        Orb::Glass { current_passive } => {
            let p = focus_scaled(current_passive, focus);
            Some(("GLASS", p, p * 2))
        }
    }
}

fn pile_kind_str(p: PileKind) -> &'static str {
    match p {
        PileKind::Hand => "Hand",
        PileKind::Draw => "Draw",
        PileKind::Discard => "Discard",
        PileKind::Exhaust => "Exhaust",
        PileKind::Play => "Play",
    }
}

fn affliction_name(k: CardAfflictionKind) -> &'static str {
    match k {
        CardAfflictionKind::Bound => "BOUND",
        CardAfflictionKind::Devoured => "DEVOURED",
        CardAfflictionKind::Entangled => "ENTANGLED",
        CardAfflictionKind::Galvanized => "GALVANIZED",
        CardAfflictionKind::Hexed => "HEXED",
        CardAfflictionKind::Ringing => "RINGING",
        CardAfflictionKind::Smog => "SMOG",
        CardAfflictionKind::Weighted => "WEIGHTED",
        CardAfflictionKind::Tainted => "TAINTED",
    }
}

fn static_card_kw_mask(version: sts2_core::GameVersion, c: &Card) -> u32 {
    // Matches spire/schema.py enum:CardKeyword id - 3:
    // bit 0: Exhaust, 1: Ethereal, 2: Innate, 3: Unplayable, 4: Retain, 5: Sly, 6: Eternal
    let mut m = 0u32;
    if card_exhausts_inst(c) && c.combat_var(VarKey::IsDupe) == 0 {
        m |= 1 << 0;
    }
    if card_ethereal_inst(c) || c.combat_var(VarKey::EtherealThisCombat) != 0 {
        m |= 1 << 1;
    }
    if card_innate_inst(c) {
        m |= 1 << 2;
    }
    if card_unplayable_inst(c) {
        m |= 1 << 3;
    }
    if card_retain_inst(c) {
        m |= 1 << 4;
    }
    if card_sly_in(c.card_id, version) {
        m |= 1 << 5;
    }
    if c.keyword_override
        .is_some_and(|k| k.contains(sts2_core::cards::KeywordOverride::ETERNAL))
        || !lookup_card_removable().map_or(true, |f| f(c))
    {
        m |= 1 << 6;
    }
    m
}

fn card_kw_mask(cs: &CombatState, c: &Card) -> u32 {
    let mut m = static_card_kw_mask(cs.game_version, c);
    if c.affliction
        .is_some_and(|a| a.kind == CardAfflictionKind::Hexed)
        && cs.player_power_amount(PowerKind::Hex) > 0
    {
        m |= 1 << 1;
    }
    if cs.player.retain_this_turn.contains(&c.uid) {
        m |= 1 << 4;
    }
    if cs.player.sly_this_combat.contains(&c.uid) || cs.player.sly_this_turn.contains(&c.uid) {
        m |= 1 << 5;
    }
    m
}

fn card_base_damage_display(c: &Card) -> i32 {
    if c.card_id == CardId::Rampage {
        return c.base_damage.saturating_add(c.combat_var(VarKey::RampageDamage));
    }
    if c.card_id == CardId::MadScience {
        return c.base_damage.max(12);
    }
    if !c.upgraded {
        return c.base_damage;
    }
    let osty_up_delta = match c.card_id {
        CardId::Fetch => 3,
        CardId::Flatten => 4,
        CardId::HighFive | CardId::Rattle | CardId::RightHandHand => 2,
        CardId::SicEm => 1,
        _ => 0,
    };
    c.base_damage.saturating_add(osty_up_delta)
}

fn mad_science_tinker_type(c: &Card) -> i32 {
    let packed = c.combat_var(VarKey::Generic);
    if packed != 0 {
        ((packed >> 4) & 0xf) + 1
    } else {
        match c.card_type {
            CardType::Skill => 2,
            CardType::Power => 3,
            _ => 1,
        }
    }
}

fn card_blk_base(c: &Card) -> i32 {
    if c.card_id == CardId::SecondWind {
        if c.upgraded { 7 } else { 5 }
    } else if c.card_id == CardId::MadScience {
        8
    } else if c.base_block > 0 {
        c.base_block
    } else {
        c.enchantment(sts2_core::cards::EnchantmentId::Adroit)
            .max(0)
    }
}

fn card_block_props(c: &Card) -> ValueProps {
    if matches!(c.card_id, CardId::PillarOfCreation | CardId::Shroud) {
        ValueProps::UNPOWERED
    } else {
        ValueProps::MOVE
    }
}

fn card_enchant_disabled(c: &Card) -> bool {
    let Some((eid, _)) = c.enchantments.first() else {
        return false;
    };
    let bits = c.combat_var(VarKey::EnchantmentUsed);
    match eid {
        sts2_core::cards::EnchantmentId::Vigorous => bits & 0b0001 != 0,
        sts2_core::cards::EnchantmentId::Glam => bits & 0b0010 != 0,
        sts2_core::cards::EnchantmentId::Swift => bits & (0b0100 | 0b1_0000_0000) != 0,
        sts2_core::cards::EnchantmentId::Sown => bits & (0b1000 | 0b10_0000_0000) != 0,
        _ => false,
    }
}

fn card_enchant_only_damage(c: &Card, raw: i32, version: sts2_core::GameVersion) -> i32 {
    if c.enchantments.is_empty() {
        return raw.max(0);
    }
    let ench_add = sts2_core::enchantment_hooks::enchant_damage_additive_for(c, true, version);
    let x100 = sts2_core::enchantment_hooks::enchant_damage_multiplicative_x100(c, true);
    let ed = (i64::from(raw.saturating_add(ench_add)) * i64::from(x100)).div_euclid(100);
    (ed as i32).max(0)
}

fn card_enchant_only_block(c: &Card, raw: i32) -> i32 {
    if c.enchantments.is_empty() {
        return raw.max(0);
    }
    let add = sts2_core::enchantment_hooks::enchant_block_additive(c);
    raw.saturating_add(add).max(0)
}

pub(crate) fn deck_card_meta_dict<'py>(
    py: Python<'py>,
    version: sts2_core::GameVersion,
    c: &Card,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("card", c.card_id.to_python_name())?;
    d.set_item("upgraded", c.upgrade_level())?;
    let base_cost = i32::from(c.base_cost());
    let eff_cost = if base_cost < 0 {
        -1
    } else {
        c.local_cost().max(0)
    };
    d.set_item("base_cost", base_cost)?;
    d.set_item("effective_cost", eff_cost)?;
    if c.cost.was_just_upgraded() {
        d.set_item("cost_just_upgraded", true)?;
    }
    d.set_item("kw_mask", static_card_kw_mask(version, c))?;
    if let Some((eid, eamt)) = c.enchantments.first() {
        d.set_item("enchant_id", eid.python_name())?;
        d.set_item("enchant_amount", eamt)?;
        d.set_item("enchant_disabled", false)?;
    } else {
        d.set_item("enchant_id", py.None())?;
        d.set_item("enchant_amount", -1)?;
    }
    let replay =
        c.base_replay_count.max(0) + sts2_core::enchantment_hooks::enchant_play_count_bonus(c);
    d.set_item("replay_count", replay)?;
    let bd = card_base_damage_display(c);
    if bd > 0 {
        d.set_item("base_damage", bd)?;
    }
    let blk_base = card_blk_base(c);
    if blk_base > 0 {
        d.set_item("base_block", blk_base)?;
    }
    if !c.enchantments.is_empty() {
        if bd > 0 {
            d.set_item("enchanted_damage", card_enchant_only_damage(c, bd, version))?;
        }
        if c.base_block > 0 {
            d.set_item("enchanted_block", card_enchant_only_block(c, c.base_block))?;
        }
    }
    if c.card_id == CardId::Guilty {
        d.set_item("combats_left", (5 - c.combat_var(VarKey::Generic)).max(0))?;
    }
    if c.card_id == CardId::Dowsing {
        d.set_item("rooms_left", (4 - c.combat_var(VarKey::Generic)).max(1))?;
    }
    set_show_off_meta(&d, c)?;
    set_tinker_time_fields(&d, c)?;
    Ok(d)
}

fn set_show_off_meta<'py>(d: &Bound<'py, PyDict>, c: &Card) -> PyResult<()> {
    if c.card_id == CardId::ShowOffCard {
        let extra_aim = c.combat_var(VarKey::Generic);
        if extra_aim != 0 {
            d.set_item("show_off_extra_aim", extra_aim)?;
        }
    }
    Ok(())
}

fn set_tinker_time_fields<'py>(d: &Bound<'py, PyDict>, c: &Card) -> PyResult<()> {
    if c.card_id == CardId::MadScience {
        let packed = c.combat_var(VarKey::Generic);
        let t_type = mad_science_tinker_type(c);
        let t_rider = packed & 0xf;
        d.set_item("tinker_type", t_type)?;
        d.set_item("tinker_rider", t_rider)?;
    }
    Ok(())
}

fn live_card_pub_meta_dict<'py>(
    py: Python<'py>,
    version: sts2_core::GameVersion,
    c: &Card,
    is_auto_play: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("card", c.card_id.to_python_name())?;
    d.set_item("upgraded", c.upgrade_level())?;
    if let Some((eid, eamt)) = c.enchantments.first() {
        d.set_item("enchant_id", eid.python_name())?;
        d.set_item("enchant_amount", eamt)?;
    } else {
        d.set_item("enchant_id", py.None())?;
        d.set_item("enchant_amount", -1)?;
    }
    let base_cost = i32::from(c.base_cost());
    let eff_cost = if base_cost < 0 {
        -1
    } else {
        c.local_cost().max(0)
    };
    d.set_item("base_cost", base_cost)?;
    d.set_item("energy_cost", eff_cost)?;
    if c.cost.was_just_upgraded() {
        d.set_item("cost_just_upgraded", true)?;
    }
    d.set_item("base_damage", card_base_damage_display(c))?;
    d.set_item("base_block", card_blk_base(c))?;
    let replay = c.base_replay_count.max(0) + enchant_play_count_bonus(c);
    d.set_item("replay_count", replay)?;
    d.set_item("has_exhaust", (static_card_kw_mask(version, c) & 1) != 0)?;
    d.set_item("is_auto_play", is_auto_play)?;
    set_show_off_meta(&d, c)?;
    Ok(d)
}

fn power_display_amount(cs: &CombatState, p: &Power) -> i32 {
    match p.kind {
        PowerKind::Slow => p.counter.saturating_mul(10),
        PowerKind::Orbit => 4 - p.counter.rem_euclid(4),
        PowerKind::Feral => p
            .amount
            .saturating_sub(cs.combat_log.zero_cost_attacks_played_this_turn as i32)
            .max(0),
        PowerKind::Sloth => sts2_core::combat_loop::sloth_card_plays_started(cs) as i32,
        PowerKind::Impaled | PowerKind::Tender | PowerKind::Monologue => p.counter,
        PowerKind::Encore => p
            .amount
            .saturating_sub(cs.player.fool.as_ref().map_or(0, |f| f.encore_plays as i32))
            .max(0),
        PowerKind::PaleBlueDot => {
            (5 - cs.combat_log.card_plays_finished_this_turn as i32).max(0)
        }
        PowerKind::WitheringPresence | PowerKind::HardenedShell => (p.amount - p.counter).max(0),
        PowerKind::Automation => (10 - p.counter).clamp(0, 10),
        PowerKind::Panache => {
            if p.counter < 0 {
                5
            } else {
                p.counter
            }
        }
        _ => p.amount,
    }
}

fn power_applier_tag(cs: &CombatState, p: &Power) -> i32 {
    if cs
        .combat_log
        .explicit_no_applier_powers
        .iter()
        .any(|u| u.0 == p.id)
    {
        return -2;
    }
    let Some(auid) = p.applier else {
        return -1;
    };
    if cs.player.creature_uid == Some(auid) {
        return 0;
    }
    if cs.player.pet_uid == Some(auid) {
        return 1;
    }
    if let Some(slot) = cs.enemy_uids.iter().position(|&u| u == auid) {
        return 100 + slot as i32;
    }
    -1
}

fn poison_damage_next_turn(
    cs: &CombatState,
    target: CreatureRef,
    poison: i32,
    opp_accel: i32,
) -> i32 {
    if poison <= 0 {
        return 0;
    }
    let trigger_count = poison.min(1 + opp_accel.max(0)).max(1);
    let ctx = DamageCtx {
        dealer: CreatureRef::Nobody,
        target,
        props: ValueProps::UNBLOCKABLE.union(ValueProps::UNPOWERED),
    };
    (0..trigger_count)
        .map(|i| sts2_core::hooks::modify_damage(cs, poison - i, &ctx).max(0))
        .sum()
}

fn preview_damage_to_player_with_queen_vuln(
    cs: &CombatState,
    enemy_uid: CreatureUid,
    damage: i32,
) -> Option<i32> {
    if damage <= 0 || cs.player_power_amount(PowerKind::Vulnerable) > 0 {
        return None;
    }
    let dmg_ctx = DamageCtx {
        dealer: CreatureRef::Enemy(enemy_uid),
        target: CreatureRef::Player,
        props: ValueProps::MOVE,
    };
    let mut parts = modify_damage_parts(cs, &dmg_ctx);
    let vmul = if cs.player_power_amount(PowerKind::Debilitate) > 0 {
        DamageMul::new(2, 1)
    } else {
        DamageMul::new(3, 2)
    };
    parts.mul = parts.mul.compose(vmul);
    let (num, den) = parts.value_frac(damage);
    let after_mul = i32::try_from(num.div_euclid(den))
        .unwrap_or(if num > 0 { i32::MAX } else { i32::MIN });
    Some(after_mul.min(parts.cap).max(0))
}

fn append_thieving_hopper_debuff_intent<'py>(
    py: Python<'py>,
    list: &Bound<'py, PyList>,
    species: Option<MonsterKind>,
    move_id: &str,
) -> PyResult<()> {
    if species == Some(MonsterKind::ThievingHopper) && move_id == "THIEVERY_MOVE" {
        let d = PyDict::new(py);
        d.set_item("kind", "CARD_DEBUFF")?;
        list.append(d)?;
    }
    Ok(())
}

fn preview_damage_to_player_surr_flipped(
    cs: &CombatState,
    enemy_uid: CreatureUid,
    damage: i32,
) -> Option<i32> {
    if cs.player_power_amount(PowerKind::Surrounded) <= 0 {
        return None;
    }
    let seated = cs.player_power_uids();
    let surr_pid = cs
        .powers
        .iter()
        .find(|p| p.kind == PowerKind::Surrounded && seated.contains(&PowerUid(p.id)))
        .map(|p| p.id)?;
    let mut cloned = cs.clone();
    if let Some(p) = cloned.powers.get_mut_by_id(surr_pid) {
        p.counter = if p.counter == 0 { 1 } else { 0 };
    }
    Some(preview_damage_to_player(
        &cloned,
        CreatureRef::Enemy(enemy_uid),
        damage,
        ValueProps::MOVE,
        None,
    ))
}

fn intent_dict<'py>(
    py: Python<'py>,
    cs: &CombatState,
    enemy_uid: CreatureUid,
    intent: Intent,
    steam_eruption_amt: i32,
    ae_add_str: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let kind_name = match intent {
        Intent::Debuff {
            kind: PowerKind::ChainsOfBinding | PowerKind::Tangled | PowerKind::Smoggy,
            ..
        } => "CARD_DEBUFF",
        _ => intent.python_name(),
    };
    d.set_item("kind", kind_name)?;
    match intent {
        Intent::Attack { damage } | Intent::DeathBlow { damage } => {
            let effective = preview_damage_to_player(
                cs,
                CreatureRef::Enemy(enemy_uid),
                damage,
                ValueProps::MOVE,
                None,
            );
            d.set_item("raw_damage", damage)?;
            d.set_item("effective_damage", effective)?;
            if let Some(eff_flip) = preview_damage_to_player_surr_flipped(cs, enemy_uid, damage) {
                d.set_item("effective_damage_flipped", eff_flip)?;
            }
            d.set_item("hits", 1u8)?;
            if matches!(intent, Intent::DeathBlow { .. }) && damage <= 0 && steam_eruption_amt > 0 {
                let eff_steam = preview_damage_to_player(
                    cs,
                    CreatureRef::Enemy(enemy_uid),
                    steam_eruption_amt,
                    ValueProps::MOVE,
                    None,
                );
                d.set_item("effective_damage_steam", eff_steam)?;
            } else if ae_add_str > 0 {
                let eff_calc6 = preview_damage_to_player(
                    cs,
                    CreatureRef::Enemy(enemy_uid),
                    damage + ae_add_str,
                    ValueProps::MOVE,
                    None,
                );
                d.set_item("effective_damage_calc6", eff_calc6)?;
            }
        }
        Intent::MultiAttack { damage, hits } => {
            let effective = preview_damage_to_player(
                cs,
                CreatureRef::Enemy(enemy_uid),
                damage,
                ValueProps::MOVE,
                None,
            );
            d.set_item("raw_damage", damage)?;
            d.set_item("effective_damage", effective)?;
            if let Some(eff_flip) = preview_damage_to_player_surr_flipped(cs, enemy_uid, damage) {
                d.set_item("effective_damage_flipped", eff_flip)?;
            }
            d.set_item("hits", hits)?;
            if ae_add_str > 0 {
                let eff_calc6 = preview_damage_to_player(
                    cs,
                    CreatureRef::Enemy(enemy_uid),
                    damage + ae_add_str,
                    ValueProps::MOVE,
                    None,
                );
                d.set_item("effective_damage_calc6", eff_calc6)?;
            }
        }
        Intent::Defend { block } => {
            d.set_item("block", block)?;
        }
        Intent::Buff { kind, amount } | Intent::Debuff { kind, amount } => {
            d.set_item("power", kind.python_name())?;
            d.set_item("amount", amount)?;
        }
        _ => {}
    }
    Ok(d)
}

#[derive(Clone, Debug)]
struct ForecastCand {
    move_id: StateId,
    p: f64,
    via: bool,
    stayed: bool,
}

fn weighted_branch_effective_weight(b: &WeightedBranch, state_log: &[StateId]) -> f64 {
    match b.repeat_type {
        MoveRepeatType::UseOnlyOnce => {
            if state_log.contains(&b.state_id) {
                return 0.0;
            }
        }
        MoveRepeatType::CannotRepeat => {
            if state_log.last() == Some(&b.state_id) {
                return 0.0;
            }
        }
        MoveRepeatType::CanRepeatXTimes => {
            let consecutive = state_log
                .iter()
                .rev()
                .take_while(|&&s| s == b.state_id)
                .count();
            if consecutive >= usize::from(b.max_times) {
                return 0.0;
            }
        }
        MoveRepeatType::CanRepeatForever => {}
    }
    if b.cooldown > 0 {
        let window = state_log.len().min(usize::from(b.cooldown));
        let recent = &state_log[state_log.len() - window..];
        if recent.contains(&b.state_id) {
            return 0.0;
        }
    }
    b.weight
}

fn forecast_add_cand(
    into: &mut Vec<ForecastCand>,
    move_id: StateId,
    p: f64,
    via: bool,
    stayed: bool,
) {
    for c in into.iter_mut() {
        if c.move_id == move_id {
            c.p += p;
            c.via |= via;
            c.stayed |= stayed;
            return;
        }
    }
    into.push(ForecastCand {
        move_id,
        p,
        via,
        stayed,
    });
}

fn forecast_walk(
    ai: &MonsterAi,
    start: StateId,
    log: &[StateId],
    cs: &CombatState,
    p: f64,
    via: bool,
    stayed: bool,
    depth: u8,
    into: &mut Vec<ForecastCand>,
) -> bool {
    if depth > 32 || p <= 0.0 {
        return false;
    }
    let Some(st) = ai.states.get(start) else {
        return false;
    };
    match st {
        MonsterState::Move(_) => {
            forecast_add_cand(into, start, p, via, stayed);
            true
        }
        MonsterState::RandomBranch(rb) => {
            let weights: SmallVec<[f64; 8]> = rb
                .branches
                .iter()
                .map(|b| weighted_branch_effective_weight(b, log))
                .collect();
            let total: f64 = weights.iter().sum();
            if total <= 0.0 {
                let Some(first) = rb.branches.first() else {
                    return false;
                };
                return forecast_walk(ai, first.state_id, log, cs, p, true, stayed, depth + 1, into);
            }
            let mut ok = true;
            for (b, w) in rb.branches.iter().zip(weights.iter().copied()) {
                if w > 0.0 {
                    ok &= forecast_walk(
                        ai,
                        b.state_id,
                        log,
                        cs,
                        p * (w / total),
                        true,
                        stayed,
                        depth + 1,
                        into,
                    );
                }
            }
            ok
        }
        MonsterState::ConditionalBranch(cb) => {
            let mut target = None;
            for b in &cb.branches {
                if b.condition.resolve(cs, ai.owner_uid(), ai.counter()) {
                    target = Some(b.state_id);
                    break;
                }
            }
            let Some(next_id) = target.or_else(|| cb.branches.first().map(|b| b.state_id)) else {
                return false;
            };
            forecast_walk(ai, next_id, log, cs, p, true, stayed, depth + 1, into)
        }
    }
}

fn forecast_next(
    ai: &MonsterAi,
    from_move: StateId,
    log: &[StateId],
    cs: &CombatState,
    species: Option<MonsterKind>,
    performed: bool,
    performed_first: bool,
    forced_next: Option<StateId>,
    into: &mut Vec<ForecastCand>,
) -> bool {
    let Some(MonsterState::Move(mv)) = ai.states.get(from_move) else {
        return false;
    };
    let can_leave = !mv.must_perform_once || performed;
    if !can_leave || !performed_first {
        forecast_add_cand(into, from_move, 1.0, false, true);
        return true;
    }
    if species == Some(MonsterKind::GasBomb) && from_move == "EXPLODE" {
        return false;
    }
    if let Some(forced) = forced_next.filter(|id| ai.states.contains_key(id)) {
        return forecast_walk(ai, forced, log, cs, 1.0, false, false, 0, into);
    }
    let Some(follow_up) = mv.follow_up else {
        return false;
    };
    forecast_walk(ai, follow_up, log, cs, 1.0, false, false, 0, into)
}

fn build_enemy_forecast<'py>(
    py: Python<'py>,
    cs: &CombatState,
    enemy_uid: CreatureUid,
    species: Option<MonsterKind>,
    steam_eruption_amt: i32,
    ai: &MonsterAi,
    ts_respawn_corpse: bool,
    adaptable_respawns: i32,
    illusion_corpse: bool,
) -> PyResult<(i32, Option<StateId>, bool, Bound<'py, PyList>)> {
    let out = PyList::empty(py);
    let raw_s0 = ai.current_state_id();
    let effective_s0: StateId = if ts_respawn_corpse {
        "RESPAWN"
    } else {
        raw_s0
    };
    let is_adhoc = illusion_corpse
        || (!ts_respawn_corpse
            && ((species == Some(MonsterKind::BowlbugRock) && raw_s0 == "DIZZY")
                || (species == Some(MonsterKind::CeremonialBeast)
                    && matches!(raw_s0, "STUN" | "STUN_MOVE"))
                || (ai.current_forced()
                    && matches!(
                        raw_s0,
                        "STUNNED"
                            | "STUN_MOVE"
                            | "STUNNED_MOVE"
                            | "WAKE_UP_MOVE"
                            | "DIZZY"
                            | "DIZZY_MOVE"
                    ))));
    let shown_ord = if is_adhoc {
        -1
    } else {
        ai.states
            .iter()
            .position(|(&k, _)| k == effective_s0)
            .map_or(-1, |i| i as i32)
    };
    let shown_id_ret = if is_adhoc { None } else { Some(effective_s0) };

    let Some(MonsterState::Move(mv0)) = ai.states.get(effective_s0) else {
        let d = PyDict::new(py);
        d.set_item("ahead", 1)?;
        d.set_item("unknown", true)?;
        out.append(d)?;
        let d2 = PyDict::new(py);
        d2.set_item("ahead", 2)?;
        d2.set_item("unknown", true)?;
        out.append(d2)?;
        return Ok((shown_ord, shown_id_ret, is_adhoc, out));
    };
    if !illusion_corpse && mv0.intents.iter().any(|it| matches!(it, Intent::Unknown)) {
        for ahead in [1u8, 2u8] {
            let d = PyDict::new(py);
            d.set_item("ahead", ahead)?;
            d.set_item("unknown", true)?;
            out.append(d)?;
        }
        return Ok((shown_ord, shown_id_ret, is_adhoc, out));
    }

    let log0 = ai.wire_move_log();
    let perf0 = true;
    let first0 = ai.performed_first_move() || perf0;
    let forced0 = ai.forced_next_state();
    let ae_base_str = if cs.ascension >= 9 { 4 } else { 3 };
    let ae_total_add_str = if species == Some(MonsterKind::Aeonglass) {
        ae_base_str + ai.counter().max(0)
    } else {
        0
    };

    let mut fc1: Vec<ForecastCand> = Vec::new();
    let known1 = if illusion_corpse {
        // C# REVIVE_MOVE follows up to the displaced move stored at StateLog.Last() (raw_s0 in Rust).
        if matches!(ai.states.get(raw_s0), Some(MonsterState::Move(_))) {
            fc1.push(ForecastCand {
                move_id: raw_s0,
                p: 1.0,
                via: false,
                stayed: false,
            });
            true
        } else {
            false
        }
    } else if ts_respawn_corpse {
        // C# TestSubject RESPAWN_MOVE increments Respawns++ before evaluating REVIVE_BRANCH.
        let next_id: StateId = if adaptable_respawns + 1 < 2 {
            "MULTI_CLAW"
        } else {
            "PHASE3_LACERATE"
        };
        if matches!(ai.states.get(next_id), Some(MonsterState::Move(_))) {
            fc1.push(ForecastCand {
                move_id: next_id,
                p: 1.0,
                via: true,
                stayed: false,
            });
            true
        } else {
            false
        }
    } else {
        forecast_next(ai, raw_s0, &log0, cs, species, perf0, first0, forced0, &mut fc1)
    };
    if !known1 || fc1.is_empty() || fc1.len() > 6 {
        for ahead in [1u8, 2u8] {
            let d = PyDict::new(py);
            d.set_item("ahead", ahead)?;
            d.set_item("unknown", true)?;
            out.append(d)?;
        }
        return Ok((shown_ord, shown_id_ret, is_adhoc, out));
    }
    if !illusion_corpse
        && !ts_respawn_corpse
        && ((species == Some(MonsterKind::SlumberingBeetle) && raw_s0 == "SNORE_MOVE")
            || (species == Some(MonsterKind::Wriggler) && raw_s0 == "SPAWNED_MOVE"))
    {
        for c in &mut fc1 {
            c.via = true;
        }
    }

    let mut fc2: Vec<ForecastCand> = Vec::new();
    let mut known2 = true;
    for c1 in &fc1 {
        let mut l1: SmallVec<[StateId; 20]> = SmallVec::from_slice(&log0);
        if !c1.stayed {
            l1.push(c1.move_id);
        }
        let mut step: Vec<ForecastCand> = Vec::new();
        if !forecast_next(ai, c1.move_id, &l1, cs, species, true, true, None, &mut step) {
            known2 = false;
            break;
        }
        for c2 in step {
            forecast_add_cand(&mut fc2, c2.move_id, c1.p * c2.p, c1.via || c2.via, false);
        }
    }

    let emit_slot = |ahead: u8, slot: &[ForecastCand], known: bool| -> PyResult<()> {
        if !known || slot.is_empty() || slot.len() > 6 {
            let d = PyDict::new(py);
            d.set_item("ahead", ahead)?;
            d.set_item("unknown", true)?;
            out.append(d)?;
            return Ok(());
        }
        let n = slot.len();
        let cls: i32 = if n > 1 {
            2 // RANDOM
        } else if slot[0].via {
            1 // CONDITIONAL
        } else {
            0 // FIXED
        };
        let prior: Vec<&str> = vec![effective_s0];
        let probs: Vec<i32> = if n == 1 {
            vec![10000]
        } else {
            slot.iter()
                .map(|c| (c.p * 10000.0).round_ties_even() as i32)
                .collect()
        };
        let ae_add_str = if species == Some(MonsterKind::Aeonglass)
            && (raw_s0 == "INCREASING_INTENSITY_MOVE" || (raw_s0 == "EYE_LASERS_MOVE" && ahead == 2))
        {
            ae_total_add_str
        } else {
            0
        };
        for (cand_idx, cand) in slot.iter().enumerate() {
            let move_ord = ai
                .states
                .iter()
                .position(|(&k, _)| k == cand.move_id)
                .map_or(-1, |i| i as i32);
            let mv_intents = match ai.states.get(cand.move_id) {
                Some(MonsterState::Move(mv)) => &mv.intents[..],
                _ => &[],
            };
            let mut baked = if species == Some(MonsterKind::TestSubject) && !ts_respawn_corpse {
                if ahead == 1 {
                    forecast_step_intents(cs, enemy_uid, &prior, cand.move_id, mv_intents)
                } else {
                    let mut prior2 = vec![effective_s0];
                    if let Some(best1) = fc1.iter().max_by(|a, b| a.p.total_cmp(&b.p)) {
                        prior2.push(best1.move_id);
                    }
                    forecast_step_intents(cs, enemy_uid, &prior2, cand.move_id, mv_intents)
                }
            } else {
                forecast_step_intents(cs, enemy_uid, &[], cand.move_id, mv_intents)
            };
            if ts_respawn_corpse && cand.move_id == "MULTI_CLAW" && ahead == 2 {
                for it in &mut baked {
                    if let Intent::MultiAttack { hits, .. } = it {
                        *hits = hits.saturating_add(1);
                    }
                }
            }
            let intents_py = PyList::empty(py);
            for &it in &baked {
                let idict = intent_dict(
                    py,
                    cs,
                    enemy_uid,
                    it,
                    if species == Some(MonsterKind::WaterfallGiant) {
                        steam_eruption_amt
                    } else {
                        0
                    },
                    ae_add_str,
                )?;
                if species == Some(MonsterKind::TorchHeadAmalgam) {
                    if let Intent::Attack { damage } | Intent::MultiAttack { damage, .. } = it {
                        if let Some(qv) =
                            preview_damage_to_player_with_queen_vuln(cs, enemy_uid, damage)
                        {
                            idict.set_item("effective_damage_queen_vuln", qv)?;
                        }
                    }
                }
                intents_py.append(idict)?;
            }
            append_thieving_hopper_debuff_intent(py, &intents_py, species, cand.move_id)?;
            let d = PyDict::new(py);
            d.set_item("ahead", ahead)?;
            d.set_item("unknown", false)?;
            d.set_item("cand", cand_idx)?;
            d.set_item("n_cand", n)?;
            d.set_item("class", cls)?;
            d.set_item("prob", probs[cand_idx])?;
            d.set_item("move_ord", move_ord)?;
            d.set_item("move_id", cand.move_id)?;
            d.set_item("same_as_shown", !is_adhoc && cand.move_id == effective_s0)?;
            d.set_item("intents", intents_py)?;
            out.append(d)?;
        }
        Ok(())
    };

    emit_slot(1, &fc1, true)?;
    emit_slot(2, &fc2, known2)?;
    Ok((shown_ord, shown_id_ret, is_adhoc, out))
}

fn has_any_arrows_preview(cs: &CombatState) -> bool {
    sts2_core::fool::player_has_any_arrows(cs)
        || (cs.player.fool.is_none() && cs.player.character == Some(CharacterId::Fool))
}

fn any_hittable_enemy<F>(cs: &CombatState, mut pred: F) -> bool
where
    F: FnMut(CreatureUid, &sts2_core::Creature) -> bool,
{
    cs.enemy_uids.iter().any(|&uid| {
        creature_by_id(&cs.creatures, uid.0).is_some_and(|c| c.current_hp > 0 && pred(uid, c))
    })
}

fn enemy_has_power(cs: &CombatState, c: &sts2_core::Creature, kind: PowerKind) -> bool {
    c.powers
        .iter()
        .any(|puid| cs.powers.get_by_id(puid.0).is_some_and(|p| p.kind == kind && p.amount != 0))
}

fn card_glow_flags(cs: &CombatState, c: &Card) -> (bool, bool) {
    let glow_red = if c.tags.contains(CardTag::Shoot) {
        !has_any_arrows_preview(cs)
    } else if c.card_id.is_osty_attack() || c.card_id == CardId::Sacrifice {
        osty_dealer_ref(cs).is_none()
    } else {
        match c.card_id {
            CardId::Enthralled => true,
            CardId::Normality => cs.count_player_cards_played_this_turn(None) >= 3,
            _ => false,
        }
    };

    let glow_gold = match c.card_id {
        CardId::BowSmack
        | CardId::KiHop
        | CardId::Nail
        | CardId::Recall
        | CardId::Uproot
        | CardId::Wrest => any_hittable_enemy(cs, |uid, _| sts2_core::fool::creature_is_impaled(cs, uid)),
        CardId::EpicRetrieval => any_hittable_enemy(cs, |uid, _| {
            sts2_core::fool::impaled_hit_counter(cs, uid) == Some(1)
        }),
        CardId::ChoFirm => has_any_arrows_preview(cs),
        CardId::ChoLimbs => played_this_turn(cs, CardTag::Wah) || played_this_turn(cs, CardTag::Ki),
        CardId::KiRest => played_this_turn(cs, CardTag::Wah) || played_this_turn(cs, CardTag::Cho),
        CardId::WahBlast => played_this_turn(cs, CardTag::Cho) || played_this_turn(cs, CardTag::Ki),
        CardId::Coda => sts2_core::fool::melodies_this_turn(cs) > 0,
        CardId::BubbleBubble => any_hittable_enemy(cs, |_, e| enemy_has_power(cs, e, PowerKind::Poison)),
        CardId::Dismantle => any_hittable_enemy(cs, |_, e| enemy_has_power(cs, e, PowerKind::Vulnerable)),
        CardId::EvilEye | CardId::ForgottenRitual => cs.combat_log.cards_exhausted_this_turn > 0,
        CardId::PactsEnd => cs.player.exhaust.len() >= 3,
        CardId::Spite => cs.combat_log.hp_lost_this_turn > 0,
        CardId::DeathsDoor => cs.combat_log.doom_applied_by_player_this_turn,
        CardId::Fetch => !cs.combat_log.fetch_played_this_turn.contains(&c.uid),
        CardId::Flatten => cs.combat_log.osty_attacks_this_turn > 0,
        CardId::Ftl => {
            let play_max = if c.upgraded { 4 } else { 3 };
            cs.count_player_cards_played_this_turn(None) < play_max
        }
        CardId::GoForTheEyes => any_hittable_enemy(cs, |_, e| {
            e.intent.is_some_and(|it| {
                matches!(
                    it,
                    Intent::Attack { .. } | Intent::MultiAttack { .. } | Intent::DeathBlow { .. }
                )
            })
        }),
        CardId::GrandFinale => cs.player.draw.is_empty(),
        CardId::HeavenlyDrill => {
            sts2_core::relic_effects::dispatch_modify_x_value(cs, cs.player.energy) >= 4
        }
        CardId::Clash => cs
            .player
            .hand
            .iter()
            .all(|&uid| card_by_uid(&cs.cards, uid).is_some_and(|hc| hc.card_type == CardType::Attack)),
        CardId::Impatience => !cs
            .player
            .hand
            .iter()
            .any(|&uid| card_by_uid(&cs.cards, uid).is_some_and(|hc| hc.card_type == CardType::Attack)),
        CardId::Restlessness => cs.player.hand.len() == 1,
        _ => false,
    };

    (glow_gold, glow_red)
}

fn absent_creature(cs: &CombatState) -> CreatureRef {
    let free = cs
        .creatures
        .iter()
        .map(|c| c.id.get())
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    CreatureRef::Enemy(CreatureUid(std::num::NonZeroU32::new(free).unwrap_or(std::num::NonZeroU32::MIN)))
}

fn preview_card_damage(
    cs: &CombatState,
    c: &Card,
    dealer: CreatureRef,
    target: CreatureRef,
    base: i32,
) -> i32 {
    preview_card_damage_inner(cs, c, dealer, target, base, true)
}

fn preview_card_damage_inner(
    cs: &CombatState,
    c: &Card,
    dealer: CreatureRef,
    target: CreatureRef,
    base: i32,
    apply_lethality: bool,
) -> i32 {
    if matches!(c.card_type, CardType::Status | CardType::Curse) {
        return base.max(0);
    }
    if dealer == CreatureRef::Nobody {
        return base.max(0);
    }
    let props = if c.card_id == CardId::CaptureSpirit {
        ValueProps::MOVE
            .union(ValueProps::UNBLOCKABLE)
            .union(ValueProps::UNPOWERED)
    } else if c.tags.contains(CardTag::Shoot) {
        ValueProps::MOVE.union(ValueProps::FROM_ARROW)
    } else {
        ValueProps::MOVE
    };
    let (ctx_target, target_uid_for_relic) = match target {
        CreatureRef::Enemy(uid) => (CreatureRef::Enemy(uid), uid),
        _ => {
            let abs = absent_creature(cs);
            let fallback_uid = cs
                .enemy_uids
                .first()
                .copied()
                .or(cs.player.creature_uid)
                .unwrap_or(CreatureUid(std::num::NonZeroU32::MIN));
            (abs, fallback_uid)
        }
    };
    let cs_adj_storage: Option<CombatState>;
    let eval_cs = if !cs.player.play.contains(&c.uid)
        && (cs.combat_log.pen_nib_attack_to_double.is_some() || !cs.player.play.is_empty())
    {
        let mut cloned = cs.clone();
        cloned.player.play.clear();
        cloned.combat_log.pen_nib_attack_to_double = None;
        cs_adj_storage = Some(cloned);
        cs_adj_storage.as_ref().unwrap()
    } else if cs.player.play.contains(&c.uid)
        && cs.player_power_amount(PowerKind::Lethality) > 0
        && cs.player.cards_played_this_turn[CardType::Attack.index()] == 0
    {
        let mut cloned = cs.clone();
        cloned.player.cards_played_this_turn[CardType::Attack.index()] = 1;
        cs_adj_storage = Some(cloned);
        cs_adj_storage.as_ref().unwrap()
    } else {
        cs_adj_storage = None;
        let _ = &cs_adj_storage;
        cs
    };
    let relic_additive = dispatch_modify_damage_additive(
        eval_cs,
        &ModifyDamageCtx {
            dealer: dealer.to_creature_uid(eval_cs),
            target: target_uid_for_relic,
            base_damage: base,
            props,
            card: Some(c.card_id),
            card_uid: Some(c.uid),
        },
    );
    let mut parts = modify_damage_parts(
        eval_cs,
        &DamageCtx {
            dealer,
            target: ctx_target,
            props,
        },
    );
    parts.additive = parts.additive.saturating_add(relic_additive);

    let powered = props.is_powered();
    if dealer == CreatureRef::Player && powered && c.tags.contains(CardTag::Shiv) {
        let active_is_shiv = eval_cs.player.play.last().is_some_and(|&uid| {
            card_by_uid(&eval_cs.cards, uid).is_some_and(|pc| pc.tags.contains(CardTag::Shiv))
        });
        if !active_is_shiv {
            let acc = eval_cs.player_power_amount(PowerKind::Accuracy);
            if acc != 0 {
                parts.additive = parts.additive.saturating_add(acc);
            }
            if eval_cs.player.shivs_played_this_turn == 0 {
                let pb = eval_cs.player_power_amount(PowerKind::PhantomBlades);
                if pb != 0 {
                    parts.additive = parts.additive.saturating_add(pb);
                }
            }
        }
    }
    if !c.enchantments.is_empty() && eval_cs.player.play.last() != Some(&c.uid) {
        let ench_add =
            sts2_core::enchantment_hooks::enchant_damage_additive_for(c, powered, cs.game_version);
        parts.additive = parts.additive.saturating_add(ench_add);
        parts.enchant_additive = parts.enchant_additive.saturating_add(ench_add);
        let x100 = sts2_core::enchantment_hooks::enchant_damage_multiplicative_x100(c, powered);
        if x100 != 100 {
            let em = DamageMul::new(i64::from(x100), 100);
            parts.mul = parts.mul.compose(em);
            parts.enchant_mul = parts.enchant_mul.compose(em);
        }
    }
    if c.card_id == CardId::WahHammer && powered {
        if let CreatureRef::Enemy(euid) = target {
            if sts2_core::fool::creature_is_impaled(cs, euid) {
                parts.mul = parts.mul.compose(DamageMul::DOUBLE);
            }
        }
    }
    if powered
        && eval_cs.player.play.is_empty()
        && (dealer == CreatureRef::Player
            || cs
                .player
                .pet_uid
                .is_some_and(|p| dealer == CreatureRef::Enemy(p)))
        && eval_cs.player_power_amount(PowerKind::DoubleDamage) > 0
    {
        parts.mul = parts.mul.compose(DamageMul::DOUBLE);
    }
    if c.card_id == CardId::HeavyShot
        && powered
        && props.contains(ValueProps::FROM_ARROW)
        && !sts2_core::fool::aim_blocked_for_source(eval_cs)
        && sts2_core::card_effects::originating_card_id(eval_cs) != Some(CardId::HeavyShot)
    {
        let aim = eval_cs.player_power_amount(PowerKind::Aim);
        if aim > 0 {
            let mult = if eval_cs.game_version >= sts2_core::GameVersion::V0_114_0 {
                if c.upgraded { 4 } else { 3 }
            } else {
                2
            };
            parts.additive = parts.additive.saturating_add(aim.saturating_mul(mult - 1));
        }
    }
    if c.card_id == CardId::Hang
        && powered
        && sts2_core::card_effects::originating_card_id(eval_cs) != Some(CardId::Hang)
    {
        if let CreatureRef::Enemy(euid) = target {
            let hang_amt: i32 = creature_by_id(&eval_cs.creatures, euid.0)
                .map(|cr| {
                    cr.powers
                        .iter()
                        .filter_map(|puid| eval_cs.powers.get_by_id(puid.0))
                        .filter(|p| p.kind == PowerKind::Hang)
                        .map(|p| p.amount)
                        .sum()
                })
                .unwrap_or(0);
            if hang_amt > 0 {
                parts.mul = parts.mul.compose(DamageMul::new(i64::from(hang_amt), 1));
            }
        }
    }
    if apply_lethality
        && powered
        && c.card_type == CardType::Attack
        && !cs
            .player
            .play
            .iter()
            .any(|&u| card_by_uid(&cs.cards, u).is_some_and(|pc| pc.card_type == CardType::Attack))
        && cs.player.cards_played_this_turn[CardType::Attack.index()] == 0
        && (dealer == CreatureRef::Player
            || cs
                .player
                .pet_uid
                .is_some_and(|p| dealer == CreatureRef::Enemy(p)))
    {
        let leth = cs.player_power_amount(PowerKind::Lethality);
        if leth > 0 {
            parts.mul = parts.mul.compose(DamageMul::new(100 + i64::from(leth), 100));
        }
    }
    if powered
        && c.tags.contains(CardTag::Minion)
        && cs
            .relics
            .iter()
            .any(|r| !r.is_melted && r.kind == RelicKind::VitruvianMinion)
    {
        parts.mul = parts.mul.compose(DamageMul::DOUBLE);
    }

    let (num, den) = if c.card_id == CardId::Thrash {
        let rem_num = i64::from(c.combat_var(VarKey::ThrashFoldRemNum));
        let rem_den_raw = c.combat_var(VarKey::ThrashFoldRemDen);
        let rem_den = if rem_den_raw <= 0 {
            1i64
        } else {
            i64::from(rem_den_raw)
        };
        let base_num = i64::from(base)
            .saturating_mul(rem_den)
            .saturating_add(rem_num);
        parts.value_frac_rational(base_num, rem_den)
    } else {
        parts.value_frac(base)
    };
    let q = num.div_euclid(den);
    let after_mul = i32::try_from(q).unwrap_or(if q > 0 { i32::MAX } else { i32::MIN });
    after_mul.min(parts.cap).max(0)
}

fn calc_value_is_damage(cs: &CombatState, c: &Card) -> bool {
    matches!(c.card_id, CardId::WahSymphony | CardId::Anguish | CardId::TheTower)
        || matches!(
            calculated_raw_and_kind(cs, c, None),
            Some((_, ValueKind::Damage | ValueKind::OstyDamage))
        )
}

fn calc_value_with_extras(
    cs: &CombatState,
    c: &Card,
    target: Option<CreatureUid>,
    apply_lethality: bool,
) -> Option<i32> {
    calc_value_with_extras_ext(cs, c, target, apply_lethality, true)
}

fn calc_value_with_extras_ext(
    cs: &CombatState,
    c: &Card,
    target: Option<CreatureUid>,
    apply_lethality: bool,
    global_hooks: bool,
) -> Option<i32> {
    if c.card_id == CardId::WahSymphony {
        let cho_or_ki = cs.game_version >= sts2_core::GameVersion::V0_114_0;
        let p = &cs.player;
        let notes = p
            .hand
            .iter()
            .chain(p.draw.iter())
            .chain(p.discard.iter())
            .chain(p.exhaust.iter())
            .chain(p.play.iter())
            .filter(|u| {
                card_by_uid(&cs.cards, **u).is_some_and(|card| {
                    if cho_or_ki {
                        card.tags.contains(CardTag::Cho) || card.tags.contains(CardTag::Ki)
                    } else {
                        card.tags.has_melody()
                    }
                })
            })
            .count();
        let n = i32::try_from(notes).unwrap_or(i32::MAX);
        let per: i32 = if c.upgraded { 6 } else { 4 };
        let raw = 6i32.saturating_add(per.saturating_mul(n));
        if !global_hooks {
            return Some(card_enchant_only_damage(c, raw, cs.game_version));
        }
        let tref = target.map_or(CreatureRef::Nobody, CreatureRef::Enemy);
        return Some(preview_card_damage_inner(
            cs,
            c,
            CreatureRef::Player,
            tref,
            raw,
            apply_lethality,
        ));
    }
    if matches!(c.card_id, CardId::MelodicShot | CardId::RhythmStrike) {
        return Some(1i32.saturating_add(sts2_core::fool::melodies_this_turn(cs)));
    }
    if c.card_id == CardId::SteadyCadence {
        return Some(sts2_core::fool::melodies_this_turn(cs));
    }
    if c.card_id == CardId::HarmonicShield {
        let v114 = cs.game_version >= sts2_core::GameVersion::V0_114_0;
        let base: i32 = if v114 {
            if c.upgraded { 6 } else { 4 }
        } else {
            0
        };
        let extra: i32 = if v114 {
            if c.upgraded { 6 } else { 4 }
        } else if c.upgraded {
            7
        } else {
            5
        };
        return Some(base.saturating_add(extra.saturating_mul(sts2_core::fool::melodies_this_turn(cs))));
    }
    if c.card_id == CardId::FiendFire {
        let in_hand = cs.player.hand.contains(&c.uid);
        let hits = if in_hand {
            cs.player.hand.len().saturating_sub(1)
        } else {
            cs.player.hand.len()
        };
        return Some(i32::try_from(hits).unwrap_or(i32::MAX));
    }
    if c.card_id == CardId::Anguish {
        let per: i32 = if c.upgraded { 7 } else { 6 };
        let sad = cs
            .cards
            .iter()
            .filter(|x| {
                x.card_id == CardId::Sadness && x.combat_var(VarKey::GeneratedInCombat) != 0
            })
            .count();
        let n = i32::try_from(sad).unwrap_or(i32::MAX);
        let raw = per.saturating_add(per.saturating_mul(n));
        if !global_hooks {
            return Some(card_enchant_only_damage(c, raw, cs.game_version));
        }
        let tref = target.map_or(CreatureRef::Nobody, CreatureRef::Enemy);
        return Some(preview_card_damage_inner(
            cs,
            c,
            CreatureRef::Player,
            tref,
            raw,
            apply_lethality,
        ));
    }
    if c.card_id == CardId::TheTower {
        let v114 = cs.game_version >= sts2_core::GameVersion::V0_114_0;
        let per: i32 = if v114 {
            if c.upgraded { 2 } else { 1 }
        } else if c.upgraded {
            3
        } else {
            2
        };
        let raw = per.saturating_mul(i32::from(cs.total_floor));
        if !global_hooks {
            return Some(card_enchant_only_damage(c, raw, cs.game_version));
        }
        let tref = target.map_or(CreatureRef::Nobody, CreatureRef::Enemy);
        return Some(preview_card_damage_inner(
            cs,
            c,
            CreatureRef::Player,
            tref,
            raw,
            apply_lethality,
        ));
    }
    let (raw, kind) = calculated_raw_and_kind(cs, c, target)?;
    if c.card_id == CardId::HelixDrill && cs.pending_enemy_exec_resume.is_some() {
        return Some(0);
    }
    Some(if global_hooks {
        let tref = target.map_or(CreatureRef::Nobody, CreatureRef::Enemy);
        match kind {
            ValueKind::Damage => {
                preview_card_damage_inner(cs, c, CreatureRef::Player, tref, raw, apply_lethality)
            }
            ValueKind::OstyDamage => match cs.player.pet_uid.map(CreatureRef::Enemy) {
                Some(dealer) => {
                    preview_card_damage_inner(cs, c, dealer, tref, raw, apply_lethality)
                }
                None => card_enchant_only_damage(c, raw, cs.game_version),
            },
            ValueKind::Block => calculated_value(cs, c, target).unwrap_or(raw),
            ValueKind::Hits | ValueKind::Count => raw,
        }
    } else {
        match kind {
            ValueKind::Damage | ValueKind::OstyDamage => {
                card_enchant_only_damage(c, raw, cs.game_version)
            }
            ValueKind::Block => card_enchant_only_block(c, raw),
            ValueKind::Hits | ValueKind::Count => raw,
        }
    })
}

fn hand_or_pile_meta<'py>(
    py: Python<'py>,
    cs: &CombatState,
    c: &Card,
    is_hand: bool,
) -> PyResult<Bound<'py, PyDict>> {
    hand_or_pile_meta_ext(py, cs, c, is_hand, is_hand)
}

fn preview_damage_total_and_hp_lost(
    cs: &CombatState,
    euid: CreatureUid,
    mod_d: i32,
    props: ValueProps,
) -> (i32, i32) {
    let mod_d = mod_d.max(0);
    let Some(enemy) = creature_by_id(&cs.creatures, euid.0) else {
        return (mod_d, mod_d);
    };
    let blocked = mod_d.min(enemy.block.max(0)).max(0);
    let unblocked = (mod_d - blocked).max(0);
    let mut hp_lost = if unblocked > 0 {
        let hp_ctx = sts2_core::hooks::HpLostCtx {
            dealer: CreatureRef::Player,
            target: CreatureRef::Enemy(euid),
            props,
        };
        sts2_core::hooks::modify_hp_lost(cs, unblocked, &hp_ctx).max(0)
    } else {
        0
    };
    if (1..5).contains(&hp_lost)
        && props.is_powered()
        && cs
            .relics
            .iter()
            .any(|r| !r.is_melted && r.kind == RelicKind::TheBoot)
    {
        hp_lost = 5;
    }
    let has_buffer = enemy.powers.iter().any(|&puid| {
        cs.powers
            .get_by_id(puid.0)
            .is_some_and(|p| p.kind == PowerKind::Buffer && p.amount > 0)
    });
    if hp_lost > 0 && has_buffer {
        hp_lost = 0;
    }
    let tot = blocked.saturating_add(hp_lost).max(0);
    (tot, hp_lost.max(0))
}

fn preview_potion_hit_damage(cs: &CombatState, euid: CreatureUid, base_dmg: i32) -> (i32, i32) {
    let mod_d = sts2_core::damage::compute_modified_damage(
        cs,
        CreatureRef::Player,
        euid,
        base_dmg,
        ValueProps::UNPOWERED,
        None,
    );
    preview_damage_total_and_hp_lost(cs, euid, mod_d, ValueProps::UNPOWERED)
}

fn preview_pot_power_given(cs: &CombatState, euid: CreatureUid, pk: PowerKind, base_amt: i32) -> i32 {
    let ctx1 = sts2_core::hooks::PowerAmountCtx::new(
        Some(CreatureRef::Player),
        CreatureRef::Enemy(euid),
        pk,
        base_amt,
    );
    let a1 = sts2_core::relic_effects::dispatch_modify_power_amount_given(cs, &ctx1);
    let ctx2 = sts2_core::hooks::PowerAmountCtx { amount: a1, ..ctx1 };
    sts2_core::hooks::dispatch_modify_power_amount_given(cs, &ctx2).max(0)
}

fn build_pot_eval_ctx<'py>(
    py: Python<'py>,
    cs: &CombatState,
    alive_enemies: &[(usize, CreatureUid)],
    cs_no_once_dmg: Option<&CombatState>,
    parry_amt: i32,
) -> PyResult<Bound<'py, PyDict>> {
    use sts2_core::potions::PotionKind;
    let pec = PyDict::new(py);

    let mut upg_cnt: i32 = 0;
    for &uid in &cs.player.hand {
        if card_by_uid(&cs.cards, uid).is_some_and(|c| c.is_upgradable()) {
            upg_cnt += 1;
        }
    }
    pec.set_item("hand_upgradable", upg_cnt)?;

    // Unpowered block previews for BlockPotion (12), ShipInABottle (10), Fortifier (2 * player.block)
    let ub_dict = PyDict::new(py);
    let unpow_ctx = BlockCtx {
        target: CreatureRef::Player,
        props: ValueProps::MOVE.union(ValueProps::UNPOWERED),
        card_source: None,
    };
    let fort_raw = cs.player.block.max(0).saturating_mul(2);
    for b in [12i32, 10i32, fort_raw] {
        ub_dict.set_item(b, modify_block(cs, b, &unpow_ctx).max(0))?;
    }
    pec.set_item("unpowered_block", ub_dict)?;

    let mut has_fire = false;
    let mut has_rock = false;
    let mut has_exp = false;
    let mut has_foul = false;
    let mut has_vuln_pot = false;
    let mut has_weak_pot = false;
    let mut has_bind_pot = false;
    let mut has_pois_pot = false;
    let mut has_dup = false;
    let mut has_liq_mem = false;
    let mut has_droplet = false;
    let mut has_touch = false;
    let mut has_str = false;
    let mut has_flex = false;
    let mut has_fysh = false;
    let mut has_prec = false;
    let mut has_dex = false;
    let mut has_speed = false;
    let mut has_energy_pot = false;
    for &pk in &cs.player.potions {
        match pk {
            PotionKind::FirePotion => has_fire = true,
            PotionKind::PotionShapedRock => has_rock = true,
            PotionKind::ExplosiveAmpoule => has_exp = true,
            PotionKind::FoulPotion => has_foul = true,
            PotionKind::VulnerablePotion => has_vuln_pot = true,
            PotionKind::WeakPotion => has_weak_pot = true,
            PotionKind::PotionOfBinding => has_bind_pot = true,
            PotionKind::PoisonPotion => has_pois_pot = true,
            PotionKind::Duplicator => has_dup = true,
            PotionKind::LiquidMemories => has_liq_mem = true,
            PotionKind::DropletOfPrecognition => has_droplet = true,
            PotionKind::TouchOfInsanity => has_touch = true,
            PotionKind::StrengthPotion => has_str = true,
            PotionKind::FlexPotion => has_flex = true,
            PotionKind::FyshOil => has_fysh = true,
            PotionKind::PrecisionPotion => has_prec = true,
            PotionKind::DexterityPotion => has_dex = true,
            PotionKind::SpeedPotion => has_speed = true,
            PotionKind::EnergyPotion | PotionKind::CureAll | PotionKind::RadiantTincture => {
                has_energy_pot = true
            }
            _ => {}
        }
    }

    let dh_dict = PyDict::new(py);
    for (need, base) in [
        (has_fire, 20i32),
        (has_rock, 15i32),
        (has_exp, 10i32),
        (has_foul, 12i32),
    ] {
        if need {
            let sd = PyDict::new(py);
            for &(slot, euid) in alive_enemies {
                sd.set_item(slot, preview_potion_hit_damage(cs, euid, base))?;
            }
            dh_dict.set_item(base, sd)?;
        }
    }
    pec.set_item("direct_hits", dh_dict)?;

    let pg_dict = PyDict::new(py);
    for (need, key, pkind, amt) in [
        (has_vuln_pot, "vuln3", PowerKind::Vulnerable, 3i32),
        (has_weak_pot, "weak3", PowerKind::Weak, 3i32),
        (has_bind_pot, "weak1", PowerKind::Weak, 1i32),
        (has_bind_pot, "vuln1", PowerKind::Vulnerable, 1i32),
        (has_pois_pot, "poison6", PowerKind::Poison, 6i32),
    ] {
        if need {
            let sd = PyDict::new(py);
            for &(slot, euid) in alive_enemies {
                sd.set_item(slot, preview_pot_power_given(cs, euid, pkind, amt))?;
            }
            pg_dict.set_item(key, sd)?;
        }
    }
    pec.set_item("power_given", pg_dict)?;

    let rt_str = if cs
        .relics
        .iter()
        .any(|r| !r.is_melted && r.kind == RelicKind::ReptileTrinket)
    {
        3
    } else {
        0
    };
    let bb_dex = if cs.player.potions.len() == 1
        && cs
            .relics
            .iter()
            .any(|r| !r.is_melted && r.kind == RelicKind::BeltBuckle)
    {
        2
    } else {
        0
    };
    let need_hand_calc = has_dup
        || has_liq_mem
        || has_droplet
        || has_touch
        || has_str
        || has_flex
        || has_fysh
        || has_prec
        || has_dex
        || has_speed
        || has_energy_pot
        || bb_dex > 0;

    if need_hand_calc {
        let mut dex_deltas: SmallVec<[i32; 6]> = SmallVec::new();
        for dx in [
            0,
            bb_dex,
            if has_dex { bb_dex + 2 } else { 0 },
            if has_speed { bb_dex + 5 } else { 0 },
            if has_fysh { bb_dex + 1 } else { 0 },
        ] {
            if !dex_deltas.contains(&dx) {
                dex_deltas.push(dx);
            }
        }

        let mut dmg_variants: SmallVec<[(i32, i32, bool); 8]> = SmallVec::new();
        let mut push_dv = |sd: i32, ad: i32, skip_o: bool| {
            let v = (sd, ad, skip_o);
            if !dmg_variants.contains(&v) {
                dmg_variants.push(v);
            }
        };
        push_dv(0, 0, false);
        if has_dup {
            push_dv(rt_str, 0, true);
        }
        if has_liq_mem || has_droplet || has_touch || has_energy_pot {
            push_dv(rt_str, 0, false);
        }
        if has_str {
            push_dv(rt_str + 2, 0, false);
        }
        if has_flex {
            push_dv(rt_str + 5, 0, false);
        }
        if has_fysh {
            push_dv(rt_str + 1, 0, false);
        }
        if has_prec {
            push_dv(rt_str, 21, false);
        }

        let encode_pile = |uids: &[sts2_core::CardUid], is_hand_pile: bool| -> PyResult<Bound<'py, PyList>> {
            let out = PyList::empty(py);
            let osty_dealer = osty_dealer_ref(cs);
            let v114 = cs.game_version >= sts2_core::GameVersion::V0_114_0;
            for &uid in uids {
                let Some(c) = card_by_uid(&cs.cards, uid) else {
                    continue;
                };
                let cd = PyDict::new(py);
                cd.set_item("card", c.card_id.to_python_name())?;
                cd.set_item("upgraded", c.upgrade_level())?;
                cd.set_item("eff_cost", effective_card_cost(cs, c.uid))?;
                cd.set_item("local_cost", c.cost.local())?;
                let star_c = if card_printed_star_cost(c.card_id, cs.game_version) > 0 {
                    effective_star_cost_in_combat(cs, c).max(0)
                } else {
                    0
                };
                cd.set_item("star_cost", star_c)?;
                let replay = c.base_replay_count.max(0) + enchant_play_count_bonus(c);
                cd.set_item("replay", replay)?;

                // Block with dex deltas
                let raw_blk_opt: Option<i32> = if !c.gains_block_for(cs.game_version)
                    || matches!(c.card_type, CardType::Status | CardType::Curse)
                    || sts2_core::card_effects::card_is_any_ally(c.card_id)
                {
                    None
                } else if c.card_id == CardId::SovereignBlade {
                    Some(parry_amt.max(0))
                } else if c.card_id == CardId::HarmonicShield {
                    let b: i32 = if v114 {
                        if c.upgraded { 6 } else { 4 }
                    } else {
                        0
                    };
                    let ex: i32 = if v114 {
                        if c.upgraded { 6 } else { 4 }
                    } else if c.upgraded {
                        7
                    } else {
                        5
                    };
                    Some(b.saturating_add(ex.saturating_mul(sts2_core::fool::melodies_this_turn(cs))))
                } else if let Some((rb, ValueKind::Block)) = calculated_raw_and_kind(cs, c, None) {
                    Some(rb)
                } else if c.card_id == CardId::MadScience && mad_science_tinker_type(c) == 2 {
                    Some(8)
                } else if c.card_id == CardId::SecondWind {
                    Some(if c.upgraded { 7 } else { 5 })
                } else if c.base_block > 0 {
                    Some(c.base_block)
                } else {
                    None
                };
                let b_dict = PyDict::new(py);
                if let Some(rb) = raw_blk_opt {
                    let bctx = BlockCtx {
                        target: CreatureRef::Player,
                        props: ValueProps::MOVE,
                        card_source: Some(c.uid),
                    };
                    for &dx in &dex_deltas {
                        b_dict.set_item(dx, modify_block(cs, rb.saturating_add(dx), &bctx).max(0))?;
                    }
                }
                cd.set_item("blk_by_dex", b_dict)?;

                // Damage per (str_d, aim_d, skip_once) and alive enemy slot
                let eff_tt = sts2_core::cards::effective_target_type(cs, c);
                let aims_foe = matches!(
                    eff_tt,
                    sts2_core::cards::TargetType::Enemy
                        | sts2_core::cards::TargetType::AllEnemies
                        | sts2_core::cards::TargetType::Random
                ) && !matches!(c.card_type, CardType::Status | CardType::Curse);
                let is_arrow = c.tags.contains(CardTag::Shoot);
                let props_dmg = if is_arrow {
                    ValueProps::MOVE.union(ValueProps::FROM_ARROW)
                } else {
                    ValueProps::MOVE
                };
                let aim_mult = if c.card_id == CardId::HeavyShot {
                    if c.upgraded { 4 } else { 3 }
                } else {
                    1
                };
                let dmg_dict = PyDict::new(py);
                if aims_foe {
                    for &(sd, ad, skip_once) in &dmg_variants {
                        if !is_hand_pile && skip_once {
                            continue;
                        }
                        let eval_cs = if skip_once {
                            cs_no_once_dmg.unwrap_or(cs)
                        } else {
                            cs
                        };
                        let slot_d = PyDict::new(py);
                        for &(slot, euid) in alive_enemies {
                            let (raw_b_opt, is_osty_d) = if let Some((rv, vk)) =
                                calculated_raw_and_kind(cs, c, Some(euid))
                            {
                                match vk {
                                    ValueKind::Damage => (Some(rv), false),
                                    ValueKind::OstyDamage => (Some(rv), true),
                                    _ => (None, false),
                                }
                            } else {
                                let bd = card_base_damage_display(c);
                                if bd > 0 {
                                    (Some(bd), c.card_id.is_osty_attack())
                                } else {
                                    (None, false)
                                }
                            };
                            let Some(raw_b) = raw_b_opt else {
                                continue;
                            };
                            let dealer_opt = if is_osty_d {
                                osty_dealer
                            } else {
                                Some(CreatureRef::Player)
                            };
                            let Some(dealer) = dealer_opt else {
                                continue;
                            };
                            let adj = raw_b
                                .saturating_add(if !is_osty_d { sd } else { 0 })
                                .saturating_add(if is_arrow { ad.saturating_mul(aim_mult) } else { 0 });
                            let mod_d = preview_card_damage_inner(
                                eval_cs,
                                c,
                                dealer,
                                CreatureRef::Enemy(euid),
                                adj,
                                !skip_once,
                            );
                            let (tot_d, _) =
                                preview_damage_total_and_hp_lost(cs, euid, mod_d, props_dmg);
                            slot_d.set_item(slot, tot_d)?;
                        }
                        if !slot_d.is_empty() {
                            dmg_dict.set_item((sd, ad, skip_once), slot_d)?;
                        }
                    }
                }
                cd.set_item("dmg_variants", dmg_dict)?;
                out.append(cd)?;
            }
            Ok(out)
        };

        pec.set_item("pot_hand_cards", encode_pile(&cs.player.hand, true)?)?;
        if has_liq_mem {
            pec.set_item("pot_discard_cards", encode_pile(&cs.player.discard, false)?)?;
        }
        if has_droplet {
            pec.set_item("pot_draw_cards", encode_pile(&cs.player.draw, false)?)?;
        }
    }

    Ok(pec)
}

fn hand_or_pile_meta_ext<'py>(
    py: Python<'py>,
    cs: &CombatState,
    c: &Card,
    is_hand: bool,
    global_hooks: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let base_cost = i32::from(c.base_cost());
    let live_eff = effective_card_cost(cs, c.uid);
    let eff_cost = if let Some(live) = card_by_uid(&cs.cards, c.uid) {
        if live.upgraded != c.upgraded {
            if base_cost < 0 {
                -1
            } else if live_eff >= 0 {
                (live_eff + (c.cost.local() - live.cost.local())).max(0)
            } else {
                c.cost.local().max(0)
            }
        } else {
            live_eff
        }
    } else {
        live_eff
    };
    d.set_item("base_cost", base_cost)?;
    d.set_item("effective_cost", eff_cost)?;
    d.set_item("local_cost", c.cost.local())?;
    let (base_star, eff_star) = if c.card_id == CardId::Stardust {
        (-1, -1)
    } else {
        let p = card_printed_star_cost(c.card_id, cs.game_version);
        if p > 0 {
            (p, effective_star_cost_in_combat(cs, c))
        } else {
            (-1, -1)
        }
    };
    d.set_item("base_star_cost", base_star)?;
    d.set_item("effective_star_cost", eff_star)?;
    if c.combat_var(VarKey::StarCostFreeThisCombat) != 0
        || c.combat_var(VarKey::StarCostFreeThisTurn) != 0
    {
        d.set_item("temp_star_cost_set", true)?;
    }
    let vf_amount = cs.player_power_amount(PowerKind::VoidForm);
    let void_form_zero = vf_amount > 0
        && (cs.player.hand.contains(&c.uid) || cs.player.play.contains(&c.uid))
        && sts2_core::powers::regent::void_form_cost_override(
            vf_amount,
            sts2_core::combat_loop::void_form_cards_played_this_turn(cs),
            true,
        )
        .is_some();
    if sts2_core::hooks::brilliant_scarf_makes_free(cs, c.uid) || void_form_zero {
        d.set_item("star_hook_zero", true)?;
    }
    let replay = c.base_replay_count.max(0) + enchant_play_count_bonus(c);
    d.set_item("replay_count", replay)?;
    if let Some((eid, amt)) = c.enchantments.first() {
        d.set_item("enchant_id", eid.python_name())?;
        d.set_item("enchant_amount", amt)?;
    } else {
        d.set_item("enchant_id", py.None())?;
        d.set_item("enchant_amount", -1)?;
    }
    if let Some(aff) = c.affliction {
        d.set_item("affliction_id", affliction_name(aff.kind))?;
        d.set_item("affliction_amount", aff.stacks)?;
    } else {
        d.set_item("affliction_id", py.None())?;
        d.set_item("affliction_amount", 0)?;
    }
    let bd = card_base_damage_display(c);
    if bd > 0 {
        d.set_item("base_damage", bd)?;
    }
    let blk_base = card_blk_base(c);
    if blk_base > 0 {
        d.set_item("base_block", blk_base)?;
    }
    if c.card_id == CardId::Wither {
        let lvl = c.combat_var(VarKey::WitherFakeUpgradeLevel).max(0);
        d.set_item("wither_dmg", 3 + 3 * lvl)?;
        d.set_item("just_upgraded", lvl > 0)?;
    }
    if c.cost.was_just_upgraded() {
        d.set_item("cost_just_upgraded", true)?;
    }
    if !c.enchantments.is_empty() {
        d.set_item("enchant_disabled", card_enchant_disabled(c))?;
        if c.combat_var(VarKey::DampenDowngradedMarker) > 0
            && c.enchantment(sts2_core::cards::EnchantmentId::TezcatarasEmber) > 0
        {
            d.set_item("cost_just_upgraded", true)?;
        }
        if bd > 0 {
            let ench_add =
                sts2_core::enchantment_hooks::enchant_damage_additive_for(c, true, cs.game_version);
            let x100 =
                sts2_core::enchantment_hooks::enchant_damage_multiplicative_x100(c, true);
            let ed = (i64::from(bd.saturating_add(ench_add)) * i64::from(x100))
                .div_euclid(100);
            d.set_item("enchanted_damage", (ed as i32).max(0))?;
        }
        if c.base_block > 0 {
            let eb = c
                .base_block
                .saturating_add(sts2_core::enchantment_hooks::enchant_block_additive(c));
            d.set_item("enchanted_block", eb.max(0))?;
        }
    }
    if c.card_id == CardId::Guilty {
        d.set_item("combats_left", (5 - c.combat_var(VarKey::Generic)).max(0))?;
    }
    if c.card_id == CardId::Dowsing {
        d.set_item("rooms_left", (4 - c.combat_var(VarKey::Generic)).max(1))?;
    }
    set_show_off_meta(&d, c)?;
    set_tinker_time_fields(&d, c)?;
    d.set_item("kw_mask", card_kw_mask(cs, c))?;
    if let Some(v) = calc_value_with_extras_ext(cs, c, None, global_hooks, global_hooks) {
        d.set_item("calc_value", v)?;
    } else {
        d.set_item("calc_value", py.None())?;
    }
    if global_hooks {
        if bd > 0 && c.card_id != CardId::Wither {
            let dealer = if c.card_id.is_osty_attack() {
                cs.player
                    .pet_uid
                    .map(CreatureRef::Enemy)
                    .unwrap_or(CreatureRef::Nobody)
            } else {
                CreatureRef::Player
            };
            d.set_item(
                "modified_damage",
                preview_card_damage(cs, c, dealer, CreatureRef::Nobody, bd),
            )?;
        }
        if c.card_id == CardId::Timber {
            let okd_base = if c.upgraded { 35 } else { 30 };
            d.set_item(
                "modified_on_kill_damage",
                preview_card_damage(cs, c, CreatureRef::Player, CreatureRef::Nobody, okd_base),
            )?;
        }
        let raw_adroit = if card_enchant_disabled(c) {
            0
        } else {
            c.enchantment(sts2_core::cards::EnchantmentId::Adroit)
                .max(0)
        };
        let need_block_ctx =
            blk_base > 0 || raw_adroit > 0 || c.card_id == CardId::Glitterstream;
        if need_block_ctx {
            let in_hand_pile = is_hand || cs.player.hand.contains(&c.uid);
            let mut block_cs_owned = if in_hand_pile {
                sts2_core::fool::stretch_preview_state(cs, c.uid)
            } else {
                None
            };
            let has_stretch_latch = !in_hand_pile
                && sts2_core::fool::fool(cs).is_some_and(|f| f.stretch_latch.is_some());
            let uid_raw = c.uid.0.get();
            let has_unmovable = block_cs_owned
                .as_ref()
                .unwrap_or(cs)
                .combat_log
                .unmovable_card_block_plays
                .contains(&uid_raw);
            let has_active_paels_legion = block_cs_owned
                .as_ref()
                .unwrap_or(cs)
                .relics
                .iter()
                .any(|r| !r.is_melted && r.kind == RelicKind::PaelsLegion && r.counter < 0);
            if has_unmovable || has_active_paels_legion || has_stretch_latch {
                let mut cloned = block_cs_owned.unwrap_or_else(|| cs.clone());
                if has_unmovable {
                    cloned.combat_log.retire_unmovable_play(c.uid);
                }
                if has_active_paels_legion {
                    for r in &mut cloned.relics {
                        if !r.is_melted && r.kind == RelicKind::PaelsLegion && r.counter < 0 {
                            r.counter = 1;
                        }
                    }
                }
                if has_stretch_latch {
                    sts2_core::fool::fool_mut(&mut cloned).stretch_latch = None;
                }
                block_cs_owned = Some(cloned);
            }
            let block_cs = block_cs_owned.as_ref().unwrap_or(cs);
            let blk_props = card_block_props(c);
            let block_ctx = BlockCtx {
                target: CreatureRef::Player,
                props: blk_props,
                card_source: if blk_props.contains(ValueProps::MOVE) {
                    Some(c.uid)
                } else {
                    None
                },
            };
            let adroit_ctx = BlockCtx {
                target: CreatureRef::Player,
                props: ValueProps::MOVE,
                card_source: Some(c.uid),
            };
            if blk_base > 0 {
                d.set_item("modified_block", modify_block(block_cs, blk_base, &block_ctx))?;
            }
            if raw_adroit > 0 {
                d.set_item("adroit_block", modify_block(block_cs, raw_adroit, &adroit_ctx))?;
            }
            if c.card_id == CardId::Glitterstream {
                let bnt_base = if c.upgraded { 7 } else { 5 };
                d.set_item(
                    "modified_block_next_turn",
                    modify_block(block_cs, bnt_base, &block_ctx),
                )?;
            }
        }
    }
    if !is_hand
        && matches!(
            c.card_id,
            CardId::Bolas | CardId::ThrummingHatchet | CardId::Bounce
        )
    {
        let cur = i32::from(cs.turn_number());
        if cur > 0 && c.combat_var(VarKey::ReturnIfPlayedRound) == cur {
            d.set_item("returns_next_turn", true)?;
        }
    }
    if is_hand {
        let (glow_gold, glow_red) = card_glow_flags(cs, c);
        d.set_item("glow_gold", glow_gold)?;
        d.set_item("glow_red", glow_red)?;
        d.set_item("is_shoot", c.tags.contains(CardTag::Shoot))?;
        d.set_item("is_osty_attack", c.card_id.is_osty_attack())?;
        if let Some(ehc) = sts2_core::hooks::energy_hook_cost_color(cs, c, c.uid) {
            d.set_item("energy_hook_color", ehc)?;
        }
        let blocked_by_enthralled = c.card_id != CardId::Enthralled
            && cs.player.hand.iter().any(|uid| {
                card_by_uid(&cs.cards, *uid)
                    .is_some_and(|hc| hc.card_id == CardId::Enthralled)
            });
        if sts2_core::combat_loop::player_should_play_blocked(cs, c) || blocked_by_enthralled {
            d.set_item("blocked_by_hook", true)?;
        }
        let blocked_by_card_gate = (c.card_id == CardId::GrandFinale && !cs.player.draw.is_empty())
            || (c.card_id == CardId::Clash
                && !cs.player.hand.iter().all(|uid| {
                    card_by_uid(&cs.cards, *uid)
                        .is_some_and(|hc| hc.card_type == CardType::Attack)
                }))
            || (c.card_id == CardId::HighFive && osty_dealer_ref(cs).is_none())
            || (sts2_core::card_effects::card_is_any_ally(c.card_id)
                && !cs.has_any_ally_card_target());
        if blocked_by_card_gate {
            d.set_item("blocked_by_card_gate", true)?;
        }
    }
    Ok(d)
}

/// Builds a detailed combat state snapshot dictionary for parity and afterstate inspection.
pub fn combat_snapshot_dict<'py>(
    py: Python<'py>,
    rs: Option<&RunState>,
    cs: &CombatState,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("round", cs.round)?;
    d.set_item("is_over", cs.is_over)?;
    d.set_item("player_won", cs.player_won)?;
    let is_enemy_side = cs.pending_enemy_exec_resume.is_some();
    d.set_item("combat_side", if is_enemy_side { "Enemy" } else { "Player" })?;
    let player_phase = if is_enemy_side {
        "None"
    } else if let Some(ref etr) = cs.pending_end_turn_resume {
        match etr {
            sts2_core::EndTurnResume::AutoPostPlay { .. }
            | sts2_core::EndTurnResume::AutoPostPlaySimpleton { .. } => "AutoPostPlay",
            _ => "End",
        }
    } else if cs
        .pending_cluster_resume
        .as_ref()
        .is_some_and(|r| r.mayhem_phase)
        || cs.pending_play_phase_tail.is_some()
    {
        "AutoPrePlay"
    } else if cs.pending_turn_setup_resume
        || cs.pending_hand_draw_resume.is_some()
        || cs.pending_relic_hand_draw_resume.is_some()
        || (cs.pending_draw_resume.is_some()
            && cs.phase != sts2_core::CombatPhase::PlayerPlayPhase)
        || cs.pending_cluster_resume.is_some()
    {
        "Start"
    } else {
        "Play"
    };
    d.set_item("player_phase", player_phase)?;
    d.set_item("ready_to_end_turn", is_enemy_side)?;
    d.set_item("energy", cs.player.energy)?;
    d.set_item(
        "max_energy",
        sts2_core::combat_loop::effective_max_energy(cs),
    )?;
    d.set_item(
        "void_form_played",
        sts2_core::combat_loop::void_form_cards_played_this_turn(cs),
    )?;
    d.set_item("stars", cs.player.stars)?;
    d.set_item("player_hp", cs.player.current_hp)?;
    d.set_item("player_max_hp", cs.player.max_hp)?;
    d.set_item("player_block", cs.player.block)?;

    let mut player_poison = 0i32;
    let mut player_accel = 0i32;
    let p_powers = PyList::empty(py);
    let mut seen_puids: SmallVec<[PowerUid; 16]> = SmallVec::new();
    let mut keyed_puids: SmallVec<[(u32, u8, usize, PowerUid); 16]> = SmallVec::new();
    let c_powers = cs
        .player
        .creature_uid
        .and_then(|uid| creature_by_id(&cs.creatures, uid.0))
        .map_or(&[][..], |c| c.powers.as_slice());
    let mut max_c_id = 0u32;
    for (idx, &puid) in c_powers.iter().enumerate() {
        if !seen_puids.contains(&puid) {
            seen_puids.push(puid);
            max_c_id = max_c_id.max(puid.0.get());
            keyed_puids.push((max_c_id, 0, idx, puid));
        }
    }
    for (idx, &puid) in cs.player.powers.iter().enumerate() {
        if !seen_puids.contains(&puid) {
            seen_puids.push(puid);
            keyed_puids.push((puid.0.get(), 1, idx, puid));
        }
    }
    keyed_puids.sort_unstable_by_key(|&(k, src, idx, _)| (k, src, idx));
    seen_puids.clear();
    seen_puids.extend(keyed_puids.into_iter().map(|(_, _, _, u)| u));
    let nightmare_cards = PyList::empty(py);
    let mut p_power_row = 0usize;
    for &puid in &seen_puids {
        if let Some(p) = cs.powers.get_by_id(puid.0) {
            if p.kind == PowerKind::Poison {
                player_poison += p.amount;
            }
            if p.kind == PowerKind::Accelerant {
                player_accel += p.amount.max(0);
            }
            if p.kind == PowerKind::Nightmare {
                if let Some((_, card)) = cs.combat_log.nightmare_snapshots.iter().find(|(u, _)| *u == puid) {
                    nightmare_cards.append((
                        p_power_row,
                        live_card_pub_meta_dict(py, cs.game_version, card, false)?,
                    ))?;
                }
            }
            let p_ctr = if p.kind == PowerKind::Encore {
                (p.amount
                    - cs.player
                        .fool
                        .as_ref()
                        .map_or(0, |f| f.encore_plays as i32))
                .max(0)
            } else {
                p.counter
            };
            p_powers.append((
                p.kind.python_name(),
                power_display_amount(cs, p),
                power_applier_tag(cs, p),
                p.amount,
                p_ctr,
                p.id.get(),
            ))?;
            p_power_row += 1;
        }
    }
    d.set_item("nightmare_cards", nightmare_cards)?;
    let enemy_accel: i32 = cs
        .enemy_uids
        .iter()
        .filter_map(|&euid| creature_by_id(&cs.creatures, euid.0))
        .filter(|e| e.current_hp > 0)
        .flat_map(|e| e.powers.iter())
        .filter_map(|&pu| cs.powers.get_by_id(pu.0))
        .filter(|p| p.kind == PowerKind::Accelerant)
        .map(|p| p.amount.max(0))
        .sum();
    d.set_item("player_powers", p_powers)?;
    d.set_item(
        "player_poison_next_turn",
        poison_damage_next_turn(cs, CreatureRef::Player, player_poison, enemy_accel),
    )?;

    // Turn/combat history counters matching SpireHost ObsEncoder.Combat (IsFirstInSeries)
    let cis = cs.combat_log.cards_first_in_series_by_type_this_turn;
    let cards_played_turn: u32 = if is_enemy_side { 0 } else { cis.iter().sum() };
    d.set_item("cards_played_turn", cards_played_turn)?;
    d.set_item("attacks_played_turn", if is_enemy_side { 0 } else { cis[0] })?;
    d.set_item("skills_played_turn", if is_enemy_side { 0 } else { cis[1] })?;
    d.set_item("powers_played_turn", if is_enemy_side { 0 } else { cis[2] })?;
    d.set_item("cards_drawn", cs.cards_drawn)?;
    d.set_item("cards_drawn_this_turn", cs.combat_log.cards_drawn_this_turn)?;
    d.set_item(
        "energy_spent_turn",
        if is_enemy_side {
            0
        } else {
            cs.combat_log.energy_spent_this_turn
        },
    )?;
    d.set_item("stars_gained_turn", cs.player.stars_gained_this_turn)?;
    d.set_item(
        "hp_loss_events_combat",
        cs.combat_log.unblocked_damage_received_this_combat,
    )?;

    let gigant_amt = cs.player_power_amount(PowerKind::Gigantification);
    let aim_amt = cs.player_power_amount(PowerKind::Aim);
    let quietus_amt = cs.player_power_amount(PowerKind::Quietus);
    let lost_hp_this_turn = cs.combat_log.hp_lost_this_turn > 0;
    let unmovable_other_plays = cs.combat_log.unmovable_other_plays(
        0,
        cs.game_version >= sts2_core::GameVersion::V0_114_0,
    );
    let unmov_rem = (cs.player_power_amount(PowerKind::Unmovable) - unmovable_other_plays).max(0);
    let vambrace_rem = cs
        .relics
        .iter()
        .any(|r| !r.is_melted && r.kind == RelicKind::Vambrace && r.counter == 0);
    let paels_rem = cs
        .relics
        .iter()
        .any(|r| !r.is_melted && r.kind == RelicKind::PaelsLegion && r.counter <= 0);
    let pen_nib_live = cs.combat_log.pen_nib_attack_to_double.is_none()
        && cs
            .relics
            .iter()
            .any(|r| !r.is_melted && r.kind == RelicKind::PenNib && r.counter.rem_euclid(10) == 9);
    let lethality_live = cs.player_power_amount(PowerKind::Lethality) > 0
        && cs.player.cards_played_this_turn[CardType::Attack.index()] == 0;
    let vigor_amt = cs.player_power_amount(PowerKind::Vigor);
    let the_bomb_damage: i32 = seen_puids
        .iter()
        .filter_map(|&pu| cs.powers.get_by_id(pu.0))
        .filter(|p| p.kind == PowerKind::TheBomb && p.amount == 1)
        .map(|p| p.counter.max(0))
        .sum();
    let beating_remnant_cap: Option<i32> = cs
        .relics
        .iter()
        .find(|r| !r.is_melted && r.kind == RelicKind::BeatingRemnant)
        .map(|r| (20 - r.counter).max(0));
    let surrounded_facing: Option<i32> = seen_puids
        .iter()
        .filter_map(|&pu| cs.powers.get_by_id(pu.0))
        .find(|p| p.kind == PowerKind::Surrounded)
        .map(|p| p.counter);

    d.set_item("turn_number", cs.turn_number())?;
    d.set_item(
        "cards_first_in_series_this_turn",
        cs.player.cards_first_in_series_this_turn,
    )?;
    d.set_item(
        "chains_bound_card_played",
        cs.combat_log.chains_bound_card_played_this_turn,
    )?;
    d.set_item("the_bomb_damage", the_bomb_damage)?;
    d.set_item("beating_remnant_cap", beating_remnant_cap)?;
    d.set_item("surrounded_facing", surrounded_facing)?;
    d.set_item("lost_hp_this_turn", lost_hp_this_turn)?;
    d.set_item("unmovable_other_plays", unmovable_other_plays)?;
    d.set_item("pen_nib_live", pen_nib_live)?;
    d.set_item("cards_discarded_this_turn", cs.combat_log.cards_discarded_this_turn)?;
    d.set_item("cards_exhausted_this_turn", cs.combat_log.cards_exhausted_this_turn)?;
    d.set_item("doom_applied_this_turn", cs.combat_log.doom_applied_by_player_this_turn)?;
    d.set_item("osty_missing", osty_dealer_ref(cs).is_none())?;
    d.set_item("player_has_any_arrows", has_any_arrows_preview(cs))?;
    d.set_item(
        "active_swipe_stolen_count",
        cs.swipe_stolen.iter().filter(|s| !s.reclaimed).count(),
    )?;
    if let Some((cid, upg, uid_opt)) = cs.combat_log.last_attack_skill_played {
        let hc_auto = cs.combat_log.last_attack_skill_is_auto_play;
        if let Some(card) = uid_opt.and_then(|uid| card_by_uid(&cs.cards, uid)) {
            if card.card_type == CardType::Attack {
                d.set_item(
                    "history_course_attack",
                    live_card_pub_meta_dict(py, cs.game_version, card, hc_auto)?,
                )?;
            }
        } else {
            let hc = PyDict::new(py);
            hc.set_item("card", cid.to_python_name())?;
            hc.set_item("upgraded", u8::from(upg))?;
            hc.set_item("is_auto_play", hc_auto)?;
            d.set_item("history_course_attack", hc)?;
        }
    }

    // FOOL arrows & melody
    let arrows: Vec<&'static str> = match cs.player.fool.as_deref() {
        Some(f) => f
            .arrows
            .iter()
            .map(|a| match a.status {
                sts2_core::fool::ArrowStatus::Retrieved => "Retrieved",
                sts2_core::fool::ArrowStatus::Away => "Away",
                sts2_core::fool::ArrowStatus::Destroyed => "Destroyed",
            })
            .collect(),
        None if cs.player.character == Some(CharacterId::Fool) => {
            vec!["Retrieved"]
        }
        None => Vec::new(),
    };
    d.set_item("fool_arrows", arrows)?;
    let melody_bits: u8 = u8::from(played_this_turn(cs, CardTag::Wah))
        | (u8::from(played_this_turn(cs, CardTag::Cho)) << 1)
        | (u8::from(played_this_turn(cs, CardTag::Ki)) << 2);
    d.set_item("melody_bits", melody_bits)?;

    // Alive enemies for target damage previews
    let alive_enemies: Vec<(usize, CreatureUid)> = cs
        .enemy_uids
        .iter()
        .enumerate()
        .filter_map(|(slot, &uid)| {
            creature_by_id(&cs.creatures, uid.0)
                .filter(|c| c.current_hp > 0)
                .map(|_| (slot, uid))
        })
        .collect();

    let cs_no_once_blk = if unmov_rem > 0 || vambrace_rem || paels_rem {
        let mut s = cs.clone();
        let pids: SmallVec<[std::num::NonZeroU32; 2]> = seen_puids
            .iter()
            .filter_map(|&u| {
                s.powers
                    .get_by_id(u.0)
                    .filter(|p| p.kind == PowerKind::Unmovable)
                    .map(|p| p.id)
            })
            .collect();
        for pid in pids {
            s.drop_power(pid);
        }
        for r in &mut s.relics {
            if !r.is_melted && matches!(r.kind, RelicKind::Vambrace | RelicKind::PaelsLegion) {
                r.counter = 1;
            }
        }
        Some(s)
    } else {
        None
    };

    let cs_unmov_only = if unmov_rem > 1 && (vambrace_rem || paels_rem) {
        let mut s = cs.clone();
        for r in &mut s.relics {
            if !r.is_melted && matches!(r.kind, RelicKind::Vambrace | RelicKind::PaelsLegion) {
                r.counter = 1;
            }
        }
        Some(s)
    } else {
        None
    };

    let cs_no_once_dmg = if pen_nib_live
        || lethality_live
        || vigor_amt > 0
        || gigant_amt > 0
        || aim_amt > 0
        || quietus_amt > 0
    {
        let mut s = cs.clone();
        let pids: SmallVec<[std::num::NonZeroU32; 4]> = seen_puids
            .iter()
            .filter_map(|&u| {
                s.powers
                    .get_by_id(u.0)
                    .filter(|p| {
                        matches!(
                            p.kind,
                            PowerKind::Vigor
                                | PowerKind::Lethality
                                | PowerKind::Gigantification
                                | PowerKind::Aim
                                | PowerKind::Quietus
                        )
                    })
                    .map(|p| p.id)
            })
            .collect();
        for pid in pids {
            s.drop_power(pid);
        }
        for r in &mut s.relics {
            if !r.is_melted && r.kind == RelicKind::PenNib {
                r.counter = 0;
            }
        }
        Some(s)
    } else {
        None
    };

    let need_base_shiv = cs.player.hand.iter().any(|&uid| {
        card_by_uid(&cs.cards, uid).is_some_and(|c| {
            matches!(
                c.card_id,
                CardId::BladeDance
                    | CardId::CloakAndDagger
                    | CardId::LeadingStrike
                    | CardId::UpMySleeve
                    | CardId::FanOfKnivesCard
                    | CardId::KnifeTrap
                    | CardId::StormOfSteel
                    | CardId::HiddenDaggers
                    | CardId::TheMoon
            )
        })
    });
    let need_upg_shiv = cs.player.hand.iter().any(|&uid| {
        card_by_uid(&cs.cards, uid).is_some_and(|c| {
            c.upgraded
                && matches!(
                    c.card_id,
                    CardId::StormOfSteel | CardId::HiddenDaggers | CardId::TheMoon
                )
        })
    });
    let need_inky_shiv = cs.player.hand.iter().any(|&uid| {
        card_by_uid(&cs.cards, uid).is_some_and(|c| c.card_id == CardId::BladeOfInk)
    });
    let proto_shiv_dmg = PyDict::new(py);
    if need_base_shiv || need_upg_shiv || need_inky_shiv {
        let mut kinds: SmallVec<[(&'static str, bool, bool); 3]> = SmallVec::new();
        if need_base_shiv {
            kinds.push(("base", false, false));
        }
        if need_upg_shiv {
            kinds.push(("upg", true, false));
        }
        if need_inky_shiv {
            kinds.push(("inky", false, true));
        }
        for (kname, upg, inky) in kinds {
            if let Some(mut scard) = sts2_content::cards::spec_index::card_pod_from_id(CardId::Shiv, upg) {
                if inky {
                    scard.set_enchantment(sts2_core::cards::EnchantmentId::Inky, 1);
                }
                let (cs_shiv, scard_reg) = clone_with_synthetic_card(cs, scard);
                let cs_nd_shiv = cs_no_once_dmg.as_ref().map(|cs_nd| {
                    let mut cloned_nd = cs_nd.clone();
                    cloned_nd.cards.push(scard_reg.clone());
                    debug_assert_eq!(cloned_nd.cards.len(), scard_reg.uid.0.get() as usize);
                    cloned_nd
                });
                let kd = PyDict::new(py);
                for &(slot, euid) in &alive_enemies {
                    let mod_full = preview_card_damage_inner(
                        &cs_shiv,
                        &scard_reg,
                        CreatureRef::Player,
                        CreatureRef::Enemy(euid),
                        scard_reg.base_damage,
                        false,
                    );
                    let (tot_full, _) = preview_damage_total_and_hp_lost(
                        &cs_shiv,
                        euid,
                        mod_full,
                        ValueProps::MOVE,
                    );
                    let (tot_no, mod_no) = match cs_nd_shiv.as_ref() {
                        Some(cs_nd) => {
                            let m = preview_card_damage_inner(
                                cs_nd,
                                &scard_reg,
                                CreatureRef::Player,
                                CreatureRef::Enemy(euid),
                                scard_reg.base_damage,
                                false,
                            );
                            let (t, _) = preview_damage_total_and_hp_lost(
                                cs_nd,
                                euid,
                                m,
                                ValueProps::MOVE,
                            );
                            (t, m)
                        }
                        None => (tot_full, mod_full),
                    };
                    kd.set_item(slot, (tot_full, tot_no, mod_full, mod_no))?;
                }
                proto_shiv_dmg.set_item(kname, kd)?;
            }
        }
    }
    d.set_item("proto_shiv_dmg", proto_shiv_dmg)?;

    let parry_amt = cs.player_power_amount(PowerKind::Parry);

    let hand = PyList::empty(py);
    let hand_vars = PyList::empty(py);
    let hand_meta = PyList::empty(py);
    let hand_target_damage = PyList::empty(py);
    for &uid in &cs.player.hand {
        if let Some(c) = card_by_uid(&cs.cards, uid) {
            hand.append((c.card_id.to_python_name(), c.upgrade_level(), effective_card_cost(cs, uid)))?;
            let dealer = if c.card_id.is_osty_attack() {
                cs.player
                    .pet_uid
                    .map(CreatureRef::Enemy)
                    .unwrap_or(CreatureRef::Nobody)
            } else {
                CreatureRef::Player
            };
            let blk_base = card_blk_base(c);
            let bd = card_base_damage_display(c);
            let stretch_cs = sts2_core::fool::stretch_preview_state(cs, c.uid);
            let block_cs = stretch_cs.as_ref().unwrap_or(cs);
            let blk_props = card_block_props(c);
            let block_ctx = BlockCtx {
                target: CreatureRef::Player,
                props: blk_props,
                card_source: if blk_props.contains(ValueProps::MOVE) {
                    Some(uid)
                } else {
                    None
                },
            };
            let adroit_ctx = BlockCtx {
                target: CreatureRef::Player,
                props: ValueProps::MOVE,
                card_source: Some(uid),
            };
            let mod_b = modify_block(block_cs, blk_base, &block_ctx);
            if c.card_id == CardId::Wither {
                let wdmg = 3 + 3 * c.combat_var(VarKey::WitherFakeUpgradeLevel).max(0);
                hand_vars.append((wdmg, wdmg, blk_base, mod_b))?;
            } else {
                hand_vars.append((
                    bd,
                    preview_card_damage(cs, c, dealer, CreatureRef::Nobody, bd),
                    blk_base,
                    mod_b,
                ))?;
            }
            let raw_adroit = if card_enchant_disabled(c) {
                0
            } else {
                c.enchantment(sts2_core::cards::EnchantmentId::Adroit)
                    .max(0)
            };
            let hm = hand_or_pile_meta(py, cs, c, true)?;
            if stretch_cs.is_some() {
                hm.set_item("block_no_stretch", modify_block(cs, blk_base, &block_ctx))?;
                if raw_adroit > 0 {
                    hm.set_item("adroit_block_no_stretch", modify_block(cs, raw_adroit, &adroit_ctx))?;
                }
            }
            let calc_blk_raw = if c.card_id == CardId::SovereignBlade {
                Some(parry_amt.max(0))
            } else if c.card_id == CardId::HarmonicShield {
                let v114 = cs.game_version >= sts2_core::GameVersion::V0_114_0;
                let base: i32 = if v114 {
                    if c.upgraded { 6 } else { 4 }
                } else {
                    0
                };
                let extra: i32 = if v114 {
                    if c.upgraded { 6 } else { 4 }
                } else if c.upgraded {
                    7
                } else {
                    5
                };
                Some(base.saturating_add(extra.saturating_mul(sts2_core::fool::melodies_this_turn(cs))))
            } else if let Some((rb, ValueKind::Block)) = calculated_raw_and_kind(cs, c, None) {
                Some(rb)
            } else {
                None
            };
            if let Some(raw_cb) = calc_blk_raw {
                let cb_blk = modify_block(block_cs, raw_cb, &block_ctx);
                hm.set_item("calc_block", cb_blk)?;
                if stretch_cs.is_some() {
                    hm.set_item(
                        "calc_block_no_stretch",
                        modify_block(cs, raw_cb, &block_ctx),
                    )?;
                }
            }
            if let Some(cs_nb) = cs_no_once_blk.as_ref() {
                let stretch_nb = sts2_core::fool::stretch_preview_state(cs_nb, c.uid);
                let block_nb_cs = stretch_nb.as_ref().unwrap_or(cs_nb);
                if blk_base > 0 {
                    hm.set_item("block_no_once", modify_block(block_nb_cs, blk_base, &block_ctx))?;
                    if stretch_nb.is_some() {
                        hm.set_item(
                            "block_no_once_no_stretch",
                            modify_block(cs_nb, blk_base, &block_ctx),
                        )?;
                    }
                }
                if raw_adroit > 0 {
                    hm.set_item("adroit_block_no_once", modify_block(block_nb_cs, raw_adroit, &adroit_ctx))?;
                    if stretch_nb.is_some() {
                        hm.set_item(
                            "adroit_block_no_once_no_stretch",
                            modify_block(cs_nb, raw_adroit, &adroit_ctx),
                        )?;
                    }
                }
                if let Some(raw_cb) = calc_blk_raw {
                    hm.set_item("calc_block_no_once", modify_block(block_nb_cs, raw_cb, &block_ctx))?;
                    if stretch_nb.is_some() {
                        hm.set_item(
                            "calc_block_no_once_no_stretch",
                            modify_block(cs_nb, raw_cb, &block_ctx),
                        )?;
                    }
                } else if let Some(cb_no) = calculated_block(cs_nb, c, None) {
                    hm.set_item("calc_block_no_once", cb_no)?;
                }
            }
            if unmov_rem > 1 {
                let u_cs = cs_unmov_only.as_ref().unwrap_or(cs);
                if blk_base > 0 {
                    hm.set_item("block_2x", modify_block(u_cs, blk_base, &block_ctx))?;
                }
                if raw_adroit > 0 {
                    hm.set_item("adroit_block_2x", modify_block(u_cs, raw_adroit, &adroit_ctx))?;
                }
                if let Some(raw_cb) = calc_blk_raw {
                    hm.set_item("calc_block_2x", modify_block(u_cs, raw_cb, &block_ctx))?;
                }
            }
            if let Some(cs_nd) = cs_no_once_dmg.as_ref() {
                if c.card_id != CardId::Wither
                    && bd > 0
                    && !matches!(c.card_type, CardType::Status | CardType::Curse)
                {
                    hm.set_item(
                        "damage_no_once",
                        preview_card_damage_inner(
                            cs_nd,
                            c,
                            dealer,
                            CreatureRef::Nobody,
                            bd,
                            false,
                        ),
                    )?;
                }
                if let Some(cv_no) = calc_value_with_extras(cs_nd, c, None, false) {
                    hm.set_item("calc_no_once", cv_no)?;
                }
            }
            hand_meta.append(hm)?;

            let td = PyDict::new(py);
            let props = if c.card_id == CardId::CaptureSpirit {
                ValueProps::MOVE
                    .union(ValueProps::UNBLOCKABLE)
                    .union(ValueProps::UNPOWERED)
            } else if c.tags.contains(CardTag::Shoot) {
                ValueProps::MOVE.union(ValueProps::FROM_ARROW)
            } else {
                ValueProps::MOVE
            };
            if bd > 0
                && c.card_id != CardId::CaptureSpirit
                && !matches!(c.card_type, CardType::Status | CardType::Curse)
                && (c.card_id != CardId::MadScience || mad_science_tinker_type(c) == 1)
            {
                let d_dmg = PyDict::new(py);
                let d_dmg_raw = PyDict::new(py);
                let mut any_raw_diff = false;
                for &(slot, euid) in &alive_enemies {
                    let mod_d = preview_card_damage(
                        cs,
                        c,
                        dealer,
                        CreatureRef::Enemy(euid),
                        bd,
                    );
                    let (tot_d, _) = preview_damage_total_and_hp_lost(cs, euid, mod_d, props);
                    if tot_d != mod_d {
                        any_raw_diff = true;
                    }
                    d_dmg.set_item(slot, tot_d)?;
                    d_dmg_raw.set_item(slot, mod_d)?;
                }
                td.set_item("damage", d_dmg)?;
                if any_raw_diff {
                    td.set_item("damage_raw", d_dmg_raw)?;
                }
                if let Some(cs_nd) = cs_no_once_dmg.as_ref() {
                    let d_dmg_no = PyDict::new(py);
                    let d_dmg_no_raw = PyDict::new(py);
                    let mut any_no_raw_diff = false;
                    for &(slot, euid) in &alive_enemies {
                        let mod_d_no = preview_card_damage_inner(
                            cs_nd,
                            c,
                            dealer,
                            CreatureRef::Enemy(euid),
                            bd,
                            false,
                        );
                        let (tot_d_no, _) =
                            preview_damage_total_and_hp_lost(cs_nd, euid, mod_d_no, props);
                        if tot_d_no != mod_d_no {
                            any_no_raw_diff = true;
                        }
                        d_dmg_no.set_item(slot, tot_d_no)?;
                        d_dmg_no_raw.set_item(slot, mod_d_no)?;
                    }
                    td.set_item("damage_no_once", d_dmg_no)?;
                    if any_no_raw_diff {
                        td.set_item("damage_no_once_raw", d_dmg_no_raw)?;
                    }
                }
            }
            if c.card_id == CardId::Timber {
                let okd_base = if c.upgraded { 35 } else { 30 };
                let d_okd = PyDict::new(py);
                for &(slot, euid) in &alive_enemies {
                    let mod_okd = preview_card_damage(
                        cs,
                        c,
                        dealer,
                        CreatureRef::Enemy(euid),
                        okd_base,
                    );
                    let (tot_okd, _) =
                        preview_damage_total_and_hp_lost(cs, euid, mod_okd, props);
                    d_okd.set_item(slot, tot_okd)?;
                }
                td.set_item("on_kill_damage", d_okd)?;
            }
            if let Some(un_calc) = calc_value_with_extras(cs, c, None, true) {
                let is_dmg_calc = calc_value_is_damage(cs, c);
                let d_calc = PyDict::new(py);
                let d_calc_raw = PyDict::new(py);
                let mut any_calc_raw_diff = false;
                for &(slot, euid) in &alive_enemies {
                    if let Some(tg_calc) = calc_value_with_extras(cs, c, Some(euid), true) {
                        let shown_c = if is_dmg_calc {
                            preview_damage_total_and_hp_lost(cs, euid, tg_calc, props).0
                        } else {
                            tg_calc
                        };
                        if shown_c != tg_calc {
                            any_calc_raw_diff = true;
                        }
                        if shown_c != un_calc {
                            d_calc.set_item(slot, shown_c)?;
                        }
                        d_calc_raw.set_item(slot, tg_calc)?;
                    }
                }
                if !d_calc.is_empty() {
                    td.set_item("calc", d_calc)?;
                }
                if any_calc_raw_diff {
                    td.set_item("calc_raw", d_calc_raw)?;
                }
                if let Some(cs_nd) = cs_no_once_dmg.as_ref() {
                    if let Some(un_no) = calc_value_with_extras(cs_nd, c, None, false) {
                        let d_calc_no = PyDict::new(py);
                        let d_calc_no_raw = PyDict::new(py);
                        let mut any_cno_raw_diff = false;
                        for &(slot, euid) in &alive_enemies {
                            if let Some(tg_no) = calc_value_with_extras(cs_nd, c, Some(euid), false)
                            {
                                let shown_no = if is_dmg_calc {
                                    preview_damage_total_and_hp_lost(cs_nd, euid, tg_no, props).0
                                } else {
                                    tg_no
                                };
                                if shown_no != tg_no {
                                    any_cno_raw_diff = true;
                                }
                                if is_dmg_calc || shown_no != un_no {
                                    d_calc_no.set_item(slot, shown_no)?;
                                }
                                d_calc_no_raw.set_item(slot, tg_no)?;
                            }
                        }
                        if !d_calc_no.is_empty() {
                            td.set_item("calc_no_once", d_calc_no)?;
                        }
                        if any_cno_raw_diff {
                            td.set_item("calc_no_once_raw", d_calc_no_raw)?;
                        }
                    }
                }
            }
            hand_target_damage.append(td)?;
        }
    }
    d.set_item("hand", hand)?;
    d.set_item("hand_vars", hand_vars)?;
    d.set_item("hand_meta", hand_meta)?;
    d.set_item("hand_target_damage", hand_target_damage)?;

    // Pile contents are public multisets. Never export the shuffled draw order.
    for (name, det_name, pile) in [
        ("draw", "draw_detailed", &cs.player.draw),
        ("discard", "discard_detailed", &cs.player.discard),
        ("exhaust", "exhaust_detailed", &cs.player.exhaust),
    ] {
        let mut cards: Vec<_> = pile
            .iter()
            .filter_map(|&uid| {
                card_by_uid(&cs.cards, uid)
                    .map(|c| (c.card_id.to_python_name(), c.upgrade_level(), effective_card_cost(cs, uid)))
            })
            .collect();
        cards.sort_unstable();
        d.set_item(name, cards)?;

        let det = PyList::empty(py);
        for &uid in pile {
            if let Some(c) = card_by_uid(&cs.cards, uid) {
                let cd = hand_or_pile_meta_ext(py, cs, c, false, false)?;
                cd.set_item("card", c.card_id.to_python_name())?;
                cd.set_item("upgraded", c.upgrade_level())?;
                det.append(cd)?;
            }
        }
        d.set_item(det_name, det)?;
    }
    let play_det = PyList::empty(py);
    for &uid in &cs.player.play {
        if let Some(c) = card_by_uid(&cs.cards, uid) {
            let cd = hand_or_pile_meta_ext(py, cs, c, false, true)?;
            cd.set_item("card", c.card_id.to_python_name())?;
            cd.set_item("upgraded", c.upgrade_level())?;
            play_det.append(cd)?;
        }
    }
    d.set_item("play_detailed", play_det)?;
    d.set_item("potion_slot_indices", cs.player.potion_slot_indices.as_slice())?;
    d.set_item("draw_count", cs.player.draw.len())?;
    let active_top: SmallVec<[sts2_core::CardUid; 4]> = cs
        .player
        .pinned_top
        .iter()
        .copied()
        .filter(|u| cs.player.draw.contains(u))
        .collect();
    let mut draw_known_top = 0usize;
    while draw_known_top < cs.player.draw.len()
        && draw_known_top < active_top.len()
        && cs.player.draw[draw_known_top] == active_top[draw_known_top]
    {
        draw_known_top += 1;
    }
    let active_bot: SmallVec<[sts2_core::CardUid; 4]> = cs
        .player
        .pinned_bottom
        .iter()
        .copied()
        .filter(|u| cs.player.draw.contains(u))
        .collect();
    let rem_draw = cs.player.draw.len().saturating_sub(draw_known_top);
    let mut draw_known_bottom = 0usize;
    while draw_known_bottom < rem_draw
        && draw_known_bottom < active_bot.len()
        && cs.player.draw[cs.player.draw.len() - 1 - draw_known_bottom]
            == active_bot[active_bot.len() - 1 - draw_known_bottom]
    {
        draw_known_bottom += 1;
    }
    d.set_item("draw_known_top", draw_known_top)?;
    d.set_item("draw_known_bottom", draw_known_bottom)?;
    d.set_item("discard_count", cs.player.discard.len())?;
    d.set_item("exhaust_count", cs.player.exhaust.len())?;

    let focus = focus_bonus(cs);
    let lb = lightning_orb_bonus(cs);
    let orbs = PyList::empty(py);
    let orbs_detailed = PyList::empty(py);
    let orb_glass_bases = PyList::empty(py);
    for o in &cs.player.orbs.slots {
        orbs.append(orb_tuple(o))?;
        if let Some(det) = orb_detailed_tuple(o, focus, lb) {
            orbs_detailed.append(det)?;
            let gb = match *o {
                Orb::Glass { current_passive } => current_passive.max(0),
                _ => 0,
            };
            orb_glass_bases.append(gb)?;
        }
    }
    d.set_item("orbs", orbs)?;
    d.set_item("orbs_detailed", orbs_detailed)?;
    d.set_item("orb_glass_bases", orb_glass_bases)?;
    d.set_item("orb_capacity", cs.player.orbs.capacity)?;
    d.set_item(
        "lightning_channeled_combat",
        i32::from(cs.combat_log.lightning_orbs_channeled_this_combat),
    )?;
    d.set_item(
        "zero_base_slots",
        cs.player.character != Some(sts2_core::potions::CharacterId::Defect),
    )?;

    let potions: Vec<&'static str> = cs.player.potions.iter().map(|p| p.python_name()).collect();
    d.set_item("potions", potions)?;
    if !cs.player.potions.is_empty() {
        let pec = build_pot_eval_ctx(
            py,
            cs,
            &alive_enemies,
            cs_no_once_dmg.as_ref(),
            parry_amt,
        )?;
        d.set_item("pot_eval_ctx", pec)?;
    }

    if let Some(run) = rs {
        d.set_item("wuppy_max_hp", run.wuppy_max_hp())?;
        let rstates = PyList::empty(py);
        for &rid in &run.relics {
            let combat_rel = rid
                .to_relic_kind()
                .and_then(|k| cs.relics.iter().find(|r| r.kind == k));
            let disp = combat_rel
                .map(|r| run_combat_relic_display(run, cs, r))
                .unwrap_or_else(|| sts2_core::relic_status::run_relic_display(run, rid));
            let is_wax = run.wax_relics.contains(&rid);
            let is_melted =
                run.melted_relics.contains(&rid) || combat_rel.is_some_and(|r| r.is_melted);
            let raw_ctr = if rid == sts2_core::RelicId::WingedBoots {
                i32::try_from(
                    sts2_core::runstate::RunState::WINGED_BOOTS_MAX_USES
                        .saturating_sub(run.winged_boots_off_path_used),
                )
                .unwrap_or(0)
            } else {
                combat_rel.map_or_else(
                    || {
                        run.relic_counters.get(&rid).copied().unwrap_or_else(|| {
                            rid.to_relic_kind()
                                .map_or(0, sts2_core::RelicKind::initial_counter)
                        })
                    },
                    |r| r.counter,
                )
            };
            let is_used_up = relic_is_used_up(run, rid, raw_ctr);
            let armed = relic_trigger_armed(true, combat_rel, run, rid);
            rstates.append((
                rid.to_python_name(),
                disp.counter.unwrap_or(-1),
                disp.status.as_str(),
                is_melted,
                armed,
                is_wax,
                is_used_up,
                raw_ctr,
            ))?;
        }
        d.set_item("relic_states", rstates)?;
    }

    if let Some(pet_uid) = cs.player.pet_uid {
        if let Some(pet) = creature_by_id(&cs.creatures, pet_uid.0) {
            let pd = PyDict::new(py);
            pd.set_item("hp", pet.current_hp)?;
            pd.set_item("max_hp", pet.max_hp)?;
            pd.set_item("block", pet.block)?;
            let pet_powers = PyList::empty(py);
            for &puid in &pet.powers {
                if let Some(p) = cs.powers.get_by_id(puid.0) {
                    pet_powers.append((
                        p.kind.python_name(),
                        power_display_amount(cs, p),
                        power_applier_tag(cs, p),
                        p.amount,
                        p.counter,
                        p.id.get(),
                    ))?;
                }
            }
            pd.set_item("powers", pet_powers)?;
            d.set_item("pet", pd)?;
        }
    }

    let pets_list = PyList::empty(py);
    for c in &cs.creatures {
        let cuid = CreatureUid(c.id);
        if Some(cuid) == cs.player.creature_uid || cs.enemy_uids.contains(&cuid) {
            continue;
        }
        if Some(cuid) != cs.player.pet_uid && c.species.is_none() {
            continue;
        }
        let pd = PyDict::new(py);
        let species = c.species.map_or("Osty", |m| m.python_name());
        let show_hp = c.max_hp < 9999;
        pd.set_item("species", species)?;
        pd.set_item("hp", if show_hp { c.current_hp } else { -1 })?;
        pd.set_item("max_hp", if show_hp { c.max_hp } else { -1 })?;
        pd.set_item("block", c.block)?;
        pd.set_item("alive", c.current_hp > 0)?;
        pd.set_item("is_osty", Some(cuid) == cs.player.pet_uid)?;
        let pet_powers = PyList::empty(py);
        for &puid in &c.powers {
            if let Some(p) = cs.powers.get_by_id(puid.0) {
                pet_powers.append((
                    p.kind.python_name(),
                    power_display_amount(cs, p),
                    power_applier_tag(cs, p),
                    p.amount,
                    p.counter,
                    p.id.get(),
                ))?;
            }
        }
        pd.set_item("powers", pet_powers)?;
        pets_list.append(pd)?;
    }
    d.set_item("pets", pets_list)?;

    if let Some(pc) = cs.pending_choice.as_ref() {
        let pcd = PyDict::new(py);
        pcd.set_item("kind", format!("{:?}", pc.kind))?;
        pcd.set_item("min_select", pc.min_select)?;
        pcd.set_item("max_select", pc.max_select)?;
        pcd.set_item("can_skip", pc.can_skip)?;
        pcd.set_item("n_options", pc.options.len())?;
        let picked: Vec<usize> = pc.picked.iter().map(|&i| usize::from(i)).collect();
        pcd.set_item("picked", picked)?;

        let mut inferred_pile: Option<&'static str> = None;
        let opts = PyList::empty(py);
        let opts_detail = PyList::empty(py);
        for o in &pc.options {
            let opt_up = o
                .card_uid
                .and_then(|uid| card_by_uid(&cs.cards, uid))
                .map_or(u8::from(o.upgraded), |c| c.upgrade_level());
            opts.append((o.card_id.to_python_name(), opt_up))?;
            let od = PyDict::new(py);
            od.set_item("card", o.card_id.to_python_name())?;
            od.set_item("upgraded", opt_up)?;
            let sp = o.source_pile.map(pile_kind_str);
            if inferred_pile.is_none() {
                inferred_pile = sp;
            }
            let hand_pos = o
                .card_uid
                .and_then(|uid| cs.player.hand.iter().position(|&h| h == uid));
            if inferred_pile.is_none() && hand_pos.is_some() {
                inferred_pile = Some("Hand");
            }
            if inferred_pile.is_none() {
                if let Some(uid) = o.card_uid {
                    if cs.player.draw.contains(&uid) {
                        inferred_pile = Some("Draw");
                    } else if cs.player.discard.contains(&uid) {
                        inferred_pile = Some("Discard");
                    } else if cs.player.exhaust.contains(&uid) {
                        inferred_pile = Some("Exhaust");
                    }
                }
            }
            od.set_item("hand_pos", hand_pos)?;
            od.set_item("source_pile", sp.or(inferred_pile))?;
            if let Some(uid) = o.card_uid {
                if let Some(c) = card_by_uid(&cs.cards, uid) {
                    let global_hooks = hand_pos.is_some() || cs.player.play.contains(&uid);
                    let meta = hand_or_pile_meta_ext(py, cs, c, false, global_hooks)?;
                    od.set_item("meta", meta)?;
                    if pc.kind == sts2_core::ChoiceKind::UpgradeInHand {
                        let mut upg_c = c.clone();
                        if upg_c.upgrade_for(cs.game_version) {
                            let (cloned_cs, upg_reg) = clone_with_synthetic_card(cs, upg_c);
                            let upg_meta = hand_or_pile_meta_ext(py, &cloned_cs, &upg_reg, false, true)?;
                            od.set_item("upgrade_meta", upg_meta)?;
                        }
                    }
                }
            } else if pc.kind == sts2_core::ChoiceKind::MonsterCurseSelect
                && o.card_id == CardId::Disintegration
            {
                let counter = cs.pending_curse_choice.unwrap_or(0);
                let base = match counter {
                    0 => 6,
                    1 => 7,
                    _ => 8,
                };
                let amt = base
                    + if rs.is_some_and(|r| r.game_mode.is_dread()) {
                        2
                    } else {
                        0
                    };
                let meta = PyDict::new(py);
                meta.set_item("disintegration_power", amt)?;
                od.set_item("meta", meta)?;
            }
            opts_detail.append(od)?;
        }
        pcd.set_item("source_pile", inferred_pile)?;
        pcd.set_item(
            "is_toasty_mittens",
            pc.kind == sts2_core::ChoiceKind::ExhaustFromHand
                && cs.player.play.is_empty()
                && matches!(pc.post_effect, Some(sts2_core::PostChoiceEffect::GainStrength(_))),
        )?;
        pcd.set_item("options", opts)?;
        pcd.set_item("options_detail", opts_detail)?;
        d.set_item("pending_choice", pcd)?;
    } else {
        d.set_item("pending_choice", py.None())?;
    }

    let enemies = PyList::empty(py);
    for (slot, &uid) in cs.enemy_uids.iter().enumerate() {
        if let Some(c) = creature_by_id(&cs.creatures, uid.0) {
            let ed = PyDict::new(py);
            ed.set_item("slot", slot)?;
            ed.set_item("enemy_slot", cs.enemy_slot(uid))?;
            ed.set_item("species", c.species.map(|m| m.python_name()))?;
            let mut poison = 0i32;
            let mut steam_eruption_amt = 0i32;
            let mut reviving = false;
            let mut has_adaptable = false;
            let mut adaptable_respawns = 0i32;
            let mut has_illusion = false;
            let mut hardened_shell_capped = false;
            let mut skittish_triggered = false;
            let ep = PyList::empty(py);
            for &puid in &c.powers {
                if let Some(p) = cs.powers.get_by_id(puid.0) {
                    if p.kind == PowerKind::Poison {
                        poison += p.amount;
                    }
                    if p.kind == PowerKind::SteamEruption {
                        steam_eruption_amt += p.amount;
                    }
                    if p.kind == PowerKind::Skittish && p.counter != 0 {
                        skittish_triggered = true;
                    }
                    if matches!(
                        p.kind,
                        PowerKind::Adaptable | PowerKind::Reattach | PowerKind::Illusion
                    ) {
                        reviving = true;
                    }
                    if p.kind == PowerKind::Adaptable {
                        has_adaptable = true;
                        adaptable_respawns = p.counter;
                    }
                    if p.kind == PowerKind::Illusion {
                        has_illusion = true;
                    }
                    if p.kind == PowerKind::HardenedShell && p.counter >= p.amount {
                        hardened_shell_capped = true;
                    }
                    ep.append((
                        p.kind.python_name(),
                        power_display_amount(cs, p),
                        power_applier_tag(cs, p),
                        p.amount,
                        p.counter,
                        p.id.get(),
                    ))?;
                }
            }
            let hp_display = if c.is_beaten_sentinel() {
                "InfiniteWithoutNumbers"
            } else if hardened_shell_capped {
                "InfiniteWithNumbers"
            } else {
                "Normal"
            };
            let show_hp = hp_display != "InfiniteWithoutNumbers" && c.max_hp < 9999;
            let alive = c.current_hp > 0;
            ed.set_item("hp", if show_hp { c.current_hp } else { -1 })?;
            ed.set_item("max_hp", if show_hp { c.max_hp } else { -1 })?;
            ed.set_item("hp_display", hp_display)?;
            ed.set_item("block", c.block)?;
            ed.set_item("alive", alive)?;
            ed.set_item("can_revive", reviving)?;
            ed.set_item("skittish_triggered", skittish_triggered)?;
            ed.set_item("powers", ep)?;
            if let Some(st) = cs.swipe_stolen.iter().find(|s| !s.reclaimed && s.thief == uid) {
                if let Some(card) = st
                    .card_uid
                    .and_then(|cuid| card_by_uid(&cs.cards, cuid))
                    .or_else(|| rs.and_then(|r| st.deck_index.and_then(|idx| r.master_deck.get(idx))))
                    .or_else(|| {
                        cs.cards
                            .iter()
                            .find(|c| c.card_id == st.card_id && c.upgraded == st.upgraded)
                    })
                {
                    let sm = live_card_pub_meta_dict(py, cs.game_version, card, false)?;
                    ed.set_item("swipe_stolen_card", sm)?;
                } else {
                    let sm = PyDict::new(py);
                    sm.set_item("card", st.card_id.to_python_name())?;
                    sm.set_item("upgraded", u8::from(st.upgraded))?;
                    sm.set_item("is_auto_play", false)?;
                    ed.set_item("swipe_stolen_card", sm)?;
                }
            }
            ed.set_item(
                "poison_next_turn",
                poison_damage_next_turn(cs, CreatureRef::Enemy(uid), poison, player_accel),
            )?;
            ed.set_item("stuck_arrows", sts2_core::fool::arrows_in(cs, uid))?;
            if c.species == Some(MonsterKind::Aeonglass) {
                ed.set_item(
                    "wither_upgrade_count",
                    c.ai.as_ref().map_or(0, |ai| ai.counter().max(0)),
                )?;
            }
            if let Some(intent) = c.intent {
                ed.set_item("intent", intent_dict(py, cs, uid, intent, 0, 0)?)?;
            } else {
                ed.set_item("intent", py.None())?;
            }

            let intent_performed = cs.pending_enemy_exec_resume.as_ref().is_some_and(|p| {
                p.acting[..p.next_index.min(p.acting.len())]
                    .iter()
                    .any(|&(u, _)| u == uid)
            });
            ed.set_item("intent_performed", intent_performed)?;

            let ts_respawn_corpse =
                !alive && c.species == Some(MonsterKind::TestSubject) && has_adaptable;
            let illusion_corpse = !alive && has_illusion;

            let intents_list = PyList::empty(py);
            if alive || reviving {
                if ts_respawn_corpse {
                    if let Some(MonsterState::Move(mv)) =
                        c.ai.as_ref().and_then(|ai| ai.states.get("RESPAWN"))
                    {
                        for &it in &mv.intents {
                            intents_list.append(intent_dict(py, cs, uid, it, 0, 0)?)?;
                        }
                    } else if let Some(intent) = c.intent {
                        intents_list.append(intent_dict(py, cs, uid, intent, 0, 0)?)?;
                    }
                } else if let Some(mv) = c.ai.as_ref().and_then(|ai| ai.current_move_opt()) {
                    if !mv.intents.is_empty() && mv.intents.first().copied() == c.intent {
                        for &it in &mv.intents {
                            intents_list.append(intent_dict(py, cs, uid, it, 0, 0)?)?;
                        }
                        append_thieving_hopper_debuff_intent(
                            py,
                            &intents_list,
                            c.species,
                            mv.id,
                        )?;
                    } else if let Some(intent) = c.intent {
                        intents_list.append(intent_dict(py, cs, uid, intent, 0, 0)?)?;
                    }
                } else if let Some(intent) = c.intent {
                    intents_list.append(intent_dict(py, cs, uid, intent, 0, 0)?)?;
                }
            }
            ed.set_item("intents", intents_list)?;

            if alive || reviving {
                if let Some(ai) = c.ai.as_ref() {
                    let (shown_ord, shown_id, is_adhoc, fc) = build_enemy_forecast(
                        py,
                        cs,
                        uid,
                        c.species,
                        steam_eruption_amt,
                        ai,
                        ts_respawn_corpse,
                        adaptable_respawns,
                        illusion_corpse,
                    )?;
                    ed.set_item("shown_move_ord", shown_ord)?;
                    ed.set_item("shown_move_id", shown_id)?;
                    ed.set_item("is_adhoc_move", is_adhoc)?;
                    ed.set_item("forecast", fc)?;
                } else {
                    ed.set_item("shown_move_ord", -1)?;
                    ed.set_item("shown_move_id", py.None())?;
                    ed.set_item("is_adhoc_move", false)?;
                    ed.set_item("forecast", PyList::empty(py))?;
                }
            } else {
                ed.set_item("shown_move_ord", -1)?;
                ed.set_item("shown_move_id", py.None())?;
                ed.set_item("is_adhoc_move", false)?;
                ed.set_item("forecast", PyList::empty(py))?;
            }

            enemies.append(ed)?;
        }
    }
    d.set_item("enemies", enemies)?;
    Ok(d)
}

fn summarize_combat_afterstate(
    action_idx: usize,
    res: &'static str,
    next: &CombatState,
    is_stochastic: bool,
    rng_delta: u32,
) -> AfterstateSummary {
    let mut total_enemy_hp = 0i32;
    let mut alive_enemies = 0u8;
    for &uid in &next.enemy_uids {
        if let Some(c) = creature_by_id(&next.creatures, uid.0) {
            if c.current_hp > 0 && !c.is_beaten_sentinel() {
                total_enemy_hp += c.current_hp;
                alive_enemies = alive_enemies.saturating_add(1);
            }
        }
    }
    AfterstateSummary {
        action_idx,
        is_stochastic,
        rng_delta,
        step_result: res,
        is_over: next.is_over,
        player_won: next.player_won,
        player_hp: next.player.current_hp,
        player_block: next.player.block,
        energy: next.player.energy,
        stars: next.player.stars,
        hand_len: next.player.hand.len(),
        draw_len: next.player.draw.len(),
        discard_len: next.player.discard.len(),
        exhaust_len: next.player.exhaust.len(),
        total_enemy_hp,
        alive_enemies,
        pending_choice: next.pending_choice.is_some(),
    }
}

/// Evaluates all legal 1-step blindfolded afterstates in pure Rust without holding the GIL.
pub fn peek_combat_afterstates_rust(
    cs: &CombatState,
    actions: &[RunAction],
    blindfold_seed: u64,
) -> Vec<AfterstateSummary> {
    let mut base = cs.clone();
    blindfold::blindfold_root(&mut base, blindfold_seed);
    let pre_combat_rng = base.rng.counter();
    let pre_run_rng = base.run_rng.combat_counter_fingerprint();

    let mut out = Vec::with_capacity(actions.len());
    for (idx, &ra) in actions.iter().enumerate() {
        let Some(act) = run_action_to_combat_action(ra) else {
            out.push(summarize_combat_afterstate(idx, "SkippedNonCombat", &base, false, 0));
            continue;
        };
        let mut next = base.clone();
        let res = sts2_core::apply(&mut next, act);
        let post_combat_rng = next.rng.counter();
        let post_run_rng = next.run_rng.combat_counter_fingerprint();

        let mut rng_delta = post_combat_rng.saturating_sub(pre_combat_rng);
        for (a, b) in post_run_rng.iter().zip(pre_run_rng.iter()) {
            rng_delta = rng_delta.saturating_add(a.saturating_sub(*b));
        }
        let is_stochastic = rng_delta > 0;
        out.push(summarize_combat_afterstate(
            idx,
            step_result_str(res),
            &next,
            is_stochastic,
            rng_delta,
        ));
    }
    out
}

/// Evaluates all legal 1-step blindfolded afterstates and materializes Python dicts (with optional full snapshots).
pub fn peek_combat_afterstates_py<'py>(
    py: Python<'py>,
    cs: &CombatState,
    actions: &[RunAction],
    blindfold_seed: u64,
    full_snapshot: bool,
) -> PyResult<Vec<Py<PyDict>>> {
    let mut base = cs.clone();
    blindfold::blindfold_root(&mut base, blindfold_seed);
    let pre_combat_rng = base.rng.counter();
    let pre_run_rng = base.run_rng.combat_counter_fingerprint();

    let mut out = Vec::with_capacity(actions.len());
    for (idx, &ra) in actions.iter().enumerate() {
        let d = PyDict::new(py);
        let Some(act) = run_action_to_combat_action(ra) else {
            let s = summarize_combat_afterstate(idx, "SkippedNonCombat", &base, false, 0);
            write_summary_dict(&d, &s)?;
            if full_snapshot {
                d.set_item("snapshot", combat_snapshot_dict(py, None, &base)?)?;
            }
            out.push(d.unbind());
            continue;
        };
        let mut next = base.clone();
        let res = sts2_core::apply(&mut next, act);
        let post_combat_rng = next.rng.counter();
        let post_run_rng = next.run_rng.combat_counter_fingerprint();
        let mut rng_delta = post_combat_rng.saturating_sub(pre_combat_rng);
        for (a, b) in post_run_rng.iter().zip(pre_run_rng.iter()) {
            rng_delta = rng_delta.saturating_add(a.saturating_sub(*b));
        }
        let s = summarize_combat_afterstate(
            idx,
            step_result_str(res),
            &next,
            rng_delta > 0,
            rng_delta,
        );
        write_summary_dict(&d, &s)?;
        if full_snapshot {
            d.set_item("snapshot", combat_snapshot_dict(py, None, &next)?)?;
        }
        out.push(d.unbind());
    }
    Ok(out)
}

fn write_summary_dict<'py>(d: &Bound<'py, PyDict>, s: &AfterstateSummary) -> PyResult<()> {
    d.set_item("action_idx", s.action_idx)?;
    d.set_item("is_stochastic", s.is_stochastic)?;
    d.set_item("rng_delta", s.rng_delta)?;
    d.set_item("step_result", s.step_result)?;
    d.set_item("is_over", s.is_over)?;
    d.set_item("player_won", s.player_won)?;
    d.set_item("player_hp", s.player_hp)?;
    d.set_item("player_block", s.player_block)?;
    d.set_item("energy", s.energy)?;
    d.set_item("stars", s.stars)?;
    d.set_item("hand_len", s.hand_len)?;
    d.set_item("draw_len", s.draw_len)?;
    d.set_item("discard_len", s.discard_len)?;
    d.set_item("exhaust_len", s.exhaust_len)?;
    d.set_item("total_enemy_hp", s.total_enemy_hp)?;
    d.set_item("alive_enemies", s.alive_enemies)?;
    d.set_item("pending_choice", s.pending_choice)?;
    Ok(())
}
