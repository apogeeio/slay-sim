mod actions;
mod afterstate;

use std::sync::OnceLock;
use std::time::Instant;

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

use sts2_core::act_selection::ActVariant;
use sts2_core::potions::CharacterId;
use sts2_core::run_manager::{ActionResult, Phase, RunAction, RunManager};
use sts2_core::runstate::RoomType;
use sts2_core::{canonicalize_seed, GameMode, GameVersion};

use actions::{map_point_type_str, phase_str, run_action_to_dict};
use afterstate::{
    combat_snapshot_dict, peek_combat_afterstates_py, peek_combat_afterstates_rust,
};

static INIT_DISPATCH: OnceLock<()> = OnceLock::new();

fn ensure_engine_installed() {
    INIT_DISPATCH.get_or_init(|| {
        sts2_content::cards::dispatch::install_default_registry();
        sts2_content::relics::dispatch::ensure_installed();
        sts2_content::potions::dispatch::ensure_installed();
    });
}

fn parse_character(name: &str) -> PyResult<CharacterId> {
    match name.trim().to_ascii_uppercase().as_str() {
        "IRONCLAD" => Ok(CharacterId::Ironclad),
        "SILENT" => Ok(CharacterId::Silent),
        "DEFECT" => Ok(CharacterId::Defect),
        "REGENT" => Ok(CharacterId::Regent),
        "NECROBINDER" => Ok(CharacterId::Necrobinder),
        "FOOL" => Ok(CharacterId::Fool),
        other => Err(PyValueError::new_err(format!("Unknown character: {other}"))),
    }
}

fn character_name(c: CharacterId) -> &'static str {
    match c {
        CharacterId::Ironclad => "IRONCLAD",
        CharacterId::Silent => "SILENT",
        CharacterId::Defect => "DEFECT",
        CharacterId::Regent => "REGENT",
        CharacterId::Necrobinder => "NECROBINDER",
        CharacterId::Fool => "FOOL",
    }
}

fn parse_game_mode(name: &str) -> PyResult<GameMode> {
    match name.trim().to_ascii_lowercase().as_str() {
        "standard" => Ok(GameMode::Standard),
        "dread" => Ok(GameMode::Dread),
        "blitz" => Ok(GameMode::Blitz),
        other => Err(PyValueError::new_err(format!("Unknown game_mode: {other}"))),
    }
}

fn build_run_manager(
    seed: &str,
    character: CharacterId,
    ascension: u8,
    game_mode: GameMode,
    parity_mode: bool,
) -> RunManager {
    ensure_engine_installed();
    let canon = canonicalize_seed(seed);
    let master = GameVersion::V0_114_0.run_seed_hash(&canon);
    let mut rm = sts2_content::run_callbacks::new_run_manager_for_character_with_ascension(
        master as i32,
        character,
        ascension,
    )
    .with_game_version(GameVersion::V0_114_0)
    .with_game_mode(game_mode)
    .with_run_seed(master)
    .with_neow_start();

    rm.run_state.wongo_points = sts2_core::runstate::wongo_points_for_seed(&canon);
    rm.run_state.set_agent_decisions();
    rm.run_state.interactive_potion_swap = true;
    if parity_mode {
        rm.run_state.ooc_potion_actions = true;
        rm.run_state.deck_select_screens = true;
        rm.run_state.reward_screen = true;
        rm.run_state.card_reward_reroll = true;
        rm.run_state.withhold_abandon_run_options = false;
        rm.run_state.offer_lethal_event_options = true;
    } else {
        rm.run_state.ooc_potion_actions = false;
        rm.run_state.deck_select_screens = false;
        rm.run_state.reward_screen = false;
    }

    let mut rm = rm.with_rolled_act1();
    sts2_content::run_callbacks::initialize_run_setup(&mut rm);
    rm
}

fn current_act_id(rm: &RunManager) -> &'static str {
    match rm.run_state.act_index {
        1 => rm.run_state.act1.id(),
        2 => ActVariant::Hive.id(),
        3 => ActVariant::Glory.id(),
        _ => "UNKNOWN",
    }
}

fn boss_encounter_id(rm: &RunManager) -> Option<&'static str> {
    if let Some(id) = rm
        .run_state
        .act_index
        .checked_sub(1)
        .and_then(|i| rm.run_state.generated_rooms.get(usize::from(i)))
        .map(|g| g.boss_id)
    {
        return Some(id);
    }
    if let Some(pin) = rm.run_state.pinned_act_boss.as_ref() {
        if rm.run_state.act_index == 1 {
            let table = sts2_content::encounters::act1_encounters(rm.run_state.act1);
            if let Some(def) = table.get(pin.encounter_index) {
                return Some(def.id);
            }
        }
        return Some(pin.display_name);
    }
    None
}

fn current_encounter_id(rm: &RunManager) -> Option<String> {
    if rm.phase() != Phase::Combat || rm.combat.is_none() {
        return None;
    }
    if let Some(req) = rm.run_state.event_combat.as_ref() {
        return Some(format!("{:?}", req.encounter));
    }
    rm.run_state
        .current_encounter_idx
        .and_then(sts2_content::encounters::by_index)
        .map(|def| def.id.to_owned())
}

fn room_type_str(rt: RoomType) -> &'static str {
    match rt {
        RoomType::Unknown => "Unknown",
        RoomType::Monster => "Monster",
        RoomType::Elite => "Elite",
        RoomType::Boss => "Boss",
        RoomType::Shop => "Shop",
        RoomType::RestSite => "RestSite",
        RoomType::Treasure => "Treasure",
        RoomType::Event => "Event",
    }
}

fn shop_card_entry_dict<'py>(
    py: Python<'py>,
    idx: usize,
    section: &'static str,
    e: &sts2_core::shop::ShopCardEntry,
    relics: &[sts2_core::relics::RelicId],
    inv: &sts2_core::shop::ShopInventory,
) -> PyResult<Bound<'py, PyDict>> {
    let cd = PyDict::new(py);
    cd.set_item("idx", idx)?;
    cd.set_item("section", section)?;
    cd.set_item("card", e.card.as_ref().map(|c| c.card_id.to_python_name()))?;
    cd.set_item(
        "upgraded",
        e.card.as_ref().map_or(0u8, |c| c.upgrade_level()),
    )?;
    let (eid, eamt) = e
        .card
        .as_ref()
        .and_then(|c| c.enchantments.first())
        .map_or((None, -1), |(en, a)| (Some(en.python_name()), a));
    cd.set_item("enchant_id", eid)?;
    cd.set_item("enchant_amount", eamt)?;
    cd.set_item("price", inv.cost(relics, e.price))?;
    cd.set_item("on_sale", e.on_sale)?;
    cd.set_item(
        "stocked",
        sts2_core::shop::is_shop_entry_available(e.price) && e.card.is_some(),
    )?;
    Ok(cd)
}

fn action_result_str(res: &ActionResult) -> &'static str {
    match res {
        ActionResult::Advanced => "Advanced",
        ActionResult::InvalidForPhase => "InvalidForPhase",
        ActionResult::NotImplemented => "NotImplemented",
        ActionResult::RunOver => "RunOver",
        ActionResult::ShopPurchaseFailed(_) => "ShopPurchaseFailed",
        ActionResult::ShopRemoveCardFailed(_) => "ShopRemoveCardFailed",
        ActionResult::InvalidTarget => "InvalidTarget",
        ActionResult::IllegalPlay => "IllegalPlay",
        _ => "Other",
    }
}

#[pyclass]
struct SimRun {
    rm: RunManager,
    cached_actions: Vec<RunAction>,
    #[pyo3(get)]
    parity_mode: bool,
    active_crystal: Option<(
        sts2_content::events::crystal_sphere::CrystalSphereMinigame,
        sts2_core::dotnet_rng::Rng,
    )>,
    crystal_actions: Vec<(
        i32,
        i32,
        sts2_content::events::crystal_sphere::CrystalSphereTool,
    )>,
}

impl SimRun {
    fn refresh_crystal_actions(&mut self) {
        use sts2_content::events::crystal_sphere::{CrystalSphereTool, GRID_SIZE};
        if let Some((ref game, _)) = self.active_crystal {
            if self.crystal_actions.is_empty() {
                for y in 0..GRID_SIZE {
                    for x in 0..GRID_SIZE {
                        if game.is_hidden(x, y) {
                            self.crystal_actions.push((x, y, CrystalSphereTool::Small));
                            self.crystal_actions.push((x, y, CrystalSphereTool::Big));
                        }
                    }
                }
            }
        }
    }
}

#[pymethods]
impl SimRun {
    #[new]
    #[pyo3(signature = (seed, character, ascension=10, game_mode="standard", parity_mode=true))]
    fn new(
        seed: &str,
        character: &str,
        ascension: u8,
        game_mode: &str,
        parity_mode: bool,
    ) -> PyResult<Self> {
        let ch = parse_character(character)?;
        let gm = parse_game_mode(game_mode)?;
        let rm = build_run_manager(seed, ch, ascension, gm, parity_mode);
        let cached_actions = rm.get_available_actions();
        Ok(Self {
            rm,
            cached_actions,
            parity_mode,
            active_crystal: None,
            crystal_actions: Vec::new(),
        })
    }

    fn phase(&self) -> &'static str {
        if self.active_crystal.is_some() {
            "Crystal"
        } else {
            phase_str(self.rm.phase())
        }
    }

    fn is_over(&self) -> bool {
        self.rm.is_over()
    }

    fn player_won(&self) -> bool {
        self.rm.run_state.player_won
    }

    fn legal_count(&mut self) -> usize {
        if self.active_crystal.is_some() {
            self.refresh_crystal_actions();
            return self.crystal_actions.len();
        }
        if self.cached_actions.is_empty() && !self.rm.is_over() {
            self.cached_actions = self.rm.get_available_actions();
        }
        self.cached_actions.len()
    }

    fn legal_actions<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Py<PyDict>>> {
        if self.active_crystal.is_some() {
            use sts2_content::events::crystal_sphere::{CrystalSphereTool, GRID_SIZE};
            self.crystal_actions.clear();
            self.refresh_crystal_actions();
            let mut out = Vec::with_capacity(self.crystal_actions.len());
            for (i, &(x, y, tool)) in self.crystal_actions.iter().enumerate() {
                let d = PyDict::new(py);
                d.set_item("index", i)?;
                d.set_item("kind", "CrystalClick")?;
                d.set_item("x", x)?;
                d.set_item("y", y)?;
                d.set_item("cell_idx", y * GRID_SIZE + x)?;
                d.set_item(
                    "tool",
                    match tool {
                        CrystalSphereTool::Small => "Small",
                        CrystalSphereTool::Big => "Big",
                    },
                )?;
                out.push(d.unbind());
            }
            return Ok(out);
        }
        self.cached_actions = self.rm.get_available_actions();
        let mut out = Vec::with_capacity(self.cached_actions.len());
        for (i, &act) in self.cached_actions.iter().enumerate() {
            out.push(run_action_to_dict(py, &self.rm, i, act)?.unbind());
        }
        Ok(out)
    }

    fn step(&mut self, action_idx: usize) -> PyResult<(&'static str, bool, bool)> {
        if self.active_crystal.is_some() {
            self.refresh_crystal_actions();
            let &(x, y, tool) = self.crystal_actions.get(action_idx).ok_or_else(|| {
                PyIndexError::new_err(format!(
                    "crystal action_idx {} out of range (len {})",
                    action_idx,
                    self.crystal_actions.len()
                ))
            })?;
            let (finished, curses) = {
                let (game, _) = self.active_crystal.as_mut().expect("checked");
                if game.tool() != tool {
                    game.set_tool(tool);
                }
                let newly = game.cell_clicked(x, y);
                let curses = newly
                    .into_iter()
                    .filter(|k| {
                        *k == sts2_content::events::crystal_sphere::CrystalSphereItemKind::Curse
                    })
                    .count();
                (game.is_finished(), curses)
            };
            for _ in 0..curses {
                sts2_content::events::crystal_sphere::add_curse_to_deck(
                    &mut self.rm.run_state,
                    sts2_core::cards::CardId::Doubt,
                );
            }
            self.crystal_actions.clear();
            if finished {
                let (game, mut rng) = self.active_crystal.take().expect("checked");
                let items = sts2_content::events::crystal_sphere::build_crystal_sphere_rewards(
                    &mut self.rm.run_state,
                    &mut rng,
                    game.revealed(),
                );
                self.rm.run_state.current_event = None;
                self.rm.run_state.event_state = Default::default();
                self.rm.open_custom_screen_rewards(items);
                self.cached_actions.clear();
            }
            return Ok((
                "Advanced",
                self.rm.is_over(),
                self.rm.run_state.player_won,
            ));
        }
        if self.cached_actions.is_empty() && !self.rm.is_over() {
            self.cached_actions = self.rm.get_available_actions();
        }
        let act = *self.cached_actions.get(action_idx).ok_or_else(|| {
            PyIndexError::new_err(format!(
                "action_idx {} out of range (len {})",
                action_idx,
                self.cached_actions.len()
            ))
        })?;
        if self.parity_mode
            && self.rm.phase() == Phase::Event
            && self.rm.run_state.current_event == Some(sts2_core::EventId::CrystalSphere)
        {
            if let RunAction::EventChoice { idx } = act {
                let (mut rng, cost) =
                    sts2_content::events::act2_hive::crystal_sphere_rng_and_cost(
                        &self.rm.run_state,
                    );
                if idx == 0 {
                    self.rm.run_state.gold = self.rm.run_state.gold.saturating_sub(cost).max(0);
                } else {
                    sts2_content::events::crystal_sphere::add_curse_to_deck(
                        &mut self.rm.run_state,
                        sts2_core::cards::CardId::Debt,
                    );
                }
                let divinations = if idx == 0 { 3 } else { 6 };
                let game = sts2_content::events::crystal_sphere::CrystalSphereMinigame::new(
                    &mut rng,
                    divinations,
                );
                self.active_crystal = Some((game, rng));
                self.cached_actions.clear();
                self.crystal_actions.clear();
                return Ok(("Advanced", false, false));
            }
        }
        let res = self.rm.take_action(act);
        self.rm.bind_pending_event();
        self.cached_actions.clear();
        Ok((
            action_result_str(&res),
            self.rm.is_over(),
            self.rm.run_state.player_won,
        ))
    }

    fn clone_sim(&self) -> Self {
        Self {
            rm: self.rm.clone(),
            cached_actions: self.cached_actions.clone(),
            parity_mode: self.parity_mode,
            active_crystal: self.active_crystal.clone(),
            crystal_actions: self.crystal_actions.clone(),
        }
    }

    fn confirm_optional_enchant(&mut self) -> PyResult<(&'static str, bool, bool)> {
        self.rm.decline_optional_deck_enchants();
        self.cached_actions.clear();
        Ok((
            self.phase(),
            self.rm.is_over(),
            self.rm.run_state.player_won,
        ))
    }

    fn architect_potion_action(&mut self, pidx: usize, use_potion: bool) -> PyResult<()> {
        use sts2_core::potions::PotionKind;
        if pidx >= self.rm.run_state.potions.len() {
            return Ok(());
        }
        let kind = self.rm.run_state.remove_potion_from_belt(pidx);
        if use_potion {
            let rs = &mut self.rm.run_state;
            match kind {
                PotionKind::BloodPotion => {
                    let _ = rs.heal(rs.max_hp.saturating_mul(20) / 100);
                }
                PotionKind::Ambergris => {
                    let _ = rs.heal(rs.max_hp.saturating_mul(50) / 100);
                }
                PotionKind::FruitJuice => rs.gain_max_hp(5),
                PotionKind::EntropicBrew => {
                    while rs.potions.len() < rs.potion_belt_cap() {
                        let ch = rs.character_id;
                        let rolled = sts2_content::potions::all::create_random_potions_out_of_combat(
                            rs.rng.non_combat_or_combat_potion(),
                            ch,
                            1,
                        )
                        .into_iter()
                        .next();
                        let Some(rolled) = rolled else {
                            break;
                        };
                        if !sts2_core::run_effects::dispatch_should_procure_potion(rs)
                            || !rs.add_potion_to_belt(rolled)
                        {
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
        self.cached_actions.clear();
        Ok(())
    }

    #[pyo3(signature = (blindfold_seed=0, full_snapshot=false))]
    fn peek_afterstates<'py>(
        &mut self,
        py: Python<'py>,
        blindfold_seed: u64,
        full_snapshot: bool,
    ) -> PyResult<Vec<Py<PyDict>>> {
        let Some(cs) = self.rm.combat.as_ref() else {
            return Ok(Vec::new());
        };
        if self.cached_actions.is_empty() && !self.rm.is_over() {
            self.cached_actions = self.rm.get_available_actions();
        }
        peek_combat_afterstates_py(py, cs, &self.cached_actions, blindfold_seed, full_snapshot)
    }

    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let rs = &self.rm.run_state;
        let d = PyDict::new(py);
        d.set_item("seed_hash", rs.rng.wire_seed())?;
        d.set_item("phase", self.phase())?;
        d.set_item("is_over", self.rm.is_over())?;
        d.set_item("player_won", rs.player_won)?;
        d.set_item("act_index", rs.act_index)?;
        d.set_item("act_id", current_act_id(&self.rm))?;
        let pending_ancient = self.rm.pending_ancient_entry();
        d.set_item("total_floor", rs.total_floor)?;
        d.set_item("act_floor", rs.act_floor)?;
        d.set_item("pending_ancient_entry", pending_ancient)?;
        d.set_item("reward_screen_terminal", self.rm.reward_screen_terminal())?;
        d.set_item(
            "game_floor",
            if pending_ancient {
                rs.game_floor() - 1
            } else {
                rs.game_floor()
            },
        )?;
        d.set_item(
            "act_floor_c",
            if pending_ancient {
                0
            } else {
                rs.act_floor.max(1)
            },
        )?;
        d.set_item("potion_slots", rs.max_potion_slots)?;
        d.set_item("potion_slot_indices", &rs.potion_slot_indices)?;
        d.set_item("visited", rs.visited_map_coords.iter().map(|c| (c.row, c.col)).collect::<Vec<_>>())?;
        d.set_item("hp", rs.current_hp)?;
        d.set_item("max_hp", rs.max_hp)?;
        let active_cs = if self.rm.phase() == Phase::Combat {
            self.rm.combat.as_ref()
        } else {
            None
        };
        let live_gold = active_cs.map_or(rs.gold, |cs| cs.gold);
        d.set_item("gold", live_gold)?;
        d.set_item("card_shop_removals_used", rs.card_shop_removals_used)?;
        let active_relics_for_price = rs.active_relics();
        let next_rem_base =
            sts2_core::shop::card_removal_cost(rs.card_shop_removals_used, rs.shop_ascension());
        d.set_item(
            "next_removal_price",
            sts2_core::shop::merchant_price_with_modifiers(&active_relics_for_price, next_rem_base),
        )?;
        let prev_rem_base = sts2_core::shop::card_removal_cost(
            rs.card_shop_removals_used.saturating_sub(1),
            rs.shop_ascension(),
        );
        d.set_item(
            "prev_removal_price",
            sts2_core::shop::merchant_price_with_modifiers(&active_relics_for_price, prev_rem_base),
        )?;
        let uodds = &rs.unknown_map_point_odds.current;
        let umon = f64::from(
            uodds
                .get(&RoomType::Monster)
                .copied()
                .unwrap_or(sts2_core::unknown_room_odds::BASE_MONSTER),
        );
        let ueli = f64::from(
            uodds
                .get(&RoomType::Elite)
                .copied()
                .unwrap_or(sts2_core::unknown_room_odds::BASE_ELITE),
        );
        let utre = f64::from(
            uodds
                .get(&RoomType::Treasure)
                .copied()
                .unwrap_or(sts2_core::unknown_room_odds::BASE_TREASURE),
        );
        let ushp = f64::from(
            uodds
                .get(&RoomType::Shop)
                .copied()
                .unwrap_or(sts2_core::unknown_room_odds::BASE_SHOP),
        );
        d.set_item("unknown_odds", (umon, ueli, utre, ushp))?;
        d.set_item("dowsing_strips_fights", rs.dowsing_strips_fights())?;
        d.set_item("act_weak_pool_len", if rs.act_index == 1 { 3i32 } else { 2i32 })?;

        let relics: Vec<&'static str> = rs.relics.iter().map(|r| r.to_python_name()).collect();
        d.set_item("relics", relics)?;
        d.set_item("wuppy_max_hp", rs.wuppy_max_hp())?;
        let relic_states = PyList::empty(py);
        for &rid in &rs.relics {
            let combat_rel = active_cs.and_then(|cs| {
                rid.to_relic_kind()
                    .and_then(|k| cs.relics.iter().find(|r| r.kind == k))
            });
            let disp = match (active_cs, combat_rel) {
                (Some(cs), Some(r)) => sts2_core::relic_status::run_combat_relic_display(rs, cs, r),
                _ => sts2_core::relic_status::run_relic_display(rs, rid),
            };
            let is_wax = rs.wax_relics.contains(&rid);
            let is_melted =
                rs.melted_relics.contains(&rid) || combat_rel.is_some_and(|r| r.is_melted);
            let raw_ctr = if rid == sts2_core::RelicId::WingedBoots {
                i32::try_from(
                    sts2_core::runstate::RunState::WINGED_BOOTS_MAX_USES
                        .saturating_sub(rs.winged_boots_off_path_used),
                )
                .unwrap_or(0)
            } else {
                combat_rel.map_or_else(
                    || {
                        rs.relic_counters.get(&rid).copied().unwrap_or_else(|| {
                            rid.to_relic_kind()
                                .map_or(0, sts2_core::RelicKind::initial_counter)
                        })
                    },
                    |r| r.counter,
                )
            };
            let is_used_up = crate::afterstate::relic_is_used_up(rs, rid, raw_ctr);
            let armed = crate::afterstate::relic_trigger_armed(
                active_cs.is_some(),
                combat_rel,
                rs,
                rid,
            );
            relic_states.append((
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
        d.set_item("relic_states", relic_states)?;
        let pt_stored = PyList::empty(py);
        for c in &rs.paels_tooth_stored {
            let (eid, eamt) = c
                .enchantments
                .first()
                .map_or((None, -1), |(e, a)| (Some(e.python_name()), a));
            pt_stored.append((c.card_id.to_python_name(), c.upgrade_level(), eid, eamt))?;
        }
        d.set_item("paels_tooth_stored", pt_stored)?;

        let potions: Vec<&'static str> = rs.potions.iter().map(|p| p.python_name()).collect();
        d.set_item("potions", potions)?;
        d.set_item(
            "spoils_quest_coord",
            rs.spoils_quest_coord.map(|m| (m.row, m.col)),
        )?;
        let fur_coat_coords: Vec<(i32, i32)> = rs
            .current_act_map
            .as_ref()
            .map(|m| {
                m.marked_coords_for(sts2_core::RelicId::FurCoat)
                    .into_iter()
                    .map(|c| (c.row, c.col))
                    .collect()
            })
            .unwrap_or_default();
        d.set_item("fur_coat_coords", fur_coat_coords)?;

        let deck = PyList::empty(py);
        let deck_detailed = PyList::empty(py);
        let deck_meta = PyList::empty(py);
        for c in &rs.master_deck {
            let up = c.upgrade_level();
            deck.append((c.card_id.to_python_name(), up))?;
            let (eid, eamt) = c
                .enchantments
                .first()
                .map_or((None, -1), |(e, a)| (Some(e.python_name()), a));
            let replay =
                c.base_replay_count.max(0) + sts2_core::enchantment_hooks::enchant_play_count_bonus(c);
            deck_detailed.append((c.card_id.to_python_name(), up, eid, eamt, replay))?;
            deck_meta.append(afterstate::deck_card_meta_dict(py, rs.game_version, c)?)?;
        }
        d.set_item("deck", deck)?;
        d.set_item("deck_detailed", deck_detailed)?;
        d.set_item("deck_meta", deck_meta)?;

        d.set_item("boss_encounter", boss_encounter_id(&self.rm))?;
        let gen_rooms = rs
            .act_index
            .checked_sub(1)
            .and_then(|i| rs.generated_rooms.get(usize::from(i)));
        d.set_item("second_boss_encounter", gen_rooms.and_then(|g| g.second_boss_id))?;
        let ancient_event = gen_rooms
            .and_then(|g| g.ancient)
            .map(|a| a.entry())
            .or_else(|| (rs.act_index == 1).then_some("NEOW"));
        d.set_item("ancient_event", ancient_event)?;
        d.set_item("dusty_tome_card", rs.dusty_tome_setup_card.map(|c| c.to_python_name()))?;
        d.set_item("current_encounter", current_encounter_id(&self.rm))?;
        let last_encounter = rs
            .current_encounter_idx
            .and_then(sts2_content::encounters::by_index)
            .map(|def| def.id);
        d.set_item("last_encounter", last_encounter)?;
        d.set_item("current_event", rs.current_event.map(|e| e.python_name()))?;
        d.set_item("event_page", rs.event_state.page)?;
        d.set_item("event_scratch", &rs.event_state.scratch)?;
        if rs.current_event == Some(sts2_core::EventId::SlipperyBridge) {
            d.set_item(
                "slippery_bridge_deck_idx",
                sts2_content::events::act2_hive_wave_b::slippery_bridge_preview_idx(rs),
            )?;
        }
        if rs.current_event == Some(sts2_core::EventId::ThermaeNonupeipe) {
            d.set_item(
                "thermae_drink_relic",
                sts2_content::events::v0113::thermae_drink_relic(rs).to_python_name(),
            )?;
        }

        let arch_dialogues: u8 = match rs.character_id {
            CharacterId::Silent => 0,
            CharacterId::Necrobinder => 1,
            CharacterId::Defect | CharacterId::Regent | CharacterId::Fool | CharacterId::Ironclad => 2,
        };
        d.set_item("architect_dialogue_count", arch_dialogues)?;

        if let Some((ref game, _)) = self.active_crystal {
            use sts2_content::events::crystal_sphere::{
                CrystalSphereItemKind, CrystalSphereTool, GRID_SIZE,
            };
            let cd = PyDict::new(py);
            cd.set_item("divinations", game.divinations())?;
            cd.set_item(
                "tool",
                match game.tool() {
                    CrystalSphereTool::Small => "Small",
                    CrystalSphereTool::Big => "Big",
                },
            )?;
            let cells = PyList::empty(py);
            let mut exposed: Vec<usize> = Vec::new();
            for y in 0..GRID_SIZE {
                for x in 0..GRID_SIZE {
                    if game.is_hidden(x, y) {
                        cells.append((x, y, true, None::<&str>, -1i32, -1i32))?;
                    } else if let Some(raw_idx) = game.item_at(x, y) {
                        let exp_idx = if let Some(p) = exposed.iter().position(|&v| v == raw_idx) {
                            p
                        } else {
                            exposed.push(raw_idx);
                            exposed.len() - 1
                        };
                        let kind = game.items()[raw_idx].kind;
                        let t_str = match kind {
                            CrystalSphereItemKind::CardReward(_) => "CardReward",
                            CrystalSphereItemKind::Curse => "Curse",
                            CrystalSphereItemKind::Gold { .. } => "Gold",
                            CrystalSphereItemKind::Potion(_) => "Potion",
                            CrystalSphereItemKind::Relic => "Relic",
                        };
                        let is_good = if kind == CrystalSphereItemKind::Curse {
                            0i32
                        } else {
                            1i32
                        };
                        cells.append((x, y, false, Some(t_str), is_good, exp_idx as i32))?;
                    } else {
                        cells.append((x, y, false, Some(""), -1i32, -1i32))?;
                    }
                }
            }
            cd.set_item("cells", cells)?;
            d.set_item("crystal", cd)?;
        } else {
            d.set_item("crystal", py.None())?;
        }

        if let Some(room) = rs.current_room.as_ref() {
            let rd = PyDict::new(py);
            rd.set_item("room_type", room_type_str(room.room_type))?;
            rd.set_item("map_coord", room.map_coord.map(|c| (c.row, c.col)))?;
            d.set_item("current_room", rd)?;
        } else {
            d.set_item("current_room", py.None())?;
        }

        if let Some(opts) = sts2_content::events::dispatch::present(rs) {
            let eopts = PyList::empty(py);
            for o in opts {
                let will_kill = sts2_content::events::dispatch::option_will_kill_player(rs, &o);
                let od = PyDict::new(py);
                od.set_item("option_id", o.option_id)?;
                od.set_item("loc_key", o.loc_key)?;
                od.set_item("label", o.label)?;
                od.set_item("description", o.description)?;
                od.set_item("enabled", o.enabled)?;
                od.set_item("will_kill_player", will_kill)?;
                let ev_int = PyList::empty(py);
                let ev_txt = PyList::empty(py);
                for (vk, vv) in &o.vars {
                    match vv {
                        sts2_core::events::EventVar::Int(n) => ev_int.append((*vk, *n))?,
                        sts2_core::events::EventVar::Text(s) => ev_txt.append((*vk, s.as_str()))?,
                    }
                }
                od.set_item("vars", ev_int)?;
                od.set_item("text_vars", ev_txt)?;
                eopts.append(od)?;
            }
            d.set_item("event_options", eopts)?;
        }

        if let Some(map) = rs.current_act_map.as_ref() {
            let nodes = PyList::empty(py);
            let edges = PyList::empty(py);
            for (&coord, &pidx) in &map.grid {
                let pt = map.point(pidx);
                nodes.append((coord.row, coord.col, map_point_type_str(pt.point_type)))?;
                for &child in &pt.children {
                    let dest = map.point(child).coord;
                    edges.append(((coord.row, coord.col), (dest.row, dest.col)))?;
                }
            }
            d.set_item("map_edges", edges)?;
            d.set_item("map_nodes", nodes)?;
            let max_row = map.grid.keys().map(|c| c.row).max().unwrap_or(-1);
            d.set_item("map_rows", max_row + 1)?;
            d.set_item(
                "map_start_coord",
                map.start.map(|idx| {
                    let c = map.point(idx).coord;
                    (c.row, c.col)
                }),
            )?;
        }

        let card_rewards = PyList::empty(py);
        let flags = self.rm.card_reward_upgraded_flags();
        for (i, cid) in self.rm.card_reward_options().iter().enumerate() {
            card_rewards.append((cid.to_python_name(), flags.get(i).copied().unwrap_or(false)))?;
        }
        d.set_item("card_rewards", card_rewards)?;
        d.set_item("card_reward_can_skip", self.rm.card_offer_can_skip())?;
        d.set_item("card_offer_choose_screen", self.rm.card_offer_choose_screen())?;
        let cr_enchants = PyList::empty(py);
        for enc in self.rm.card_reward_enchantments() {
            if let Some((e, a)) = enc.first() {
                cr_enchants.append((e.python_name(), a))?;
            } else {
                cr_enchants.append(py.None())?;
            }
        }
        d.set_item("card_reward_enchantments", cr_enchants)?;
        if let Some(bundles) = self.rm.card_reward_bundles() {
            let bl = PyList::empty(py);
            for b in bundles {
                let names: Vec<&'static str> = b.iter().map(|c| c.to_python_name()).collect();
                bl.append(names)?;
            }
            d.set_item("card_reward_bundles", bl)?;
        } else {
            d.set_item("card_reward_bundles", py.None())?;
        }

        let rest_opts = PyList::empty(py);
        for (i, o) in rs.rest_site_options().iter().enumerate() {
            let od = PyDict::new(py);
            od.set_item("idx", i)?;
            od.set_item("option_id", o.option_id())?;
            od.set_item("enabled", o.enabled())?;
            rest_opts.append(od)?;
        }
        d.set_item("rest_options", rest_opts)?;
        d.set_item("rest_site_taken", rs.rest_site_taken.len())?;

        if let Some(inv) = self.rm.shop_inventory() {
            let active_r = rs.active_relics();
            let sd = PyDict::new(py);
            sd.set_item("fake_merchant", inv.fake_merchant)?;
            sd.set_item("removal_cost", inv.cost(&active_r, inv.removal_cost))?;
            sd.set_item("removal_used", inv.removal_used)?;

            let scards = PyList::empty(py);
            for (i, e) in inv.cards.iter().enumerate() {
                scards.append(shop_card_entry_dict(py, i, "CHARACTER_CARD", e, &active_r, inv)?)?;
            }
            sd.set_item("cards", scards)?;

            let sccards = PyList::empty(py);
            let base_idx = inv.cards.len();
            for (i, e) in inv.colorless_cards.iter().enumerate() {
                sccards.append(shop_card_entry_dict(
                    py,
                    base_idx + i,
                    "COLORLESS_CARD",
                    e,
                    &active_r,
                    inv,
                )?)?;
            }
            sd.set_item("colorless_cards", sccards)?;

            let srelics = PyList::empty(py);
            for (i, e) in inv.relics.iter().enumerate() {
                let rd = PyDict::new(py);
                rd.set_item("idx", i)?;
                rd.set_item("relic", e.relic_id.map(|r| r.to_python_name()))?;
                rd.set_item("price", inv.cost(&active_r, e.price))?;
                rd.set_item(
                    "stocked",
                    sts2_core::shop::is_shop_entry_available(e.price) && e.relic_id.is_some(),
                )?;
                srelics.append(rd)?;
            }
            sd.set_item("relics", srelics)?;

            let spotions = PyList::empty(py);
            for (i, e) in inv.potions.iter().enumerate() {
                let pd = PyDict::new(py);
                pd.set_item("idx", i)?;
                pd.set_item("potion", e.potion_kind.map(|p| p.python_name()))?;
                pd.set_item("price", inv.cost(&active_r, e.price))?;
                pd.set_item(
                    "stocked",
                    sts2_core::shop::is_shop_entry_available(e.price) && e.potion_kind.is_some(),
                )?;
                spotions.append(pd)?;
            }
            sd.set_item("potions", spotions)?;
            d.set_item("shop", sd)?;
        } else {
            d.set_item("shop", py.None())?;
        }
        d.set_item(
            "pending_shop_relic_entry",
            self.rm
                .pending_shop_relic_entry()
                .map(|(i, r, p)| (i, r.to_python_name(), p)),
        )?;

        let ds = PyDict::new(py);
        ds.set_item("cancelable", self.rm.deck_select_cancelable())?;
        ds.set_item("manual_confirm", rs.deck_pick_manual_confirm)?;
        ds.set_item("picked", self.rm.deck_select_picked().to_vec())?;
        ds.set_item("picked_kind", self.rm.deck_select_picked_kind())?;
        let mut picked_deck = self.rm.deck_select_picked_deck_indices();
        if let Some(claws) = &rs.pending_claws_selection {
            for &ci in &claws.selected {
                if let Some(&(didx, _)) = claws.candidates.get(ci) {
                    picked_deck.push(didx);
                }
            }
        }
        ds.set_item("picked_deck_indices", picked_deck)?;
        ds.set_item(
            "pending_enchant",
            rs.pending_deck_enchants
                .first()
                .map(|e| (e.enchantment.python_name(), e.amount, e.optional)),
        )?;
        ds.set_item(
            "pending_enchant_count",
            rs.pending_deck_enchants.first().map_or(0usize, |front| {
                rs.pending_deck_enchants
                    .iter()
                    .take_while(|e| *e == front)
                    .count()
            }),
        )?;
        ds.set_item(
            "pending_grant",
            rs.pending_card_grants.first().map(|g| (g.min_pick, g.pick)),
        )?;
        ds.set_item("pending_removals", rs.pending_deck_removals)?;
        ds.set_item("pending_upgrades", rs.pending_deck_upgrades)?;
        ds.set_item("pending_transforms", rs.pending_deck_transforms.len())?;
        ds.set_item("claws_open", rs.pending_claws_selection.is_some())?;
        ds.set_item(
            "claws_picked",
            rs.pending_claws_selection
                .as_ref()
                .map_or(0, |c| c.selected.len()),
        )?;
        ds.set_item(
            "claws_max",
            rs.pending_claws_selection
                .as_ref()
                .map_or(0, |c| c.max_count),
        )?;
        d.set_item("deck_select", ds)?;

        let boss_relics: Vec<&'static str> = self
            .rm
            .boss_relic_options()
            .iter()
            .map(|r| r.to_python_name())
            .collect();
        d.set_item("boss_relic_options", boss_relics)?;
        if self
            .rm
            .boss_relic_options()
            .contains(&sts2_core::RelicId::SeaGlass)
            || rs.relics.contains(&sts2_core::RelicId::SeaGlass)
        {
            d.set_item(
                "sea_glass_character",
                character_name(rs.sea_glass_character()),
            )?;
        }

        if let Some(screen) = self.rm.reward_screen() {
            let sr = PyList::empty(py);
            for e in screen {
                let ed = PyDict::new(py);
                ed.set_item("index", e.index)?;
                match &e.reward {
                    sts2_core::runstate::ScreenReward::Gold(amt) => {
                        ed.set_item("kind", "gold")?;
                        ed.set_item("amount", *amt)?;
                    }
                    sts2_core::runstate::ScreenReward::Potion(p) => {
                        ed.set_item("kind", "potion")?;
                        ed.set_item("potion", p.python_name())?;
                    }
                    sts2_core::runstate::ScreenReward::Relic { relic, is_wax } => {
                        ed.set_item("kind", "relic")?;
                        ed.set_item("relic", relic.to_python_name())?;
                        ed.set_item("is_wax", *is_wax)?;
                    }
                    sts2_core::runstate::ScreenReward::ChestRelic(relic) => {
                        ed.set_item("kind", "chest_relic")?;
                        ed.set_item("relic", relic.to_python_name())?;
                    }
                    sts2_core::runstate::ScreenReward::SpecialCard(c) => {
                        ed.set_item("kind", "special_card")?;
                        ed.set_item("card", c.card_id.to_python_name())?;
                        ed.set_item("upgraded", c.upgrade_level())?;
                        if let Some((eid, eamt)) = c.enchantments.first() {
                            ed.set_item("enchant_id", eid.python_name())?;
                            ed.set_item("enchant_amount", eamt)?;
                        }
                        let replay = c.base_replay_count.max(0)
                            + sts2_core::enchantment_hooks::enchant_play_count_bonus(c);
                        if replay > 0 {
                            ed.set_item("replay_count", replay)?;
                        }
                    }
                    sts2_core::runstate::ScreenReward::Card(cr) => {
                        ed.set_item("kind", "card")?;
                        let opts: Vec<&'static str> =
                            cr.options.iter().map(|c| c.to_python_name()).collect();
                        ed.set_item("options", opts)?;
                    }
                    sts2_core::runstate::ScreenReward::CardRemoval(cnt) => {
                        ed.set_item("kind", "card_removal")?;
                        ed.set_item("count", *cnt)?;
                    }
                }
                sr.append(ed)?;
            }
            d.set_item("reward_screen", sr)?;
        }
        d.set_item("reward_card_entry_index", self.rm.reward_card_entry_index())?;
        d.set_item(
            "reward_removal_entry_index",
            self.rm.reward_removal_open().map(|e| e.index),
        )?;

        if let Some(cs) = self.rm.combat.as_ref() {
            if self.rm.phase() == Phase::Combat {
                d.set_item("combat", combat_snapshot_dict(py, Some(rs), cs)?)?;
            } else {
                d.set_item("combat", py.None())?;
            }
        } else {
            d.set_item("combat", py.None())?;
        }

        Ok(d.unbind())
    }
}

#[inline]
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[pyclass]
struct VecSim {
    envs: Vec<RunManager>,
    action_bufs: Vec<Vec<RunAction>>,
    parity_mode: bool,
}

#[pymethods]
impl VecSim {
    #[new]
    #[pyo3(signature = (seeds, characters, ascension=10, game_mode="standard", parity_mode=false))]
    fn new(
        seeds: Vec<String>,
        characters: Vec<String>,
        ascension: u8,
        game_mode: &str,
        parity_mode: bool,
    ) -> PyResult<Self> {
        if seeds.len() != characters.len() {
            return Err(PyValueError::new_err(
                "seeds and characters must have the same length",
            ));
        }
        let gm = parse_game_mode(game_mode)?;
        let parsed_chars: Vec<CharacterId> = characters
            .iter()
            .map(|c| parse_character(c))
            .collect::<PyResult<Vec<_>>>()?;

        let envs: Vec<RunManager> = seeds
            .into_par_iter()
            .zip(parsed_chars.into_par_iter())
            .map(|(seed, ch)| build_run_manager(&seed, ch, ascension, gm, parity_mode))
            .collect();
        let action_bufs: Vec<Vec<RunAction>> = envs
            .par_iter()
            .map(|rm| rm.get_available_actions())
            .collect();
        Ok(Self {
            envs,
            action_bufs,
            parity_mode,
        })
    }

    fn __len__(&self) -> usize {
        self.envs.len()
    }

    fn legal_counts(&self, py: Python<'_>) -> Vec<usize> {
        py.allow_threads(|| self.action_bufs.iter().map(|a| a.len()).collect())
    }

    fn step_batch(
        &mut self,
        py: Python<'_>,
        action_indices: Vec<usize>,
    ) -> PyResult<(Vec<bool>, Vec<bool>, Vec<i32>, Vec<i32>, Vec<usize>)> {
        if action_indices.len() != self.envs.len() {
            return Err(PyValueError::new_err(
                "action_indices length must match VecSim size",
            ));
        }
        let res = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(self.action_bufs.par_iter_mut())
                .zip(action_indices.into_par_iter())
                .map(|((rm, acts), aidx)| {
                    if !rm.is_over() && !acts.is_empty() {
                        let chosen = acts[aidx % acts.len()];
                        let _ = rm.take_action(chosen);
                        rm.bind_pending_event();
                        *acts = if rm.is_over() {
                            Vec::new()
                        } else {
                            rm.get_available_actions()
                        };
                    }
                    (
                        rm.is_over(),
                        rm.run_state.player_won,
                        rm.run_state.total_floor,
                        rm.run_state.current_hp,
                        acts.len(),
                    )
                })
                .collect::<Vec<_>>()
        });
        let n = res.len();
        let mut dones = Vec::with_capacity(n);
        let mut wons = Vec::with_capacity(n);
        let mut floors = Vec::with_capacity(n);
        let mut hps = Vec::with_capacity(n);
        let mut next_legal = Vec::with_capacity(n);
        for (d, w, f, h, nl) in res {
            dones.push(d);
            wons.push(w);
            floors.push(f);
            hps.push(h);
            next_legal.push(nl);
        }
        Ok((dones, wons, floors, hps, next_legal))
    }

    #[pyo3(signature = (indices, seeds, characters, ascension=10, game_mode="standard"))]
    fn reset_indices(
        &mut self,
        py: Python<'_>,
        indices: Vec<usize>,
        seeds: Vec<String>,
        characters: Vec<String>,
        ascension: u8,
        game_mode: &str,
    ) -> PyResult<Vec<usize>> {
        if indices.len() != seeds.len() || indices.len() != characters.len() {
            return Err(PyValueError::new_err(
                "indices, seeds, and characters must have the same length",
            ));
        }
        let gm = parse_game_mode(game_mode)?;
        let mut parsed = Vec::with_capacity(indices.len());
        for c in &characters {
            parsed.push(parse_character(c)?);
        }
        for &idx in &indices {
            if idx >= self.envs.len() {
                return Err(PyIndexError::new_err(format!("index {idx} out of range")));
            }
        }
        let parity_mode = self.parity_mode;
        let built: Vec<(usize, RunManager, Vec<RunAction>)> = py.allow_threads(|| {
            indices
                .into_par_iter()
                .zip(seeds.into_par_iter())
                .zip(parsed.into_par_iter())
                .map(|((idx, seed), ch)| {
                    let rm = build_run_manager(&seed, ch, ascension, gm, parity_mode);
                    let acts = rm.get_available_actions();
                    (idx, rm, acts)
                })
                .collect()
        });
        let mut counts = Vec::with_capacity(built.len());
        for (idx, rm, acts) in built {
            counts.push(acts.len());
            self.envs[idx] = rm;
            self.action_bufs[idx] = acts;
        }
        Ok(counts)
    }

    #[staticmethod]
    #[pyo3(signature = (seeds, character, ascension=10, n_threads=0, max_steps=10000, with_afterstates=false, parity_mode=false))]
    fn bench_rollouts<'py>(
        py: Python<'py>,
        seeds: Vec<String>,
        character: &str,
        ascension: u8,
        n_threads: usize,
        max_steps: usize,
        with_afterstates: bool,
        parity_mode: bool,
    ) -> PyResult<Py<PyDict>> {
        let ch = parse_character(character)?;
        ensure_engine_installed();

        let run_inner = || {
            let t0 = Instant::now();
            let stats: Vec<(usize, usize, u64, i32, bool)> = seeds
                .par_iter()
                .enumerate()
                .map(|(i, seed)| {
                    let mut rm =
                        build_run_manager(seed, ch, ascension, GameMode::Standard, parity_mode);
                    let mut rng = 0x517c_c1b7_2722_0a95u64 ^ ((i as u64).wrapping_add(1) << 32);
                    let mut steps = 0usize;
                    let mut combat_decisions = 0usize;
                    let mut total_afterstates = 0u64;
                    while !rm.is_over() && steps < max_steps {
                        let acts = rm.get_available_actions();
                        if acts.is_empty() {
                            break;
                        }
                        if with_afterstates && rm.phase() == Phase::Combat {
                            if let Some(cs) = rm.combat.as_ref() {
                                let bf_seed = splitmix64(&mut rng);
                                let summaries = peek_combat_afterstates_rust(cs, &acts, bf_seed);
                                total_afterstates += summaries.len() as u64;
                                combat_decisions += 1;
                            }
                        } else if rm.phase() == Phase::Combat {
                            combat_decisions += 1;
                        }
                        let pick = (splitmix64(&mut rng) as usize) % acts.len();
                        let _ = rm.take_action(acts[pick]);
                        steps += 1;
                    }
                    (
                        steps,
                        combat_decisions,
                        total_afterstates,
                        rm.run_state.total_floor,
                        rm.run_state.player_won,
                    )
                })
                .collect();
            let elapsed = t0.elapsed().as_secs_f64();
            (stats, elapsed)
        };

        let (stats, elapsed) = py.allow_threads(|| {
            if n_threads > 0 {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(n_threads)
                    .build()
                    .expect("rayon thread pool build");
                pool.install(run_inner)
            } else {
                run_inner()
            }
        });

        let n_games = stats.len();
        let mut total_decisions = 0u64;
        let mut combat_decisions = 0u64;
        let mut total_afterstates = 0u64;
        let mut floor_sum = 0i64;
        let mut wins = 0u64;
        for (s, cd, ast, fl, won) in stats {
            total_decisions += s as u64;
            combat_decisions += cd as u64;
            total_afterstates += ast;
            floor_sum += i64::from(fl);
            if won {
                wins += 1;
            }
        }

        let d = PyDict::new(py);
        d.set_item("n_games", n_games)?;
        d.set_item("n_threads", n_threads)?;
        d.set_item("elapsed_sec", elapsed)?;
        d.set_item("total_decisions", total_decisions)?;
        d.set_item("combat_decisions", combat_decisions)?;
        d.set_item("total_afterstates", total_afterstates)?;
        d.set_item("decisions_per_sec", (total_decisions as f64) / elapsed.max(1e-9))?;
        d.set_item("games_per_sec", (n_games as f64) / elapsed.max(1e-9))?;
        d.set_item("mean_floor", (floor_sum as f64) / (n_games.max(1) as f64))?;
        d.set_item("wins", wins)?;
        Ok(d.unbind())
    }
}

#[pyfunction]
fn ping() -> &'static str {
    "slay_sim_ok"
}

#[pymodule]
fn slay_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    ensure_engine_installed();
    m.add_function(wrap_pyfunction!(ping, m)?)?;
    m.add_class::<SimRun>()?;
    m.add_class::<VecSim>()?;
    Ok(())
}
