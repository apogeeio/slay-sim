"""Wave 1C exact calc helpers mirroring SpireHost.Obs/Encoding/ObsEncoder.Calc*.cs."""

from __future__ import annotations

from decimal import Decimal, ROUND_DOWN
from typing import Any


def sim_loss(
    hits: list[tuple[int, bool, bool, int, bool]],
    avail_block: int,
    player_hp: int,
    *,
    wuppy_hp: int = 0,
    osty_hp: int = 0,
    intangible: bool = False,
    tungsten_rod: bool = False,
    beating_rem_cap: int = 1 << 30,
    buffers: int = 0,
    thorns: int = 0,
    reflect: int = 0,
    flame_barrier: int = 0,
    foe_hp: list[int] | None = None,
    foe_blk: list[int] | None = None,
    foe_can_die: list[bool] | None = None,
    foe_explosive: list[int] | None = None,
    prefix_unpowered_hits: tuple[int, ...] | list[int] = (),
    hit_dmg_override: list[int] | None = None,
    player_doom: int = 0,
    self_unblockable_count: int = 0,
    self_unblockable_dmg: int = 0,
    foe_dead_override: list[bool] | None = None,
    mid_turn_unpowered_hits: tuple[int, ...] | list[int] = (),
    eot_block_split: int = -1,
    all_foes_dead_after_mid_turn: bool = False,
    calc_steam_eruption: bool = True,
) -> int:
    """Exact hit-by-hit loss simulator (ObsEncoder.Calc.cs:484-719).

    `hits`: list of (dmg, powered, unblockable, source_foe_idx, before_player_doom).
    """
    cur_block = max(0, avail_block - eot_block_split) if eot_block_split >= 0 else avail_block
    cur_wuppy = wuppy_hp
    cur_osty = osty_hp
    cur_buffers = buffers
    cur_rem_cap = beating_rem_cap
    total_loss = 0

    n_foe = len(foe_hp) if foe_hp is not None else 0
    do_recoil = (thorns > 0 or reflect > 0 or flame_barrier > 0) and n_foe > 0
    if do_recoil:
        sim_hp = list(foe_hp)
        sim_blk = list(foe_blk)
        sim_dead = list(foe_dead_override) if foe_dead_override else [False] * n_foe
    else:
        sim_hp = sim_blk = sim_dead = None

    big_cap = 1 << 29

    def apply_hit(dmg: int, powered: bool, unblockable: bool) -> int:
        nonlocal cur_block, cur_wuppy, cur_osty, cur_buffers, cur_rem_cap, total_loss
        rem = dmg
        if rem <= 0:
            return 0
        if intangible and rem > 1:
            rem = 1
        if powered and cur_wuppy > 0:
            wa = cur_wuppy if cur_wuppy < rem else rem
            cur_wuppy -= wa
            rem -= wa
            if rem <= 0:
                return 0
        blocked = 0
        if not unblockable:
            blocked = cur_block if cur_block < rem else rem
            cur_block -= blocked
            rem -= blocked
        if rem <= 0:
            return blocked
        if powered and cur_osty > 0:
            oa = cur_osty if cur_osty < rem else rem
            cur_osty -= oa
            rem -= oa
            if rem <= 0:
                return blocked
        if tungsten_rod and rem > 0:
            rem -= 1
            if rem <= 0:
                return blocked
        if cur_rem_cap < big_cap and rem > cur_rem_cap:
            rem = cur_rem_cap
        if rem > 0 and cur_buffers > 0:
            cur_buffers -= 1
            rem = 0
        if rem > 0:
            total_loss += rem
            if cur_rem_cap < big_cap:
                cur_rem_cap = max(0, cur_rem_cap - rem)
        return blocked

    for _ in range(self_unblockable_count):
        apply_hit(self_unblockable_dmg, False, True)
        if total_loss >= player_hp:
            return total_loss

    for m_dmg in mid_turn_unpowered_hits:
        apply_hit(m_dmg, False, False)
        if total_loss >= player_hp:
            return total_loss

    if all_foes_dead_after_mid_turn:
        return total_loss

    if eot_block_split > 0:
        cur_block += eot_block_split

    for p_dmg in prefix_unpowered_hits:
        apply_hit(p_dmg, False, False)

    use_ovr = hit_dmg_override is not None
    if player_doom > 0:
        for idx, (hdmg, powered, unblockable, _sf, before_doom) in enumerate(hits):
            if not before_doom:
                continue
            d = hit_dmg_override[idx] if use_ovr else hdmg
            apply_hit(d, powered, unblockable)
        if player_hp - total_loss <= player_doom:
            return player_hp

    for idx, (hdmg, powered, unblockable, sf, before_doom) in enumerate(hits):
        if player_doom > 0 and before_doom:
            continue
        if sf >= 0 and foe_dead_override and foe_dead_override[sf]:
            continue
        if sim_dead is not None and sf >= 0 and sim_dead[sf]:
            continue
        if do_recoil and thorns > 0 and powered and sf >= 0 and foe_can_die[sf] and not sim_dead[sf]:
            td = thorns
            tb = sim_blk[sf] if sim_blk[sf] < td else td
            sim_blk[sf] -= tb
            td -= tb
            sim_hp[sf] -= td
            if sim_hp[sf] <= 0:
                sim_dead[sf] = True
                if foe_explosive[sf] > 0:
                    exp_d = min(foe_explosive[sf], 1) if (calc_steam_eruption and intangible) else foe_explosive[sf]
                    apply_hit(exp_d, False, False)
        d = hit_dmg_override[idx] if use_ovr else hdmg
        blocked = apply_hit(d, powered, unblockable)
        after_recoil = (blocked if (reflect > 0 and blocked > 0) else 0) + (flame_barrier if flame_barrier > 0 else 0)
        if do_recoil and after_recoil > 0 and powered and sf >= 0 and foe_can_die[sf] and not sim_dead[sf] and total_loss < player_hp:
            rd = after_recoil
            rb = sim_blk[sf] if sim_blk[sf] < rd else rd
            sim_blk[sf] -= rb
            rd -= rb
            sim_hp[sf] -= rd
            if sim_hp[sf] <= 0:
                sim_dead[sf] = True
                if foe_explosive[sf] > 0:
                    exp_d = min(foe_explosive[sf], 1) if (calc_steam_eruption and intangible) else foe_explosive[sf]
                    apply_hit(exp_d, False, False)
    return total_loss


def calc_single_unpowered_self_loss(
    dmg: int,
    avail_block: int,
    intangible: bool,
    tungsten_rod: bool,
    beating_rem_cap: int,
    buffers: int,
) -> int:
    """ObsEncoder.Calc5.cs:1030-1048."""
    rem = dmg
    if rem <= 0:
        return 0
    if intangible and rem > 1:
        rem = 1
    blk = min(max(0, avail_block), rem)
    rem -= blk
    if tungsten_rod and rem > 0:
        rem = max(0, rem - 1)
    if beating_rem_cap < (1 << 29) and rem > beating_rem_cap:
        rem = beating_rem_cap
    if rem > 0 and buffers > 0:
        rem = 0
    return rem


def modify_enemy_hit_damage(
    raw_base: int,
    add_delta: int,
    *,
    attacker_str: int,
    attacker_weak: bool,
    paper_krane: bool,
    target_vuln: bool,
    cruelty_amt: int,
    back_mul_num: int,  # 2=normal(1.0), 3=backstab(1.5), 1=faced? no: 2=1.0, 3=1.5
    intangible: bool,
) -> int:
    """Matches C# Hook.ModifyDamage(ValueProp.Move) for enemy attacks with +Tainted/+Enrage/+Surrounded."""
    val = Decimal(raw_base + attacker_str + add_delta)
    if back_mul_num == 3:
        val *= Decimal("1.5")
    if attacker_weak:
        val *= Decimal("0.60") if paper_krane else Decimal("0.75")
    if target_vuln:
        val *= Decimal("1.5")
    if val < 0:
        return 0
    out = int(val.to_integral_value(rounding=ROUND_DOWN))
    if intangible and out > 1:
        out = 1
    return max(0, out)


def recalc_foe_hit_with_delta(
    it_meta: dict[str, Any],
    base_shown_dmg: int,
    add_delta: int,
    *,
    attacker_str: int,
    attacker_weak: bool,
    paper_krane: bool,
    target_vuln: bool,
    cruelty_amt: int,
    is_backstabbing: bool,
    flip_backstab: int = 0,  # 0=keep, 1=was_backstab_now_front(/1.5), -1=was_front_now_back(*1.5)
    intangible: bool = False,
    player_tainted_amt: int = 0,
    attacker_debilitate: bool = False,
    attacker_vuln: bool = False,
    target_colossus: bool = False,
) -> int:
    """Recomputes enemy attack damage adding `add_delta` or flipping Surrounded 1.5x."""
    if not it_meta:
        return max(0, base_shown_dmg + add_delta)
    raw_base = it_meta.get("raw_damage")
    if raw_base is None:
        return max(0, base_shown_dmg + add_delta)
    val = Decimal(int(raw_base) + attacker_str + player_tainted_amt + add_delta)
    if attacker_weak:
        if paper_krane and attacker_debilitate:
            val *= Decimal("0.20")
        elif paper_krane:
            val *= Decimal("0.60")
        elif attacker_debilitate:
            val *= Decimal("0.50")
        else:
            val *= Decimal("0.75")
    if target_vuln:
        val *= Decimal("1.5")
    if target_colossus and attacker_vuln:
        val *= Decimal("0.5")
    # Apply Surrounded exact 1.5m multiplier (matches Calc6.cs:3234 / Hook.ModifyDamage order)
    if flip_backstab == 0:
        if is_backstabbing:
            val *= Decimal("1.5")
    elif flip_backstab < 0:
        # faced -> backstabbing (*1.5)
        val *= Decimal("1.5")
    # if flip_backstab > 0: was backstabbing, now faced -> 1.0 (no 1.5m multiply)
    if val < 0:
        return 0
    out = int(val.to_integral_value(rounding=ROUND_DOWN))
    if intangible and out > 1:
        out = 1
    return max(0, out)


def eval_once_blk_bonus(
    cand_indices: list[int] | tuple[int, ...],
    items: list[dict[str, Any]],
    once_blk_active: bool,
    extra_2x_slots: int,
    extra_plays: dict[int, int],
    sw_k: int,
    sw_eff: int,
    pw_k: int = -1,
    ex_pw_casts: int = 0,
    ex_pw_replays: int = 0,
    *,
    slot0_mult: int = 1,
    use_stretch_bonus: bool = False,
    init_once_item: dict[str, Any] | None = None,
) -> int:
    """Exact port of ObsEncoder.Calc.cs:5174-5287 (EvalOnceBlkBonus)."""
    if not once_blk_active:
        return 0
    best_s0 = 0
    best_s0_stretch_extra = 0
    best_s0_src = -1
    srcs_s2: list[int] = []
    srcs_cnt: list[int] = []
    s0_mul_ex = max(0, slot0_mult - 1) if use_stretch_bonus else 0

    if init_once_item is not None:
        s0 = init_once_item["once_s0"]
        s2 = init_once_item["once_2x"]
        if s0 > 0 or s2 > 0:
            si = len(srcs_s2)
            srcs_s2.append(s2)
            srcs_cnt.append(1)
            st_ex = init_once_item["stretch_bonus"] * s0_mul_ex if init_once_item["stretch_bonus"] > 0 else 0
            if s0 + st_ex > best_s0 + best_s0_stretch_extra:
                best_s0 = s0
                best_s0_stretch_extra = st_ex
                best_s0_src = si

    for k in cand_indices:
        it = items[k]
        tot_plays = it["plays"] + extra_plays.get(k, 0)
        if k == pw_k and ex_pw_casts > 0:
            tot_plays += ex_pw_casts * it["plays"] + ex_pw_replays
        if k == sw_k:
            s0 = sw_eff * it["sw_s0_per"] + it["once_s0"]
            s2 = sw_eff * it["sw_2x_per"] + it["once_2x"]
            if s0 > 0 or s2 > 0:
                si = len(srcs_s2)
                srcs_s2.append(s2)
                srcs_cnt.append(1)
                st_ex = it["stretch_bonus"] * s0_mul_ex if it["stretch_bonus"] > 0 else 0
                if s0 + st_ex > best_s0 + best_s0_stretch_extra:
                    best_s0 = s0
                    best_s0_stretch_extra = st_ex
                    best_s0_src = si
            if tot_plays > 1 and (it["once_s0"] > 0 or it["once_2x"] > 0):
                si = len(srcs_s2)
                srcs_s2.append(it["once_2x"])
                srcs_cnt.append(tot_plays - 1)
                if it["once_s0"] > best_s0 + best_s0_stretch_extra:
                    best_s0 = it["once_s0"]
                    best_s0_stretch_extra = 0
                    best_s0_src = si
        else:
            full_plays = 1 if it["single_play_blk"] else tot_plays
            s0 = it["once_s0"]
            s2 = it["once_2x"]
            if s0 > 0 or s2 > 0:
                si = len(srcs_s2)
                srcs_s2.append(s2)
                srcs_cnt.append(full_plays)
                st_ex = it["stretch_bonus"] * s0_mul_ex if it["stretch_bonus"] > 0 else 0
                if s0 + st_ex > best_s0 + best_s0_stretch_extra:
                    best_s0 = s0
                    best_s0_stretch_extra = st_ex
                    best_s0_src = si

    total = best_s0 + best_s0_stretch_extra
    if best_s0_src >= 0:
        srcs_cnt[best_s0_src] -= 1
    rem_2x = extra_2x_slots
    while rem_2x > 0:
        best_i = -1
        best_v = 0
        for i in range(len(srcs_s2)):
            if srcs_cnt[i] > 0 and srcs_s2[i] > best_v:
                best_v = srcs_s2[i]
                best_i = i
        if best_i < 0:
            break
        take = min(rem_2x, srcs_cnt[best_i])
        total += take * best_v
        srcs_cnt[best_i] -= take
        rem_2x -= take
    return total


def calc_subset_self_loss(
    chosen: list[int] | tuple[int, ...],
    paying: list[dict[str, Any]],
    extra_plays: dict[int, int] | None,
    buffers: int,
    beating_rem_cap: int,
) -> int:
    """Matches ObsEncoder.Calc.cs:5494-5530 (CalcSubsetSelfLoss)."""
    cur_buf = buffers
    cur_rem = beating_rem_cap
    loss = 0
    for k in chosen:
        per = paying[k].get("atk_self_loss", 0)
        if per <= 0:
            continue
        hits = paying[k]["plays"] + (extra_plays.get(k, 0) if extra_plays else 0)
        for _ in range(hits):
            rem = per
            if cur_rem < (1 << 29) and rem > cur_rem:
                rem = cur_rem
            if rem > 0 and cur_buf > 0:
                cur_buf -= 1
                rem = 0
            if rem > 0:
                loss += rem
                if cur_rem < (1 << 29):
                    cur_rem = max(0, cur_rem - rem)
    return loss


def _allocate_ranked_replay(
    chosen: tuple[int, ...] | list[int],
    items: list[dict[str, Any]],
    replay_budget: dict[str, int],
    *,
    is_block_mode: bool = True,
    hand_count: int = 0,
    x_dyn_dup: dict[int, int] | None = None,
    deprioritize_self_loss: bool = False,
) -> tuple[int, int, int, int, dict[int, int], dict[int, int]]:
    """Matches ObsEncoder.Calc.cs:5045-5169 ranked per-card replay allocation."""
    any_dup = replay_budget["any_dup"]
    any_echo = replay_budget["any_echo"]
    any_axe = replay_budget["any_axe"]
    skill_burst = replay_budget["skill_burst"]
    atk_onetwo = replay_budget["atk_onetwo"]
    wah_cho_ki = replay_budget["wah_cho_ki"]

    free_slots_base = max(0, 10 - hand_count)
    w_eff = (
        lambda k: (
            -1
            if (deprioritize_self_loss and items[k].get("atk_self_loss", 0) > 0)
            else (x_dyn_dup[k] if (x_dyn_dup and k in x_dyn_dup) else items[k]["dup_bonus"])
        )
    )
    ranked = sorted(chosen, key=lambda k: (-w_eff(k), k))
    rank_all = rank_skill = rank_atk = rank_wc = 0
    bonus = 0
    tot_rep = 0
    extra_taint = 0
    extra_skl = 0
    extra: dict[int, int] = {}
    extra_shivs: dict[int, int] = {}
    for k in ranked:
        it = items[k]
        w = w_eff(k)
        is_skl = it["is_skill"]
        is_atk = it["is_attack"]
        is_wc = it["is_wah_cho"]
        add = 0
        if rank_all < any_dup:
            add += 1
        if rank_all < any_echo:
            add += 1
        if rank_all < any_axe:
            add += 1
        if is_skl and rank_skill < skill_burst:
            add += 1
        if is_atk and rank_atk < atk_onetwo:
            add += 1
        if is_wc and rank_wc < wah_cho_ki:
            add += 1
        rank_all += 1
        if is_skl:
            rank_skill += 1
        if is_atk:
            rank_atk += 1
        if is_wc:
            rank_wc += 1
        if add > 0 and w > 0:
            extra[k] = add
            if not is_block_mode and it.get("gen_shiv_raw", 0) > 0:
                tot_plays = it["plays"] + add
                raw_total = it["gen_shiv_raw"] * tot_plays
                disc_pp = it.get("gen_shiv_disc_per_play", 0)
                if disc_pp > 0:
                    disc = min(max(0, hand_count - 1), disc_pp * tot_plays)
                    cap_slots = max(0, 10 - (hand_count - 1 - disc))
                else:
                    cap_slots = free_slots_base
                new_shivs = min(cap_slots, raw_total)
                add_shivs = max(0, new_shivs - it["gen_shivs"])
                extra_shivs[k] = add_shivs
                bonus += add * it.get("direct_dup_bonus", 0) + add_shivs * it["gen_shiv_dmg"]
            else:
                bonus += add * w
            tot_rep += add
            if it["is_tainted"]:
                extra_taint += add
            if is_skl:
                extra_skl += add
    return bonus, tot_rep, extra_taint, extra_skl, extra, extra_shivs


def eval_replay_block_bonus(
    chosen: tuple[int, ...] | list[int],
    items: list[dict[str, Any]],
    once_blk_active: bool,
    extra_2x_slots: int,
    replay_budget: dict[str, int],
    *,
    use_calc3_replay: bool,
    dup_stacks: int,
) -> tuple[int, int, int, int, dict[int, int]]:
    """Computes best block replay allocation and returns (blk_bonus, extra_plays_total, extra_tainted, extra_skills, extra_map)."""
    if not chosen:
        return 0, 0, 0, 0, {}
    b, tot, et, esk, em, _ = _allocate_ranked_replay(chosen, items, replay_budget, is_block_mode=True)
    return b, tot, et, esk, em


def _count_used_free_both(
    chosen_costs: list[tuple[int, int, int]],
    limits: dict[str, int],
) -> int:
    free_both = limits["free_both"]
    if free_both <= 0:
        return 0
    waived = [False] * len(chosen_costs)
    used = 0
    for _ in range(free_both):
        bi, bv = -1, 0
        for idx, (ce, cs, fm) in enumerate(chosen_costs):
            if not waived[idx] and (fm & 1) and (ce + cs > bv):
                bv = ce + cs
                bi = idx
        if bi < 0:
            break
        waived[bi] = True
        used += 1
    return used


def _calc_ex_pw_casts(
    chosen: list[int],
    paying: list[dict[str, Any]],
    pw_k: int,
    *,
    c_used: int,
    energy: int,
    stars: int,
    eff_e: int,
    eff_s: int,
    limits: dict[str, int],
) -> int:
    if pw_k < 0:
        return 0
    pw_r = paying[pw_k]
    if pw_r["cost"] <= 0 and pw_r["star"] <= 0:
        return 0
    rem_cap = (limits["max_cards"] - c_used) if limits["max_cards"] < (1 << 29) else (1 << 29)
    if pw_r["is_skill"] and limits["max_skills"] < (1 << 29):
        sk_chosen = sum(1 for k_i in chosen if paying[k_i]["is_skill"])
        rem_cap = min(rem_cap, limits["max_skills"] - sk_chosen)
    rem_cap = max(0, rem_cap)
    used_fb = _count_used_free_both(
        [(paying[k_i]["cost"], paying[k_i]["star"], paying[k_i]["free_mask"]) for k_i in chosen],
        limits,
    )
    unused_fb = max(0, limits["free_both"] - used_fb) if (pw_r["free_mask"] & 1) else 0
    ex_free = min(unused_fb, rem_cap)
    rem_after_free = rem_cap - ex_free
    rem_by_e = ((energy - eff_e) // pw_r["cost"]) if pw_r["cost"] > 0 else rem_after_free
    rem_by_s = ((stars - eff_s) // pw_r["star"]) if pw_r["star"] > 0 else rem_after_free
    ex_paid = min(rem_by_e, rem_by_s, rem_after_free)
    return max(0, ex_free + ex_paid)


def apply_waivers_min_cost(
    chosen_costs: list[tuple[int, int, int]],  # (cost, star, free_mask)
    energy: int,
    stars: int,
    limits: dict[str, int],
) -> tuple[bool, int, int]:
    """Exact subset cost check supporting FreeBitAnyBoth, FreeAnyEng, FreeSkl, FreeAtk, FreePwr, FreeEth."""
    eff_e = sum(ce for ce, _cs, _fm in chosen_costs)
    eff_s = sum(cs for _ce, cs, _fm in chosen_costs)
    free_both = limits["free_both"]
    free_eng = limits["free_eng"]
    free_skl = limits["free_skl"]
    free_atk = limits["free_atk"]
    free_pwr = limits["free_pwr"]
    free_eth = limits["free_eth"]

    if free_both == 0 and free_eng == 0 and free_skl == 0 and free_atk == 0 and free_pwr == 0 and free_eth == 0:
        return (eff_e <= energy and eff_s <= stars), eff_e, eff_s

    # Energy-only waivers first, then FreeAnyBoth (ObsEncoder.Calc.cs:4944-5016)
    eng_waived = [False] * len(chosen_costs)
    star_waived = [False] * len(chosen_costs)
    for bit, cnt in ((2, free_atk), (4, free_skl), (8, free_pwr), (16, free_eth), (32, free_eng)):
        if cnt <= 0:
            continue
        for _ in range(cnt):
            bi, bv = -1, 0
            for idx, (ce, _cs, fm) in enumerate(chosen_costs):
                if not eng_waived[idx] and (fm & bit) and ce > bv:
                    bv = ce
                    bi = idx
            if bi < 0:
                break
            eng_waived[bi] = True
            eff_e -= bv
    if free_both > 0:
        for _ in range(free_both):
            need_star = eff_s > stars
            bi, best_score = -1, 0
            for idx, (ce, cs, fm) in enumerate(chosen_costs):
                if not (fm & 1):
                    continue
                e_save = 0 if eng_waived[idx] else ce
                s_save = 0 if star_waived[idx] else cs
                score = (s_save * 100 + e_save) if need_star else (e_save * 100 + s_save)
                if score > best_score:
                    best_score = score
                    bi = idx
            if bi < 0:
                break
            if not eng_waived[bi]:
                eng_waived[bi] = True
                eff_e -= chosen_costs[bi][0]
            if not star_waived[bi]:
                star_waived[bi] = True
                eff_s -= chosen_costs[bi][1]
    return (eff_e <= energy and eff_s <= stars), eff_e, eff_s


def solve_calc6_doom_for_foe(
    hand_cards: list[dict[str, Any]],
    ehp: int,
    e_block: int,
    existing_doom: int,
    foe_heals: bool,
    hittable: bool,
    player_side: bool,
    energy: int,
    stars: int,
    arrows: int,
    limits: dict[str, int],
    artifact_amt: int,
    oblivion_amt: int,
    enemy_has_buffer: bool,
    slippery_amt: int,
    hardened_shell_rem: int,
    can_die: bool,
    blight_strike_mod_dmg: int | None,
) -> tuple[int, int, bool, bool, bool]:
    """Exact port of ObsEncoder.Calc6.cs:2773-3085 (SolveCalc6DoomForFoe).

    Returns (playable_doom_after_artifact, doom_gap_after_hand, doom_lethal_with_hand, doom_lethal_before_act, artifact_blocks_doom).
    """
    if not player_side or not hittable or ehp < 0 or limits["max_cards"] <= 0 or not hand_cards:
        gap = max(0, ehp - existing_doom) if (ehp >= 0 and existing_doom > 0) else -1
        return 0, gap, False, False, False

    cands = []
    any_doom = False
    for it in hand_cards:
        if it["is_skill"] and limits["max_skills"] <= 0:
            continue
        if it["is_bound"] and limits["max_bound"] <= 0:
            continue
        if it["is_x"] or it["is_sx"]:
            continue
        dkind = it["doom_kind"]  # 255 none, 0 stripper, 1 fixed, 2 deathbringer, 3 noescape, 4 endofdays, 5 blightstrike, 6 oblivion
        if dkind == 255:
            if artifact_amt > 0 and it["non_doom_strips"] > 0:
                cands.append((it, 0, 0, it["non_doom_strips"], 0, it["non_doom_strips"] * 15))
            continue
        any_doom = True
        dval = it["doom_val"]
        daux = it["doom_aux"]
        dextra = it["doom_thresh"]
        if dkind == 5 and blight_strike_mod_dmg is not None:
            hit = max(0, blight_strike_mod_dmg)
            blk_hit = min(hit, e_block)
            unblk = max(0, hit - blk_hit)
            if unblk > 0:
                if enemy_has_buffer:
                    unblk = 0
                else:
                    if slippery_amt > 0:
                        unblk = 1
                    if hardened_shell_rem < (1 << 29):
                        unblk = min(unblk, max(0, hardened_shell_rem))
            dval = blk_hit + unblk
            daux = unblk
        sc = (dval + 50) if dkind == 4 else (dval + daux * 5)
        cands.append((it, dkind, dval, daux, dextra, sc))

    if not any_doom:
        gap = max(0, ehp - existing_doom) if existing_doom > 0 else -1
        return 0, gap, False, False, False

    if len(cands) > 8:
        cands.sort(key=lambda r: -r[5])
        cands = cands[:8]

    artifact_blocks_doom = artifact_amt > 0
    best_added_doom = 0
    best_gap = max(0, ehp - existing_doom)
    doom_lethal_with_hand = False
    doom_lethal_before_act = False

    n_d = len(cands)
    for m in range(1, 1 << n_d):
        chosen_costs = []
        cur_a = c_used = sk_used = b_used = 0
        ok = True
        chosen_idx = []
        for k in range(n_d):
            if not (m & (1 << k)):
                continue
            it = cands[k][0]
            c_used += 1
            if it["is_skill"]:
                sk_used += 1
            if it["is_bound"]:
                b_used += 1
            if it["uses_arrow"]:
                cur_a += 1
            if (
                c_used > limits["max_cards"]
                or sk_used > limits["max_skills"]
                or b_used > limits["max_bound"]
                or cur_a > arrows
            ):
                ok = False
                break
            chosen_costs.append((it["cost"], it["star"], it["free_mask"]))
            chosen_idx.append(k)
        if not ok:
            continue
        afford, _, _ = apply_waivers_min_cost(chosen_costs, energy, stars, limits)
        if not afford:
            continue

        rem_art = artifact_amt
        cur_doom = existing_doom
        cur_hp_dmg = 0
        active_ob = oblivion_amt
        has_eod = False

        # Step 1: strippers
        for k in chosen_idx:
            it, dk, dv, da, _, _ = cands[k]
            if dk != 0:
                continue
            for _ in range(it["replay_mult"]):
                rem_art = max(0, rem_art - da)
                if active_ob > 0:
                    if rem_art > 0:
                        rem_art -= 1
                    else:
                        cur_doom += active_ob

        # Step 2: Oblivion
        for k in chosen_idx:
            it, dk, dv, da, _, _ = cands[k]
            if dk != 6:
                continue
            for _ in range(it["replay_mult"]):
                if rem_art > 0:
                    rem_art -= 1
                else:
                    active_ob += dv

        # Step 3: FixedDoom (1), Deathbringer (2), BlightStrike (5) ascending by dv
        mids = sorted((k for k in chosen_idx if cands[k][1] in (1, 2, 5)), key=lambda k: cands[k][2])
        for k in mids:
            it, dk, dv, da, _, _ = cands[k]
            for _ in range(it["replay_mult"]):
                if dk == 5:
                    cur_hp_dmg += da
                if rem_art > 0:
                    rem_art -= 1
                else:
                    cur_doom += dv
                if dk == 2 and da > 0 and rem_art > 0:
                    rem_art -= 1
                if active_ob > 0:
                    if rem_art > 0:
                        rem_art -= 1
                    else:
                        cur_doom += active_ob

        # Step 4: NoEscape
        for k in chosen_idx:
            it, dk, dv, da, dt, _ = cands[k]
            if dk != 3:
                continue
            thresh = max(1, dt)
            for _ in range(it["replay_mult"]):
                ne_doom = dv + da * (cur_doom // thresh)
                if rem_art > 0:
                    rem_art -= 1
                else:
                    cur_doom += ne_doom
                if active_ob > 0:
                    if rem_art > 0:
                        rem_art -= 1
                    else:
                        cur_doom += active_ob

        # Step 5: EndOfDays
        for k in chosen_idx:
            it, dk, dv, da, _, _ = cands[k]
            if dk != 4:
                continue
            has_eod = True
            for _ in range(it["replay_mult"]):
                if rem_art > 0:
                    rem_art -= 1
                else:
                    cur_doom += dv
                if active_ob > 0:
                    if rem_art > 0:
                        rem_art -= 1
                    else:
                        cur_doom += active_ob

        added_doom = max(0, cur_doom - existing_doom)
        if added_doom > best_added_doom:
            best_added_doom = added_doom
        eff_hp_left = max(0, ehp - cur_hp_dmg)
        gap = max(0, eff_hp_left - cur_doom)
        if gap < best_gap:
            best_gap = gap
        if can_die and cur_doom > 0 and eff_hp_left <= cur_doom:
            if has_eod:
                doom_lethal_before_act = True
                doom_lethal_with_hand = True
            elif not foe_heals:
                doom_lethal_with_hand = True

    return best_added_doom, best_gap, doom_lethal_with_hand, doom_lethal_before_act, artifact_blocks_doom


def _apply_shadowmeld(raw_e: int, shadowmeld_amt: int) -> int:
    if shadowmeld_amt > 0 and raw_e > 0:
        return min(raw_e << min(shadowmeld_amt, 28), 0x1FFFFFFF)
    return raw_e


def solve_block_budget(
    cand_list: list[dict[str, Any]],
    *,
    energy: int,
    stars: int,
    arrows: int,
    limits: dict[str, int],
    max_items: int,
    hand_count: int,
    non_atk_other: int,
    player_side: bool,
    hp: int,
    block_now: int,
    end_dmg: int,
    end_loss: int,
    loss_now: int,
    plating: int,
    frost_block: int,
    cs_frost_eff: int,
    cloak_clasp: bool,
    cloak_blk: int,
    ripple_basin: bool,
    ripple_blk: int,
    attacks_played_turn: int,
    orichalcum: bool,
    ori_blk: int,
    fake_orichalcum: bool,
    fake_ori_blk: int,
    shadowmeld_amt: int,
    use_stretch_bonus: bool,
    once_blk_active: bool,
    extra_2x_slots: int,
    replay_budget: dict[str, int],
    has_particle_wall: bool,
    wuppy_hp: int,
    osty_hp: int,
    intangible: bool,
    tungsten_rod: bool,
    beating_rem_cap: int,
    buffers: int,
    thorns: int,
    reflect: int,
    flame_barrier: int,
    player_doom: int,
    foe_hp: list[int],
    foe_blk: list[int],
    foe_can_die: list[bool],
    foe_explosive: list[int],
    hits: list[tuple[int, bool, bool, int, bool]],
    intent_metas: list[dict[str, Any] | None],
    foe_stats: list[tuple[int, bool, bool, int, bool, bool]],  # (str, weak, backstab, enrage, debilitate, vuln)
    paper_krane: bool,
    target_vuln: bool,
    cruelty_amt: int,
    vital_spark_sources: list[int],
    artifact_amt: int,
    wither_left: list[int],
    wither_hit_dmg: int,
    enrage_active: bool,
    tainted_active: bool,
    wither_active: bool,
    blood_wall_active: bool,
    init_plays: int = 0,
    init_tainted_plays: int = 0,
    init_skill_plays: int = 0,
    init_blk: int = 0,
    init_sb: int = 0,
    init_used_atk: bool = False,
    a_now: int = -1,
    player_tainted_amt: int = 0,
    slot0_mult: int = 1,
    init_once_item: dict[str, Any] | None = None,
    target_colossus: bool = False,
) -> tuple[int, int, bool]:
    """Unified block + joint-loss solver (ObsEncoder.Calc.cs CalcBest & CalcBestJointBlock)."""
    has_waivers = (
        limits["free_both"] > 0
        or limits["free_eng"] > 0
        or limits["free_skl"] > 0
        or limits["free_atk"] > 0
        or limits["free_pwr"] > 0
        or limits["free_eth"] > 0
    )
    track_cnt = limits["max_cards"] < (1 << 29)
    track_skl = limits["max_skills"] < (1 << 29)
    track_bnd = limits["max_bound"] < (1 << 29)
    any_replay = (
        replay_budget["any_dup"] > 0
        or replay_budget["any_echo"] > 0
        or replay_budget["skill_burst"] > 0
        or replay_budget["atk_onetwo"] > 0
        or replay_budget["wah_cho_ki"] > 0
        or replay_budget["any_axe"] > 0
    )
    use_joint = tainted_active or wither_active or blood_wall_active or enrage_active

    free_sum = init_blk
    free_cnt = 0
    free_sb = init_sb if use_stretch_bonus else 0
    free_atk = init_used_atk
    paying: list[dict[str, Any]] = []

    has_any_sw = any(c["is_second_wind"] and c["sw_per"] > 0 and non_atk_other > 0 for c in cand_list)
    for c in cand_list:
        sw_has_blk = c["is_second_wind"] and c["sw_per"] > 0 and non_atk_other > 0
        if c["blk_val"] <= 0 and c["stretch_bonus"] <= 0 and c["once_s0"] <= 0 and not sw_has_blk:
            continue
        if c["is_skill"] and limits["max_skills"] <= 0:
            continue
        if c["is_bound"] and limits["max_bound"] <= 0:
            continue
        replay_applies = any_replay and c["dup_bonus"] > 0 and (
            replay_budget["any_dup"] > 0
            or replay_budget["any_echo"] > 0
            or replay_budget["any_axe"] > 0
            or (replay_budget["skill_burst"] > 0 and c["is_skill"])
            or (replay_budget["atk_onetwo"] > 0 and c["is_attack"])
            or (replay_budget["wah_cho_ki"] > 0 and c["is_wah_cho"])
        )
        must_opt = (
            c["free_mask"] != 0
            or track_cnt
            or (c["is_skill"] and track_skl)
            or (c["is_bound"] and track_bnd)
            or replay_applies
            or wither_active
            or (tainted_active and c["is_tainted"])
            or (enrage_active and c["is_skill"])
            or (blood_wall_active and c["self_hp_loss"] > 0 and c["is_blood_wall"])
            or (once_blk_active and (c["once_s0"] > 0 or c["once_2x"] > 0 or (sw_has_blk and c["sw_s0_per"] > 0)))
            or c["single_play_blk"]
            or c["is_particle_wall"]
            or has_any_sw
        )
        if not must_opt and c["cost"] == 0 and c["star"] == 0 and not c["uses_arrow"]:
            free_sum += c["blk_val"]
            free_cnt += 1
            if c["stretch_bonus"] > free_sb:
                free_sb = c["stretch_bonus"]
            if c["is_attack"]:
                free_atk = True
        else:
            est = c["blk_val"] + c["stretch_bonus"] + c["once_s0"]
            if sw_has_blk:
                est += non_atk_other * (c["sw_per"] + c["sw_s0_per"])
            if c["is_particle_wall"] and c["star"] > 0:
                est = max(est, c["blk_val"] * max(1, stars // c["star"]))
            c_copy = dict(c)
            c_copy["_sw_has_blk"] = sw_has_blk
            c_copy["_sort_est"] = est
            paying.append(c_copy)

    capped = len(paying) > max_items
    if capped:
        paying.sort(key=lambda r: (-r["_sort_est"], r["pos"]))
        paying = paying[:max_items]
    nk = len(paying)

    # Enumerate subsets up to 2^nk (nk <= CALC_MAX_ITEMS) when use_joint, once_blk_active,
    # waivers, replay, second_wind, particle_wall, skill/bound limits exist.
    need_enum = (
        use_joint
        or once_blk_active
        or any_replay
        or has_waivers
        or track_skl
        or track_bnd
        or ripple_basin
        or cloak_clasp
        or any(r["is_second_wind"] or r["is_particle_wall"] or r["single_play_blk"] for r in paying)
    )

    if not need_enum:
        # Fast original DP when no special joint/once_blk/replay features apply
        dp = {(0, 0, 0, 0, 0, False): (0, 0)}
        for r in paying:
            nxt = dict(dp)
            cost = r["cost"]
            star = r["star"]
            arr = 1 if r["uses_arrow"] else 0
            val = r["blk_val"]
            sb = r["stretch_bonus"]
            atk = r["is_attack"]
            for (sc, ss, sa, sn, s_sb, uatk), (sv, uc) in dp.items():
                nc = sc + cost
                ns = ss + star
                na = sa + arr
                if nc > energy or ns > stars or na > arrows:
                    continue
                nuc = uc + 1
                if track_cnt and nuc > limits["max_cards"]:
                    continue
                nsn = nuc if track_cnt else 0
                nsb = sb if sb > s_sb else s_sb
                nk_dp = (nc, ns, na, nsn, nsb, uatk or atk)
                nsv = sv + val
                prev = nxt.get(nk_dp)
                if prev is None or nsv > prev[0] or (nsv == prev[0] and nuc < prev[1]):
                    nxt[nk_dp] = (nsv, nuc)
            dp = nxt

        top = 0
        best_uc = free_cnt
        best_atk = free_atk
        for (_, _, _, _, s_sb, uatk), (sv, uc) in dp.items():
            tot = sv + (s_sb if s_sb > free_sb else free_sb)
            if tot > top or (tot == top and ((free_cnt + uc < best_uc and not uatk) or (best_atk and not (free_atk or uatk)))):
                top = tot
                best_uc = free_cnt + uc
                best_atk = free_atk or uatk
        block_reach = free_sum + top
        if player_side:
            raw_best_end = (
                plating
                + frost_block
                + (max(0, hand_count - best_uc) * cloak_blk if cloak_clasp else 0)
                + (ripple_blk if (ripple_basin and attacks_played_turn == 0 and not best_atk) else 0)
            )
            ori_add = (ori_blk if orichalcum else 0) + (fake_ori_blk if fake_orichalcum else 0)
            raw_end0 = raw_best_end + (ori_add if (block_now + block_reach == 0) else 0)
            best_always_end = _apply_shadowmeld(raw_end0, shadowmeld_amt) + cs_frost_eff
        else:
            best_always_end = 0
        end_block_base = (
            _apply_shadowmeld(
                plating
                + frost_block
                + (hand_count * cloak_blk if cloak_clasp else 0)
                + (ripple_blk if (ripple_basin and attacks_played_turn == 0) else 0)
                + ((ori_blk if orichalcum else 0) + (fake_ori_blk if fake_orichalcum else 0) if block_now == 0 else 0),
                shadowmeld_amt,
            )
            + cs_frost_eff
        ) if player_side else 0
        a_now_eff = a_now if a_now >= 0 else (block_now + end_block_base)
        a_best = max(a_now_eff, block_now + best_always_end + block_reach)
        if not hits:
            loss_min = min(loss_now, max(0, end_dmg - a_best) + end_loss)
        else:
            loss_min = min(
                loss_now,
                sim_loss(
                    hits,
                    a_best,
                    hp,
                    wuppy_hp=wuppy_hp,
                    osty_hp=osty_hp,
                    intangible=intangible,
                    tungsten_rod=tungsten_rod,
                    beating_rem_cap=beating_rem_cap,
                    buffers=buffers,
                    thorns=thorns,
                    reflect=reflect,
                    flame_barrier=flame_barrier,
                    foe_hp=foe_hp,
                    foe_blk=foe_blk,
                    foe_can_die=foe_can_die,
                    foe_explosive=foe_explosive,
                    player_doom=player_doom,
                ),
            )
        return block_reach, loss_min, capped

    # Full exact bitmask enumeration over `nk` <= max_items (usually <= 7-10)
    use_calc3_replay = any_replay and (
        replay_budget["any_echo"] > 0
        or replay_budget["skill_burst"] > 0
        or replay_budget["atk_onetwo"] > 0
        or replay_budget["wah_cho_ki"] > 0
        or replay_budget["any_axe"] > 0
        or (replay_budget["any_dup"] > 0 and (once_blk_active or has_particle_wall or blood_wall_active or enrage_active or tainted_active))
    )

    def eval_tainted_extra_hits(t_plays: int, sk_plays: int) -> tuple[list[int] | None, int]:
        if (t_plays <= 0 or not tainted_active) and (sk_plays <= 0 or not enrage_active):
            return None, 0
        extra_t = 0
        if t_plays > 0 and tainted_active:
            art_l = artifact_amt
            for _ in range(t_plays):
                for vs_amt in vital_spark_sources:
                    if art_l > 0:
                        art_l -= 1
                    else:
                        extra_t += vs_amt
        ovr: list[int] = []
        extra_sum = 0
        for hi, (hdmg, hpow, _hunblk, sf, _bdoom) in enumerate(hits):
            if hpow and 0 <= sf < len(foe_stats):
                fs = foe_stats[sf]
                fstr, fweak, fback, fenr, fdeb = fs[:5]
                fvln = fs[5] if len(fs) > 5 else False
                add_d = extra_t + (sk_plays * fenr if (enrage_active and fenr > 0) else 0)
                if add_d > 0 and intent_metas[hi] is not None:
                    nd = recalc_foe_hit_with_delta(
                        intent_metas[hi],
                        hdmg,
                        add_d,
                        attacker_str=fstr,
                        attacker_weak=fweak,
                        paper_krane=paper_krane,
                        target_vuln=target_vuln,
                        cruelty_amt=cruelty_amt,
                        is_backstabbing=fback,
                        intangible=False,
                        player_tainted_amt=player_tainted_amt,
                        attacker_debilitate=fdeb,
                        attacker_vuln=fvln,
                        target_colossus=target_colossus,
                    )
                else:
                    nd = hdmg + (add_d if (add_d > 0 and fweak) else add_d)
                if intangible and nd > 1:
                    nd = 1
                ovr.append(nd)
                if nd > hdmg:
                    extra_sum += nd - hdmg
            else:
                ovr.append(hdmg)
        return ovr, extra_sum

    if not use_joint:
        init_ob = eval_once_blk_bonus(
            (),
            paying,
            once_blk_active,
            extra_2x_slots,
            {},
            -1,
            0,
            -1,
            0,
            0,
            slot0_mult=slot0_mult,
            use_stretch_bonus=use_stretch_bonus,
            init_once_item=init_once_item,
        ) if init_once_item is not None else 0
        best_blk = free_sum + (free_sb if use_stretch_bonus else 0) + init_ob
        best_uc = free_cnt
        best_atk = free_atk

        for m in range(1, 1 << nk):
            chosen = [k for k in range(nk) if (m & (1 << k)) != 0]
            c_used = len(chosen) + free_cnt
            if c_used > limits["max_cards"]:
                continue
            sk_used = sum(1 for k in chosen if paying[k]["is_skill"])
            if sk_used > limits["max_skills"]:
                continue
            bnd_used = sum(1 for k in chosen if paying[k]["is_bound"])
            if bnd_used > limits["max_bound"]:
                continue
            arr_used = sum(1 for k in chosen if paying[k]["uses_arrow"])
            if arr_used > arrows:
                continue
            afford, eff_e, eff_s = apply_waivers_min_cost(
                [(paying[k]["cost"], paying[k]["star"], paying[k]["free_mask"]) for k in chosen],
                energy,
                stars,
                limits,
            )
            if not afford:
                continue

            sw_list = [k for k in chosen if paying[k]["is_second_wind"]]
            if len(sw_list) > 1:
                continue
            sw_k = sw_list[0] if sw_list else -1
            if sw_k >= 0:
                non_atk_chosen_other = sum(1 for k in chosen if k != sw_k and paying[k]["leaves_non_atk"])
                sw_eff = max(0, non_atk_other - non_atk_chosen_other)
            else:
                sw_eff = 0

            sb_max = free_sb
            val_sum = free_sum
            used_atk = free_atk
            pw_k = -1
            for k in chosen:
                r = paying[k]
                val_sum += r["blk_val"]
                if r["stretch_bonus"] > sb_max:
                    sb_max = r["stretch_bonus"]
                if r["is_attack"]:
                    used_atk = True
                if r["is_particle_wall"]:
                    pw_k = k
            if sw_k >= 0:
                val_sum += sw_eff * paying[sw_k]["sw_per"]

            ex_pw_casts = _calc_ex_pw_casts(
                chosen, paying, pw_k,
                c_used=c_used, energy=energy, stars=stars, eff_e=eff_e, eff_s=eff_s, limits=limits,
            )
            if ex_pw_casts > 0:
                val_sum += ex_pw_casts * paying[pw_k]["blk_val"]

            base_blk = val_sum + (sb_max if use_stretch_bonus else 0)
            if not any_replay:
                ob_bonus = eval_once_blk_bonus(
                    chosen,
                    paying,
                    once_blk_active,
                    extra_2x_slots,
                    {},
                    sw_k,
                    sw_eff,
                    pw_k,
                    ex_pw_casts,
                    0,
                    slot0_mult=slot0_mult,
                    use_stretch_bonus=use_stretch_bonus,
                    init_once_item=init_once_item,
                )
                raw_blk = base_blk + ob_bonus
            else:
                rep_blk, _rep_cnt, _rep_t, _rep_sk, rep_map = eval_replay_block_bonus(
                    chosen,
                    paying,
                    once_blk_active,
                    extra_2x_slots,
                    replay_budget,
                    use_calc3_replay=use_calc3_replay,
                    dup_stacks=replay_budget["any_dup"],
                )
                ob_bonus = eval_once_blk_bonus(
                    chosen,
                    paying,
                    once_blk_active,
                    extra_2x_slots,
                    rep_map,
                    sw_k,
                    sw_eff,
                    pw_k,
                    ex_pw_casts,
                    0,
                    slot0_mult=slot0_mult,
                    use_stretch_bonus=use_stretch_bonus,
                    init_once_item=init_once_item,
                )
                raw_blk = base_blk + rep_blk + ob_bonus

            tot_uc = c_used + sw_eff
            if raw_blk > best_blk:
                best_blk = raw_blk
                best_uc = tot_uc
                best_atk = used_atk

        end_block_base = (
            _apply_shadowmeld(
                plating
                + frost_block
                + (hand_count * cloak_blk if cloak_clasp else 0)
                + (ripple_blk if (ripple_basin and attacks_played_turn == 0) else 0)
                + ((ori_blk if orichalcum else 0) + (fake_ori_blk if fake_orichalcum else 0) if block_now == 0 else 0),
                shadowmeld_amt,
            )
            + cs_frost_eff
        ) if player_side else 0
        a_now_eff = a_now if a_now >= 0 else (block_now + end_block_base)
        if player_side:
            raw_best_end = (
                plating
                + frost_block
                + (max(0, hand_count - best_uc) * cloak_blk if cloak_clasp else 0)
                + (ripple_blk if (ripple_basin and attacks_played_turn == 0 and not best_atk) else 0)
            )
            best_always_end = _apply_shadowmeld(raw_best_end, shadowmeld_amt) + cs_frost_eff
        else:
            best_always_end = 0
        a_best = max(a_now_eff, block_now + best_always_end + best_blk)
        if not hits:
            loss_min = min(loss_now, max(0, end_dmg - a_best) + end_loss)
        else:
            loss_min = min(
                loss_now,
                sim_loss(
                    hits,
                    a_best,
                    hp,
                    wuppy_hp=wuppy_hp,
                    osty_hp=osty_hp,
                    intangible=intangible,
                    tungsten_rod=tungsten_rod,
                    beating_rem_cap=beating_rem_cap,
                    buffers=buffers,
                    thorns=thorns,
                    reflect=reflect,
                    flame_barrier=flame_barrier,
                    foe_hp=foe_hp,
                    foe_blk=foe_blk,
                    foe_can_die=foe_can_die,
                    foe_explosive=foe_explosive,
                    player_doom=player_doom,
                ),
            )
        return best_blk, loss_min, capped

    best_loss = loss_now if (init_plays == 0 and init_tainted_plays == 0 and init_skill_plays == 0) else (1 << 30)
    best_net_blk = 0

    def consider_cand(
        raw_blk: int,
        cards_used: int,
        extra_exh: int,
        used_atk: bool,
        tot_plays: int,
        t_plays: int,
        sk_plays: int,
        bw_plays: int,
        bw_dmg: int,
    ) -> None:
        nonlocal best_loss, best_net_blk
        new_withers = 0
        if wither_active and tot_plays > 0:
            for cl in wither_left:
                if tot_plays >= cl:
                    new_withers += 1 + (tot_plays - cl) // 6
        hand_after = max(0, hand_count - cards_used - extra_exh)
        free_slots = max(0, 10 - hand_after)
        withers_hand = min(new_withers, free_slots)
        wither_hits = (wither_hit_dmg,) * min(withers_hand, 16)
        hand_end = hand_after + withers_hand
        if player_side:
            raw_end = (
                plating
                + frost_block
                + (hand_end * cloak_blk if cloak_clasp else 0)
                + (ripple_blk if (ripple_basin and attacks_played_turn == 0 and not used_atk) else 0)
            )
            if block_now + raw_blk == 0:
                raw_end += (ori_blk if orichalcum else 0) + (fake_ori_blk if fake_orichalcum else 0)
            cur_end = _apply_shadowmeld(raw_end, shadowmeld_amt) + cs_frost_eff
        else:
            cur_end = 0
        avail_blk = block_now + raw_blk + cur_end
        hit_ovr, extra_te_sum = eval_tainted_extra_hits(t_plays, sk_plays)
        loss = sim_loss(
            hits,
            avail_blk,
            hp,
            wuppy_hp=wuppy_hp,
            osty_hp=osty_hp,
            intangible=intangible,
            tungsten_rod=tungsten_rod,
            beating_rem_cap=beating_rem_cap,
            buffers=buffers,
            thorns=thorns,
            reflect=reflect,
            flame_barrier=flame_barrier,
            foe_hp=foe_hp,
            foe_blk=foe_blk,
            foe_can_die=foe_can_die,
            foe_explosive=foe_explosive,
            prefix_unpowered_hits=wither_hits,
            hit_dmg_override=hit_ovr,
            player_doom=player_doom,
            self_unblockable_count=bw_plays,
            self_unblockable_dmg=bw_dmg,
        )
        net_blk = max(0, raw_blk - extra_te_sum - withers_hand * wither_hit_dmg)
        if loss < best_loss or (loss == best_loss and net_blk > best_net_blk):
            best_loss = loss
            best_net_blk = net_blk

    if free_cnt > 0 or free_sum > 0 or init_plays > 0 or init_tainted_plays > 0 or init_skill_plays > 0 or init_once_item is not None:
        init_ob = eval_once_blk_bonus(
            (),
            paying,
            once_blk_active,
            extra_2x_slots,
            {},
            -1,
            0,
            -1,
            0,
            0,
            slot0_mult=slot0_mult,
            use_stretch_bonus=use_stretch_bonus,
            init_once_item=init_once_item,
        ) if init_once_item is not None else 0
        consider_cand(
            free_sum + (free_sb if use_stretch_bonus else 0) + init_ob,
            free_cnt,
            0,
            free_atk,
            init_plays,
            init_tainted_plays,
            init_skill_plays,
            0,
            0,
        )

    for m in range(1, 1 << nk):
        chosen = [k for k in range(nk) if (m & (1 << k)) != 0]
        c_used = len(chosen) + free_cnt
        if c_used > limits["max_cards"]:
            continue
        sk_used = sum(1 for k in chosen if paying[k]["is_skill"])
        if sk_used > limits["max_skills"]:
            continue
        bnd_used = sum(1 for k in chosen if paying[k]["is_bound"])
        if bnd_used > limits["max_bound"]:
            continue
        arr_used = sum(1 for k in chosen if paying[k]["uses_arrow"])
        if arr_used > arrows:
            continue
        afford, eff_e, eff_s = apply_waivers_min_cost(
            [(paying[k]["cost"], paying[k]["star"], paying[k]["free_mask"]) for k in chosen],
            energy,
            stars,
            limits,
        )
        if not afford:
            continue

        sw_list = [k for k in chosen if paying[k]["is_second_wind"]]
        if len(sw_list) > 1:
            continue
        sw_k = sw_list[0] if sw_list else -1
        if sw_k >= 0:
            non_atk_chosen_other = sum(1 for k in chosen if k != sw_k and paying[k]["leaves_non_atk"])
            sw_eff = max(0, non_atk_other - non_atk_chosen_other)
        else:
            sw_eff = 0

        sb_max = free_sb
        val_sum = free_sum
        used_atk = free_atk
        tot_plays = init_plays
        t_plays = init_tainted_plays
        sk_plays = init_skill_plays
        bw_plays = 0
        bw_dmg = 0
        pw_k = -1
        for k in chosen:
            r = paying[k]
            val_sum += r["blk_val"]
            if r["stretch_bonus"] > sb_max:
                sb_max = r["stretch_bonus"]
            if r["is_attack"]:
                used_atk = True
            pl = r["plays"]
            tot_plays += pl
            if r["is_tainted"]:
                t_plays += pl
            if r["is_skill"]:
                sk_plays += pl
            if r["is_blood_wall"] and r["self_hp_loss"] > 0:
                bw_plays += pl
                bw_dmg = r["self_hp_loss"]
            if r["is_particle_wall"]:
                pw_k = k
        if sw_k >= 0:
            val_sum += sw_eff * paying[sw_k]["sw_per"]

        # Extra ParticleWall casts if affordable with remaining energy/stars/free_both/caps
        ex_pw_casts = _calc_ex_pw_casts(
            chosen, paying, pw_k,
            c_used=c_used, energy=energy, stars=stars, eff_e=eff_e, eff_s=eff_s, limits=limits,
        )
        if ex_pw_casts > 0:
            pw_r = paying[pw_k]
            val_sum += ex_pw_casts * pw_r["blk_val"]
            tot_plays += ex_pw_casts * pw_r["plays"]
            if pw_r["is_tainted"]:
                t_plays += ex_pw_casts * pw_r["plays"]
            if pw_r["is_skill"]:
                sk_plays += ex_pw_casts * pw_r["plays"]

        base_blk = val_sum + (sb_max if use_stretch_bonus else 0)
        if not any_replay:
            ob_bonus = eval_once_blk_bonus(
                chosen,
                paying,
                once_blk_active,
                extra_2x_slots,
                {},
                sw_k,
                sw_eff,
                pw_k,
                ex_pw_casts,
                0,
                slot0_mult=slot0_mult,
                use_stretch_bonus=use_stretch_bonus,
                init_once_item=init_once_item,
            )
            consider_cand(base_blk + ob_bonus, c_used, sw_eff, used_atk, tot_plays, t_plays, sk_plays, bw_plays, bw_dmg)
        else:
            rep_blk, rep_cnt, rep_t, rep_sk, rep_map = eval_replay_block_bonus(
                chosen,
                paying,
                once_blk_active,
                extra_2x_slots,
                replay_budget,
                use_calc3_replay=use_calc3_replay,
                dup_stacks=replay_budget["any_dup"],
            )
            ob_bonus = eval_once_blk_bonus(
                chosen,
                paying,
                once_blk_active,
                extra_2x_slots,
                rep_map,
                sw_k,
                sw_eff,
                pw_k,
                ex_pw_casts,
                0,
                slot0_mult=slot0_mult,
                use_stretch_bonus=use_stretch_bonus,
                init_once_item=init_once_item,
            )
            consider_cand(
                base_blk + rep_blk + ob_bonus,
                c_used,
                sw_eff,
                used_atk,
                tot_plays + rep_cnt,
                t_plays + rep_t,
                sk_plays + rep_sk,
                bw_plays,
                bw_dmg,
            )

    if best_loss >= (1 << 29):
        best_loss = loss_now
        best_net_blk = 0
    return best_net_blk, best_loss, capped


def solve_foe_damage(
    items: list[dict[str, Any]],
    *,
    energy: int,
    stars: int,
    arrows: int,
    limits: dict[str, int],
    max_items: int,
    hand_count: int,
    chem_x_bonus: int,
    replay_budget: dict[str, int],
    once_dmg_info: dict[str, Any],
    player_hp: int = 1 << 29,
    buffers: int = 0,
    beating_rem_cap: int = 1 << 30,
) -> tuple[int, bool]:
    """Exact non-slippery per-foe reachable damage solver supporting FiendFire, StormOfSteel, GenShivs, KnifeTrap, X/Star-X, and OnceDmg."""
    has_waivers = (
        limits["free_both"] > 0
        or limits["free_eng"] > 0
        or limits["free_skl"] > 0
        or limits["free_atk"] > 0
        or limits["free_pwr"] > 0
        or limits["free_eth"] > 0
    )
    track_cnt = limits["max_cards"] < (1 << 29)
    track_skl = limits["max_skills"] < (1 << 29)
    track_bnd = limits["max_bound"] < (1 << 29)
    any_replay = (
        replay_budget["any_dup"] > 0
        or replay_budget["any_echo"] > 0
        or replay_budget["skill_burst"] > 0
        or replay_budget["atk_onetwo"] > 0
        or replay_budget["wah_cho_ki"] > 0
        or replay_budget["any_axe"] > 0
    )

    free_sum = 0
    free_cnt = 0
    free_pb_bonus = 0
    free_hand_consumed = 0
    paying: list[dict[str, Any]] = []
    has_fiend_fire = any(it["is_fiend_fire"] for it in items)
    has_storm = any(it["is_storm_of_steel"] for it in items)
    shiv_mode = any(it["shiv_kind"] != 0 or it["is_the_moon"] for it in items)
    has_self_loss = any(it.get("atk_self_loss", 0) > 0 for it in items)

    for it in items:
        if it["is_skill"] and limits["max_skills"] <= 0:
            continue
        if it["is_bound"] and limits["max_bound"] <= 0:
            continue
        if it["val"] <= 0 and it["pb_bonus"] <= 0 and not (it["is_var_x"] and it["x_per"] > 0):
            continue
        replay_applies = any_replay and it["dup_bonus"] > 0
        must_opt = (
            it["free_mask"] != 0
            or it["is_x"]
            or it["is_sx"]
            or it["uses_arrow"]
            or it["cost"] > 0
            or it["star"] > 0
            or track_cnt
            or (it["is_skill"] and track_skl)
            or (it["is_bound"] and track_bnd)
            or replay_applies
            or has_fiend_fire
            or has_storm
            or shiv_mode
            or once_dmg_info["active"]
            or it["is_the_moon"]
            or it.get("atk_self_loss", 0) > 0
        )
        if not must_opt:
            free_sum += it["val"]
            free_cnt += 1
            if it["pb_bonus"] > free_pb_bonus:
                free_pb_bonus = it["pb_bonus"]
            free_hand_consumed += it["hand_consumed"]
        else:
            est = (it["x_per"] * (stars if it["is_sx"] else energy) if it["is_var_x"] else it["val"]) + it["once_max"]
            c_it = dict(it)
            c_it["_sort_est"] = est
            paying.append(c_it)

    capped = len(paying) > max_items
    if capped:
        paying.sort(key=lambda r: (-r["_sort_est"], r["pos"]))
        paying = paying[:max_items]
    nk = len(paying)

    if nk == 0:
        return free_sum + free_pb_bonus, capped

    need_enum = (
        has_fiend_fire
        or has_storm
        or shiv_mode
        or once_dmg_info["active"]
        or any_replay
        or has_waivers
        or track_skl
        or track_bnd
        or has_self_loss
    )

    if not need_enum:
        # Standard fast DP over energy/star/arrow/count/x/sx
        dp = {(0, 0, 0, -1, -1, 0): (0, 0)}
        for idx, it in enumerate(paying):
            nxt = dict(dp)
            cost, star, arr = it["cost"], it["star"], 1 if it["uses_arrow"] else 0
            is_x, is_sx, val, x_per, x_hv = it["is_x"], it["is_sx"], it["val"], it["x_per"], not it["is_var_x"]
            for (sc, ss, sa, sx, ssx, sn), (sv, uc) in dp.items():
                nc, ns, na = sc + cost, ss + star, sa + arr
                if nc > energy or ns > stars or na > arrows:
                    continue
                nuc = uc + 1
                if track_cnt and nuc > limits["max_cards"]:
                    continue
                nsn = nuc if track_cnt else 0
                if is_x:
                    if sx >= 0:
                        continue
                    nk_dp, nsv = (nc, ns, na, idx, ssx, nsn), sv
                elif is_sx:
                    if ssx >= 0:
                        continue
                    nk_dp, nsv = (nc, ns, na, sx, idx, nsn), sv
                else:
                    nk_dp, nsv = (nc, ns, na, sx, ssx, nsn), sv + val
                prev = nxt.get(nk_dp)
                if prev is None or nsv > prev[0]:
                    nxt[nk_dp] = (nsv, nuc)
            dp = nxt

        top = 0
        for (sc, ss, _, sx, ssx, _), (sv, _) in dp.items():
            tot = sv
            if sx >= 0:
                xp = paying[sx]
                tot += xp["val"] if not xp["is_var_x"] else xp["x_per"] * xp["calc_x_cnt"](max(0, energy - sc))
            if ssx >= 0:
                sxp = paying[ssx]
                tot += sxp["val"] if not sxp["is_var_x"] else sxp["x_per"] * max(0, stars - ss)
            if tot > top:
                top = tot
        return free_sum + top, capped

    # Subset enumeration for FiendFire, GenShivs, OnceDmg, Replay, Waivers
    best = free_sum + free_pb_bonus
    general_live = once_dmg_info["general_live"]
    extra_gig_slots = max(0, once_dmg_info["gigant_rem"] - 1)

    for m in range(1, 1 << nk):
        chosen = [k for k in range(nk) if (m & (1 << k)) != 0]
        if free_cnt + len(chosen) > limits["max_cards"]:
            continue
        sk_u = sum(1 for k in chosen if paying[k]["is_skill"])
        if sk_u > limits["max_skills"]:
            continue
        b_u = sum(1 for k in chosen if paying[k]["is_bound"])
        if b_u > limits["max_bound"]:
            continue
        a_u = sum(1 for k in chosen if paying[k]["uses_arrow"])
        if a_u > arrows:
            continue
        n_storm = sum(1 for k in chosen if paying[k]["is_storm_of_steel"]) if shiv_mode else 0
        if n_storm > 1:
            continue
        n_ff = sum(1 for k in chosen if paying[k]["is_fiend_fire"]) if has_fiend_fire else 0
        if n_ff > 1 or (shiv_mode and n_storm + n_ff > 1):
            continue
        afford, eff_e, eff_s = apply_waivers_min_cost(
            [(paying[k]["cost"], paying[k]["star"], paying[k]["free_mask"]) for k in chosen],
            energy,
            stars,
            limits,
        )
        if not afford:
            continue

        x_items = [k for k in chosen if paying[k]["is_x"]]
        sx_items = [k for k in chosen if paying[k]["is_sx"]]
        # Compute consumed hand for FiendFire / Storm / TheMoon
        v = free_sum
        hc_tot = free_hand_consumed + sum(paying[k]["hand_consumed"] for k in chosen)
        pb = free_pb_bonus
        for k in chosen:
            it = paying[k]
            if not it["is_var_x"]:
                v += it["val"]
            if it["pb_bonus"] > pb:
                pb = it["pb_bonus"]

        rem_e = max(0, energy - eff_e)
        rem_s = max(0, stars - eff_s)
        x_val = 0
        x_dyn_dup: dict[int, int] = {}
        if x_items:
            # Put remaining energy into highest-per-hit X item
            bx = max(x_items, key=lambda k: paying[k]["x_per"] if paying[k]["is_var_x"] else 0)
            if paying[bx]["is_var_x"]:
                x_val = paying[bx]["calc_x_cnt"](rem_e)
                v += paying[bx]["x_per"] * x_val
                if x_val > 0 and paying[bx].get("x_dup_per", 0) > 0:
                    x_dyn_dup[bx] = paying[bx]["x_dup_per"] * x_val
        sx_val = 0
        if sx_items:
            bsx = max(sx_items, key=lambda k: paying[k]["x_per"] if paying[k]["is_var_x"] else 0)
            if paying[bsx]["is_var_x"]:
                sx_val = rem_s
                v += paying[bsx]["x_per"] * sx_val
                if sx_val > 0 and paying[bsx].get("x_dup_per", 0) > 0:
                    x_dyn_dup[bsx] = paying[bsx]["x_dup_per"] * sx_val

        # Replay bonus (excluding non-replayable FiendFire/X adjustment)
        rep_bonus = 0
        rep_extra: dict[int, int] = {}
        extra_shivs: dict[int, int] = {}
        if any_replay:
            rep_bonus, _, _, _, rep_extra, extra_shivs = _allocate_ranked_replay(
                chosen, paying, replay_budget, is_block_mode=False, hand_count=hand_count, x_dyn_dup=x_dyn_dup or None
            )
        if has_self_loss and any(paying[k].get("atk_self_loss", 0) > 0 for k in chosen):
            sl = calc_subset_self_loss(chosen, paying, rep_extra, buffers, beating_rem_cap)
            if sl >= player_hp:
                if any_replay and rep_extra:
                    rep_bonus, _, _, _, rep_extra, extra_shivs = _allocate_ranked_replay(
                        chosen, paying, replay_budget, is_block_mode=False, hand_count=hand_count, x_dyn_dup=x_dyn_dup or None, deprioritize_self_loss=True
                    )
                    sl = calc_subset_self_loss(chosen, paying, rep_extra, buffers, beating_rem_cap)
                if sl >= player_hp:
                    continue

        # Generated & KnifeTrap Shiv tracking + Sloth MaxCards Shiv cap (ObsEncoder.Calc.cs:5965-6095)
        free_slots_base = max(0, 10 - max(0, hand_count - 1))
        fiend_rem = 0
        for k in chosen:
            it = paying[k]
            if it["is_fiend_fire"]:
                other_cons = hc_tot - it["hand_consumed"]
                base_hits = it["fiend_hits"]
                fiend_rem = max(0, base_hits - other_cons)
                v -= (base_hits - fiend_rem) * it["fiend_per"]

        active_gen_shivs: dict[int, int] = {}
        active_kt_shivs: dict[int, int] = {}
        if shiv_mode:
            total_gen_shivs = sum(paying[k]["gen_shivs"] for k in chosen if not paying[k]["is_knife_trap"])
            total_kt_shivs = 0
            for k in chosen:
                it = paying[k]
                if it["is_storm_of_steel"]:
                    other_cons = hc_tot - it["hand_consumed"]
                    storm_rem = max(0, it["gen_shivs"] - other_cons)
                    storm_drop = it["gen_shivs"] - storm_rem
                    v -= storm_drop * it["gen_shiv_dmg"]
                    total_gen_shivs -= storm_drop
                    active_gen_shivs[k] = storm_rem
                    if storm_rem == 0:
                        pb = max([free_pb_bonus] + [paying[j]["pb_bonus"] for j in chosen if j != k])
                elif it["is_the_moon"]:
                    other_cons = max(0, hc_tot - it["hand_consumed"])
                    moon_shivs = min(10, free_slots_base + other_cons)
                    add_moon = max(0, moon_shivs - it["gen_shivs"])
                    v += add_moon * it["gen_shiv_dmg"]
                    total_gen_shivs += add_moon
                    active_gen_shivs[k] = moon_shivs
                elif it["gen_shivs"] > 0 and not it["is_knife_trap"]:
                    add_extra = extra_shivs.get(k, 0) if limits["max_cards"] < (1 << 29) else 0
                    total_gen_shivs += add_extra
                    active_gen_shivs[k] = it["gen_shivs"] + add_extra
                elif it["is_knife_trap"] and it.get("kt_shiv_dmgs"):
                    kt_plays = it["plays"] + rep_extra.get(k, 0)
                    kt_cnt = len(it["kt_shiv_dmgs"]) * kt_plays
                    active_kt_shivs[k] = kt_cnt
                    total_kt_shivs += kt_cnt

            rem_plays = limits["max_cards"] - (free_cnt + len(chosen))
            if limits["max_cards"] < (1 << 29) and (total_gen_shivs + total_kt_shivs) > rem_plays:
                all_gen_dmg = 0
                non_gen_pb = free_pb_bonus
                for k in chosen:
                    it = paying[k]
                    if active_gen_shivs.get(k, 0) > 0:
                        all_gen_dmg += active_gen_shivs[k] * it["gen_shiv_dmg"]
                    elif active_kt_shivs.get(k, 0) > 0:
                        kt_plays = it["plays"] + rep_extra.get(k, 0)
                        all_gen_dmg += kt_plays * sum(it["kt_shiv_dmgs"])
                    elif it["pb_bonus"] > non_gen_pb:
                        non_gen_pb = it["pb_bonus"]
                v -= all_gen_dmg
                left = max(0, rem_plays)
                best_gen_pb = 0
                used_gen: set[int] = set()
                kt_next_j = {k: 0 for k in chosen if active_kt_shivs.get(k, 0) > 0}
                new_gen_shivs: dict[int, int] = {}
                new_kt_shivs: dict[int, int] = {}
                while left > 0:
                    best_k = -1
                    best_dmg = -1
                    best_cnt = 0
                    best_is_kt = False
                    for k in chosen:
                        it = paying[k]
                        if k not in used_gen and active_gen_shivs.get(k, 0) > 0:
                            dmg = it["gen_shiv_dmg"]
                            if best_k < 0 or dmg > best_dmg or (dmg == best_dmg and it["pb_bonus"] > paying[best_k]["pb_bonus"]):
                                best_k = k
                                best_dmg = dmg
                                best_cnt = active_gen_shivs[k]
                                best_is_kt = False
                        elif k in kt_next_j and kt_next_j[k] < len(it["kt_shiv_dmgs"]):
                            dmg = it["kt_shiv_dmgs"][kt_next_j[k]]
                            cnt = it["plays"] + rep_extra.get(k, 0)
                            if best_k < 0 or dmg > best_dmg or (dmg == best_dmg and it["pb_bonus"] > paying[best_k]["pb_bonus"]):
                                best_k = k
                                best_dmg = dmg
                                best_cnt = cnt
                                best_is_kt = True
                    if best_k < 0:
                        break
                    take = min(left, best_cnt)
                    v += take * best_dmg
                    left -= take
                    if best_is_kt:
                        kt_next_j[best_k] += 1
                        new_kt_shivs[best_k] = new_kt_shivs.get(best_k, 0) + take
                    else:
                        used_gen.add(best_k)
                        new_gen_shivs[best_k] = take
                    if paying[best_k]["pb_bonus"] > best_gen_pb:
                        best_gen_pb = paying[best_k]["pb_bonus"]
                pb = max(non_gen_pb, best_gen_pb)
                active_gen_shivs = new_gen_shivs
                active_kt_shivs = new_kt_shivs

        # OnceDmg bonus (EvalOnceDmgBonus)
        once_b = pb
        if once_dmg_info["active"]:
            srcs = []
            for k in chosen:
                it = paying[k]
                if it["is_fiend_fire"]:
                    if fiend_rem > 0:
                        srcs.append((
                            it["fam"],
                            True,
                            1,
                            fiend_rem * it["once_x_per_g"],
                            fiend_rem * it.get("once_x_per_a", 0),
                            fiend_rem * it.get("once_x_per_ga", it["once_x_per_g"]),
                            0,
                            0,
                            fiend_rem * it["once_x_per_gig"],
                            fiend_rem * it["once_x_per_vig"],
                        ))
                elif it["is_x"] and it["is_var_x"]:
                    if x_val > 0:
                        srcs.append((
                            it["fam"],
                            True,
                            1,
                            x_val * it["once_x_per_g"],
                            x_val * it.get("once_x_per_a", 0),
                            x_val * it.get("once_x_per_ga", it["once_x_per_g"]),
                            0,
                            0,
                            x_val * it["once_x_per_gig"],
                            x_val * it["once_x_per_vig"],
                        ))
                elif it["is_sx"] and it["is_var_x"]:
                    if sx_val > 0:
                        srcs.append((
                            it["fam"],
                            True,
                            1,
                            sx_val * it["once_x_per_g"],
                            sx_val * it.get("once_x_per_a", 0),
                            sx_val * it.get("once_x_per_ga", it["once_x_per_g"]),
                            0,
                            0,
                            sx_val * it["once_x_per_gig"],
                            sx_val * it["once_x_per_vig"],
                        ))
                else:
                    plays_k = it["plays"] + rep_extra.get(k, 0)
                    if it["once_g"] > 0 or it["once_a"] > 0 or it["once_s"] > 0 or it["once_gig"] > 0 or it["once_vig"] > 0:
                        srcs.append((it["fam"], True, plays_k, it["once_g"], it["once_a"], it["once_ga"], it["once_s"], it["once_gs"], it["once_gig"], it["once_vig"]))
                sh_cnt = active_kt_shivs.get(k, 0) if it["is_knife_trap"] else active_gen_shivs.get(k, 0)
                if sh_cnt > 0 and (it["once_sh_g"] > 0 or it["pb_bonus"] > 0 or it["once_sh_vig"] > 0):
                    srcs.append((2, not it["is_attack"], sh_cnt, it["once_sh_g"], 0, 0, it["pb_bonus"], it["once_sh_gs"], it["once_sh_gig"], it["once_sh_vig"]))

            if srcs:
                max_a = max((s[4] for s in srcs), default=0)
                max_s = max([pb] + [s[6] for s in srcs])
                max_v = max((s[9] for s in srcs if s[0] != 3), default=0)
                if not general_live:
                    once_b = max_a + max_s
                else:
                    best_od = max_a + max_s
                    for i0, (fam0, can0, _pl0, g0, _a0, ga0, _s0, gs0, _gig0, _vig0) in enumerate(srcs):
                        if not can0:
                            continue
                        if fam0 == 1:
                            cur = ga0 + max_s
                        elif fam0 == 2:
                            cur = gs0 + max_a
                        elif fam0 == 3:
                            cur = g0 + max_a + max_s + max_v
                        else:
                            cur = g0 + max_a + max_s
                        if extra_gig_slots > 0:
                            g_rem = [[s[2] - (1 if idx == i0 else 0), s[8]] for idx, s in enumerate(srcs)]
                            slots = extra_gig_slots
                            while slots > 0:
                                bj, bv = -1, 0
                                for idx, (rem_j, gig_j) in enumerate(g_rem):
                                    if rem_j > 0 and gig_j > bv:
                                        bv, bj = gig_j, idx
                                if bj < 0:
                                    break
                                tk = min(slots, g_rem[bj][0])
                                cur += tk * bv
                                g_rem[bj][0] -= tk
                                slots -= tk
                        if cur > best_od:
                            best_od = cur
                    once_b = best_od

        tot = v + rep_bonus + once_b
        if tot > best:
            best = tot
    return best, capped


def estimate_max_hits_reachable(
    cand_items: list[dict[str, Any]],
    *,
    energy: int,
    stars: int,
    arrows: int,
    limits: dict[str, int],
    chem_x_bonus: int,
    eot_hits_cnt: int,
) -> int:
    """Exact port of ObsEncoder.Calc5.cs:955-1009 (EstimateMaxHitsReachable)."""
    if limits["max_cards"] <= 0:
        return eot_hits_cnt
    rem_e = energy
    rem_s = stars
    rem_a = arrows
    rem_c = limits["max_cards"]
    rem_b = limits["max_bound"]
    hits = eot_hits_cnt
    for it in cand_items:
        if rem_c <= 0:
            break
        if it["is_skill"] and limits["max_skills"] <= 0:
            continue
        if it["is_bound"] and rem_b <= 0:
            continue
        h = 0
        if it["aims"] and it["has_dmg_or_var"]:
            if (it["is_x"] or it["is_sx"]) and not it["has_explicit_hits"]:
                xv = (rem_e if it["is_x"] else rem_s) + (chem_x_bonus if it["is_x"] else 0)
                if it["is_plus_one_x"]:
                    xv += 1
                if it["is_drill"] and xv >= 4:
                    xv *= 2
                h = max(0, xv) * it["replay_mult"]
            else:
                h = max(1, it.get("est_base_hits", it["base_hits"])) * it["replay_mult"]
        est_gs = it.get("est_gen_shivs", 0 if it.get("is_knife_trap") else it["gen_shivs"])
        if est_gs > 0:
            h += est_gs
        if h <= 0:
            continue
        cost = 0 if it["free_mask"] != 0 else it["cost"]
        scost = 0 if it["free_mask"] != 0 else it["star"]
        acost = 1 if it["uses_arrow"] else 0
        if cost <= rem_e and scost <= rem_s and acost <= rem_a:
            rem_e = 0 if it["is_x"] else (rem_e - cost)
            rem_s = 0 if it["is_sx"] else (rem_s - scost)
            rem_a -= acost
            rem_c -= 1
            if it["is_bound"] and rem_b < (1 << 29):
                rem_b -= 1
            hits += h
    return hits


def solve_calc6_surrounded(
    foes: list[int],
    foe_pw: dict[int, dict[int, int]],
    inc_from: dict[int, int],
    hits_meta: list[tuple[int, bool, bool, int, dict[str, Any] | None]],
    foe_stats: list[tuple[int, bool, bool, int, bool, bool]],  # (str, weak, backstab, enrage, debilitate, vuln)
    *,
    facing_code: int | None,  # 0=Right, 1=Left, None=not surrounded
    back_left_id: int,
    back_right_id: int,
    crab_rage_id: int,
    paper_krane: bool,
    target_vuln: bool,
    cruelty_amt: int,
    hittable: dict[int, bool],
    player_side: bool,
    cand_items: list[dict[str, Any]],
    energy: int,
    stars: int,
    arrows: int,
    limits: dict[str, int],
    hp: int,
    a_now: int,
    a_best: int,
    loss_now: int,
    loss_min: int,
    wuppy_hp: int,
    osty_hp: int,
    intangible: bool,
    tungsten_rod: bool,
    beating_rem_cap: int,
    buffers: int,
    thorns: int,
    reflect: int,
    flame_barrier: int,
    player_doom: int,
    foe_hp: list[int],
    foe_blk: list[int],
    foe_can_die: list[bool],
    foe_explosive: list[int],
    sim_hits: list[tuple[int, bool, bool, int, bool]],
    player_tainted_amt: int = 0,
    target_colossus: bool = False,
) -> dict[str, Any]:
    """Exact port of ObsEncoder.Calc6.cs:3091-3254 (SolveCalc6Surrounded)."""
    n_foe = len(foes)
    partner_enr = [False] * n_foe
    partner_str = [0] * n_foe
    self_crab = [0] * n_foe
    tot_crab = 0
    for f, er in enumerate(foes):
        if crab_rage_id > 0 and crab_rage_id in foe_pw[er]:
            # CrabRagePower DynamicVars.Strength defaults to 6 (Power.amount in export is 0)
            amt = foe_pw[er][crab_rage_id]
            self_crab[f] = amt if amt > 0 else 6
            tot_crab += 1
    if tot_crab > 0:
        for f in range(n_foe):
            mx = 0
            for j in range(n_foe):
                if j != f and self_crab[j] > 0:
                    partner_enr[f] = True
                    if self_crab[j] > mx:
                        mx = self_crab[j]
            partner_str[f] = mx

    foe_inc_flipped = [inc_from[er] for er in foes]
    foe_is_backstab = [False] * n_foe
    if facing_code is None:
        return {
            "partner_enr": partner_enr,
            "partner_str": partner_str,
            "foe_is_backstab": foe_is_backstab,
            "foe_inc_flipped": foe_inc_flipped,
            "surrounded_facing": 0,  # NONE
            "face_flip_delta": 0,
            "hp_loss_now_if_flipped": loss_now,
            "hp_loss_min_if_flipped": loss_min,
            "can_flip_facing": False,
        }

    facing_right = (facing_code == 0)
    surr_enum = 1 if facing_right else 2  # SurroundedFacing6: RIGHT=1, LEFT=2
    has_opp_hittable = False
    foe_side_sign = [0] * n_foe
    for f, er in enumerate(foes):
        ep = foe_pw[er]
        is_left = back_left_id > 0 and back_left_id in ep
        is_right = back_right_id > 0 and back_right_id in ep
        backstab = (facing_right and is_left) or ((not facing_right) and is_right)
        faced = (facing_right and is_right) or ((not facing_right) and is_left)
        foe_is_backstab[f] = backstab
        if backstab:
            foe_side_sign[f] = 1
            if hittable[er]:
                has_opp_hittable = True
        elif faced:
            foe_side_sign[f] = -1

    can_flip = False
    if player_side and has_opp_hittable and limits["max_cards"] > 0:
        for it in cand_items:
            if not it["is_any_enemy"]:
                continue
            if it["is_skill"] and limits["max_skills"] <= 0:
                continue
            if it["is_bound"] and limits["max_bound"] <= 0:
                continue
            if it["uses_arrow"] and arrows <= 0:
                continue
            cc = 0 if it["free_mask"] != 0 else it["cost"]
            cs = 0 if (it["free_mask"] & 1) != 0 else it["star"]
            if (it["is_x"] or cc <= energy) and (it["is_sx"] or cs <= stars):
                can_flip = True
                break

    if not sim_hits:
        return {
            "partner_enr": partner_enr,
            "partner_str": partner_str,
            "foe_is_backstab": foe_is_backstab,
            "foe_inc_flipped": foe_inc_flipped,
            "surrounded_facing": surr_enum,
            "face_flip_delta": 0,
            "hp_loss_now_if_flipped": loss_now,
            "hp_loss_min_if_flipped": loss_min,
            "can_flip_facing": can_flip,
        }

    foe_inc_flipped = [0] * n_foe
    flipped_hits = []
    tot_flipped = 0
    base_inc = sum(inc_from.values())
    for hi, (hdmg, hpow, _hunblk, sf, imeta) in enumerate(hits_meta):
        flipped = hdmg
        if hpow and 0 <= sf < n_foe and foe_side_sign[sf] != 0 and imeta is not None:
            if imeta.get("effective_damage_flipped") is not None:
                flipped = max(0, int(imeta["effective_damage_flipped"]))
            else:
                fs = foe_stats[sf]
                fstr, fweak, fback, _, fdeb = fs[:5]
                fvln = fs[5] if len(fs) > 5 else False
                flipped = recalc_foe_hit_with_delta(
                    imeta,
                    hdmg,
                    0,
                    attacker_str=fstr,
                    attacker_weak=fweak,
                    paper_krane=paper_krane,
                    target_vuln=target_vuln,
                    cruelty_amt=cruelty_amt,
                    is_backstabbing=fback,
                    flip_backstab=foe_side_sign[sf],
                    intangible=False,
                    player_tainted_amt=player_tainted_amt,
                    attacker_debilitate=fdeb,
                    attacker_vuln=fvln,
                    target_colossus=target_colossus,
                )
        flipped_hits.append(flipped)
        if 0 <= sf < n_foe and (hpow or hdmg > 0):
            foe_inc_flipped[sf] += flipped
            tot_flipped += flipped

    delta = base_inc - tot_flipped
    ln_flip = sim_loss(
        sim_hits,
        a_now,
        hp,
        wuppy_hp=wuppy_hp,
        osty_hp=osty_hp,
        intangible=intangible,
        tungsten_rod=tungsten_rod,
        beating_rem_cap=beating_rem_cap,
        buffers=buffers,
        thorns=thorns,
        reflect=reflect,
        flame_barrier=flame_barrier,
        foe_hp=foe_hp,
        foe_blk=foe_blk,
        foe_can_die=foe_can_die,
        foe_explosive=foe_explosive,
        hit_dmg_override=flipped_hits,
        player_doom=player_doom,
    )
    lm_flip = min(
        ln_flip,
        sim_loss(
            sim_hits,
            a_best,
            hp,
            wuppy_hp=wuppy_hp,
            osty_hp=osty_hp,
            intangible=intangible,
            tungsten_rod=tungsten_rod,
            beating_rem_cap=beating_rem_cap,
            buffers=buffers,
            thorns=thorns,
            reflect=reflect,
            flame_barrier=flame_barrier,
            foe_hp=foe_hp,
            foe_blk=foe_blk,
            foe_can_die=foe_can_die,
            foe_explosive=foe_explosive,
            hit_dmg_override=flipped_hits,
            player_doom=player_doom,
        ),
    )
    return {
        "partner_enr": partner_enr,
        "partner_str": partner_str,
        "foe_is_backstab": foe_is_backstab,
        "foe_inc_flipped": foe_inc_flipped,
        "surrounded_facing": surr_enum,
        "face_flip_delta": delta,
        "hp_loss_now_if_flipped": ln_flip,
        "hp_loss_min_if_flipped": lm_flip,
        "can_flip_facing": can_flip,
    }


def solve_foe_damage_slippery(
    items: list[dict[str, Any]],
    *,
    e_blk: int,
    slip_amt: int,
    eot_hits: list[int],
    energy: int,
    stars: int,
    arrows: int,
    limits: dict[str, int],
    max_items: int,
    hand_count: int,
    chem_x_bonus: int,
    once_dmg_info: dict[str, Any],
    sim_slippery_optimal_fn: Any,
    sim_slippery_fixed_fn: Any,
    calc_post_slip_poison_fn: Any,
    replay_budget: dict[str, int] | None = None,
    player_hp: int = 1 << 29,
    buffers: int = 0,
    beating_rem_cap: int = 1 << 30,
) -> tuple[int, int, int, int, int, bool]:
    """Exact port of ObsEncoder.Calc5.cs:545-954 (CalcDamageSlippery).

    Returns (reach_total, slip_hp_dmg, slip_rem_after, max_hits_slip, post_slip_poison, capped).
    """
    has_fiend = any(it["is_fiend_fire"] for it in items)
    has_storm = any(it["is_storm_of_steel"] for it in items)
    has_moon = any(it["is_the_moon"] for it in items)
    has_self_loss = any(it.get("atk_self_loss", 0) > 0 for it in items)
    any_replay = bool(
        replay_budget
        and (
            replay_budget["any_dup"] > 0
            or replay_budget["any_echo"] > 0
            or replay_budget["any_axe"] > 0
            or replay_budget["skill_burst"] > 0
            or replay_budget["atk_onetwo"] > 0
            or replay_budget["wah_cho_ki"] > 0
        )
    )

    def _slip_replay_applies(it: dict[str, Any]) -> bool:
        if not any_replay or replay_budget is None:
            return False
        return (
            replay_budget["any_dup"] > 0
            or replay_budget["any_echo"] > 0
            or replay_budget["any_axe"] > 0
            or (replay_budget["skill_burst"] > 0 and it["is_skill"])
            or (replay_budget["atk_onetwo"] > 0 and it["is_attack"])
            or (replay_budget["wah_cho_ki"] > 0 and it["is_wah_cho"])
        )

    total_replay_slots = (
        replay_budget["any_dup"]
        + replay_budget["any_echo"]
        + replay_budget["any_axe"]
        + replay_budget["atk_onetwo"]
        + replay_budget["skill_burst"]
        + replay_budget["wah_cho_ki"]
    ) if (any_replay and replay_budget is not None) else 0
    has_waivers = (
        limits["free_both"] > 0
        or limits["free_eng"] > 0
        or limits["free_skl"] > 0
        or limits["free_atk"] > 0
        or limits["free_pwr"] > 0
        or limits["free_eth"] > 0
    )
    track_cnt = limits["max_cards"] < (1 << 29)
    track_skl = limits["max_skills"] < (1 << 29)
    track_bnd = limits["max_bound"] < (1 << 29)

    free_hits: list[int] = []
    free_cnt = 0
    free_hand_cons = 0
    free_once_bonus = 0
    paying: list[dict[str, Any]] = []

    for it in items:
        if it["is_skill"] and limits["max_skills"] <= 0:
            continue
        if it["is_bound"] and limits["max_bound"] <= 0:
            continue
        tot_h = (it["base_hits"] * it["replay_mult"] if it["aims"] else 0) + it["gen_shivs"]
        if it["is_var_x"] and it["aims"] and it["pe_full"] > 0:
            est_x = it["calc_x_cnt"](stars if it["is_sx"] else energy) * it["replay_mult"]
            tot_h = max(tot_h, est_x)
        if tot_h <= 0 and not (it["is_the_moon"] and limits["max_cards"] > 1 and it["gen_shiv_dmg"] > 0):
            continue
        must_opt = (
            it["free_mask"] != 0
            or it["is_x"]
            or it["is_sx"]
            or it["uses_arrow"]
            or it["cost"] > 0
            or it["star"] > 0
            or track_cnt
            or (it["is_skill"] and track_skl)
            or (it["is_bound"] and track_bnd)
            or has_storm
            or has_fiend
            or has_moon
            or it["once_max"] > 0
            or _slip_replay_applies(it)
            or it.get("atk_self_loss", 0) > 0
        )
        if not must_opt:
            n_ch = it["base_hits"] * it["replay_mult"] if (it["aims"] and it["pe_base"] > 0) else 0
            free_hits.extend([it["pe_base"]] * n_ch)
            free_hits.extend([it["gen_shiv_dmg"]] * it["gen_shivs"])
            free_cnt += 1
            free_hand_cons += it["hand_consumed"]
            if once_dmg_info["active"] and it["aims"] and it["pe_full"] > it["pe_base"]:
                free_once_bonus = max(free_once_bonus, it["pe_full"] - it["pe_base"])
        else:
            est = (it["base_hits"] * it["replay_mult"] * max(1, it["pe_full"]) if it["aims"] else 0) + it["gen_shivs"] * max(1, it["gen_shiv_dmg"]) + tot_h * 20
            c_it = dict(it)
            c_it["_sort_est"] = est
            paying.append(c_it)

    capped = len(paying) > max_items
    if capped:
        paying.sort(key=lambda r: (-r["_sort_est"], r["pos"]))
        paying = paying[:max_items]
    nk = len(paying)

    eot_pos = [d for d in eot_hits if d > 0]
    if nk == 0 and not free_hits:
        tot_s, hp_s, rem_s = sim_slippery_fixed_fn(eot_pos, e_blk, slip_amt)
        return tot_s, hp_s, rem_s, len(eot_pos), calc_post_slip_poison_fn(rem_s), capped

    best_tot = -1
    best_hp = -1
    best_rem = slip_amt + 1
    best_poison = 0
    best_max_hits = len(eot_pos) + len(free_hits)

    for m in range(0, 1 << nk):
        chosen = [k for k in range(nk) if (m & (1 << k)) != 0]
        if free_cnt + len(chosen) > limits["max_cards"]:
            continue
        if sum(1 for k in chosen if paying[k]["is_skill"]) > limits["max_skills"]:
            continue
        if sum(1 for k in chosen if paying[k]["is_bound"]) > limits["max_bound"]:
            continue
        if sum(1 for k in chosen if paying[k]["uses_arrow"]) > arrows:
            continue
        if sum(1 for k in chosen if paying[k]["is_storm_of_steel"]) > 1:
            continue
        if sum(1 for k in chosen if paying[k]["is_fiend_fire"]) > 1:
            continue
        afford, eff_e, eff_s = apply_waivers_min_cost(
            [(paying[k]["cost"], paying[k]["star"], paying[k]["free_mask"]) for k in chosen],
            energy,
            stars,
            limits,
        )
        if not afford:
            continue
        if has_self_loss and calc_subset_self_loss(chosen, paying, None, buffers, beating_rem_cap) >= player_hp:
            continue

        rem_e = max(0, energy - eff_e)
        rem_s = max(0, stars - eff_s)
        hc_tot = free_hand_cons + sum(paying[k]["hand_consumed"] for k in chosen)
        x_items = [k for k in chosen if paying[k]["is_x"]]
        sx_items = [k for k in chosen if paying[k]["is_sx"]]
        x_val = paying[x_items[0]]["calc_x_cnt"](rem_e) if (x_items and paying[x_items[0]]["is_var_x"]) else 0
        sx_val = rem_s if (sx_items and paying[sx_items[0]]["is_var_x"]) else 0

        best_once_bonus = free_once_bonus
        if once_dmg_info["active"] and chosen:
            for k in chosen:
                it = paying[k]
                if it["aims"] and it["pe_full"] > it["pe_base"]:
                    best_once_bonus = max(best_once_bonus, it["pe_full"] - it["pe_base"])

        rem_card_cap = (1 << 29) if limits["max_cards"] >= (1 << 29) else max(0, limits["max_cards"] - (free_cnt + len(chosen)))
        replay_slots_left = total_replay_slots
        hits_sub = list(free_hits)
        for k in chosen:
            it = paying[k]
            extra_rep = 0
            if (
                replay_slots_left > 0
                and _slip_replay_applies(it)
                and not it["is_fiend_fire"]
                and not it.get("is_flak_cannon")
                and not it.get("is_osty_sac")
            ):
                extra_rep = 1
                replay_slots_left -= 1
            if it["aims"] and it["pe_base"] > 0:
                if it["is_fiend_fire"]:
                    n_first = max(0, it["fiend_hits"] - (hc_tot - it["hand_consumed"]))
                    rep_k = 1
                elif it["is_var_x"]:
                    n_first = max(0, x_val if it["is_x"] else sx_val)
                    rep_k = it["replay_mult"] + extra_rep
                else:
                    n_first = max(0, it["base_hits"])
                    rep_k = it["replay_mult"] + extra_rep
                if n_first > 0:
                    hits_sub.extend([it["pe_base"]] * (n_first * rep_k))
            sh_cnt = it["gen_shivs"]
            if it["is_storm_of_steel"]:
                sh_cnt = max(0, sh_cnt - (hc_tot - it["hand_consumed"]))
            elif it["is_the_moon"]:
                sh_cnt = min(10, sh_cnt + max(0, hc_tot - it["hand_consumed"]))
            if sh_cnt > 0 and it["gen_shiv_dmg"] > 0 and rem_card_cap > 0:
                use_sh = min(sh_cnt, rem_card_cap)
                if rem_card_cap < (1 << 29):
                    rem_card_cap -= use_sh
                hits_sub.extend([it["gen_shiv_dmg"]] * use_sh)

        if best_once_bonus > 0 and hits_sub:
            max_i = max(range(len(hits_sub)), key=lambda idx: hits_sub[idx])
            hits_sub[max_i] += best_once_bonus

        hits_sub.extend(eot_pos)
        if len(hits_sub) > best_max_hits:
            best_max_hits = len(hits_sub)
        tot_s, hp_s, rem_s_sub = sim_slippery_optimal_fn(hits_sub, e_blk, slip_amt)
        if (hp_s, tot_s, -rem_s_sub) > (best_hp, best_tot, -best_rem):
            best_tot, best_hp, best_rem = tot_s, hp_s, rem_s_sub
            best_poison = calc_post_slip_poison_fn(rem_s_sub)

    if best_tot < 0:
        tot_s, hp_s, rem_s = sim_slippery_fixed_fn(eot_pos, e_blk, slip_amt)
        return tot_s, hp_s, rem_s, best_max_hits, calc_post_slip_poison_fn(rem_s), capped
    return best_tot, best_hp, best_rem, best_max_hits, best_poison, capped


def estimate_bonus_hand_block(
    pot_hand_cards: list[dict[str, Any]],
    hand_extra: list[dict[str, Any]],
    *,
    energy: int,
    limits: dict[str, int],
    extra_energy: int,
    extra_dex: int,
) -> int:
    """Port of ObsEncoder.Calc5.cs:1640-1715 (EstimateBonusHandBlock)."""
    if limits["max_cards"] <= 0 or not hand_extra:
        return 0
    if extra_dex > 0:
        rem_e = energy + extra_energy
        rem_c = limits["max_cards"]
        rem_skl = limits["max_skills"]
        bonus = 0
        for hc in hand_extra:
            if rem_c <= 0:
                break
            if (not hc["gains_block"]) or hc["is_x"] or hc["is_sx"]:
                continue
            if hc["is_skill"] and rem_skl <= 0:
                continue
            cost = max(0, hc["eff_cost"])
            if cost > rem_e:
                continue
            rem_e -= cost
            rem_c -= 1
            if hc["is_skill"]:
                rem_skl -= 1
            bonus += extra_dex * max(1, 1 + max(0, hc["replay"]))
        return bonus
    if extra_energy > 0 and pot_hand_cards:
        def _solve_simple(budget: int) -> int:
            max_b = min(max(0, budget), 31)
            dp = [0] * (max_b + 1)
            for idx, hc in enumerate(hand_extra):
                if (not hc["gains_block"]) or hc["is_x"] or hc["is_sx"]:
                    continue
                if hc["is_skill"] and limits["max_skills"] <= 0:
                    continue
                cost = max(0, hc["eff_cost"])
                if cost > max_b:
                    continue
                pc = pot_hand_cards[idx] if idx < len(pot_hand_cards) else None
                blk = int((pc.get("blk_by_dex") or {}).get(0, 0)) if pc else 0
                if blk <= 0:
                    continue
                blk *= max(1, 1 + max(0, hc["replay"]))
                for e in range(max_b, cost - 1, -1):
                    cand = dp[e - cost] + blk
                    if cand > dp[e]:
                        dp[e] = cand
            return dp[max_b]

        return max(0, _solve_simple(energy + extra_energy) - _solve_simple(energy))
    return 0


def encode_pot_calc(
    *,
    pot_rows_info: list[dict[str, Any]],
    pot_eval_ctx: dict[str, Any],
    player_side: bool,
    hp: int,
    max_hp: int,
    cur_block: int,
    base_block_reach: int,
    base_end_block: int,
    base_loss_min: int,
    energy: int,
    stars: int,
    arrows: int,
    limits: dict[str, int],
    intangible: bool,
    wuppy_hp: int,
    osty_hp: int,
    osty_missing: bool,
    tungsten_rod: bool,
    beating_rem_cap: int,
    buffers: int,
    thorns: int,
    reflect: int,
    flame_barrier: int,
    player_doom: int,
    skip_enemy_turn: bool,
    shadowmeld_amt: int,
    orichalcum: bool,
    ori_blk: int,
    fake_orichalcum: bool,
    fake_ori_blk: int,
    paper_krane: bool,
    target_vuln: bool,
    cruelty_amt: int,
    player_tainted_amt: int,
    has_no_draw: bool,
    hand_cnt: int,
    draw_cnt: int,
    disc_cnt: int,
    orb_capacity: int,
    potion_slots_count: int,
    owned_pot_count: int,
    rt_str_gain: int,
    bb_dex_gain: int,
    has_sozu: bool,
    foes_info: list[dict[str, Any]],
    foe_hp_list: list[int],
    foe_blk_list: list[int],
    foe_can_die: list[bool],
    foe_explosive_list: list[int],
    sim_hits: list[tuple[int, bool, bool, int, bool]],
    hits_meta: list[tuple[int, bool, bool, int, dict[str, Any] | None]],
    foe_stats: list[list[Any]],
    all_req_can_end: bool,
    use_primary_rule: bool,
    req_total_foes: int,
    base_foe_kills: int,
    base_req_kills: int,
    base_req_passive_kills: int,
    any_secondary_attacking: bool,
    hand_extra: list[dict[str, Any]],
    discard_extra: list[dict[str, Any]],
    draw_extra: list[dict[str, Any]],
    sim_slippery_fixed_fn: Any,
    flags_cls: Any,
    use_calc6r5: bool = False,
    target_colossus: bool = False,
) -> list[list[int]]:
    """Exact port of ObsEncoder.Calc5.cs:1717-2900 + ObsEncoder.Calc6r5.cs:1635-2595."""
    if not pot_rows_info:
        return []

    n_living_foes = len(foes_info)
    foe_rows = [fi["row"] for fi in foes_info]
    base_mid_turn_blk = cur_block + base_block_reach
    base_lethal_unav = base_loss_min >= hp
    hand_free = max(0, 10 - hand_cnt)

    pot_hand_cards = pot_eval_ctx.get("pot_hand_cards") or []
    pot_discard_cards = pot_eval_ctx.get("pot_discard_cards") or []
    pot_draw_cards = pot_eval_ctx.get("pot_draw_cards") or []
    unpowered_block = pot_eval_ctx.get("unpowered_block") or {}
    direct_hits_map = pot_eval_ctx.get("direct_hits") or {}
    power_given_map = pot_eval_ctx.get("power_given") or {}
    hand_upgradable = int(pot_eval_ctx.get("hand_upgradable", 0))

    def _sim_c5_loss(
        mid_blk: int,
        eot_blk: int,
        *,
        use_intang: bool = intangible,
        use_buf: int = buffers,
        use_osty: int = osty_hp,
        use_thorns: int = thorns,
        use_skip_enemy: bool = skip_enemy_turn,
        hit_ovr: list[int] | None = None,
        foe_dead_ovr: list[bool] | None = None,
        extra_self_dmg: int = 0,
        extra_exp_hits: list[int] | None = None,
    ) -> int:
        mid_hits: list[int] = []
        if extra_self_dmg > 0:
            mid_hits.append(extra_self_dmg)
        if extra_exp_hits:
            mid_hits.extend(h for h in extra_exp_hits if h > 0)
        eff_dead = foe_dead_ovr
        if use_skip_enemy and n_living_foes > 0:
            eff_dead = [True] * n_living_foes
        return sim_loss(
            sim_hits,
            mid_blk + eot_blk,
            hp,
            wuppy_hp=wuppy_hp,
            osty_hp=use_osty,
            intangible=use_intang,
            tungsten_rod=tungsten_rod,
            beating_rem_cap=beating_rem_cap,
            buffers=use_buf,
            thorns=use_thorns,
            reflect=reflect,
            flame_barrier=flame_barrier,
            foe_hp=foe_hp_list,
            foe_blk=foe_blk_list,
            foe_can_die=foe_can_die,
            foe_explosive=foe_explosive_list,
            hit_dmg_override=hit_ovr,
            player_doom=player_doom,
            foe_dead_override=eff_dead,
            mid_turn_unpowered_hits=mid_hits,
            eot_block_split=eot_blk,
        )

    def _ori_loss_adjust(add_blk_now: int, cur_eot: int) -> int:
        if add_blk_now > 0 and cur_block == 0 and base_block_reach == 0 and (orichalcum or fake_orichalcum):
            ol = (ori_blk if orichalcum else 0) + (fake_ori_blk if fake_orichalcum else 0)
            if shadowmeld_amt > 0:
                ol = _apply_shadowmeld(ol, shadowmeld_amt)
            return max(0, cur_eot - ol)
        return cur_eot

    def _is_pot_card_playable(ce: dict[str, Any]) -> bool:
        if not ce["playable_type"]:
            return False
        if ce["is_unplayable_kw"] or ce["canonical_cost"] < 0:
            return False
        if ce["is_skill"] and limits["max_skills"] <= 0:
            return False
        if ce["is_bound"] and limits["max_bound"] <= 0:
            return False
        if ce["uses_arrow"] and arrows <= 0:
            return False
        if osty_missing and (ce["is_osty_atk"] or ce["is_sacrifice"]):
            return False
        return True

    def _calc_pot_dmg_on_foe(
        f: int,
        pc: dict[str, Any] | None,
        ce: dict[str, Any],
        plays_count: int,
        str_d: int,
        aim_d: int,
        skip_once: bool,
    ) -> tuple[int, int]:
        if pc is None or not ce["aims_foe"] or (ce["is_random"] and sum(1 for fi in foes_info if fi["hittable"]) != 1):
            return 0, 0
        if ce["is_pacts_end"] and ce["pacts_end_blocked"]:
            return 0, 0
        slot = foes_info[f]["slot"]
        dv_map = pc.get("dmg_variants") or {}
        slot_d = dv_map.get((str_d, aim_d, skip_once)) or dv_map.get((str_d, aim_d, False)) or dv_map.get((0, 0, skip_once))
        if not slot_d:
            return 0, 0
        per_hit = int(slot_d.get(slot, 0))
        if per_hit <= 0:
            return 0, 0
        total_hits = max(1, ce["hits"]) * plays_count
        fi = foes_info[f]
        e_blk = max(0, fi["block"])
        rem_blk = max(0, e_blk - fi["dmg_reach"])
        slip = fi["slippery"]
        if slip > 0:
            nh = min(total_hits, 32)
            tot_d, hp_d, _ = sim_slippery_fixed_fn([per_hit] * nh, rem_blk, slip)
        else:
            tot_d = per_hit * total_hits
            hp_d = max(0, tot_d - rem_blk)
        hs = fi["hs_rem"]
        if hs >= 0:
            tot_d = min(tot_d, e_blk + hs)
            hp_d = min(hp_d, max(0, hs - fi["hp_dmg_reach"]))
        return tot_d, hp_d

    def _eval_foe_impact(f: int, extra_hp: int) -> tuple[bool, bool, bool, bool]:
        fi = foes_info[f]
        ehp = fi["hp"]
        can_die = ehp >= 0 and fi["can_die_pot"]
        prev_kill = fi["kill_before_act"] or (fi["is_adaptable"] and (fi["dies_orb"] or fi["dies_poison"]))
        enables = can_die and (not prev_kill) and extra_hp > 0 and (extra_hp + fi["hp_dmg_reach"] + fi["post_slip_poison"]) >= ehp
        en_wins = False
        if all_req_can_end and req_total_foes > 0 and enables:
            req_f = (not use_primary_rule) or (not fi["is_secondary"])
            req_with_en = base_req_kills + (1 if (req_f and not fi["kill_before_act"]) else 0)
            en_wins = req_with_en >= req_total_foes
        return can_die, prev_kill, enables, en_wins

    def _apply_choice_outcome(
        best_blk: int,
        best_off_single: int,
        best_off_aoe: int,
        best_off_target: int,
        off_lethal: bool,
        off_kills_atk: bool,
        off_wins_all: bool,
        off_kills_count: int,
        dmg_single: int,
        dmg_aoe: int,
        best_target_row: int,
        block_gain: int,
        hp_loss_pot: int,
        lethal_enabling: bool,
        kills_attacker: bool,
        pot_kills_all_req: bool,
        foe_kills_pot: int,
    ) -> tuple[int, int, int, int, int, bool, bool, bool, int]:
        if best_blk > block_gain:
            block_gain = best_blk
        if best_off_single > dmg_single:
            dmg_single = best_off_single
            dmg_aoe = max(best_off_single, best_off_aoe)
            best_target_row = best_off_target
        if off_lethal:
            lethal_enabling = True
        if off_kills_atk:
            kills_attacker = True
        if off_kills_count > foe_kills_pot:
            foe_kills_pot = min(n_living_foes, off_kills_count)
        if off_wins_all:
            pot_kills_all_req = True
            foe_kills_pot = n_living_foes
            if any_secondary_attacking:
                kills_attacker = True
        if best_blk > 0:
            new_eot = _ori_loss_adjust(best_blk, base_end_block)
            lb = _sim_c5_loss(base_mid_turn_blk + best_blk, new_eot)
            if lb < hp_loss_pot:
                hp_loss_pot = lb
        if off_wins_all and all_req_can_end and n_living_foes > 0:
            all_dead = [True] * n_living_foes
            exp_h = [foe_explosive_list[f] for f in range(n_living_foes) if foe_explosive_list[f] > 0]
            lk = _sim_c5_loss(base_mid_turn_blk, base_end_block, foe_dead_ovr=all_dead, extra_exp_hits=exp_h)
            if lk < hp_loss_pot:
                hp_loss_pot = lk
        elif off_lethal and off_kills_atk and best_off_target >= 0 and n_living_foes > 0:
            kf = next((f for f in range(n_living_foes) if foe_rows[f] == best_off_target), -1)
            if kf >= 0:
                one_dead = [False] * n_living_foes
                one_dead[kf] = True
                exp_h = [foe_explosive_list[kf]] if foe_explosive_list[kf] > 0 else []
                lo = _sim_c5_loss(cur_block, base_end_block, foe_dead_ovr=one_dead, extra_exp_hits=exp_h)
                if lo < hp_loss_pot:
                    hp_loss_pot = lo
        return dmg_single, dmg_aoe, best_target_row, block_gain, hp_loss_pot, lethal_enabling, kills_attacker, pot_kills_all_req, foe_kills_pot

    def _solve_simple_dp(costs: list[int], vals: list[int], budget: int, free_idx: int) -> int:
        b = min(max(0, budget), 31)
        dp = [0] * (b + 1)
        for idx, (co0, va) in enumerate(zip(costs, vals)):
            co = 0 if idx == free_idx else co0
            if co > b:
                continue
            for e in range(b, co - 1, -1):
                cand = dp[e - co] + va
                if cand > dp[e]:
                    dp[e] = cand
        return dp[b]

    out_rows: list[list[int]] = []
    for pinfo in pot_rows_info:
        pr = pinfo["pr"]
        pname = pinfo["name"]
        pvars = pinfo["vars"]
        usable = pinfo["usable"]
        is_auto = pinfo["is_auto"]

        best_target_row = -1
        dmg_single = dmg_aoe = block_gain = heal_gain = immediate_heal = 0
        energy_gain = draw_gain = vuln_amt = weak_amt = 0
        str_gain = dex_gain = poison_amt = aux_amt = 0
        hp_loss_pot = base_loss_min
        foe_kills_pot = base_foe_kills
        fl = (int(flags_cls.USABLE) if usable else 0) | (int(flags_cls.IS_AUTOMATIC) if is_auto else 0)

        if usable:
            str_gain += rt_str_gain
            dex_gain += bb_dex_gain

        direct_kill = lethal_enabling = kills_attacker = pot_kills_all_req = blocked_by_art = deterministic = False
        direct_pot_hp_dmg = [0] * n_living_foes

        if pname in ("FIRE_POTION", "POTION_SHAPED_ROCK"):
            deterministic = True
            base_dmg = max(0, int((pvars.get("Damage") or {}).get("base", 20 if pname == "FIRE_POTION" else 15)))
            dh_slot_map = direct_hits_map.get(base_dmg) or {}
            best_score = -1
            best_f = -1
            best_dk = best_en = best_dk_win = best_en_win = False
            for f, fi in enumerate(foes_info):
                if not fi["hittable"]:
                    continue
                tot, hpl = dh_slot_map.get(fi["slot"], (base_dmg, max(0, base_dmg - fi["block"])))
                direct_pot_hp_dmg[f] = hpl
                ehp = fi["hp"]
                can_die = ehp >= 0 and fi["can_die_pot"]
                dk = can_die and hpl >= ehp
                prev_k = fi["kill_before_act"] or (fi["is_adaptable"] and (fi["dies_orb"] or fi["dies_poison"]))
                enables = dk or (can_die and (not prev_k) and (hpl + fi["hp_dmg_reach"] + fi["post_slip_poison"]) >= ehp)
                dk_win = en_win = False
                if all_req_can_end and req_total_foes > 0:
                    req_f = (not use_primary_rule) or (not fi["is_secondary"])
                    already_req_pass = (not fi["stops_combat_end"]) and (fi["dies_orb"] or fi["dies_poison"])
                    req_with_en = base_req_kills + (1 if (req_f and not fi["kill_before_act"]) else 0)
                    req_with_dk = base_req_passive_kills + (1 if (req_f and not already_req_pass) else 0)
                    en_win = enables and req_with_en >= req_total_foes
                    dk_win = dk and req_with_dk >= req_total_foes
                inc = fi["incoming"]
                sc = (2_000_000 if dk_win else 0) + (750_000 if en_win else 0) + (1_000_000 if (dk and inc > 0) else 0) + (500_000 if dk else 0) + (250_000 if (enables and inc > 0) else 0) + (100_000 if enables else 0) + tot
                if sc > best_score:
                    best_score = sc
                    best_f = f
                    best_target_row = fi["row"]
                    dmg_single = dmg_aoe = tot
                    best_dk, best_en, best_dk_win, best_en_win = dk, enables, dk_win, en_win
            if best_f >= 0:
                direct_kill = best_dk
                fi_b = foes_info[best_f]
                best_prev = fi_b["kill_before_act"] or (fi_b["is_adaptable"] and (fi_b["dies_orb"] or fi_b["dies_poison"]))
                if best_en and not best_prev:
                    lethal_enabling = True
                    if not fi_b["stops_combat_end"]:
                        foe_kills_pot = min(n_living_foes, base_foe_kills + 1)
                if best_en_win:
                    pot_kills_all_req = True
                    foe_kills_pot = n_living_foes
                if (best_dk or best_en) and (fi_b["incoming"] > 0 or (best_en_win and any_secondary_attacking)):
                    kills_attacker = True
                if best_dk:
                    foe_dead_ovr = [False] * n_living_foes
                    foe_dead_ovr[best_f] = True
                    exp_h = [foe_explosive_list[best_f]] if foe_explosive_list[best_f] > 0 else []
                    if best_dk_win and use_primary_rule:
                        for m, fm_i in enumerate(foes_info):
                            if fm_i["is_secondary"] and not foe_dead_ovr[m]:
                                foe_dead_ovr[m] = True
                                if foe_explosive_list[m] > 0:
                                    exp_h.append(foe_explosive_list[m])
                    hp_loss_pot = _sim_c5_loss(base_mid_turn_blk, base_end_block, foe_dead_ovr=foe_dead_ovr, extra_exp_hits=exp_h)

        elif pname in ("EXPLOSIVE_AMPOULE", "FOUL_POTION"):
            deterministic = True
            is_foul = pname == "FOUL_POTION"
            if is_foul:
                fl |= int(flags_cls.SELF_DAMAGING)
            base_dmg = max(0, int((pvars.get("Damage") or {}).get("base", 12 if is_foul else 10)))
            dh_slot_map = direct_hits_map.get(base_dmg) or {}
            foe_dead_ovr = [False] * n_living_foes
            exp_h: list[int] = []
            kills_now = req_kills_en = req_kills_dk = 0
            for f, fi in enumerate(foes_info):
                req_f = (not use_primary_rule) or (not fi["is_secondary"])
                if not fi["hittable"]:
                    if req_f:
                        if fi["kill_before_act"]:
                            req_kills_en += 1
                        if (not fi["stops_combat_end"]) and (fi["dies_orb"] or fi["dies_poison"]):
                            req_kills_dk += 1
                    continue
                tot, hpl = dh_slot_map.get(fi["slot"], (base_dmg, max(0, base_dmg - fi["block"])))
                direct_pot_hp_dmg[f] = hpl
                dmg_aoe += tot
                if tot > dmg_single:
                    dmg_single = tot
                    best_target_row = fi["row"]
                ehp = fi["hp"]
                can_die = ehp >= 0 and fi["can_die_pot"]
                dk = can_die and hpl >= ehp
                prev_k = fi["kill_before_act"] or (fi["is_adaptable"] and (fi["dies_orb"] or fi["dies_poison"]))
                enables = dk or (can_die and (not prev_k) and (hpl + fi["hp_dmg_reach"] + fi["post_slip_poison"]) >= ehp)
                if dk:
                    direct_kill = True
                    foe_dead_ovr[f] = True
                    if foe_explosive_list[f] > 0:
                        exp_h.append(foe_explosive_list[f])
                if enables or prev_k:
                    if not fi["stops_combat_end"]:
                        kills_now += 1
                    if not prev_k:
                        lethal_enabling = True
                if req_f:
                    if enables or fi["kill_before_act"]:
                        req_kills_en += 1
                    if dk or ((not fi["stops_combat_end"]) and (fi["dies_orb"] or fi["dies_poison"])):
                        req_kills_dk += 1
                if (dk or enables) and fi["incoming"] > 0:
                    kills_attacker = True
            foe_kills_pot = max(base_foe_kills, kills_now)
            aoe_en_wins = all_req_can_end and req_total_foes > 0 and req_kills_en >= req_total_foes and (direct_kill or lethal_enabling)
            aoe_dk_wins = all_req_can_end and req_total_foes > 0 and direct_kill and req_kills_dk >= req_total_foes
            if aoe_en_wins:
                pot_kills_all_req = True
                foe_kills_pot = n_living_foes
                if any_secondary_attacking:
                    kills_attacker = True
            if aoe_dk_wins and use_primary_rule:
                for m, fm_i in enumerate(foes_info):
                    if fm_i["is_secondary"] and not foe_dead_ovr[m]:
                        foe_dead_ovr[m] = True
                        if foe_explosive_list[m] > 0:
                            exp_h.append(foe_explosive_list[m])
            if direct_kill or is_foul:
                hp_loss_pot = _sim_c5_loss(
                    base_mid_turn_blk, base_end_block,
                    foe_dead_ovr=foe_dead_ovr,
                    extra_self_dmg=(base_dmg if is_foul else 0),
                    extra_exp_hits=exp_h,
                )

        elif pname in ("BLOCK_POTION", "SHIP_IN_A_BOTTLE", "FORTIFIER", "HEART_OF_IRON"):
            deterministic = True
            add_blk_now = add_eot_blk = 0
            if pname == "BLOCK_POTION":
                b_raw = max(0, int((pvars.get("Block") or {}).get("base", 12)))
                add_blk_now = int(unpowered_block.get(b_raw, b_raw))
            elif pname == "SHIP_IN_A_BOTTLE":
                b_raw = max(0, int((pvars.get("Block") or {}).get("base", 10)))
                add_blk_now = int(unpowered_block.get(b_raw, b_raw))
                aux_amt = b_raw
            elif pname == "FORTIFIER":
                f_raw = max(0, cur_block * 2)
                add_blk_now = int(unpowered_block.get(f_raw, f_raw))
            else:
                raw_pl = max(0, int((pvars.get("PlatingPower") or {}).get("base", 7)))
                add_eot_blk = _apply_shadowmeld(raw_pl, shadowmeld_amt) if shadowmeld_amt > 0 else raw_pl
            block_gain = add_blk_now + add_eot_blk
            if block_gain > 0:
                new_eot = _ori_loss_adjust(add_blk_now, base_end_block + add_eot_blk)
                hp_loss_pot = _sim_c5_loss(base_mid_turn_blk + add_blk_now, new_eot)

        elif pname == "GHOST_IN_A_JAR":
            deterministic = True
            fl |= int(flags_cls.GRANTS_INTANGIBLE)
            aux_amt = max(1, int((pvars.get("IntangiblePower") or {}).get("base", 1)))
            hp_loss_pot = _sim_c5_loss(base_mid_turn_blk, base_end_block, use_intang=True)

        elif pname == "LUCKY_TONIC":
            deterministic = True
            fl |= int(flags_cls.GRANTS_BUFFER)
            add_buf = max(1, int((pvars.get("BufferPower") or {}).get("base", 1)))
            aux_amt = add_buf
            hp_loss_pot = _sim_c5_loss(base_mid_turn_blk, base_end_block, use_buf=buffers + add_buf)

        elif pname == "BLOOD_POTION":
            deterministic = True
            pct = int((pvars.get("HealPercent") or {}).get("base", 20))
            amt = Decimal(max_hp) * Decimal(pct) / Decimal(100)
            new_hp = min(Decimal(hp) + amt, Decimal(max_hp))
            heal_gain = max(0, int(new_hp) - hp)
            immediate_heal = heal_gain

        elif pname == "AMBERGRIS":
            deterministic = True
            fl |= int(flags_cls.GRANTS_EXTRA_TURN)
            pct = int((pvars.get("HealPercent") or {}).get("base", 50))
            amt = Decimal(max_hp) * Decimal(pct) / Decimal(100)
            new_hp = min(Decimal(hp) + amt, Decimal(max_hp))
            heal_gain = max(0, int(new_hp) - hp)
            immediate_heal = heal_gain
            hp_loss_pot = _sim_c5_loss(base_mid_turn_blk, base_end_block, use_skip_enemy=True)

        elif pname == "FRUIT_JUICE":
            deterministic = True
            add_max = max(0, int((pvars.get("MaxHp") or {}).get("base", 5)))
            heal_gain = immediate_heal = aux_amt = add_max

        elif pname == "REGEN_POTION":
            deterministic = True
            reg = max(0, int((pvars.get("RegenPower") or {}).get("base", 5)))
            heal_gain = min(reg, max(0, max_hp - hp))
            aux_amt = reg

        elif pname in ("ENERGY_POTION", "CURE_ALL", "RADIANT_TINCTURE"):
            deterministic = True
            energy_gain = max(0, int((pvars.get("Energy") or {}).get("base", 2 if pname == "ENERGY_POTION" else 1)))
            if pname == "CURE_ALL":
                req = max(0, int((pvars.get("Cards") or {}).get("base", 2)))
                draw_gain = 0 if has_no_draw else min(req, min(hand_free, draw_cnt + disc_cnt))
            elif pname == "RADIANT_TINCTURE":
                aux_amt = max(0, int((pvars.get("RadiancePower") or {}).get("base", 3)))
                fl |= int(flags_cls.GRANTS_UTILITY_BUFF)
            if energy_gain > 0:
                bonus_blk = estimate_bonus_hand_block(
                    pot_hand_cards, hand_extra, energy=energy, limits=limits, extra_energy=energy_gain, extra_dex=dex_gain
                )
                if bonus_blk > 0:
                    hp_loss_pot = _sim_c5_loss(base_mid_turn_blk + bonus_blk, base_end_block)

        elif pname in ("SWIFT_POTION", "CLARITY", "GLOWWATER_POTION", "BOTTLED_POTENTIAL"):
            deterministic = True
            req = max(0, int((pvars.get("Cards") or {}).get("base", 3)))
            if pname == "GLOWWATER_POTION":
                draw_gain = 0 if has_no_draw else min(req, min(10, draw_cnt + disc_cnt))
            elif pname == "BOTTLED_POTENTIAL":
                draw_gain = 0 if has_no_draw else min(req, min(10, hand_cnt + draw_cnt + disc_cnt))
            else:
                draw_gain = 0 if has_no_draw else min(req, min(hand_free, draw_cnt + disc_cnt))
            if pname == "CLARITY":
                aux_amt = max(0, int((pvars.get("ClarityPower") or {}).get("base", 3)))
                fl |= int(flags_cls.GRANTS_UTILITY_BUFF)

        elif pname in ("STRENGTH_POTION", "FLEX_POTION", "DEXTERITY_POTION", "SPEED_POTION", "FYSH_OIL", "MAZALETHS_GIFT"):
            deterministic = True
            if pname in ("STRENGTH_POTION", "FLEX_POTION", "FYSH_OIL"):
                str_gain += max(0, int((pvars.get("StrengthPower") or pvars.get("Strength") or {}).get("base", 2)))
            if pname in ("DEXTERITY_POTION", "SPEED_POTION", "FYSH_OIL"):
                dex_gain += max(0, int((pvars.get("DexterityPower") or pvars.get("Dexterity") or {}).get("base", 2)))
            if pname == "MAZALETHS_GIFT":
                aux_amt = max(0, int((pvars.get("RitualPower") or {}).get("base", 1)))
                fl |= int(flags_cls.GRANTS_UTILITY_BUFF)
            if dex_gain > 0:
                bonus_blk = estimate_bonus_hand_block(
                    pot_hand_cards, hand_extra, energy=energy, limits=limits, extra_energy=0, extra_dex=dex_gain
                )
                if bonus_blk > 0:
                    hp_loss_pot = _sim_c5_loss(base_mid_turn_blk + bonus_blk, base_end_block)

        elif pname == "VULNERABLE_POTION":
            deterministic = True
            base_v = max(0, int((pvars.get("VulnerablePower") or {}).get("base", 3)))
            pg_m = power_given_map.get("vuln3") or {}
            all_blk = True
            best_score = -1
            for fi in foes_info:
                if not fi["hittable"]:
                    continue
                eff_v = 0 if fi["art"] > 0 else int(pg_m.get(fi["slot"], base_v))
                if eff_v > 0:
                    all_blk = False
                ehp = max(0, fi["hp"])
                sc = (100_000 if eff_v > 0 else 0) + (10_000 if not fi["has_vuln"] else 0) + ehp
                if sc > best_score:
                    best_score = sc
                    best_target_row = fi["row"]
                    vuln_amt = eff_v
            if n_living_foes > 0 and all_blk:
                blocked_by_art = True

        elif pname == "WEAK_POTION":
            deterministic = True
            base_w = max(0, int((pvars.get("WeakPower") or {}).get("base", 3)))
            pg_m = power_given_map.get("weak3") or {}
            all_blk = True
            best_score = -1
            best_f = -1
            best_loss = base_loss_min
            for f, fi in enumerate(foes_info):
                if not fi["hittable"]:
                    continue
                eff_w = 0 if fi["art"] > 0 else int(pg_m.get(fi["slot"], base_w))
                if eff_w > 0:
                    all_blk = False
                cand_loss = base_loss_min
                if eff_w > 0 and (not fi["has_weak"]) and sim_hits:
                    if paper_krane and fi["has_debilitate"]:
                        w_mult = Decimal("0.20")
                    elif paper_krane:
                        w_mult = Decimal("0.60")
                    elif fi["has_debilitate"]:
                        w_mult = Decimal("0.50")
                    else:
                        w_mult = Decimal("0.75")
                    ovr = [
                        max(0, int(Decimal(d) * w_mult)) if (pw_f and sf == f and d > 0) else d
                        for (d, pw_f, _u, sf, _bd) in sim_hits
                    ]
                    cand_loss = _sim_c5_loss(base_mid_turn_blk, base_end_block, hit_ovr=ovr)
                saved = max(0, base_loss_min - cand_loss)
                sc = saved * 10_000 + (1_000 if eff_w > 0 else 0) + fi["incoming"]
                if sc > best_score:
                    best_score = sc
                    best_f = f
                    best_target_row = fi["row"]
                    weak_amt = eff_w
                    best_loss = cand_loss
            if best_f >= 0:
                hp_loss_pot = best_loss
            if n_living_foes > 0 and all_blk:
                blocked_by_art = True

        elif pname == "POTION_OF_BINDING":
            deterministic = True
            base_w = max(0, int((pvars.get("VulnerablePower") or {}).get("base", 1)))
            base_v = max(0, int((pvars.get("WeakPower") or {}).get("base", 1)))
            pg_w = power_given_map.get("weak1") or {}
            pg_v = power_given_map.get("vuln1") or {}
            any_w = any_v = False
            ovr = [d for (d, _pw, _u, _sf, _bd) in sim_hits] if sim_hits else []
            for f, fi in enumerate(foes_info):
                if not fi["hittable"]:
                    continue
                art = fi["art"]
                eff_w = 0 if art >= 1 else int(pg_w.get(fi["slot"], base_w))
                rem_art = max(0, art - 1)
                eff_v = 0 if rem_art >= 1 else int(pg_v.get(fi["slot"], base_v))
                if eff_w > 0:
                    any_w = True
                    weak_amt = max(weak_amt, eff_w)
                if eff_v > 0:
                    any_v = True
                    vuln_amt = max(vuln_amt, eff_v)
                if eff_w > 0 and (not fi["has_weak"]) and ovr:
                    if paper_krane and fi["has_debilitate"]:
                        w_mult = Decimal("0.20")
                    elif paper_krane:
                        w_mult = Decimal("0.60")
                    elif fi["has_debilitate"]:
                        w_mult = Decimal("0.50")
                    else:
                        w_mult = Decimal("0.75")
                    for idx, (hd, pw_f, _u, sf, _bd) in enumerate(sim_hits):
                        if pw_f and sf == f and ovr[idx] > 0:
                            ovr[idx] = max(0, int(Decimal(ovr[idx]) * w_mult))
            if n_living_foes > 0 and (not any_w) and (not any_v):
                blocked_by_art = True
            if any_w and ovr:
                hp_loss_pot = _sim_c5_loss(base_mid_turn_blk, base_end_block, hit_ovr=ovr)

        elif pname == "BEETLE_JUICE":
            deterministic = True
            base_shrink = max(0, int((pvars.get("Repeat") or {}).get("base", 4)))
            all_blk = True
            best_score = -1
            best_loss = base_loss_min
            for f, fi in enumerate(foes_info):
                if not fi["hittable"]:
                    continue
                eff_s = 0 if fi["art"] > 0 else base_shrink
                if eff_s > 0:
                    all_blk = False
                cand_loss = base_loss_min
                if eff_s > 0 and (not fi["has_shrink"]) and sim_hits:
                    ovr = [
                        max(0, int(Decimal(d) * Decimal("0.70"))) if (pw_f and sf == f and d > 0) else d
                        for (d, pw_f, _u, sf, _bd) in sim_hits
                    ]
                    cand_loss = _sim_c5_loss(base_mid_turn_blk, base_end_block, hit_ovr=ovr)
                saved = max(0, base_loss_min - cand_loss)
                sc = saved * 10_000 + (1_000 if eff_s > 0 else 0) + fi["incoming"]
                if sc > best_score:
                    best_score = sc
                    best_target_row = fi["row"]
                    aux_amt = eff_s
                    best_loss = cand_loss
            hp_loss_pot = best_loss
            if n_living_foes > 0 and all_blk:
                blocked_by_art = True

        elif pname == "SHACKLING_POTION":
            deterministic = True
            str_down = max(0, int((pvars.get("StrengthPower") or {}).get("base", 7)))
            any_landed = False
            ovr = [d for (d, _pw, _u, _sf, _bd) in sim_hits] if sim_hits else []
            for f, fi in enumerate(foes_info):
                if not fi["hittable"] or fi["art"] > 0:
                    continue
                any_landed = True
                aux_amt = str_down
                if ovr:
                    fs = foe_stats[f]
                    fstr, fwk, fback, _, fdeb = fs[:5]
                    fvln = fs[5] if len(fs) > 5 else False
                    for idx, (hd, pw_f, _u, sf, imeta) in enumerate(hits_meta):
                        if pw_f and sf == f:
                            if imeta is not None and imeta.get("raw_damage") is not None:
                                ovr[idx] = recalc_foe_hit_with_delta(
                                    imeta,
                                    hd,
                                    -str_down,
                                    attacker_str=fstr,
                                    attacker_weak=fwk,
                                    paper_krane=paper_krane,
                                    target_vuln=target_vuln,
                                    cruelty_amt=cruelty_amt,
                                    is_backstabbing=fback,
                                    intangible=False,
                                    player_tainted_amt=player_tainted_amt,
                                    attacker_debilitate=fdeb,
                                    attacker_vuln=fvln,
                                    target_colossus=target_colossus,
                                )
                            else:
                                ovr[idx] = max(0, ovr[idx] - str_down)
            if n_living_foes > 0 and not any_landed:
                blocked_by_art = True
            if any_landed and ovr:
                hp_loss_pot = _sim_c5_loss(base_mid_turn_blk, base_end_block, hit_ovr=ovr)

        elif pname == "POISON_POTION":
            deterministic = True
            base_p = max(0, int((pvars.get("PoisonPower") or {}).get("base", 6)))
            pg_m = power_given_map.get("poison6") or {}
            all_blk = True
            best_score = -1
            best_f = -1
            best_dk = best_en = best_dk_win = best_en_win = False
            for f, fi in enumerate(foes_info):
                if not fi["hittable"]:
                    continue
                eff_p = 0 if fi["art"] > 0 else int(pg_m.get(fi["slot"], base_p))
                if eff_p > 0:
                    all_blk = False
                ehp = fi["hp"]
                slip = fi["slippery"]
                new_p = fi["cur_poison"] + eff_p
                trigs = min(new_p, max(1, fi["poison_triggers"]))
                extra_tick = 0
                if eff_p > 0 and not skip_enemy_turn:
                    cur_s = slip
                    for t in range(trigs):
                        d_t = max(0, new_p - t)
                        if cur_s > 0 and d_t > 0:
                            extra_tick += 1
                            cur_s -= 1
                        else:
                            extra_tick += d_t
                can_die = ehp >= 0 and fi["can_die_pot"]
                dk = can_die and eff_p > 0 and extra_tick >= ehp
                prev_k = fi["kill_before_act"] or (fi["is_adaptable"] and (fi["dies_orb"] or fi["dies_poison"]))
                enables = dk or (can_die and eff_p > 0 and (not prev_k) and (fi["hp_dmg_reach"] + extra_tick) >= ehp)
                dk_win = en_win = False
                if all_req_can_end and req_total_foes > 0:
                    req_f = (not use_primary_rule) or (not fi["is_secondary"])
                    already_req_pass = (not fi["stops_combat_end"]) and (fi["dies_orb"] or fi["dies_poison"])
                    req_with_en = base_req_kills + (1 if (req_f and not fi["kill_before_act"]) else 0)
                    req_with_dk = base_req_passive_kills + (1 if (req_f and not already_req_pass) else 0)
                    en_win = enables and req_with_en >= req_total_foes
                    dk_win = dk and req_with_dk >= req_total_foes
                sc = (2_000_000 if dk_win else 0) + (750_000 if en_win else 0) + (1_000_000 if (dk and fi["incoming"] > 0) else 0) + (500_000 if dk else 0) + (100_000 if enables else 0) + (1_000 if eff_p > 0 else 0) + fi["incoming"]
                if sc > best_score:
                    best_score = sc
                    best_f = f
                    best_target_row = fi["row"]
                    poison_amt = eff_p
                    best_dk, best_en, best_dk_win, best_en_win = dk, enables, dk_win, en_win
            if n_living_foes > 0 and all_blk:
                blocked_by_art = True
            if best_f >= 0:
                direct_kill = best_dk
                fi_b = foes_info[best_f]
                best_prev = fi_b["kill_before_act"] or (fi_b["is_adaptable"] and (fi_b["dies_orb"] or fi_b["dies_poison"]))
                if best_en and not best_prev:
                    lethal_enabling = True
                    if not fi_b["stops_combat_end"]:
                        foe_kills_pot = min(n_living_foes, base_foe_kills + 1)
                if best_en_win:
                    pot_kills_all_req = True
                    foe_kills_pot = n_living_foes
                if (best_dk or best_en) and (fi_b["incoming"] > 0 or (best_en_win and any_secondary_attacking)):
                    kills_attacker = True
                if best_dk:
                    foe_dead_ovr = [False] * n_living_foes
                    foe_dead_ovr[best_f] = True
                    exp_h = [foe_explosive_list[best_f]] if foe_explosive_list[best_f] > 0 else []
                    if best_dk_win and use_primary_rule:
                        for m, fm_i in enumerate(foes_info):
                            if fm_i["is_secondary"] and not foe_dead_ovr[m]:
                                foe_dead_ovr[m] = True
                                if foe_explosive_list[m] > 0:
                                    exp_h.append(foe_explosive_list[m])
                    hp_loss_pot = _sim_c5_loss(base_mid_turn_blk, base_end_block, foe_dead_ovr=foe_dead_ovr, extra_exp_hits=exp_h)

        elif pname in ("POTION_OF_DOOM", "POWDERED_DEMISE"):
            deterministic = True
            is_doom = pname == "POTION_OF_DOOM"
            base_amt = max(0, int((pvars.get("DoomPower" if is_doom else "Demise") or {}).get("base", 33 if is_doom else 9)))
            all_blk = True
            best_score = -1
            for fi in foes_info:
                if not fi["hittable"]:
                    continue
                eff = 0 if fi["art"] > 0 else base_amt
                if eff > 0:
                    all_blk = False
                ehp = fi["hp"]
                doom_kills = is_doom and eff > 0 and ehp >= 0 and (fi["cur_doom"] + eff) >= ehp and fi["should_die"]
                sc = (500_000 if doom_kills else 0) + (1_000 if eff > 0 else 0) + max(0, ehp)
                if sc > best_score:
                    best_score = sc
                    best_target_row = fi["row"]
                    aux_amt = eff
                    if doom_kills:
                        direct_kill = True
            if n_living_foes > 0 and all_blk:
                blocked_by_art = True

        elif pname == "LIQUID_BRONZE":
            deterministic = True
            fl |= int(flags_cls.GRANTS_UTILITY_BUFF)
            add_th = max(0, int((pvars.get("ThornsPower") or {}).get("base", 3)))
            aux_amt = add_th
            if add_th > 0:
                hp_loss_pot = _sim_c5_loss(base_mid_turn_blk, base_end_block, use_thorns=thorns + add_th)

        elif pname == "BONE_BREW":
            deterministic = True
            fl |= int(flags_cls.GRANTS_UTILITY_BUFF)
            sum_amt = max(0, int((pvars.get("Summon") or {}).get("base", 15)))
            aux_amt = sum_amt
            if sum_amt > 0:
                hp_loss_pot = _sim_c5_loss(base_mid_turn_blk, base_end_block, use_osty=osty_hp + sum_amt)

        elif pname in (
            "FOCUS_POTION", "STAR_POTION", "KINGS_COURAGE", "PRECISION_POTION",
            "POTION_OF_CAPACITY", "ESSENCE_OF_DARKNESS", "CUNNING_POTION", "POT_OF_GHOULS",
            "DUPLICATOR", "GIGANTIFICATION_POTION", "STABLE_SERUM", "SOLDIERS_STEW",
            "BLESSING_OF_THE_FORGE", "CRYSTALLINE_EUPHORIA",
        ):
            deterministic = True
            fl |= int(flags_cls.GRANTS_UTILITY_BUFF)
            if pname == "FOCUS_POTION":
                aux_amt = max(0, int((pvars.get("FocusPower") or {}).get("base", 2)))
            elif pname == "STAR_POTION":
                aux_amt = max(0, int((pvars.get("Stars") or {}).get("base", 3)))
            elif pname == "KINGS_COURAGE":
                aux_amt = max(0, int((pvars.get("Forge") or {}).get("base", 15)))
            elif pname == "PRECISION_POTION":
                aux_amt = max(0, int((pvars.get("AimPower") or {}).get("base", 21)))
            elif pname == "POTION_OF_CAPACITY":
                aux_amt = max(0, int((pvars.get("Repeat") or {}).get("base", 2)))
            elif pname == "ESSENCE_OF_DARKNESS":
                aux_amt = max(0, orb_capacity)
            elif pname in ("CUNNING_POTION", "POT_OF_GHOULS", "CRYSTALLINE_EUPHORIA"):
                aux_amt = min(hand_free, max(0, int((pvars.get("Cards") or {}).get("base", 3 if pname == "CUNNING_POTION" else 2))))
            elif pname in ("DUPLICATOR", "SOLDIERS_STEW"):
                aux_amt = 1
            elif pname == "GIGANTIFICATION_POTION":
                aux_amt = max(1, int((pvars.get("GigantificationPower") or {}).get("base", 1)))
            elif pname == "STABLE_SERUM":
                aux_amt = max(0, int((pvars.get("Repeat") or {}).get("base", 2)))
            elif pname == "BLESSING_OF_THE_FORGE":
                aux_amt = hand_upgradable

        elif pname == "SNECKO_OIL":
            fl |= int(flags_cls.HAS_RANDOM_OR_CHOICE)
            req = max(0, int((pvars.get("Cards") or {}).get("base", 7)))
            draw_gain = 0 if has_no_draw else min(req, min(hand_free, draw_cnt + disc_cnt))

        elif pname == "FAIRY_IN_A_BOTTLE":
            deterministic = True
            heal_gain = max(1, int(Decimal(max_hp) * Decimal("0.3")))

        else:
            fl |= int(flags_cls.HAS_RANDOM_OR_CHOICE)
            if pname == "COSMIC_CONCOCTION":
                aux_amt = min(hand_free, max(0, int((pvars.get("Cards") or {}).get("base", 3))))
            elif pname == "DISTILLED_CHAOS":
                aux_amt = max(0, int((pvars.get("Repeat") or {}).get("base", 3)))

        # BeltBuckle fallback on non-defensive potions (ObsEncoder.Calc5.cs:2706)
        if pname not in (
            "FIRE_POTION", "POTION_SHAPED_ROCK", "EXPLOSIVE_AMPOULE", "FOUL_POTION",
            "BLOCK_POTION", "SHIP_IN_A_BOTTLE", "FORTIFIER", "HEART_OF_IRON", "GHOST_IN_A_JAR",
            "LUCKY_TONIC", "AMBERGRIS", "ENERGY_POTION", "CURE_ALL", "RADIANT_TINCTURE",
            "DEXTERITY_POTION", "SPEED_POTION", "FYSH_OIL", "WEAK_POTION", "POTION_OF_BINDING",
            "BEETLE_JUICE", "SHACKLING_POTION", "POISON_POTION", "LIQUID_BRONZE", "BONE_BREW",
        ) and dex_gain > 0:
            bonus_blk = estimate_bonus_hand_block(
                pot_hand_cards, hand_extra, energy=energy, limits=limits, extra_energy=0, extra_dex=dex_gain
            )
            if bonus_blk > 0:
                hp_loss_pot = _sim_c5_loss(base_mid_turn_blk + bonus_blk, base_end_block)

        # Calc6r5 extensions when usable (ObsEncoder.Calc5.cs:2715-2765 & Calc6r5.cs:1975-2595)
        if use_calc6r5 and usable:
            if pname == "ENTROPIC_BREW":
                aux_amt = 0 if has_sozu else max(0, potion_slots_count - max(0, owned_pot_count - 1))
            elif pname == "BOTTLED_SONG":
                aux_amt = min(hand_free, 3)
            elif pname in ("DUPLICATOR", "LIQUID_MEMORIES", "DROPLET_OF_PRECOGNITION", "TOUCH_OF_INSANITY") and player_side and limits["max_cards"] > 0:
                if pname in ("DUPLICATOR", "LIQUID_MEMORIES"):
                    is_dup = pname == "DUPLICATOR"
                    pool_pc = pot_hand_cards if is_dup else pot_discard_cards
                    pool_ex = hand_extra if is_dup else discard_extra
                    if not is_dup:
                        aux_amt = min(len(pool_ex), 99)
                    if is_dup or (hand_free > 0 and len(pool_ex) > 0):
                        best_blk = 0
                        best_off_sc = -1
                        best_off_s = best_off_a = 0
                        best_off_tgt = -1
                        best_off_kills = base_foe_kills
                        best_off_l = best_off_ka = best_off_wa = False
                        for idx, ce in enumerate(pool_ex):
                            if ce["is_x"] or ce["is_sx"] or not _is_pot_card_playable(ce):
                                continue
                            sc = max(0, ce["star_cost"])
                            if is_dup:
                                ec = max(0, ce["eff_cost"])
                                if ec > energy and not limits["has_free_waivers"]:
                                    continue
                                if sc > stars and limits["free_both"] <= 0:
                                    continue
                            elif sc > stars:
                                continue
                            plays = 1 if is_dup else (1 + max(0, ce["replay"]))
                            pc = pool_pc[idx] if idx < len(pool_pc) else None
                            if pc is not None and pc.get("card") in ("SECOND_WIND", "ESCAPE_PLAN"):
                                c_blk = 0
                            else:
                                c_blk = int((pc.get("blk_by_dex") or {}).get(dex_gain, 0)) if pc else 0
                                c_blk *= max(1, ce["block_gains"]) * plays
                            if c_blk > best_blk:
                                best_blk = c_blk
                            if n_living_foes > 0 and ce["aims_foe"]:
                                if ce["is_all_enemies"]:
                                    aoe_s = max_s = top_row = kills_now = req_en = 0
                                    any_l = any_ak = False
                                    for f, fi in enumerate(foes_info):
                                        req_f = (not use_primary_rule) or (not fi["is_secondary"])
                                        if not fi["hittable"]:
                                            if req_f and fi["kill_before_act"]:
                                                req_en += 1
                                            continue
                                        tot, hp_d = _calc_pot_dmg_on_foe(f, pc, ce, plays, str_gain, 0, is_dup)
                                        aoe_s += tot
                                        if tot > max_s:
                                            max_s = tot
                                            top_row = fi["row"]
                                        _, prev_k, en, _ = _eval_foe_impact(f, hp_d)
                                        if en or prev_k:
                                            if not fi["stops_combat_end"]:
                                                kills_now += 1
                                            if not prev_k:
                                                any_l = True
                                        if req_f and (en or fi["kill_before_act"]):
                                            req_en += 1
                                        if en and fi["incoming"] > 0:
                                            any_ak = True
                                    wins_all = all_req_can_end and req_total_foes > 0 and any_l and req_en >= req_total_foes
                                    sc_off = (2_000_000 if wins_all else 0) + (500_000 if any_ak else 0) + (200_000 if any_l else 0) + aoe_s
                                    if aoe_s > 0 and sc_off > best_off_sc:
                                        best_off_sc = sc_off
                                        best_off_s, best_off_a, best_off_tgt = max_s, aoe_s, top_row
                                        best_off_l, best_off_ka, best_off_wa = any_l, any_ak, wins_all
                                        best_off_kills = max(base_foe_kills, kills_now)
                                elif ce["is_any_enemy"] or (ce["is_random"] and sum(1 for fi in foes_info if fi["hittable"]) == 1):
                                    for f, fi in enumerate(foes_info):
                                        if not fi["hittable"]:
                                            continue
                                        tot, hp_d = _calc_pot_dmg_on_foe(f, pc, ce, plays, str_gain, 0, is_dup)
                                        if tot <= 0:
                                            continue
                                        _, _, en, wins_all = _eval_foe_impact(f, hp_d)
                                        ka = en and (fi["incoming"] > 0 or (wins_all and any_secondary_attacking))
                                        sc_off = (2_000_000 if wins_all else 0) + (500_000 if ka else 0) + (200_000 if en else 0) + tot
                                        if sc_off > best_off_sc:
                                            best_off_sc = sc_off
                                            best_off_s = best_off_a = tot
                                            best_off_tgt = fi["row"]
                                            best_off_l, best_off_ka, best_off_wa = en, ka, wins_all
                                            best_off_kills = min(n_living_foes, base_foe_kills + 1) if (en and not fi["stops_combat_end"]) else base_foe_kills
                        (
                            dmg_single, dmg_aoe, best_target_row, block_gain,
                            hp_loss_pot, lethal_enabling, kills_attacker, pot_kills_all_req, foe_kills_pot,
                        ) = _apply_choice_outcome(
                            best_blk, best_off_s, best_off_a, best_off_tgt,
                            best_off_l, best_off_ka, best_off_wa, best_off_kills,
                            dmg_single, dmg_aoe, best_target_row, block_gain,
                            hp_loss_pot, lethal_enabling, kills_attacker, pot_kills_all_req, foe_kills_pot,
                        )
                else:
                    # DropletOfPrecognition or TouchOfInsanity
                    is_droplet = pname == "DROPLET_OF_PRECOGNITION"
                    max_e = min(max(0, energy), 31)
                    h_blk_cost: list[int] = []
                    h_blk_val: list[int] = []
                    max_saved = 0
                    h_cost: list[int] = []
                    h_ok: list[bool] = []
                    nh = min(len(hand_extra), 16)
                    for i in range(nh):
                        ce = hand_extra[i]
                        co = max(0, ce["eff_cost"])
                        h_cost.append(co)
                        ok_c = (not ce["is_x"]) and (not ce["is_sx"]) and _is_pot_card_playable(ce)
                        h_ok.append(ok_c)
                        if not ok_c:
                            continue
                        if (not is_droplet) and co > max_saved:
                            max_saved = co
                        pc = pot_hand_cards[i] if i < len(pot_hand_cards) else None
                        if pc is not None and pc.get("card") in ("SECOND_WIND", "ESCAPE_PLAN"):
                            blk = 0
                        else:
                            blk = (int((pc.get("blk_by_dex") or {}).get(dex_gain, 0)) if pc else 0) * max(1, ce["block_gains"]) * (1 + max(0, ce["replay"]))
                        if blk > 0 and max(0, ce["star_cost"]) <= stars:
                            h_blk_cost.append(co)
                            h_blk_val.append(blk)
                    if is_droplet:
                        aux_amt = min(len(draw_extra), 99) if hand_free > 0 else 0
                        if hand_free > 0 and draw_extra:
                            dp_blk = [0] * (max_e + 1)
                            for co, va in zip(h_blk_cost, h_blk_val):
                                if co > max_e:
                                    continue
                                for e in range(max_e, co - 1, -1):
                                    cand = dp_blk[e - co] + va
                                    if cand > dp_blk[e]:
                                        dp_blk[e] = cand
                            base_h_blk = dp_blk[max_e]
                            dp_atk = []
                            for f, fi in enumerate(foes_info):
                                row_dp = [0] * (max_e + 1)
                                if fi["hittable"]:
                                    for i in range(nh):
                                        if not h_ok[i] or max(0, hand_extra[i]["star_cost"]) > stars:
                                            continue
                                        co = h_cost[i]
                                        if co > max_e:
                                            continue
                                        pc = pot_hand_cards[i] if i < len(pot_hand_cards) else None
                                        d, _ = _calc_pot_dmg_on_foe(f, pc, hand_extra[i], 1 + max(0, hand_extra[i]["replay"]), str_gain, 0, False)
                                        if d <= 0:
                                            continue
                                        for e in range(max_e, co - 1, -1):
                                            cand = row_dp[e - co] + d
                                            if cand > row_dp[e]:
                                                row_dp[e] = cand
                                dp_atk.append(row_dp)
                            best_blk_gain = 0
                            best_off_sc = -1
                            best_off_s = best_off_a = 0
                            best_off_tgt = -1
                            best_off_kills = base_foe_kills
                            best_off_l = best_off_ka = best_off_wa = False
                            for i, dce in enumerate(draw_extra):
                                if dce["is_x"] or dce["is_sx"] or not _is_pot_card_playable(dce):
                                    continue
                                co = max(0, dce["local_cost"])
                                st_c = max(0, dce["star_cost"])
                                if co > max_e or st_c > stars:
                                    continue
                                plays = 1 + max(0, dce["replay"])
                                pc = pot_draw_cards[i] if i < len(pot_draw_cards) else None
                                if pc is not None and pc.get("card") in ("SECOND_WIND", "ESCAPE_PLAN"):
                                    c_blk = 0
                                else:
                                    c_blk = (int((pc.get("blk_by_dex") or {}).get(dex_gain, 0)) if pc else 0) * max(1, dce["block_gains"]) * plays
                                if c_blk > 0:
                                    g = max(0, dp_blk[max_e - co] + c_blk - base_h_blk)
                                    if g > best_blk_gain:
                                        best_blk_gain = g
                                if n_living_foes > 0 and dce["aims_foe"]:
                                    for f, fi in enumerate(foes_info):
                                        if not fi["hittable"]:
                                            continue
                                        tot, hp_d = _calc_pot_dmg_on_foe(f, pc, dce, plays, str_gain, 0, False)
                                        if tot <= 0:
                                            continue
                                        dmg_g = max(0, dp_atk[f][max_e - co] + tot - dp_atk[f][max_e])
                                        if dmg_g <= 0:
                                            continue
                                        hp_g = min(dmg_g, hp_d)
                                        _, _, en, wins_all = _eval_foe_impact(f, hp_g)
                                        ka = en and (fi["incoming"] > 0 or (wins_all and any_secondary_attacking))
                                        sc_off = (2_000_000 if wins_all else 0) + (500_000 if ka else 0) + (200_000 if en else 0) + dmg_g
                                        if sc_off > best_off_sc or (sc_off == best_off_sc and fi["row"] < best_off_tgt):
                                            best_off_sc = sc_off
                                            best_off_s = best_off_a = dmg_g
                                            best_off_tgt = fi["row"]
                                            best_off_l, best_off_ka, best_off_wa = en, ka, wins_all
                                            best_off_kills = min(n_living_foes, base_foe_kills + 1) if (en and not fi["stops_combat_end"]) else base_foe_kills
                            (
                                dmg_single, dmg_aoe, best_target_row, block_gain,
                                hp_loss_pot, lethal_enabling, kills_attacker, pot_kills_all_req, foe_kills_pot,
                            ) = _apply_choice_outcome(
                                best_blk_gain, best_off_s, best_off_a, best_off_tgt,
                                best_off_l, best_off_ka, best_off_wa, best_off_kills,
                                dmg_single, dmg_aoe, best_target_row, block_gain,
                                hp_loss_pot, lethal_enabling, kills_attacker, pot_kills_all_req, foe_kills_pot,
                            )
                    else:
                        # TouchOfInsanity
                        aux_amt = max_saved
                        if max_saved > 0:
                            base_h_blk = _solve_simple_dp(h_blk_cost, h_blk_val, max_e, -1)
                            best_blk_gain = 0
                            for idx_b, co_b in enumerate(h_blk_cost):
                                if co_b <= 0:
                                    continue
                                wf = _solve_simple_dp(h_blk_cost, h_blk_val, max_e, idx_b)
                                g = max(0, wf - base_h_blk)
                                if g > best_blk_gain:
                                    best_blk_gain = g
                            best_off_sc = -1
                            best_off_s = best_off_a = 0
                            best_off_tgt = -1
                            best_off_kills = base_foe_kills
                            best_off_l = best_off_ka = best_off_wa = False
                            for f, fi in enumerate(foes_info):
                                if not fi["hittable"]:
                                    continue
                                f_cost: list[int] = []
                                f_dmg: list[int] = []
                                for i in range(nh):
                                    if (not h_ok[i]) or max(0, hand_extra[i]["star_cost"]) > stars:
                                        continue
                                    pc = pot_hand_cards[i] if i < len(pot_hand_cards) else None
                                    d, _ = _calc_pot_dmg_on_foe(f, pc, hand_extra[i], 1 + max(0, hand_extra[i]["replay"]), str_gain, 0, False)
                                    if d > 0:
                                        f_cost.append(h_cost[i])
                                        f_dmg.append(d)
                                if not f_cost:
                                    continue
                                base_f = _solve_simple_dp(f_cost, f_dmg, max_e, -1)
                                best_gf = 0
                                for idx_f, cf0 in enumerate(f_cost):
                                    if cf0 <= 0:
                                        continue
                                    g = max(0, _solve_simple_dp(f_cost, f_dmg, max_e, idx_f) - base_f)
                                    if g > best_gf:
                                        best_gf = g
                                if best_gf <= 0:
                                    continue
                                _, _, en, wins_all = _eval_foe_impact(f, best_gf)
                                ka = en and (fi["incoming"] > 0 or (wins_all and any_secondary_attacking))
                                sc_off = (2_000_000 if wins_all else 0) + (500_000 if ka else 0) + (200_000 if en else 0) + best_gf
                                if sc_off > best_off_sc:
                                    best_off_sc = sc_off
                                    best_off_s = best_off_a = best_gf
                                    best_off_tgt = fi["row"]
                                    best_off_l, best_off_ka, best_off_wa = en, ka, wins_all
                                    best_off_kills = min(n_living_foes, base_foe_kills + 1) if (en and not fi["stops_combat_end"]) else base_foe_kills
                            (
                                dmg_single, dmg_aoe, best_target_row, block_gain,
                                hp_loss_pot, lethal_enabling, kills_attacker, pot_kills_all_req, foe_kills_pot,
                            ) = _apply_choice_outcome(
                                best_blk_gain, best_off_s, best_off_a, best_off_tgt,
                                best_off_l, best_off_ka, best_off_wa, best_off_kills,
                                dmg_single, dmg_aoe, best_target_row, block_gain,
                                hp_loss_pot, lethal_enabling, kills_attacker, pot_kills_all_req, foe_kills_pot,
                            )

            aim_gain = aux_amt if pname == "PRECISION_POTION" else 0
            if player_side and limits["max_cards"] > 0 and n_living_foes > 0 and (str_gain > 0 or aim_gain > 0 or energy_gain > 0) and hand_extra:
                is_direct_dmg_pot = pname in ("FIRE_POTION", "POTION_SHAPED_ROCK", "EXPLOSIVE_AMPOULE", "FOUL_POTION")
                base_budget = min(max(0, energy), 31)
                pot_budget = min(max(0, energy + energy_gain), 31)
                nh = min(len(hand_extra), 16)
                c_ok = [
                    (not hand_extra[i]["is_sx"]) and hand_extra[i]["star_cost"] <= stars and _is_pot_card_playable(hand_extra[i])
                    for i in range(nh)
                ]
                has_aoe_atk = any(
                    c_ok[i] and hand_extra[i]["is_all_enemies"] and (hand_extra[i]["is_x"] or max(0, hand_extra[i]["eff_cost"]) <= pot_budget)
                    for i in range(nh)
                )

                def _solve_hand_foe(f_i: int, budget: int, add_s: int, add_a: int) -> int:
                    dp_no = [0] * (budget + 1)
                    dp_aim = [0] * (budget + 1)
                    best_x_per = 0
                    best_x_aim_d = 0
                    fi_d = foes_info[f_i]
                    slot_d = fi_d["slot"]
                    for i in range(nh):
                        if not c_ok[i]:
                            continue
                        ce = hand_extra[i]
                        if not ce["aims_foe"] or (ce["is_random"] and sum(1 for xx in foes_info if xx["hittable"]) != 1):
                            continue
                        if ce["is_pacts_end"] and ce["pacts_end_blocked"]:
                            continue
                        pc = pot_hand_cards[i] if i < len(pot_hand_cards) else None
                        if pc is None:
                            continue
                        dvm = pc.get("dmg_variants") or {}
                        per0 = int((dvm.get((add_s, 0, False)) or {}).get(slot_d, 0))
                        if per0 <= 0:
                            continue
                        plays_i = 1 + max(0, ce["replay"])
                        hits_i = max(1, ce["hits"])
                        is_arr = ce["uses_arrow"]
                        per_a = int((dvm.get((add_s, add_a, False)) or {}).get(slot_d, 0)) if (add_a > 0 and is_arr) else per0
                        if ce["is_x"]:
                            x_per = per0 * plays_i
                            if x_per > best_x_per:
                                best_x_per = x_per
                                if add_a > 0 and is_arr:
                                    best_x_aim_d = max(0, (per_a - per0) * plays_i)
                            continue
                        co = max(0, ce["eff_cost"])
                        if co > budget:
                            continue
                        tot0 = per0 * hits_i * plays_i
                        tota = tot0 + max(0, (per_a - per0) * hits_i) if (add_a > 0 and is_arr) else tot0
                        for e in range(budget, co - 1, -1):
                            dp_aim[e] = max(dp_aim[e], dp_aim[e - co] + tot0, dp_no[e - co] + tota)
                            cand0 = dp_no[e - co] + tot0
                            if cand0 > dp_no[e]:
                                dp_no[e] = cand0
                    best_d = max(dp_no[budget], dp_aim[budget])
                    if best_x_per > 0:
                        chem_x = int(pot_eval_ctx.get("_chem_x", 0))
                        for spent in range(budget + 1):
                            eff_x = (budget - spent) + chem_x
                            if eff_x <= 0:
                                continue
                            xt = eff_x * best_x_per
                            best_d = max(best_d, dp_aim[spent] + xt, dp_no[spent] + xt + best_x_aim_d)
                    hs_v = fi_d["hs_rem"]
                    if hs_v >= 0:
                        best_d = min(best_d, max(0, fi_d["block"]) + hs_v)
                    return best_d

                best_b_sc = -1
                best_b_f = best_atk_kill_f = -1
                best_atk_kill_inc = best_bonus_single = sum_aoe_bonus = new_kills_tot = req_kills_pot = 0
                any_new_k = any_k_atk = False
                for f, fi in enumerate(foes_info):
                    req_f = (not use_primary_rule) or (not fi["is_secondary"])
                    if not fi["hittable"]:
                        if req_f and fi["kill_before_act"]:
                            req_kills_pot += 1
                        continue
                    base_d = _solve_hand_foe(f, base_budget, 0, 0)
                    pot_d = _solve_hand_foe(f, pot_budget, str_gain, aim_gain)
                    bonus_d = max(0, pot_d - base_d)
                    if bonus_d <= 0:
                        if req_f and fi["kill_before_act"]:
                            req_kills_pot += 1
                        continue
                    dir_add = max(0, direct_pot_hp_dmg[f]) if is_direct_dmg_pot else 0
                    bonus_hp = (min(bonus_d, bonus_d if energy_gain > 0 else 0) if fi["slippery"] > 0 else bonus_d) + dir_add
                    _, _, en, wins_all = _eval_foe_impact(f, bonus_hp)
                    if en:
                        any_new_k = True
                        if not fi["stops_combat_end"]:
                            new_kills_tot += 1
                        if fi["incoming"] > 0 or (wins_all and any_secondary_attacking):
                            any_k_atk = True
                        if fi["incoming"] > best_atk_kill_inc:
                            best_atk_kill_inc = fi["incoming"]
                            best_atk_kill_f = f
                    if req_f and (en or fi["kill_before_act"]):
                        req_kills_pot += 1
                    sum_aoe_bonus += bonus_d
                    inc = fi["incoming"]
                    sc_b = (2_000_000 if wins_all else 0) + (500_000 if (en and inc > 0) else 0) + (200_000 if en else 0) + bonus_d
                    if sc_b > best_b_sc:
                        best_b_sc = sc_b
                        best_b_f = f
                        best_bonus_single = bonus_d
                if best_b_f >= 0:
                    can_win_multi = n_living_foes == 1 or (base_req_kills + 1 >= req_total_foes) or has_aoe_atk
                    all_win = all_req_can_end and req_total_foes > 0 and any_new_k and req_kills_pot >= req_total_foes and can_win_multi
                    if (not is_direct_dmg_pot) and best_bonus_single > dmg_single:
                        dmg_single = best_bonus_single
                        dmg_aoe = max(best_bonus_single, sum_aoe_bonus) if has_aoe_atk else best_bonus_single
                        best_target_row = foes_info[best_b_f]["row"]
                    if any_new_k:
                        lethal_enabling = True
                        add_k = new_kills_tot if (has_aoe_atk or is_direct_dmg_pot) else min(1, new_kills_tot)
                        foe_kills_pot = max(foe_kills_pot, min(n_living_foes, base_foe_kills + add_k))
                    if any_k_atk:
                        kills_attacker = True
                    if all_win:
                        pot_kills_all_req = True
                        foe_kills_pot = n_living_foes
                        if any_secondary_attacking:
                            kills_attacker = True
                        if n_living_foes == 1 or has_aoe_atk:
                            all_dead = [True] * n_living_foes
                            exp_h = [foe_explosive_list[f] for f in range(n_living_foes) if foe_explosive_list[f] > 0]
                            lk = _sim_c5_loss(base_mid_turn_blk, base_end_block, foe_dead_ovr=all_dead, extra_exp_hits=exp_h)
                            if lk < hp_loss_pot:
                                hp_loss_pot = lk
                    elif best_atk_kill_f >= 0 and n_living_foes > 0:
                        one_dead = [False] * n_living_foes
                        one_dead[best_atk_kill_f] = True
                        exp_h = [foe_explosive_list[best_atk_kill_f]] if foe_explosive_list[best_atk_kill_f] > 0 else []
                        lo = _sim_c5_loss(cur_block, base_end_block, foe_dead_ovr=one_dead, extra_exp_hits=exp_h)
                        if lo < hp_loss_pot:
                            hp_loss_pot = lo

        if deterministic:
            fl |= int(flags_cls.DETERMINISTIC_EXACT)
        if direct_kill:
            fl |= int(flags_cls.DIRECT_KILL)
        if lethal_enabling:
            fl |= int(flags_cls.LETHAL_ENABLING)
        if kills_attacker:
            fl |= int(flags_cls.KILLS_ATTACKER)
        if blocked_by_art:
            fl |= int(flags_cls.BLOCKED_BY_ARTIFACT)
        if pot_kills_all_req and (direct_kill or lethal_enabling):
            fl |= int(flags_cls.KILLS_ALL_FOES)
        if usable and player_side:
            if hp_loss_pot < base_loss_min or (immediate_heal > 0 and base_loss_min > 0):
                fl |= int(flags_cls.REDUCES_HP_LOSS)
            if base_lethal_unav and (hp + immediate_heal - hp_loss_pot) > 0:
                fl |= int(flags_cls.SAVES_LETHAL)

        out_rows.append([
            pr, best_target_row, max(0, dmg_single), max(0, dmg_aoe),
            max(0, block_gain), max(0, heal_gain), max(0, energy_gain), max(0, draw_gain),
            max(0, vuln_amt), max(0, weak_amt), max(0, str_gain), max(0, dex_gain),
            max(0, poison_amt), max(0, aux_amt), max(0, hp_loss_pot), max(0, foe_kills_pot), fl,
        ])
    return out_rows


# =====================================================================================================
#  Wave 1C.3: Exact Calc6 Orb Simulator, Summon Solver, and CardX Orb Preview (ObsEncoder.Calc6.cs)
# =====================================================================================================

_ORB_NONE = 0
_ORB_LIGHTNING = 1
_ORB_FROST = 2
_ORB_DARK = 3
_ORB_PLASMA = 4
_ORB_GLASS = 5
_ORB_UNKNOWN = 6

_ORB_KIND_FROM_NAME = {
    "LIGHTNING": _ORB_LIGHTNING,
    "FROST": _ORB_FROST,
    "DARK": _ORB_DARK,
    "PLASMA": _ORB_PLASMA,
    "GLASS": _ORB_GLASS,
}

_CORE_DET_ORB_TAGS = frozenset({
    "dualcast", "quadcast", "multi_cast", "shatter",
    "zap", "ball_lightning", "tempest", "voltaic",
    "coolheaded", "cold_snap", "glacier", "ice_lance", "hibernate", "chill",
    "darkness", "null", "shadow_shield", "rainbow", "consuming_shadow",
    "fusion", "meteor_strike", "glasswork", "refract",
})


def _peek_waived_cost(
    free_mask: int, cost: int, star: int,
    free_both: int, free_eng: int, free_skl: int, free_atk: int, free_pwr: int, free_eth: int,
) -> tuple[int, int]:
    eff_c, eff_s = cost, star
    if free_mask == 0:
        return eff_c, eff_s
    if eff_s > 0 and (free_mask & 1) and free_both > 0:
        return 0, 0
    if eff_c > 0:
        if (free_mask & 4) and free_skl > 0:
            eff_c = 0
        elif (free_mask & 2) and free_atk > 0:
            eff_c = 0
        elif (free_mask & 8) and free_pwr > 0:
            eff_c = 0
        elif (free_mask & 16) and free_eth > 0:
            eff_c = 0
        elif (free_mask & 32) and free_eng > 0:
            eff_c = 0
        elif (free_mask & 1) and free_both > 0:
            eff_c, eff_s = 0, 0
    return eff_c, eff_s


def _try_consume_waiver(
    free_mask: int, c_cost: int, c_star: int,
    rem_w: list[int],
) -> tuple[int, int]:
    """rem_w = [free_both, free_eng, free_skl, free_atk, free_pwr, free_eth]."""
    if free_mask == 0:
        return c_cost, c_star
    if c_star > 0 and (free_mask & 1) and rem_w[0] > 0:
        rem_w[0] -= 1
        return 0, 0
    if c_cost > 0:
        if (free_mask & 4) and rem_w[2] > 0:
            rem_w[2] -= 1
            return 0, c_star
        if (free_mask & 2) and rem_w[3] > 0:
            rem_w[3] -= 1
            return 0, c_star
        if (free_mask & 8) and rem_w[4] > 0:
            rem_w[4] -= 1
            return 0, c_star
        if (free_mask & 16) and rem_w[5] > 0:
            rem_w[5] -= 1
            return 0, c_star
        if (free_mask & 32) and rem_w[1] > 0:
            rem_w[1] -= 1
            return 0, c_star
        if (free_mask & 1) and rem_w[0] > 0:
            rem_w[0] -= 1
            return 0, 0
    return c_cost, c_star


def _init_orb_sim_queue(
    orbs_detailed: list[Any] | tuple[Any, ...],
    orb_glass_bases: list[int] | tuple[int, ...] | None,
) -> list[list[int]]:
    q: list[list[int]] = []
    n = min(len(orbs_detailed), 10)
    for i in range(n):
        name, pas, evk = orbs_detailed[i]
        k = _ORB_KIND_FROM_NAME.get(name, _ORB_NONE)
        gb = max(0, int(orb_glass_bases[i])) if (k == _ORB_GLASS and orb_glass_bases and i < len(orb_glass_bases)) else 0
        q.append([k, max(0, int(pas)), max(0, int(evk)), gb])
    return q


def _sim_orb_evoke_front(
    q: list[list[int]],
    dequeue: bool,
    thunder_amt: int,
    acc: list[int],  # [frost_blk, plasma_eng]
    dark_hits: list[int],
    glass_hits: list[int],
    light_hits: list[int],
) -> None:
    if not q:
        return
    front = q.pop(0) if dequeue else q[0]
    k = front[0]
    evk = front[2]
    if k == _ORB_FROST:
        acc[0] += evk
    elif k == _ORB_PLASMA:
        acc[1] += evk
    elif k == _ORB_DARK:
        if evk > 0 and len(dark_hits) < 32:
            dark_hits.append(evk)
    elif k == _ORB_GLASS:
        if evk > 0 and len(glass_hits) < 32:
            glass_hits.append(evk)
    elif k == _ORB_LIGHTNING:
        if evk > 0 and len(light_hits) < 32:
            light_hits.append(evk)
        if thunder_amt > 0 and len(light_hits) < 32:
            light_hits.append(thunder_amt)


def _sim_orb_channel(
    q: list[list[int]],
    q_cap_box: list[int],
    zero_base_slots: bool,
    kind: int,
    focus: int,
    infused_bonus: int,
    thunder_amt: int,
    acc: list[int],
    dark_hits: list[int],
    glass_hits: list[int],
    light_hits: list[int],
) -> None:
    if zero_base_slots and q_cap_box[0] == 0:
        q_cap_box[0] = 1
    if q_cap_box[0] <= 0:
        return
    if len(q) >= q_cap_box[0]:
        _sim_orb_evoke_front(q, True, thunder_amt, acc, dark_hits, glass_hits, light_hits)
    if len(q) >= 10 or len(q) >= q_cap_box[0]:
        return
    if kind == _ORB_LIGHTNING:
        slot = [kind, max(0, 3 + focus + infused_bonus), max(0, 8 + focus + infused_bonus), 0]
    elif kind == _ORB_FROST:
        slot = [kind, max(0, 2 + focus), max(0, 5 + focus), 0]
    elif kind == _ORB_DARK:
        slot = [kind, max(0, 6 + focus), 6, 0]
    elif kind == _ORB_PLASMA:
        slot = [kind, 1, 2, 0]
    elif kind == _ORB_GLASS:
        g_pas = max(0, 4 + focus)
        slot = [kind, g_pas, g_pas * 2, 4]
    else:
        slot = [_ORB_UNKNOWN, 0, 0, 0]
    q.append(slot)


def _apply_focus_delta_to_orb_queue(
    q: list[list[int]], focus_box: list[int], delta: int, infused_bonus: int
) -> None:
    if delta == 0:
        return
    focus_box[0] += delta
    f = focus_box[0]
    for slot in q:
        k = slot[0]
        if k == _ORB_LIGHTNING:
            slot[1] = max(0, 3 + f + infused_bonus)
            slot[2] = max(0, 8 + f + infused_bonus)
        elif k == _ORB_FROST:
            slot[1] = max(0, 2 + f)
            slot[2] = max(0, 5 + f)
        elif k == _ORB_DARK:
            slot[1] = max(0, 6 + f)
        elif k == _ORB_GLASS:
            slot[1] = max(0, slot[3] + f)
            slot[2] = slot[1] * 2


def _compute_orb_queue_eot_values(
    q: list[list[int]],
    focus: int,
    gold_cables: bool,
    cs_amt: int,
    thunder_amt: int,
) -> tuple[int, int, int, int, int, int, list[int], list[int], list[int]]:
    frost_blk = glass_aoe = light_pas = 0
    cs_frost = cs_glass = cs_light = 0
    cs_glass_hits: list[int] = []
    cs_light_hits: list[int] = []
    cs_dark_hits: list[int] = []
    q_len = len(q)
    for i, o in enumerate(q):
        front = gold_cables and i == 0
        k, pas = o[0], o[1]
        if k == _ORB_FROST:
            frost_blk += pas + (pas if front else 0)
        elif k == _ORB_LIGHTNING:
            light_pas += pas + (pas if front else 0)
        elif k == _ORB_GLASS:
            pas2 = 0
            if front:
                b_after1 = max(0, o[3] - 1) if pas > 0 else o[3]
                pas2 = max(0, b_after1 + focus)
            glass_aoe += pas + pas2
    if cs_amt > 0 and q_len > 0:
        to_evoke = min(cs_amt, q_len)
        for ei in range(to_evoke):
            idx = q_len - 1 - ei
            o = q[idx]
            front = gold_cables and idx == 0
            k, pas, evk, gb = o
            if k == _ORB_FROST:
                cs_frost += evk
            elif k == _ORB_GLASS:
                b1 = max(0, gb - 1) if pas > 0 else gb
                if front:
                    pas2 = max(0, b1 + focus)
                    if pas2 > 0:
                        b1 = max(0, b1 - 1)
                g_evk = max(0, b1 + focus) * 2
                cs_glass += g_evk
                if g_evk > 0 and len(cs_glass_hits) < 12:
                    cs_glass_hits.append(g_evk)
            elif k == _ORB_LIGHTNING:
                cs_light += evk + thunder_amt
                if evk > 0 and len(cs_light_hits) < 24:
                    cs_light_hits.append(evk)
                if thunder_amt > 0 and len(cs_light_hits) < 24:
                    cs_light_hits.append(thunder_amt)
            elif k == _ORB_DARK:
                post_dark = evk + pas * (2 if front else 1)
                if post_dark > 0 and len(cs_dark_hits) < 12:
                    cs_dark_hits.append(post_dark)
    return frost_blk, glass_aoe, light_pas, cs_frost, cs_glass, cs_light, cs_glass_hits, cs_light_hits, cs_dark_hits


def _is_core_deterministic_orb_card(tag: str | None, upg: int, rep_var: int, q_len: int, q_cap: int) -> bool:
    if not tag:
        return False
    if tag in _CORE_DET_ORB_TAGS:
        return True
    if tag == "spinner":
        return upg > 0
    if tag == "chaos":
        return q_cap > 0 and q_len + max(1, rep_var) > q_cap
    return False


def _orb_card_priority(tag: str, orbs_full: bool, near_full: bool, front_dark: bool, redundant_slot: bool) -> int:
    if tag in ("capacitor", "modded"):
        if orbs_full and front_dark:
            return 78 if redundant_slot else 96
        if near_full and front_dark:
            return 72 if redundant_slot else 90
        if orbs_full:
            return 68 if redundant_slot else 86
        return 62
    if tag in ("dualcast", "quadcast", "multi_cast", "shatter"):
        return 100
    if tag in ("biased_cognition", "defragment", "hotfix"):
        return 92
    if tag in ("glacier", "ice_lance", "hibernate", "chill", "rainbow", "meteor_strike", "darkness", "consuming_shadow"):
        return 84
    if tag in ("coolheaded", "cold_snap", "null", "shadow_shield", "fusion", "glasswork", "refract", "tempest", "voltaic", "zap", "ball_lightning"):
        return 74
    if tag in ("spinner", "chaos"):
        return 62
    return 0


def _get_card_orb_channel_count(
    tag: str | None, upg: int, rep_var: int, n_hittable: int, cur_e: int, chem_x_bonus: int, voltaic_ch: int
) -> int:
    if not tag:
        return 0
    if tag in ("zap", "ball_lightning", "coolheaded", "cold_snap", "darkness", "null", "shadow_shield", "fusion", "glasswork"):
        return 1
    if tag == "spinner":
        return 1 if upg > 0 else 0
    if tag == "glacier":
        return 2
    if tag in ("rainbow", "meteor_strike"):
        return 3
    if tag == "chill":
        return max(0, n_hittable)
    if tag in ("ice_lance", "hibernate", "refract", "consuming_shadow"):
        return max(0, rep_var)
    if tag == "chaos":
        return max(1, rep_var)
    if tag == "tempest":
        return max(0, cur_e + chem_x_bonus + (1 if upg > 0 else 0))
    if tag == "voltaic":
        return max(0, voltaic_ch)
    return 0


def _sim_orb_card_effect(
    tag: str,
    upg: int,
    lvl_vars: dict[str, Any],
    replay_mult: int,
    x_val: int,
    n_hittable: int,
    zero_base_slots: bool,
    voltaic_ch: int,
    q: list[list[int]],
    q_cap_box: list[int],
    focus_box: list[int],
    infused_bonus: int,
    thunder_amt: int,
    cs_box: list[int],
    acc: list[int],
    dark_hits: list[int],
    glass_hits: list[int],
    light_hits: list[int],
) -> None:
    rep_var = int((lvl_vars.get("Repeat") or {}).get("base", 0))
    focus_var = int((lvl_vars.get("FocusPower") or {}).get("base", 0))
    for _ in range(max(1, replay_mult)):
        if tag in ("defragment", "biased_cognition", "hotfix"):
            _apply_focus_delta_to_orb_queue(q, focus_box, max(0, focus_var), infused_bonus)
        elif tag in ("capacitor", "modded"):
            q_cap_box[0] = min(10, q_cap_box[0] + max(0, rep_var))
        elif tag == "dualcast":
            if q:
                _sim_orb_evoke_front(q, False, thunder_amt, acc, dark_hits, glass_hits, light_hits)
                _sim_orb_evoke_front(q, True, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "quadcast":
            reps = max(1, rep_var)
            if q:
                for i in range(reps):
                    _sim_orb_evoke_front(q, i == reps - 1, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "multi_cast":
            evk_cnt = max(0, x_val)
            if q and evk_cnt > 0:
                for i in range(evk_cnt):
                    _sim_orb_evoke_front(q, i == evk_cnt - 1, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "shatter":
            for _i in range(len(q)):
                _sim_orb_evoke_front(q, False, thunder_amt, acc, dark_hits, glass_hits, light_hits)
                _sim_orb_evoke_front(q, True, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag in ("zap", "ball_lightning"):
            _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_LIGHTNING, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "tempest":
            for _i in range(max(0, x_val)):
                _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_LIGHTNING, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "voltaic":
            for _i in range(max(0, voltaic_ch)):
                _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_LIGHTNING, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag in ("coolheaded", "cold_snap"):
            _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_FROST, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "glacier":
            for _i in range(2):
                _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_FROST, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag in ("ice_lance", "hibernate"):
            for _i in range(max(0, rep_var)):
                _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_FROST, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "chill":
            for _i in range(max(0, n_hittable)):
                _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_FROST, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "darkness":
            _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_DARK, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
            pulses = 2 if upg > 0 else 1
            for slot in q:
                if slot[0] == _ORB_DARK:
                    slot[2] += slot[1] * pulses
        elif tag in ("null", "shadow_shield"):
            _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_DARK, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "rainbow":
            for k in (_ORB_LIGHTNING, _ORB_FROST, _ORB_DARK):
                _sim_orb_channel(q, q_cap_box, zero_base_slots, k, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "consuming_shadow":
            for _i in range(max(0, rep_var)):
                _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_DARK, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
            cs_box[0] += 1
        elif tag == "fusion":
            _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_PLASMA, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "meteor_strike":
            for _i in range(3):
                _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_PLASMA, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "glasswork":
            _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_GLASS, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "refract":
            for _i in range(max(0, rep_var)):
                _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_GLASS, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "spinner":
            if upg > 0:
                _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_GLASS, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)
        elif tag == "chaos":
            for _i in range(max(1, rep_var)):
                _sim_orb_channel(q, q_cap_box, zero_base_slots, _ORB_UNKNOWN, focus_box[0], infused_bonus, thunder_amt, acc, dark_hits, glass_hits, light_hits)


def eval_orb_hits_on_enemy(
    hits: list[int],
    e_blk: int,
    slip: int,
    buf: int,
    e_intang: bool,
    hs_rem: int,
) -> tuple[int, int]:
    """Exact port of ObsEncoder.Calc6.cs:851-890 (EvalOrbHitsOnEnemy)."""
    cur_b = max(0, e_blk)
    cur_s = slip
    cur_buf = buf
    cur_hs = hs_rem
    b_l = h_l = 0
    for raw in hits:
        d = raw
        if d <= 0:
            continue
        if e_intang and d > 1:
            d = 1
        b = cur_b if cur_b < d else d
        cur_b -= b
        b_l += b
        rem = d - b
        if rem <= 0:
            continue
        if cur_buf > 0:
            cur_buf -= 1
            continue
        if cur_s > 0:
            rem = 1
            cur_s -= 1
        if cur_hs < (1 << 29):
            if rem > cur_hs:
                rem = cur_hs
            cur_hs -= rem
        h_l += rem
    return b_l + h_l, h_l


def _apply_one_orb_sim_hit(
    f: int,
    raw: int,
    sim_hp: list[int],
    sim_blk: list[int],
    sim_tot_d: list[int],
    sim_hp_d: list[int],
    sim_slip: list[int],
    sim_buf: list[int],
    sim_hs: list[int],
    sim_intang: list[bool],
    sim_alive: list[bool],
) -> None:
    if raw <= 0 or not sim_alive[f]:
        return
    d = 1 if (sim_intang[f] and raw > 1) else raw
    b = sim_blk[f] if sim_blk[f] < d else d
    sim_blk[f] -= b
    rem = d - b
    hp_lost = 0
    if rem > 0:
        if sim_buf[f] > 0:
            sim_buf[f] -= 1
        else:
            if sim_slip[f] > 0:
                rem = 1
                sim_slip[f] -= 1
            if sim_hs[f] < (1 << 29):
                if rem > sim_hs[f]:
                    rem = sim_hs[f]
                sim_hs[f] -= rem
            hp_lost = rem
    sim_tot_d[f] += b + hp_lost
    sim_hp_d[f] += hp_lost
    if sim_hp[f] >= 0:
        sim_hp[f] = max(0, sim_hp[f] - hp_lost)
        if sim_hp[f] <= 0:
            sim_alive[f] = False


def calc_card_x_orb_preview(
    tag: str,
    upg: int,
    lvl_vars: dict[str, Any],
    eff_x: int,
    replay_mult: int,
    *,
    orbs_detailed: list[Any] | tuple[Any, ...],
    orb_glass_bases: list[int] | tuple[int, ...] | None,
    orb_capacity: int,
    focus: int,
    infused_bonus: int,
    thunder_amt: int,
    cs_amt: int,
    zero_base_slots: bool,
    voltaic_ch: int,
    foe_rows: list[int],
    foe_hp: list[int],
    foe_blk: list[int],
    foe_hittable: list[bool],
    foe_slip: list[int],
    foe_buf: list[int],
    foe_intang: list[bool],
    foe_hs: list[int],
    foe_can_true_kill_orb: list[bool],
) -> tuple[int, int, bool]:
    """Exact port of ObsEncoder.Calc6.cs:892-980 (CalcCardXOrbPreview)."""
    best_foe_row = -1
    best_total_dmg = 0
    can_kill_best = False
    if eff_x <= 0 or tag not in ("multi_cast", "tempest"):
        return -1, 0, False
    n_hittable = sum(1 for ok in foe_hittable if ok)
    if n_hittable == 0:
        return -1, 0, False
    weakest_row = -1
    weakest_hp = 1 << 30
    for f, er in enumerate(foe_rows):
        if not foe_hittable[f]:
            continue
        chp = foe_hp[f]
        if chp < weakest_hp:
            weakest_hp = chp
            weakest_row = er

    q = _init_orb_sim_queue(orbs_detailed, orb_glass_bases)
    q_cap_box = [orb_capacity]
    focus_box = [focus]
    cs_box = [cs_amt]
    acc = [0, 0]
    dark_hits: list[int] = []
    glass_hits: list[int] = []
    light_hits: list[int] = []
    _sim_orb_card_effect(
        tag, upg, lvl_vars, replay_mult, eff_x, n_hittable, zero_base_slots, voltaic_ch,
        q, q_cap_box, focus_box, infused_bonus, thunder_amt, cs_box,
        acc, dark_hits, glass_hits, light_hits,
    )

    for f, er in enumerate(foe_rows):
        if not foe_hittable[f]:
            continue
        hit_buf = list(glass_hits)
        if er == weakest_row:
            hit_buf.extend(dark_hits)
        if n_hittable == 1:
            hit_buf.extend(light_hits)
        if len(hit_buf) > 64:
            hit_buf = hit_buf[:64]
        if not hit_buf:
            continue
        tot_d, hp_d = eval_orb_hits_on_enemy(
            hit_buf, foe_blk[f], foe_slip[f], foe_buf[f], foe_intang[f], foe_hs[f]
        )
        ehp = foe_hp[f]
        kills = ehp >= 0 and hp_d >= ehp and foe_can_true_kill_orb[f]
        if best_foe_row < 0 or (kills and not can_kill_best) or (kills == can_kill_best and tot_d > best_total_dmg):
            best_foe_row = er
            best_total_dmg = tot_d
            can_kill_best = kills
    return best_foe_row, best_total_dmg, can_kill_best


def solve_calc6_orbs(
    cand_items: list[dict[str, Any]],
    *,
    player_side: bool,
    orbs_detailed: list[Any] | tuple[Any, ...],
    orb_glass_bases: list[int] | tuple[int, ...] | None,
    orb_capacity: int,
    focus: int,
    infused_bonus: int,
    thunder_amt: int,
    gold_cables: bool,
    cs_amt: int,
    loop_amt: int,
    zero_base_slots: bool,
    voltaic_ch: int,
    energy: int,
    stars: int,
    arrows: int,
    limits: dict[str, int],
    replay_budget: dict[str, int],
    hp: int,
    block_now: int,
    base_block_reach: int,
    base_loss_min: int,
    plating: int,
    cloak_clasp: bool,
    cloak_blk: int,
    ripple_basin: bool,
    ripple_blk: int,
    attacks_played_turn: int,
    orichalcum: bool,
    ori_blk: int,
    fake_orichalcum: bool,
    fake_ori_blk: int,
    shadowmeld_amt: int,
    consuming_shadow_order: int,
    shadowmeld_order: int,
    hand_count: int,
    chem_x_bonus: int,
    wuppy_hp: int,
    osty_hp: int,
    intangible: bool,
    tungsten_rod: bool,
    beating_rem_cap: int,
    buffers: int,
    thorns: int,
    reflect: int,
    flame_barrier: int,
    player_doom: int,
    wither_active: bool,
    wither_left: list[int],
    next_wither_dmg: int,
    tainted_active: bool,
    vital_spark_sources: list[int],
    artifact_amt: int,
    enrage_active: bool,
    foe_enrage: list[int],
    foe_hp: list[int],
    foe_blk: list[int],
    foe_hittable: list[bool],
    foe_slip: list[int],
    foe_buf: list[int],
    foe_intang: list[bool],
    foe_hs: list[int],
    foe_can_die: list[bool],
    foe_explosive: list[int],
    foe_should_die: list[bool],
    foe_unmodeled_guard: list[bool],
    foe_has_illusion: list[bool],
    foe_stops_end: list[bool],
    foe_is_secondary: list[bool],
    foe_crab_str: list[int],
    has_dead_stop_combat: bool,
    sim_hits: list[tuple[int, bool, bool, int, bool]],
    intent_metas: list[Any],
    foe_stats: list[list[Any]],
    paper_krane: bool,
    target_vuln: bool,
    cruelty_amt: int,
    player_tainted_amt: int,
    per_enemy_cand_dmg: list[list[int]],  # [f][ci] targeted dmg per hit on foe f
    per_enemy_cand_aims: list[list[bool]],  # [f][ci] aims at foe f
    target_colossus: bool = False,
) -> dict[str, Any]:
    """Exact port of ObsEncoder.Calc6.cs:1083-2435 (SolveCalc6Orbs)."""
    init_q = _init_orb_sim_queue(orbs_detailed, orb_glass_bases)
    init_len = len(init_q)
    init_cap = orb_capacity
    orb_front_kind = init_q[0][0] if init_len > 0 else _ORB_NONE
    orb_front_evoke_val = init_q[0][2] if init_len > 0 else 0
    orb_full_slots = init_cap > 0 and init_len >= init_cap
    n_foe = len(foe_hp)
    n_cand = len(cand_items)

    out: dict[str, Any] = {
        "orb_front_kind": orb_front_kind,
        "orb_front_evoke_val": orb_front_evoke_val,
        "orb_full_slots": orb_full_slots,
        "orb_net_frost_blk": 0,
        "orb_net_plasma_eng": 0,
        "orb_evoke_dmg_best_foe": 0,
        "orb_hp_loss_min": base_loss_min,
        "orb_total_blk_reach": base_block_reach,
        "orb_dark_lethal_now": False,
        "orb_evoke_kills_any": False,
        "best_orb_dmg": [0] * n_foe,
        "best_orb_hp_dmg": [0] * n_foe,
        "best_orb_comb_dmg": [0] * n_foe,
        "best_orb_comb_hp_dmg": [0] * n_foe,
        "card_extra_flags": {},
    }
    if not player_side:
        return out

    has_quick_cs = init_len > 0 and cs_amt > 0
    can_play_any = limits["max_cards"] > 0 and n_cand > 0

    has_any_core_orb = False
    if can_play_any:
        for cc in cand_items:
            if cc["is_skill"] and limits["max_skills"] <= 0:
                continue
            if cc["is_bound"] and limits["max_bound"] <= 0:
                continue
            if _is_core_deterministic_orb_card(cc["orb_tag"], cc["upg"], cc["orb_rep_var"], init_len, init_cap):
                has_any_core_orb = True
                break

    orb_cands: list[int] = []
    orb_prio: list[int] = []
    if can_play_any:
        quick_front_dark = orb_front_kind == _ORB_DARK
        quick_near_full = init_cap > 0 and init_len + 1 >= init_cap
        best_slot_ci = -1
        best_slot_cost = 1 << 30
        if init_cap < 10 and has_any_core_orb:
            for i, cc in enumerate(cand_items):
                if cc["orb_tag"] not in ("capacitor", "modded"):
                    continue
                if cc["is_skill"] and limits["max_skills"] <= 0:
                    continue
                if cc["is_bound"] and limits["max_bound"] <= 0:
                    continue
                ec, es = _peek_waived_cost(
                    cc["free_mask"], cc["cost"], cc["star"],
                    limits["free_both"], limits["free_eng"], limits["free_skl"],
                    limits["free_atk"], limits["free_pwr"], limits["free_eth"],
                )
                if ec > energy or es > stars:
                    continue
                sc = ec * 10 + es
                if best_slot_ci < 0 or sc < best_slot_cost:
                    best_slot_ci = i
                    best_slot_cost = sc

        for i, cc in enumerate(cand_items):
            ot = cc["orb_tag"]
            if not ot:
                continue
            if cc["is_skill"] and limits["max_skills"] <= 0:
                continue
            if cc["is_bound"] and limits["max_bound"] <= 0:
                continue
            ok_orb = (
                _is_core_deterministic_orb_card(ot, cc["upg"], cc["orb_rep_var"], init_len, init_cap)
                or (ot in ("defragment", "biased_cognition", "hotfix") and (init_len > 0 or has_any_core_orb))
                or (ot in ("capacitor", "modded") and init_cap < 10 and has_any_core_orb)
            )
            if not ok_orb:
                continue
            red_slot = ot in ("capacitor", "modded") and best_slot_ci >= 0 and i != best_slot_ci
            pr = _orb_card_priority(ot, orb_full_slots, quick_near_full, quick_front_dark, red_slot)
            if len(orb_cands) < 7:
                orb_cands.append(i)
                orb_prio.append(pr)
            else:
                worst = min(range(len(orb_cands)), key=lambda j: orb_prio[j])
                if pr > orb_prio[worst]:
                    orb_cands[worst] = i
                    orb_prio[worst] = pr

    if not orb_cands and not has_quick_cs:
        return out

    # Insertion sort descending by priority (preserving tie order matching C#)
    for a in range(1, len(orb_cands)):
        ki, kp = orb_cands[a], orb_prio[a]
        j = a - 1
        while j >= 0 and orb_prio[j] < kp:
            orb_cands[j + 1] = orb_cands[j]
            orb_prio[j + 1] = orb_prio[j]
            j -= 1
        orb_cands[j + 1] = ki
        orb_prio[j + 1] = kp

    base_eot_frost, base_eot_glass, base_eot_light, base_cs_frost, base_cs_glass, base_cs_light, b_cs_gh, b_cs_lh, b_cs_dh = (
        _compute_orb_queue_eot_values(init_q, focus, gold_cables, cs_amt, thunder_amt)
    )
    base_tot_frost_eot = base_eot_frost + base_cs_frost

    non_orb_blk_idx: list[int] = []
    has_non_orb_bw = False
    if orb_cands:
        orb_cand_set = set(orb_cands)
        for i, cc in enumerate(cand_items):
            if len(non_orb_blk_idx) >= 16:
                break
            if cc["blk_val"] <= 0 or cc["is_x"] or cc["is_sx"] or cc["is_osty_sac"]:
                continue
            if cc["is_skill"] and limits["max_skills"] <= 0:
                continue
            if cc["is_bound"] and limits["max_bound"] <= 0:
                continue
            if i in orb_cand_set:
                continue
            if cc["is_blood_wall"] and cc["self_hp_loss"] > 0:
                has_non_orb_bw = True
            non_orb_blk_idx.append(i)

    n_hittable = sum(1 for h in foe_hittable if h)
    sole_hittable = next((f for f in range(n_foe) if foe_hittable[f]), -1)
    n_primary_foes = sum(1 for f in range(n_foe) if not foe_is_secondary[f])
    use_primary_rule = n_primary_foes > 0 and not has_dead_stop_combat
    any_init_crab = sum(1 for s_c in foe_crab_str if s_c > 0)
    base_cs_kills = [False] * n_foe

    if cs_amt > 0 and (b_cs_dh or b_cs_gh or (n_hittable == 1 and b_cs_lh)):
        sim_hp = list(foe_hp)
        sim_blk = [max(0, b) for b in foe_blk]
        sim_tot_d = [0] * n_foe
        sim_hp_d = [0] * n_foe
        sim_alive = [foe_hittable[f] and foe_hp[f] != 0 for f in range(n_foe)]
        sim_slip = list(foe_slip)
        sim_buf = list(foe_buf)
        sim_intang = list(foe_intang)
        sim_hs = list(foe_hs)
        for gh in b_cs_gh:
            for f in range(n_foe):
                if sim_alive[f]:
                    _apply_one_orb_sim_hit(f, gh, sim_hp, sim_blk, sim_tot_d, sim_hp_d, sim_slip, sim_buf, sim_hs, sim_intang, sim_alive)
        if n_hittable == 1 and sole_hittable >= 0:
            for lh in b_cs_lh:
                _apply_one_orb_sim_hit(sole_hittable, lh, sim_hp, sim_blk, sim_tot_d, sim_hp_d, sim_slip, sim_buf, sim_hs, sim_intang, sim_alive)
        det_base_dark = n_hittable == 1 or (base_eot_light == 0 and base_cs_light == 0 and base_eot_glass == 0)
        if det_base_dark and b_cs_dh:
            all_known = n_hittable == 1 or not any(sim_alive[f] and sim_hp[f] < 0 for f in range(n_foe))
            if all_known:
                for dh in b_cs_dh:
                    wf = -1
                    whp = 1 << 30
                    for f in range(n_foe):
                        if not sim_alive[f]:
                            continue
                        if n_hittable == 1:
                            wf = f
                            break
                        if sim_hp[f] < whp:
                            whp = sim_hp[f]
                            wf = f
                    if wf < 0:
                        break
                    alive_before = sim_alive[wf]
                    _apply_one_orb_sim_hit(wf, dh, sim_hp, sim_blk, sim_tot_d, sim_hp_d, sim_slip, sim_buf, sim_hs, sim_intang, sim_alive)
                    if alive_before and not sim_alive[wf] and foe_hp[wf] >= 0 and foe_should_die[wf]:
                        out["orb_dark_lethal_now"] = True
        for f in range(n_foe):
            if sim_tot_d[f] > out["best_orb_dmg"][f]:
                out["best_orb_dmg"][f] = sim_tot_d[f]
            if sim_hp_d[f] > out["best_orb_hp_dmg"][f]:
                out["best_orb_hp_dmg"][f] = sim_hp_d[f]
            if sim_tot_d[f] > out["orb_evoke_dmg_best_foe"]:
                out["orb_evoke_dmg_best_foe"] = sim_tot_d[f]
            if foe_hp[f] >= 0 and sim_hp_d[f] >= foe_hp[f] and foe_should_die[f]:
                out["orb_evoke_kills_any"] = True
                if not foe_unmodeled_guard[f] and not foe_has_illusion[f]:
                    base_cs_kills[f] = True

    if not orb_cands:
        return out

    n_oc = len(orb_cands)
    n_hits = len(sim_hits)
    wither_hit_dmg = min(next_wither_dmg, 1) if intangible else next_wither_dmg
    eval_every_prefix = wither_active or tainted_active or enrage_active or has_non_orb_bw
    inf_cap = 1 << 29

    # Precompute additive hit tables for Enrage & Tainted if needed (max 24 plays)
    max_pre = 24
    enr_table: dict[int, tuple[list[int], int]] = {}
    tnt_table: dict[int, tuple[list[int], int]] = {}

    def _get_precomp_hits(sk_p: int, tnt_p: int, crab_arr: list[int], any_crab: bool, foe_dead_ovr: list[bool], any_killed: bool) -> tuple[list[int] | None, int]:
        if not any_killed and not any_crab and sk_p > 0 and tnt_p == 0 and sk_p <= max_pre:
            if sk_p not in enr_table:
                buf_h = []
                extra_s = 0
                for h_idx, (odmg, hpow, _u, sf, _bd) in enumerate(sim_hits):
                    add = sk_p * foe_enrage[sf] if (hpow and 0 <= sf < n_foe and foe_enrage[sf] > 0) else 0
                    if add > 0:
                        fs = foe_stats[sf]
                        nd = recalc_foe_hit_with_delta(
                            intent_metas[h_idx] if h_idx < len(intent_metas) else None, odmg, add,
                            attacker_str=fs[0], attacker_weak=fs[1], paper_krane=paper_krane,
                            target_vuln=target_vuln, cruelty_amt=cruelty_amt, is_backstabbing=fs[2],
                            intangible=intangible, player_tainted_amt=player_tainted_amt,
                            attacker_debilitate=fs[4],
                            attacker_vuln=(fs[5] if len(fs) > 5 else False),
                            target_colossus=target_colossus,
                        )
                        buf_h.append(nd)
                        if nd > odmg:
                            extra_s += nd - odmg
                    else:
                        buf_h.append(odmg)
                enr_table[sk_p] = (buf_h, extra_s)
            return enr_table[sk_p]
        if not any_killed and not any_crab and tnt_p > 0 and sk_p == 0 and tnt_p <= max_pre:
            if tnt_p not in tnt_table:
                art_l = artifact_amt
                et = 0
                for _ in range(tnt_p):
                    for vs in vital_spark_sources:
                        if art_l > 0:
                            art_l -= 1
                        else:
                            et += vs
                buf_h = []
                extra_s = 0
                for h_idx, (odmg, hpow, _u, sf, _bd) in enumerate(sim_hits):
                    if et > 0 and hpow and 0 <= sf < n_foe:
                        fs = foe_stats[sf]
                        nd = recalc_foe_hit_with_delta(
                            intent_metas[h_idx] if h_idx < len(intent_metas) else None, odmg, et,
                            attacker_str=fs[0], attacker_weak=fs[1], paper_krane=paper_krane,
                            target_vuln=target_vuln, cruelty_amt=cruelty_amt, is_backstabbing=fs[2],
                            intangible=intangible, player_tainted_amt=player_tainted_amt,
                            attacker_debilitate=fs[4],
                            attacker_vuln=(fs[5] if len(fs) > 5 else False),
                            target_colossus=target_colossus,
                        )
                        buf_h.append(nd)
                        if nd > odmg:
                            extra_s += nd - odmg
                    else:
                        buf_h.append(odmg)
                tnt_table[tnt_p] = (buf_h, extra_s)
            return tnt_table[tnt_p]

        extra_t = 0
        if tainted_active and tnt_p > 0:
            art_l = artifact_amt
            for _ in range(tnt_p):
                for vs in vital_spark_sources:
                    if art_l > 0:
                        art_l -= 1
                    else:
                        extra_t += vs
        buf_h = []
        extra_s = 0
        for h_idx, (odmg, hpow, _u, sf, _bd) in enumerate(sim_hits):
            if 0 <= sf < n_foe and any_killed and foe_dead_ovr[sf]:
                buf_h.append(odmg)
                continue
            enr_add = (sk_p * foe_enrage[sf]) if (enrage_active and sk_p > 0 and 0 <= sf < n_foe) else 0
            cr_add = crab_arr[sf] if (any_crab and 0 <= sf < n_foe) else 0
            tot_add = extra_t + enr_add + cr_add
            if tot_add > 0 and hpow and 0 <= sf < n_foe:
                fs = foe_stats[sf]
                nd = recalc_foe_hit_with_delta(
                    intent_metas[h_idx] if h_idx < len(intent_metas) else None, odmg, tot_add,
                    attacker_str=fs[0], attacker_weak=fs[1], paper_krane=paper_krane,
                    target_vuln=target_vuln, cruelty_amt=cruelty_amt, is_backstabbing=fs[2],
                    intangible=intangible, player_tainted_amt=player_tainted_amt,
                    attacker_debilitate=fs[4],
                    attacker_vuln=(fs[5] if len(fs) > 5 else False),
                    target_colossus=target_colossus,
                )
                buf_h.append(nd)
                if nd > odmg:
                    extra_s += nd - odmg
            else:
                buf_h.append(odmg)
        return buf_h, extra_s

    seqs: list[tuple[int, ...]] = []
    max_d = min(3, n_oc)
    d3_cap = min(5, n_oc)
    for a in range(n_oc):
        if len(seqs) >= 128:
            break
        seqs.append((a,))
        if max_d >= 2:
            for b in range(n_oc):
                if len(seqs) >= 128:
                    break
                if b == a:
                    continue
                seqs.append((a, b))
                if max_d >= 3 and a < d3_cap and b < d3_cap:
                    for c_i in range(d3_cap):
                        if len(seqs) >= 128:
                            break
                        if c_i == a or c_i == b:
                            continue
                        seqs.append((a, b, c_i))

    seq_recs: list[tuple[int, int, int, bool]] = []  # (depth, first_ci, kill_mask, kills_all)
    min_foe_kill_depth = [1 << 30] * n_foe
    min_all_kill_depth = 1 << 30
    best_loss_local = base_loss_min
    best_blk_reach_local = base_block_reach

    for seq in seqs:
        q = [list(slot) for slot in init_q]
        q_cap_box = [init_cap]
        focus_box = [focus]
        cs_box = [cs_amt]
        cur_e, cur_s, cur_a = energy, stars, arrows
        cards_used = skills_used = bound_used = 0
        total_plays = skill_plays = tainted_plays = 0
        used_atk = False
        card_direct_blk = 0
        acc = [0, 0]  # [frost_evk_blk, plasma_eng]
        energy_spent = 0
        x_used = 0
        rem_w = [
            limits["free_both"], limits["free_eng"], limits["free_skl"],
            limits["free_atk"], limits["free_pwr"], limits["free_eth"],
        ]
        rep_d = replay_budget["any_dup"]
        rep_ec = replay_budget["any_echo"]
        rep_ax = replay_budget["any_axe"]
        rep_bu = replay_budget["skill_burst"]
        rep_ot = replay_budget["atk_onetwo"]
        rep_wc = replay_budget["wah_cho_ki"]

        dark_hits: list[int] = []
        glass_hits: list[int] = []
        light_hits: list[int] = []
        step_eff_rep: list[int] = []
        seq_valid = True

        for oc_idx in seq:
            ci = orb_cands[oc_idx]
            cc = cand_items[ci]
            if cards_used + 1 > limits["max_cards"]:
                seq_valid = False
                break
            if cc["is_skill"] and skills_used + 1 > limits["max_skills"]:
                seq_valid = False
                break
            if cc["is_bound"] and bound_used + 1 > limits["max_bound"]:
                seq_valid = False
                break
            if cc["uses_arrow"] and cur_a <= 0:
                seq_valid = False
                break

            c_cost, c_star = _try_consume_waiver(cc["free_mask"], cc["cost"], cc["star"], rem_w)
            x_val = 0
            if cc["is_x"]:
                if x_used > 0 or c_star > cur_s:
                    seq_valid = False
                    break
                raw_e = cur_e
                plus_one = cc["upg"] > 0 and cc["orb_tag"] in ("multi_cast", "tempest")
                x_val = raw_e + chem_x_bonus + (1 if plus_one else 0)
                energy_spent += raw_e
                cur_e = 0
                cur_s -= c_star
                x_used += 1
            else:
                if c_cost > cur_e or c_star > cur_s:
                    seq_valid = False
                    break
                cur_e -= c_cost
                cur_s -= c_star
                energy_spent += c_cost
            if cc["uses_arrow"]:
                cur_a -= 1
            cards_used += 1
            if cc["is_skill"]:
                skills_used += 1
            if cc["is_bound"]:
                bound_used += 1
            if cc["is_attack"]:
                used_atk = True

            extra_rep = 0
            if rep_d > 0:
                extra_rep += 1
                rep_d -= 1
            if rep_ec > 0:
                extra_rep += 1
                rep_ec -= 1
            if rep_ax > 0:
                extra_rep += 1
                rep_ax -= 1
            if cc["is_skill"] and rep_bu > 0:
                extra_rep += 1
                rep_bu -= 1
            if cc["is_attack"] and rep_ot > 0:
                extra_rep += 1
                rep_ot -= 1
            if cc["is_wah_cho"] and rep_wc > 0:
                extra_rep += 1
                rep_wc -= 1
            eff_rep = cc["replay_mult"] + extra_rep
            step_eff_rep.append(eff_rep)

            total_plays += eff_rep
            if cc["is_skill"]:
                skill_plays += eff_rep
            if cc["is_tainted"]:
                tainted_plays += eff_rep
            card_direct_blk += cc["blk_val"] + cc["dup_bonus"] * extra_rep

            plasma_before = acc[1]
            _sim_orb_card_effect(
                cc["orb_tag"], cc["upg"], cc["lvl_vars"], eff_rep, x_val, n_hittable,
                zero_base_slots, voltaic_ch, q, q_cap_box, focus_box, infused_bonus,
                thunder_amt, cs_box, acc, dark_hits, glass_hits, light_hits,
            )
            plasma_gain = acc[1] - plasma_before
            if plasma_gain > 0:
                cur_e += plasma_gain

        if not seq_valid:
            continue

        frost_evk_blk, plasma_eng = acc
        new_eot_frost, new_eot_glass, new_eot_light, new_cs_frost, new_cs_glass, new_cs_light, cs_gh, cs_lh, cs_dh = (
            _compute_orb_queue_eot_values(q, focus_box[0], gold_cables, cs_box[0], thunder_amt)
        )
        net_orb_frost_blk = frost_evk_blk + (new_eot_frost + new_cs_frost - base_tot_frost_eot)
        if net_orb_frost_blk > out["orb_net_frost_blk"]:
            out["orb_net_frost_blk"] = net_orb_frost_blk
        net_plasma = plasma_eng - energy_spent
        if plasma_eng > 0 and net_plasma > out["orb_net_plasma_eng"]:
            out["orb_net_plasma_eng"] = net_plasma

        any_orb_foe_killed = False
        all_foes_dead_mid = False
        all_foes_dead_eot = False
        mid_exp_hits: list[int] = []
        eot_exp_hits: list[int] = []
        any_crab_trig = False
        has_mid_evk = bool(dark_hits or glass_hits or (n_hittable == 1 and light_hits))
        has_cs_evk = bool(cs_dh or cs_gh or (n_hittable == 1 and cs_lh))
        foe_dead_by_orb = [False] * n_foe
        crab_str_per_foe = [0] * n_foe

        if has_mid_evk or has_cs_evk:
            sim_hp = list(foe_hp)
            sim_blk = [max(0, b) for b in foe_blk]
            sim_tot_d = [0] * n_foe
            sim_hp_d = [0] * n_foe
            sim_alive = [foe_hittable[f] and foe_hp[f] != 0 for f in range(n_foe)]
            sim_slip = list(foe_slip)
            sim_buf = list(foe_buf)
            sim_intang = list(foe_intang)
            sim_hs = list(foe_hs)
            killed_mid = [False] * n_foe

            for gh in glass_hits:
                for f in range(n_foe):
                    if sim_alive[f]:
                        _apply_one_orb_sim_hit(f, gh, sim_hp, sim_blk, sim_tot_d, sim_hp_d, sim_slip, sim_buf, sim_hs, sim_intang, sim_alive)
            if n_hittable == 1 and sole_hittable >= 0:
                for lh in light_hits:
                    _apply_one_orb_sim_hit(sole_hittable, lh, sim_hp, sim_blk, sim_tot_d, sim_hp_d, sim_slip, sim_buf, sim_hs, sim_intang, sim_alive)
            seq_dark_killed_any = False
            for dh in dark_hits:
                wf = -1
                whp = (1 << 30) + 1
                for f in range(n_foe):
                    if not sim_alive[f]:
                        continue
                    ahp = sim_hp[f] if sim_hp[f] >= 0 else (1 << 30)
                    if ahp < whp:
                        whp = ahp
                        wf = f
                if wf < 0:
                    break
                ab = sim_alive[wf]
                _apply_one_orb_sim_hit(wf, dh, sim_hp, sim_blk, sim_tot_d, sim_hp_d, sim_slip, sim_buf, sim_hs, sim_intang, sim_alive)
                if ab and not sim_alive[wf] and foe_hp[wf] >= 0 and foe_should_die[wf]:
                    seq_dark_killed_any = True

            all_foes_dead_mid = n_foe > 0 and not has_dead_stop_combat
            for f in range(n_foe):
                k_mid = (
                    foe_hittable[f] and foe_hp[f] > 0 and not sim_alive[f]
                    and foe_should_die[f] and not foe_unmodeled_guard[f] and not foe_has_illusion[f]
                )
                killed_mid[f] = k_mid
                foe_dead_by_orb[f] = k_mid
                if k_mid:
                    any_orb_foe_killed = True
                    if foe_explosive[f] > 0 and len(mid_exp_hits) < n_foe:
                        mid_exp_hits.append(min(foe_explosive[f], 1) if intangible else foe_explosive[f])
                req_win = (not foe_is_secondary[f]) if use_primary_rule else True
                if req_win and (not k_mid or foe_stops_end[f]):
                    all_foes_dead_mid = False

            if not all_foes_dead_mid and has_cs_evk:
                for gh in cs_gh:
                    for f in range(n_foe):
                        if sim_alive[f]:
                            _apply_one_orb_sim_hit(f, gh, sim_hp, sim_blk, sim_tot_d, sim_hp_d, sim_slip, sim_buf, sim_hs, sim_intang, sim_alive)
                if n_hittable == 1 and sole_hittable >= 0:
                    for lh in cs_lh:
                        _apply_one_orb_sim_hit(sole_hittable, lh, sim_hp, sim_blk, sim_tot_d, sim_hp_d, sim_slip, sim_buf, sim_hs, sim_intang, sim_alive)
                det_cs_dark = n_hittable == 1 or (new_eot_light == 0 and new_cs_light == 0 and new_eot_glass == 0)
                if det_cs_dark and cs_dh:
                    all_known = n_hittable == 1 or not any(sim_alive[f] and sim_hp[f] < 0 for f in range(n_foe))
                    if all_known:
                        for dh in cs_dh:
                            wf = -1
                            whp = 1 << 30
                            for f in range(n_foe):
                                if not sim_alive[f]:
                                    continue
                                if n_hittable == 1:
                                    wf = f
                                    break
                                if sim_hp[f] < whp:
                                    whp = sim_hp[f]
                                    wf = f
                            if wf < 0:
                                break
                            ab = sim_alive[wf]
                            _apply_one_orb_sim_hit(wf, dh, sim_hp, sim_blk, sim_tot_d, sim_hp_d, sim_slip, sim_buf, sim_hs, sim_intang, sim_alive)
                            if ab and not sim_alive[wf] and foe_hp[wf] >= 0 and foe_should_die[wf]:
                                seq_dark_killed_any = True
                for f in range(n_foe):
                    if killed_mid[f]:
                        continue
                    k_eot = (
                        foe_hittable[f] and foe_hp[f] > 0 and not sim_alive[f]
                        and foe_should_die[f] and not foe_unmodeled_guard[f] and not foe_has_illusion[f]
                    )
                    if k_eot:
                        foe_dead_by_orb[f] = True
                        any_orb_foe_killed = True
                        if foe_explosive[f] > 0 and len(eot_exp_hits) < n_foe:
                            eot_exp_hits.append(min(foe_explosive[f], 1) if intangible else foe_explosive[f])

            if seq_dark_killed_any:
                out["orb_dark_lethal_now"] = True
                out["orb_evoke_kills_any"] = True

            all_foes_dead_eot = n_foe > 0 and not has_dead_stop_combat
            for f in range(n_foe):
                req_win = (not foe_is_secondary[f]) if use_primary_rule else True
                if req_win and (not foe_dead_by_orb[f] or foe_stops_end[f]):
                    all_foes_dead_eot = False
                    break
            if all_foes_dead_eot and use_primary_rule:
                for f in range(n_foe):
                    if foe_is_secondary[f]:
                        foe_dead_by_orb[f] = True

            if any_orb_foe_killed and not all_foes_dead_eot and any_init_crab > 0:
                dead_cnt = sum(1 for d in foe_dead_by_orb if d)
                for f in range(n_foe):
                    if not foe_dead_by_orb[f] and foe_crab_str[f] > 0:
                        crab_str_per_foe[f] = dead_cnt * foe_crab_str[f]
                        any_crab_trig = True

            seq_new_kill_mask = 0
            seq_all_pure_dead = n_foe > 0 and not has_dead_stop_combat
            seq_any_new_in_all = False
            seq_single_comb_kill = False
            seq_ci_set = {orb_cands[oc_idx] for oc_idx in seq}
            depth = len(seq)
            for f in range(n_foe):
                if sim_tot_d[f] > out["best_orb_dmg"][f]:
                    out["best_orb_dmg"][f] = sim_tot_d[f]
                if sim_hp_d[f] > out["best_orb_hp_dmg"][f]:
                    out["best_orb_hp_dmg"][f] = sim_hp_d[f]
                if sim_tot_d[f] > out["orb_evoke_dmg_best_foe"]:
                    out["orb_evoke_dmg_best_foe"] = sim_tot_d[f]
                seq_card_dmg = 0
                can_add_card = sim_slip[f] == 0 and sim_buf[f] == 0 and not sim_intang[f] and sim_hs[f] >= inf_cap
                if can_add_card:
                    for s_i, oc_idx in enumerate(seq):
                        sci = orb_cands[oc_idx]
                        if not per_enemy_cand_aims[f][sci]:
                            continue
                        per = per_enemy_cand_dmg[f][sci]
                        if per > 0:
                            sc_hits = cand_items[sci]["calc6_hits"]
                            seq_card_dmg += per * max(1, sc_hits) * step_eff_rep[s_i]
                    rem_ea, rem_sa = cur_e, cur_s
                    rem_ca = inf_cap if limits["max_cards"] >= inf_cap else max(0, limits["max_cards"] - cards_used)
                    rem_ska = inf_cap if limits["max_skills"] >= inf_cap else max(0, limits["max_skills"] - skills_used)
                    rem_ba = inf_cap if limits["max_bound"] >= inf_cap else max(0, limits["max_bound"] - bound_used)
                    rem_wa = list(rem_w)
                    for ci2 in range(n_cand):
                        if rem_ca <= 0:
                            break
                        if ci2 in seq_ci_set:
                            continue
                        ac = cand_items[ci2]
                        if ac["is_x"] or ac["is_sx"] or ac["uses_arrow"]:
                            continue
                        if ac["is_skill"] and rem_ska <= 0:
                            continue
                        if ac["is_bound"] and rem_ba <= 0:
                            continue
                        if not per_enemy_cand_aims[f][ci2]:
                            continue
                        ec, es = _peek_waived_cost(ac["free_mask"], ac["cost"], ac["star"], *rem_wa)
                        if ec > rem_ea or es > rem_sa:
                            continue
                        per = per_enemy_cand_dmg[f][ci2]
                        if per <= 0:
                            continue
                        acc_c, acc_s = _try_consume_waiver(ac["free_mask"], ac["cost"], ac["star"], rem_wa)
                        seq_card_dmg += per * max(1, ac["calc6_hits"]) * ac["replay_mult"]
                        rem_ea -= acc_c
                        rem_sa -= acc_s
                        if rem_ca < inf_cap:
                            rem_ca -= 1
                        if ac["is_skill"] and rem_ska < inf_cap:
                            rem_ska -= 1
                        if ac["is_bound"] and rem_ba < inf_cap:
                            rem_ba -= 1
                comb_tot = sim_tot_d[f] + seq_card_dmg
                comb_hp = sim_hp_d[f] + max(0, seq_card_dmg - sim_blk[f])
                if comb_tot > out["best_orb_comb_dmg"][f]:
                    out["best_orb_comb_dmg"][f] = comb_tot
                if comb_hp > out["best_orb_comb_hp_dmg"][f]:
                    out["best_orb_comb_hp_dmg"][f] = comb_hp

                eligible = foe_hittable[f] and foe_hp[f] > 0 and foe_should_die[f]
                if eligible and sim_hp_d[f] >= foe_hp[f]:
                    out["orb_evoke_kills_any"] = True
                clean = eligible and not foe_unmodeled_guard[f] and not foe_has_illusion[f]
                pure_k = clean and sim_hp_d[f] >= foe_hp[f]
                comb_k = (
                    clean and can_add_card and sim_hp_d[f] > 0
                    and comb_hp >= foe_hp[f] and max(0, seq_card_dmg - foe_blk[f]) < foe_hp[f]
                )
                is_new_k = (not base_cs_kills[f]) or killed_mid[f]
                req_win = (not foe_is_secondary[f]) if use_primary_rule else True
                if (pure_k or comb_k) and is_new_k:
                    if f < 32:
                        seq_new_kill_mask |= 1 << f
                    if depth < min_foe_kill_depth[f]:
                        min_foe_kill_depth[f] = depth
                    if (n_foe == 1 or (use_primary_rule and n_primary_foes == 1 and not foe_is_secondary[f])) and not foe_stops_end[f]:
                        seq_single_comb_kill = True
                if req_win:
                    if not pure_k or foe_stops_end[f]:
                        seq_all_pure_dead = False
                    elif is_new_k:
                        seq_any_new_in_all = True

            seq_kills_all = (
                ((n_foe == 1 or (use_primary_rule and n_primary_foes == 1)) and seq_single_comb_kill)
                or (n_foe > 1 and seq_all_pure_dead and seq_any_new_in_all)
            )
            if seq_kills_all and depth < min_all_kill_depth:
                min_all_kill_depth = depth
            if seq_new_kill_mask != 0 or seq_kills_all:
                seq_recs.append((depth, orb_cands[seq[0]], seq_new_kill_mask, seq_kills_all))

        def _eval_orb_block_state(
            cur_extra_non_orb_blk: int,
            cur_extra_cards: int,
            cur_tot_plays: int,
            cur_sk_plays: int,
            cur_taint_plays: int,
            cur_bw_plays: int,
            cur_bw_dmg: int,
            cur_used_atk: bool,
        ) -> None:
            nonlocal best_loss_local, best_blk_reach_local
            tot_new_withers = 0
            if wither_active and not all_foes_dead_mid and cur_tot_plays > 0:
                for cl in wither_left:
                    if cur_tot_plays >= cl:
                        tot_new_withers += 1 + (cur_tot_plays - cl) // 6
            hand_after = max(0, hand_count - cards_used - cur_extra_cards)
            free_hand_slots = max(0, 10 - hand_after)
            withers_in_hand = min(tot_new_withers, free_hand_slots)
            prefix_hits = [wither_hit_dmg] * min(withers_in_hand, 24)
            for eh in eot_exp_hits:
                if len(prefix_hits) < 24:
                    prefix_hits.append(eh)
            hand_at_end = hand_after + withers_in_hand

            mid_turn_blk = block_now + card_direct_blk + frost_evk_blk + cur_extra_non_orb_blk
            raw_new_end = (
                plating + new_eot_frost
                + (hand_at_end * cloak_blk if cloak_clasp else 0)
                + (ripple_blk if (ripple_basin and attacks_played_turn == 0 and not cur_used_atk) else 0)
            )
            if mid_turn_blk == 0:
                raw_new_end += (ori_blk if orichalcum else 0) + (fake_ori_blk if fake_orichalcum else 0)
            eff_cs_new = (
                _apply_shadowmeld(new_cs_frost, shadowmeld_amt)
                if (shadowmeld_amt > 0 and 0 <= consuming_shadow_order < shadowmeld_order)
                else new_cs_frost
            )
            new_end_blk = _apply_shadowmeld(raw_new_end, shadowmeld_amt) + eff_cs_new
            tot_avail_blk = mid_turn_blk + new_end_blk

            hit_ovr = None
            extra_add_dmg = 0
            if not all_foes_dead_eot and n_hits > 0:
                need_enr = enrage_active and cur_sk_plays > 0
                need_tnt = tainted_active and cur_taint_plays > 0
                if any_crab_trig or need_enr or need_tnt:
                    hit_ovr, extra_add_dmg = _get_precomp_hits(
                        cur_sk_plays if need_enr else 0,
                        cur_taint_plays if need_tnt else 0,
                        crab_str_per_foe,
                        any_crab_trig,
                        foe_dead_by_orb,
                        any_orb_foe_killed,
                    )

            seq_loss = sim_loss(
                sim_hits,
                tot_avail_blk,
                hp,
                wuppy_hp=wuppy_hp,
                osty_hp=osty_hp,
                intangible=intangible,
                tungsten_rod=tungsten_rod,
                beating_rem_cap=beating_rem_cap,
                buffers=buffers,
                thorns=thorns,
                reflect=reflect,
                flame_barrier=flame_barrier,
                foe_hp=foe_hp,
                foe_blk=foe_blk,
                foe_can_die=foe_can_die,
                foe_explosive=foe_explosive,
                prefix_unpowered_hits=prefix_hits,
                hit_dmg_override=hit_ovr,
                player_doom=player_doom,
                self_unblockable_count=cur_bw_plays,
                self_unblockable_dmg=cur_bw_dmg,
                foe_dead_override=foe_dead_by_orb if any_orb_foe_killed else None,
                mid_turn_unpowered_hits=mid_exp_hits,
                eot_block_split=new_end_blk if (mid_exp_hits or all_foes_dead_mid) else -1,
                all_foes_dead_after_mid_turn=all_foes_dead_mid,
            )
            if seq_loss < best_loss_local:
                best_loss_local = seq_loss
            extra_wither_dmg = 0 if all_foes_dead_mid else withers_in_hand * wither_hit_dmg
            eff_reach_blk = max(0, card_direct_blk + cur_extra_non_orb_blk + net_orb_frost_blk - extra_wither_dmg - extra_add_dmg)
            if eff_reach_blk > best_blk_reach_local:
                best_blk_reach_local = eff_reach_blk

        extra_non_orb_blk = extra_cards = extra_plays = extra_sk_plays = extra_taint_plays = 0
        bw_plays = bw_dmg = 0
        extra_atk = False
        rem_e2, rem_s2 = cur_e, cur_s
        rem_c2 = inf_cap if limits["max_cards"] >= inf_cap else max(0, limits["max_cards"] - cards_used)
        rem_sk2 = inf_cap if limits["max_skills"] >= inf_cap else max(0, limits["max_skills"] - skills_used)
        rem_b2 = inf_cap if limits["max_bound"] >= inf_cap else max(0, limits["max_bound"] - bound_used)
        rem_w2 = list(rem_w)
        r_dup2, r_ec2, r_ax2, r_bu2, r_ot2, r_wc2 = rep_d, rep_ec, rep_ax, rep_bu, rep_ot, rep_wc
        used_non_orb_mask = 0

        if eval_every_prefix:
            _eval_orb_block_state(0, 0, total_plays, skill_plays, tainted_plays, 0, 0, used_atk)

        for _ in range(len(non_orb_blk_idx)):
            if rem_c2 <= 0:
                break
            pick = -1
            best_score = -(1 << 30)
            for j, nci in enumerate(non_orb_blk_idx):
                if used_non_orb_mask & (1 << j):
                    continue
                nc = cand_items[nci]
                if nc["is_skill"] and rem_sk2 <= 0:
                    continue
                if nc["is_bound"] and rem_b2 <= 0:
                    continue
                ec, es = _peek_waived_cost(nc["free_mask"], nc["cost"], nc["star"], *rem_w2)
                if ec > rem_e2 or es > rem_s2:
                    continue
                peek_rep = (
                    (1 if r_dup2 > 0 else 0) + (1 if r_ec2 > 0 else 0) + (1 if r_ax2 > 0 else 0)
                    + (1 if (nc["is_skill"] and r_bu2 > 0) else 0)
                    + (1 if (nc["is_attack"] and r_ot2 > 0) else 0)
                    + (1 if (nc["is_wah_cho"] and r_wc2 > 0) else 0)
                )
                eff_blk = nc["blk_val"] + nc["dup_bonus"] * peek_rep
                score = eff_blk * 100 // max(1, ec + es + 1)
                if enrage_active and nc["is_skill"]:
                    score -= 500
                if tainted_active and nc["is_tainted"]:
                    score -= 500
                if nc["is_blood_wall"] and nc["self_hp_loss"] > 0:
                    score -= 200
                if score > best_score:
                    best_score = score
                    pick = j
            if pick < 0:
                break
            used_non_orb_mask |= 1 << pick
            pc = cand_items[non_orb_blk_idx[pick]]
            p_cost, p_star = _try_consume_waiver(pc["free_mask"], pc["cost"], pc["star"], rem_w2)
            rem_e2 -= p_cost
            rem_s2 -= p_star
            if rem_c2 < inf_cap:
                rem_c2 -= 1
            if pc["is_skill"] and rem_sk2 < inf_cap:
                rem_sk2 -= 1
            if pc["is_bound"] and rem_b2 < inf_cap:
                rem_b2 -= 1
            ex_rep = 0
            if r_dup2 > 0:
                ex_rep += 1
                r_dup2 -= 1
            if r_ec2 > 0:
                ex_rep += 1
                r_ec2 -= 1
            if r_ax2 > 0:
                ex_rep += 1
                r_ax2 -= 1
            if pc["is_skill"] and r_bu2 > 0:
                ex_rep += 1
                r_bu2 -= 1
            if pc["is_attack"] and r_ot2 > 0:
                ex_rep += 1
                r_ot2 -= 1
            if pc["is_wah_cho"] and r_wc2 > 0:
                ex_rep += 1
                r_wc2 -= 1
            pc_plays = pc["replay_mult"] + ex_rep
            extra_non_orb_blk += pc["blk_val"] + pc["dup_bonus"] * ex_rep
            extra_cards += 1
            extra_plays += pc_plays
            if pc["is_skill"]:
                extra_sk_plays += pc_plays
            if pc["is_tainted"]:
                extra_taint_plays += pc_plays
            if pc["is_blood_wall"] and pc["self_hp_loss"] > 0:
                bw_plays += pc_plays
                bw_dmg = pc["self_hp_loss"]
            if pc["is_attack"]:
                extra_atk = True
            if eval_every_prefix:
                _eval_orb_block_state(
                    extra_non_orb_blk, extra_cards, total_plays + extra_plays,
                    skill_plays + extra_sk_plays, tainted_plays + extra_taint_plays,
                    bw_plays, bw_dmg, used_atk or extra_atk,
                )

        if not eval_every_prefix:
            _eval_orb_block_state(
                extra_non_orb_blk, extra_cards, total_plays + extra_plays,
                skill_plays + extra_sk_plays, tainted_plays + extra_taint_plays,
                bw_plays, bw_dmg, used_atk or extra_atk,
            )

    out["orb_hp_loss_min"] = best_loss_local
    out["orb_total_blk_reach"] = best_blk_reach_local

    # ---- Step D: Per-card Defect orb-control bits (HandFlag bits 4..7) ----
    card_lethal_first = [False] * n_cand
    card_overflows_dark = [False] * n_cand
    card_protects_dark = [False] * n_cand
    card_loop_upgrade = [False] * n_cand
    card_total_ch = [0] * n_cand

    if min_all_kill_depth < (1 << 29):
        for d_s, fci, _km, ka in seq_recs:
            if ka and d_s == min_all_kill_depth and fci < n_cand:
                card_lethal_first[fci] = True
    else:
        for f in range(min(n_foe, 32)):
            md = min_foe_kill_depth[f]
            if md >= (1 << 29):
                continue
            bit = 1 << f
            for d_s, fci, km, _ka in seq_recs:
                if (km & bit) and d_s == md and fci < n_cand:
                    card_lethal_first[fci] = True

    any_ov_dark = False
    has_slot0_hook = loop_amt > 0 or gold_cables
    init_slot0_not_dark = init_len == 0 or init_q[0][0] != _ORB_DARK
    top_orb_set = set(orb_cands)

    for ci, cc in enumerate(cand_items):
        ot = cc["orb_tag"]
        if not ot:
            continue
        if cc["is_skill"] and limits["max_skills"] <= 0:
            continue
        if cc["is_bound"] and limits["max_bound"] <= 0:
            continue
        if cc["uses_arrow"] and arrows <= 0:
            continue
        ec, es = _peek_waived_cost(
            cc["free_mask"], cc["cost"], cc["star"],
            limits["free_both"], limits["free_eng"], limits["free_skl"],
            limits["free_atk"], limits["free_pwr"], limits["free_eth"],
        )
        if (not cc["is_x"] and ec > energy) or (not cc["is_sx"] and es > stars):
            continue
        extra_rep = (
            (1 if replay_budget["any_dup"] > 0 else 0)
            + (1 if replay_budget["any_echo"] > 0 else 0)
            + (1 if replay_budget["any_axe"] > 0 else 0)
            + (1 if (cc["is_skill"] and replay_budget["skill_burst"] > 0) else 0)
            + (1 if (cc["is_attack"] and replay_budget["atk_onetwo"] > 0) else 0)
            + (1 if (cc["is_wah_cho"] and replay_budget["wah_cho_ki"] > 0) else 0)
        )
        eff_rep = cc["replay_mult"] + extra_rep
        ch_per = _get_card_orb_channel_count(ot, cc["upg"], cc["orb_rep_var"], n_hittable, energy, chem_x_bonus, voltaic_ch)
        tot_ch = ch_per * eff_rep
        card_total_ch[ci] = tot_ch

        ov_dark = False
        if init_cap > 0 and init_len > 0 and tot_ch > 0:
            ov_cnt = min(init_len, max(0, init_len + tot_ch - init_cap))
            for oi in range(ov_cnt):
                if init_q[oi][0] == _ORB_DARK and init_q[oi][2] > 0:
                    ov_dark = True
                    break
        if ov_dark and not card_lethal_first[ci]:
            kills_alone = False
            if ci not in top_orb_set:
                q1 = [list(slot) for slot in init_q]
                qc1, f1, cs1, acc1 = [init_cap], [focus], [cs_amt], [0, 0]
                dh1: list[int] = []
                gh1: list[int] = []
                lh1: list[int] = []
                x1 = (energy + chem_x_bonus + (1 if (cc["upg"] > 0 and ot in ("multi_cast", "tempest")) else 0)) if cc["is_x"] else 0
                _sim_orb_card_effect(
                    ot, cc["upg"], cc["lvl_vars"], eff_rep, x1, n_hittable,
                    zero_base_slots, voltaic_ch, q1, qc1, f1, infused_bonus,
                    thunder_amt, cs1, acc1, dh1, gh1, lh1,
                )
                shp = list(foe_hp)
                sblk = [max(0, b) for b in foe_blk]
                stot = [0] * n_foe
                shpd = [0] * n_foe
                sal = [foe_hittable[f] and foe_hp[f] != 0 for f in range(n_foe)]
                ssl, sbu, shs, sin_ = list(foe_slip), list(foe_buf), list(foe_hs), list(foe_intang)
                for gh in gh1:
                    for f in range(n_foe):
                        if sal[f]:
                            _apply_one_orb_sim_hit(f, gh, shp, sblk, stot, shpd, ssl, sbu, shs, sin_, sal)
                if n_hittable == 1 and sole_hittable >= 0:
                    for lh in lh1:
                        _apply_one_orb_sim_hit(sole_hittable, lh, shp, sblk, stot, shpd, ssl, sbu, shs, sin_, sal)
                for dh in dh1:
                    wf, whp = -1, 1 << 30
                    for f in range(n_foe):
                        if sal[f] and shp[f] >= 0 and shp[f] < whp:
                            whp, wf = shp[f], f
                    if wf < 0:
                        break
                    _apply_one_orb_sim_hit(wf, dh, shp, sblk, stot, shpd, ssl, sbu, shs, sin_, sal)
                for f in range(n_foe):
                    if foe_hittable[f] and foe_hp[f] > 0 and foe_should_die[f] and not foe_unmodeled_guard[f] and not foe_has_illusion[f] and shpd[f] >= foe_hp[f]:
                        kills_alone = True
                        card_lethal_first[ci] = True
                        break
            if not kills_alone:
                card_overflows_dark[ci] = True
                any_ov_dark = True

        if (
            has_slot0_hook
            and min_all_kill_depth >= (1 << 29)
            and init_slot0_not_dark
            and not card_overflows_dark[ci]
            and _is_core_deterministic_orb_card(ot, cc["upg"], cc["orb_rep_var"], init_len, init_cap)
        ):
            q1 = [list(slot) for slot in init_q]
            qc1, f1, cs1, acc1 = [init_cap], [focus], [cs_amt], [0, 0]
            dh1, gh1, lh1 = [], [], []
            x1 = (energy + chem_x_bonus + (1 if (cc["upg"] > 0 and ot in ("multi_cast", "tempest")) else 0)) if cc["is_x"] else 0
            _sim_orb_card_effect(
                ot, cc["upg"], cc["lvl_vars"], eff_rep, x1, n_hittable,
                zero_base_slots, voltaic_ch, q1, qc1, f1, infused_bonus,
                thunder_amt, cs1, acc1, dh1, gh1, lh1,
            )
            if not dh1 and q1 and q1[0][0] == _ORB_DARK and q1[0][1] > 0 and (gold_cables or (loop_amt > 0 and cs1[0] < len(q1))):
                card_loop_upgrade[ci] = True

    if any_ov_dark and min_all_kill_depth >= (1 << 29) and 0 < init_cap < 10:
        for ci, cc in enumerate(cand_items):
            ot = cc["orb_tag"]
            if ot not in ("modded", "capacitor"):
                continue
            if cc["is_skill"] and limits["max_skills"] <= 0:
                continue
            if cc["is_bound"] and limits["max_bound"] <= 0:
                continue
            ec, es = _peek_waived_cost(
                cc["free_mask"], cc["cost"], cc["star"],
                limits["free_both"], limits["free_eng"], limits["free_skl"],
                limits["free_atk"], limits["free_pwr"], limits["free_eth"],
            )
            if ec > energy or es > stars:
                continue
            extra_rep = (
                (1 if replay_budget["any_dup"] > 0 else 0)
                + (1 if replay_budget["any_echo"] > 0 else 0)
                + (1 if replay_budget["any_axe"] > 0 else 0)
                + (1 if (cc["is_skill"] and replay_budget["skill_burst"] > 0) else 0)
            )
            add_slots = max(0, cc["orb_rep_var"]) * (cc["replay_mult"] + extra_rep)
            new_cap = min(10, init_cap + add_slots)
            if new_cap <= init_cap:
                continue
            for oj in range(n_cand):
                if oj == ci or not card_overflows_dark[oj]:
                    continue
                old_ov = min(init_len, max(0, init_len + card_total_ch[oj] - init_cap))
                new_ov = min(init_len, max(0, init_len + card_total_ch[oj] - new_cap))
                old_dl = sum(1 for oi in range(old_ov) if init_q[oi][0] == _ORB_DARK and init_q[oi][2] > 0)
                new_dl = sum(1 for oi in range(new_ov) if init_q[oi][0] == _ORB_DARK and init_q[oi][2] > 0)
                if new_dl < old_dl:
                    card_protects_dark[ci] = True
                    break

    for ci, cc in enumerate(cand_items):
        ef = (
            (16 if card_lethal_first[ci] else 0)
            | (32 if card_overflows_dark[ci] else 0)
            | (64 if card_protects_dark[ci] else 0)
            | (128 if card_loop_upgrade[ci] else 0)
        )
        if ef != 0:
            out["card_extra_flags"][cc["row"]] = ef
    return out


def solve_calc6_summon(
    cand_items: list[dict[str, Any]],
    *,
    player_side: bool,
    osty_alive: bool,
    osty_hp: int,
    osty_max_hp: int,
    energy: int,
    stars: int,
    arrows: int,
    limits: dict[str, int],
    hp: int,
    block_now: int,
    base_loss_min: int,
    plating: int,
    frost_block: int,
    cloak_clasp: bool,
    cloak_blk: int,
    ripple_basin: bool,
    ripple_blk: int,
    attacks_played_turn: int,
    orichalcum: bool,
    ori_blk: int,
    fake_orichalcum: bool,
    fake_ori_blk: int,
    shadowmeld_amt: int,
    cs_frost_eff: int,
    hand_count: int,
    chem_x_bonus: int,
    wuppy_hp: int,
    intangible: bool,
    tungsten_rod: bool,
    beating_rem_cap: int,
    buffers: int,
    thorns: int,
    reflect: int,
    flame_barrier: int,
    player_doom: int,
    wither_active: bool,
    wither_left: list[int],
    next_wither_dmg: int,
    tainted_active: bool,
    vital_spark_sources: list[int],
    artifact_amt: int,
    enrage_active: bool,
    foe_enrage: list[int],
    foe_hp: list[int],
    foe_blk: list[int],
    foe_can_die: list[bool],
    foe_explosive: list[int],
    sim_hits: list[tuple[int, bool, bool, int, bool]],
    intent_metas: list[Any],
    foe_stats: list[list[Any]],
    paper_krane: bool,
    target_vuln: bool,
    cruelty_amt: int,
    player_tainted_amt: int,
    target_colossus: bool = False,
) -> dict[str, Any]:
    """Exact port of ObsEncoder.Calc6.cs:2456-2765 (SolveCalc6Summon)."""
    unpowered_inc = sum(d for d, powered, _u, _sf, _bd in sim_hits if not powered and d > 0)
    out = {
        "summon_osty_hp_reach": 0,
        "summon_hp_loss_min": base_loss_min,
        "has_summon_in_hand": False,
        "unpowered_incoming_dmg": unpowered_inc,
    }
    if not player_side or limits["max_cards"] <= 0 or not cand_items:
        return out

    items: list[tuple[dict[str, Any], int, int, int, bool, int]] = []
    # (cc, blk_gain, sum_gain, dirge_per, is_dirge, score)
    has_summon = False
    for cc in cand_items:
        if cc["is_skill"] and limits["max_skills"] <= 0:
            continue
        if cc["is_bound"] and limits["max_bound"] <= 0:
            continue
        stag = cc["summon_tag"]
        lv = cc["lvl_vars"]
        sum_base = 0
        is_dirge = False
        spur_heal = 0
        if stag in ("afterlife", "bodyguard", "cleanse", "legion_of_bone", "necro_mastery", "pull_aggro", "reanimate"):
            sum_base = max(0, int((lv.get("Summon") or {}).get("base", 0)))
        elif stag == "dirge":
            is_dirge = True
            sum_base = max(0, int((lv.get("Summon") or {}).get("base", 0)))
        elif stag == "spur":
            sum_base = max(0, int((lv.get("Summon") or {}).get("base", 0)))
            heal_v = max(0, int((lv.get("Heal") or {}).get("base", 0)))
            spur_heal = min(heal_v, max(0, osty_max_hp - osty_hp)) if osty_alive else 0

        if sum_base > 0:
            has_summon = True
        sum_gain = 0 if is_dirge else sum_base * cc["replay_mult"] + spur_heal
        blk_gain = 0 if (cc["is_x"] or cc["is_sx"] or cc["is_osty_sac"]) else cc["blk_val"]
        if sum_base <= 0 and blk_gain <= 0:
            continue
        est_sum = (energy + chem_x_bonus) * sum_base * cc["replay_mult"] if is_dirge else sum_gain
        score = blk_gain + est_sum
        dirge_per = sum_base * cc["replay_mult"] if is_dirge else 0
        row_t = (cc, blk_gain, sum_gain, dirge_per, is_dirge, score)
        if len(items) < 10:
            items.append(row_t)
        else:
            worst = min(range(len(items)), key=lambda j: items[j][5])
            if score > items[worst][5]:
                items[worst] = row_t

    out["has_summon_in_hand"] = has_summon
    if not has_summon or not items:
        return out

    n_items = len(items)
    n_foe = len(foe_hp)
    wither_hit_dmg = min(next_wither_dmg, 1) if intangible else next_wither_dmg

    enr_cache: dict[int, list[int]] = {}
    tnt_cache: dict[int, list[int]] = {}

    def _get_summon_hit_ovr(sk_p: int, tnt_p: int) -> list[int] | None:
        if not sim_hits:
            return None
        need_enr = enrage_active and sk_p > 0
        need_tnt = tainted_active and tnt_p > 0
        if not need_enr and not need_tnt:
            return None
        if need_enr and not need_tnt:
            if sk_p not in enr_cache:
                bh = []
                for h_idx, (odmg, hpow, _u, sf, _bd) in enumerate(sim_hits):
                    add = sk_p * foe_enrage[sf] if (hpow and 0 <= sf < n_foe and foe_enrage[sf] > 0) else 0
                    if add > 0:
                        fs = foe_stats[sf]
                        bh.append(recalc_foe_hit_with_delta(
                            intent_metas[h_idx] if h_idx < len(intent_metas) else None, odmg, add,
                            attacker_str=fs[0], attacker_weak=fs[1], paper_krane=paper_krane,
                            target_vuln=target_vuln, cruelty_amt=cruelty_amt, is_backstabbing=fs[2],
                            intangible=intangible, player_tainted_amt=player_tainted_amt,
                            attacker_debilitate=fs[4],
                            attacker_vuln=(fs[5] if len(fs) > 5 else False),
                            target_colossus=target_colossus,
                        ))
                    else:
                        bh.append(odmg)
                enr_cache[sk_p] = bh
            return enr_cache[sk_p]
        if need_tnt and not need_enr:
            if tnt_p not in tnt_cache:
                art_l = artifact_amt
                et = 0
                for _ in range(tnt_p):
                    for vs in vital_spark_sources:
                        if art_l > 0:
                            art_l -= 1
                        else:
                            et += vs
                bh = []
                for h_idx, (odmg, hpow, _u, sf, _bd) in enumerate(sim_hits):
                    if et > 0 and hpow and 0 <= sf < n_foe:
                        fs = foe_stats[sf]
                        bh.append(recalc_foe_hit_with_delta(
                            intent_metas[h_idx] if h_idx < len(intent_metas) else None, odmg, et,
                            attacker_str=fs[0], attacker_weak=fs[1], paper_krane=paper_krane,
                            target_vuln=target_vuln, cruelty_amt=cruelty_amt, is_backstabbing=fs[2],
                            intangible=intangible, player_tainted_amt=player_tainted_amt,
                            attacker_debilitate=fs[4],
                            attacker_vuln=(fs[5] if len(fs) > 5 else False),
                            target_colossus=target_colossus,
                        ))
                    else:
                        bh.append(odmg)
                tnt_cache[tnt_p] = bh
            return tnt_cache[tnt_p]

        art_l = artifact_amt
        et = 0
        for _ in range(tnt_p):
            for vs in vital_spark_sources:
                if art_l > 0:
                    art_l -= 1
                else:
                    et += vs
        bh = []
        for h_idx, (odmg, hpow, _u, sf, _bd) in enumerate(sim_hits):
            tot_add = et + (sk_p * foe_enrage[sf] if 0 <= sf < n_foe else 0)
            if tot_add > 0 and hpow and 0 <= sf < n_foe:
                fs = foe_stats[sf]
                bh.append(recalc_foe_hit_with_delta(
                    intent_metas[h_idx] if h_idx < len(intent_metas) else None, odmg, tot_add,
                    attacker_str=fs[0], attacker_weak=fs[1], paper_krane=paper_krane,
                    target_vuln=target_vuln, cruelty_amt=cruelty_amt, is_backstabbing=fs[2],
                    intangible=intangible, player_tainted_amt=player_tainted_amt,
                    attacker_debilitate=fs[4],
                    attacker_vuln=(fs[5] if len(fs) > 5 else False),
                    target_colossus=target_colossus,
                ))
            else:
                bh.append(odmg)
        return bh

    for m in range(1, 1 << n_items):
        cur_e = cur_s = cur_a = c_used = sk_used = b_used = x_cnt = 0
        tot_plays = sk_plays = taint_plays = bw_plays = bw_dmg = 0
        used_atk = False
        sum_blk = sum_osty = dirge_per = 0
        rem_w = [
            limits["free_both"], limits["free_eng"], limits["free_skl"],
            limits["free_atk"], limits["free_pwr"], limits["free_eth"],
        ]
        ok = True
        for k in range(n_items):
            if not (m & (1 << k)):
                continue
            cc, blk_g, sum_g, d_per, is_dirge, _ = items[k]
            c_used += 1
            if cc["is_skill"]:
                sk_used += 1
            if cc["is_bound"]:
                b_used += 1
            if cc["uses_arrow"]:
                cur_a += 1
            if cc["is_attack"]:
                used_atk = True
            tot_plays += cc["replay_mult"]
            if cc["is_skill"]:
                sk_plays += cc["replay_mult"]
            if cc["is_tainted"]:
                taint_plays += cc["replay_mult"]
            if cc["is_blood_wall"] and cc["self_hp_loss"] > 0:
                bw_plays += cc["replay_mult"]
                bw_dmg = cc["self_hp_loss"]
            if is_dirge:
                x_cnt += 1
                dirge_per = d_per
                cur_s += cc["star"]
            else:
                c_c, c_s = _try_consume_waiver(cc["free_mask"], cc["cost"], cc["star"], rem_w)
                cur_e += c_c
                cur_s += c_s
            sum_blk += blk_g
            sum_osty += sum_g
            if (
                c_used > limits["max_cards"] or sk_used > limits["max_skills"] or b_used > limits["max_bound"]
                or cur_a > arrows or x_cnt > 1 or cur_e > energy or cur_s > stars
            ):
                ok = False
                break
        if not ok:
            continue
        if x_cnt == 1:
            rem_e = (energy - cur_e) + chem_x_bonus
            sum_osty += max(0, rem_e) * dirge_per
        if sum_osty > out["summon_osty_hp_reach"]:
            out["summon_osty_hp_reach"] = sum_osty

        tot_new_withers = 0
        if wither_active and tot_plays > 0:
            for cl in wither_left:
                if tot_plays >= cl:
                    tot_new_withers += 1 + (tot_plays - cl) // 6
        hand_after = max(0, hand_count - c_used)
        free_hand_slots = max(0, 10 - hand_after)
        withers_in_hand = min(tot_new_withers, free_hand_slots)
        wither_hits = [wither_hit_dmg] * min(withers_in_hand, 16)
        hand_at_end = hand_after + withers_in_hand

        raw_end = (
            plating + frost_block
            + (hand_at_end * cloak_blk if cloak_clasp else 0)
            + (ripple_blk if (ripple_basin and attacks_played_turn == 0 and not used_atk) else 0)
        )
        if block_now + sum_blk == 0:
            raw_end += (ori_blk if orichalcum else 0) + (fake_ori_blk if fake_orichalcum else 0)
        end_blk = _apply_shadowmeld(raw_end, shadowmeld_amt) + cs_frost_eff

        hit_ovr = _get_summon_hit_ovr(sk_plays, taint_plays)
        loss = sim_loss(
            sim_hits,
            block_now + sum_blk + end_blk,
            hp,
            wuppy_hp=wuppy_hp,
            osty_hp=osty_hp + sum_osty,
            intangible=intangible,
            tungsten_rod=tungsten_rod,
            beating_rem_cap=beating_rem_cap,
            buffers=buffers,
            thorns=thorns,
            reflect=reflect,
            flame_barrier=flame_barrier,
            foe_hp=foe_hp,
            foe_blk=foe_blk,
            foe_can_die=foe_can_die,
            foe_explosive=foe_explosive,
            prefix_unpowered_hits=wither_hits,
            hit_dmg_override=hit_ovr,
            player_doom=player_doom,
            self_unblockable_count=bw_plays,
            self_unblockable_dmg=bw_dmg,
        )
        if loss < out["summon_hp_loss_min"]:
            out["summon_hp_loss_min"] = loss
    return out


