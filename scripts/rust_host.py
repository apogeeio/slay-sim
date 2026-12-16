"""SpireHost stdio protocol backed by the single-player slay_sim engine."""
import argparse
import json
import re
import secrets
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from decimal import Decimal, ROUND_DOWN

import numpy as np

import rust_host_calc as rhc
import slay_sim
from spire import schema as S
from spire.calc_ref import CalcRules
from spire.host import real_host_spec
from spire.proto import (QuitCmd, ResetCmd, card_content_key, decode_command,
                         frame_message, read_message, write_message)
from spire.synth import (DEFAULT_ROWS, FrameBuilder, _to_i32_signed,
                         error_frame, fnv1a32)
from spire.vocab import Vocab, canonical_hash

T, V, G = S.Table, S.Verb, S.G

PHASES = dict(
    MapChoice=S.Kind.MAP,
    Combat=S.Kind.COMBAT,
    CardReward=S.Kind.CARD_REWARD,
    Rewards=S.Kind.REWARD,
    Event=S.Kind.EVENT,
    BossRelic=S.Kind.EVENT,
    Treasure=S.Kind.TREASURE,
    Shop=S.Kind.SHOP,
    RestSite=S.Kind.REST,
)

SIMPLE = dict(
    EndTurn=V.END_TURN,
    LeaveShop=V.PROCEED,
    CollectTreasure=V.OPEN_CHEST,
)

POTION = dict(
    DrinkPotion=V.USE_POTION,
    UsePotionOutOfCombat=V.USE_POTION,
    DiscardPotion=V.DISCARD_POTION,
)

COMBAT_CHOICE_MAP = {
    "DiscardFromHand": (S.CardSelectSub.HAND_DISCARD, "card_selection/TO_DISCARD", "Hand"),
    "DiscardFromHandAndDraw": (S.CardSelectSub.HAND_DISCARD, "card_selection/TO_DISCARD", "Hand"),
    "ExhaustFromHand": (S.CardSelectSub.HAND, "card_selection/TO_EXHAUST", "Hand"),
    "UpgradeInHand": (S.CardSelectSub.HAND_UPGRADE, "gameplay_ui/CHOOSE_CARD_UPGRADE_HEADER", "Hand"),
    "MakeHandCardFree": (S.CardSelectSub.HAND, "", "Hand"),
    "CloneHandCard": (S.CardSelectSub.HAND, "", "Hand"),
    "RetainHandCard": (S.CardSelectSub.HAND, "", "Hand"),
    "CopyHandCard": (S.CardSelectSub.HAND, "", "Hand"),
    "AutoPlaySkillFromHand": (S.CardSelectSub.HAND, "", "Hand"),
    "AutoPlayFromHand": (S.CardSelectSub.HAND, "", "Hand"),
    "PlaySelectedCard": (S.CardSelectSub.HAND, "", "Hand"),
    "TransformInHand": (S.CardSelectSub.HAND, "card_selection/TO_TRANSFORM", "Hand"),
    "TransformInHandToMinionStrike": (S.CardSelectSub.HAND, "card_selection/TO_TRANSFORM", "Hand"),
    "TransformInHandToMinionSacrifice": (S.CardSelectSub.HAND, "card_selection/TO_TRANSFORM", "Hand"),
    "AddGeneratedToHand": (S.CardSelectSub.CHOOSE_A_CARD, "gameplay_ui/CHOOSE_CARD_HEADER", None),
    "AddGeneratedRetainedToHand": (S.CardSelectSub.CHOOSE_A_CARD, "gameplay_ui/CHOOSE_CARD_HEADER", None),
    "AddGeneratedFreeToHand": (S.CardSelectSub.CHOOSE_A_CARD, "gameplay_ui/CHOOSE_CARD_HEADER", None),
    "MonsterCurseSelect": (S.CardSelectSub.CHOOSE_A_CARD, "gameplay_ui/CHOOSE_CARD_HEADER", None),
    "PutBack": (S.CardSelectSub.COMBAT_PILE, "", None),
    "ExhaustPile": (S.CardSelectSub.COMBAT_PILE, "card_selection/TO_EXHAUST", None),
    "AddFromDrawByType": (S.CardSelectSub.COMBAT_PILE, "", "Draw"),
    "AddFromDiscardFree": (S.CardSelectSub.COMBAT_PILE, "", "Discard"),
    "PaelsToothStash": (S.CardSelectSub.COMBAT_PILE, "", None),
    "CardSelect": (S.CardSelectSub.COMBAT_PILE, "", None),
}

OOC_DECK_SELECT_MAP = {
    "RemoveDeckCard": (S.CardSelectSub.DECK_REMOVAL, "card_selection/TO_REMOVE"),
    "UpgradeDeckCard": (S.CardSelectSub.DECK_UPGRADE, "card_selection/TO_UPGRADE"),
    "SmithCard": (S.CardSelectSub.DECK_UPGRADE, "card_selection/TO_UPGRADE"),
    "TransformDeckCard": (S.CardSelectSub.DECK_TRANSFORM, "card_selection/TO_TRANSFORM"),
    "EnchantDeckCard": (S.CardSelectSub.DECK_ENCHANT, "card_selection/TO_ENCHANT"),
}

_ENCOUNTER_SLOTS = {
    "axebots_normal": ("front",),
    "bowlbugs_normal": ("first", "middle", "last"),
    "bowlbugs_weak": ("odd", "even"),
    "decimillipede_elite": ("segment1", "segment2", "segment3"),
    "dense_vegetation": ("wriggler1", "wriggler2", "wriggler3", "wriggler4"),
    "dense_vegetation_event_encounter": ("wriggler1", "wriggler2", "wriggler3", "wriggler4"),
    "exoskeletons_normal": ("first", "second", "third", "fourth"),
    "exoskeletons_weak": ("first", "second", "third"),
    "fabricator_normal": ("bot1", "bot2", "fabricator", "bot3", "bot4"),
    "fake_merchant": ("merchant",),
    "fake_merchant_event_encounter": ("merchant",),
    "fogmog_normal": ("illusion", "fogmog"),
    "gremlin_merc_normal": ("merc", "sneaky", "fat"),
    "kaiser_crab_boss": ("crusher", "rocket"),
    "knights_elite": ("first", "second", "third"),
    "living_fog_normal": ("bomb1", "bomb2", "bomb3", "bomb4", "bomb5", "livingFog"),
    "mytes_normal": ("first", "second"),
    "nibbits_normal": ("front", "back"),
    "ovicopter_normal": ("egg1", "egg2", "egg3", "egg4", "egg5", "ovicopter"),
    "phantasmal_gardeners_elite": ("first", "second", "third", "fourth"),
    "phrog_parasite_elite": ("phrog", "wriggler1", "wriggler2", "wriggler3", "wriggler4"),
    "queen_boss": ("amalgam", "queen"),
    "slumbering_beetle_normal": ("first", "second", "third"),
    "the_kin_boss": ("slot1", "slot2", "leaderSlot"),
    "the_obscura_normal": ("illusion", "obscura"),
    "two_tailed_rats_normal": ("first", "second", "third", "fourth", "fifth"),
}


def _normalize_encounter_key(name):
    return re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", str(name or "")).lower()

_REWARD_KEY_MAP = {
    "gold": "Gold",
    "potion": "Potion",
    "relic": "Relic",
    "chest_relic": "Relic",
    "special_card": "SpecialCard",
    "card": "Card",
    "card_removal": "RemoveCard",
}

_ATTACK_INTENTS = frozenset({"ATTACK", "MULTI_ATTACK", "DEATH_BLOW"})

_MONSTER_STATE_ALIASES = {
    "BYGONE_EFFIGY": {"INITIAL_SLEEP": "SLEEP_MOVE", "SLEEP": "SLEEP_MOVE_2"},
    "CUBEX_CONSTRUCT": {
        "REPEATER": "REPEATER_BLAST_MOVE",
        "REPEATER_2": "REPEATER_BLAST_MOVE_2",
        "EXPEL_BLAST": "EXPEL_MOVE",
    },
    "INFESTED_PRISM": {"RADIATE": "JAB_MOVE_2"},
    "LEAF_SLIME_S": {"BUTT": "TACKLE_MOVE"},
    "MAGI_KNIGHT": {"FIRST_POWER_SHIELD": "POWER_SHIELD_MOVE", "BOMB": "MAGIC_BOMB"},
    "QUEEN": {"YOURE_MINE_MOVE": "YOU_ARE_MINE_MOVE"},
    "ROCKET": {
        "TARGETING_RETICLE_MOVE": "CALCULATING_MOVE",
        "PRECISION_BEAM_MOVE": "PRECISE_SMASH_MOVE",
        "LASER_MOVE": "ROCKET_CLAW_MOVE",
    },
    "SHRINKER_BEETLE": {"SHRINK": "SHRINKER_MOVE"},
    "SLITHERING_STRANGLER": {"TWACK": "THWACK"},
    "SPINY_TOAD": {
        "SPINES": "PROTRUDING_SPIKES_MOVE",
        "EXPLOSION": "SPIKE_EXPLOSION_MOVE",
        "LASH": "TONGUE_LASH_MOVE",
    },
    "THE_INSATIABLE": {"THRASH_1": "THRASH_MOVE", "THRASH_2": "THRASH_MOVE_2"},
    "TORCH_HEAD_AMALGAM": {"TACKLE_1": "STRONG_TACKLE_MOVE"},
    "TUNNELER": {"BELOW_MOVE_1": "FROM_BELOW_MOVE"},
    "TURRET_OPERATOR": {"UNLOAD_MOVE_1": "UNLOAD_MOVE"},
    "TWIG_SLIME_M": {"CLUMP_SHOT": "POKEY_POUNCE_MOVE"},
    "TWIG_SLIME_S": {"BUTT": "TACKLE_MOVE"},
}

_RELIC_HOVER_TIPS = {
    "DUSTY_TOME": (),
    "NEOWS_TORMENT": (("card", "NEOWS_FURY", False),),
    "TANXS_WHISTLE": (("card", "WHISTLE", False),),
    "RADIANT_PEARL": (("card", "LUMINESCE", False),),
    "CURSED_PEARL": (("card", "GREED", False),),
    "DOWSING_ROD": (("card", "DOWSING", False), ("card", "ABUNDANCE", False)),
    "HEFTY_TABLET": (("card", "INJURY", False),),
    "NEOWS_SACRIFICE": (("card", "GUILTY", False), ("potion", "AMBERGRIS", False)),
    "STORYBOOK": (("card", "BRIGHTEST_FLAME", False),),
    "PRESERVED_FOG": (("card", "FOLLY", False),),
    "CALLING_BELL": (("card", "CURSE_OF_THE_BELL", False),),
    "BLESSED_ANTLER": (("card", "DAZED", False),),
    "CLAWS": (("card", "MAUL", False),),
    "SERE_TALON": (("card", "WISH", False),),
    "BIIIG_HUG": (("card", "SOOT", False),),
    "JEWELRY_BOX": (("card", "APOTHEOSIS", False),),
    "BLOOD_SOAKED_ROSE": (("card", "ENTHRALLED", False),),
    "PAELS_HORN": (("card", "RELAX", False),),
    "DISTINGUISHED_CAPE": (("card", "APPARITION", False),),
    "PETRIFIED_TOAD": (("potion", "POTION_SHAPED_ROCK", False),),
    "FENCING_MANUAL": (("card", "SOVEREIGN_BLADE", False),),
}

_OROBAS_STARTER_PAIRS = (
    ("BURNING_BLOOD", "BLACK_BLOOD"),
    ("RING_OF_THE_SNAKE", "RING_OF_THE_DRAKE"),
    ("CRACKED_CORE", "INFUSED_CORE"),
    ("BOUND_PHYLACTERY", "PHYLACTERY_UNBOUND"),
    ("DIVINE_RIGHT", "DIVINE_DESTINY"),
    ("SONG_BOW", "STORYTELLER"),
)

_ARCHAIC_TOOTH_PAIRS = (
    ("BASH", "BREAK"),
    ("NEUTRALIZE", "SUPPRESS"),
    ("DUALCAST", "QUADCAST"),
    ("FALLING_STAR", "METEOR_SHOWER"),
    ("UNLEASH", "PROTECTOR"),
    ("FOOLISH_SHOT", "DIVINE_SHOT"),
)

# Hover-tip entities for UNLOCKED non-relic event options: (cards, models) matching ObsEncoder.Options.cs:330-338
_EVENT_OPTION_HOVER_TIPS = {
    ("UNREST_SITE", "REST"): (("card", "POOR_SLEEP"),),
    ("BYRDONIS_NEST", "TAKE"): (("card", "BYRDONIS_EGG"),),
    ("GRAVE_OF_THE_FORGOTTEN", "CONFRONT"): (("card", "DECAY"),),
    ("GRAVE_OF_THE_FORGOTTEN", "ACCEPT"): (("relic", "FORGOTTEN_SOUL"),),
    ("ROOM_FULL_OF_CHEESE", "SEARCH"): (("relic", "CHOSEN_CHEESE"),),
    ("WUPPY_IN_TROUBLE", "HELP_IMMEDIATELY"): (("card", "INJURY"),),
    ("PUNCH_OFF", "NAB"): (("card", "INJURY"),),
    ("FIELD_OF_MAN_SIZED_HOLES", "RESIST"): (("card", "NORMALITY"),),
    ("ROUND_TEA_PARTY", "ENJOY_TEA"): (("relic", "ROYAL_POISON"),),
    ("WATERFALL_OF_OBVIOUS_SECRETS", "BE_NICE"): (("card", "DINGY_DAGGER"),),
    ("WATERFALL_OF_OBVIOUS_SECRETS", "BEAT_UP"): (("card", "GUILTY"),),
    ("SUNKEN_TREASURY", "SECOND_CHEST"): (("card", "GREED"),),
    ("TRIAL", "MERCHANT.options.GUILTY"): (("card", "REGRET"),),
    ("TRIAL", "MERCHANT.options.INNOCENT"): (("card", "SHAME"),),
    ("TRIAL", "NOBLE.options.INNOCENT"): (("card", "REGRET"),),
    ("TRIAL", "NONDESCRIPT.options.GUILTY"): (("card", "DOUBT"),),
    ("TRIAL", "NONDESCRIPT.options.INNOCENT"): (("card", "DOUBT"),),
    ("WELLSPRING", "BATHE"): (("card", "GUILTY"),),
    ("SPIRIT_GRAFTER", "LET_IT_IN"): (("card", "METAMORPHOSIS"),),
    ("CRYSTAL_SPHERE", "PAYMENT_PLAN"): (("card", "DEBT"),),
    ("POTION_COURIER", "GRAB_POTIONS"): (("potion", "FOUL_POTION"),),
    ("THE_LEGENDS_WERE_TRUE", "NAB_THE_MAP"): (("card", "SPOILS_MAP"),),
    ("LOST_WISP", "CLAIM"): (("card", "DECAY"), ("relic", "LOST_WISP")),
    ("REFLECTIONS", "SHATTER"): (("card", "BAD_LUCK"),),
    ("THIS_OR_THAT", "ORNATE"): (("card", "CLUMSY"),),
    ("ZEN_WEAVER", "BREATHING_TECHNIQUES"): (("card", "ENLIGHTENMENT"),),
    ("BUGSLAYER", "EXTERMINATION"): (("card", "EXTERMINATE"),),
    ("BUGSLAYER", "SQUASH"): (("card", "SQUASH"),),
    ("DROWNING_BEACON", "BOTTLE"): (("potion", "GLOWWATER_POTION"),),
    ("DROWNING_BEACON", "CLIMB"): (("relic", "FRESNEL_LENS"),),
    ("SUNKEN_STATUE", "GRAB_SWORD"): (("relic", "SWORD_OF_STONE"),),
    ("AMALGAMATOR", "COMBINE_STRIKES"): (("card", "ULTIMATE_STRIKE"),),
    ("AMALGAMATOR", "COMBINE_DEFENDS"): (("card", "ULTIMATE_DEFEND"),),
    ("ENDLESS_CONVEYOR", "SEAPUNK_SALAD"): (("card", "FEEDING_FRENZY"),),
    ("TEA_MASTER", "TEA_OF_DISCOURTESY"): (("card", "DAZED"),),
    ("COLOSSAL_FLOWER", "POLLINOUS_CORE"): (("relic", "POLLINOUS_CORE"),),
    ("SHRINE_OF_THE_WARLORD", "TAKE_WEAPON"): (("card", "MIGHTY_WEAPON"), ("card", "DAZED")),
    ("SHRINE_OF_THE_WARLORD", "TAKE_SHIELD"): (("card", "MIGHTY_SHIELD"), ("card", "DAZED")),
    ("SHRINE_OF_THE_WARLORD", "TAKE_WINGS"): (("card", "CLUMSY"), ("relic", "MIGHTY_WINGS")),
    ("WAR_HISTORIAN_REPY", "UNLOCK_CAGE"): (("card", "LANTERN_KEY"), ("relic", "HISTORY_COURSE")),
    ("WAR_HISTORIAN_REPY", "UNLOCK_CHEST"): (("card", "LANTERN_KEY"),),
    ("WOOD_CARVINGS", "BIRD"): (("card", "PECK"),),
    ("WOOD_CARVINGS", "TORUS"): (("card", "TORIC_TOUGHNESS"),),
    ("LUMINOUS_CHOIR", "REACH_INTO_THE_FLESH"): (("card", "SPORE_MIND"),),
}

_VAR_COLS = [
    S.VarCol.TARGET_ROW,
    S.VarCol.VAR_ID,
    S.VarCol.SHOWN,
    S.VarCol.BASE,
    S.VarCol.ENCHANTED,
    S.VarCol.FLAGS,
]


_GOLD_HOOK_RELICS = frozenset({"BOWLERHAT", "DRAGONFRUIT", "ECTOPLASM"})
_POTION_LOCK_EVENTS = frozenset({"THEFUTUREOFPOTIONS", "STONEOFALLTIME", "RANWIDTHEELDER"})
_ENEMY_INNATE_POWERS = frozenset({
    "SLOW", "SHRIEK", "PLOW", "CURIOSITY", "TIMEWARP", "BEATOFDEATH",
    "FADING", "SHIFTING", "STASIS", "PAINFULSTABS", "SLEEPING", "UNAWAKENED",
    "MINION", "NEMESIS", "BACKATTACKLEFT", "BACKATTACKRIGHT",
    "HARDTOKILL", "CURLUP", "ADAPTABLE", "REATTACH", "STEAMERUPTION",
    "HARDENEDSHELL", "SLIPPERY", "SKITTISH", "ILLUSION", "PLATING",
    "EXPLOSIVE", "CRABRAGE", "ENRAGE", "THORNS", "ARTIFACT", "SPORECLOUD",
    "ANGRY", "MALLEABLE", "MODESHIFT", "REGENERATE", "REBOUND", "FLIGHT",
    "INTANGIBLE", "BUFFER", "SPLIT", "LIFELINK", "THIEVERY", "RITUAL", "GROW",
    "WITHERINGPRESENCE", "SANDPIT", "IMBALANCED",
})


def _has_ooc_deck_select(state):
    ds = state.get("deck_select") or {}
    return bool(
        ds.get("pending_removals")
        or ds.get("pending_upgrades")
        or ds.get("pending_transforms")
        or ds.get("pending_enchant")
        or ds.get("pending_grant")
        or ds.get("claws_open")
    )


def seed_text(number):
    alphabet = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    number = secrets.randbelow(34**12) if number is None else number
    if not 0 <= number < 34**12:
        raise ValueError("seed outside base-34 domain")
    digits = []
    for _ in range(12):
        number, remainder = divmod(number, 34)
        digits.append(alphabet[remainder])
    return "".join(reversed(digits))


def normalized(name):
    return "".join(c for c in name.upper() if c.isalnum())


class Assets:
    """Loaded vocab, catalog metadata, and calc reference rules."""

    def __init__(self, vocab, catalog):
        self.vocab = Vocab.load(vocab)
        raw = json.loads(Path(catalog).read_bytes())
        self.hash = canonical_hash(raw)
        cats = raw["categories"]
        self.cards = cats["card"]
        self.powers = cats["power"]
        self.relics = cats["relic"]
        self.potions = cats["potion"]
        self.events = cats["event"]
        self.enchantments = cats.get("enchantment", {})
        self.calc_rules = CalcRules(vocab, catalog)
        # UNK (id 1) has no known targeting rule or turn-end in-hand effect.
        self.calc_rules.cards.setdefault(
            1, [dict(target_type="None", has_turn_end_in_hand_effect=False)]
        )
        self.exact = {
            k: {s: i for i, s in enumerate(c.entries)}
            for k, c in self.vocab.categories.items()
        }
        self.index = {
            k: {normalized(s): i for i, s in enumerate(c.entries)}
            for k, c in self.vocab.categories.items()
        }

        def opt_id(cat, name):
            return self.id(cat, name) if self.has(cat, name) else -1

        def relic_blk(rid, default):
            if rid <= 0:
                return 0
            return int((self.relics.get(str(rid)) or {}).get("vars", {}).get("Block", {}).get("base", default))

        self.c_intent_unknown = frozenset({
            self.id("enum:IntentType", "Hidden"),
            self.id("enum:IntentType", "Unknown"),
        })
        self.c_side_player = self.id("enum:CombatSide", "Player")
        self.c_pw_plating = self.id("power", "PLATING_POWER")
        self.c_pw_constrict = self.id("power", "CONSTRICT_POWER")
        self.c_pw_shadowmeld = opt_id("power", "SHADOWMELD_POWER")
        self.c_reduced_powers = frozenset({
            self.id("power", "BUFFER_POWER"),
            self.id("power", "INTANGIBLE_POWER"),
        })
        self.c_guarded_powers = frozenset(
            pid for pid in (
                opt_id("power", n)
                for n in (
                    "HARDENED_SHELL_POWER",
                    "SLIPPERY_POWER",
                    "BUFFER_POWER",
                    "INTANGIBLE_POWER",
                    "HARD_TO_KILL_POWER",
                    "CURL_UP_POWER",
                    "ADAPTABLE_POWER",
                    "ILLUSION_POWER",
                )
            )
            if pid > 0
        )
        self.c_pw_hardened_shell = opt_id("power", "HARDENED_SHELL_POWER")
        self.c_pw_steam_eruption = opt_id("power", "STEAM_ERUPTION_POWER")
        self.c_pw_withering_presence = opt_id("power", "WITHERING_PRESENCE_POWER")
        self.c_pw_stretch = opt_id("power", "STRETCH_POWER")
        self.c_pw_intangible = opt_id("power", "INTANGIBLE_POWER")
        self.c_pw_vulnerable = opt_id("power", "VULNERABLE_POWER")
        self.c_pw_debilitate = opt_id("power", "DEBILITATE_POWER")
        self.c_pw_colossus = opt_id("power", "COLOSSUS_POWER")
        self.c_pw_artifact = opt_id("power", "ARTIFACT_POWER")
        self.c_pw_slow = opt_id("power", "SLOW_POWER")
        self.c_pw_slippery = opt_id("power", "SLIPPERY_POWER")
        self.c_pw_skittish = opt_id("power", "SKITTISH_POWER")
        self.c_pw_adaptable = opt_id("power", "ADAPTABLE_POWER")
        self.c_pw_reattach = opt_id("power", "REATTACH_POWER")
        self.c_pw_illusion = opt_id("power", "ILLUSION_POWER")
        self.c_pw_hard_to_kill = opt_id("power", "HARD_TO_KILL_POWER")
        self.c_pw_curl_up = opt_id("power", "CURL_UP_POWER")
        self.c_pw_buffer = opt_id("power", "BUFFER_POWER")
        self.c_pw_explosive = opt_id("power", "EXPLOSIVE_POWER")
        self.c_pw_painful_stabs = opt_id("power", "PAINFUL_STABS_POWER")
        self.c_pw_nemesis = opt_id("power", "NEMESIS_POWER")
        self.c_pw_plow = opt_id("power", "PLOW_POWER")
        self.c_pw_shriek = opt_id("power", "SHRIEK_POWER")
        self.c_pw_back_left = opt_id("power", "BACK_ATTACK_LEFT_POWER")
        self.c_pw_back_right = opt_id("power", "BACK_ATTACK_RIGHT_POWER")
        self.c_pw_crab_rage = opt_id("power", "CRAB_RAGE_POWER")
        self.c_pw_doom = opt_id("power", "DOOM_POWER")
        self.c_pw_magic_bomb = opt_id("power", "MAGIC_BOMB_POWER")
        self.c_pw_sandpit = opt_id("power", "SANDPIT_POWER")
        self.c_pw_chains_of_binding = opt_id("power", "CHAINS_OF_BINDING_POWER")
        self.c_pw_no_draw = opt_id("power", "NO_DRAW_POWER")
        self.c_pw_the_bomb = opt_id("power", "THE_BOMB_POWER")
        self.c_pw_rolling_boulder = opt_id("power", "ROLLING_BOULDER_POWER")
        self.c_pw_god_byrd = opt_id("power", "GOD_BYRD_POWER")
        self.c_pw_impaled = opt_id("power", "IMPALED_POWER")
        self.c_pw_extra_turn = opt_id("power", "EXTRA_TURN_POWER")
        self.c_pw_unmovable = opt_id("power", "UNMOVABLE_POWER")
        self.c_pw_lethality = opt_id("power", "LETHALITY_POWER")
        self.c_pw_vigor = opt_id("power", "VIGOR_POWER")
        self.c_pw_poison = opt_id("power", "POISON_POWER")
        self.c_pw_accelerant = opt_id("power", "ACCELERANT_POWER")
        self.c_pw_shrink = opt_id("power", "SHRINK_POWER")
        self.c_pw_fan_of_knives = opt_id("power", "FAN_OF_KNIVES_POWER")
        self.c_pw_thorns = opt_id("power", "THORNS_POWER")
        self.c_pw_reflect = opt_id("power", "REFLECT_POWER")
        self.c_pw_flame_barrier = opt_id("power", "FLAME_BARRIER_POWER")
        self.c_pw_disintegration = opt_id("power", "DISINTEGRATION_POWER")
        self.c_pw_insatiable_dominion = opt_id("power", "INSATIABLE_DOMINION_POWER")
        self.c_pw_consuming_shadow = opt_id("power", "CONSUMING_SHADOW_POWER")
        self.c_pw_thunder = opt_id("power", "THUNDER_POWER")
        self.c_pw_vital_spark = opt_id("power", "VITAL_SPARK_POWER")
        self.c_pw_enrage = opt_id("power", "ENRAGE_POWER")
        self.c_pw_weak = opt_id("power", "WEAK_POWER")
        self.c_pw_strength = opt_id("power", "STRENGTH_POWER")
        self.c_pw_duplication = opt_id("power", "DUPLICATION_POWER")
        self.c_pw_echo_form = opt_id("power", "ECHO_FORM_POWER")
        self.c_pw_burst = opt_id("power", "BURST_POWER")
        self.c_pw_one_two_punch = opt_id("power", "ONE_TWO_PUNCH_POWER")
        self.c_pw_ki_verse = opt_id("power", "KI_VERSE_POWER")
        self.c_pw_gigantification = opt_id("power", "GIGANTIFICATION_POWER")
        self.c_pw_aim = opt_id("power", "AIM_POWER")
        self.c_pw_quietus = opt_id("power", "QUIETUS_POWER")
        self.c_pw_phantom_blades = opt_id("power", "PHANTOM_BLADES_POWER")
        self.c_pw_oblivion = opt_id("power", "OBLIVION_POWER")
        self.c_pw_surrounded = opt_id("power", "SURROUNDED_POWER")
        self.c_pw_minion = opt_id("power", "MINION_POWER")
        self.c_pw_demise = opt_id("power", "DEMISE_POWER")
        self.c_pw_hailstorm = opt_id("power", "HAILSTORM_POWER")
        self.c_pw_sloth = opt_id("power", "SLOTH_POWER")
        self.c_pw_ringing = opt_id("power", "RINGING_POWER")
        self.c_pw_encore = opt_id("power", "ENCORE_POWER")
        self.c_pw_smoggy = opt_id("power", "SMOGGY_POWER")
        self.c_pw_free_card = opt_id("power", "FREE_CARD_POWER")
        self.c_pw_free_attack = opt_id("power", "FREE_ATTACK_POWER")
        self.c_pw_free_skill = opt_id("power", "FREE_SKILL_POWER")
        self.c_pw_free_power = opt_id("power", "FREE_POWER_POWER")
        self.c_pw_veilpiercer = opt_id("power", "VEILPIERCER_POWER")
        self.c_pw_corruption = opt_id("power", "CORRUPTION_POWER")
        self.c_pw_tender = opt_id("power", "TENDER_POWER")
        self.c_pw_void_form = opt_id("power", "VOID_FORM_POWER")
        self.c_pw_die_for_you = opt_id("power", "DIE_FOR_YOU_POWER")
        self.c_pw_cruelty = opt_id("power", "CRUELTY_POWER")
        self.c_pw_loop = opt_id("power", "LOOP_POWER")
        self.c_pw_stock = opt_id("power", "STOCK_POWER")
        self.c_pw_parry = opt_id("power", "PARRY_POWER")
        self.c_aff_tainted = opt_id("affliction", "TAINTED")
        self.c_aff_bound = opt_id("affliction", "BOUND")
        self.c_ench_adroit = opt_id("enchantment", "ADROIT")
        self.c_intent_death_blow = opt_id("enum:IntentType", "DeathBlow")
        self.c_rel_chemical_x = opt_id("relic", "CHEMICAL_X")
        self.c_rel_vambrace = opt_id("relic", "VAMBRACE")
        self.c_rel_paels_legion = opt_id("relic", "PAELS_LEGION")
        self.c_rel_gold_plated_cables = opt_id("relic", "GOLD_PLATED_CABLES")
        self.c_rel_infused_core = opt_id("relic", "INFUSED_CORE")
        self.c_infused_core_extra = (
            int((self.relics.get(str(self.c_rel_infused_core)) or {}).get("vars", {}).get("ExtraDamage", {}).get("base", 1))
            if self.c_rel_infused_core > 0 else 1
        )
        self.c_rel_status_active = self.id("enum:RelicStatus", "Active")
        self.c_rel_stone_calendar = opt_id("relic", "STONE_CALENDAR")
        self.c_rel_screaming_flagon = opt_id("relic", "SCREAMING_FLAGON")
        self.c_rel_obsidian_vice = opt_id("relic", "OBSIDIAN_VICE")
        self.c_rel_parrying_shield = opt_id("relic", "PARRYING_SHIELD")
        self.c_rel_mercury_hourglass = opt_id("relic", "MERCURY_HOURGLASS")
        self.c_rel_mr_struggles = opt_id("relic", "MR_STRUGGLES")
        self.c_rel_reptile_trinket = opt_id("relic", "REPTILE_TRINKET")
        self.c_rel_belt_buckle = opt_id("relic", "BELT_BUCKLE")
        self.c_rel_sozu = opt_id("relic", "SOZU")
        self.c_rel_orichalcum = self.id("relic", "ORICHALCUM")
        self.c_rel_ori_blk = relic_blk(self.c_rel_orichalcum, 6)
        self.c_rel_fake_orichalcum = opt_id("relic", "FAKE_ORICHALCUM")
        self.c_rel_fake_ori_blk = relic_blk(self.c_rel_fake_orichalcum, 3)
        self.c_rel_cloak_clasp = opt_id("relic", "CLOAK_CLASP")
        self.c_rel_cloak_blk = relic_blk(self.c_rel_cloak_clasp, 1)
        self.c_rel_ripple_basin = opt_id("relic", "RIPPLE_BASIN")
        self.c_rel_ripple_blk = relic_blk(self.c_rel_ripple_basin, 4)
        self.c_rel_tungsten_rod = opt_id("relic", "TUNGSTEN_ROD")
        self.c_rel_beating_remnant = opt_id("relic", "BEATING_REMNANT")
        self.c_rel_beating_rem_cap = int((self.relics.get(str(self.c_rel_beating_remnant)) or {}).get("vars", {}).get("MaxHpLoss", {}).get("base", 20)) if self.c_rel_beating_remnant > 0 else 20
        self.c_rel_throwing_axe = opt_id("relic", "THROWING_AXE")
        self.c_rel_velvet_choker = opt_id("relic", "VELVET_CHOKER")
        self.c_rel_brilliant_scarf = opt_id("relic", "BRILLIANT_SCRF") if self.has("relic", "BRILLIANT_SCRF") else opt_id("relic", "BRILLIANT_SCARF")
        self.c_rel_paper_krane = opt_id("relic", "PAPER_KRANE")
        self.c_rel_paper_phrog = opt_id("relic", "PAPER_PHROG")
        self.c_rel_thumbscrew = opt_id("relic", "THUMBSCREW")
        self.c_reduced_relics = frozenset({
            self.id("relic", "TUNGSTEN_ROD"),
            self.id("relic", "BEATING_REMNANT"),
        })
        self.c_card_cho_limbs = opt_id("card", "CHO_LIMBS")
        self.c_card_cho_firm = opt_id("card", "CHO_FIRM")
        self.c_card_cho_ki = opt_id("card", "CHO_KI")
        self.c_card_deaths_door = opt_id("card", "DEATHS_DOOR")
        self.c_card_evil_eye = opt_id("card", "EVIL_EYE")
        self.c_card_sacrifice = opt_id("card", "SACRIFICE")
        self.c_card_regret = opt_id("card", "REGRET")
        self.c_card_normality = opt_id("card", "NORMALITY")
        self.c_card_twin_shot = opt_id("card", "TWIN_SHOT")
        self.c_card_wah_blast = opt_id("card", "WAH_BLAST")
        self.c_card_heavenly_drill = opt_id("card", "HEAVENLY_DRILL")
        self.c_card_spite = opt_id("card", "SPITE")
        self.c_card_dingy_dagger = opt_id("card", "DINGY_DAGGER")
        self.c_card_second_wind = opt_id("card", "SECOND_WIND")
        self.c_card_fiend_fire = opt_id("card", "FIEND_FIRE")
        self.c_card_dismantle = opt_id("card", "DISMANTLE")
        self.c_card_pacts_end = opt_id("card", "PACTS_END")
        self.c_card_blood_wall = opt_id("card", "BLOOD_WALL")
        self.c_card_escape_plan = opt_id("card", "ESCAPE_PLAN")
        self.c_card_particle_wall = opt_id("card", "PARTICLE_WALL")
        self.c_card_end_of_days = opt_id("card", "END_OF_DAYS")
        self.c_card_deathbringer = opt_id("card", "DEATHBRINGER")
        self.c_card_negative_pulse = opt_id("card", "NEGATIVE_PULSE")
        self.c_card_scourge = opt_id("card", "SCOURGE")
        self.c_card_no_escape = opt_id("card", "NO_ESCAPE")
        self.c_card_blight_strike = opt_id("card", "BLIGHT_STRIKE")
        self.c_card_oblivion = opt_id("card", "OBLIVION")
        self.c_card_blade_dance = opt_id("card", "BLADE_DANCE")
        self.c_card_cloak_and_dagger = opt_id("card", "CLOAK_AND_DAGGER")
        self.c_card_leading_strike = opt_id("card", "LEADING_STRIKE")
        self.c_card_up_my_sleeve = opt_id("card", "UP_MY_SLEEVE")
        self.c_card_storm_of_steel = opt_id("card", "STORM_OF_STEEL")
        self.c_card_hidden_daggers = opt_id("card", "HIDDEN_DAGGERS")
        self.c_card_blade_of_ink = opt_id("card", "BLADE_OF_INK")
        self.c_card_fan_of_knives = opt_id("card", "FAN_OF_KNIVES")
        self.c_card_the_moon = opt_id("card", "THE_MOON")
        self.c_card_knife_trap = opt_id("card", "KNIFE_TRAP")
        self.c_card_shiv = opt_id("card", "SHIV")
        self.c_orb_evoke_cards = frozenset(
            cid for cid in (opt_id("card", n) for n in ("DUALCAST", "RECURSION", "MULTI_CAST", "FISSION")) if cid > 0
        )
        self.c_orb_channel_cards = frozenset(
            cid
            for cid in (
                opt_id("card", n)
                for n in (
                    "ZAP", "BALL_LIGHTNING", "COLD_SNAP", "COOLHEADED", "DARKNESS",
                    "CHAOS", "DOOM_AND_GLOOM", "GLACIER", "RAINBOW", "TEMPEST",
                    "METEOR_STRIKE", "FUSION", "REFRACT", "SUBROUTINE", "WHITE_NOISE",
                    "NULL_CARD",
                )
            )
            if cid > 0
        )
        self.c_plus_one_x_cards = frozenset(
            cid for cid in (opt_id("card", n) for n in ("MALAISE", "CASCADE", "TEMPEST", "MULTI_CAST")) if cid > 0
        )
        self.c_card_multi_cast = opt_id("card", "MULTI_CAST")
        self.c_card_tempest = opt_id("card", "TEMPEST")
        self.c_calc6_orb_tag = {
            cid: tag
            for name, tag in (
                ("MULTI_CAST", "multi_cast"), ("TEMPEST", "tempest"), ("DUALCAST", "dualcast"),
                ("QUADCAST", "quadcast"), ("SHATTER", "shatter"), ("ZAP", "zap"),
                ("BALL_LIGHTNING", "ball_lightning"), ("VOLTAIC", "voltaic"),
                ("COOLHEADED", "coolheaded"), ("COLD_SNAP", "cold_snap"), ("GLACIER", "glacier"),
                ("ICE_LANCE", "ice_lance"), ("HIBERNATE", "hibernate"), ("CHILL", "chill"),
                ("DARKNESS", "darkness"), ("NULL", "null"), ("SHADOW_SHIELD", "shadow_shield"),
                ("RAINBOW", "rainbow"), ("CONSUMING_SHADOW", "consuming_shadow"),
                ("FUSION", "fusion"), ("METEOR_STRIKE", "meteor_strike"), ("GLASSWORK", "glasswork"),
                ("REFRACT", "refract"), ("SPINNER", "spinner"), ("CHAOS", "chaos"),
                ("DEFRAGMENT", "defragment"), ("BIASED_COGNITION", "biased_cognition"),
                ("HOTFIX", "hotfix"), ("CAPACITOR", "capacitor"), ("MODDED", "modded"),
            )
            for cid in (opt_id("card", name),)
            if cid > 0
        }
        self.c_calc6_summon_tag = {
            cid: tag
            for name, tag in (
                ("AFTERLIFE", "afterlife"), ("BODYGUARD", "bodyguard"), ("CLEANSE", "cleanse"),
                ("LEGION_OF_BONE", "legion_of_bone"), ("NECRO_MASTERY", "necro_mastery"),
                ("PULL_AGGRO", "pull_aggro"), ("REANIMATE", "reanimate"), ("DIRGE", "dirge"),
                ("SPUR", "spur"),
            )
            for cid in (opt_id("card", name),)
            if cid > 0
        }
        self.c_intent_status_card = self.id("enum:IntentType", "StatusCard")
        self.c_intent_heal = opt_id("enum:IntentType", "Heal")
        self.c_pw_accuracy = opt_id("power", "ACCURACY_POWER")
        self.c_pw_infested = opt_id("power", "INFESTED_POWER")
        self.c_pw_surprise = opt_id("power", "SURPRISE_POWER")
        self.c_pw_focus = opt_id("power", "FOCUS_POWER")
        self.c_pw_pen_nib = opt_id("relic", "PEN_NIB")
        self.c_pw_wuppy = opt_id("power", "WUPPYS_LOYALTY_POWER")
        self.c_pw_tainted = opt_id("power", "TAINTED_POWER")
        self.c_card_high_five = opt_id("card", "HIGH_FIVE")
        self.c_card_judgement = opt_id("card", "JUDGEMENT")
        self.c_card_memento_mori = opt_id("card", "MEMENTO_MORI")
        self.c_card_frantic_escape = opt_id("card", "FRANTIC_ESCAPE")
        self.c_card_bone_shards = opt_id("card", "BONE_SHARDS")
        self.c_card_hemokinesis = opt_id("card", "HEMOKINESIS")
        self.c_card_breakthrough = opt_id("card", "BREAKTHROUGH")
        self.c_card_wither = opt_id("card", "WITHER")
        self.c_card_flak_cannon = opt_id("card", "FLAK_CANNON")
        self.c_card_nail = opt_id("card", "NAIL")
        self.c_card_sovereign_blade = opt_id("card", "SOVEREIGN_BLADE")
        self.c_card_mad_science = opt_id("card", "MAD_SCIENCE")
        self.c_var_ids = {
            n: opt_id("var_name", n)
            for n in (
                "Damage", "CalculatedDamage", "OstyDamage",
                "HitCount", "CalculatedHits", "CalculatedShivs", "ViolenceHits",
                "Block", "CalculatedBlock",
                "HpLoss", "Repeat", "CalcCards",
                "Cards", "Shivs", "DoomPower", "CalculationBase", "CalculationExtra", "DoomThreshold",
                "WeakPower", "VulnerablePower", "PoisonPower", "FrailPower", "Threshold", "Energy",
            )
        }
        self.c_pt_rest = self.id("enum:MapPointType", "RestSite")
        self.c_pt_shop = self.id("enum:MapPointType", "Shop")
        self.c_pt_elite = self.id("enum:MapPointType", "Elite")
        self.c_pt_monster = self.id("enum:MapPointType", "Monster")
        self.c_pt_unknown = self.id("enum:MapPointType", "Unknown")
        self.card_lvl_info = {}
        self.card_is_skill = {}
        self.card_is_power = {}
        self.card_gains_block = {}
        self.card_tags = {}
        self.card_lvl_vars = {}
        for cid_i, lvs in self.calc_rules.cards.items():
            self.card_lvl_info[cid_i] = [
                (
                    lv.get("target_type", "None"),
                    bool(lv.get("has_turn_end_in_hand_effect")),
                    int((lv.get("vars") or {}).get("Repeat", {}).get("base", 2)),
                    lv.get("type", "") == "Attack",
                )
                for lv in lvs
            ]
            if lvs:
                self.card_is_skill[cid_i] = lvs[0].get("type", "") == "Skill"
                self.card_is_power[cid_i] = lvs[0].get("type", "") == "Power"
                self.card_gains_block[cid_i] = [bool(lv.get("gains_block")) for lv in lvs]
                self.card_tags[cid_i] = frozenset(lvs[0].get("tags") or ())
                self.card_lvl_vars[cid_i] = [lv.get("vars") or {} for lv in lvs]
        self.c_kw_exhaust_bit = 1 << (self.id("enum:CardKeyword", "Exhaust") - 3)
        self.c_kw_ethereal_bit = 1 << (self.id("enum:CardKeyword", "Ethereal") - 3)
        self.c_rel_stone_cal_turn = int(
            (self.relics.get(str(self.c_rel_stone_calendar)) or {}).get("vars", {}).get("DamageTurn", {}).get("base", 7)
        )
        self.c_rel_stone_cal_dmg = int(
            (self.relics.get(str(self.c_rel_stone_calendar)) or {}).get("vars", {}).get("Damage", {}).get("base", 52)
        )
        self.c_rel_screaming_flagon_dmg = int(
            (self.relics.get(str(self.c_rel_screaming_flagon)) or {}).get("vars", {}).get("Damage", {}).get("base", 15)
        )

        self.monster_state_ord = {}
        self.monster_status_counts = {}
        meta_path = Path(__file__).resolve().with_name("monster_meta_v0114.json")
        if meta_path.is_file():
            mmeta = json.loads(meta_path.read_bytes()).get("monsters", {})
            for mkey, minfo in mmeta.items():
                ord_map = {}
                for idx, sid in enumerate(minfo.get("state_order") or ()):
                    for alias in self._state_aliases(sid):
                        ord_map.setdefault(alias, idx)
                for rs_id, cs_id in _MONSTER_STATE_ALIASES.get(mkey, {}).items():
                    target_idx = None
                    for alias in self._state_aliases(cs_id):
                        if alias in ord_map:
                            target_idx = ord_map[alias]
                            break
                    if target_idx is not None:
                        for alias in self._state_aliases(rs_id):
                            ord_map[alias] = target_idx
                if ord_map:
                    self.monster_state_ord[mkey] = ord_map
                a10_map = self._index_status_map(minfo.get("status_counts_a10") or {})
                a0_map = self._index_status_map(minfo.get("status_counts_a0") or {})
                if a10_map or a0_map:
                    self.monster_status_counts[mkey] = (a10_map, a0_map)

    @staticmethod
    def _state_aliases(state_id):
        s = str(state_id)
        su = s.upper()
        n = normalized(s)
        nm = n.removesuffix("MOVE")
        out = [s, su, s.removesuffix("_MOVE"), su.removesuffix("_MOVE"), n, nm]
        if nm.endswith("S") and len(nm) > 2:
            out.append(nm[:-1])
        elif nm:
            out.append(nm + "S")
        return tuple(dict.fromkeys(x for x in out if x))

    @classmethod
    def _index_status_map(cls, raw_map):
        out = {}
        for sid, counts in raw_map.items():
            for alias in cls._state_aliases(sid):
                out.setdefault(alias, counts)
        return out

    @lru_cache(maxsize=512)
    def monster_key(self, name):
        mid = self.id("monster", name)
        return self.vocab.categories["monster"].entries[mid] if mid > 1 else ""

    def lookup_state_ord(self, monster_name, state_id):
        if not monster_name or not state_id:
            return None
        mkey = self.monster_key(monster_name)
        if mkey == "MYSTERIOUS_KNIGHT" and mkey not in self.monster_state_ord:
            mkey = "FLAIL_KNIGHT"
        ord_map = self.monster_state_ord.get(mkey)
        if not ord_map:
            return None
        for alias in self._state_aliases(state_id):
            if alias in ord_map:
                return ord_map[alias]
        return None

    def lookup_status_count(self, monster_name, state_id, ascension, idx):
        if not monster_name or not state_id:
            return 0
        pair = self.monster_status_counts.get(self.monster_key(monster_name))
        if not pair:
            return 0
        a10_map, a0_map = pair
        sc_map = a10_map if ascension >= 10 else a0_map
        for m in (sc_map, a0_map):
            for alias in self._state_aliases(state_id):
                counts = m.get(alias)
                if counts:
                    return int(counts[min(idx, len(counts) - 1)])
        return 0

    def has(self, category, name):
        if not name:
            return False
        if name in self.exact[category]:
            return True
        return normalized(name) in self.index[category]

    @lru_cache(maxsize=16384)
    def id(self, category, name):
        if not name:
            return 0
        exact = self.exact[category]
        if name in exact:
            return exact[name]
        key = normalized(name)
        index = self.index[category]
        if key in index:
            return index[key]
        if category == "power":
            key = {"AMBERGRIS": "EXTRATURNPOWER", "AMBERGRISPOWER": "EXTRATURNPOWER"}.get(
                key, key + "POWER"
            )
        elif category == "orb":
            key += "ORB"
        elif category == "card":
            key = key.removesuffix("CARD")
            key = {"SLOTHSTATUS": "SLOTH"}.get(key, key)
        elif category == "monster":
            key = key.removesuffix("MONSTER")
            key = {
                "DENSEVEGETATIONWRIGGLER": "WRIGGLER",
                "DECIMILLIPEDESEGMENT": "DECIMILLIPEDESEGMENTMIDDLE",
            }.get(key, key)
        elif category == "enum:IntentType" and key == "MULTIATTACK":
            key = "ATTACK"
        return index.get(key, 1)


def _var_matrix(rows_tuples):
    if not rows_tuples:
        return None
    arr = np.zeros((len(rows_tuples), S.N_COLS[T.VARS]), dtype=np.int64)
    for i, tup in enumerate(rows_tuples):
        arr[i, _VAR_COLS] = tup
    return arr


class Observation:
    """Translates one slay_sim summary + legal action list into a SpireHost v1 frame."""

    def __init__(
        self,
        assets,
        cmd,
        state,
        actions,
        terminal,
        *,
        virtual_shop_remove=False,
        virtual_shop_remove_selected=None,
        virtual_event_proceed=None,
        virtual_smith_selected=None,
        virtual_cook_final_selected=None,
        virtual_rest_proceed=False,
        virtual_treasure_proceed=False,
        virtual_architect=None,
        virtual_enchant_picked=0,
        last_event_name=None,
        last_event_opt_suffix=None,
        pub_run_stats=None,
        resolved_rooms=None,
        cards_drawn_turn=0,
        room_type_override=None,
        combat_choice_source=None,
        ooc_relic_source=None,
        shop_sold_prices=None,
        virtual_grant_state=None,
        virtual_enchant_state=None,
        power_appliers=None,
        event_chosen_options=None,
    ):
        self.assets = assets
        self.cmd = cmd
        self.virtual_architect = virtual_architect
        if virtual_architect is not None:
            s_over = dict(state)
            s_over["potions"] = list(virtual_architect["potions"])
            s_over["potion_slot_indices"] = list(virtual_architect["potion_slot_indices"])
            if "hp" in virtual_architect:
                s_over["hp"] = virtual_architect["hp"]
            if "max_hp" in virtual_architect:
                s_over["max_hp"] = virtual_architect["max_hp"]
            self.s = s_over
        elif virtual_grant_state is not None:
            s_over = dict(state)
            d_snap, dd_snap, dm_snap = virtual_grant_state["deck_snapshot"]
            s_over["deck"] = d_snap
            s_over["deck_detailed"] = dd_snap
            s_over["deck_meta"] = dm_snap
            self.s = s_over
        elif virtual_enchant_state is not None:
            s_over = dict(state)
            d_snap, dd_snap, dm_snap = virtual_enchant_state["deck_snapshot"]
            s_over["deck"] = d_snap
            s_over["deck_detailed"] = dd_snap
            s_over["deck_meta"] = dm_snap
            self.s = s_over
        else:
            self.s = state
        self.c = state.get("combat") or {}
        self.actions = actions
        self.virtual_shop_remove = virtual_shop_remove
        self.virtual_shop_remove_selected = virtual_shop_remove_selected
        self.virtual_event_proceed = virtual_event_proceed
        self.virtual_smith_selected = virtual_smith_selected
        self.virtual_cook_final_selected = virtual_cook_final_selected
        self.virtual_rest_proceed = virtual_rest_proceed
        self.virtual_treasure_proceed = virtual_treasure_proceed
        self.virtual_enchant_picked = virtual_enchant_picked
        self.last_event_name = last_event_name
        self.last_event_opt_suffix = last_event_opt_suffix
        self.pub_run_stats = pub_run_stats or (0, 0, 0, 0)
        self.resolved_rooms = resolved_rooms or {}
        self.cards_drawn_turn = cards_drawn_turn
        self.room_type_override = room_type_override
        self.combat_choice_source = combat_choice_source
        self.ooc_relic_source = ooc_relic_source
        self.shop_sold_prices = shop_sold_prices or {}
        self.virtual_grant_state = virtual_grant_state
        self.virtual_enchant_state = virtual_enchant_state
        self.power_appliers = power_appliers if power_appliers is not None else {}
        self.event_chosen_options = event_chosen_options or ()
        self._seen_power_keys = set()
        self.b = FrameBuilder(S.MsgType.TERMINAL if terminal else S.MsgType.OBS)
        self.g = self.b.glob
        self.b.vocab_hash, self.b.catalog_hash = assets.vocab.hash, assets.hash
        self.id = assets.id
        self.add = self.b.add
        self.struct_refs = []
        self.pub_card_meta_rows = []
        self._pub_foe_phase_flags = {}
        self._calc5_tables = None
        self._calc6_tables = None

        self.hand = {}
        self.foes = {}
        self.pet_row = -1
        self.potions = {}
        self.nodes = {}
        self.pile_key_rows = {}
        self.pub_card_row_extra_rows = []
        self.choice_action_rows = []
        self.offer_card_rows = {}
        self.event_opt_rows = {}
        self.architect_opt_row = -1
        self.crystal_cell_rows = {}
        self.rest_opt_rows = {}
        self.reward_opt_rows = {}
        self.shop_card_opt_rows = {}
        self.shop_relic_opt_rows = {}
        self.shop_potion_opt_rows = {}
        self.shop_removal_opt_row = -1
        self.card_reward_alt_rows = {}
        self.bundle_opt_rows = {}
        self.treasure_opt_rows = {}

        self.kind = S.Kind.TERMINAL
        self.sub = 0
        self.ooc_select_kind = None
        self.build_frame(terminal)

    def _classify_screen(self, terminal):
        if terminal:
            return S.Kind.TERMINAL, 0, None
        if self.virtual_architect is not None:
            return S.Kind.EVENT, 0, None
        if self.virtual_event_proceed is not None:
            return S.Kind.EVENT, 0, None
        if self.virtual_rest_proceed:
            return S.Kind.REST, 0, None
        if self.virtual_treasure_proceed:
            return S.Kind.TREASURE, int(S.TreasurePhase.RELIC), None
        s = self.s
        if s.get("crystal") is not None:
            return S.Kind.CRYSTAL, 0, None
        actions = self.actions
        kinds = {a["kind"] for a in actions}
        if self.virtual_shop_remove and "ShopRemoveCard" in kinds:
            return S.Kind.CARD_SELECT, S.CardSelectSub.DECK_REMOVAL, "ShopRemoveCard"
        for k, (sub, _) in OOC_DECK_SELECT_MAP.items():
            if k in kinds:
                if k == "TransformDeckCard" and self.assets.vocab.name("event", self.id("event", s.get("current_event") or self.last_event_name)) == "WOOD_CARVINGS":
                    return S.Kind.CARD_SELECT, S.CardSelectSub.DECK_GENERIC, k
                return S.Kind.CARD_SELECT, sub, k
        if "GrantDeckCard" in kinds:
            if self.ooc_relic_source and normalized(self.ooc_relic_source) == "DOLLYSMIRROR":
                return S.Kind.CARD_SELECT, S.CardSelectSub.DECK_GENERIC, "GrantDeckCard"
            return S.Kind.CARD_SELECT, S.CardSelectSub.SIMPLE_GRID_REWARDS, "GrantDeckCard"
        if "CombatResolveChoice" in kinds or "CombatResolveChoiceTakeFirst" in kinds:
            choice = self.c.get("pending_choice") or {}
            ck = choice.get("kind", "CardSelect")
            sp = choice.get("source_pile")
            sub, _, _ = COMBAT_CHOICE_MAP.get(ck, (S.CardSelectSub.COMBAT_PILE, "", None))
            if ck == "AddGeneratedRetainedToHand" and self._active_relic_count("CHOICES_PARADOX") > 0:
                sub = S.CardSelectSub.SIMPLE_GRID
            if sp == "Hand" and sub in (S.CardSelectSub.COMBAT_PILE, S.CardSelectSub.CHOOSE_A_CARD):
                sub = S.CardSelectSub.HAND
            elif sp and sp != "Hand" and sub in (
                S.CardSelectSub.HAND,
                S.CardSelectSub.HAND_DISCARD,
                S.CardSelectSub.HAND_UPGRADE,
            ):
                sub = S.CardSelectSub.COMBAT_PILE
            return S.Kind.CARD_SELECT, sub, "CombatChoice"

        phase = s["phase"]
        if phase == "CardReward":
            if "PickRelicReward" in kinds:
                if (s.get("current_room") or {}).get("room_type") == "Treasure":
                    return S.Kind.TREASURE, S.TreasurePhase.RELIC, None
                return S.Kind.REWARD, 0, None
            if s.get("card_reward_bundles") is not None:
                return S.Kind.BUNDLE, 0, None
            if s.get("card_offer_choose_screen"):
                ev_cur = s.get("current_event") or self.last_event_name
                if (
                    self.assets.vocab.name("event", self.id("event", ev_cur)) == "BRAIN_LEECH"
                    and self.last_event_opt_suffix == "SHARE_KNOWLEDGE"
                ):
                    return S.Kind.CARD_SELECT, S.CardSelectSub.SIMPLE_GRID_REWARDS, "ChooseACard"
                return S.Kind.CARD_SELECT, S.CardSelectSub.CHOOSE_A_CARD, "ChooseACard"
            return S.Kind.CARD_REWARD, 0, None
        if phase == "Rewards" and (s.get("current_room") or {}).get("room_type") == "Treasure":
            return S.Kind.TREASURE, S.TreasurePhase.RELIC, None
        kind = PHASES[phase]
        sub = 0
        if kind == S.Kind.TREASURE:
            sub = (
                S.TreasurePhase.CHEST
                if "CollectTreasure" in kinds
                else S.TreasurePhase.RELIC
            )
        return kind, sub, None

    def _infer_event_page_id(self, ev_id):
        ev_vocab = self.assets.vocab.name("event", ev_id) if ev_id > 1 else ""
        ev_info = self.assets.events.get(str(ev_id), {})
        if ev_vocab == "SLIPPERY_BRIDGE":
            page = int(self.s.get("event_page", 0))
            page_name = "INITIAL" if page == 0 else (f"HOLD_ON_{page - 1}" if page <= 7 else "HOLD_ON_LOOP")
            pdesc = f"SLIPPERY_BRIDGE.pages.{page_name}.description"
            if self.assets.has("event_page", pdesc):
                return self.id("event_page", pdesc)
        if ev_vocab == "COLOSSAL_FLOWER":
            page = min(2, max(0, int(self.s.get("event_page", 0))))
            page_name = ("INITIAL", "REACH_DEEPER_1", "REACH_DEEPER_2")[page]
            pdesc = f"COLOSSAL_FLOWER.pages.{page_name}.description"
            if self.assets.has("event_page", pdesc):
                return self.id("event_page", pdesc)
        if ev_vocab == "DOLL_ROOM" and int(self.s.get("event_page", 0)) == 1:
            ev_opts = self.s.get("event_options", [])
            is_examine = len(ev_opts) >= 3 and any(str(opt.get("option_id") or "").startswith("doll_") for opt in ev_opts)
            pdesc = "DOLL_ROOM.pages.EXAMINE.description" if is_examine else "DOLL_ROOM.pages.TAKE_SOME_TIME.description"
            if self.assets.has("event_page", pdesc):
                return self.id("event_page", pdesc)
        if ev_vocab == "TRIAL" and int(self.s.get("event_page", 0)) >= 1:
            if not any((opt.get("loc_key") or "").endswith(".DOUBLE_DOWN") for opt in self.s.get("event_options", [])):
                if self.assets.has("event_page", "TRIAL.trialFormat"):
                    return self.id("event_page", "TRIAL.trialFormat")
        for opt in self.s.get("event_options", []):
            lk = opt.get("loc_key") or ""
            if ".pages." in lk and ".options." in lk:
                prefix = lk.split(".options.", 1)[0] + ".description"
                if self.assets.has("event_page", prefix):
                    return self.id("event_page", prefix)
        if ev_vocab:
            init_key = f"{ev_vocab}.pages.INITIAL.description"
            if self.assets.has("event_page", init_key) and self.s.get("event_page", 0) == 0:
                return self.id("event_page", init_key)
        page_keys = ev_info.get("page_keys", [])
        if len(page_keys) == 1 and self.assets.has("event_page", page_keys[0]):
            return self.id("event_page", page_keys[0])
        return 0

    def _model_vars(self, table, row, catalog_dict, model_id, overrides=None, flags=0):
        info = catalog_dict.get(str(model_id), {})
        printed = info.get("printed_vars", [])
        cat_vars = info.get("vars", {})
        ov = dict(overrides or ())
        seen = set()
        tuples = []
        for vname in printed:
            vid = self.id("var_name", vname)
            if vid <= 1 or (-1, vid) in seen:
                continue
            if vname in ov:
                seen.add((-1, vid))
                v = int(ov[vname])
                tuples.append((-1, vid, v, v, v, flags))
                continue
            vi = cat_vars.get(vname)
            if not vi or not isinstance(vi.get("base"), (int, float)):
                continue
            seen.add((-1, vid))
            v = int(vi["base"])
            tuples.append((-1, vid, v, v, v, flags))
        for vname, val in ov.items():
            vid = self.id("var_name", vname)
            if vid > 1 and (-1, vid) not in seen:
                seen.add((-1, vid))
                v = int(val)
                tuples.append((-1, vid, v, v, v, flags))
        mat = _var_matrix(tuples)
        if mat is not None:
            self.b.attach_vars(table, row, mat)

    def _active_relic_count(self, canon_name):
        cnt = 0
        for entry in (self.s.get("relic_states") or ()):
            rid_r = self.id("relic", entry[0])
            rn = self.assets.vocab.name("relic", rid_r) if rid_r > 1 else entry[0]
            if rn == canon_name and not bool(entry[3]):
                cnt += 1
        return cnt

    def _card_vars_matrix(
        self,
        cid,
        up,
        combat_vars=None,
        calc_value=None,
        target_dmg=None,
        just_upgraded_from=None,
        meta=None,
        enchant_id=0,
        enchant_amount=-1,
        allowed_target_slots=None,
        is_enchant_preview=False,
        zone=None,
    ):
        up_i = int(up)
        is_dingy = (self.assets.c_card_dingy_dagger > 0 and cid == self.assets.c_card_dingy_dagger)
        levels = self.assets.cards.get(str(cid), [{}])
        info = levels[min(up_i, len(levels) - 1)]
        prev_info = (
            levels[min(int(just_upgraded_from), len(levels) - 1)]
            if just_upgraded_from is not None
            else None
        )
        printed = info.get("printed_vars", [])
        cat_vars = info.get("vars", {})
        prev_vars = prev_info.get("vars", {}) if prev_info else {}

        base_d = mod_d = base_b = mod_b = None
        if combat_vars is not None:
            base_d, mod_d, base_b, mod_b = combat_vars

        seen = set()
        tuples = []
        target_previews = bool(self.cmd.flags & S.ResetFlag.TARGET_PREVIEWS)

        for vname in printed:
            vid = self.id("var_name", vname)
            if vid <= 1 or (-1, vid) in seen:
                continue
            vi = cat_vars.get(vname)
            if not vi or not isinstance(vi.get("base"), (int, float)):
                continue
            seen.add((-1, vid))
            base = int(vi["base"])
            if is_dingy and vname == "Damage" and up_i >= 2:
                base = 7 + 3 * up_i + up_i * (up_i + 1) // 2
            shown = base
            enchanted = base
            vflags = 0

            if combat_vars is not None:
                if vname in ("Damage", "OstyDamage") and base_d is not None and base_d > 0:
                    base = enchanted = int(base_d)
                    shown = int(mod_d)
                elif vname == "Block" and base_b is not None and base_b > 0:
                    base = enchanted = int(base_b)
                    shown = int(mod_b)

            if meta:
                if combat_vars is None:
                    if "base_damage" in meta and vname in ("Damage", "OstyDamage"):
                        base = enchanted = shown = int(meta["base_damage"])
                    elif "base_block" in meta and vname == "Block":
                        base = enchanted = shown = int(meta["base_block"])
                if "enchanted_damage" in meta and vname in ("Damage", "OstyDamage"):
                    enchanted = int(meta["enchanted_damage"])
                    if combat_vars is None:
                        shown = enchanted
                if "enchanted_block" in meta and vname == "Block":
                    enchanted = int(meta["enchanted_block"])
                    if combat_vars is None:
                        shown = enchanted
                if "combats_left" in meta and vname == "Combats":
                    base = enchanted = shown = int(meta["combats_left"])
                if "rooms_left" in meta and vname == "Rooms":
                    base = enchanted = shown = int(meta["rooms_left"])
                if "wither_dmg" in meta and vname == "Damage":
                    wd = int(meta["wither_dmg"])
                    base = enchanted = shown = wd
                    if meta.get("just_upgraded"):
                        vflags |= S.VarFlag.JUST_UPGRADED
                if "disintegration_power" in meta and vname == "DisintegrationPower":
                    base = enchanted = shown = int(meta["disintegration_power"])
                if "show_off_extra_aim" in meta and vname == "AimPower":
                    ea = int(meta["show_off_extra_aim"])
                    base += ea
                    enchanted += ea
                    shown += ea

            if enchant_id and enchant_id > 1:
                enc_cats = self.assets.vocab.categories["enchantment"].entries
                enc_name = enc_cats[enchant_id] if enchant_id < len(enc_cats) else ""
                e_amt = max(0, int(enchant_amount)) if enchant_amount >= 0 else 0
                if (
                    enc_name == "SHARP"
                    and vname in ("Damage", "OstyDamage", "CalculatedDamage")
                    and (vname not in ("Damage", "OstyDamage") or not meta or "enchanted_damage" not in meta)
                ):
                    if is_enchant_preview:
                        shown = base + e_amt
                    else:
                        enchanted = base + e_amt
                        if combat_vars is None:
                            shown = enchanted
                elif (
                    enc_name == "VIGOROUS"
                    and vname in ("Damage", "OstyDamage", "CalculatedDamage")
                    and not (meta and meta.get("enchant_disabled"))
                    and (vname not in ("Damage", "OstyDamage") or not meta or "enchanted_damage" not in meta)
                ):
                    if is_enchant_preview:
                        shown = base + e_amt
                    else:
                        enchanted = base + e_amt
                        if combat_vars is None:
                            shown = enchanted
                elif enc_name in ("NIMBLE", "GOOPY") and (
                    (vname == "Block" and (not meta or "enchanted_block" not in meta))
                    or vname in ("BlockNextTurn", "CalculatedBlock")
                ):
                    b_add = max(0, e_amt - 1) if enc_name == "GOOPY" else e_amt
                    if is_enchant_preview:
                        shown = base + b_add
                    else:
                        enchanted = base + b_add
                        if combat_vars is None or vname == "BlockNextTurn":
                            shown = enchanted
                elif (
                    enc_name == "TEZCATARAS_EMBER"
                    and vname in ("Damage", "OstyDamage", "CalculatedDamage")
                    and (vname not in ("Damage", "OstyDamage") or not meta or "enchanted_damage" not in meta)
                ):
                    if is_enchant_preview:
                        shown = base + 3
                    else:
                        enchanted = base + 3
                        if combat_vars is None:
                            shown = enchanted
                elif (
                    enc_name in ("INSTINCT", "FAVORED")
                    and vname in ("Damage", "OstyDamage", "CalculatedDamage", "ExtraDamage")
                    and info.get("type") == "Attack"
                    and (vname not in ("Damage", "OstyDamage") or not meta or "enchanted_damage" not in meta)
                ):
                    if is_enchant_preview:
                        shown = base * 2
                    else:
                        enchanted = base * 2
                        if combat_vars is None or vname == "ExtraDamage":
                            shown = enchanted
                elif (
                    enc_name == "CORRUPTED"
                    and vname in ("Damage", "OstyDamage", "CalculatedDamage", "ExtraDamage")
                    and info.get("type") == "Attack"
                    and (vname not in ("Damage", "OstyDamage") or not meta or "enchanted_damage" not in meta)
                ):
                    if is_enchant_preview:
                        shown = (base * 3) // 2
                    else:
                        enchanted = (base * 3) // 2
                        if combat_vars is None or vname == "ExtraDamage":
                            shown = enchanted

            if combat_vars is None and meta:
                if "modified_damage" in meta and vname in ("Damage", "OstyDamage"):
                    shown = int(meta["modified_damage"])
                elif "modified_block" in meta and vname == "Block":
                    shown = int(meta["modified_block"])
            if meta and "modified_block_next_turn" in meta and vname == "BlockNextTurn":
                shown = int(meta["modified_block_next_turn"])
            if meta and "modified_on_kill_damage" in meta and vname == "OnKillDamage":
                shown = int(meta["modified_on_kill_damage"])

            if vname == "CalculatedBlock" and meta and "calc_block" in meta:
                shown = int(meta["calc_block"])
            elif calc_value is not None and (
                vname.startswith("Calculated")
                or vi.get("var_class", "").startswith("Calculated")
            ):
                shown = int(calc_value)

            if self.c:
                in_hand_or_play_var_ctx = (
                    zone in (S.Zone.HAND, S.Zone.PLAY, S.Zone.PREVIEW)
                    or (
                        zone == S.Zone.CHOICE
                        and self.kind == S.Kind.CARD_SELECT
                        and self.sub in (S.CardSelectSub.HAND, S.CardSelectSub.HAND_DISCARD, S.CardSelectSub.HAND_UPGRADE)
                    )
                )
                if (
                    vname in ("HitCount", "CalculatedHits", "ViolenceHits")
                    and (info.get("type") == "Attack" or (meta and meta.get("tinker_type") == 1))
                    and shown > 1
                    and (
                        combat_vars is not None
                        or (meta and ("modified_damage" in meta or "modified_block" in meta))
                        or in_hand_or_play_var_ctx
                    )
                ):
                    ts_cnt = self._active_relic_count("THUMBSCREW")
                    if ts_cnt > 0:
                        shown += ts_cnt
                elif vname == "PoisonPower" and shown > 0 and (
                    combat_vars is not None
                    or (meta and ("modified_damage" in meta or "modified_block" in meta))
                    or in_hand_or_play_var_ctx
                ):
                    if self._active_relic_count("SNECKO_SKULL") > 0:
                        shown += 1

            if prev_info is not None:
                if is_dingy and vname == "Damage":
                    pf = int(just_upgraded_from)
                    prev_base = 7 + 3 * pf + pf * (pf + 1) // 2
                    cmp_base = base
                else:
                    pvi = prev_vars.get(vname)
                    prev_base = (
                        int(pvi["base"])
                        if pvi and isinstance(pvi.get("base"), (int, float))
                        else None
                    )
                    if meta and (
                        (vname in ("Damage", "OstyDamage") and "base_damage" in meta)
                        or (vname == "Block" and "base_block" in meta)
                    ):
                        cmp_base = int(vi["base"])
                    else:
                        cmp_base = base
                if prev_base != cmp_base:
                    vflags |= S.VarFlag.JUST_UPGRADED

            tuples.append((-1, vid, shown, base, enchanted, vflags))

            if target_previews and target_dmg:
                if vname in ("Damage", "OstyDamage"):
                    for slot, tg_dmg in target_dmg.get("damage", {}).items():
                        if allowed_target_slots is not None and slot not in allowed_target_slots:
                            continue
                        foe_row = self.foes.get(slot, -1)
                        if foe_row >= 0 and int(tg_dmg) != shown and (foe_row, vid) not in seen:
                            seen.add((foe_row, vid))
                            tuples.append((foe_row, vid, int(tg_dmg), base, enchanted, 0))
                            self.b.flags |= S.FrameFlag.TARGET_PREVIEW
                elif vname == "OnKillDamage":
                    for slot, tg_okd in target_dmg.get("on_kill_damage", {}).items():
                        if allowed_target_slots is not None and slot not in allowed_target_slots:
                            continue
                        foe_row = self.foes.get(slot, -1)
                        if foe_row >= 0 and int(tg_okd) != shown and (foe_row, vid) not in seen:
                            seen.add((foe_row, vid))
                            tuples.append((foe_row, vid, int(tg_okd), base, enchanted, 0))
                            self.b.flags |= S.FrameFlag.TARGET_PREVIEW
                elif (
                    vname.startswith("Calculated")
                    or vi.get("var_class", "").startswith("Calculated")
                ):
                    for slot, tg_calc in target_dmg.get("calc", {}).items():
                        if allowed_target_slots is not None and slot not in allowed_target_slots:
                            continue
                        foe_row = self.foes.get(slot, -1)
                        if foe_row >= 0 and int(tg_calc) != shown and (foe_row, vid) not in seen:
                            seen.add((foe_row, vid))
                            tuples.append((foe_row, vid, int(tg_calc), base, enchanted, 0))
                            self.b.flags |= S.FrameFlag.TARGET_PREVIEW

        if enchant_id and enchant_id > 1:
            einfo = self.assets.enchantments.get(str(enchant_id), {})
            ecat_vars = einfo.get("vars", {})
            is_adroit = (
                enchant_id < len(self.assets.vocab.categories["enchantment"].entries)
                and self.assets.vocab.categories["enchantment"].entries[enchant_id] == "ADROIT"
            )
            for evname in einfo.get("printed_vars", ()):
                vid = self.id("var_name", evname)
                if vid <= 1 or (-1, vid) in seen:
                    continue
                evi = ecat_vars.get(evname)
                if is_adroit and evname == "Block" and enchant_amount >= 0:
                    val = int(enchant_amount)
                    sh = int(meta["adroit_block"]) if (meta and "adroit_block" in meta) else val
                elif evi and isinstance(evi.get("base"), (int, float)):
                    val = sh = int(evi["base"])
                else:
                    continue
                seen.add((-1, vid))
                tuples.append((-1, vid, sh, val, val, int(S.VarFlag.ENCHANTMENT)))

        return _var_matrix(tuples)

    def _card_row_cols(
        self,
        name,
        up,
        zone,
        pos,
        *,
        count=1,
        meta=None,
        playable=False,
        cost=None,
        enchant=None,
        replay=None,
        link_row=-1,
        aux=-1,
        sel_count=0,
        just_upgraded_from=None,
        card_tt=None,
        has_hittable=True,
    ):
        cid = self.id("card", name)
        levels = self.assets.cards.get(str(cid), [{}])
        up_i = int(up)
        info = levels[min(up_i, len(levels) - 1)]
        meta = meta or {}

        costs_x = bool(info.get("costs_x", False))
        star_x = bool(info.get("star_x", False))
        cflags = int(costs_x) | (S.CostFlag.STAR_X if star_x else 0)
        if just_upgraded_from is not None:
            pinfo = levels[min(int(just_upgraded_from), len(levels) - 1)]
            if not costs_x and info.get("energy_cost", -1) != pinfo.get("energy_cost", -1):
                cflags |= S.CostFlag.COST_JUST_UPGRADED
            if not star_x and info.get("star_cost", -1) != pinfo.get("star_cost", -1):
                cflags |= S.CostFlag.STAR_JUST_UPGRADED
        if meta.get("cost_just_upgraded"):
            cflags |= S.CostFlag.COST_JUST_UPGRADED

        eid_name = meta.get("enchant_id") or (enchant[0] if enchant else None)
        enc_active = bool(eid_name and not meta.get("enchant_disabled"))
        enc_u = normalized(eid_name) if enc_active else ""

        cat_kw_bits = sum(
            1 << bit
            for bit in {self.id("enum:CardKeyword", k) - 3 for k in info.get("keywords", [])}
            if 0 <= bit < S.N_KEYWORD_BITS
        )
        if "kw_mask" in meta:
            kw_bits = int(meta["kw_mask"]) | (cat_kw_bits & (1 << 6))
        else:
            kw_bits = cat_kw_bits
            if enc_u == "TEZCATARASEMBER":
                kw_bits |= (1 << 6)
            elif enc_u == "GOOPY":
                kw_bits |= (1 << 0)
            elif enc_u == "ROYALLYAPPROVED":
                kw_bits |= (1 << 2) | (1 << 4)
            elif enc_u == "SOULSPOWER":
                kw_bits &= ~(1 << 0)
            elif enc_u == "STEADY":
                kw_bits |= (1 << 4)

        cat_cost = info.get("energy_cost", -1)
        base_cost = meta.get("base_cost", cat_cost)
        if "effective_cost" in meta:
            eff_cost = meta["effective_cost"]
        else:
            eff_cost = cat_cost if cost is None else cost
            if enc_u == "TEZCATARASEMBER" and not costs_x and cat_cost >= 0:
                eff_cost = 0
        is_unplayable = bool(kw_bits & (1 << 3)) or cat_cost < 0
        if costs_x:
            energy_cost = 0
        elif (
            (base_cost is not None and base_cost < 0)
            or cat_cost < 0
            or eff_cost is None
            or eff_cost < 0
        ):
            energy_cost = -1
        else:
            energy_cost = int(eff_cost)

        cat_star = info.get("star_cost", -1)
        base_star = meta.get("base_star_cost", cat_star)
        eff_star = meta.get("effective_star_cost", cat_star)
        if star_x:
            star_cost = 0
            cflags |= S.CostFlag.STAR_VISIBLE
        elif eff_star is not None and eff_star >= 0:
            star_cost = int(eff_star)
            cflags |= S.CostFlag.STAR_VISIBLE
        else:
            star_cost = -1

        eid = self.id("enchantment", eid_name) if eid_name else 0
        if eid > 0:
            raw_eamt = meta.get("enchant_amount", -1)
            eamt = int(raw_eamt) if (raw_eamt is not None and int(raw_eamt) >= 0) else (enchant[1] if enchant else 1)
            estatus = self.id(
                "enum:EnchantmentStatus",
                "Disabled" if meta.get("enchant_disabled") else "Normal",
            )
        else:
            eamt = -1
            estatus = 0

        aff_name = meta.get("affliction_id")
        aff_id = self.id("affliction", aff_name) if aff_name else 0
        aff_amt = int(meta.get("affliction_amount", 0)) if aff_id > 0 else 0
        rep = int(meta.get("replay_count", replay if replay is not None else 0))
        if eid > 1 and rep == 0 and "replay_count" not in meta and replay is None:
            enc_cats = self.assets.vocab.categories["enchantment"].entries
            if eid < len(enc_cats) and enc_cats[eid] == "GLAM":
                rep = 1
            elif eid < len(enc_cats) and enc_cats[eid] == "SPIRAL":
                rep = max(1, eamt)

        e_color = s_color = h_flags = u_reason = 0
        if zone == S.Zone.HAND:
            c_energy = self.c.get("energy", 0)
            c_stars = self.c.get("stars", 0)
            eff_playable = playable
            eff_card_tt = "AnyEnemy" if (meta.get("tinker_type") == 1) else card_tt
            no_foe_target = (eff_card_tt == "AnyEnemy" and not has_hittable)
            blocked_hook = bool(meta.get("blocked_by_hook"))
            if (self.kind == S.Kind.CARD_SELECT and self.ooc_select_kind == "CombatChoice") or (
                not eff_playable and no_foe_target
            ):
                eff_playable = (
                    (not is_unplayable)
                    and (costs_x or energy_cost <= c_energy)
                    and (star_x or star_cost <= c_stars)
                    and (not blocked_hook)
                    and (not meta.get("blocked_by_card_gate"))
                )
            if not eff_playable:
                if is_unplayable:
                    u_reason |= 2
                if not costs_x and energy_cost >= 0 and energy_cost > c_energy:
                    u_reason |= 16
                if not star_x and star_cost > 0 and star_cost > c_stars:
                    u_reason |= 32
                if blocked_hook:
                    u_reason |= 4
                if self.c.get("osty_missing") and (
                    (self.assets.c_card_high_five > 0 and cid == self.assets.c_card_high_five)
                    or (
                        u_reason == 0
                        and (
                            meta.get("is_osty_attack")
                            or (self.assets.c_card_sacrifice > 0 and cid == self.assets.c_card_sacrifice)
                        )
                    )
                ):
                    u_reason |= 8
                if u_reason == 0:
                    u_reason = 8
            h_flags = (
                (S.HandFlag.CAN_PLAY if eff_playable else 0)
                | (S.HandFlag.GLOW_GOLD if meta.get("glow_gold") else 0)
                | (S.HandFlag.GLOW_RED if meta.get("glow_red") else 0)
                | (
                    S.HandFlag.UNPLAYABLE_ICON
                    if (not eff_playable and (u_reason & (16 | 32)) == 0)
                    else 0
                )
            )
            if u_reason & 16:
                ec_name = "InsufficientResources"
            elif meta.get("energy_hook_color"):
                ec_name = meta["energy_hook_color"]
            elif not costs_x and base_cost >= 0 and energy_cost >= 0 and energy_cost < base_cost:
                ec_name = "Decreased"
            elif not costs_x and base_cost >= 0 and energy_cost > base_cost:
                ec_name = "Increased"
            else:
                ec_name = "Unmodified"
            if u_reason & 32:
                sc_name = "InsufficientResources"
            elif not star_x and base_star >= 0 and star_cost >= 0 and star_cost < base_star:
                sc_name = "Decreased"
            elif not star_x and base_star >= 0 and star_cost > base_star:
                sc_name = "Increased"
            elif not star_x and base_star < 0 and star_cost < 0 and (
                meta.get("temp_star_cost_set") or meta.get("star_hook_zero")
            ):
                sc_name = "Increased"
            else:
                sc_name = "Unmodified"
            e_color = self.id("enum:CardCostColor", ec_name)
            s_color = self.id("enum:CardCostColor", sc_name)

        return dict(
            card_id=cid,
            upgrade_level=up_i,
            zone=zone,
            pos=pos,
            count=count,
            energy_cost=energy_cost,
            cost_flags=cflags,
            energy_cost_color=e_color,
            star_cost=star_cost,
            star_cost_color=s_color,
            keyword_bits=kw_bits,
            enchant_id=eid,
            enchant_amount=eamt,
            enchant_status=estatus,
            affliction_id=aff_id,
            affliction_amount=aff_amt,
            replay_count=rep,
            hand_flags=h_flags,
            unplayable_reason=u_reason,
            link_row=link_row,
            aux=aux if zone in (S.Zone.CHOICE, S.Zone.OFFER) else -1,
            sel_count=sel_count,
        )

    def _emit_card(
        self,
        name,
        up,
        zone,
        pos,
        *,
        count=1,
        meta=None,
        playable=False,
        cost=None,
        enchant=None,
        replay=None,
        link_row=-1,
        aux=-1,
        sel_count=0,
        combat_vars=None,
        calc_value=None,
        target_dmg=None,
        just_upgraded_from=None,
        allowed_target_slots=None,
        card_tt=None,
        has_hittable=True,
    ):
        cols = self._card_row_cols(
            name,
            up,
            zone,
            pos,
            count=count,
            meta=meta,
            playable=playable,
            cost=cost,
            enchant=enchant,
            replay=replay,
            link_row=link_row,
            aux=aux,
            sel_count=sel_count,
            just_upgraded_from=just_upgraded_from,
            card_tt=card_tt,
            has_hittable=has_hittable,
        )
        row = self.add(T.CARDS, **cols)
        vmat = self._card_vars_matrix(
            cols["card_id"],
            up,
            combat_vars=combat_vars,
            calc_value=calc_value,
            target_dmg=target_dmg,
            just_upgraded_from=just_upgraded_from,
            meta=meta,
            enchant_id=cols["enchant_id"],
            enchant_amount=cols["enchant_amount"],
            allowed_target_slots=allowed_target_slots,
            is_enchant_preview=(zone == S.Zone.PREVIEW and just_upgraded_from is None),
            zone=zone,
        )
        if vmat is not None:
            self.b.attach_vars(T.CARDS, row, vmat)
        self._record_single_card_row_extra(row, zone, meta)
        return row

    def _record_single_card_row_extra(self, row, zone, meta):
        if not meta:
            return
        if meta.get("tinker_type"):
            self.pub_card_row_extra_rows.append(
                [
                    row,
                    0,
                    int(meta["tinker_type"]),
                    int(meta.get("tinker_rider", 0)),
                    1,
                    int(S.PubCardRowExtraFlag.IS_MAD_SCIENCE),
                ]
            )
        elif (
            self.c
            and zone in (S.Zone.DRAW, S.Zone.DISCARD, S.Zone.EXHAUST, S.Zone.CHOICE)
            and meta.get("returns_next_turn")
        ):
            self.pub_card_row_extra_rows.append(
                [row, 1, 0, 0, 0, int(S.PubCardRowExtraFlag.HAS_RETURNS_NEXT_TURN)]
            )

    def _build_pub_card_meta_row(self, owner_table, owner_row, role, card_info, count=1):
        cname = card_info.get("card") if isinstance(card_info, dict) else None
        if not cname:
            return None
        cid = self.id("card", cname)
        if cid <= 1:
            return None
        upg = max(0, int(card_info.get("upgraded", 0)))
        levels = self.assets.cards.get(str(cid), [{}])
        info = levels[min(upg, len(levels) - 1)]
        c_vars = info.get("vars") or {}
        eid_name = card_info.get("enchant_id")
        eid = self.id("enchantment", eid_name) if eid_name else 0
        eamt = -1
        fl = 0
        if eid > 1:
            einfo = self.assets.enchantments.get(str(eid), {})
            show_amt = bool(einfo.get("show_amount"))
            raw_amt = int(card_info.get("enchant_amount", -1))
            if show_amt or raw_amt > 0:
                eamt = raw_amt
            if show_amt:
                fl |= int(S.PubCardMetaFlag.ENCHANT_SHOW_AMOUNT)
        else:
            eid = 0
        costs_x = bool(info.get("costs_x", False))
        star_x = bool(info.get("star_x", False))
        if costs_x:
            fl |= int(S.PubCardMetaFlag.COSTS_X)
            energy_cost = -1
        else:
            cat_cost = info.get("energy_cost", -1)
            base_cost = card_info.get("base_cost", cat_cost)
            eff_cost = card_info.get("energy_cost", cat_cost)
            if base_cost is None or int(base_cost) < 0 or cat_cost < 0 or eff_cost is None or int(eff_cost) < 0:
                energy_cost = -1
            else:
                energy_cost = max(0, int(eff_cost))
        if star_x:
            fl |= int(S.PubCardMetaFlag.STAR_X)
        if card_info.get("is_auto_play"):
            fl |= int(S.PubCardMetaFlag.IS_AUTO_PLAY)
        has_exhaust = card_info.get("has_exhaust")
        if has_exhaust is None:
            has_exhaust = "Exhaust" in (info.get("keywords") or ())
        if has_exhaust:
            fl |= int(S.PubCardMetaFlag.HAS_EXHAUST)
        base_dmg = -1
        if "Damage" in c_vars:
            if "base_damage" in card_info:
                base_dmg = max(0, int(card_info["base_damage"]))
            elif isinstance(c_vars["Damage"].get("base"), (int, float)):
                base_dmg = max(0, int(c_vars["Damage"]["base"]))
        base_blk = -1
        if "Block" in c_vars:
            if "base_block" in card_info:
                base_blk = max(0, int(card_info["base_block"]))
            elif isinstance(c_vars["Block"].get("base"), (int, float)):
                base_blk = max(0, int(c_vars["Block"]["base"]))
        replay_cnt = max(0, int(card_info.get("replay_count", 0)))
        return [
            int(owner_table),
            int(owner_row),
            int(role),
            cid,
            upg,
            eid,
            eamt,
            energy_cost,
            base_dmg,
            base_blk,
            replay_cnt,
            fl,
            int(count),
        ]

    def _build_pile_card(self, item, zone, pos):
        if isinstance(item, dict):
            name = item["card"]
            up = item["upgraded"]
            meta = item
            enchant = None
            replay = None
        elif len(item) == 5:
            name, up, eid, eamt, replay = item
            meta = None
            enchant = (eid, eamt) if eid else None
        else:
            name, up, *_ = item
            meta = None
            enchant = None
            replay = None
        cols = self._card_row_cols(
            name, up, zone, pos, count=1, meta=meta, enchant=enchant, replay=replay
        )
        col_map = S.COLUMN_INDEX[T.CARDS]
        row = DEFAULT_ROWS[T.CARDS].copy()
        for field, val in cols.items():
            row[col_map[field]] = val
        vmat = self._card_vars_matrix(
            cols["card_id"],
            up,
            meta=meta,
            calc_value=meta.get("calc_value") if meta else None,
            enchant_id=cols["enchant_id"],
            enchant_amount=cols["enchant_amount"],
            zone=zone,
        )
        return cols, vmat, meta, card_content_key(row, vmat)

    def _emit_pile_ordered(self, entries, zone, indices=None):
        if not entries:
            return
        zone_map = self.pile_key_rows.setdefault(int(zone), {})
        pairs = ((i, entries[i]) for i in indices) if indices is not None else enumerate(entries)
        for pos, item in pairs:
            cols, vmat, meta, ckey = self._build_pile_card(item, zone, pos)
            pr = self.add(T.CARDS, **cols)
            if vmat is not None:
                self.b.attach_vars(T.CARDS, pr, vmat)
            self._record_single_card_row_extra(pr, zone, meta)
            zone_map.setdefault(ckey, pr)

    def _pile_detailed(self, entries, zone):
        if not entries:
            return
        groups = {}
        for item in entries:
            cols, vmat, meta, ckey = self._build_pile_card(item, zone, -1)
            groups.setdefault(ckey, []).append((cols, vmat, meta))

        zone_map = self.pile_key_rows.setdefault(int(zone), {})
        check_ret = bool(self.c and zone in (S.Zone.DRAW, S.Zone.DISCARD, S.Zone.EXHAUST))
        for ckey in sorted(groups):
            members = groups[ckey]
            rep_cols, rep_vmat, _ = members[0]
            rep_cols["count"] = len(members)
            pr = self.add(T.CARDS, **rep_cols)
            if rep_vmat is not None:
                self.b.attach_vars(T.CARDS, pr, rep_vmat)
            if check_ret:
                ret_cnt = sum(1 for _, _, m in members if m and m.get("returns_next_turn"))
                if ret_cnt > 0:
                    self.pub_card_row_extra_rows.append(
                        [pr, ret_cnt, 0, 0, 0, int(S.PubCardRowExtraFlag.HAS_RETURNS_NEXT_TURN)]
                    )
            ms_counts = Counter(
                (int(m["tinker_type"]), int(m.get("tinker_rider", 0)))
                for _, _, m in members
                if m and m.get("tinker_type")
            )
            for (tt_m, tr_m), mcnt in sorted(ms_counts.items()):
                self.pub_card_row_extra_rows.append(
                    [pr, 0, tt_m, tr_m, mcnt, int(S.PubCardRowExtraFlag.IS_MAD_SCIENCE)]
                )
            zone_map.setdefault(ckey, pr)

    def _draw_pile_known(self, entries, known_top, known_bottom):
        if not entries:
            return
        n = len(entries)
        t = min(max(0, int(known_top or 0)), n)
        b = min(max(0, int(known_bottom or 0)), n - t)
        if t == 0 and b == 0:
            self._pile_detailed(entries, S.Zone.DRAW)
            return
        if t > 0:
            self._emit_pile_ordered(entries, S.Zone.DRAW, range(0, t))
        if b > 0:
            self._emit_pile_ordered(entries, S.Zone.DRAW, range(n - b, n))
        if n - t - b > 0:
            self._pile_detailed(entries[t : n - b], S.Zone.DRAW)

    def _emit_dedup_choice(self, items, upgrade_preview=False, *, src_zone=None):
        """Group identical Zone.CHOICE (pos=-1) card items, emit them strictly sorted, and populate choice_action_rows."""
        if not items:
            return
        col_map = S.COLUMN_INDEX[T.CARDS]
        src_map = self.pile_key_rows.get(int(src_zone), {}) if src_zone is not None else {}
        groups = {}
        for item in items:
            cols = self._card_row_cols(
                item["card"],
                item["upgraded"],
                S.Zone.CHOICE,
                -1,
                count=1,
                meta=item.get("meta"),
                enchant=item.get("enchant"),
                replay=item.get("replay"),
                link_row=item.get("link_row", -1),
                aux=item["aux"],
                sel_count=0,
            )
            row = DEFAULT_ROWS[T.CARDS].copy()
            for field, val in cols.items():
                row[col_map[field]] = val
            vmat = self._card_vars_matrix(
                cols["card_id"],
                item["upgraded"],
                meta=item.get("meta"),
                calc_value=(item.get("meta") or {}).get("calc_value"),
                enchant_id=cols["enchant_id"],
                enchant_amount=cols["enchant_amount"],
                zone=S.Zone.CHOICE,
            )
            if cols["link_row"] < 0 and src_zone is not None:
                src_row = row.copy()
                src_row[col_map["zone"]] = int(src_zone)
                src_row[col_map["aux"]] = -1
                cols["link_row"] = src_map.get(card_content_key(src_row, vmat), -1)
            ckey = card_content_key(row, vmat)
            groups.setdefault(ckey, []).append((cols, vmat, item))

        emit_order = []
        for ckey in sorted(groups):
            members = groups[ckey]
            rep_cols, rep_vmat, rep_item = members[0]
            rep_cols["count"] = len(members)
            rep_cols["sel_count"] = sum(1 for _, _, it in members if it.get("picked"))
            cr = self.add(T.CARDS, **rep_cols)
            if rep_vmat is not None:
                self.b.attach_vars(T.CARDS, cr, rep_vmat)
            if self.c:
                ret_cnt = sum(1 for _, _, it in members if (it.get("meta") or {}).get("returns_next_turn"))
                if ret_cnt > 0:
                    self.pub_card_row_extra_rows.append(
                        [cr, ret_cnt, 0, 0, 0, int(S.PubCardRowExtraFlag.HAS_RETURNS_NEXT_TURN)]
                    )
            ms_ch_counts = Counter(
                (int(m["tinker_type"]), int(m.get("tinker_rider", 0)))
                for _, _, it in members
                for m in (it.get("meta"),)
                if m and m.get("tinker_type")
            )
            for (tt_m, tr_m), mcnt in sorted(ms_ch_counts.items()):
                self.pub_card_row_extra_rows.append(
                    [cr, 0, tt_m, tr_m, mcnt, int(S.PubCardRowExtraFlag.IS_MAD_SCIENCE)]
                )
            act_idx = next(
                (it["action_idx"] for _, _, it in members if not it.get("picked") and it.get("action_idx") is not None),
                None,
            )
            if act_idx is not None:
                self.choice_action_rows.append((cr, act_idx))
            emit_order.append((cr, rep_item, rep_cols["card_id"]))

        if upgrade_preview and (self.cmd.flags & S.ResetFlag.UPGRADE_PREVIEWS):
            self._emit_upgrade_previews(emit_order)
        elif (
            self.ooc_select_kind == "EnchantDeckCard"
            and (self.cmd.flags & S.ResetFlag.UPGRADE_PREVIEWS)
        ):
            if self.virtual_enchant_state is not None:
                self._emit_enchant_previews(emit_order, self.virtual_enchant_state["enchant"])
            else:
                pe = (self.s.get("deck_select") or {}).get("pending_enchant")
                if pe:
                    self._emit_enchant_previews(emit_order, (pe[0], int(pe[1])))
        elif (
            self.ooc_select_kind == "TransformDeckCard"
            and (self.s.get("deck_select") or {}).get("claws_open")
            and (self.cmd.flags & S.ResetFlag.UPGRADE_PREVIEWS)
        ):
            any_claws_preview = False
            for cr, _item, _cid in emit_order:
                up_m = int(_item.get("upgraded", 0))
                item_enc = _item.get("enchant")
                maul_enc = None
                if item_enc and item_enc[0]:
                    enc_norm = normalized(item_enc[0])
                    if enc_norm not in ("IMBUED", "NIMBLE", "SAVVY", "SLITHER", "SPIRAL"):
                        maul_enc = item_enc
                self._emit_card(
                    "MAUL",
                    up_m,
                    S.Zone.PREVIEW,
                    -1,
                    count=1,
                    enchant=maul_enc,
                    link_row=cr,
                    aux=-1,
                    just_upgraded_from=(up_m - 1) if up_m > 0 else None,
                )
                any_claws_preview = True
            if any_claws_preview:
                self.b.flags |= S.FrameFlag.UPGRADE_PREVIEW
                self.g[G.SEL_FLAGS] |= S.SelFlag.UPGRADE_PREVIEW

    def _emit_enchant_previews(self, choice_entries, enchant_pair):
        eid_name, eamt = enchant_pair
        norm_eid = normalized(eid_name) if eid_name else ""
        rep_bonus = 1 if norm_eid == "GLAM" else (max(1, int(eamt)) if norm_eid == "SPIRAL" else 0)
        for cr, item, _cid in choice_entries:
            imeta = item.get("meta")
            irep = item.get("replay")
            if rep_bonus > 0:
                base_rep = int((imeta or {}).get("replay_count", irep if irep is not None else 0))
                imeta = dict(imeta) if imeta else {}
                imeta["replay_count"] = base_rep + rep_bonus
                irep = base_rep + rep_bonus
            self._emit_card(
                item["card"],
                int(item["upgraded"]),
                S.Zone.PREVIEW,
                -1,
                count=1,
                meta=imeta,
                enchant=(eid_name, eamt),
                replay=irep,
                link_row=cr,
                aux=-1,
            )
        if choice_entries:
            self.b.flags |= S.FrameFlag.UPGRADE_PREVIEW
            self.g[G.SEL_FLAGS] |= S.SelFlag.UPGRADE_PREVIEW

    def _emit_upgrade_previews(self, choice_entries):
        any_preview = False
        for cr, item, cid in choice_entries:
            up = int(item["upgraded"])
            levels = self.assets.cards.get(str(cid), [{}])
            is_dingy = (self.assets.c_card_dingy_dagger > 0 and cid == self.assets.c_card_dingy_dagger)
            if not is_dingy and up + 1 >= len(levels):
                continue
            upg_meta = item.get("upgrade_meta")
            item_meta = item.get("meta")
            if upg_meta is not None:
                prev_meta = upg_meta
            elif item_meta:
                pm = {
                    k: item_meta[k]
                    for k in ("tinker_type", "tinker_rider", "combats_left", "rooms_left", "disintegration_power", "cost_just_upgraded", "show_off_extra_aim")
                    if k in item_meta
                }
                cur_vars = levels[min(up, len(levels) - 1)].get("vars") or {}
                nxt_vars = levels[min(up + 1, len(levels) - 1)].get("vars") or {}
                if not is_dingy and "base_damage" in item_meta:
                    cur_cat_d = (cur_vars.get("Damage") or cur_vars.get("OstyDamage") or {}).get("base")
                    nxt_cat_d = (nxt_vars.get("Damage") or nxt_vars.get("OstyDamage") or {}).get("base")
                    if isinstance(cur_cat_d, (int, float)) and int(item_meta["base_damage"]) != int(cur_cat_d):
                        delta_d = (int(nxt_cat_d) - int(cur_cat_d)) if isinstance(nxt_cat_d, (int, float)) else 0
                        pm["base_damage"] = int(item_meta["base_damage"]) + delta_d
                if "base_block" in item_meta:
                    cur_cat_b = (cur_vars.get("Block") or {}).get("base")
                    nxt_cat_b = (nxt_vars.get("Block") or {}).get("base")
                    if isinstance(cur_cat_b, (int, float)) and int(item_meta["base_block"]) != int(cur_cat_b):
                        delta_b = (int(nxt_cat_b) - int(cur_cat_b)) if isinstance(nxt_cat_b, (int, float)) else 0
                        pm["base_block"] = int(item_meta["base_block"]) + delta_b
                prev_meta = pm or None
            else:
                prev_meta = None
            self._emit_card(
                item["card"],
                up + 1,
                S.Zone.PREVIEW,
                -1,
                count=1,
                meta=prev_meta,
                calc_value=(prev_meta or {}).get("calc_value"),
                enchant=item.get("enchant"),
                replay=item.get("replay"),
                link_row=cr,
                aux=-1,
                just_upgraded_from=up,
            )
            any_preview = True
        if any_preview:
            self.b.flags |= S.FrameFlag.UPGRADE_PREVIEW
            self.g[G.SEL_FLAGS] |= S.SelFlag.UPGRADE_PREVIEW

    def build_frame(self, terminal):
        s, c, g, cmd, actions = self.s, self.c, self.g, self.cmd, self.actions
        kind, sub, self.ooc_select_kind = self._classify_screen(terminal)
        self.kind, self.sub = kind, sub

        g[G.KIND], g[G.KIND_SUB], g[G.N_SEATS] = kind, sub, 1
        g[G.VIEW_MODE], g[G.VIEW_SEAT], g[G.SEAT_SCREEN0] = cmd.view_mode, cmd.view_seat, 0
        g[G.ASCENSION], g[G.GAME_MODE] = cmd.ascension, self.id("enum:GameMode", "Standard")
        g[G.ACT_ID], g[G.ACT_INDEX] = self.id("act", s["act_id"]), s["act_index"] - 1
        act_fl = s.get("act_floor_c", max(1, s["act_floor"]))
        g[G.ACT_FLOOR] = act_fl + 1 if self.virtual_architect is not None else act_fl
        g[G.TOTAL_FLOOR] = s.get("game_floor", s["total_floor"])
        g[G.MAP_ROWS] = s.get("map_rows", 0)
        room = s.get("current_room") or {}
        pending_ancient = bool(s.get("pending_ancient_entry"))
        coord = (-1, -1) if pending_ancient else (room.get("map_coord") or s.get("map_start_coord") or (-1, -1))
        g[G.CUR_ROW], g[G.CUR_COL] = coord
        if self.virtual_architect is not None:
            rtype = "Event"
        elif pending_ancient:
            rtype = "Map"
        elif self.room_type_override:
            rtype = self.room_type_override
        elif room.get("room_type"):
            rtype = room.get("room_type")
        else:
            rtype = "Event"
        g[G.ROOM_TYPE] = self.id("enum:RoomType", rtype)
        g[G.BOSS_ENCOUNTER] = self.id("encounter", s.get("boss_encounter"))
        g[G.SECOND_BOSS_ENCOUNTER] = self.id("encounter", s.get("second_boss_encounter"))
        g[G.ANCIENT_EVENT] = self.id("event", s.get("ancient_event"))
        if self.virtual_architect is not None:
            g[G.EVENT_ID] = self.id("event", "THE_ARCHITECT")
            g[G.EVENT_FLAGS] = 0
            g[G.EVENT_PAGE_KEY] = self.id("event_page", "PROCEED.description")
        elif self.virtual_event_proceed is not None:
            ev_id = self.id("event", self.virtual_event_proceed.get("event"))
            g[G.EVENT_ID] = ev_id
            ev_info = self.assets.events.get(str(ev_id), {})
            g[G.EVENT_FLAGS] = (
                (S.EventFlag.SHARED if ev_info.get("is_shared") else 0)
                | (S.EventFlag.ANCIENT if ev_info.get("is_ancient") else 0)
                | S.EventFlag.FINISHED
            )
            ev_vocab = self.assets.vocab.name("event", ev_id) if ev_id > 1 else ""
            opt_suf = self.virtual_event_proceed.get("opt_suffix") or ""
            if ev_vocab == "DOLL_ROOM":
                opt_suf = {
                    "DOLL_DAUGHTER": "DAUGHTER_OF_WIND",
                    "DOLL_FABLE": "FABLE",
                    "DOLL_MR_STRUGGLES": "MR_STRUGGLES",
                    "DOLL_STRUGGLES": "MR_STRUGGLES",
                }.get(opt_suf, opt_suf[5:] if opt_suf.startswith("DOLL_") else opt_suf)
            elif ev_vocab == "COLOSSAL_FLOWER":
                if opt_suf.startswith("REACH_DEEPER"):
                    opt_suf = "POLLINOUS_CORE"
                elif opt_suf.startswith("EXTRACT_CURRENT_PRIZE"):
                    opt_suf = "EXTRACT_CURRENT_PRIZE"
            opt_key = f"{ev_vocab}.pages.{opt_suf}.description" if (ev_vocab and opt_suf) else ""
            done_opt_key = f"{ev_vocab}.pages.DONE.options.{opt_suf}.description" if (ev_vocab and opt_suf) else ""
            done_key = f"{ev_vocab}.pages.DONE.description" if ev_vocab else ""
            fin_key = f"{ev_vocab}.pages.FINISH.description" if ev_vocab else ""
            if ev_vocab == "TRIAL" and opt_suf in ("GUILTY", "INNOCENT") and self.assets.has("event_page", "TRIAL.trialResult"):
                g[G.EVENT_PAGE_KEY] = self.id("event_page", "TRIAL.trialResult")
            elif ev_vocab == "CRYSTAL_SPHERE" and fin_key and self.assets.has("event_page", fin_key):
                g[G.EVENT_PAGE_KEY] = self.id("event_page", fin_key)
            elif ev_vocab == "BATTLEWORN_DUMMY":
                bw_suf = opt_suf if opt_suf in ("VICTORY", "DEFEAT") else "VICTORY"
                bw_key = f"BATTLEWORN_DUMMY.pages.{bw_suf}.description"
                g[G.EVENT_PAGE_KEY] = self.id("event_page", bw_key) if self.assets.has("event_page", bw_key) else 0
            elif ev_vocab == "WELCOME_TO_WONGOS" and self.assets.has("event_page", "WELCOME_TO_WONGOS.pages.AFTER_BUY.description"):
                g[G.EVENT_PAGE_KEY] = self.id("event_page", "WELCOME_TO_WONGOS.pages.AFTER_BUY.description")
            elif opt_key and self.assets.has("event_page", opt_key):
                g[G.EVENT_PAGE_KEY] = self.id("event_page", opt_key)
            elif done_opt_key and self.assets.has("event_page", done_opt_key):
                g[G.EVENT_PAGE_KEY] = self.id("event_page", done_opt_key)
            elif done_key and self.assets.has("event_page", done_key):
                g[G.EVENT_PAGE_KEY] = self.id("event_page", done_key)
            elif fin_key and self.assets.has("event_page", fin_key):
                g[G.EVENT_PAGE_KEY] = self.id("event_page", fin_key)
            else:
                g[G.EVENT_PAGE_KEY] = 0
        else:
            ev_name = s.get("ancient_event") if s["phase"] == "BossRelic" else s.get("current_event")
            g[G.EVENT_ID] = self.id("event", ev_name) if kind == S.Kind.EVENT else 0
            if kind == S.Kind.EVENT:
                ev_id = g[G.EVENT_ID]
                ev_info = self.assets.events.get(str(ev_id), {})
                g[G.EVENT_FLAGS] = (
                    (S.EventFlag.SHARED if ev_info.get("is_shared") else 0)
                    | (S.EventFlag.ANCIENT if ev_info.get("is_ancient") else 0)
                )
                g[G.EVENT_PAGE_KEY] = self._infer_event_page_id(ev_id)
            elif kind == S.Kind.TREASURE:
                g[G.TREASURE_PHASE] = sub

        g[G.IN_COMBAT], g[G.COMBAT_ROUND] = bool(c), c.get("round", 0)
        if c:
            g[G.COMBAT_SIDE] = self.id("enum:CombatSide", c.get("combat_side", "Player"))
            g[G.PLAYER_PHASE] = self.id("enum:PlayerTurnPhase", c.get("player_phase", "Play"))

        hp = c.get("player_hp", s["hp"])
        max_hp = c.get("player_max_hp", s["max_hp"])
        block = c.get("player_block", 0)
        g[G.PLAYERS_ALIVE] = int(hp > 0)
        if cmd.view_mode == S.ViewMode.TEAM:
            self.b.flags |= S.FrameFlag.TEAM_VIEW

        # Setup CARD_SELECT global prompt & min/max/flags
        if kind == S.Kind.CARD_SELECT:
            self._setup_card_select_globals()

        # SEATS
        arrows = c.get("fool_arrows", []) if c else []
        self.add(
            T.SEATS,
            character_id=cmd.characters[0],
            private_visible=1,
            alive=hp > 0,
            hp=hp,
            max_hp=max_hp,
            block=block,
            gold=s["gold"],
            potion_slots=s["potion_slots"],
            energy=c["energy"] if c else -1,
            max_energy=c["max_energy"] if c else 3,
            stars=c.get("stars", 0) if c else 0,
            orb_capacity=c.get("orb_capacity", 0) if c else 0,
            hand_count=len(c.get("hand", [])) if c else 0,
            draw_count=c.get("draw_count", 0) if c else 0,
            discard_count=c.get("discard_count", 0) if c else 0,
            exhaust_count=c.get("exhaust_count", 0) if c else 0,
            deck_count=max(0, len(s["deck"]) - (int(c.get("active_swipe_stolen_count", 0)) if c else 0)),
            turn_number=c.get("turn_number", c.get("round", 0)) if c else 0,
            creature_row=0 if c else -1,
            arrow_slots=len(arrows),
            arrows_available=sum(1 for st in arrows if st == "Retrieved"),
            melody_bits=(c.get("melody_bits", 0) if (c and self.assets.vocab.name("character", cmd.characters[0]) == "FOOL") else 0),
            cards_played_turn=c.get("cards_played_turn", 0) if c else 0,
            attacks_played_turn=c.get("attacks_played_turn", 0) if c else 0,
            skills_played_turn=c.get("skills_played_turn", 0) if c else 0,
            powers_played_turn=c.get("powers_played_turn", 0) if c else 0,
            cards_drawn_turn=c.get("cards_drawn_this_turn", self.cards_drawn_turn) if c else 0,
            energy_spent_turn=c.get("energy_spent_turn", 0) if c else 0,
            stars_gained_turn=(0 if c.get("combat_side") == "Enemy" else c.get("stars_gained_turn", 0)) if c else 0,
            hp_loss_events_combat=c.get("hp_loss_events_combat", 0) if c else 0,
            ready_to_end_turn=int(bool(c.get("ready_to_end_turn"))) if c else 0,
        )

        # CREATURES (+ POWERS, INTENTS, FORECAST)
        fc_rows = []
        if c:
            player_row = self._add_creature_row(
                S.CreatureKind.PLAYER,
                0,
                cmd.characters[0],
                hp,
                max_hp,
                block,
                hp > 0,
                poison_next=c.get("player_poison_next_turn", 0),
            )
            pets = c.get("pets")
            if pets is None:
                legacy_pet = c.get("pet")
                pets = (
                    [dict(legacy_pet, species="OSTY", alive=legacy_pet["hp"] > 0, is_osty=True)]
                    if legacy_pet
                    else []
                )
            pet_rows = []
            for pi, pet in enumerate(pets):
                prow = self._add_creature_row(
                    S.CreatureKind.PET,
                    1 + pi,
                    self.id("monster", pet["species"]),
                    pet["hp"],
                    pet["max_hp"],
                    pet["block"],
                    pet["alive"],
                )
                if pet.get("is_osty") or self.pet_row < 0:
                    self.pet_row = prow
                pet_rows.append((prow, pet))
            visible_enemies = [
                e for e in c["enemies"] if e["alive"] or e.get("can_revive", False)
            ]
            enc_key = _normalize_encounter_key(s.get("current_encounter") or "")
            enc_slots = _ENCOUNTER_SLOTS.get(enc_key)
            wriggler_seen = 0
            bomb_seen = 0
            egg_seen = 0
            enemy_rows = []
            for epos, e in enumerate(visible_enemies):
                es = e.get("enemy_slot")
                if es is None and enc_slots and len(c["enemies"]) == len(enc_slots):
                    es = e["slot"]
                slot_name = None
                if enc_slots and es is not None:
                    es_i = int(es)
                    if 0 <= es_i < len(enc_slots):
                        slot_name = enc_slots[es_i]
                elif enc_slots:
                    sp_norm = normalized(e.get("species") or "")
                    if "WRIGGLER" in sp_norm:
                        wriggler_seen += 1
                        cand_s = f"wriggler{wriggler_seen}"
                        if cand_s in enc_slots:
                            slot_name = cand_s
                    elif sp_norm == "GREMLINMERC" and "merc" in enc_slots:
                        slot_name = "merc"
                    elif sp_norm == "SNEAKYGREMLIN" and "sneaky" in enc_slots:
                        slot_name = "sneaky"
                    elif sp_norm == "FATGREMLIN" and "fat" in enc_slots:
                        slot_name = "fat"
                    elif sp_norm == "PHROGPARASITE" and "phrog" in enc_slots:
                        slot_name = "phrog"
                    elif sp_norm == "LIVINGFOG" and "livingFog" in enc_slots:
                        slot_name = "livingFog"
                    elif sp_norm == "GASBOMB":
                        bomb_seen += 1
                        cand_s = f"bomb{bomb_seen}"
                        if cand_s in enc_slots:
                            slot_name = cand_s
                    elif sp_norm == "OVICOPTER" and "ovicopter" in enc_slots:
                        slot_name = "ovicopter"
                    elif sp_norm == "TOUGHEGG":
                        egg_seen += 1
                        cand_s = f"egg{egg_seen}"
                        if cand_s in enc_slots:
                            slot_name = cand_s
                    elif sp_norm == "FABRICATOR" and "fabricator" in enc_slots:
                        slot_name = "fabricator"
                    elif sp_norm == "FOGMOG" and "fogmog" in enc_slots:
                        slot_name = "fogmog"
                    elif sp_norm == "THEOBSCURA" and "obscura" in enc_slots:
                        slot_name = "obscura"
                    elif sp_norm == "ILLUSION" and "illusion" in enc_slots:
                        slot_name = "illusion"
                    elif sp_norm == "QUEEN" and "queen" in enc_slots:
                        slot_name = "queen"
                    elif sp_norm == "TORCHHEADAMALGAM" and "amalgam" in enc_slots:
                        slot_name = "amalgam"
                    elif sp_norm == "AXEBOT" and "front" in enc_slots:
                        slot_name = "front"
                slot_id = self.id("slot_name", slot_name) if slot_name else 0
                erow = self._add_creature_row(
                    S.CreatureKind.ENEMY,
                    epos,
                    self.id("monster", e["species"]),
                    e["hp"],
                    e["max_hp"],
                    e["block"],
                    e["alive"],
                    poison_next=e.get("poison_next_turn", 0),
                    hp_display=e.get("hp_display", "Normal"),
                    slot_id=slot_id,
                )
                self.foes[e["slot"]] = erow
                enemy_rows.append((erow, e))

            living_enemy_rows = [erow for erow, e in enemy_rows if e["alive"]]
            queen_vuln_art_needed = 0
            for _, e in enemy_rows:
                if e["alive"] and not e.get("intent_performed") and self.assets.monster_key(e["species"]) == "QUEEN":
                    smid = str(e.get("shown_move_id") or "")
                    if smid in ("YOU_ARE_MINE_MOVE", "YOU_ARE_MINE", "YOURE_MINE_MOVE"):
                        queen_vuln_art_needed = 3
                        break
                    if smid in ("DREAD_INITIAL_MOVE", "DREAD_INITIAL"):
                        queen_vuln_art_needed = 4
                        break
            ppw = c["player_powers"]
            player_vuln_ctx = (
                any(self.id("power", p[0]) == self.assets.c_pw_vulnerable for p in ppw),
                any(self.id("power", p[0]) == self.assets.c_pw_debilitate for p in ppw),
                any(self.id("power", p[0]) == self.assets.c_pw_intangible for p in ppw),
                sum(p[1] for p in ppw if self.id("power", p[0]) == self.assets.c_pw_artifact),
            )

            self.creature_slot_by_row = {0: None}
            for prow, pet in pet_rows:
                self.creature_slot_by_row[prow] = ("pet", prow)
            for erow, e in enemy_rows:
                self.creature_slot_by_row[erow] = ("enemy", e["slot"])
            self.creature_name_by_row = {0: self.assets.vocab.name("character", cmd.characters[0])}
            for erow, e in enemy_rows:
                self.creature_name_by_row[erow] = e.get("species") or ""

            self._attach_creature_extras(
                player_row,
                ppw,
                living_enemy_rows=living_enemy_rows,
                nightmare_cards=c.get("nightmare_cards"),
                entity_key="player",
            )
            for pi, (prow, pet) in enumerate(pet_rows):
                self._attach_creature_extras(
                    prow, pet.get("powers", []), living_enemy_rows=living_enemy_rows, entity_key=("pet", pi)
                )
            for erow, e in enemy_rows:
                hide_intents = bool(e.get("intent_performed"))
                e_intents = (
                    []
                    if hide_intents
                    else (
                        e["intents"]
                        if "intents" in e
                        else ([e["intent"]] if e.get("intent") and e["alive"] else [])
                    )
                )
                self._attach_creature_extras(
                    erow,
                    e["powers"],
                    intents=e_intents,
                    owner_name=e["species"],
                    move_id=e.get("shown_move_id"),
                    living_enemy_rows=living_enemy_rows,
                    swipe_card=e.get("swipe_stolen_card"),
                    entity_key=("enemy", e["slot"]),
                )
                if (cmd.flags & S.ResetFlag.FORECAST) and not hide_intents:
                    self._collect_enemy_forecast(
                        fc_rows,
                        erow,
                        e,
                        queen_vuln_art_needed=queen_vuln_art_needed,
                        player_vuln_ctx=player_vuln_ctx,
                    )
            for pk in list(self.power_appliers.keys()):
                if pk not in self._seen_power_keys:
                    del self.power_appliers[pk]
        else:
            self.creature_slot_by_row = {}
            self.creature_name_by_row = {}
            self.power_appliers.clear()
        if cmd.flags & S.ResetFlag.FORECAST:
            self.b.forecast = (
                np.array(fc_rows[: S.FORECAST_MAX_ROWS], dtype=np.int64)
                if fc_rows
                else np.zeros((0, S.FORECAST_N_COLS), dtype=np.int64)
            )

        # CARDS: HAND -> DRAW -> DISCARD -> EXHAUST -> DECK
        if c:
            playable = set()
            play_targets = defaultdict(set)
            for a in actions:
                if a["kind"] == "PlayCard":
                    hi = a["hand_idx"]
                    playable.add(hi)
                    if a.get("target") is not None:
                        play_targets[hi].add(a["target"])
            cre = self.b.rows(T.CREATURES)
            hittable_slots = {
                slot
                for slot, erow in self.foes.items()
                if int(cre[erow, S.CreatureCol.ALIVE]) == 1
                and int(cre[erow, S.CreatureCol.HITTABLE]) == 1
            }
            hmeta = c.get("hand_meta") or [{}] * len(c["hand"])
            htarg = c.get("hand_target_damage") or [{}] * len(c["hand"])
            has_hittable = bool(hittable_slots)
            for i, (name, up, cost) in enumerate(c["hand"]):
                m = hmeta[i]
                td = htarg[i]
                cid = self.id("card", name)
                lvs = self.assets.card_lvl_info.get(cid)
                tt = lvs[min(int(up), len(lvs) - 1)][0] if lvs else "None"
                if (
                    self.assets.c_card_shiv > 0
                    and cid == self.assets.c_card_shiv
                    and any(normalized(pw[0]).removesuffix("POWER") == "FANOFKNIVES" for pw in c.get("player_powers", ()))
                ):
                    tt = "AllEnemies"
                elif (
                    self.assets.c_card_sovereign_blade > 0
                    and cid == self.assets.c_card_sovereign_blade
                    and any(normalized(pw[0]).removesuffix("POWER") == "SEEKINGEDGE" for pw in c.get("player_powers", ()))
                ):
                    tt = "AllEnemies"
                allowed = (
                    hittable_slots
                    if tt in ("AllEnemies", "RandomEnemy")
                    else play_targets.get(i, set())
                )
                self.hand[i] = self._emit_card(
                    name,
                    up,
                    S.Zone.HAND,
                    i,
                    meta=m,
                    playable=i in playable,
                    cost=cost,
                    combat_vars=c["hand_vars"][i],
                    calc_value=m.get("calc_value"),
                    target_dmg=td,
                    allowed_target_slots=allowed,
                    card_tt=tt,
                    has_hittable=has_hittable,
                )
            draw_entries = c.get("draw_detailed") or c["draw"]
            if (cmd.flags & S.ResetFlag.KNOWN_DRAW_POSITIONS) and (
                c.get("draw_known_top", 0) > 0 or c.get("draw_known_bottom", 0) > 0
            ):
                self._draw_pile_known(
                    draw_entries,
                    c.get("draw_known_top", 0),
                    c.get("draw_known_bottom", 0),
                )
            else:
                self._pile_detailed(draw_entries, S.Zone.DRAW)
            self._pile_detailed(c.get("discard_detailed") or c["discard"], S.Zone.DISCARD)
            self._pile_detailed(c.get("exhaust_detailed") or c["exhaust"], S.Zone.EXHAUST)
            play_entries = c.get("play_detailed")
            if play_entries:
                self._emit_pile_ordered(play_entries, S.Zone.PLAY)

        if not c or (cmd.flags & S.ResetFlag.DECK_IN_COMBAT):
            self._pile_detailed(s.get("deck_meta") or s.get("deck_detailed") or s["deck"], S.Zone.DECK)
            if c:
                self.b.flags |= S.FrameFlag.DECK_IN_COMBAT

        if kind == S.Kind.CARD_SELECT:
            self._encode_choice_cards()

        # OWNED RELICS, POTIONS, ORBS, ARROWS
        rstates = s.get("relic_states") or [(r, -1, "Normal", False, False) for r in s["relics"]]
        for i, rentry in enumerate(rstates):
            name, counter, status, is_melted = rentry[:4]
            armed = bool(rentry[4]) if len(rentry) > 4 else False
            is_wax = bool(rentry[5]) if len(rentry) > 5 else False
            is_used_up = bool(rentry[6]) if len(rentry) > 6 else (status == "Disabled")
            raw_ctr = int(rentry[7]) if len(rentry) > 7 else int(counter)
            rid = self.id("relic", name)
            rflags = (
                (S.RelicFlag.MELTED if is_melted else 0)
                | (S.RelicFlag.WAX if is_wax else 0)
                | (S.RelicFlag.USED_UP if is_used_up else 0)
                | (S.RelicFlag.TRIGGER_ARMED if armed else 0)
            )
            rr = self.add(
                T.RELICS,
                zone=S.ItemZone.OWNED,
                pos=i,
                relic_id=rid,
                counter=counter,
                status=self.id("enum:RelicStatus", status),
                flags=rflags,
            )
            r_vocab = self.assets.vocab.name("relic", rid) if rid > 1 else name
            rov = None
            if r_vocab == "WUPPY" and s.get("wuppy_max_hp"):
                rov = {
                    "MaxHp": int(s["wuppy_max_hp"]),
                    "CurrentHp": max(0, raw_ctr) if (raw_ctr >= 0 or is_used_up) else int(s["wuppy_max_hp"]),
                }
            elif r_vocab in ("BONE_TEA", "EMBER_TEA"):
                rov = {"Combats": 0 if is_used_up else max(0, raw_ctr)}
            elif r_vocab == "WINGED_BOOTS":
                rov = {"Rooms": 0 if is_used_up else max(0, raw_ctr)}
            self._model_vars(T.RELICS, rr, self.assets.relics, rid, overrides=rov)
            if (self.cmd.flags & S.ResetFlag.STRUCTURED_REFS) and r_vocab == "SEA_GLASS":
                sg_ch = s.get("sea_glass_character")
                sg_cid = self.id("character", sg_ch) if sg_ch else 0
                if sg_cid > 1:
                    self.struct_refs.append((
                        int(T.RELICS), rr, int(S.StructRefRole.RELIC_CHARACTER),
                        sg_cid, 0, 0, 1,
                    ))
            if self.cmd.flags & S.ResetFlag.PUBLIC_INPUTS_V2:
                if r_vocab == "HISTORY_COURSE" and self.c and self.c.get("history_course_attack"):
                    pm_row = self._build_pub_card_meta_row(
                        T.RELICS, rr, int(S.PubCardMetaRole.HISTORY_COURSE_ATTACK), self.c["history_course_attack"], count=1
                    )
                    if pm_row is not None:
                        self.pub_card_meta_rows.append(pm_row)
                elif r_vocab == "PAELS_TOOTH" and s.get("paels_tooth_stored"):
                    pt_counts = Counter()
                    pt_sr_counts = Counter()
                    for pt_c, pt_u, pt_eid, pt_eamt in s["paels_tooth_stored"]:
                        pt_cid = self.id("card", pt_c)
                        if pt_cid <= 1:
                            continue
                        pt_ench_id = self.id("enchantment", pt_eid) if pt_eid else 0
                        pt_fl = 0
                        pt_ea = -1
                        if pt_ench_id > 1:
                            if pt_eamt is not None and int(pt_eamt) > 0:
                                pt_ea = int(pt_eamt)
                                pt_fl |= int(S.PubCardMetaFlag.ENCHANT_SHOW_AMOUNT)
                        else:
                            pt_ench_id = 0
                        pt_counts[(pt_cid, max(0, int(pt_u)), pt_ench_id, pt_ea, pt_fl)] += 1
                        pt_sr_counts[(pt_cid, max(0, int(pt_u)), pt_ench_id)] += 1
                    for (pt_cid, pt_u, pt_ench_id, pt_ea, pt_fl), pt_cnt in sorted(pt_counts.items()):
                        self.pub_card_meta_rows.append([
                            int(T.RELICS), rr, int(S.PubCardMetaRole.RELIC_STORED_CARD),
                            pt_cid, pt_u, pt_ench_id, pt_ea, -1, -1, -1, 0, pt_fl, pt_cnt,
                        ])
                    if self.cmd.flags & S.ResetFlag.STRUCTURED_REFS:
                        for (pt_cid, pt_u, pt_ench_id), pt_scnt in sorted(pt_sr_counts.items()):
                            self.struct_refs.append((
                                int(T.RELICS), rr, int(S.StructRefRole.RELIC_STORED_CARD),
                                pt_cid, pt_u, pt_ench_id, pt_scnt,
                            ))

        belt = c or s
        indices = belt["potion_slot_indices"]
        nested_screen = self.kind in (S.Kind.CARD_REWARD, S.Kind.BUNDLE, S.Kind.CARD_SELECT)
        ev_cur = s.get("current_event") or self.last_event_name
        can_discard_base = not (
            self.kind in (S.Kind.EVENT, S.Kind.REWARD, S.Kind.CARD_REWARD)
            and self.virtual_event_proceed is None
            and normalized(ev_cur or "") in _POTION_LOCK_EVENTS
        )
        for i, name in enumerate(belt["potions"]):
            slot = indices[i] if len(indices) == len(belt["potions"]) else i
            verbs = {a["kind"] for a in actions if a.get("potion_slot") == i}
            can_use = (not nested_screen) and bool(verbs & {"DrinkPotion", "UsePotionOutOfCombat"})
            flags = (S.PotionFlag.USABLE if can_use else 0) | (
                S.PotionFlag.DISCARDABLE if can_discard_base else 0
            )
            pid = self.id("potion", name)
            pr = self.add(
                T.POTIONS,
                zone=S.ItemZone.OWNED,
                slot=slot,
                potion_id=pid,
                flags=flags,
            )
            self._model_vars(T.POTIONS, pr, self.assets.potions, pid)
            self.potions[i] = pr

        if c:
            for i, (name, passive, evoke) in enumerate(c.get("orbs_detailed", [])):
                self.add(T.ORBS, seat=0, pos=i, orb_id=self.id("orb", name), passive=passive, evoke=evoke)
            for i, status in enumerate(arrows):
                self.add(T.ARROWS, seat=0, slot=i, status=self.id("enum:ArrowStatus", status))

        if not c or (cmd.flags & S.ResetFlag.MAP_IN_COMBAT) or kind == S.Kind.MAP:
            self.map(coord)

        self._encode_kind_specific(kind)

    def _setup_card_select_globals(self):
        g, s, c = self.g, self.s, self.c
        ds = s.get("deck_select") or {}
        if self.ooc_select_kind == "CombatChoice":
            choice = c.get("pending_choice") or {}
            ck = choice.get("kind", "CardSelect")
            _, pkey, _ = COMBAT_CHOICE_MAP.get(ck, (self.sub, "", None))
            can_skip = bool(choice.get("can_skip"))
            smin = 0 if (self.sub == S.CardSelectSub.CHOOSE_A_CARD and can_skip) else int(choice.get("min_select", 1))
            smax = int(choice.get("max_select", 1))
            scnt = len(choice.get("picked", []))
            req_manual = (smin != smax) and (self.sub != S.CardSelectSub.CHOOSE_A_CARD)
            sflags = (S.SelFlag.CAN_SKIP if can_skip else 0) | (
                S.SelFlag.MANUAL_CONFIRM if req_manual else 0
            ) | (
                S.SelFlag.PRETEND_PLAYABLE
                if ck in ("AutoPlaySkillFromHand", "AutoPlayFromHand", "PlaySelectedCard")
                else 0
            )
            g[G.SEL_MIN], g[G.SEL_MAX], g[G.SEL_COUNT], g[G.SEL_FLAGS] = smin, smax, scnt, sflags
            choice_src = self.combat_choice_source
            if choice_src is None:
                if ck == "AddGeneratedRetainedToHand" and self._active_relic_count("CHOICES_PARADOX") > 0:
                    choice_src = (int(S.RefCategory.RELIC), "relic", "relics", "CHOICES_PARADOX")
                elif ck == "AddGeneratedToHand" and self._active_relic_count("TOOLBOX") > 0 and c.get("round", 1) == 1:
                    choice_src = (int(S.RefCategory.RELIC), "relic", "relics", "TOOLBOX")
                elif ck == "ExhaustFromHand":
                    has_tyranny = any(
                        normalized(pw[0]).removesuffix("POWER") == "TYRANNY" for pw in c.get("player_powers", ())
                    )
                    if choice.get("is_toasty_mittens") or (
                        self._active_relic_count("TOASTY_MITTENS") > 0 and not has_tyranny
                    ):
                        choice_src = (int(S.RefCategory.RELIC), "relic", "relics", "TOASTY_MITTENS")
                    elif has_tyranny:
                        choice_src = (int(S.RefCategory.POWER), "power", "powers", "TYRANNY_POWER")
                elif ck == "DiscardFromHand" and any(
                    normalized(pw[0]).removesuffix("POWER") == "TOOLSOFTHETRADE" for pw in c.get("player_powers", ())
                ):
                    choice_src = (int(S.RefCategory.POWER), "power", "powers", "TOOLS_OF_THE_TRADE_POWER")
            if choice_src is not None:
                src_cat, src_vcat, pk_prefix, src_name = choice_src
                src_id = self.id(src_vcat, src_name)
                g[G.PROMPT_SOURCE_CAT] = src_cat
                g[G.PROMPT_SOURCE_ID] = src_id
                canon_src = self.assets.vocab.name(src_vcat, src_id) if src_id > 1 else src_name
                cand_pk = f"{pk_prefix}/{canon_src}.selectionScreenPrompt"
                if self.assets.has("prompt_key", cand_pk):
                    pkey = cand_pk
            if pkey:
                g[G.PROMPT_KEY] = self.id("prompt_key", pkey)
            return

        if self.ooc_select_kind == "ShopRemoveCard":
            g[G.PROMPT_KEY] = self.id("prompt_key", "card_selection/TO_REMOVE")
            g[G.SEL_MIN], g[G.SEL_MAX] = 1, 1
            g[G.SEL_COUNT] = 1 if self.virtual_shop_remove_selected is not None else 0
            g[G.SEL_FLAGS] = S.SelFlag.CANCELABLE | S.SelFlag.MANUAL_CONFIRM
            return

        if self.ooc_select_kind == "GrantDeckCard":
            vg = self.virtual_grant_state
            if vg is not None:
                min_pick, max_pick = vg["min_pick"], vg["max_pick"]
                sel_cnt = len(vg["picked"])
                if vg.get("prompt_key") and self.assets.has("prompt_key", vg["prompt_key"]):
                    g[G.PROMPT_KEY] = self.id("prompt_key", vg["prompt_key"])
            else:
                pg = ds.get("pending_grant")
                min_pick, max_pick = pg if pg else (1, 1)
                sel_cnt = 0
                ev_src = s.get("current_event") or self.last_event_name
                if ev_src and self.assets.vocab.name("event", self.id("event", ev_src)) == "ROOM_FULL_OF_CHEESE":
                    pk_g = "events/ROOM_FULL_OF_CHEESE.pages.GORGE.selectionScreenPrompt"
                    if self.assets.has("prompt_key", pk_g):
                        g[G.PROMPT_KEY] = self.id("prompt_key", pk_g)
                if self.ooc_relic_source and normalized(self.ooc_relic_source) == "DOLLYSMIRROR":
                    rel_src_id = self.id("relic", self.ooc_relic_source)
                    if rel_src_id > 1:
                        g[G.PROMPT_SOURCE_CAT] = S.RefCategory.RELIC
                        g[G.PROMPT_SOURCE_ID] = rel_src_id
                    pk_dm = "relics/DOLLYS_MIRROR.selectionScreenPrompt"
                    if self.assets.has("prompt_key", pk_dm):
                        g[G.PROMPT_KEY] = self.id("prompt_key", pk_dm)
            g[G.SEL_MIN], g[G.SEL_MAX], g[G.SEL_COUNT] = min_pick, max_pick, sel_cnt
            g[G.SEL_FLAGS] = (S.SelFlag.CAN_SKIP if min_pick == 0 else 0) | (
                S.SelFlag.MANUAL_CONFIRM if min_pick < max_pick else 0
            )
            return

        if self.ooc_select_kind == "ChooseACard":
            can_skip = bool(s.get("card_reward_can_skip")) or any(
                a["kind"] == "PickCardReward" and a["idx"] is None for a in self.actions
            )
            g[G.SEL_MIN], g[G.SEL_MAX], g[G.SEL_COUNT] = (0 if can_skip else 1), 1, 0
            g[G.SEL_FLAGS] = S.SelFlag.CAN_SKIP if can_skip else 0
            if self.sub == S.CardSelectSub.CHOOSE_A_CARD:
                g[G.PROMPT_KEY] = self.id("prompt_key", "gameplay_ui/CHOOSE_CARD_HEADER")
            elif self.sub == S.CardSelectSub.SIMPLE_GRID_REWARDS:
                ev_cur = s.get("current_event") or self.last_event_name
                if (
                    self.assets.vocab.name("event", self.id("event", ev_cur)) == "BRAIN_LEECH"
                    and self.last_event_opt_suffix == "SHARE_KNOWLEDGE"
                ):
                    pk_bl = "events/BRAIN_LEECH.pages.SHARE_KNOWLEDGE.selectionScreenPrompt"
                    if self.assets.has("prompt_key", pk_bl):
                        g[G.PROMPT_KEY] = self.id("prompt_key", pk_bl)
            return

        _, pkey = OOC_DECK_SELECT_MAP[self.ooc_select_kind]
        if (
            self.ooc_select_kind == "RemoveDeckCard"
            and s["phase"] == "Rewards"
            and self.assets.has("prompt_key", "gameplay_ui/COMBAT_REWARD_CARD_REMOVAL.selectionScreenPrompt")
        ):
            pkey = "gameplay_ui/COMBAT_REWARD_CARD_REMOVAL.selectionScreenPrompt"
        g[G.PROMPT_KEY] = self.id("prompt_key", pkey)
        if self.ooc_select_kind in ("RemoveDeckCard", "UpgradeDeckCard", "TransformDeckCard", "EnchantDeckCard") and not ds.get("claws_open"):
            ev_src = s.get("current_event") or (self.last_event_name if (s.get("current_room") or {}).get("room_type") == "Event" else None)
            if self.ooc_relic_source:
                rel_src_id = self.id("relic", self.ooc_relic_source)
                if rel_src_id > 1:
                    g[G.PROMPT_SOURCE_CAT] = int(S.RefCategory.RELIC)
                    g[G.PROMPT_SOURCE_ID] = rel_src_id
            elif ev_src:
                ev_src_id = self.id("event", ev_src)
                if ev_src_id > 1:
                    g[G.PROMPT_SOURCE_CAT] = int(S.RefCategory.EVENT)
                    g[G.PROMPT_SOURCE_ID] = ev_src_id
        picked_len = len(ds.get("picked", []))
        if self.ooc_select_kind == "RemoveDeckCard":
            n = max(1, int(ds.get("pending_removals", 1)))
            sel_cnt = (
                picked_len + 1
                if (ds.get("cancelable") and self.virtual_cook_final_selected is not None)
                else picked_len
            )
            g[G.SEL_MIN], g[G.SEL_MAX], g[G.SEL_COUNT] = n, n, sel_cnt
        elif self.ooc_select_kind in ("UpgradeDeckCard", "SmithCard"):
            n = max(1, int(ds.get("pending_upgrades", 1))) if self.ooc_select_kind == "UpgradeDeckCard" else 1
            sel_cnt = (
                (1 if self.virtual_smith_selected is not None else 0)
                if self.ooc_select_kind == "SmithCard"
                else picked_len
            )
            g[G.SEL_MIN], g[G.SEL_MAX], g[G.SEL_COUNT] = n, n, sel_cnt
        elif self.ooc_select_kind == "TransformDeckCard":
            if ds.get("claws_open"):
                cmax = max(1, int(ds.get("claws_max", 6)))
                cpk = int(ds.get("claws_picked", 0))
                g[G.SEL_MIN], g[G.SEL_MAX], g[G.SEL_COUNT] = 0, cmax, cpk
                claws_id = self.id("relic", "CLAWS")
                if claws_id > 1:
                    g[G.PROMPT_SOURCE_CAT] = int(S.RefCategory.RELIC)
                    g[G.PROMPT_SOURCE_ID] = claws_id
                if self.assets.has("prompt_key", "relics/CLAWS.selectionScreenPrompt"):
                    g[G.PROMPT_KEY] = self.id("prompt_key", "relics/CLAWS.selectionScreenPrompt")
            else:
                n = max(1, int(ds.get("pending_transforms", 1)))
                g[G.SEL_MIN], g[G.SEL_MAX], g[G.SEL_COUNT] = n, n, picked_len
        elif self.ooc_select_kind == "EnchantDeckCard":
            ve = self.virtual_enchant_state
            if ve is not None:
                g[G.SEL_ENCHANT_ID] = self.id("enchantment", ve["enchant"][0])
                g[G.SEL_ENCHANT_AMOUNT] = int(ve["enchant"][1])
                g[G.SEL_MIN] = 1
                g[G.SEL_MAX] = ve["max_pick"]
                g[G.SEL_COUNT] = len(ve["picked"])
            else:
                pe = ds.get("pending_enchant")
                if pe:
                    eid, eamt, opt = pe
                    g[G.SEL_ENCHANT_ID] = self.id("enchantment", eid)
                    g[G.SEL_ENCHANT_AMOUNT] = int(eamt)
                    if opt:
                        rem_picks = max(1, int(ds.get("pending_enchant_count", 1)))
                        g[G.SEL_MIN] = 1
                        g[G.SEL_MAX] = max(1, self.virtual_enchant_picked + rem_picks)
                        g[G.SEL_COUNT] = self.virtual_enchant_picked
                    else:
                        total_req = max(1, int(ds.get("pending_enchant_count", 1)))
                        g[G.SEL_MIN] = total_req
                        g[G.SEL_MAX] = total_req
                        g[G.SEL_COUNT] = picked_len
                else:
                    g[G.SEL_MIN], g[G.SEL_MAX], g[G.SEL_COUNT] = 1, 1, picked_len
        sflags = 0
        if ds.get("cancelable"):
            sflags |= S.SelFlag.CANCELABLE
        if g[G.SEL_MIN] != g[G.SEL_MAX] or ds.get("cancelable") or ds.get("manual_confirm") or self.ooc_select_kind == "SmithCard":
            sflags |= S.SelFlag.MANUAL_CONFIRM
        if self.ooc_select_kind in ("UpgradeDeckCard", "SmithCard", "EnchantDeckCard") or ds.get("claws_open"):
            sflags |= S.SelFlag.UPGRADE_PREVIEW
        if self.ooc_select_kind == "GrantDeckCard" or (ds.get("claws_open") and g[G.SEL_MIN] == 0):
            sflags |= S.SelFlag.CAN_SKIP
        g[G.SEL_FLAGS] = sflags

    def _encode_choice_cards(self):
        actions = self.actions
        if self.ooc_select_kind == "CombatChoice":
            choice = self.c.get("pending_choice") or {}
            details = choice.get("options_detail") or []
            picked_set = set(choice.get("picked", []))
            opt_to_action = {
                a["option"]: a["index"]
                for a in actions
                if a["kind"] == "CombatResolveChoice" and a.get("option") is not None
            }
            if self.sub in (S.CardSelectSub.HAND, S.CardSelectSub.HAND_DISCARD, S.CardSelectSub.HAND_UPGRADE):
                aux = self.id("enum:PileType", "Hand")
                entries = []
                for opt_idx, od in enumerate(details):
                    hp = od.get("hand_pos")
                    pos = hp if hp is not None else opt_idx
                    link = self.hand.get(hp, -1) if hp is not None else -1
                    cr = self._emit_card(
                        od["card"],
                        od["upgraded"],
                        S.Zone.CHOICE,
                        pos,
                        count=1,
                        meta=od.get("meta"),
                        calc_value=(od.get("meta") or {}).get("calc_value"),
                        link_row=link,
                        aux=aux,
                        sel_count=1 if opt_idx in picked_set else 0,
                    )
                    if opt_idx in opt_to_action and opt_idx not in picked_set:
                        self.choice_action_rows.append((cr, opt_to_action[opt_idx]))
                    m = od.get("meta") or {}
                    enc = (m["enchant_id"], m.get("enchant_amount", 1)) if m.get("enchant_id") else None
                    entries.append(
                        (
                            cr,
                            dict(card=od["card"], upgraded=od["upgraded"], enchant=enc, replay=m.get("replay_count"), upgrade_meta=od.get("upgrade_meta")),
                            self.id("card", od["card"]),
                        )
                    )
                if self.sub == S.CardSelectSub.HAND_UPGRADE and (self.cmd.flags & S.ResetFlag.UPGRADE_PREVIEWS):
                    self._emit_upgrade_previews(entries)
            elif self.sub in (S.CardSelectSub.CHOOSE_A_CARD, S.CardSelectSub.SIMPLE_GRID):
                add_ret = choice.get("kind") == "AddGeneratedRetainedToHand"
                for opt_idx, od in enumerate(details):
                    ometa = od.get("meta")
                    if add_ret:
                        cid_o = self.id("card", od["card"])
                        lvs_o = self.assets.cards.get(str(cid_o), [{}])
                        info_o = lvs_o[min(int(od["upgraded"]), len(lvs_o) - 1)]
                        cat_kw_o = sum(
                            1 << bit
                            for bit in {self.id("enum:CardKeyword", k) - 3 for k in info_o.get("keywords", [])}
                            if 0 <= bit < S.N_KEYWORD_BITS
                        )
                        ometa = dict(ometa or {})
                        ometa["kw_mask"] = int(ometa.get("kw_mask", cat_kw_o)) | (1 << 4)
                    cr = self._emit_card(
                        od["card"],
                        od["upgraded"],
                        S.Zone.CHOICE,
                        opt_idx,
                        count=1,
                        meta=ometa,
                        calc_value=(ometa or {}).get("calc_value"),
                        link_row=-1,
                        aux=0,
                        sel_count=1 if opt_idx in picked_set else 0,
                    )
                    if opt_idx in opt_to_action and opt_idx not in picked_set:
                        self.choice_action_rows.append((cr, opt_to_action[opt_idx]))
            else:
                def_pile = COMBAT_CHOICE_MAP.get(choice.get("kind", "CardSelect"), (0, "", None))[2]
                pile_name = choice.get("source_pile") or def_pile or "Draw"
                aux = self.id("enum:PileType", pile_name)
                src_zone = {
                    "Draw": S.Zone.DRAW,
                    "Discard": S.Zone.DISCARD,
                    "Exhaust": S.Zone.EXHAUST,
                    "Deck": S.Zone.DECK,
                }.get(pile_name)
                items = [
                    dict(
                        card=od["card"],
                        upgraded=od["upgraded"],
                        meta=od.get("meta"),
                        aux=aux,
                        picked=opt_idx in picked_set,
                        action_idx=opt_to_action.get(opt_idx),
                    )
                    for opt_idx, od in enumerate(details)
                ]
                self._emit_dedup_choice(items, upgrade_preview=False, src_zone=src_zone)
            return

        if self.ooc_select_kind == "GrantDeckCard":
            vg = self.virtual_grant_state
            if vg is not None:
                picked_set = set(vg["picked"])
                for orig_i, opt_d in enumerate(vg["options"]):
                    eid = opt_d.get("enchant_id")
                    is_pk = orig_i in picked_set
                    cr = self._emit_card(
                        opt_d["card"],
                        opt_d.get("upgraded", False),
                        S.Zone.CHOICE,
                        orig_i,
                        count=1,
                        enchant=(eid, opt_d.get("enchant_amount", 1)) if eid else None,
                        replay=opt_d.get("replay_count"),
                        aux=0,
                        sel_count=1 if is_pk else 0,
                    )
                    if not is_pk and len(vg["picked"]) < vg["max_pick"]:
                        self.choice_action_rows.append((cr, ("GRANT_PICK", orig_i)))
                return
            if self.ooc_relic_source and normalized(self.ooc_relic_source) == "DOLLYSMIRROR":
                aux = self.id("enum:PileType", "Deck")
                deck_det = self.s.get("deck_detailed") or []
                deck_meta_list = self.s.get("deck_meta") or ()
                non_quest_indices = [
                    di
                    for di, dc in enumerate(deck_det)
                    if (self.assets.cards.get(str(self.id("card", dc[0])), [{}])[0]).get("type") != "Quest"
                ]
                items = []
                for a in actions:
                    if a["kind"] == "GrantDeckCard" and a.get("card"):
                        idx_g = int(a["idx"])
                        didx = non_quest_indices[idx_g] if 0 <= idx_g < len(non_quest_indices) else None
                        dm_a = deck_meta_list[didx] if (didx is not None and 0 <= didx < len(deck_meta_list)) else None
                        eid = a.get("enchant_id")
                        items.append(
                            dict(
                                card=a["card"],
                                upgraded=a.get("upgraded", False),
                                meta=dict(dm_a) if dm_a else None,
                                enchant=(eid, a.get("enchant_amount", 1)) if eid else None,
                                replay=a.get("replay_count"),
                                aux=aux,
                                picked=False,
                                action_idx=a["index"],
                            )
                        )
                self._emit_dedup_choice(items, src_zone=S.Zone.DECK)
                return
            for a in actions:
                if a["kind"] == "GrantDeckCard" and a.get("card"):
                    cr = self._emit_card(
                        a["card"],
                        a.get("upgraded", False),
                        S.Zone.CHOICE,
                        a["idx"],
                        count=1,
                        enchant=(a["enchant_id"], a["enchant_amount"]) if a.get("enchant_id") else None,
                        replay=a.get("replay_count"),
                        aux=0,
                    )
                    self.choice_action_rows.append((cr, a["index"]))
            return

        if self.ooc_select_kind == "ChooseACard":
            cr_encs = self.s.get("card_reward_enchantments") or []
            opt_map = {
                a["idx"]: a["index"]
                for a in actions
                if a["kind"] == "PickCardReward" and a.get("idx") is not None
            }
            for i, (name, up) in enumerate(self.s.get("card_rewards", [])):
                enc = cr_encs[i] if i < len(cr_encs) else None
                cr = self._emit_card(name, up, S.Zone.CHOICE, i, count=1, enchant=enc, aux=0)
                if i in opt_map:
                    self.choice_action_rows.append((cr, opt_map[i]))
            return

        # Out-of-combat deck selections: strictly deduplicated pos=-1 CHOICE rows
        aux = self.id("enum:PileType", "Deck")
        deck_det = self.s.get("deck_detailed") or []
        deck_meta_list = self.s.get("deck_meta") or ()
        picked_deck_indices = (self.s.get("deck_select") or {}).get("picked_deck_indices") or []
        items = []
        ve = self.virtual_enchant_state
        if ve is not None and self.ooc_select_kind == "EnchantDeckCard":
            picked_set = set(ve["picked"])
            for opt_d in ve["options"]:
                didx = opt_d["deck_idx"]
                is_pk = didx in picked_set
                act_idx = None if (is_pk or len(ve["picked"]) >= ve["max_pick"]) else ("ENCHANT_PICK", didx)
                eid = opt_d.get("enchant_id")
                om = dict(opt_d["meta"]) if opt_d.get("meta") else None
                items.append(
                    dict(
                        card=opt_d["card"],
                        upgraded=opt_d.get("upgraded", False),
                        meta=om,
                        enchant=(eid, opt_d.get("enchant_amount", 1)) if eid else None,
                        replay=opt_d.get("replay_count"),
                        aux=aux,
                        picked=is_pk,
                        action_idx=act_idx,
                    )
                )
        else:
            ds_ooc = self.s.get("deck_select") or {}
            is_cook_final = (
                self.ooc_select_kind == "RemoveDeckCard"
                and bool(ds_ooc.get("cancelable"))
                and len(ds_ooc.get("picked", [])) + 1 == max(1, int(ds_ooc.get("pending_removals", 1)))
            )
            for a in actions:
                if a["kind"] == self.ooc_select_kind and a.get("card"):
                    eid = a.get("enchant_id")
                    if self.ooc_select_kind == "ShopRemoveCard":
                        if self.virtual_shop_remove_selected is None:
                            picked = False
                            act_idx = ("SELECT_SHOP_REMOVE", a["index"])
                        else:
                            picked = a["index"] == self.virtual_shop_remove_selected
                            act_idx = None
                    elif self.ooc_select_kind == "SmithCard":
                        if self.virtual_smith_selected is None:
                            picked = False
                            act_idx = ("SELECT_SMITH_CARD", a["index"])
                        else:
                            picked = a["index"] == self.virtual_smith_selected
                            act_idx = None
                    elif is_cook_final:
                        if self.virtual_cook_final_selected is None:
                            picked = False
                            act_idx = ("SELECT_COOK_FINAL", a["index"])
                        else:
                            picked = a["index"] == self.virtual_cook_final_selected
                            act_idx = None
                    else:
                        picked = False
                        act_idx = a["index"]
                    didx = a.get("deck_idx")
                    dm_a = deck_meta_list[int(didx)] if (didx is not None and 0 <= int(didx) < len(deck_meta_list)) else None
                    am = dict(dm_a) if dm_a else {}
                    if a.get("tinker_type"):
                        am["tinker_type"] = a["tinker_type"]
                        am["tinker_rider"] = a.get("tinker_rider", 0)
                    items.append(
                        dict(
                            card=a["card"],
                            upgraded=a.get("upgraded", False),
                            meta=am or None,
                            enchant=(eid, a.get("enchant_amount", 1)) if eid else None,
                            replay=a.get("replay_count"),
                            aux=aux,
                            picked=picked,
                            action_idx=act_idx,
                        )
                    )
            for didx in picked_deck_indices:
                if 0 <= didx < len(deck_det):
                    name, up, eid, eamt, replay = deck_det[didx]
                    dm_item = deck_meta_list[didx] if didx < len(deck_meta_list) else {}
                    dm = dict(dm_item) if dm_item else None
                    items.append(
                        dict(
                            card=name,
                            upgraded=up,
                            meta=dm,
                            enchant=(eid, eamt) if eid else None,
                            replay=replay,
                            aux=aux,
                            picked=True,
                            action_idx=None,
                        )
                    )
        self._emit_dedup_choice(
            items,
            upgrade_preview=(self.sub == S.CardSelectSub.DECK_UPGRADE),
            src_zone=S.Zone.DECK,
        )

    def _encode_kind_specific(self, kind):
        if kind == S.Kind.EVENT:
            self._encode_event_options()
        elif kind == S.Kind.REST:
            self._encode_rest_options()
        elif kind == S.Kind.REWARD:
            self._encode_reward_options()
        elif kind == S.Kind.CARD_REWARD:
            self._encode_card_reward()
        elif kind == S.Kind.BUNDLE:
            self._encode_bundle_options()
        elif kind == S.Kind.SHOP:
            self._encode_shop_options()
        elif kind == S.Kind.TREASURE and self.sub == S.TreasurePhase.RELIC and not self.virtual_treasure_proceed:
            self._encode_treasure_options()
        elif kind == S.Kind.CRYSTAL:
            self._encode_crystal_cells()

    def _encode_crystal_cells(self):
        cr = self.s["crystal"]
        self.g[G.CRYSTAL_DIVINATIONS] = int(cr["divinations"])
        self.g[G.CRYSTAL_TOOL] = self.id("enum:CrystalSphereToolType", cr["tool"])
        for i, (x, y, hidden, item_type, item_good, item_idx) in enumerate(cr["cells"]):
            if hidden:
                it_id, ig, ii = -1, -1, -1
            elif item_type == "":
                it_id, ig, ii = 0, -1, -1
            else:
                it_id = self.id("enum:CrystalSphereItemType", item_type)
                ig, ii = int(item_good), int(item_idx)
            r = self.add(
                T.CELLS,
                x=int(x),
                y=int(y),
                hidden=int(bool(hidden)),
                item_type=it_id,
                item_good=ig,
                item_idx=ii,
            )
            self.crystal_cell_rows[i] = r

    def _emit_relic_hover_tips(self, i, canon_relic, dusty, refs):
        if canon_relic == "DUSTY_TOME":
            if dusty:
                cid = self.id("card", dusty)
                if cid > 1:
                    cr = self._emit_card(dusty, True, S.Zone.OFFER, i, aux=-1)
                    refs.append([0, 0, S.RefCategory.CARD, cid, T.CARDS, cr])
            return
        if canon_relic == "TOUCH_OF_OROBAS":
            owned_rels = {
                self.assets.vocab.name("relic", self.id("relic", r))
                for r in (self.s.get("relics") or ())
            }
            starter = next((st for st, _ in _OROBAS_STARTER_PAIRS if st in owned_rels), None)
            if starter is None:
                upgraded = next((up for _, up in _OROBAS_STARTER_PAIRS if up in owned_rels), None)
                pairs = ((upgraded, "CIRCLET"),) if upgraded else ()
            else:
                upg = dict(_OROBAS_STARTER_PAIRS)[starter]
                pairs = ((starter, upg),)
            for r_st, r_up in pairs:
                for rn in (r_st, r_up):
                    rid_t = self.id("relic", rn)
                    if rid_t > 1:
                        rr_t = self.add(
                            T.RELICS,
                            zone=S.ItemZone.OFFER,
                            pos=i,
                            relic_id=rid_t,
                            counter=-1,
                            status=self.id("enum:RelicStatus", "Normal"),
                        )
                        self._model_vars(T.RELICS, rr_t, self.assets.relics, rid_t)
                        refs.append([0, 0, S.RefCategory.RELIC, rid_t, T.RELICS, rr_t])
            return
        if canon_relic == "ARCHAIC_TOOTH":
            src_map = {st: up_c for st, up_c in _ARCHAIC_TOOTH_PAIRS}
            for item in (self.s.get("deck_detailed") or self.s.get("deck") or ()):
                if isinstance(item, dict):
                    cname_raw = item["card"]
                    up_raw = bool(item["upgraded"])
                    eid_raw = item.get("enchant_id")
                    eamt_raw = int(item.get("enchant_amount", 1) or 1)
                    rep_raw = item.get("replay_count")
                elif len(item) >= 5:
                    cname_raw, up_raw, eid_raw, eamt_raw, rep_raw = item[:5]
                    up_raw = bool(up_raw)
                    eamt_raw = int(eamt_raw) if eamt_raw is not None else 1
                else:
                    cname_raw = item[0]
                    up_raw = bool(item[1])
                    eid_raw, eamt_raw, rep_raw = None, 1, None
                enc_at = (eid_raw, eamt_raw) if eid_raw else None
                cid_d = self.id("card", cname_raw)
                cname_voc = self.assets.vocab.name("card", cid_d) if cid_d > 1 else str(cname_raw)
                if cname_voc in src_map:
                    dst_c = src_map[cname_voc]
                    for cn in (cname_voc, dst_c):
                        cid_t = self.id("card", cn)
                        if cid_t > 1:
                            cr_t = self._emit_card(cn, up_raw, S.Zone.OFFER, i, enchant=enc_at, replay=rep_raw, aux=-1)
                            refs.append([0, 0, S.RefCategory.CARD, cid_t, T.CARDS, cr_t])
                    break
            return
        for kind_t, name_t, up_t in _RELIC_HOVER_TIPS.get(canon_relic, ()):
            if kind_t == "card":
                cid = self.id("card", name_t)
                if cid > 1:
                    cr = self._emit_card(name_t, up_t, S.Zone.OFFER, i, aux=-1)
                    refs.append([0, 0, S.RefCategory.CARD, cid, T.CARDS, cr])
            elif kind_t == "potion":
                pid = self.id("potion", name_t)
                if pid > 1:
                    pr = self.add(T.POTIONS, zone=S.ItemZone.OFFER, slot=i, potion_id=pid, flags=0)
                    self._model_vars(T.POTIONS, pr, self.assets.potions, pid)
                    refs.append([0, 0, S.RefCategory.POTION, pid, T.POTIONS, pr])

    def _emit_offer_ref(self, i, kind_t, name_t, refs, *, up=False, enchant=None):
        if not name_t:
            return
        if kind_t == "card":
            cid = self.id("card", name_t)
            if cid > 1:
                cr = self._emit_card(name_t, up, S.Zone.OFFER, i, enchant=enchant, aux=-1)
                refs.append([0, 0, S.RefCategory.CARD, cid, T.CARDS, cr])
        elif kind_t == "relic":
            rid = self.id("relic", name_t)
            if rid > 1:
                rr = self.add(
                    T.RELICS,
                    zone=S.ItemZone.OFFER,
                    pos=i,
                    relic_id=rid,
                    counter=-1,
                    status=self.id("enum:RelicStatus", "Normal"),
                )
                self._model_vars(T.RELICS, rr, self.assets.relics, rid)
                refs.append([0, 0, S.RefCategory.RELIC, rid, T.RELICS, rr])
                canon_r = self.assets.vocab.name("relic", rid)
                self._emit_relic_hover_tips(i, canon_r, False, refs)
        elif kind_t == "potion":
            pid = self.id("potion", name_t)
            if pid > 1:
                pr = self.add(T.POTIONS, zone=S.ItemZone.OFFER, slot=i, potion_id=pid, flags=0)
                self._model_vars(T.POTIONS, pr, self.assets.potions, pid)
                refs.append([0, 0, S.RefCategory.POTION, pid, T.POTIONS, pr])

    def _encode_event_options(self):
        if self.virtual_architect is not None:
            va = self.virtual_architect
            is_dial = va["step"] < va["dialogues"]
            key_name = "THE_ARCHITECT.dialogue" if is_dial else "PROCEED"
            flags = 0
            self.architect_opt_row = self.add(
                T.OPTIONS,
                kind=S.OptionKind.EVENT_OPTION,
                pos=0,
                key_id=self.id("event_option_key", key_name),
                flags=flags,
                price=-1,
                amount=-1,
                group=-1,
            )
            self.event_opt_rows[0] = self.architect_opt_row
            return
        if self.virtual_event_proceed is not None:
            return
        if self.s["phase"] == "BossRelic":
            dusty = self.s.get("dusty_tome_card")
            for i, relic_name in enumerate(self.s.get("boss_relic_options") or []):
                rid = self.id("relic", relic_name)
                rr = self.add(
                    T.RELICS,
                    zone=S.ItemZone.OFFER,
                    pos=i,
                    relic_id=rid,
                    counter=-1,
                    status=self.id("enum:RelicStatus", "Normal"),
                )
                self._model_vars(T.RELICS, rr, self.assets.relics, rid)
                opt_row = self.add(
                    T.OPTIONS,
                    kind=S.OptionKind.EVENT_OPTION,
                    pos=i,
                    key_id=self.id("event_option_key", "RELIC_OPTION"),
                    flags=0,
                    price=-1,
                    amount=-1,
                    group=-1,
                    ref_table=T.RELICS,
                    ref_row=rr,
                )
                self.event_opt_rows[i] = opt_row
                ov_br = {"Swift": 2} if self.assets.vocab.name("relic", rid) == "BEAUTIFUL_BRACELET" else None
                self._model_vars(
                    T.OPTIONS,
                    opt_row,
                    self.assets.relics,
                    rid,
                    overrides=ov_br,
                    flags=S.VarFlag.LOCSTRING,
                )
                refs = [[0, 0, S.RefCategory.RELIC, rid, T.RELICS, rr]]
                canon_relic = self.assets.vocab.name("relic", rid) if rid > 1 else relic_name
                self._emit_relic_hover_tips(i, canon_relic, dusty, refs)
                self.b.attach(T.REFS, opt_row, np.array(refs, dtype=np.int64))
                if (self.cmd.flags & S.ResetFlag.STRUCTURED_REFS) and canon_relic == "SEA_GLASS":
                    sg_ch = self.s.get("sea_glass_character")
                    sg_cid = self.id("character", sg_ch) if sg_ch else 0
                    if sg_cid > 1:
                        self.struct_refs.append((
                            int(T.RELICS), rr, int(S.StructRefRole.RELIC_CHARACTER),
                            sg_cid, 0, 0, 1,
                        ))
                        self.struct_refs.append((
                            int(T.OPTIONS), opt_row, int(S.StructRefRole.OPTION_CHARACTER),
                            sg_cid, 0, 0, 1,
                        ))
            return
        opts = self.s.get("event_options") or []
        ev_id = int(self.g[G.EVENT_ID])
        ev_vocab = self.assets.vocab.name("event", ev_id) if ev_id > 1 else ""
        dusty = self.s.get("dusty_tome_card")
        sb_page = int(self.s.get("event_page", 0))
        sb_page_name = (
            "INITIAL"
            if sb_page == 0
            else (f"HOLD_ON_{sb_page - 1}" if sb_page <= 7 else "HOLD_ON_LOOP")
        )
        for i, opt in enumerate(opts):
            label = opt.get("label", "")
            lk = opt.get("loc_key") or ""
            if ev_vocab == "SLIPPERY_BRIDGE" and (opt.get("option_id") == "hold_on" or lk.endswith(".HOLD_ON_0")):
                opt_suffix = f"HOLD_ON_{sb_page}" if sb_page <= 6 else "HOLD_ON_LOOP"
                lk = f"SLIPPERY_BRIDGE.pages.{sb_page_name}.options.{opt_suffix}"
            elif ev_vocab == "COLOSSAL_FLOWER":
                cf_page = min(2, max(0, sb_page))
                is_extract = (opt.get("option_id") == "extract") or (i == 0)
                if cf_page == 0:
                    lk = "COLOSSAL_FLOWER.pages.INITIAL.options." + ("EXTRACT_CURRENT_PRIZE_1" if is_extract else "REACH_DEEPER_1")
                elif cf_page == 1:
                    lk = "COLOSSAL_FLOWER.pages.REACH_DEEPER_1.options." + ("EXTRACT_CURRENT_PRIZE_2" if is_extract else "REACH_DEEPER_2")
                else:
                    lk = "COLOSSAL_FLOWER.pages.REACH_DEEPER_2.options." + ("EXTRACT_INSTEAD" if is_extract else "POLLINOUS_CORE")
            is_enabled = bool(opt.get("enabled", True))
            if (not is_enabled) and lk and self.assets.has("event_option_key", f"{lk}_LOCKED"):
                lk = f"{lk}_LOCKED"
            is_exact_relic = label in self.assets.exact["relic"]
            offers_relic = (
                is_exact_relic
                or (not lk and self.id("relic", label) > 1)
                or (ev_vocab == "HUNGRY_FOR_MUSHROOMS" and self.id("relic", label) > 1)
            )
            relic_name = label if offers_relic else None
            if lk and self.assets.has("event_option_key", lk):
                key_id = self.id("event_option_key", lk)
            elif offers_relic:
                key_id = self.id("event_option_key", "RELIC_OPTION")
            elif ev_vocab and self.assets.has("event_option_key", f"{ev_vocab}.dialogue"):
                key_id = self.id("event_option_key", f"{ev_vocab}.dialogue")
            else:
                key_id = self.id("event_option_key", lk or opt.get("option_id"))

            flags = 0 if is_enabled else S.OptionFlag.LOCKED
            cur_ev_raw = self.s.get("current_event") or ""
            if cur_ev_raw and (normalized(cur_ev_raw), sb_page, str(lk or opt.get("option_id") or "")) in self.event_chosen_options:
                flags |= S.OptionFlag.WAS_CHOSEN
            if is_enabled and ev_vocab == "TRIAL" and str(lk).endswith(".DOUBLE_DOWN"):
                flags |= S.OptionFlag.IS_PROCEED | S.OptionFlag.LETHAL
            if opt.get("will_kill_player"):
                flags |= S.OptionFlag.LETHAL
            opt_row = self.add(
                T.OPTIONS,
                kind=S.OptionKind.EVENT_OPTION,
                pos=i,
                key_id=key_id,
                flags=flags,
                price=-1,
                amount=-1,
                group=-1,
            )
            self.event_opt_rows[i] = opt_row

            if self.cmd.flags & S.ResetFlag.STRUCTURED_REFS:
                tv_sr = dict(opt.get("text_vars") or ())
                if ev_vocab == "THE_FUTURE_OF_POTIONS":
                    ct_name = tv_sr.get("Type") or {
                        "ATTACK": "Attack",
                        "SKILL": "Skill",
                        "POWER": "Power",
                    }.get(str(lk.rsplit(".", 1)[-1] if "." in lk else opt.get("option_id") or "").upper())
                    if ct_name:
                        ct_id = self.id("enum:CardType", ct_name)
                        if ct_id > 1:
                            self.struct_refs.append((T.OPTIONS, opt_row, int(S.StructRefRole.OPTION_CARD_TYPE), ct_id, 0, 0, 1))
                elif ev_vocab == "WUPPY_IN_TROUBLE" and str(lk).rsplit(".", 1)[-1] in ("HELP_IMMEDIATELY", "BE_CAUTIOUS"):
                    wid = self.id("relic", "WUPPY")
                    if wid > 1:
                        self.struct_refs.append((T.OPTIONS, opt_row, int(S.StructRefRole.EVENT_GAIN_RELIC), wid, 0, 0, 1))
                elif ev_vocab == "TEA_MASTER":
                    tmap = {"BONE_TEA": "BONE_TEA", "EMBER_TEA": "EMBER_TEA", "TEA_OF_DISCOURTESY": "TEA_OF_DISCOURTESY"}
                    rname = tmap.get(str(lk).rsplit(".", 1)[-1])
                    if rname:
                        rid_tm = self.id("relic", rname)
                        if rid_tm > 1:
                            self.struct_refs.append((T.OPTIONS, opt_row, int(S.StructRefRole.EVENT_GAIN_RELIC), rid_tm, 0, 0, 1))
                elif ev_vocab == "THERMAE_NONUPEIPE":
                    suf = str(lk).rsplit(".", 1)[-1]
                    rname = {"THERMAL_BATHS": "BATH_TOWEL", "PRIVATE_OASIS": "BATH_ROBES"}.get(suf)
                    if suf == "DRINK_WATERS":
                        rname = self.s.get("thermae_drink_relic") or relic_name
                    if rname:
                        rid_tn = self.id("relic", rname)
                        if rid_tn > 1:
                            self.struct_refs.append((T.OPTIONS, opt_row, int(S.StructRefRole.EVENT_GAIN_RELIC), rid_tn, 0, 0, 1))
                elif ev_vocab == "RANWID_THE_ELDER" and str(lk).endswith(".RELIC"):
                    rname = (tv_sr.get("Relic") or tv_sr.get("relic") or "").removesuffix(".title")
                    if rname:
                        rid_rw = self.id("relic", rname)
                        if rid_rw > 1:
                            self.struct_refs.append((T.OPTIONS, opt_row, int(S.StructRefRole.EVENT_LOSE_RELIC), rid_rw, 0, 0, 1))
                elif ev_vocab == "RELIC_TRADER":
                    rt_pref = {"TOP": "Top", "MIDDLE": "Middle", "BOTTOM": "Bottom"}.get(str(lk).rsplit(".", 1)[-1])
                    if rt_pref:
                        owned_r = (tv_sr.get(f"{rt_pref}RelicOwned") or "").removesuffix(".title")
                        new_r = (tv_sr.get(f"{rt_pref}RelicNew") or "").removesuffix(".title")
                        if owned_r:
                            oid = self.id("relic", owned_r)
                            if oid > 1:
                                self.struct_refs.append((T.OPTIONS, opt_row, int(S.StructRefRole.EVENT_LOSE_RELIC), oid, 0, 0, 1))
                        if new_r:
                            nid = self.id("relic", new_r)
                            if nid > 1:
                                self.struct_refs.append((T.OPTIONS, opt_row, int(S.StructRefRole.EVENT_GAIN_RELIC), nid, 0, 0, 1))

            opt_vars = dict(opt.get("vars") or ())
            if ev_vocab == "WATERFALL_OF_OBVIOUS_SECRETS":
                opt_id_wf = str(opt.get("option_id") or "")
                if opt_id_wf == "beat_up":
                    opt_vars.setdefault("BeatUpCurseCount", 2)
                elif opt_id_wf == "negotiate":
                    opt_vars.setdefault("NegotiateCostKey", 70)
            elif ev_vocab == "MUSEUM_OF_TORTURE" and str(opt.get("option_id") or "") == "break_out":
                opt_vars.setdefault("MaxHp", 10)
            elif ev_vocab == "COLOSSAL_FLOWER":
                cf_page_v = min(2, max(0, sb_page))
                if (opt.get("option_id") == "extract") or (i == 0):
                    opt_vars = {f"Prize{cf_page_v + 1}": (35, 75, 135)[cf_page_v]}
                elif cf_page_v >= 2:
                    opt_vars = {}
            if relic_name:
                rid = self.id("relic", relic_name)
                if self.assets.vocab.name("relic", rid) == "BEAUTIFUL_BRACELET":
                    opt_vars.setdefault("Swift", 2)
                rr = self.add(
                    T.RELICS,
                    zone=S.ItemZone.OFFER,
                    pos=i,
                    relic_id=rid,
                    counter=-1,
                    status=self.id("enum:RelicStatus", "Normal"),
                )
                self._model_vars(T.RELICS, rr, self.assets.relics, rid)
                if ev_vocab != "DOLL_ROOM":
                    self.b.rows(T.OPTIONS)[opt_row, S.OptionCol.REF_TABLE] = T.RELICS
                    self.b.rows(T.OPTIONS)[opt_row, S.OptionCol.REF_ROW] = rr
                    if ev_vocab == "HUNGRY_FOR_MUSHROOMS" and str(opt.get("option_id") or "") == "big":
                        mh_v = int(((self.assets.relics.get(str(rid)) or {}).get("vars") or {}).get("MaxHp", {}).get("base", 20))
                        vid_mh = self.id("var_name", "MaxHp")
                        if vid_mh > 1:
                            self.b.attach_vars(T.OPTIONS, opt_row, _var_matrix([(-1, vid_mh, mh_v, mh_v, mh_v, S.VarFlag.LOCSTRING)]))
                    else:
                        self._model_vars(
                            T.OPTIONS,
                            opt_row,
                            self.assets.relics,
                            rid,
                            overrides=opt_vars,
                            flags=S.VarFlag.LOCSTRING,
                        )

                refs = [[0, 0, S.RefCategory.RELIC, rid, T.RELICS, rr]]
                canon_relic = self.assets.vocab.name("relic", rid) if rid > 1 else relic_name
                if is_enabled:
                    self._emit_relic_hover_tips(i, canon_relic, dusty, refs)
                self.b.attach(T.REFS, opt_row, np.array(refs, dtype=np.int64))
            else:
                if ev_vocab == "TINKER_TIME":
                    tt_opt = str(opt.get("option_id") or "")
                    tt_type_map = {"attack": (1, 0), "skill": (2, 0), "power": (3, 0)}
                    tt_rider_map = {
                        "sapping": (1, 1),
                        "violence": (1, 2),
                        "choking": (1, 3),
                        "energized": (2, 4),
                        "wisdom": (2, 5),
                        "chaos": (2, 6),
                        "expertise": (3, 7),
                        "curious": (3, 8),
                        "improvement": (3, 9),
                    }
                    tt_rider_vars = {
                        "choking": (("ChokingDamage", 6),),
                        "curious": (("CuriousReduction", 1),),
                        "energized": (("EnergizedEnergy", 2),),
                        "expertise": (("ExpertiseStrength", 2), ("ExpertiseDexterity", 2)),
                        "sapping": (("SappingWeak", 2), ("SappingVulnerable", 2)),
                        "wisdom": (("WisdomCards", 3),),
                    }
                    for rvk, rvv in tt_rider_vars.get(tt_opt, ()):
                        opt_vars.setdefault(rvk, rvv)
                if ev_vocab == "ENDLESS_CONVEYOR":
                    ec_suf = str(lk).rsplit(".", 1)[-1]
                    if ec_suf == "CAVIAR":
                        opt_vars = {k: v for k, v in opt_vars.items() if k in ("CaviarMaxHp", "Gold")}
                    elif ec_suf == "CLAM_ROLL":
                        opt_vars = {k: v for k, v in opt_vars.items() if k in ("ClamRollHeal", "Gold")}
                    elif ec_suf == "GOLDEN_FYSH":
                        opt_vars = {k: v for k, v in opt_vars.items() if k == "GoldenFyshGold"}
                    elif ec_suf == "OBSERVE_CHEF":
                        opt_vars = {"Gold": int(opt_vars.get("Gold", 40))}
                    elif ec_suf == "LEAVE":
                        opt_vars = {}
                    else:
                        opt_vars = {k: v for k, v in opt_vars.items() if k == "Gold"}
                if ev_vocab == "DOORS_OF_LIGHT_AND_DARK":
                    opt_vars = {}
                if not is_enabled:
                    opt_vars = {
                        k: v
                        for k, v in opt_vars.items()
                        if k in (
                            "Gold", "NegotiateCostKey", "HpLoss", "MaxHpLoss", "Damage",
                            "PricklySpongeGold", "FeaturedItemCost", "BargainBinCost", "MysteryBoxCost",
                        )
                    }
                ov_tuples = []
                seen = set()
                for vn, val in opt_vars.items():
                    vid = self.id("var_name", vn)
                    if vid > 1 and (-1, vid) not in seen:
                        seen.add((-1, vid))
                        v = int(val)
                        ov_tuples.append((-1, vid, v, v, v, S.VarFlag.LOCSTRING))
                mat = _var_matrix(ov_tuples)
                if mat is not None:
                    self.b.attach_vars(T.OPTIONS, opt_row, mat)
                if ev_vocab == "ENDLESS_CONVEYOR":
                    ec_suf = str(lk).rsplit(".", 1)[-1]
                    if ec_suf == "CAVIAR":
                        opt_vars = {k: v for k, v in opt_vars.items() if k in ("CaviarMaxHp", "Gold")}
                    elif ec_suf == "CLAM_ROLL":
                        opt_vars = {k: v for k, v in opt_vars.items() if k in ("ClamRollHeal", "Gold")}
                    elif ec_suf == "GOLDEN_FYSH":
                        opt_vars = {k: v for k, v in opt_vars.items() if k == "GoldenFyshGold"}
                    elif ec_suf == "OBSERVE_CHEF":
                        opt_vars = {"Gold": int(opt_vars.get("Gold", 40))}
                    elif ec_suf == "LEAVE":
                        opt_vars = {}
                    else:
                        opt_vars = {k: v for k, v in opt_vars.items() if k == "Gold"}
                if not is_enabled:
                    continue
                if ev_vocab == "TINKER_TIME":
                    tt_pair = tt_type_map.get(tt_opt) or tt_rider_map.get(tt_opt)
                    if tt_pair is not None:
                        ms_cid = self.id("card", "MAD_SCIENCE")
                        cr_ms = self._emit_card(
                            "MAD_SCIENCE",
                            False,
                            S.Zone.OFFER,
                            i,
                            meta={"tinker_type": tt_pair[0], "tinker_rider": tt_pair[1]},
                            aux=-1,
                        )
                        self.b.attach(T.REFS, opt_row, np.array([[0, 0, S.RefCategory.CARD, ms_cid, T.CARDS, cr_ms]], dtype=np.int64))
                        continue
                refs = []
                tv = dict(opt.get("text_vars") or ())
                rc_raw = tv.get("RandomCard")
                if rc_raw and isinstance(rc_raw, str):
                    cname = rc_raw.removesuffix(".title")
                    cid_rc = self.id("card", cname)
                    if cid_rc > 1:
                        up_rc = False
                        enc_rc = None
                        meta_rc = None
                        sb_idx = self.s.get("slippery_bridge_deck_idx") if ev_vocab == "SLIPPERY_BRIDGE" else None
                        deck_det_ev = self.s.get("deck_detailed") or ()
                        deck_meta_ev = self.s.get("deck_meta") or ()
                        if sb_idx is not None and 0 <= int(sb_idx) < len(deck_det_ev):
                            dn, dup, deid, deamt, _ = deck_det_ev[int(sb_idx)]
                            if self.id("card", dn) == cid_rc:
                                cname = dn
                                up_rc = int(dup)
                                enc_rc = (deid, deamt) if deid else None
                                dm_sb = deck_meta_ev[int(sb_idx)] if int(sb_idx) < len(deck_meta_ev) else None
                                meta_rc = dict(dm_sb) if dm_sb else None
                        else:
                            for di, (dn, dup, deid, deamt, _) in enumerate(deck_det_ev):
                                if self.id("card", dn) == cid_rc:
                                    up_rc = int(dup)
                                    enc_rc = (deid, deamt) if deid else None
                                    dm_rc = deck_meta_ev[di] if di < len(deck_meta_ev) else None
                                    meta_rc = dict(dm_rc) if dm_rc else None
                                    break
                        cr_rc = self._emit_card(cname, up_rc, S.Zone.OFFER, i, meta=meta_rc, enchant=enc_rc, aux=-1)
                        refs.append([0, 0, S.RefCategory.CARD, cid_rc, T.CARDS, cr_rc])
                suf_ev = str(lk).rsplit(".", 1)[-1] if "." in str(lk) else str(opt.get("option_id") or "").upper()
                if ev_vocab == "THE_FUTURE_OF_POTIONS" and suf_ev == "POTION":
                    pname_fp = (tv.get("Potion") or tv.get("potion") or "").removesuffix(".title")
                    if not pname_fp:
                        pots_fp = self.s.get("potions") or ()
                        if 0 <= i < len(pots_fp):
                            pname_fp = pots_fp[i]
                    self._emit_offer_ref(i, "potion", pname_fp, refs)
                elif ev_vocab == "RELIC_TRADER":
                    rt_pref = {"TOP": "Top", "MIDDLE": "Middle", "BOTTOM": "Bottom"}.get(suf_ev)
                    if rt_pref:
                        owned_r = (tv.get(f"{rt_pref}RelicOwned") or "").removesuffix(".title")
                        new_r = (tv.get(f"{rt_pref}RelicNew") or "").removesuffix(".title")
                        self._emit_offer_ref(i, "relic", owned_r, refs)
                        self._emit_offer_ref(i, "relic", new_r, refs)
                elif ev_vocab == "RANWID_THE_ELDER":
                    if suf_ev == "POTION":
                        pname_rw = (tv.get("Potion") or tv.get("potion") or "").removesuffix(".title")
                        if not pname_rw:
                            pots_rw = self.s.get("potions") or ()
                            if pots_rw:
                                pname_rw = pots_rw[0]
                        self._emit_offer_ref(i, "potion", pname_rw, refs)
                    elif suf_ev == "RELIC":
                        rname_rw = (tv.get("Relic") or tv.get("relic") or "").removesuffix(".title")
                        self._emit_offer_ref(i, "relic", rname_rw, refs)
                elif ev_vocab == "MUSEUM_OF_TORTURE" and suf_ev == "TAKE":
                    rname_mt = (tv.get("Relic") or tv.get("relic") or "TORMENTOUS_COLLAR").removesuffix(".title")
                    self._emit_offer_ref(i, "relic", rname_mt, refs)
                elif ev_vocab == "STONE_OF_ALL_TIME" and suf_ev == "LIFT":
                    pname_so = (tv.get("DrinkRandomPotion") or "").removesuffix(".title")
                    self._emit_offer_ref(i, "potion", pname_so, refs)
                elif ev_vocab == "WELCOME_TO_WONGOS" and suf_ev == "FEATURED_ITEM":
                    rname_ww = (tv.get("RandomRelic") or "").removesuffix(".title")
                    self._emit_offer_ref(i, "relic", rname_ww, refs)
                else:
                    sub_key = lk.split(".pages.", 1)[1] if ".pages." in str(lk) else suf_ev
                    tips = _EVENT_OPTION_HOVER_TIPS.get((ev_vocab, sub_key)) or _EVENT_OPTION_HOVER_TIPS.get((ev_vocab, suf_ev), ())
                    for kind_t, name_t in tips:
                        self._emit_offer_ref(i, kind_t, name_t, refs)
                if refs:
                    refs = [x for x in refs if x[2] == S.RefCategory.CARD] + [
                        x for x in refs if x[2] != S.RefCategory.CARD
                    ]
                    self.b.attach(T.REFS, opt_row, np.array(refs, dtype=np.int64))

    def _encode_rest_options(self):
        if self.virtual_rest_proceed:
            self.g[G.REST_FLAGS] = S.RestFlag.CHOSEN
            return
        opts = self.s.get("rest_options") or []
        any_enabled = False
        for i, o in enumerate(opts):
            oid = o["option_id"]
            enabled = bool(o.get("enabled", True))
            any_enabled |= enabled
            opt_row = self.add(
                T.OPTIONS,
                kind=S.OptionKind.REST_OPTION,
                pos=i,
                key_id=self.id("rest_option", oid),
                flags=0 if enabled else S.OptionFlag.LOCKED,
                price=-1,
                amount=-1,
                group=-1,
            )
            self.rest_opt_rows[o.get("idx", i)] = opt_row
            if oid == "HEAL":
                has_active_pillow = any(
                    normalized(e[0]) == "REGALPILLOW" and not bool(e[3])
                    for e in (self.s.get("relic_states") or ())
                )
                heal_amt = int(self.s["max_hp"] * 0.30) + (15 if has_active_pillow else 0)
                vid = self.id("var_name", "Heal")
                if vid > 1:
                    self.b.attach_vars(
                        T.OPTIONS,
                        opt_row,
                        _var_matrix([(-1, vid, heal_amt, heal_amt, heal_amt, S.VarFlag.LOCSTRING)]),
                    )
            elif oid == "KINDLE":
                vid = self.id("var_name", "RekindleAmount")
                if vid > 1:
                    self.b.attach_vars(
                        T.OPTIONS,
                        opt_row,
                        _var_matrix([(-1, vid, 5, 5, 5, S.VarFlag.LOCSTRING)]),
                    )
            elif oid == "LIFT":
                girya_lifted = 0
                for entry_r in (self.s.get("relic_states") or ()):
                    rid_r = self.id("relic", entry_r[0])
                    rn_r = self.assets.vocab.name("relic", rid_r) if rid_r > 1 else entry_r[0]
                    if rn_r == "GIRYA":
                        girya_lifted = max(0, int(entry_r[7] if len(entry_r) > 7 else entry_r[1]))
                        break
                lifts_left = max(0, 3 - girya_lifted)
                vid = self.id("var_name", "LiftsLeft")
                if vid > 1:
                    self.b.attach_vars(
                        T.OPTIONS,
                        opt_row,
                        _var_matrix([(-1, vid, lifts_left, lifts_left, lifts_left, S.VarFlag.LOCSTRING)]),
                    )
        self.g[G.REST_FLAGS] = (S.RestFlag.HAS_OPTIONS if any_enabled else 0) | (
            S.RestFlag.CHOSEN if self.s.get("rest_site_taken", 0) > 0 else 0
        )

    def _encode_reward_options(self):
        if "PickRelicReward" in {a["kind"] for a in self.actions}:
            act = next(a for a in self.actions if a["kind"] == "PickRelicReward")
            rid = self.id("relic", act.get("relic"))
            rr = self.add(
                T.RELICS,
                zone=S.ItemZone.OFFER,
                pos=0,
                relic_id=rid,
                counter=-1,
                status=self.id("enum:RelicStatus", "Normal"),
            )
            self._model_vars(T.RELICS, rr, self.assets.relics, rid)
            opt_row = self.add(
                T.OPTIONS,
                kind=S.OptionKind.REWARD_ITEM,
                pos=0,
                key_id=self.id("enum:RewardType", "Relic"),
                price=-1,
                amount=-1,
                group=-1,
                ref_table=T.RELICS,
                ref_row=rr,
            )
            self.reward_opt_rows["RELIC_SINGLE"] = opt_row
            self.g[G.REWARD_FLAGS] = (
                0 if any(a["kind"] == "SkipRelic" for a in self.actions) else S.RewardFlag.NO_SKIP
            )
            return

        screen = self.s.get("reward_screen") or []
        belt_full = len(self.s["potions"]) >= self.s["potion_slots"]
        for entry in screen:
            rk = entry["kind"]
            idx = int(entry["index"])
            rname = _REWARD_KEY_MAP.get(rk, rk)
            key_id = self.id("enum:RewardType", rname)
            amt = entry.get("amount", -1) if rk == "gold" else -1
            ref_t, ref_r, flags = -1, -1, 0
            if rk == "potion" and entry.get("potion"):
                pid = self.id("potion", entry["potion"])
                ref_t = T.POTIONS
                ref_r = self.add(T.POTIONS, zone=S.ItemZone.OFFER, slot=idx, potion_id=pid)
                self._model_vars(T.POTIONS, ref_r, self.assets.potions, pid)
                if belt_full:
                    flags |= S.OptionFlag.LOCKED
            elif rk in ("relic", "chest_relic") and entry.get("relic"):
                rid = self.id("relic", entry["relic"])
                ref_t = T.RELICS
                ref_r = self.add(
                    T.RELICS,
                    zone=S.ItemZone.OFFER,
                    pos=idx,
                    relic_id=rid,
                    counter=-1,
                    status=self.id("enum:RelicStatus", "Normal"),
                    flags=S.RelicFlag.WAX if entry.get("is_wax") else 0,
                )
                self._model_vars(T.RELICS, ref_r, self.assets.relics, rid)
            elif rk == "special_card" and entry.get("card"):
                ref_t = T.CARDS
                eid_sc = entry.get("enchant_id")
                enc_sc = (eid_sc, int(entry.get("enchant_amount", 1))) if eid_sc else None
                ref_r = self._emit_card(
                    entry["card"],
                    entry.get("upgraded", False),
                    S.Zone.OFFER,
                    idx,
                    enchant=enc_sc,
                    replay=entry.get("replay_count"),
                    aux=-1,
                )
            opt_row = self.add(
                T.OPTIONS,
                kind=S.OptionKind.REWARD_ITEM,
                pos=idx,
                key_id=key_id,
                flags=flags,
                price=-1,
                amount=amt,
                group=-1,
                ref_table=ref_t,
                ref_row=ref_r,
            )
            self.reward_opt_rows[idx] = opt_row
        self.g[G.REWARD_FLAGS] = (
            0 if any(a["kind"] == "ProceedRewards" for a in self.actions) else S.RewardFlag.NO_SKIP
        )

    def _encode_card_reward(self):
        can_skip = bool(self.s.get("card_reward_can_skip")) or any(
            a["kind"] == "PickCardReward" and a["idx"] is None for a in self.actions
        )
        can_reroll = any(a["kind"] == "RerollCardReward" for a in self.actions)
        self.g[G.CARD_REWARD_FLAGS] = (S.CardRewardFlag.CAN_SKIP if can_skip else 0) | (
            S.CardRewardFlag.CAN_REROLL if can_reroll else 0
        )
        cr_encs = self.s.get("card_reward_enchantments") or []
        for i, (name, up) in enumerate(self.s.get("card_rewards", [])):
            enc = cr_encs[i] if i < len(cr_encs) else None
            self.offer_card_rows[i] = self._emit_card(
                name, up, S.Zone.OFFER, i, enchant=enc, aux=-1
            )
        alts = []
        if can_skip:
            alts.append("SKIP")
        if can_reroll:
            alts.append("REROLL")
        if any(a["kind"] == "SacrificeCardReward" for a in self.actions):
            alts.append("SACRIFICE")
        for pos, alt in enumerate(alts):
            self.card_reward_alt_rows[alt] = self.add(
                T.OPTIONS,
                kind=S.OptionKind.CARD_REWARD_ALT,
                pos=pos,
                key_id=self.id("card_reward_alt", alt),
                price=-1,
                amount=-1,
                group=-1,
            )

    def _encode_bundle_options(self):
        bundles = self.s.get("card_reward_bundles") or []
        can_skip = any(a["kind"] == "PickCardReward" and a["idx"] is None for a in self.actions)
        self.g[G.BUNDLE_FLAGS] = S.BundleFlag.CAN_SKIP if can_skip else 0
        card_rows = []
        for b_idx, cards in enumerate(bundles):
            b_rows = []
            for k, name in enumerate(cards):
                b_rows.append(self._emit_card(name, False, S.Zone.OFFER, k, aux=b_idx))
            card_rows.append(b_rows)
        for b_idx, cards in enumerate(bundles):
            opt_row = self.add(
                T.OPTIONS,
                kind=S.OptionKind.BUNDLE,
                pos=b_idx,
                key_id=0,
                price=-1,
                amount=-1,
                group=b_idx,
            )
            self.bundle_opt_rows[b_idx] = opt_row
            refs = [
                [0, 0, S.RefCategory.CARD, self.id("card", name), T.CARDS, cr]
                for name, cr in zip(cards, card_rows[b_idx])
            ]
            if refs:
                self.b.attach(T.REFS, opt_row, np.array(refs, dtype=np.int64))

    def _encode_shop_options(self):
        shop = self.s.get("shop")
        if not shop:
            return
        self.g[G.SHOP_FLAGS] = S.ShopFlag.FAKE_MERCHANT if shop.get("fake_merchant") else 0
        gold = self.s["gold"]
        has_parasol = any(normalized(r) == "LORDSPARASOL" for r in (self.s.get("relics") or ()))
        belt_full = len(self.s["potions"]) >= self.s["potion_slots"]
        pos = 0

        for entry in list(shop.get("cards", [])) + list(shop.get("colorless_cards", [])):
            stocked = bool(entry.get("stocked") and entry.get("card"))
            price = int(entry.get("price", -1))
            sold_price = self.shop_sold_prices.get(("card", entry["idx"]), -1)
            eff_price = price if stocked else sold_price
            flags = 0
            if stocked:
                flags |= S.OptionFlag.STOCKED
            if (eff_price >= 0 and gold >= eff_price) or (not stocked and has_parasol):
                flags |= S.OptionFlag.AFFORDABLE
            if entry.get("on_sale"):
                flags |= S.OptionFlag.ON_SALE
            ref_t, ref_r = -1, -1
            if stocked:
                eid = entry.get("enchant_id")
                ref_t = T.CARDS
                ref_r = self._emit_card(
                    entry["card"],
                    entry.get("upgraded", False),
                    S.Zone.OFFER,
                    pos,
                    enchant=(eid, entry.get("enchant_amount", 1)) if eid else None,
                    aux=-1,
                )
            opt_row = self.add(
                T.OPTIONS,
                kind=S.OptionKind.SHOP_ENTRY,
                pos=pos,
                key_id=self.id("shop_section", entry["section"]),
                flags=flags,
                price=price if stocked else -1,
                amount=-1,
                group=-1,
                ref_table=ref_t,
                ref_row=ref_r,
            )
            self.shop_card_opt_rows[entry["idx"]] = opt_row
            pos += 1

        for entry in shop.get("relics", []):
            stocked = bool(entry.get("stocked") and entry.get("relic"))
            price = int(entry.get("price", -1))
            sold_price = self.shop_sold_prices.get(("relic", entry["idx"]), -1)
            eff_price = price if stocked else sold_price
            flags = 0
            if stocked:
                flags |= S.OptionFlag.STOCKED
            if (eff_price >= 0 and gold >= eff_price) or (not stocked and has_parasol):
                flags |= S.OptionFlag.AFFORDABLE
            ref_t, ref_r = -1, -1
            if stocked:
                rid = self.id("relic", entry["relic"])
                ref_t = T.RELICS
                ref_r = self.add(
                    T.RELICS,
                    zone=S.ItemZone.OFFER,
                    pos=pos,
                    relic_id=rid,
                    counter=-1,
                    status=self.id("enum:RelicStatus", "Normal"),
                )
                self._model_vars(T.RELICS, ref_r, self.assets.relics, rid)
            opt_row = self.add(
                T.OPTIONS,
                kind=S.OptionKind.SHOP_ENTRY,
                pos=pos,
                key_id=self.id("shop_section", "RELIC"),
                flags=flags,
                price=price if stocked else -1,
                amount=-1,
                group=-1,
                ref_table=ref_t,
                ref_row=ref_r,
            )
            self.shop_relic_opt_rows[entry["idx"]] = opt_row
            pos += 1

        for entry in shop.get("potions", []):
            stocked = bool(entry.get("stocked") and entry.get("potion"))
            price = int(entry.get("price", -1))
            sold_price = self.shop_sold_prices.get(("potion", entry["idx"]), -1)
            eff_price = price if stocked else sold_price
            flags = 0
            if stocked:
                flags |= S.OptionFlag.STOCKED
                if belt_full and (self.cmd.flags & S.ResetFlag.CALC6_TRUTH):
                    flags |= S.OptionFlag.LOCKED
            if (eff_price >= 0 and gold >= eff_price) or (not stocked and has_parasol):
                flags |= S.OptionFlag.AFFORDABLE
            ref_t, ref_r = -1, -1
            if stocked:
                pid = self.id("potion", entry["potion"])
                ref_t = T.POTIONS
                ref_r = self.add(T.POTIONS, zone=S.ItemZone.OFFER, slot=pos, potion_id=pid)
                self._model_vars(T.POTIONS, ref_r, self.assets.potions, pid)
            opt_row = self.add(
                T.OPTIONS,
                kind=S.OptionKind.SHOP_ENTRY,
                pos=pos,
                key_id=self.id("shop_section", "POTION"),
                flags=flags,
                price=price if stocked else -1,
                amount=-1,
                group=-1,
                ref_table=ref_t,
                ref_row=ref_r,
            )
            self.shop_potion_opt_rows[entry["idx"]] = opt_row
            pos += 1

        if not shop.get("fake_merchant"):
            stocked = not shop.get("removal_used", False)
            cur_price = int(shop.get("removal_cost", 75))
            aff_price = cur_price if stocked else int(self.shop_sold_prices.get(("removal", 0), cur_price))
            flags = 0
            if stocked:
                flags |= S.OptionFlag.STOCKED
            if gold >= aff_price:
                flags |= S.OptionFlag.AFFORDABLE
            self.shop_removal_opt_row = self.add(
                T.OPTIONS,
                kind=S.OptionKind.SHOP_ENTRY,
                pos=pos,
                key_id=self.id("shop_section", "CARD_REMOVAL"),
                flags=flags,
                price=cur_price if stocked else -1,
                amount=-1,
                group=-1,
            )

    def _encode_treasure_options(self):
        if self.s["phase"] == "Rewards":
            for entry in self.s.get("reward_screen") or []:
                if entry.get("relic"):
                    idx = int(entry["index"])
                    rid = self.id("relic", entry["relic"])
                    rr = self.add(
                        T.RELICS,
                        zone=S.ItemZone.OFFER,
                        pos=idx,
                        relic_id=rid,
                        counter=-1,
                        status=self.id("enum:RelicStatus", "Normal"),
                        flags=(S.RelicFlag.WAX if entry.get("is_wax") else 0),
                    )
                    self._model_vars(T.RELICS, rr, self.assets.relics, rid)
                    self.treasure_opt_rows[idx] = self.add(
                        T.OPTIONS,
                        kind=S.OptionKind.TREASURE_RELIC,
                        pos=idx,
                        key_id=0,
                        price=-1,
                        amount=-1,
                        group=-1,
                        ref_table=T.RELICS,
                        ref_row=rr,
                    )
            return
        relics = list(self.s.get("boss_relic_options") or [])
        if not relics:
            relics = [
                a["relic"]
                for a in self.actions
                if a["kind"] == "PickRelicReward" and a.get("relic")
            ]
        for i, relic_name in enumerate(relics):
            rid = self.id("relic", relic_name)
            rr = self.add(
                T.RELICS,
                zone=S.ItemZone.OFFER,
                pos=i,
                relic_id=rid,
                counter=-1,
                status=self.id("enum:RelicStatus", "Normal"),
            )
            self._model_vars(T.RELICS, rr, self.assets.relics, rid)
            self.treasure_opt_rows[i] = self.add(
                T.OPTIONS,
                kind=S.OptionKind.TREASURE_RELIC,
                pos=i,
                key_id=0,
                price=-1,
                amount=-1,
                group=-1,
                ref_table=T.RELICS,
                ref_row=rr,
            )

    def map(self, coord):
        self.b.flags |= S.FrameFlag.HAS_MAP
        visited = set(self.s["visited"])
        start_coord = self.s.get("map_start_coord")
        if start_coord is not None and not self.s.get("pending_ancient_entry") and tuple(start_coord) != tuple(coord):
            visited.add(tuple(start_coord))
        moves = {a["col"] for a in self.actions if a["kind"] == "Move"}
        move_coords = {
            (a["row"], a["node_col"])
            for a in self.actions
            if a["kind"] == "Move" and "row" in a and "node_col" in a
        }
        children = {dst for src, dst in self.s["map_edges"] if src == coord}
        has_winged_boots = any(
            normalized(rentry[0]) == "WINGEDBOOTS"
            and not bool(rentry[3])
            and int(rentry[7] if len(rentry) > 7 else rentry[1]) > 0
            for rentry in (self.s.get("relic_states") or ())
        )
        seen_boss = False
        quest_coord = (
            tuple(self.s["spoils_quest_coord"])
            if self.s.get("spoils_quest_coord")
            and self.s.get("act_index") == 2
            and any(c[0] == "SPOILS_MAP" for c in self.s.get("deck", ()))
            else None
        )
        fur_coat_coords = {tuple(x) for x in (self.s.get("fur_coat_coords") or ())}
        for r, col, name in sorted(self.s["map_nodes"], key=lambda p: (p[2] == "Boss", p[0], p[1])):
            pos = (r, col)
            reachable = (
                (pos in move_coords)
                if move_coords
                else (
                    (col in moves and r == max(1, coord[0] + 1) and name != "Boss")
                    if moves
                    else (
                        pos in children
                        or (
                            has_winged_boots
                            and not self.s.get("pending_ancient_entry")
                            and coord[0] >= 1
                            and r == coord[0] + 1
                            and name != "Boss"
                        )
                    )
                )
            )
            state = (
                S.MapNodeState.CURRENT
                if pos == coord
                else S.MapNodeState.VISITED
                if pos in visited
                else S.MapNodeState.REACHABLE
                if reachable
                else S.MapNodeState.NORMAL
            )
            flag = S.MapNodeFlag.START if r == 0 else 0
            if name == "Boss":
                flag = S.MapNodeFlag.SECOND_BOSS if seen_boss else S.MapNodeFlag.BOSS
                seen_boss = True
            if pos == quest_coord or pos in fur_coat_coords:
                flag |= S.MapNodeFlag.QUEST
            resolved_room = 0
            if name == "Unknown" and (pos == coord or pos in visited):
                rt = self.resolved_rooms.get((self.s["act_index"], r, col))
                if rt:
                    resolved_room = self.id("enum:RoomType", rt)
            self.nodes[pos] = self.add(
                T.MAP_NODES,
                row=r,
                col=col,
                point_type=self.id("enum:MapPointType", name),
                state=state,
                flags=flag,
                resolved_room=resolved_room,
            )
        edges = {
            (self.nodes[src], self.nodes[dst])
            for src, dst in self.s["map_edges"]
            if src in self.nodes and dst in self.nodes
        }
        for src, dst in sorted(edges):
            self.add(T.MAP_EDGES, from_node_row=src, to_node_row=dst)

    def _add_creature_row(self, kind, pos, model, hp, max_hp, block, alive, poison_next=0, hp_display="Normal", slot_id=0):
        return self.add(
            T.CREATURES,
            kind=kind,
            pos=pos,
            seat=-1 if kind == S.CreatureKind.ENEMY else 0,
            model_id=model,
            hp=hp,
            max_hp=max_hp,
            hp_display=self.id("enum:HpDisplay", hp_display),
            block=block,
            alive=alive,
            hittable=alive,
            slot_id=slot_id,
            poison_next_turn=poison_next,
        )

    def _resolve_applier_row(self, tag):
        if tag == 0:
            return 0
        if tag == 1:
            return self.pet_row
        if tag >= 100:
            return self.foes.get(tag - 100, -1)
        return -1

    def _resolve_applier_sym(self, sym):
        if sym == -1 or sym is None:
            return -1
        if sym == "player":
            return 0
        if isinstance(sym, tuple) and len(sym) == 2:
            if sym[0] == "enemy":
                return self.foes.get(sym[1], -1)
            if sym[0] == "pet":
                return self.pet_row if self.pet_row >= 0 else -1
        return -1

    def _to_applier_sym(self, arow):
        if arow < 0:
            return -1
        if arow == 0:
            return "player"
        return self.creature_slot_by_row.get(arow, -1)

    def _infer_applier_row(self, row, name, ptype, applier_tag, living_enemy_rows, owner_name=None, amount=None, all_powers=()):
        n_up = str(name).upper()
        norm_base = normalized(name).removesuffix("POWER")
        if applier_tag == -2:
            return -1
        if applier_tag >= 0:
            return self._resolve_applier_row(applier_tag)
        if (
            n_up.endswith("DOMINION")
            or n_up.endswith("DOMINION_POWER")
            or n_up in ("YOU_ARE_MINE", "YOU_ARE_MINE_POWER")
            or norm_base in (
                "DIEFORYOU",
                "POSSESSSPEED",
                "POSSESSSTRENGTH",
                "TAINTED",
                "HEIST",
                "WUPPYSLOYALTY",
                "STOCK",
                "BATTLEWORNDUMMYTIMELIMIT",
            )
            or (norm_base == "MINION" and normalized(owner_name or "") in ("PARAFRIGHT", "EYEWITHTEETH"))
        ):
            return -1
        if row != 0 and norm_base == "STRENGTH" and amount is not None and amount < 0:
            return 0
        if row == 0 and norm_base == "FOCUS" and amount is not None and amount < 0:
            return 0
        if row == 0 and norm_base in ("STRENGTH", "DEXTERITY") and amount is not None and amount < 0:
            for pw_entry in all_powers:
                pw_nb = normalized(pw_entry[0]).removesuffix("POWER")
                if pw_nb == "TENDER":
                    t_pid = self.id("power", pw_entry[0])
                    cached_t = next(
                        (v for k, v in self.power_appliers.items() if k[0] == "player" and k[1] == t_pid),
                        None,
                    )
                    if cached_t is not None:
                        t_row = self._resolve_applier_sym(cached_t)
                        if t_row >= 0:
                            return t_row
                    t_tag = pw_entry[2] if len(pw_entry) >= 3 else -1
                    if t_tag >= 0:
                        return self._resolve_applier_row(t_tag)
                    hk_row = next(
                        (er for er in living_enemy_rows if normalized(self.creature_name_by_row.get(er, "")) == "HUNTERKILLER"),
                        -1,
                    )
                    if hk_row >= 0:
                        return hk_row
        if ptype == "Buff":
            if row != 0 and norm_base == "RITUAL":
                return row if normalized(owner_name or "") == "CALCIFIEDCULTIST" else -1
            return row
        if row != 0:
            if norm_base in _ENEMY_INNATE_POWERS:
                return row
            return 0
        if n_up in (
            "NO_DRAW", "NO_DRAW_POWER",
            "NO_BLOCK", "NO_BLOCK_POWER",
            "BIAS", "BIAS_POWER",
            "BIASED_COGNITION", "BIASED_COGNITION_POWER",
            "WRAITH_FORM", "WRAITH_FORM_POWER",
            "STRENGTH_DOWN", "STRENGTH_DOWN_POWER",
            "DEXTERITY_DOWN", "DEXTERITY_DOWN_POWER",
            "FOCUS_DOWN", "FOCUS_DOWN_POWER",
            "HYPERBEAM_FOCUS_DOWN", "HYPERBEAM_FOCUS_DOWN_POWER",
            "FADE", "FADE_POWER",
            "MIND_ROT", "MIND_ROT_POWER",
            "SLOTH", "SLOTH_POWER",
            "DISINTEGRATION", "DISINTEGRATION_POWER",
            "WASTE_AWAY", "WASTE_AWAY_POWER",
            "BORROWED_TIME", "BORROWED_TIME_POWER",
            "NEUROSURGE", "NEUROSURGE_POWER",
            "CONFUSED", "CONFUSED_POWER",
            "THE_GAMBIT", "THE_GAMBIT_POWER",
            "ENCORE", "ENCORE_POWER",
        ):
            return 0
        return -1

    def _attach_creature_extras(
        self,
        row,
        powers,
        intents=None,
        owner_name=None,
        move_id=None,
        living_enemy_rows=None,
        swipe_card=None,
        nightmare_cards=None,
        entity_key=None,
    ):
        if powers:
            rows = self.b.new_rows(T.POWERS, len(powers))
            for i, entry in enumerate(powers):
                name, amount = entry[0], entry[1]
                applier_tag = entry[2] if len(entry) >= 3 else -1
                p_uid = entry[5] if len(entry) >= 6 else None
                pid = self.id("power", name)
                pinfo = self.assets.powers.get(str(pid), {})
                stack_type = pinfo.get("stack_type", "Counter")
                if name in ("SHRINK", "SHRINK_POWER") and amount < 0:
                    stack_type = "Single"
                elif name in ("MONOLOGUE", "MONOLOGUE_POWER"):
                    stack_type = "Counter" if amount > 0 else "None"
                ptype = pinfo.get("type", "Buff")
                if ptype == "Buff" and pinfo.get("allow_negative") and amount < 0:
                    ptype = "Debuff"
                arow = None
                if applier_tag >= 0:
                    arow = self._resolve_applier_row(applier_tag)
                    if entity_key is not None:
                        pk = (entity_key, pid, p_uid)
                        self._seen_power_keys.add(pk)
                        self.power_appliers[pk] = self._to_applier_sym(arow)
                elif entity_key is not None:
                    pk = (entity_key, pid, p_uid)
                    self._seen_power_keys.add(pk)
                    if pk in self.power_appliers:
                        arow = self._resolve_applier_sym(self.power_appliers[pk])
                    if arow is None:
                        arow = self._infer_applier_row(
                            row, name, ptype, applier_tag, living_enemy_rows,
                            owner_name=owner_name, amount=amount, all_powers=powers,
                        )
                        self.power_appliers[pk] = self._to_applier_sym(arow)
                else:
                    arow = self._infer_applier_row(
                        row, name, ptype, applier_tag, living_enemy_rows,
                        owner_name=owner_name, amount=amount, all_powers=powers,
                    )
                rows[
                    i,
                    [
                        S.PowerCol.POWER_ID,
                        S.PowerCol.AMOUNT,
                        S.PowerCol.STACK_TYPE,
                        S.PowerCol.TYPE_NOW,
                        S.PowerCol.APPLIER_ROW,
                        S.PowerCol.VISIBLE_MASK,
                        S.PowerCol.ORDER,
                    ],
                ] = (
                    pid,
                    amount if stack_type == "Counter" else 0,
                    self.id("enum:PowerStackType", stack_type),
                    self.id("enum:PowerType", ptype),
                    arow,
                    1,
                    i,
                )
            prange = self.b.attach(T.POWERS, row, rows)
            nm_map = {int(pi): pinfo_c for pi, pinfo_c in nightmare_cards} if nightmare_cards else {}
            for p_idx_local, (pr_row, entry) in enumerate(zip(prange, powers)):
                name_p, amt_p = entry[0], entry[1]
                pid = self.id("power", name_p)
                raw_amount = entry[3] if len(entry) >= 4 else amt_p
                p_counter = int(entry[4]) if len(entry) >= 5 else 0
                pw_norm_v = normalized(name_p).removesuffix("POWER")
                pinfo = self.assets.powers.get(str(pid), {})
                stack_type_p = pinfo.get("stack_type", "Counter")
                if name_p in ("SHRINK", "SHRINK_POWER") and amt_p < 0:
                    stack_type_p = "Single"
                elif name_p in ("MONOLOGUE", "MONOLOGUE_POWER"):
                    stack_type_p = "Counter" if amt_p > 0 else "None"
                pvars = set(pinfo.get("printed_vars", ()))
                ov = {}
                if "Amount" in pvars or (stack_type_p == "Single" and "{Amount" in (pinfo.get("text") or "")):
                    ov["Amount"] = raw_amount
                if "HitCounter" in pvars and pid == self.assets.c_pw_impaled:
                    ov["HitCounter"] = amt_p
                if pw_norm_v == "SLOW":
                    ov["DisplayAmount"] = amt_p
                    ov["SlowAmount"] = amt_p // 10
                if pw_norm_v == "PANACHE" and "CardsLeft" in pvars and amt_p >= 0:
                    ov["CardsLeft"] = amt_p
                if pw_norm_v == "TORICTOUGHNESS" and "Block" in pvars:
                    ov["Block"] = p_counter
                if pw_norm_v in ("CRIMSONMANTLE", "INFERNO") and "SelfDamage" in pvars:
                    ov["SelfDamage"] = p_counter
                if pw_norm_v == "MONOLOGUE" and "StrengthApplied" in pvars:
                    ov["StrengthApplied"] = p_counter
                if pw_norm_v == "THEBOMB" and "Damage" in pvars and p_counter > 0:
                    ov["Damage"] = p_counter
                if pw_norm_v == "ENCORE" and "PlaysRemaining" in pvars:
                    ov["PlaysRemaining"] = p_counter
                if pw_norm_v == "ENNUI" and "Cards" in pvars:
                    ov["Cards"] = p_counter
                self._model_vars(T.POWERS, pr_row, self.assets.powers, pid, overrides=ov or None)
                pw_norm = normalized(name_p).removesuffix("POWER")
                bound_card = None
                meta_role = 0
                if pw_norm == "SWIPE" and swipe_card:
                    bound_card = swipe_card
                    meta_role = int(S.PubCardMetaRole.POWER_STOLEN_CARD)
                elif pw_norm == "NIGHTMARE" and p_idx_local in nm_map:
                    bound_card = nm_map[p_idx_local]
                    meta_role = int(S.PubCardMetaRole.POWER_NIGHTMARE_CARD)
                if bound_card is not None:
                    pm_row = self._build_pub_card_meta_row(T.POWERS, pr_row, meta_role, bound_card, count=1)
                    if pm_row is not None:
                        if self.cmd.flags & S.ResetFlag.PUBLIC_INPUTS_V2:
                            self.pub_card_meta_rows.append(pm_row)
                        if self.cmd.flags & S.ResetFlag.STRUCTURED_REFS:
                            self.struct_refs.append((
                                T.POWERS, pr_row, int(S.StructRefRole.POWER_CARD),
                                pm_row[3], pm_row[4], pm_row[5], 1,
                            ))
        if intents:
            rows = self.b.new_rows(T.INTENTS, len(intents))
            status_idx = 0
            for i, it in enumerate(intents):
                rows[i, [S.IntentCol.DMG_SEAT0, S.IntentCol.DMG_SEAT1, S.IntentCol.DMG_SEAT2, S.IntentCol.DMG_SEAT3]] = -1
                rows[i, S.IntentCol.IDX] = i
                it_type = self.id("enum:IntentType", it["kind"])
                rows[i, S.IntentCol.INTENT_TYPE] = it_type
                rows[i, S.IntentCol.FLAGS] = S.IntentFlag.HAS_TIP
                if it_type == self.assets.c_intent_status_card and owner_name:
                    cnt = self.assets.lookup_status_count(
                        owner_name, move_id, self.cmd.ascension, status_idx
                    )
                    if cnt > 0:
                        rows[i, S.IntentCol.CARD_COUNT] = cnt
                    status_idx += 1
                if it["kind"] in _ATTACK_INTENTS:
                    rows[i, S.IntentCol.HITS] = it.get("hits", 1)
                    rows[i, S.IntentCol.DMG_SEAT0] = max(0, it.get("effective_damage", 0))
            self.b.attach(T.INTENTS, row, rows)

    def creature(self, kind, pos, model, hp, max_hp, block, alive, powers, intents=None, poison_next=0):
        row = self._add_creature_row(kind, pos, model, hp, max_hp, block, alive, poison_next=poison_next)
        self._attach_creature_extras(row, powers, intents=intents)
        return row

    def _collect_enemy_forecast(
        self, fc_rows, owner_row, enemy, queen_vuln_art_needed=0, player_vuln_ctx=(False, False, False, 0)
    ):
        ename = enemy["species"]
        if enemy.get("is_adhoc_move"):
            shown_ord = -1
        else:
            s_ord = self.assets.lookup_state_ord(ename, enemy.get("shown_move_id"))
            shown_ord = s_ord if s_ord is not None else enemy.get("shown_move_ord", -1)
        is_torch_amalgam = (
            queen_vuln_art_needed > 0 and self.assets.monster_key(ename) == "TORCH_HEAD_AMALGAM"
        )
        for fc in enemy.get("forecast", []):
            if fc.get("unknown"):
                r = [0] * S.FORECAST_N_COLS
                r[S.ForecastCol.OWNER_ROW] = owner_row
                r[S.ForecastCol.DMG_SEAT0] = r[S.ForecastCol.DMG_SEAT1] = r[S.ForecastCol.DMG_SEAT2] = r[S.ForecastCol.DMG_SEAT3] = -1
                r[S.ForecastCol.FLAGS] = S.ForecastFlag.NO_INTENTS
                r[S.ForecastCol.AHEAD] = fc["ahead"]
                r[S.ForecastCol.CLASS] = S.ForecastClass.UNKNOWN
                r[S.ForecastCol.MOVE_ORD] = -1
                r[S.ForecastCol.SHOWN_ORD] = shown_ord
                fc_rows.append(r)
                continue
            m_ord = self.assets.lookup_state_ord(ename, fc.get("move_id"))
            move_ord = m_ord if m_ord is not None else fc["move_ord"]
            its = fc.get("intents") or []
            same_flag = S.ForecastFlag.SAME_AS_SHOWN if fc.get("same_as_shown") else 0
            if not its:
                r = [0] * S.FORECAST_N_COLS
                r[S.ForecastCol.OWNER_ROW] = owner_row
                r[S.ForecastCol.DMG_SEAT0] = r[S.ForecastCol.DMG_SEAT1] = r[S.ForecastCol.DMG_SEAT2] = r[S.ForecastCol.DMG_SEAT3] = -1
                r[S.ForecastCol.FLAGS] = S.ForecastFlag.NO_INTENTS | same_flag
                r[S.ForecastCol.AHEAD] = fc["ahead"]
                r[S.ForecastCol.CAND] = fc["cand"]
                r[S.ForecastCol.N_CAND] = fc["n_cand"]
                r[S.ForecastCol.CLASS] = fc["class"]
                r[S.ForecastCol.PROB] = fc["prob"]
                r[S.ForecastCol.MOVE_ORD] = move_ord
                r[S.ForecastCol.SHOWN_ORD] = shown_ord
                fc_rows.append(r)
                continue
            status_idx = 0
            for k, it in enumerate(its):
                r = [0] * S.FORECAST_N_COLS
                r[S.ForecastCol.OWNER_ROW] = owner_row
                r[S.ForecastCol.IDX] = k
                it_type = self.id("enum:IntentType", it["kind"])
                r[S.ForecastCol.INTENT_TYPE] = it_type
                r[S.ForecastCol.DMG_SEAT0] = r[S.ForecastCol.DMG_SEAT1] = r[S.ForecastCol.DMG_SEAT2] = r[S.ForecastCol.DMG_SEAT3] = -1
                if it_type == self.assets.c_intent_status_card:
                    cnt = self.assets.lookup_status_count(
                        ename, fc.get("move_id"), self.cmd.ascension, status_idx
                    )
                    if cnt > 0:
                        r[S.ForecastCol.CARD_COUNT] = cnt
                    status_idx += 1
                if it["kind"] in _ATTACK_INTENTS:
                    r[S.ForecastCol.HITS] = it.get("hits", 1)
                    dmg = max(0, it.get("effective_damage", 0))
                    if (self.cmd.flags & S.ResetFlag.CALC_STEAM_ERUPTION) and it.get("effective_damage_steam") is not None:
                        dmg = max(0, int(it["effective_damage_steam"]))
                    elif self.cmd.flags & S.ResetFlag.CALC6_TRUTH:
                        if it.get("effective_damage_calc6") is not None:
                            dmg = max(0, int(it["effective_damage_calc6"]))
                        elif is_torch_amalgam:
                            if it.get("effective_damage_queen_vuln") is not None and not player_vuln_ctx[0] and player_vuln_ctx[3] < queen_vuln_art_needed:
                                dmg = max(0, int(it["effective_damage_queen_vuln"]))
                            else:
                                p_vuln, p_deb, p_intang, p_art = player_vuln_ctx
                                if not p_vuln and p_art < queen_vuln_art_needed:
                                    dmg = max(0, int(dmg * (2.0 if p_deb else 1.5)))
                                    if p_intang and dmg > 1:
                                        dmg = 1
                    r[S.ForecastCol.DMG_SEAT0] = dmg
                r[S.ForecastCol.FLAGS] = S.ForecastFlag.HAS_TIP | same_flag
                r[S.ForecastCol.AHEAD] = fc["ahead"]
                r[S.ForecastCol.CAND] = fc["cand"]
                r[S.ForecastCol.N_CAND] = fc["n_cand"]
                r[S.ForecastCol.CLASS] = fc["class"]
                r[S.ForecastCol.PROB] = fc["prob"]
                r[S.ForecastCol.MOVE_ORD] = move_ord
                r[S.ForecastCol.SHOWN_ORD] = shown_ord
                fc_rows.append(r)

    def _encode_action(self, a):
        k = a["kind"]
        t, r, aux = -1, -1, 0
        tgt = self.foes[a["target"]] if a.get("target") is not None else -1
        if k in SIMPLE:
            verb = SIMPLE[k]
        elif k == "PlayCard":
            verb, t, r = V.PLAY_CARD, T.CARDS, self.hand[a["hand_idx"]]
        elif k in POTION:
            verb, t, r = POTION[k], T.POTIONS, self.potions[a["potion_slot"]]
            if k == "DrinkPotion" and a.get("target") is None:
                pid = self.id("potion", a.get("potion"))
                pinfo = self.assets.potions.get(str(pid), {})
                if pinfo.get("target_type") in ("AnyPlayer", "Self"):
                    tgt = 0
        elif k == "Move":
            coord = (
                (a["row"], a["node_col"])
                if ("row" in a and "node_col" in a)
                else (max(1, int(self.g[G.CUR_ROW]) + 1), a["col"])
            )
            verb, t, r = V.TRAVEL, T.MAP_NODES, self.nodes[coord]
        elif k == "PotionSwap":
            slot = a["discard_slot"]
            if slot is None:
                verb = V.SKIP
            else:
                verb, t, r = V.DISCARD_POTION, T.POTIONS, self.potions[slot]
        elif k == "CombatResolveChoiceTakeFirst":
            verb, aux = V.CONFIRM_SELECTION, a["count"]
        elif k == "CombatResolveChoice" and a.get("option") is None:
            choice = self.c.get("pending_choice") or {}
            verb = V.CONFIRM_SELECTION if choice.get("picked") else V.SKIP
        elif k == "ConfirmDeckSelection":
            ds = self.s.get("deck_select") or {}
            if ds.get("claws_open") and not ds.get("claws_picked"):
                verb = V.SKIP
            elif ds.get("cancelable"):
                verb = V.CANCEL
            else:
                verb = V.CONFIRM_SELECTION
        elif k == "GrantDeckCard" and not a.get("card"):
            verb = V.CONFIRM_SELECTION
        elif k == "PickCardReward":
            if self.kind == S.Kind.BUNDLE:
                if a["idx"] is None:
                    verb = V.SKIP
                else:
                    verb, t, r = V.CHOOSE_OPTION, T.OPTIONS, self.bundle_opt_rows[a["idx"]]
            elif self.kind == S.Kind.CARD_SELECT:
                verb = V.SKIP
            elif a["idx"] is None:
                verb, t, r = V.CHOOSE_OPTION, T.OPTIONS, self.card_reward_alt_rows["SKIP"]
            else:
                verb, t, r = V.PICK_OFFER_CARD, T.CARDS, self.offer_card_rows[a["idx"]]
        elif k == "RerollCardReward":
            verb, t, r = V.CHOOSE_OPTION, T.OPTIONS, self.card_reward_alt_rows["REROLL"]
        elif k == "SacrificeCardReward":
            verb, t, r = V.CHOOSE_OPTION, T.OPTIONS, self.card_reward_alt_rows["SACRIFICE"]
        elif k == "EventChoice":
            verb, t, r = V.CHOOSE_OPTION, T.OPTIONS, self.event_opt_rows[a["idx"]]
        elif k == "RestOption":
            verb, t, r = V.CHOOSE_OPTION, T.OPTIONS, self.rest_opt_rows[a["idx"]]
        elif k == "TakeReward":
            opt_map = self.treasure_opt_rows if self.kind == S.Kind.TREASURE else self.reward_opt_rows
            verb, t, r = V.CHOOSE_OPTION, T.OPTIONS, opt_map[a["idx"]]
        elif k == "ProceedRewards":
            verb = (
                V.SKIP
                if (self.kind == S.Kind.TREASURE and (self.s.get("reward_screen") or []))
                else V.PROCEED
            )
        elif k == "PickRelicReward":
            opt_row = (
                self.treasure_opt_rows[0]
                if self.kind == S.Kind.TREASURE
                else self.reward_opt_rows["RELIC_SINGLE"]
            )
            verb, t, r = V.CHOOSE_OPTION, T.OPTIONS, opt_row
        elif k == "SkipRelic":
            verb = V.SKIP if self.kind == S.Kind.TREASURE else V.PROCEED
        elif k == "PickBossRelic":
            verb, t, r = V.CHOOSE_OPTION, T.OPTIONS, self.event_opt_rows[a["idx"]]
        elif k == "ShopBuyCard":
            verb, t, r = V.CHOOSE_OPTION, T.OPTIONS, self.shop_card_opt_rows[a["idx"]]
        elif k == "ShopBuyRelic":
            verb, t, r = V.CHOOSE_OPTION, T.OPTIONS, self.shop_relic_opt_rows[a["idx"]]
        elif k == "ShopBuyPotion":
            verb, t, r = V.CHOOSE_OPTION, T.OPTIONS, self.shop_potion_opt_rows[a["idx"]]
        elif k == "CrystalClick":
            verb, t, r = V.CRYSTAL_CLICK, T.CELLS, self.crystal_cell_rows[a["cell_idx"]]
            aux = self.id("enum:CrystalSphereToolType", a["tool"])
        else:
            raise KeyError(f"Unhandled action kind in _encode_action: {a}")
        return (int(verb), 0, int(t), r, tgt, aux), a["index"]

    def encode_actions(self):
        if (
            not self.actions
            and self.virtual_event_proceed is None
            and not self.virtual_rest_proceed
            and not self.virtual_treasure_proceed
            and self.virtual_architect is None
            and self.virtual_enchant_state is None
        ):
            return []
        entries = []

        # Map SELECT_CARD actions from constructed choice_action_rows
        for cr, act_idx in self.choice_action_rows:
            entries.append(((int(V.SELECT_CARD), 0, int(T.CARDS), cr, -1, 0), act_idx))

        if self.virtual_shop_remove and self.kind == S.Kind.CARD_SELECT:
            entries.append(((int(V.CANCEL), 0, -1, -1, -1, 0), ("CANCEL_SHOP_REMOVE",)))
            if self.virtual_shop_remove_selected is not None:
                entries.append(((int(V.CONFIRM_SELECTION), 0, -1, -1, -1, 0), ("CONFIRM_SHOP_REMOVE",)))

        if self.ooc_select_kind == "SmithCard" and self.virtual_smith_selected is not None:
            entries.append(((int(V.CONFIRM_SELECTION), 0, -1, -1, -1, 0), ("CONFIRM_SMITH_CARD",)))
        if self.ooc_select_kind == "RemoveDeckCard" and self.virtual_cook_final_selected is not None:
            entries.append(((int(V.CONFIRM_SELECTION), 0, -1, -1, -1, 0), ("CONFIRM_COOK_FINAL",)))

        if self.ooc_select_kind == "EnchantDeckCard":
            ve = self.virtual_enchant_state
            pe = (self.s.get("deck_select") or {}).get("pending_enchant")
            if ve is not None:
                if len(ve["picked"]) >= 1:
                    entries.append(((int(V.CONFIRM_SELECTION), 0, -1, -1, -1, 0), ("CONFIRM_OPTIONAL_ENCHANT",)))
            elif pe and pe[2] and self.virtual_enchant_picked >= 1:
                entries.append(((int(V.CONFIRM_SELECTION), 0, -1, -1, -1, 0), ("CONFIRM_OPTIONAL_ENCHANT",)))

        if self.virtual_grant_state is not None and self.kind == S.Kind.CARD_SELECT:
            vg = self.virtual_grant_state
            k = len(vg["picked"])
            if k == 0 and vg["min_pick"] == 0:
                entries.append(((int(V.SKIP), 0, -1, -1, -1, 0), ("CONFIRM_GRANT",)))
            elif k > 0 and k >= vg["min_pick"] and vg["min_pick"] < vg["max_pick"]:
                entries.append(((int(V.CONFIRM_SELECTION), 0, -1, -1, -1, 0), ("CONFIRM_GRANT",)))

        if self.virtual_event_proceed is not None:
            entries.append(((int(V.PROCEED), 0, -1, -1, -1, 0), ("VIRTUAL_EVENT_PROCEED",)))
        if self.virtual_rest_proceed:
            entries.append(((int(V.PROCEED), 0, -1, -1, -1, 0), ("VIRTUAL_REST_PROCEED",)))
        if self.virtual_treasure_proceed:
            entries.append(((int(V.PROCEED), 0, -1, -1, -1, 0), ("VIRTUAL_TREASURE_PROCEED",)))
        if self.virtual_architect is not None and self.architect_opt_row >= 0:
            va = self.virtual_architect
            targ = ("ARCHITECT_NEXT",) if va["step"] < va["dialogues"] else ("ARCHITECT_PROCEED",)
            entries.append(
                ((int(V.CHOOSE_OPTION), 0, int(T.OPTIONS), self.architect_opt_row, -1, 0), targ)
            )

        collapsed_shop_remove = False
        choice_handled = {
            "CombatResolveChoice",
            "RemoveDeckCard",
            "UpgradeDeckCard",
            "SmithCard",
            "TransformDeckCard",
            "EnchantDeckCard",
        }
        for a in self.actions:
            k = a["kind"]
            if (
                self.kind in (S.Kind.CARD_REWARD, S.Kind.BUNDLE, S.Kind.CARD_SELECT)
                and k in ("UsePotionOutOfCombat", "DiscardPotion")
            ):
                continue
            if k == "ShopRemoveCard":
                if self.virtual_shop_remove:
                    continue
                if not collapsed_shop_remove and self.shop_removal_opt_row >= 0:
                    collapsed_shop_remove = True
                    entries.append(
                        (
                            (int(V.CHOOSE_OPTION), 0, int(T.OPTIONS), self.shop_removal_opt_row, -1, 0),
                            ("ENTER_SHOP_REMOVE",),
                        )
                    )
                continue
            if k in choice_handled and a.get("option", 0) is not None:
                continue
            if k == "GrantDeckCard" and (a.get("card") or self.virtual_grant_state is not None):
                continue
            if k == "PickCardReward" and self.kind == S.Kind.CARD_SELECT and a.get("idx") is not None:
                continue
            entries.append(self._encode_action(a))

        entries.sort(key=lambda pair: pair[0])
        seen_keys = set()
        mapping = []
        for row_key, target in entries:
            if row_key in seen_keys:
                continue
            seen_keys.add(row_key)
            verb, seat, table, row, tgt, aux = row_key
            self.add(T.ACTIONS, verb=verb, seat=seat, src_table=table, src_row=row, tgt_row=tgt, aux=aux)
            mapping.append(target)
        return mapping


def _append_extra_trailers(raw, extra_tables):
    """Appends Calc5 / Calc6 trailer tables onto an encoded FrameBuilder payload."""
    base = np.frombuffer(raw, dtype="<i4")
    pos = int(base.size)
    parts = [base]
    for tid, nc, rows in extra_tables:
        a = np.asarray(rows, dtype=np.int64).reshape(-1, nc)
        if a.size and (a.min() < -0x80000000 or a.max() > 0x7FFFFFFF):
            raise ValueError(f"trailer table {tid}: value outside int32")
        a32 = a.astype("<i4")
        data = a32.tobytes()
        h = fnv1a32(data) if data else 0
        entry = np.array(
            [tid, int(len(a32)), int(nc), (pos + S.DIR_STRIDE) * S.WORD, _to_i32_signed(h)],
            dtype="<i4",
        )
        parts.append(entry)
        if a32.size:
            parts.append(a32.ravel())
        pos += S.DIR_STRIDE + int(a32.size)
    out = np.concatenate(parts).copy()
    out[S.H.N_TABLES] += len(extra_tables)
    out[S.H.FRAME_BYTES] = int(out.nbytes)
    return out.tobytes()


def _quantize_unknown_odds(
    unknown_odds,
    blacklist,
    *,
    has_juzu=False,
    dowsing_strips_fights=False,
    lantern_redirect=False,
    golden_compass_active=False,
    force_blacklist_shop=False,
):
    """Exact port of C# ComputeUnknownRoomEffectiveProbsCore -> (probs_5, bl_mask)."""
    bl = set(blacklist)
    if force_blacklist_shop:
        bl.add("Shop")
    bl_mask = (
        (int(S.PubMapNodeOddsFlag.BLACKLIST_SHOP) if "Shop" in bl else 0)
        | (int(S.PubMapNodeOddsFlag.BLACKLIST_MONSTER) if "Monster" in bl else 0)
        | (int(S.PubMapNodeOddsFlag.BLACKLIST_ELITE) if "Elite" in bl else 0)
        | (int(S.PubMapNodeOddsFlag.BLACKLIST_TREASURE) if "Treasure" in bl else 0)
    )
    allowed = {"Monster", "Elite", "Treasure", "Shop", "Event"} - bl
    if has_juzu:
        allowed.discard("Monster")
    if dowsing_strips_fights:
        allowed.discard("Monster")
        allowed.discard("Elite")
    if lantern_redirect or golden_compass_active:
        allowed = {"Event"} if "Event" in allowed else set()
    if not allowed:
        return (0, 0, 0, 0, 10000), bl_mask
    if "Event" in allowed:
        fb_slot = 4
    else:
        fb_order = {"Monster": 0, "Elite": 1, "Treasure": 2, "Shop": 3, "Event": 4}
        fb_slot = min(fb_order[r] for r in allowed)

    raw_mon, raw_eli, raw_tre, raw_shp = unknown_odds
    probs = [0.0, 0.0, 0.0, 0.0, 0.0]
    rem = 1.0
    for slot, rname, rval in (
        (0, "Monster", raw_mon),
        (1, "Elite", raw_eli),
        (2, "Treasure", raw_tre),
        (3, "Shop", raw_shp),
    ):
        if rname in allowed and rval >= 0.0 and rem > 0.0:
            take = min(rem, max(0.0, float(rval)))
            probs[slot] += take
            rem -= take
    if rem > 0.0:
        probs[fb_slot] += rem

    q = [0] * 5
    frac = [0.0] * 5
    tot = 0
    for i in range(5):
        scaled = probs[i] * 10000.0
        fl = max(0, int(scaled // 1.0))
        q[i] = fl
        frac[i] = scaled - fl
        tot += fl
    deficit = 10000 - tot
    while deficit > 0:
        best = max(range(5), key=lambda idx: frac[idx])
        q[best] += 1
        frac[best] = -1.0
        deficit -= 1
    while deficit < 0:
        cands = [i for i in range(5) if q[i] > 0]
        if not cands:
            break
        worst = min(cands, key=lambda idx: frac[idx])
        q[worst] -= 1
        frac[worst] = 2.0
        deficit += 1
    return (q[0], q[1], q[2], q[3], q[4]), bl_mask


def _sim_slippery_fixed(hits, e_block, slip):
    """Exact port of ObsEncoder.Calc5 SimulateSlipperyFixedOrder."""
    if not hits:
        return 0, 0, max(0, int(slip))
    cur_b = max(0, int(e_block))
    cur_s = max(0, int(slip))
    b_lost = 0
    h_lost = 0
    for raw_h in hits:
        d = int(raw_h)
        if d <= 0:
            continue
        b = min(cur_b, d)
        cur_b -= b
        b_lost += b
        rem = d - b
        if rem <= 0:
            continue
        if cur_s > 0:
            h_lost += 1
            cur_s -= 1
        else:
            h_lost += rem
    return b_lost + h_lost, h_lost, cur_s


def _sim_slippery_optimal(hits, e_block, slip):
    """Exact port of ObsEncoder.Calc5 SimulateSlipperyOptimal."""
    pos = sorted(int(h) for h in hits if int(h) > 0)
    cur_s_init = max(0, int(slip))
    if not pos:
        return 0, 0, cur_s_init
    if cur_s_init <= 0:
        return _sim_slippery_fixed(pos, e_block, 0)

    best_tot, best_hp, best_rem = _sim_slippery_fixed(pos, e_block, cur_s_init)
    eb = max(0, int(e_block))
    n_pos = len(pos)
    if eb <= 0 or n_pos <= 1:
        return best_tot, best_hp, best_rem

    def is_better(tot, hp, rem):
        return (hp, tot, -rem) > (best_hp, best_tot, -best_rem)

    # Order B: peel block from largest hits down, then remaining hits ascending
    cur_b = eb
    cur_s = cur_s_init
    b_lost = 0
    h_lost = 0
    hi = n_pos - 1
    while hi >= 0 and cur_b > 0:
        d = pos[hi]
        hi -= 1
        b = min(cur_b, d)
        cur_b -= b
        b_lost += b
        rem = d - b
        if rem > 0:
            if cur_s > 0:
                h_lost += 1
                cur_s -= 1
            else:
                h_lost += rem
    for i in range(hi + 1):
        d = pos[i]
        if cur_s > 0:
            h_lost += 1
            cur_s -= 1
        else:
            h_lost += d
    tot = b_lost + h_lost
    if is_better(tot, h_lost, cur_s):
        best_tot, best_hp, best_rem = tot, h_lost, cur_s

    # Order C: try each distinct hit value > e_block as single block-breaker, then remaining ascending
    last_tried = -1
    for k in range(n_pos):
        d0 = pos[k]
        if d0 <= eb or d0 == last_tried:
            continue
        last_tried = d0
        cur_s = cur_s_init
        b_lost = eb
        if cur_s > 0:
            h_lost = 1
            cur_s -= 1
        else:
            h_lost = d0 - eb
        for i in range(n_pos):
            if i == k:
                continue
            d = pos[i]
            if cur_s > 0:
                h_lost += 1
                cur_s -= 1
            else:
                h_lost += d
        tot = b_lost + h_lost
        if is_better(tot, h_lost, cur_s):
            best_tot, best_hp, best_rem = tot, h_lost, cur_s

    return best_tot, best_hp, best_rem


class Server:
    """Frame-based stdin/stdout host loop serving slay_sim episodes."""

    def __init__(self, assets, max_decisions, turn_cap):
        self.assets, self.max_decisions, self.turn_cap = assets, max_decisions, turn_cap
        self.episode, self.step_id = 0, 0
        self.mapping, self.last = [], None
        self.virtual_shop_remove = False
        self.virtual_shop_remove_selected = None
        self.virtual_event_proceed = None
        self.virtual_smith_selected = None
        self.virtual_cook_final_selected = None
        self.virtual_rest_proceed = False
        self.virtual_treasure_proceed = False
        self.virtual_architect = None
        self.virtual_enchant_picked = 0
        self._virtual_enchant_sig = None
        self.last_event_name = None
        self.resolved_rooms = {}
        self._drawn_baseline = 0
        self.event_combat_room_type = None
        self._event_combat_floor = None
        self.combat_choice_source = None
        self.ooc_relic_source = None
        self.shop_sold_prices = {}
        self._shop_room_sig = None
        self._shop_had_membership_card = False
        self.virtual_grant_state = None
        self.virtual_enchant_state = None
        self.power_appliers = {}
        self.event_chosen_options = set()
        self.last_event_opt_suffix = None
        self._last_actions_by_idx = {}
        self._route_cache = None
        self.act_normal_visited = 0
        self.act_elite_visited = 0
        self.last_normal_encounter = 0
        self.last_elite_encounter = 0
        self._pub_act_idx = None
        self._pub_visited_floors = set()

    def _record_room_state(self):
        if self._pub_act_idx != self.state["act_index"]:
            self._pub_act_idx = self.state["act_index"]
            self.act_normal_visited = 0
            self.act_elite_visited = 0
            self.last_normal_encounter = 0
            self.last_elite_encounter = 0
            self._pub_visited_floors.clear()
        if self.state.get("current_event"):
            self.last_event_name = self.state["current_event"]
        elif self.state["phase"] == "BossRelic" and self.state.get("ancient_event"):
            self.last_event_name = self.state["ancient_event"]
        cur_fl = (self.state["act_index"], self.state.get("game_floor", self.state["total_floor"]))
        if self._event_combat_floor is not None and (
            cur_fl != self._event_combat_floor
            or (
                not self.state.get("combat")
                and (
                    self.state.get("phase") == "Event"
                    or normalized(self.last_event_name or "") == "BATTLEWORNDUMMY"
                )
            )
        ):
            self.event_combat_room_type = None
            self._event_combat_floor = None
        room = self.state.get("current_room") or {}
        coord = room.get("map_coord")
        rtype = room.get("room_type")
        is_combat_or_instant_win = bool(self.state.get("combat")) or (
            self.state.get("phase") == "Rewards" and rtype in ("Monster", "Elite")
        )
        if is_combat_or_instant_win:
            if cur_fl not in self._pub_visited_floors and rtype in ("Monster", "Elite"):
                self._pub_visited_floors.add(cur_fl)
                enc_name = self.state.get("current_encounter") or self.state.get("last_encounter")
                enc_id = self.assets.id("encounter", enc_name)
                if rtype == "Monster":
                    self.act_normal_visited += 1
                    if enc_id > 1:
                        self.last_normal_encounter = enc_id
                elif rtype == "Elite":
                    self.act_elite_visited += 1
                    if enc_id > 1:
                        self.last_elite_encounter = enc_id
            if self.state.get("combat") and rtype == "Event":
                self.event_combat_room_type = "Monster"
                self._event_combat_floor = cur_fl
        if coord is not None and rtype and rtype != "Unknown":
            self.resolved_rooms.setdefault((self.state["act_index"], coord[0], coord[1]), rtype)

    def reset(self, cmd):
        if len(cmd.characters) != 1 or cmd.flags & S.ResetFlag.HIDDEN:
            raise ValueError("Rust host supports single-player public observations")
        char = self.assets.vocab.name("character", cmd.characters[0])
        self.sim = slay_sim.SimRun(seed_text(cmd.seed), char, cmd.ascension, "standard", True)
        self.cmd, self.episode, self.step_id = cmd, self.episode + 1, 0
        self.wins, self.elites, self.bosses = 0, 0, 0
        self.last_room, self.last_floor = 0, -1
        self.reason = S.TerminalReason.NONE
        self.virtual_shop_remove = False
        self.virtual_shop_remove_selected = None
        self.virtual_event_proceed = None
        self.virtual_smith_selected = None
        self.virtual_cook_final_selected = None
        self.virtual_rest_proceed = False
        self.virtual_treasure_proceed = False
        self.virtual_architect = None
        self.virtual_enchant_picked = 0
        self._virtual_enchant_sig = None
        self.last_event_name = None
        self.resolved_rooms = {}
        self._drawn_baseline = 0
        self.event_combat_room_type = None
        self._event_combat_floor = None
        self.combat_choice_source = None
        self.ooc_relic_source = None
        self.shop_sold_prices = {}
        self._shop_room_sig = None
        self._shop_had_membership_card = False
        self.virtual_grant_state = None
        self.virtual_enchant_state = None
        self.power_appliers = {}
        self.event_chosen_options = set()
        self.last_event_opt_suffix = None
        self._last_actions_by_idx = {}
        self._route_cache = None
        self.act_normal_visited = 0
        self.act_elite_visited = 0
        self.last_normal_encounter = 0
        self.last_elite_encounter = 0
        self._pub_act_idx = None
        self._pub_visited_floors = set()
        self.state = self.sim.summary()
        self._record_room_state()
        return self.observe()

    def advance(self, index):
        previous = self.state
        pre_combat = previous.get("combat")
        pre_round = pre_combat["round"] if pre_combat else 0
        pre_drawn = pre_combat["cards_drawn"] if pre_combat else 0

        act_obj = self._last_actions_by_idx.get(index)
        if act_obj is not None:
            akind = act_obj["kind"]
            if akind == "PlayCard":
                hi = act_obj.get("hand_idx")
                hand = (pre_combat or {}).get("hand") or ()
                if hi is not None and 0 <= hi < len(hand):
                    self.combat_choice_source = (
                        int(S.RefCategory.CARD),
                        "card",
                        "cards",
                        hand[hi][0],
                    )
                else:
                    self.combat_choice_source = None
            elif akind == "DrinkPotion":
                pslot = act_obj.get("potion_slot")
                belt_pots = (pre_combat or previous).get("potions") or ()
                pname = act_obj.get("potion") or (
                    belt_pots[pslot] if pslot is not None and 0 <= pslot < len(belt_pots) else None
                )
                if pname:
                    self.combat_choice_source = (
                        int(S.RefCategory.POTION),
                        "potion",
                        "potions",
                        pname,
                    )
                else:
                    self.combat_choice_source = None
            elif akind not in ("CombatResolveChoice", "CombatResolveChoiceTakeFirst"):
                self.combat_choice_source = None
        else:
            self.combat_choice_source = None

        self.virtual_shop_remove = False
        self.virtual_shop_remove_selected = None
        self.virtual_smith_selected = None
        self.virtual_cook_final_selected = None
        prev_ds_kind = (
            "claws" if (previous.get("deck_select") or {}).get("claws_open")
            else "enchant" if (previous.get("deck_select") or {}).get("pending_enchant")
            else "grant" if (previous.get("deck_select") or {}).get("pending_grant")
            else "remove" if (previous.get("deck_select") or {}).get("pending_removals")
            else "upgrade" if (previous.get("deck_select") or {}).get("pending_upgrades")
            else "transform" if (previous.get("deck_select") or {}).get("pending_transforms")
            else None
        )
        prev_pe = (previous.get("deck_select") or {}).get("pending_enchant")
        was_opt_enchant = (
            act_obj is not None
            and act_obj.get("kind") == "EnchantDeckCard"
            and bool(prev_pe and prev_pe[2])
        )
        was_virtual_event = self.virtual_event_proceed
        was_virtual_rest = self.virtual_rest_proceed
        was_virtual_treasure = self.virtual_treasure_proceed
        prev_room = (previous.get("current_room") or {}).get("room_type")
        prev_ev = previous.get("current_event") or self.last_event_name
        pre_event_combat_room_type = self.event_combat_room_type
        pre_relics = list(previous.get("relics") or ())
        chosen_ev_key = None
        if act_obj is not None and act_obj.get("kind") == "EventChoice":
            ev_opts = previous.get("event_options") or []
            eidx = act_obj.get("idx")
            if eidx is not None and 0 <= int(eidx) < len(ev_opts):
                eopt = ev_opts[int(eidx)]
                elk = eopt.get("loc_key") or eopt.get("option_id") or ""
                self.last_event_opt_suffix = elk.rsplit(".", 1)[-1].upper() if elk else None
                if (
                    previous["phase"] == "Event"
                    and normalized(previous.get("current_event") or "") == "TRIAL"
                    and str(elk).endswith(".DOUBLE_DOWN")
                ):
                    chosen_ev_key = (normalized(previous["current_event"]), int(previous.get("event_page", 0)), str(elk))
        elif (
            previous["phase"] not in ("Event", "BossRelic", "CardReward", "Rewards", "Crystal")
            and not _has_ooc_deck_select(previous)
            and was_virtual_event is None
        ):
            self.last_event_opt_suffix = None

        result, over, won = self.sim.step(index)
        self.state = self.sim.summary()
        if result not in ("Advanced", "RunOver"):
            print(f"Rust engine rejected legal action {index} ({result})", file=sys.stderr, flush=True)
            self.reason = S.TerminalReason.ABORTED
            return
        if (
            self.state["phase"] != "Event"
            or self.state.get("current_event") != previous.get("current_event")
            or int(self.state.get("event_page", 0)) != int(previous.get("event_page", 0))
        ):
            self.event_chosen_options.clear()
        elif chosen_ev_key is not None:
            self.event_chosen_options.add(chosen_ev_key)
        pe_after = (self.state.get("deck_select") or {}).get("pending_enchant")
        if pe_after and pe_after[2]:
            if was_opt_enchant and pe_after == prev_pe:
                self.virtual_enchant_picked += 1
                self._virtual_enchant_sig = pe_after
            elif pe_after != self._virtual_enchant_sig:
                self.virtual_enchant_picked = 0
                self._virtual_enchant_sig = pe_after
        else:
            self.virtual_enchant_picked = 0
            self._virtual_enchant_sig = None
        post_relics = list(self.state.get("relics") or ())
        if _has_ooc_deck_select(self.state):
            ds_post = self.state.get("deck_select") or {}
            if self.state["phase"] == "Shop" and ds_post.get("pending_removals") and ds_post.get("manual_confirm"):
                self.ooc_relic_source = None
            elif len(post_relics) > len(pre_relics):
                added_rels = post_relics[len(pre_relics):]
                matched_rel = next(
                    (
                        r for r in reversed(added_rels)
                        if normalized(r) in (
                            "POMANDER", "KIFUDA", "ELECTRICSHRYMP", "NEWLEAF",
                            "GNARLEDHAMMER", "YUMMYCOOKIE", "WARPAINT", "WHETSTONE",
                            "CHISEL", "ASTROLABE", "EMPTYCAGE", "DOLLYSMIRROR", "ROYALSTAMP",
                            "PUNCHDAGGER",
                            "WOODCARVING", "SEAGLASS", "TOUGHOFOROBAS",
                        )
                    ),
                    None,
                )
                if matched_rel is not None:
                    self.ooc_relic_source = matched_rel
                elif not (self.state["phase"] == "Shop" and (self.state.get("shop") or {}).get("removal_used")):
                    self.ooc_relic_source = added_rels[-1]
            else:
                post_ds_kind = (
                    "claws" if ds_post.get("claws_open")
                    else "enchant" if ds_post.get("pending_enchant")
                    else "grant" if ds_post.get("pending_grant")
                    else "remove" if ds_post.get("pending_removals")
                    else "upgrade" if ds_post.get("pending_upgrades")
                    else "transform" if ds_post.get("pending_transforms")
                    else None
                )
                if prev_ds_kind != post_ds_kind:
                    self.ooc_relic_source = None
        else:
            self.ooc_relic_source = None
        self._record_room_state()

        exited_terminal_rewards = previous["phase"] == "Rewards" and bool(previous.get("reward_screen_terminal"))
        exited_shop = previous["phase"] == "Shop"
        eff_prev_room = prev_room or (
            "Event"
            if (
                previous["phase"] == "BossRelic"
                or (not previous.get("pending_ancient_entry") and self.last_event_name)
            )
            else None
        )
        eff_prev_ev = (
            previous.get("ancient_event") if previous["phase"] == "BossRelic" else prev_ev
        )

        if over:
            self.virtual_event_proceed = None
            self.virtual_rest_proceed = False
            self.virtual_treasure_proceed = False
        elif was_virtual_event is not None:
            self.virtual_event_proceed = (
                was_virtual_event if self.state["phase"] == "MapChoice" else None
            )
            self.virtual_rest_proceed = False
            self.virtual_treasure_proceed = False
        elif was_virtual_rest:
            self.virtual_rest_proceed = self.state["phase"] == "MapChoice"
            self.virtual_event_proceed = None
            self.virtual_treasure_proceed = False
        elif was_virtual_treasure:
            self.virtual_treasure_proceed = self.state["phase"] == "MapChoice"
            self.virtual_event_proceed = None
            self.virtual_rest_proceed = False
        elif (
            (previous["phase"] != "MapChoice" or _has_ooc_deck_select(previous))
            and self.state["phase"] == "MapChoice"
            and not _has_ooc_deck_select(self.state)
            and len(self.state["potions"]) > 0
        ):
            if exited_terminal_rewards or exited_shop:
                self.virtual_event_proceed = None
                self.virtual_rest_proceed = False
                self.virtual_treasure_proceed = False
                self.last_event_name = None
            elif eff_prev_room == "Event" and eff_prev_ev:
                ev_suf = self.last_event_opt_suffix
                if eff_prev_ev == "BattlewornDummy" and previous["phase"] == "Combat":
                    prev_upg = sum(1 for dc in (previous.get("deck_detailed") or ()) if dc[1])
                    cur_upg = sum(1 for dc in (self.state.get("deck_detailed") or ()) if dc[1])
                    ev_suf = "VICTORY" if (cur_upg > prev_upg or (act_obj is not None and act_obj.get("kind") != "EndTurn")) else "DEFEAT"
                self.virtual_event_proceed = {"event": eff_prev_ev, "opt_suffix": ev_suf}
                self.virtual_rest_proceed = False
                self.virtual_treasure_proceed = False
            elif prev_room == "RestSite" and (act_obj is None or act_obj.get("kind") != "LeaveShop"):
                self.virtual_rest_proceed = True
                self.virtual_event_proceed = None
                self.virtual_treasure_proceed = False
            elif prev_room == "Treasure" and act_obj is not None and act_obj.get("kind") == "CollectTreasure":
                self.virtual_treasure_proceed = True
                self.virtual_event_proceed = None
                self.virtual_rest_proceed = False
            else:
                self.virtual_event_proceed = None
                self.virtual_rest_proceed = False
                self.virtual_treasure_proceed = False
        else:
            self.virtual_event_proceed = None
            self.virtual_rest_proceed = False
            self.virtual_treasure_proceed = False

        keep_event_name = (
            self.virtual_event_proceed is not None
            or self.state["phase"] in ("BossRelic", "Crystal")
            or (self.state.get("current_room") or {}).get("room_type") == "Event"
            or (
                self.state.get("current_room") is None
                and not self.state.get("pending_ancient_entry")
                and (_has_ooc_deck_select(self.state) or self.state["phase"] in ("CardReward", "Rewards"))
            )
        )
        if not keep_event_name or ((exited_terminal_rewards or exited_shop) and self.state["phase"] == "MapChoice"):
            self.last_event_name = None
            if self.virtual_event_proceed is None:
                self.last_event_opt_suffix = None

        post_combat = self.state.get("combat")
        if post_combat:
            if not pre_combat:
                self._drawn_baseline = 0
                self.power_appliers.clear()
            elif post_combat["round"] != pre_round:
                self._drawn_baseline = pre_drawn
                self.combat_choice_source = None
            if not post_combat.get("pending_choice"):
                self.combat_choice_source = None
        else:
            self._drawn_baseline = 0
            self.combat_choice_source = None
            self.power_appliers.clear()

        instant_combat_win = (
            not previous.get("combat")
            and not post_combat
            and (won or not over)
            and previous["phase"] == "MapChoice"
            and self.state["phase"] == "Rewards"
            and (self.state.get("current_room") or {}).get("room_type") in ("Monster", "Elite", "Boss")
        )
        if (previous.get("combat") and not post_combat and (won or not over)) or instant_combat_win:
            if instant_combat_win:
                room = (self.state.get("current_room") or {}).get("room_type")
                win_floor = self.state.get("game_floor", self.state["total_floor"])
            else:
                room = pre_event_combat_room_type or (previous["current_room"] or {}).get("room_type")
                win_floor = previous.get("game_floor", previous["total_floor"])
            self.wins += 1
            self.elites += room == "Elite"
            self.bosses += room == "Boss"
            self.last_room = self.assets.id("enum:RoomType", room)
            self.last_floor = win_floor
        if over:
            if won:
                pots = list(self.state.get("potions") or [])
                slots = list(self.state.get("potion_slot_indices") or range(len(pots)))
                if pots or not (self.cmd.flags & S.ResetFlag.AUTO_SINGLE):
                    self.virtual_architect = {
                        "step": 0,
                        "dialogues": int(self.state.get("architect_dialogue_count", 2)),
                        "potions": pots,
                        "potion_slot_indices": slots,
                        "hp": int(self.state["hp"]),
                        "max_hp": int(self.state["max_hp"]),
                    }
                else:
                    self.virtual_architect = None
                    self.reason = S.TerminalReason.WIN
            else:
                self.reason = S.TerminalReason.DEATH

    def _architect_potion_actions(self):
        va = self.virtual_architect
        if not va:
            return []
        out = []
        for i, pname in enumerate(va["potions"]):
            pid = self.assets.id("potion", pname)
            pinfo = self.assets.potions.get(str(pid), {})
            usage = pinfo.get("usage")
            ttype = pinfo.get("target_type")
            is_usable = (
                usage == "AnyTime"
                and ttype not in ("AnyEnemy", "TargetedNoCreature", "AllEnemies")
                and normalized(pname) != "FOULPOTION"
            )
            if is_usable:
                out.append({
                    "kind": "UsePotionOutOfCombat",
                    "potion_slot": i,
                    "potion": pname,
                    "index": ("ARCHITECT_USE_POTION", i),
                })
            out.append({
                "kind": "DiscardPotion",
                "potion_slot": i,
                "potion": pname,
                "index": ("ARCHITECT_DISCARD_POTION", i),
            })
        return out

    def _filtered_actions(self):
        actions = [a for a in self.sim.legal_actions() if a["kind"] not in ("Unhandled", "Other")]
        self._last_actions_by_idx = {a["index"]: a for a in actions if "index" in a}
        if any(a["kind"] == "CombatResolveChoice" for a in actions):
            without_tf = [a for a in actions if a["kind"] != "CombatResolveChoiceTakeFirst"]
            if without_tf:
                actions = without_tf
        if self.state["phase"] == "Rewards":
            non_skip = [a for a in actions if a["kind"] != "SkipReward"]
            if non_skip:
                actions = non_skip
            belt_full = len(self.state["potions"]) >= self.state["potion_slots"]
            has_sozu = any(normalized(r) == "SOZU" for r in (self.state.get("relics") or ()))
            if belt_full and not has_sozu:
                non_full_pot = [
                    a
                    for a in actions
                    if not (a["kind"] == "TakeReward" and a.get("reward_kind") == "potion")
                ]
                if non_full_pot:
                    actions = non_full_pot
        ev_cur = self.state.get("current_event") or self.last_event_name
        if self.state["phase"] in ("Event", "Rewards") and normalized(ev_cur or "") in _POTION_LOCK_EVENTS:
            actions = [
                a for a in actions if a["kind"] not in ("UsePotionOutOfCombat", "DiscardPotion")
            ]
        return actions

    def observe(self):
        auto = 0
        actions = []
        while True:
            while not self.reason:
                if self.step_id >= (self.cmd.max_decisions or self.max_decisions):
                    self.reason = S.TerminalReason.DECISION_CAP
                    break
                if self.turn_cap and (self.state.get("combat") or {}).get("round", 0) > self.turn_cap:
                    self.reason = S.TerminalReason.COMBAT_TURN_CAP
                    break
                if self.virtual_architect is not None:
                    if (
                        not self.virtual_architect["potions"]
                        and (self.cmd.flags & S.ResetFlag.AUTO_SINGLE)
                    ):
                        self.virtual_architect = None
                        self.reason = S.TerminalReason.WIN
                        break
                    actions = self._architect_potion_actions()
                    break
                actions = self._filtered_actions()
                if not actions or auto >= 1024:
                    self.reason = S.TerminalReason.ABORTED
                    break
                if self.state["phase"] != "Shop" or not any(a["kind"] == "ShopRemoveCard" for a in actions):
                    self.virtual_shop_remove = False
                    self.virtual_shop_remove_selected = None
                if self.state["phase"] != "RestSite" or not any(a["kind"] == "SmithCard" for a in actions):
                    self.virtual_smith_selected = None
                if (
                    self.state["phase"] not in ("RestSite", "Rewards")
                    or not (self.state.get("deck_select") or {}).get("cancelable")
                    or not any(a["kind"] == "RemoveDeckCard" for a in actions)
                ):
                    self.virtual_cook_final_selected = None
                if self.virtual_shop_remove:
                    actions = [a for a in actions if a["kind"] == "ShopRemoveCard"]
                    break
                if self.virtual_event_proceed is not None:
                    if self.state["phase"] != "MapChoice" or any(
                        a["kind"] in OOC_DECK_SELECT_MAP or a["kind"] == "GrantDeckCard"
                        for a in actions
                    ):
                        self.virtual_event_proceed = None
                    else:
                        potion_actions = [
                            a
                            for a in actions
                            if a["kind"] in ("UsePotionOutOfCombat", "DiscardPotion")
                        ]
                        if not potion_actions and (self.cmd.flags & S.ResetFlag.AUTO_SINGLE):
                            self.virtual_event_proceed = None
                            auto += 1
                            continue
                        actions = potion_actions
                        break
                if self.virtual_rest_proceed:
                    if self.state["phase"] != "MapChoice" or any(
                        a["kind"] in OOC_DECK_SELECT_MAP or a["kind"] == "GrantDeckCard"
                        for a in actions
                    ):
                        self.virtual_rest_proceed = False
                    else:
                        potion_actions = [
                            a
                            for a in actions
                            if a["kind"] in ("UsePotionOutOfCombat", "DiscardPotion")
                        ]
                        if not potion_actions and (self.cmd.flags & S.ResetFlag.AUTO_SINGLE):
                            self.virtual_rest_proceed = False
                            auto += 1
                            continue
                        actions = potion_actions
                        break
                if self.virtual_treasure_proceed:
                    if self.state["phase"] != "MapChoice" or any(
                        a["kind"] in OOC_DECK_SELECT_MAP or a["kind"] == "GrantDeckCard"
                        for a in actions
                    ):
                        self.virtual_treasure_proceed = False
                    else:
                        potion_actions = [
                            a
                            for a in actions
                            if a["kind"] in ("UsePotionOutOfCombat", "DiscardPotion")
                        ]
                        if not potion_actions and (self.cmd.flags & S.ResetFlag.AUTO_SINGLE):
                            self.virtual_treasure_proceed = False
                            auto += 1
                            continue
                        actions = potion_actions
                        break
                if (
                    self.state["phase"] == "Rewards"
                    and (self.cmd.flags & S.ResetFlag.AUTO_SINGLE)
                    and (self.state.get("current_room") or {}).get("room_type") != "Treasure"
                ):
                    has_gold_hook_relic = bool(self.cmd.flags & S.ResetFlag.PUBLIC_INPUTS_V2) and any(
                        e.get("kind") in ("relic", "chest_relic")
                        and normalized(e.get("relic") or "") in _GOLD_HOOK_RELICS
                        for e in (self.state.get("reward_screen") or [])
                    )
                    gold_act = next(
                        (a for a in actions if a["kind"] == "TakeReward" and a.get("reward_kind") == "gold"),
                        None,
                    )
                    if gold_act is not None and not has_gold_hook_relic:
                        self.advance(gold_act["index"])
                        auto += 1
                        continue
                if len(actions) != 1 or not (self.cmd.flags & S.ResetFlag.AUTO_SINGLE):
                    break
                self.advance(actions[0]["index"])
                auto += 1

            shop_cur = self.state.get("shop")
            if shop_cur:
                shop_sig = (
                    self.state["act_index"],
                    self.state.get("game_floor", self.state["total_floor"]),
                    (self.state.get("current_room") or {}).get("map_coord"),
                )
                has_mc_now = any(normalized(r) == "MEMBERSHIPCARD" for r in (self.state.get("relics") or ()))
                if self._shop_room_sig != shop_sig:
                    self._shop_room_sig = shop_sig
                    self.shop_sold_prices = {}
                    self._shop_had_membership_card = has_mc_now
                elif has_mc_now and not self._shop_had_membership_card:
                    for k_sp in list(self.shop_sold_prices):
                        self.shop_sold_prices[k_sp] = self.shop_sold_prices[k_sp] // 2
                    self._shop_had_membership_card = True
                for e in list(shop_cur.get("cards", [])) + list(shop_cur.get("colorless_cards", [])):
                    if e.get("stocked") and e.get("card") and e.get("price", -1) >= 0:
                        self.shop_sold_prices[("card", e["idx"])] = int(e["price"])
                for e in shop_cur.get("relics", []):
                    if e.get("stocked") and e.get("relic") and e.get("price", -1) >= 0:
                        self.shop_sold_prices[("relic", e["idx"])] = int(e["price"])
                for e in shop_cur.get("potions", []):
                    if e.get("stocked") and e.get("potion") and e.get("price", -1) >= 0:
                        self.shop_sold_prices[("potion", e["idx"])] = int(e["price"])
                if not shop_cur.get("removal_used", False) and shop_cur.get("removal_cost") is not None:
                    self.shop_sold_prices[("removal", 0)] = int(shop_cur["removal_cost"])
            else:
                self._shop_room_sig = None
                self.shop_sold_prices = {}
                self._shop_had_membership_card = False

            enc_acts = [a for a in actions if a["kind"] == "EnchantDeckCard" and a.get("card")]
            pe_now = (self.state.get("deck_select") or {}).get("pending_enchant")
            if enc_acts and pe_now and pe_now[2] and int((self.state.get("deck_select") or {}).get("pending_enchant_count", 1)) > 1:
                if self.virtual_enchant_state is None:
                    dm_cur = self.state.get("deck_meta") or ()
                    self.virtual_enchant_state = {
                        "enchant": (pe_now[0], int(pe_now[1])),
                        "max_pick": min(int((self.state.get("deck_select") or {}).get("pending_enchant_count", 1)), len(enc_acts)),
                        "picked": [],
                        "options": [
                            {
                                "deck_idx": int(a["deck_idx"]),
                                "card": a["card"],
                                "upgraded": a.get("upgraded", False),
                                "enchant_id": a.get("enchant_id"),
                                "enchant_amount": a.get("enchant_amount", 1),
                                "replay_count": a.get("replay_count"),
                                "meta": (
                                    dict(dm_cur[int(a["deck_idx"])])
                                    if (a.get("deck_idx") is not None and 0 <= int(a["deck_idx"]) < len(dm_cur))
                                    else None
                                ),
                            }
                            for a in sorted(enc_acts, key=lambda x: x["index"])
                            if a.get("deck_idx") is not None
                        ],
                        "deck_snapshot": (
                            list(self.state["deck"]),
                            list(self.state.get("deck_detailed") or []),
                            list(dm_cur),
                        ),
                    }
            else:
                self.virtual_enchant_state = None

            grant_acts = [a for a in actions if a["kind"] == "GrantDeckCard" and a.get("card")]
            if grant_acts:
                pg_now = (self.state.get("deck_select") or {}).get("pending_grant")
                if self.virtual_grant_state is None and pg_now and int(pg_now[1]) > 1:
                    ev_g = self.state.get("current_event") or self.last_event_name
                    pk_g = None
                    if ev_g and self.assets.vocab.name("event", self.assets.id("event", ev_g)) == "ROOM_FULL_OF_CHEESE":
                        pk_g = "events/ROOM_FULL_OF_CHEESE.pages.GORGE.selectionScreenPrompt"
                    self.virtual_grant_state = {
                        "min_pick": int(pg_now[0]),
                        "max_pick": min(int(pg_now[1]), len(grant_acts)),
                        "picked": [],
                        "options": [
                            {
                                "card": a["card"],
                                "upgraded": a.get("upgraded", False),
                                "enchant_id": a.get("enchant_id"),
                                "enchant_amount": a.get("enchant_amount", 1),
                                "replay_count": a.get("replay_count"),
                            }
                            for a in sorted(grant_acts, key=lambda x: x["idx"])
                        ],
                        "deck_snapshot": (
                            list(self.state["deck"]),
                            list(self.state.get("deck_detailed") or []),
                            list(self.state.get("deck_meta") or []),
                        ),
                        "prompt_key": pk_g,
                    }
            else:
                self.virtual_grant_state = None

            combat = self.state.get("combat")
            choice_src = self.combat_choice_source
            if combat and combat.get("pending_choice"):
                pphase = combat.get("player_phase", "Play")
                play_det = combat.get("play_detailed") or ()
                ck_now = combat["pending_choice"].get("kind", "")
                if ck_now == "MonsterCurseSelect":
                    choice_src = None
                elif (
                    play_det
                    and pphase in ("Play", "AutoPrePlay", "AutoPostPlay")
                    and ck_now in ("TransformInHandToMinionStrike", "TransformInHandToMinionSacrifice")
                ):
                    choice_src = (int(S.RefCategory.CARD), "card", "cards", play_det[-1]["card"])
                elif ck_now.startswith("TransformInHand") and any(
                    normalized(p[0]).removesuffix("POWER") == "ENTROPY"
                    for p in combat.get("player_powers", ())
                ):
                    ent_p = next(
                        p[0]
                        for p in combat.get("player_powers", ())
                        if normalized(p[0]).removesuffix("POWER") == "ENTROPY"
                    )
                    choice_src = (int(S.RefCategory.POWER), "power", "powers", ent_p)
                elif ck_now == "AddFromDrawToHand" and any(
                    normalized(p[0]).removesuffix("POWER") == "STRATAGEM"
                    for p in combat.get("player_powers", ())
                ) and (
                    pphase != "Play"
                    or not play_det
                    or not self.assets.has(
                        "prompt_key",
                        f"cards/{self.assets.vocab.name('card', self.assets.id('card', play_det[-1]['card']))}.selectionScreenPrompt",
                    )
                ):
                    st_p = next(
                        p[0]
                        for p in combat.get("player_powers", ())
                        if normalized(p[0]).removesuffix("POWER") == "STRATAGEM"
                    )
                    choice_src = (int(S.RefCategory.POWER), "power", "powers", st_p)
                elif play_det and pphase in ("Start", "Play", "AutoPrePlay", "AutoPostPlay") and (
                    choice_src is None or choice_src[0] in (int(S.RefCategory.CARD), int(S.RefCategory.POTION))
                ):
                    choice_src = (int(S.RefCategory.CARD), "card", "cards", play_det[-1]["card"])
                elif choice_src is None:
                    relics_now = self.state.get("relics") or ()
                    if (
                        combat.get("round", 1) == 1
                        and ck_now == "AddGeneratedToHand"
                        and any(normalized(r) == "TOOLBOX" for r in relics_now)
                    ):
                        choice_src = (int(S.RefCategory.RELIC), "relic", "relics", "TOOLBOX")
                    elif (
                        combat.get("round", 1) == 1
                        and ck_now in ("DiscardFromHand", "DiscardFromHandAndDraw")
                        and any(normalized(r) == "GAMBLINGCHIP" for r in relics_now)
                    ):
                        choice_src = (int(S.RefCategory.RELIC), "relic", "relics", "GAMBLING_CHIP")
                    elif combat["pending_choice"].get("is_toasty_mittens"):
                        choice_src = (int(S.RefCategory.RELIC), "relic", "relics", "TOASTY_MITTENS")
                    else:
                        for p in combat.get("player_powers", ()):
                            pn = normalized(p[0]).removesuffix("POWER")
                            if pn == "ENTROPY" and ck_now.startswith("TransformInHand"):
                                choice_src = (int(S.RefCategory.POWER), "power", "powers", p[0])
                                break
                            if pn == "TYRANNY" and ck_now == "ExhaustFromHand":
                                choice_src = (int(S.RefCategory.POWER), "power", "powers", p[0])
                                break
                            if pn == "FOREGONECONCLUSION" and ck_now not in ("ExhaustFromHand", "DiscardFromHand"):
                                choice_src = (int(S.RefCategory.POWER), "power", "powers", p[0])
                                break
            cards_drawn_turn = max(0, combat["cards_drawn"] - self._drawn_baseline) if combat else 0
            obs = Observation(
                self.assets,
                self.cmd,
                self.state,
                [] if self.reason else actions,
                bool(self.reason),
                virtual_shop_remove=self.virtual_shop_remove,
                virtual_shop_remove_selected=self.virtual_shop_remove_selected,
                virtual_event_proceed=self.virtual_event_proceed,
                virtual_smith_selected=self.virtual_smith_selected,
                virtual_cook_final_selected=self.virtual_cook_final_selected,
                virtual_rest_proceed=self.virtual_rest_proceed,
                virtual_treasure_proceed=self.virtual_treasure_proceed,
                virtual_architect=self.virtual_architect,
                virtual_enchant_picked=self.virtual_enchant_picked,
                last_event_name=self.last_event_name,
                last_event_opt_suffix=self.last_event_opt_suffix,
                pub_run_stats=(
                    self.act_normal_visited,
                    self.act_elite_visited,
                    self.last_normal_encounter,
                    self.last_elite_encounter,
                ),
                resolved_rooms=self.resolved_rooms,
                cards_drawn_turn=cards_drawn_turn,
                room_type_override=self.event_combat_room_type,
                combat_choice_source=choice_src,
                ooc_relic_source=self.ooc_relic_source,
                shop_sold_prices=self.shop_sold_prices,
                virtual_grant_state=self.virtual_grant_state,
                virtual_enchant_state=self.virtual_enchant_state,
                power_appliers=self.power_appliers,
                event_chosen_options=self.event_chosen_options,
            )
            b = obs.b
            b.episode_id, b.step_id, b.auto_steps = self.episode, self.step_id, auto
            b.glob[G.COMBATS_WON], b.glob[G.ELITES_WON], b.glob[G.BOSSES_WON] = self.wins, self.elites, self.bosses
            b.glob[G.LAST_WON_ROOM_TYPE], b.glob[G.LAST_WON_TOTAL_FLOOR] = self.last_room, self.last_floor
            if self.reason:
                b.flags |= S.FrameFlag.TERMINAL
                b.result = S.TERMINAL_RESULT[self.reason]
                b.glob[G.TERMINAL_REASON], b.glob[G.POLICY_DECISIONS] = self.reason, self.step_id
                if self.reason == S.TerminalReason.ABORTED:
                    b.glob[G.ABORT_REASON] = 6
            self.mapping = obs.encode_actions()
            if (
                not self.reason
                and len(self.mapping) == 1
                and (self.cmd.flags & S.ResetFlag.AUTO_SINGLE)
                and auto < 1024
            ):
                only = self.mapping[0]
                if only == ("VIRTUAL_EVENT_PROCEED",):
                    self.virtual_event_proceed = None
                    auto += 1
                    continue
                if only == ("VIRTUAL_REST_PROCEED",):
                    self.virtual_rest_proceed = False
                    auto += 1
                    continue
                if only == ("VIRTUAL_TREASURE_PROCEED",):
                    self.virtual_treasure_proceed = False
                    auto += 1
                    continue
                if only == ("ARCHITECT_NEXT",):
                    self.virtual_architect["step"] += 1
                    auto += 1
                    continue
                if only == ("ARCHITECT_PROCEED",):
                    self.virtual_architect = None
                    self.reason = S.TerminalReason.WIN
                    auto += 1
                    continue
                if isinstance(only, int):
                    self.advance(only)
                    auto += 1
                    continue
            break

        if self.cmd.flags & S.ResetFlag.CALC:
            b.calc = self._compute_calc(obs)
        if self.cmd.flags & S.ResetFlag.STRUCTURED_REFS:
            sr_rows = sorted(set(obs.struct_refs))
            b.struct_refs = (
                np.array(sr_rows, dtype=np.int64)
                if sr_rows
                else np.zeros((0, S.STRUCT_REF_N_COLS), dtype=np.int64)
            )
        if self.cmd.flags & S.ResetFlag.PUBLIC_INPUTS_V2:
            b.pub_v2 = self._compute_pub_v2(obs)
        raw = b.build()
        extra_trailers = []
        if self.cmd.flags & S.ResetFlag.CALC5_TRUTH:
            c5 = obs._calc5_tables
            if c5 is None:
                c5 = (
                    np.zeros((0, S.CALC5_N_COLS[0]), dtype=np.int64),
                    np.zeros((0, S.CALC5_N_COLS[1]), dtype=np.int64),
                    np.zeros((0, S.CALC5_N_COLS[2]), dtype=np.int64),
                )
            for tid, nc, rows in zip(S.CALC5_TABLES, S.CALC5_N_COLS, c5):
                extra_trailers.append((tid, nc, rows))
        if self.cmd.flags & S.ResetFlag.CALC6_TRUTH:
            c6 = obs._calc6_tables
            if c6 is None:
                c6 = (
                    np.zeros((0, S.CALC6_N_COLS[0]), dtype=np.int64),
                    np.zeros((0, S.CALC6_N_COLS[1]), dtype=np.int64),
                )
            for tid, nc, rows in zip(S.CALC6_TABLES, S.CALC6_N_COLS, c6):
                extra_trailers.append((tid, nc, rows))
        if extra_trailers:
            raw = _append_extra_trailers(raw, extra_trailers)
        self.last = raw
        return self.last

    def _compute_route(self, b):
        nodes = b.rows(T.MAP_NODES)
        n = len(nodes)
        if not n:
            return np.zeros((0, S.CALC_N_COLS[2]), dtype=np.int64)
        edges = b.rows(T.MAP_EDGES)
        cache_key = (
            n,
            len(edges),
            nodes[:, [S.MapNodeCol.FLAGS, S.MapNodeCol.POINT_TYPE, S.MapNodeCol.STATE]].tobytes(),
            edges[:, [S.MapEdgeCol.FROM_NODE_ROW, S.MapEdgeCol.TO_NODE_ROW]].tobytes(),
        )
        cached = self._route_cache
        if cached is not None and cached[0] == cache_key:
            return cached[1]

        A = self.assets
        flags = [int(v) for v in nodes[:, S.MapNodeCol.FLAGS]]
        ptype = [int(v) for v in nodes[:, S.MapNodeCol.POINT_TYPE]]
        nstate = [int(v) for v in nodes[:, S.MapNodeCol.STATE]]
        boss = next(i for i in range(n) if flags[i] & S.MapNodeFlag.BOSS)
        second = [i for i in range(n) if flags[i] & S.MapNodeFlag.SECOND_BOSS]
        sec = second[0] if second else -1

        succ = [[] for _ in range(n)]
        seen_edge = set()
        for a, dst in edges[:, [S.MapEdgeCol.FROM_NODE_ROW, S.MapEdgeCol.TO_NODE_ROW]]:
            ai, bi = int(a), int(dst)
            if (ai, bi) not in seen_edge:
                seen_edge.add((ai, bi))
                succ[ai].append(bi)
        for m in range(n):
            if not succ[m] and m != boss and m != sec:
                succ[m].append(boss)
        if sec >= 0 and sec not in succ[boss]:
            succ[boss].append(sec)

        pt_rest = A.c_pt_rest
        pt_shop = A.c_pt_shop
        pt_elite = A.c_pt_elite
        pt_monster = A.c_pt_monster
        pt_unknown = A.c_pt_unknown

        visited = [False] * n
        postorder = []
        for s_node in range(n):
            if visited[s_node]:
                continue
            stack = [(s_node, 0)]
            visited[s_node] = True
            while stack:
                u, idx = stack[-1]
                su = succ[u]
                if idx < len(su):
                    stack[-1] = (u, idx + 1)
                    v = su[idx]
                    if not visited[v]:
                        visited[v] = True
                        stack.append((v, 0))
                else:
                    stack.pop()
                    postorder.append(u)

        special_mask = (1 << boss) | ((1 << sec) if sec >= 0 else 0)
        rest_mask = 0
        shop_mask = 0
        elite_mask = 0
        unk_mask = 0
        for i in range(n):
            if (1 << i) & special_mask:
                continue
            pt = ptype[i]
            if pt == pt_rest:
                rest_mask |= 1 << i
            elif pt == pt_shop:
                shop_mask |= 1 << i
            elif pt == pt_elite:
                elite_mask |= 1 << i
            elif pt == pt_unknown:
                unk_mask |= 1 << i

        to_boss = [0] * n
        e_boss = [0] * n
        f_boss = [0] * n
        rest_d = [-1] * n
        e_rest = [-1] * n
        f_rest = [-1] * n
        shop_d = [-1] * n
        reach = [0] * n

        INF = 1 << 30
        for u in postorder:
            su = succ[u]
            pt = ptype[u]
            is_el = 1 if pt == pt_elite else 0
            is_fg = 1 if (pt == pt_elite or pt == pt_monster) else 0
            rm = 1 << u
            for v in su:
                rm |= reach[v]
            reach[u] = rm

            if u == boss or u == sec:
                to_boss[u] = 0
                e_boss[u] = 0
                f_boss[u] = 0
            else:
                to_boss[u] = 1 + min(to_boss[v] for v in su)
                e_boss[u] = is_el + min(e_boss[v] for v in su)
                f_boss[u] = is_fg + min(f_boss[v] for v in su)

            if pt == pt_rest:
                rest_d[u] = 0
                e_rest[u] = 0
                f_rest[u] = 0
            else:
                best_rd = INF
                best_er = INF
                best_fr = INF
                for v in su:
                    rv = rest_d[v]
                    if rv >= 0:
                        if rv < best_rd:
                            best_rd = rv
                        if e_rest[v] < best_er:
                            best_er = e_rest[v]
                        if f_rest[v] < best_fr:
                            best_fr = f_rest[v]
                if best_rd < INF:
                    rest_d[u] = 1 + best_rd
                    e_rest[u] = is_el + best_er
                    f_rest[u] = is_fg + best_fr

            if pt == pt_shop:
                shop_d[u] = 0
            else:
                best_sd = INF
                for v in su:
                    sv = shop_d[v]
                    if sv >= 0 and sv < best_sd:
                        best_sd = sv
                if best_sd < INF:
                    shop_d[u] = 1 + best_sd

        out = []
        reach_state = S.MapNodeState.REACHABLE
        for row in range(n):
            if nstate[row] != reach_state:
                continue
            rm = reach[row] & ~special_mask
            out.append([
                row,
                to_boss[row],
                rest_d[row],
                shop_d[row],
                e_rest[row],
                f_rest[row],
                e_boss[row],
                f_boss[row],
                (rm & rest_mask).bit_count(),
                (rm & shop_mask).bit_count(),
                (rm & elite_mask).bit_count(),
                (rm & unk_mask).bit_count(),
            ])
        res = np.array(out, dtype=np.int64).reshape(-1, S.CALC_N_COLS[2])
        self._route_cache = (cache_key, res)
        return res

    def _compute_pub_v2(self, obs):
        s = obs.s
        A = self.assets
        act_norm, act_elite, last_norm_enc, last_elite_enc = obs.pub_run_stats
        removals_used = max(0, int(s.get("card_shop_removals_used", 0)))
        next_removal_price = max(0, int(s.get("next_removal_price", 75)))
        ds_pub = s.get("deck_select") or {}
        if s.get("phase") == "Shop" and ds_pub.get("manual_confirm") and ds_pub.get("pending_removals", 0) > 0:
            removals_used = max(0, removals_used - 1)
            next_removal_price = max(0, int(s.get("prev_removal_price", next_removal_price)))
        weak_pool_len = max(0, int(s.get("act_weak_pool_len", 3 if s.get("act_index", 1) == 1 else 2)))
        u_odds = s.get("unknown_odds") or (0.10, -1.0, 0.02, 0.03)
        prev_was_shop = (s.get("current_room") or {}).get("room_type") == "Shop"
        cur_bl = {"Shop"} if prev_was_shop else set()
        relics_s = s.get("relics") or ()
        has_juzu = any(
            normalized(rentry[0]) == "JUZUBRACELET" and not bool(rentry[3])
            for rentry in (s.get("relic_states") or ())
        )
        dowsing_strips_fights = bool(s.get("dowsing_strips_fights"))
        lantern_redirect = (
            s.get("act_index") == 3
            and any(normalized(c[0]) == "LANTERNKEY" for c in (s.get("deck") or ()))
        )
        golden_compass_active = any(
            normalized(rentry[0]) == "GOLDENCOMPASS"
            and not bool(rentry[3])
            and int(rentry[7] if len(rentry) > 7 else rentry[1]) == int(s.get("act_index", 1))
            for rentry in (s.get("relic_states") or ())
        )

        # Check allReachableUnknownsLeadOnlyToShop when on MAP
        children_by_coord = defaultdict(list)
        type_by_coord = {}
        for mr, mc, mname in s.get("map_nodes") or ():
            type_by_coord[(mr, mc)] = mname
        for src_c, dst_c in s.get("map_edges") or ():
            children_by_coord[src_c].append(dst_c)
        cur_coord = (int(obs.g[G.CUR_ROW]), int(obs.g[G.CUR_COL]))
        cur_children = set(children_by_coord.get(cur_coord, ()))

        force_shop_bl = False
        mn_rows = obs.b.rows(T.MAP_NODES)
        if obs.kind == S.Kind.MAP and len(mn_rows):
            unk_reach = 0
            unk_all_shop = 0
            for nr in range(len(mn_rows)):
                if (
                    int(mn_rows[nr, S.MapNodeCol.POINT_TYPE]) == A.c_pt_unknown
                    and int(mn_rows[nr, S.MapNodeCol.STATE]) == S.MapNodeState.REACHABLE
                ):
                    unk_reach += 1
                    ncoord = (int(mn_rows[nr, S.MapNodeCol.ROW]), int(mn_rows[nr, S.MapNodeCol.COL]))
                    chs = children_by_coord.get(ncoord, ())
                    if chs and all(type_by_coord.get(ch) == "Shop" for ch in chs):
                        unk_all_shop += 1
            if unk_reach > 0 and unk_reach == unk_all_shop:
                force_shop_bl = True

        (p_mon, p_eli, p_tre, p_shp, p_evt), _ = _quantize_unknown_odds(
            u_odds,
            cur_bl,
            has_juzu=has_juzu,
            dowsing_strips_fights=dowsing_strips_fights,
            lantern_redirect=lantern_redirect,
            golden_compass_active=golden_compass_active,
            force_blacklist_shop=force_shop_bl,
        )
        pub_run = np.array(
            [[
                removals_used,
                next_removal_price,
                act_norm,
                act_elite,
                weak_pool_len,
                last_norm_enc,
                last_elite_enc,
                p_mon,
                p_eli,
                p_tre,
                p_shp,
                p_evt,
            ]],
            dtype=np.int64,
        )
        if obs.pub_card_meta_rows:
            pcm_rows = sorted(obs.pub_card_meta_rows, key=lambda r: (r[0], r[1], r[2], r[3], r[4], r[5], r[6]))
            pub_card_meta = np.array(pcm_rows, dtype=np.int64)
        else:
            pub_card_meta = np.zeros((0, S.PUB_V2_N_COLS[1]), dtype=np.int64)

        pfoe_rows = []
        if obs.c:
            c = obs.c
            cre = obs.b.rows(T.CREATURES)
            pw = obs.b.rows(T.POWERS)
            rel = obs.b.rows(T.RELICS)
            cards = obs.b.rows(T.CARDS)
            seat = int(obs.g[G.ACTING_SEAT])
            p_row = 0
            player_side = int(obs.g[G.COMBAT_SIDE]) == A.c_side_player
            turn_num = int(c.get("round", 1))
            hand_cnt = sum(
                1 for cr in range(len(cards))
                if int(cards[cr, S.CardCol.ZONE]) == S.Zone.HAND and int(cards[cr, S.CardCol.SEAT]) == seat
            )
            n_hittable = sum(
                1 for cr in range(len(cre))
                if int(cre[cr, S.CreatureCol.KIND]) == S.CreatureKind.ENEMY
                and int(cre[cr, S.CreatureCol.ALIVE]) == 1
                and int(cre[cr, S.CreatureCol.HITTABLE]) == 1
            )
            owned_rels = {
                int(r[S.RelicCol.RELIC_ID])
                for r in rel
                if int(r[S.RelicCol.SEAT]) == seat
                and int(r[S.RelicCol.ZONE]) == S.ItemZone.OWNED
            }

            def rel_var(rid, key, default):
                if rid <= 0:
                    return default
                return int((A.relics.get(str(rid)) or {}).get("vars", {}).get(key, {}).get("base", default))

            end_aoe = 0
            next_aoe = 0
            has_rand_end = False
            end_hits = []
            next_hits = []
            blk_parry = int(cre[p_row, S.CreatureCol.BLOCK]) + int(getattr(obs, "_calc_end_block", 0))
            if player_side and A.c_rel_stone_calendar in owned_rels:
                if turn_num == rel_var(A.c_rel_stone_calendar, "DamageTurn", 7):
                    d = max(0, rel_var(A.c_rel_stone_calendar, "Damage", 52))
                    end_aoe += d
                    if d > 0:
                        end_hits.append(d)
            if player_side and A.c_rel_screaming_flagon in owned_rels and hand_cnt == 0:
                d = max(0, rel_var(A.c_rel_screaming_flagon, "Damage", 20))
                end_aoe += d
                if d > 0:
                    end_hits.append(d)
            if player_side and A.c_rel_obsidian_vice in owned_rels and hand_cnt > 0:
                d = max(0, rel_var(A.c_rel_obsidian_vice, "Damage", 2)) * hand_cnt
                if d > 0:
                    if n_hittable == 1:
                        end_aoe += d
                        end_hits.append(d)
                    elif n_hittable > 1:
                        has_rand_end = True
            if player_side and A.c_rel_parrying_shield in owned_rels and blk_parry >= rel_var(A.c_rel_parrying_shield, "Block", 10):
                d = max(0, rel_var(A.c_rel_parrying_shield, "Damage", 6))
                if d > 0:
                    if n_hittable == 1:
                        end_aoe += d
                        end_hits.append(d)
                    elif n_hittable > 1:
                        has_rand_end = True
            if A.c_rel_mercury_hourglass in owned_rels:
                d = max(0, rel_var(A.c_rel_mercury_hourglass, "Damage", 3))
                next_aoe += d
                if d > 0:
                    next_hits.append(d)
            if A.c_rel_mr_struggles in owned_rels:
                d = max(1, turn_num + 1)
                next_aoe += d
                next_hits.append(d)
            for pr_row in pw:
                if int(pr_row[S.PowerCol.OWNER_ROW]) != p_row:
                    continue
                pid = int(pr_row[S.PowerCol.POWER_ID])
                amt = int(pr_row[S.PowerCol.AMOUNT])
                if pid == A.c_pw_the_bomb and player_side and amt == 1:
                    p_ord = int(pr_row[S.PowerCol.ORDER])
                    pp_list = c.get("player_powers") or ()
                    p_ctr = int(pp_list[p_ord][4]) if 0 <= p_ord < len(pp_list) and len(pp_list[p_ord]) >= 5 else 0
                    d = p_ctr if p_ctr > 0 else 40
                    end_aoe += d
                    end_hits.append(d)
                elif pid == A.c_pw_rolling_boulder and amt > 0:
                    next_aoe += amt
                    next_hits.append(amt)
                elif pid == A.c_pw_god_byrd and amt > 0:
                    next_aoe += amt
                    next_hits.append(amt)

            calc_guarded = getattr(obs, "_calc_foe_guarded", {})
            phase_flags_map = getattr(obs, "_pub_foe_phase_flags", {})
            for e in c.get("enemies", ()):
                if not e.get("alive") or e.get("slot") not in obs.foes:
                    continue
                erow = obs.foes[e["slot"]]
                hittable = int(cre[erow, S.CreatureCol.HITTABLE]) == 1
                ehp = int(cre[erow, S.CreatureCol.HP])
                eblk = int(cre[erow, S.CreatureCol.BLOCK])
                to_kill = ehp + eblk if ehp >= 0 else -1
                slip_amt = sum(
                    max(0, int(pr_row[S.PowerCol.AMOUNT]))
                    for pr_row in pw
                    if int(pr_row[S.PowerCol.OWNER_ROW]) == erow and int(pr_row[S.PowerCol.POWER_ID]) == A.c_pw_slippery
                )
                end_d = end_aoe if hittable else 0
                next_d = next_aoe if hittable else 0
                if (self.cmd.flags & S.ResetFlag.CALC5_TRUTH) and hittable and slip_amt > 0:
                    if end_hits:
                        end_d, _, _ = _sim_slippery_fixed(end_hits, max(0, eblk), slip_amt)
                    if next_hits:
                        next_d, _, _ = _sim_slippery_fixed(next_hits, max(0, eblk), slip_amt)
                fl = 0
                is_guarded = bool(calc_guarded.get(erow, False))
                can_passive_kill = not is_guarded
                if hittable and to_kill >= 0 and end_d >= to_kill and can_passive_kill:
                    fl |= int(S.PubFoePassiveFlag.END_TURN_CAN_KILL)
                if hittable and to_kill >= 0 and next_d >= to_kill and can_passive_kill:
                    fl |= int(S.PubFoePassiveFlag.NEXT_TURN_CAN_KILL)
                if hittable and has_rand_end:
                    fl |= int(S.PubFoePassiveFlag.HAS_RANDOM_END_TURN_PASSIVE)
                fl |= int(phase_flags_map.get(erow, 0))
                pfoe_rows.append(
                    [erow, end_d, next_d, max(0, int(e.get("stuck_arrows", 0))), fl]
                )
            pfoe_rows.sort(key=lambda r: r[0])

        pub_foe_passive = (
            np.array(pfoe_rows, dtype=np.int64)
            if pfoe_rows
            else np.zeros((0, S.PUB_V2_N_COLS[2]), dtype=np.int64)
        )
        if obs.pub_card_row_extra_rows:
            pub_card_row_extra = np.array(
                sorted(obs.pub_card_row_extra_rows, key=lambda r: (r[0], r[5], r[2], r[3])),
                dtype=np.int64,
            )
        else:
            pub_card_row_extra = np.zeros((0, S.PUB_V2_N_COLS[3]), dtype=np.int64)

        mno_rows = []
        if obs.kind == S.Kind.MAP and len(mn_rows):
            for nr in range(len(mn_rows)):
                if (
                    int(mn_rows[nr, S.MapNodeCol.POINT_TYPE]) == A.c_pt_unknown
                    and int(mn_rows[nr, S.MapNodeCol.STATE]) == S.MapNodeState.REACHABLE
                ):
                    ncoord = (int(mn_rows[nr, S.MapNodeCol.ROW]), int(mn_rows[nr, S.MapNodeCol.COL]))
                    chs = children_by_coord.get(ncoord, ())
                    all_shop_ch = bool(chs) and all(type_by_coord.get(ch) == "Shop" for ch in chs)
                    node_bl = {"Shop"} if (prev_was_shop or all_shop_ch) else set()
                    (nm, ne, nt, ns_p, nev), bl_mask = _quantize_unknown_odds(
                        u_odds,
                        node_bl,
                        has_juzu=has_juzu,
                        dowsing_strips_fights=dowsing_strips_fights,
                        lantern_redirect=lantern_redirect,
                        golden_compass_active=golden_compass_active,
                        force_blacklist_shop=False,
                    )
                    winged = bool(cur_coord in type_by_coord and ncoord not in cur_children)
                    mflags = bl_mask | (int(S.PubMapNodeOddsFlag.WINGED_REACHABLE) if winged else 0)
                    mno_rows.append([nr, nm, ne, nt, ns_p, nev, mflags])
        pub_map_node_odds = (
            np.array(mno_rows, dtype=np.int64)
            if mno_rows
            else np.zeros((0, S.PUB_V2_N_COLS[4]), dtype=np.int64)
        )

        pm_rows = []
        if not obs.c and obs.kind in (S.Kind.CARD_REWARD, S.Kind.CARD_SELECT, S.Kind.CONFIRM, S.Kind.BUNDLE):
            open_pots = len(s.get("potions") or ()) < int(s.get("potion_slots", 3))
            gold = int(s.get("gold", 0))
            screen = s.get("reward_screen") or []
            rc_idx = s.get("reward_card_entry_index")
            if screen or (obs.kind == S.Kind.CARD_REWARD and rc_idx is not None):
                pk_rew = int(S.Kind.REWARD)
                fl_base = int(S.PubParentMenuFlag.PENDING)
                for entry in screen:
                    rk = entry.get("kind")
                    spos = min(max(0, int(entry.get("index", 0))), 63)
                    if rk in ("relic", "chest_relic") and entry.get("relic"):
                        vid = obs.id("relic", entry["relic"])
                        if vid > 1:
                            pm_rows.append([
                                pk_rew,
                                int(S.PubParentMenuItemKind.REWARD_RELIC),
                                int(S.PubParentMenuVocabCat.RELIC),
                                vid,
                                -1,
                                -1,
                                fl_base | int(S.PubParentMenuFlag.ENABLED),
                                spos,
                            ])
                    elif rk == "potion" and entry.get("potion"):
                        vid = obs.id("potion", entry["potion"])
                        if vid > 1:
                            fl = fl_base | (int(S.PubParentMenuFlag.ENABLED) if open_pots else 0)
                            pm_rows.append([
                                pk_rew,
                                int(S.PubParentMenuItemKind.REWARD_POTION),
                                int(S.PubParentMenuVocabCat.POTION),
                                vid,
                                -1,
                                -1,
                                fl,
                                spos,
                            ])
                    elif rk == "gold":
                        pm_rows.append([
                            pk_rew,
                            int(S.PubParentMenuItemKind.REWARD_GOLD),
                            int(S.PubParentMenuVocabCat.NONE),
                            0,
                            -1,
                            max(0, int(entry.get("amount", 0))),
                            fl_base | int(S.PubParentMenuFlag.ENABLED),
                            spos,
                        ])
                    elif rk in ("card", "special_card"):
                        pm_rows.append([
                            pk_rew,
                            int(S.PubParentMenuItemKind.REWARD_CARD_PACK),
                            int(S.PubParentMenuVocabCat.NONE),
                            0,
                            -1,
                            -1,
                            fl_base | int(S.PubParentMenuFlag.ENABLED),
                            spos,
                        ])
                if obs.kind == S.Kind.CARD_REWARD and rc_idx is not None:
                    pm_rows.append([
                        pk_rew,
                        int(S.PubParentMenuItemKind.REWARD_CARD_PACK),
                        int(S.PubParentMenuVocabCat.NONE),
                        0,
                        -1,
                        -1,
                        fl_base | int(S.PubParentMenuFlag.ENABLED),
                        min(max(0, int(rc_idx)), 63),
                    ])
            shop = s.get("shop")
            if shop:
                pk_shp = int(S.Kind.SHOP)
                all_shop_entries = (
                    [(ce, "card") for ce in (shop.get("cards") or [])]
                    + [(ce, "card") for ce in (shop.get("colorless_cards") or [])]
                    + [(re, "relic") for re in (shop.get("relics") or [])]
                    + [(pe, "potion") for pe in (shop.get("potions") or [])]
                )
                pend_sr = s.get("pending_shop_relic_entry")
                pend_sr_map = (
                    {
                        len(shop.get("cards") or []) + len(shop.get("colorless_cards") or []) + int(pend_sr[0]): (
                            pend_sr[1],
                            int(pend_sr[2]),
                        )
                    }
                    if pend_sr is not None
                    else {}
                )
                for idx_s, (entry, skind) in enumerate(all_shop_entries):
                    if not entry.get("stocked") and idx_s not in pend_sr_map:
                        continue
                    spos = min(idx_s, 63)
                    if idx_s in pend_sr_map:
                        pr_s = max(0, pend_sr_map[idx_s][1])
                        rname_p = pend_sr_map[idx_s][0]
                        bfl = int(S.PubParentMenuFlag.PENDING) | (
                            int(S.PubParentMenuFlag.AFFORDABLE) if gold >= pr_s else 0
                        )
                        vid = obs.id("relic", rname_p)
                        if vid > 1:
                            pm_rows.append([
                                pk_shp,
                                int(S.PubParentMenuItemKind.SHOP_RELIC),
                                int(S.PubParentMenuVocabCat.RELIC),
                                vid,
                                pr_s,
                                -1,
                                bfl | int(S.PubParentMenuFlag.ENABLED),
                                spos,
                            ])
                        continue
                    pr_s = max(0, int(entry.get("price", 0)))
                    bfl = int(S.PubParentMenuFlag.PENDING) | (
                        int(S.PubParentMenuFlag.AFFORDABLE) if gold >= pr_s else 0
                    )
                    if skind == "card" and entry.get("card"):
                        vid = obs.id("card", entry["card"])
                        if vid > 1:
                            fl = (
                                bfl
                                | (int(S.PubParentMenuFlag.ON_SALE) if entry.get("on_sale") else 0)
                                | int(S.PubParentMenuFlag.ENABLED)
                            )
                            pm_rows.append([
                                pk_shp,
                                int(S.PubParentMenuItemKind.SHOP_CARD),
                                int(S.PubParentMenuVocabCat.CARD),
                                vid,
                                pr_s,
                                max(0, int(entry.get("upgraded", 0))),
                                fl,
                                spos,
                            ])
                    elif skind == "relic" and entry.get("relic"):
                        vid = obs.id("relic", entry["relic"])
                        if vid > 1:
                            pm_rows.append([
                                pk_shp,
                                int(S.PubParentMenuItemKind.SHOP_RELIC),
                                int(S.PubParentMenuVocabCat.RELIC),
                                vid,
                                pr_s,
                                -1,
                                bfl | int(S.PubParentMenuFlag.ENABLED),
                                spos,
                            ])
                    elif skind == "potion" and entry.get("potion"):
                        vid = obs.id("potion", entry["potion"])
                        if vid > 1:
                            fl = bfl | (int(S.PubParentMenuFlag.ENABLED) if open_pots else 0)
                            pm_rows.append([
                                pk_shp,
                                int(S.PubParentMenuItemKind.SHOP_POTION),
                                int(S.PubParentMenuVocabCat.POTION),
                                vid,
                                pr_s,
                                -1,
                                fl,
                                spos,
                            ])
                if not shop.get("fake_merchant") and (
                    not shop.get("removal_used", False)
                    or (obs.ooc_select_kind == "RemoveDeckCard" and obs.ooc_relic_source is None)
                ):
                    spos = min(len(all_shop_entries), 63)
                    has_mc = any(normalized(r) == "MEMBERSHIPCARD" for r in (s.get("relics") or ()))
                    rem_cost_raw = int(shop.get("removal_cost", 75))
                    pr_r = max(
                        0,
                        rem_cost_raw - (25 if has_mc else 50)
                        if shop.get("removal_used", False)
                        else rem_cost_raw,
                    )
                    bfl = int(S.PubParentMenuFlag.PENDING) | (
                        int(S.PubParentMenuFlag.AFFORDABLE) if gold >= pr_r else 0
                    )
                    pm_rows.append([
                        pk_shp,
                        int(S.PubParentMenuItemKind.SHOP_REMOVAL),
                        int(S.PubParentMenuVocabCat.NONE),
                        0,
                        pr_r,
                        -1,
                        bfl | int(S.PubParentMenuFlag.ENABLED),
                        spos,
                    ])
            if s.get("phase") == "RestSite" or (s.get("current_room") or {}).get("room_type") == "RestSite":
                pk_rst = int(S.Kind.REST)
                for idx_r, opt in enumerate(s.get("rest_options") or ()):
                    vid = obs.id("rest_option", opt.get("option_id"))
                    if vid > 1:
                        fl = int(S.PubParentMenuFlag.PENDING) | (
                            int(S.PubParentMenuFlag.ENABLED) if opt.get("enabled", True) else 0
                        )
                        pm_rows.append([
                            pk_rst,
                            int(S.PubParentMenuItemKind.REST_OPTION),
                            int(S.PubParentMenuVocabCat.REST_OPTION),
                            vid,
                            -1,
                            -1,
                            fl,
                            min(idx_r, 63),
                        ])

        if pm_rows:
            pm_rows.sort(key=lambda r: (r[0], r[1], r[7], r[2], r[3], r[4], r[5]))
            dedup_pm = []
            prev_key = None
            for pr in pm_rows:
                k = (pr[0], pr[1], pr[7], pr[2], pr[3], pr[4], pr[5])
                if k != prev_key:
                    dedup_pm.append(pr)
                    prev_key = k
            pub_parent_menu = np.array(dedup_pm, dtype=np.int64)
        else:
            pub_parent_menu = np.zeros((0, S.PUB_V2_N_COLS[5]), dtype=np.int64)
        return (
            pub_run,
            pub_card_meta,
            pub_foe_passive,
            pub_card_row_extra,
            pub_map_node_odds,
            pub_parent_menu,
        )

    def _compute_calc(self, obs):
        b = obs.b
        route = self._compute_route(b)
        combat = obs.c
        empty_turn = np.zeros((0, S.CALC_N_COLS[0]), dtype=np.int64)
        empty_foe = np.zeros((0, S.CALC_N_COLS[1]), dtype=np.int64)
        if not combat:
            return empty_turn, empty_foe, route

        A = self.assets
        g = b.glob
        seats = b.rows(T.SEATS)
        cre = b.rows(T.CREATURES)
        cards = b.rows(T.CARDS)
        s = int(g[G.ACTING_SEAT])
        if not (int(g[G.IN_COMBAT]) == 1 and 0 <= s < len(seats)):
            return empty_turn, empty_foe, route
        P = int(seats[s, S.SeatCol.CREATURE_ROW])
        if not (
            P >= 0
            and int(cre[P, S.CreatureCol.ALIVE]) == 1
            and int(seats[s, S.SeatCol.PRIVATE_VISIBLE]) == 1
        ):
            return empty_turn, empty_foe, route

        pw = b.rows(T.POWERS)
        it = b.rows(T.INTENTS)
        rel = b.rows(T.RELICS)

        foes = [
            e
            for e in range(len(cre))
            if int(cre[e, S.CreatureCol.KIND]) == S.CreatureKind.ENEMY
            and int(cre[e, S.CreatureCol.ALIVE]) == 1
        ]
        pw_by_owner = defaultdict(dict)
        for r in pw:
            own = int(r[S.PowerCol.OWNER_ROW])
            pid = int(r[S.PowerCol.POWER_ID])
            pw_by_owner[own][pid] = pw_by_owner[own].get(pid, 0) + int(r[S.PowerCol.AMOUNT])

        owned_relics = {
            int(r[S.RelicCol.RELIC_ID])
            for r in rel
            if int(r[S.RelicCol.SEAT]) == s
            and int(r[S.RelicCol.ZONE]) == S.ItemZone.OWNED
        }

        # 1.2 Incoming (suppressed if player has ExtraTurnPower e.g. Ambergris)
        dmg_col = int(S.IntentCol.DMG_SEAT0) + s
        inc_from = {e: 0 for e in foes}
        unknown = False
        unk_intents = A.c_intent_unknown
        for r in it:
            e = int(r[S.IntentCol.OWNER_ROW])
            if e not in inc_from:
                continue
            if int(r[S.IntentCol.INTENT_TYPE]) in unk_intents:
                unknown = True
            d = int(r[dmg_col])
            if d >= 0:
                inc_from[e] += d * int(r[S.IntentCol.HITS])
        incoming = sum(inc_from.values())

        # Collect VARS of HAND cards directly from FrameBuilder._vars
        hand = [
            c
            for c in range(len(cards))
            if int(cards[c, S.CardCol.ZONE]) == S.Zone.HAND
            and int(cards[c, S.CardCol.SEAT]) == s
        ]
        hand_set = set(hand)
        cv = {c: ({}, {}) for c in hand}
        for tbl_id, row_idx, mat in b._vars:
            if tbl_id == T.CARDS and row_idx in hand_set:
                un, tg = cv[row_idx]
                for vr in mat:
                    if int(vr[S.VarCol.FLAGS]) & S.VarFlag.ENCHANTMENT:
                        continue
                    k = int(vr[S.VarCol.VAR_ID])
                    t_row = int(vr[S.VarCol.TARGET_ROW])
                    sh = int(vr[S.VarCol.SHOWN])
                    if t_row < 0:
                        un[k] = sh
                    else:
                        tg[(k, t_row)] = sh

        # 1.2 Powers, relics, limits, replay & once-modifiers
        vids = A.c_var_ids
        vid_dmg = vids["Damage"]
        vid_cdmg = vids["CalculatedDamage"]
        vid_odmg = vids["OstyDamage"]
        vid_hits = vids["HitCount"]
        vid_chits = vids["CalculatedHits"]
        vid_vhits = vids.get("ViolenceHits", 0)
        vid_cshivs = vids["CalculatedShivs"]
        vid_blk = vids["Block"]
        vid_cblk = vids["CalculatedBlock"]
        vid_hpl = vids["HpLoss"]
        vid_rep = vids["Repeat"]
        vid_ccards = vids["CalcCards"]
        vid_cards = vids["Cards"]
        vid_shivs = vids["Shivs"]
        vid_cbase = vids["CalculationBase"]
        vid_cextra = vids["CalculationExtra"]
        vid_dthresh = vids["DoomThreshold"]
        vid_doom_pw = vids["DoomPower"]
        vid_weak_pw = vids["WeakPower"]
        vid_vuln_pw = vids["VulnerablePower"]
        vid_poison_pw = vids["PoisonPower"]
        vid_frail_pw = vids["FrailPower"]
        vid_thresh = vids["Threshold"]

        player_side = int(g[G.COMBAT_SIDE]) == A.c_side_player
        block_now = int(cre[P, S.CreatureCol.BLOCK])
        hp = int(cre[P, S.CreatureCol.HP])
        E = int(seats[s, S.SeatCol.ENERGY])
        ST = max(int(seats[s, S.SeatCol.STARS]), 0)
        arrows = max(int(seats[s, S.SeatCol.ARROWS_AVAILABLE]), 0)
        cards_played_turn = int(seats[s, S.SeatCol.CARDS_PLAYED_TURN])
        skills_played_turn = int(seats[s, S.SeatCol.SKILLS_PLAYED_TURN])
        attacks_played_turn = int(seats[s, S.SeatCol.ATTACKS_PLAYED_TURN])

        pw_order = defaultdict(dict)
        foe_set = set(foes)
        foe_idx_map = {e: f for f, e in enumerate(foes)}
        foe_alive_by_row = {int(r_c): True for r_c in range(len(cre)) if int(cre[r_c, S.CreatureCol.ALIVE]) == 1}

        for r in pw:
            own = int(r[S.PowerCol.OWNER_ROW])
            pid = int(r[S.PowerCol.POWER_ID])
            ord_v = int(r[S.PowerCol.ORDER])
            if pid not in pw_order[own] or ord_v < pw_order[own][pid]:
                pw_order[own][pid] = ord_v

        p_pw = pw_by_owner[P]
        p_ord = pw_order[P]

        # Allies / pets (Osty & Wuppy)
        wuppy_hp = 0
        osty_hp = 0
        has_pet = False
        if combat.get("pet"):
            pet = combat["pet"]
            if int(pet.get("hp", 0)) > 0:
                has_pet = True
                if any(pp[0] in ("DIE_FOR_YOU", "DIE_FOR_YOU_POWER") for pp in pet.get("powers", ())):
                    osty_hp = int(pet["hp"])
        for r_c in range(len(cre)):
            if int(cre[r_c, S.CreatureCol.KIND]) == S.CreatureKind.PET and int(cre[r_c, S.CreatureCol.SEAT]) == s and int(cre[r_c, S.CreatureCol.ALIVE]) == 1:
                has_pet = True
                c_pw_r = pw_by_owner[r_c]
                if A.c_pw_wuppy > 0 and A.c_pw_wuppy in c_pw_r:
                    wuppy_hp += max(0, int(cre[r_c, S.CreatureCol.HP]))

        skip_enemy_turn = A.c_pw_extra_turn > 0 and p_pw.get(A.c_pw_extra_turn, 0) > 0
        if skip_enemy_turn:
            for e_id in inc_from:
                inc_from[e_id] = 0
            unknown = False

        # Limits & waivers (ObsEncoder.Calc.cs:1029-1482)
        has_chains = A.c_pw_chains_of_binding > 0 and A.c_pw_chains_of_binding in p_pw
        bound_remaining = (0 if combat.get("chains_bound_card_played") else 1) if has_chains else 0
        limits = {
            "max_cards": 1 << 30,
            "max_skills": 1 << 30,
            "max_bound": bound_remaining if has_chains else (1 << 30),
            "free_both": 0,
            "free_eng": max(0, p_pw.get(A.c_pw_free_card, 0)) if A.c_pw_free_card > 0 else 0,
            "free_skl": max(0, p_pw.get(A.c_pw_free_skill, 0)) if A.c_pw_free_skill > 0 else 0,
            "free_atk": max(0, p_pw.get(A.c_pw_free_attack, 0)) if A.c_pw_free_attack > 0 else 0,
            "free_pwr": max(0, p_pw.get(A.c_pw_free_power, 0)) if A.c_pw_free_power > 0 else 0,
            "free_eth": max(0, p_pw.get(A.c_pw_veilpiercer, 0)) if A.c_pw_veilpiercer > 0 else 0,
        }
        if A.c_pw_ringing > 0 and A.c_pw_ringing in p_pw:
            limits["max_cards"] = min(limits["max_cards"], max(0, 1 - cards_played_turn))
        if A.c_pw_sloth > 0 and A.c_pw_sloth in p_pw:
            limits["max_cards"] = min(limits["max_cards"], max(0, 3 - max(0, p_pw[A.c_pw_sloth])))
        if A.c_pw_encore > 0 and A.c_pw_encore in p_pw:
            limits["max_cards"] = min(limits["max_cards"], max(0, p_pw[A.c_pw_encore]))
        if A.c_pw_smoggy > 0 and A.c_pw_smoggy in p_pw:
            limits["max_skills"] = min(limits["max_skills"], 1 if skills_played_turn == 0 else 0)
        # VoidForm free card: add 1 per remaining VoidForm trigger
        if A.c_pw_void_form > 0 and A.c_pw_void_form in p_pw:
            vf_amt = max(0, p_pw[A.c_pw_void_form])
            if vf_amt > 0:
                vf_played = int(combat.get("void_form_played", cards_played_turn))
                if vf_amt > vf_played:
                    limits["free_both"] += vf_amt - vf_played

        buffers = max(0, p_pw.get(A.c_pw_buffer, 0)) if A.c_pw_buffer > 0 else 0
        intangible = A.c_pw_intangible > 0 and A.c_pw_intangible in p_pw
        accuracy_amt = p_pw.get(A.c_pw_accuracy, 0) if A.c_pw_accuracy > 0 else 0
        strength_amt = p_pw.get(A.c_pw_strength, 0) if A.c_pw_strength > 0 else 0
        pb_live_amt = max(0, p_pw.get(A.c_pw_phantom_blades, 0)) if A.c_pw_phantom_blades > 0 else 0
        corruption = A.c_pw_corruption > 0 and A.c_pw_corruption in p_pw
        focus_amt = p_pw.get(A.c_pw_focus, 0) if A.c_pw_focus > 0 else 0
        cruelty_amt = max(0, p_pw.get(A.c_pw_cruelty, 0)) if A.c_pw_cruelty > 0 else 0
        player_weak = A.c_pw_weak > 0 and A.c_pw_weak in p_pw
        player_vuln = A.c_pw_vulnerable > 0 and A.c_pw_vulnerable in p_pw
        player_colossus = A.c_pw_colossus > 0 and A.c_pw_colossus in p_pw
        debilitate_amt = p_pw.get(A.c_pw_debilitate, 0) if A.c_pw_debilitate > 0 else 0

        dup_stacks = max(0, p_pw.get(A.c_pw_duplication, 0)) if A.c_pw_duplication > 0 else 0
        echo_amt = max(0, p_pw.get(A.c_pw_echo_form, 0)) if A.c_pw_echo_form > 0 else 0
        first_started = int(combat.get("cards_first_in_series_this_turn", 0))
        replay_budget = {
            "any_dup": dup_stacks,
            "any_echo": max(0, echo_amt - first_started) if echo_amt > 0 else 0,
            "skill_burst": max(0, p_pw.get(A.c_pw_burst, 0)) if A.c_pw_burst > 0 else 0,
            "atk_onetwo": max(0, p_pw.get(A.c_pw_one_two_punch, 0)) if A.c_pw_one_two_punch > 0 else 0,
            "wah_cho_ki": max(0, p_pw.get(A.c_pw_ki_verse, 0)) if A.c_pw_ki_verse > 0 else 0,
            "any_axe": 0,
        }

        thorns = max(0, p_pw.get(A.c_pw_thorns, 0)) if A.c_pw_thorns > 0 else 0
        reflect = max(0, p_pw.get(A.c_pw_reflect, 0)) if A.c_pw_reflect > 0 else 0
        flame_barrier = max(0, p_pw.get(A.c_pw_flame_barrier, 0)) if A.c_pw_flame_barrier > 0 else 0
        artifact_amt = max(0, p_pw.get(A.c_pw_artifact, 0)) if A.c_pw_artifact > 0 else 0
        plating = max(0, p_pw.get(A.c_pw_plating, 0)) if player_side else 0
        constrict = max(0, p_pw.get(A.c_pw_constrict, 0))
        constrict_order = p_ord.get(A.c_pw_constrict, -1)
        shadowmeld_amt = max(0, p_pw.get(A.c_pw_shadowmeld, 0)) if (A.c_pw_shadowmeld > 0 and player_side) else 0
        shadowmeld_order = p_ord.get(A.c_pw_shadowmeld, -1)
        has_no_draw = A.c_pw_no_draw > 0 and A.c_pw_no_draw in p_pw
        player_doom = max(0, p_pw.get(A.c_pw_doom, 0)) if (A.c_pw_doom > 0 and player_side) else 0
        player_doom_order = p_ord.get(A.c_pw_doom, -1)
        consuming_shadow_amt = max(0, p_pw.get(A.c_pw_consuming_shadow, 0)) if A.c_pw_consuming_shadow > 0 else 0
        consuming_shadow_order = p_ord.get(A.c_pw_consuming_shadow, -1)
        loop_amt = max(0, p_pw.get(A.c_pw_loop, 0)) if A.c_pw_loop > 0 else 0
        thunder_amt = max(0, p_pw.get(A.c_pw_thunder, 0)) if A.c_pw_thunder > 0 else 0
        hailstorm_amt = max(0, p_pw.get(A.c_pw_hailstorm, 0)) if A.c_pw_hailstorm > 0 else 0
        disintegration_amt = max(0, p_pw.get(A.c_pw_disintegration, 0)) if A.c_pw_disintegration > 0 else 0

        # MagicBomb, Demise, InsatiableDominion (collect individual early hits for exact order/doom check)
        early_power_hits = []
        magic_bomb_total = 0
        demise_amt = 0
        insatiable_amt = 0
        for pr_row in pw:
            if int(pr_row[S.PowerCol.OWNER_ROW]) != P:
                continue
            pid = int(pr_row[S.PowerCol.POWER_ID])
            amt = max(0, int(pr_row[S.PowerCol.AMOUNT]))
            if amt <= 0:
                continue
            ord_v = int(pr_row[S.PowerCol.ORDER])
            if pid == A.c_pw_magic_bomb and A.c_pw_magic_bomb > 0:
                app_r = int(pr_row[S.PowerCol.APPLIER_ROW])
                if app_r >= 0 and foe_alive_by_row.get(app_r, False):
                    magic_bomb_total += amt
                    if player_side:
                        early_power_hits.append((amt, False, False, -1, player_doom > 0 and ord_v < player_doom_order))
            elif pid == A.c_pw_demise and A.c_pw_demise > 0:
                demise_amt += amt
                if player_side:
                    early_power_hits.append((amt, False, True, -1, player_doom > 0 and ord_v < player_doom_order))
            elif pid == A.c_pw_insatiable_dominion and A.c_pw_insatiable_dominion > 0:
                insatiable_amt += amt

        # Seat relics scan (ObsEncoder.Calc.cs:1409-1482)
        orichalcum = False
        fake_orichalcum = False
        cloak_clasp = False
        ripple_basin = False
        gold_cables = False
        infused_bonus = 0
        tungsten_rod = False
        beating_remnant = False
        paper_krane = False
        paper_phrog = False
        vambrace_rem = 0
        paels_rem = 0
        chem_x_bonus = 0
        thumb_cnt = 0
        stone_calendar_dmg = 0
        screaming_flagon_dmg = 0
        for r in rel:
            if int(r[S.RelicCol.SEAT]) != s or int(r[S.RelicCol.ZONE]) != int(S.ItemZone.OWNED):
                continue
            rid = int(r[S.RelicCol.RELIC_ID])
            st_r = int(r[S.RelicCol.STATUS])
            ctr_r = int(r[S.RelicCol.COUNTER])
            if rid == A.c_rel_orichalcum:
                orichalcum = True
            elif rid == A.c_rel_fake_orichalcum and A.c_rel_fake_orichalcum > 0:
                fake_orichalcum = True
            elif rid == A.c_rel_cloak_clasp and A.c_rel_cloak_clasp > 0:
                cloak_clasp = True
            elif rid == A.c_rel_ripple_basin and A.c_rel_ripple_basin > 0:
                ripple_basin = True
            elif rid == A.c_rel_gold_plated_cables and A.c_rel_gold_plated_cables > 0:
                gold_cables = True
            elif rid == A.c_rel_infused_core and A.c_rel_infused_core > 0:
                infused_bonus += max(0, A.c_infused_core_extra)
            elif rid == A.c_rel_tungsten_rod and A.c_rel_tungsten_rod > 0:
                tungsten_rod = True
            elif rid == A.c_rel_beating_remnant and A.c_rel_beating_remnant > 0:
                beating_remnant = True
            elif rid == A.c_rel_paper_krane and A.c_rel_paper_krane > 0:
                paper_krane = True
            elif rid == A.c_rel_paper_phrog and A.c_rel_paper_phrog > 0:
                paper_phrog = True
            elif rid == A.c_rel_brilliant_scarf and A.c_rel_brilliant_scarf > 0 and st_r == A.c_rel_status_active:
                limits["free_both"] += 1
            elif rid == A.c_rel_velvet_choker and A.c_rel_velvet_choker > 0:
                limits["max_cards"] = min(limits["max_cards"], max(0, 6 - max(0, ctr_r)))
            elif rid == A.c_rel_throwing_axe and A.c_rel_throwing_axe > 0 and st_r == A.c_rel_status_active:
                replay_budget["any_axe"] += 1
            elif rid == A.c_rel_vambrace and A.c_rel_vambrace > 0 and st_r == A.c_rel_status_active:
                vambrace_rem = 1
            elif rid == A.c_rel_paels_legion and A.c_rel_paels_legion > 0 and ctr_r <= 0:
                paels_rem = 1
            elif rid == A.c_rel_chemical_x and A.c_rel_chemical_x > 0:
                chem_x_bonus += 2
            elif rid == A.c_rel_thumbscrew and A.c_rel_thumbscrew > 0:
                thumb_cnt += 1
            elif rid == A.c_rel_stone_calendar and A.c_rel_stone_calendar > 0:
                if int(combat.get("turn_number", 0)) == A.c_rel_stone_cal_turn:
                    stone_calendar_dmg += A.c_rel_stone_cal_dmg
            elif rid == A.c_rel_screaming_flagon and A.c_rel_screaming_flagon > 0:
                if int(g[G.COMBAT_SIDE]) == A.c_side_player and len([
                    1 for c in range(len(cards))
                    if int(cards[c, S.CardCol.ZONE]) == S.Zone.HAND and int(cards[c, S.CardCol.SEAT]) == s
                ]) == 0:
                    screaming_flagon_dmg += A.c_rel_screaming_flagon_dmg

        brc_raw = combat.get("beating_remnant_cap")
        beating_rem_cap = (
            max(
                0,
                int(brc_raw)
                if brc_raw is not None
                else (A.c_rel_beating_rem_cap - int(combat.get("lost_hp_this_turn") or 0)),
            )
            if beating_remnant
            else (1 << 30)
        )
        unmov_amt = max(0, p_pw.get(A.c_pw_unmovable, 0)) if A.c_pw_unmovable > 0 else 0
        unmov_rem = max(0, unmov_amt - int(combat.get("unmovable_other_plays", 0))) if unmov_amt > 0 else 0
        once_blk_active = unmov_rem > 0 or vambrace_rem > 0 or paels_rem > 0
        extra_2x_slots = max(0, unmov_rem - 1)
        slot0_mult = (2 if unmov_rem > 0 else 1) * (2 if vambrace_rem > 0 else 1) * (2 if paels_rem > 0 else 1)

        pen_nib_live = bool(combat.get("pen_nib_live", False))
        lethality_amt = max(0, p_pw.get(A.c_pw_lethality, 0)) if A.c_pw_lethality > 0 else 0
        lethality_live = lethality_amt > 0 and attacks_played_turn == 0
        vigor_amt = max(0, p_pw.get(A.c_pw_vigor, 0)) if A.c_pw_vigor > 0 else 0
        gigant_rem = max(0, p_pw.get(A.c_pw_gigantification, 0)) if A.c_pw_gigantification > 0 else 0
        aim_amt = max(0, p_pw.get(A.c_pw_aim, 0)) if A.c_pw_aim > 0 else 0
        quietus_amt = max(0, p_pw.get(A.c_pw_quietus, 0)) if A.c_pw_quietus > 0 else 0
        once_dmg_info = {
            "active": bool(pen_nib_live or lethality_live or vigor_amt > 0 or gigant_rem > 0 or aim_amt > 0 or quietus_amt > 0 or pb_live_amt > 0),
            "general_live": bool(pen_nib_live or lethality_live or vigor_amt > 0 or gigant_rem > 0 or quietus_amt > 0),
            "arrow_live": bool(aim_amt > 0),
            "gigant_rem": gigant_rem,
            "vigor_amt": vigor_amt,
            "aim_amt": aim_amt,
            "quietus_amt": quietus_amt,
            "pb_live_amt": pb_live_amt,
            "pen_nib_live": pen_nib_live,
            "lethality_live": lethality_live,
        }

        stretch_amt = p_pw.get(A.c_pw_stretch, 0) if (A.c_pw_stretch > 0 and player_side) else 0
        use_stretch_bonus = bool(self.cmd.flags & S.ResetFlag.CALC_FOOL_STRETCH_ONCE) and stretch_amt > 0
        wither_left = []
        wither_hit_dmg = 3
        if (self.cmd.flags & S.ResetFlag.CALC_WITHERING_PRESENCE) and player_side:
            total_wither_upg = sum(
                max(0, int(e_m.get("wither_upgrade_count", 0))) for e_m in (combat.get("enemies") or ()) if e_m.get("alive")
            )
            next_wither_dmg = 3 * (1 + total_wither_upg)
            if A.c_pw_withering_presence > 0:
                for pr_row in pw:
                    if int(pr_row[S.PowerCol.POWER_ID]) == A.c_pw_withering_presence:
                        own = int(pr_row[S.PowerCol.OWNER_ROW])
                        if own in foe_set or own == P:
                            wither_left.append(max(1, int(pr_row[S.PowerCol.AMOUNT])))
            wither_hit_dmg = min(next_wither_dmg, 1) if intangible else next_wither_dmg

        # Collect VARS of HAND cards directly from FrameBuilder._vars
        hand = [
            c
            for c in range(len(cards))
            if int(cards[c, S.CardCol.ZONE]) == S.Zone.HAND
            and int(cards[c, S.CardCol.SEAT]) == s
        ]
        hand_set = set(hand)
        cv = {c: ({}, {}) for c in hand}
        for tbl_id, row_idx, mat in b._vars:
            if tbl_id == T.CARDS and row_idx in hand_set:
                un, tg = cv[row_idx]
                for vr in mat:
                    if int(vr[S.VarCol.FLAGS]) & S.VarFlag.ENCHANTMENT:
                        continue
                    k = int(vr[S.VarCol.VAR_ID])
                    t_row = int(vr[S.VarCol.TARGET_ROW])
                    sh = int(vr[S.VarCol.SHOWN])
                    if t_row < 0:
                        un[k] = sh
                    else:
                        tg[(k, t_row)] = sh

        def _apply_shadowmeld(raw_e):
            if shadowmeld_amt > 0 and raw_e > 0:
                return min(raw_e << min(shadowmeld_amt, 28), 0x1FFFFFFF)
            return raw_e

        hittable = {e: int(cre[e, S.CreatureCol.HITTABLE]) == 1 for e in foes}
        n_hittable = sum(hittable.values())

        # Precompute enemy-level guards/meta needed for ConsumingShadow & EOT kills
        row_to_slot = {erow: slot for slot, erow in obs.foes.items()}
        enemy_meta_by_row = {
            obs.foes[em["slot"]]: em
            for em in (combat.get("enemies") or ())
            if em.get("slot") in obs.foes
        }
        reattach_alive = (
            sum(1 for e_id in foes if A.c_pw_reattach > 0 and A.c_pw_reattach in pw_by_owner[e_id])
            if foes else 0
        )
        guarded_set = A.c_guarded_powers
        unmodeled_guard_ids = {
            pid for pid in (A.c_pw_buffer, A.c_pw_hard_to_kill, A.c_pw_curl_up) if pid > 0
        }
        guarded_list = []
        non_slip_guarded_list = []
        death_guarded_list = []
        non_death_dmg_guarded_list = []
        has_adaptable_list = []
        foe_hp_list = []
        foe_blk_list = []
        foe_explosive_list = []
        foe_steam_list = []
        foe_slip_list = []
        foe_hs_list = []
        foe_hs_amt_list = []
        foe_doom_list = []
        foe_heals_list = []
        foe_vital_spark_list = []
        foe_enrage_list = []
        foe_reattach_list = []
        foe_stats = []
        vital_spark_sources = []
        w_heal_foes = set()
        if A.c_intent_heal > 0:
            for r_it in it:
                if int(r_it[S.IntentCol.INTENT_TYPE]) == A.c_intent_heal:
                    w_heal_foes.add(int(r_it[S.IntentCol.OWNER_ROW]))
        for e in foes:
            ep = pw_by_owner[e]
            e_hp = int(cre[e, S.CreatureCol.HP])
            e_blk = max(0, int(cre[e, S.CreatureCol.BLOCK]))
            slip_a = max(0, ep.get(A.c_pw_slippery, 0)) if A.c_pw_slippery > 0 else 0
            hs_r = max(0, ep[A.c_pw_hardened_shell]) if (A.c_pw_hardened_shell > 0 and A.c_pw_hardened_shell in ep) else (1 << 30)
            hs_amt_v = next(
                (
                    max(0, int(pp[3] if len(pp) > 3 else pp[1]))
                    for pp in (enemy_meta_by_row.get(e, {}).get("powers") or ())
                    if pp[0] in ("HARDENED_SHELL", "HARDENED_SHELL_POWER")
                ),
                1 << 30,
            )
            has_adap = A.c_pw_adaptable > 0 and A.c_pw_adaptable in ep
            has_reatt = A.c_pw_reattach > 0 and A.c_pw_reattach in ep
            has_illu = A.c_pw_illusion > 0 and A.c_pw_illusion in ep
            sk_active_e = (
                A.c_pw_skittish > 0
                and ep.get(A.c_pw_skittish, 0) > 0
                and not bool(enemy_meta_by_row.get(e, {}).get("skittish_triggered", False))
            )
            steam_a = max(0, ep.get(A.c_pw_steam_eruption, 0)) if A.c_pw_steam_eruption > 0 else 0
            buf_g = A.c_pw_buffer > 0 and A.c_pw_buffer in ep
            nd_dmg_g = (slip_a > 0) or (hs_r == 0) or buf_g or sk_active_e
            d_g = has_adap or (has_reatt and reattach_alive >= 2) or has_illu
            ns_g = d_g or nd_dmg_g or any(pid in ep for pid in guarded_set)
            grd = ns_g or (any(pid in ep for pid in guarded_set)) or (has_reatt and reattach_alive >= 2)
            foe_hp_list.append(e_hp)
            foe_blk_list.append(e_blk)
            foe_slip_list.append(slip_a)
            foe_hs_list.append(hs_r)
            foe_hs_amt_list.append(hs_amt_v)
            has_adaptable_list.append(has_adap)
            death_guarded_list.append(d_g or (bool(self.cmd.flags & S.ResetFlag.CALC_STEAM_ERUPTION) and steam_a > 0))
            non_death_dmg_guarded_list.append(nd_dmg_g)
            non_slip_guarded_list.append(ns_g)
            guarded_list.append(grd)
            exp_a = max(0, ep.get(A.c_pw_explosive, 0)) if A.c_pw_explosive > 0 else 0
            foe_explosive_list.append(exp_a)
            foe_steam_list.append(steam_a)
            foe_doom_list.append(0 if (skip_enemy_turn or not player_side or A.c_pw_doom <= 0) else max(0, ep.get(A.c_pw_doom, 0)))
            foe_heals_list.append(e in w_heal_foes)
            vs_a = max(0, ep.get(A.c_pw_vital_spark, 0)) if (A.c_pw_vital_spark > 0 and player_side) else 0
            foe_vital_spark_list.append(vs_a)
            if vs_a > 0:
                vital_spark_sources.append(vs_a)
            enr_a = max(0, ep.get(A.c_pw_enrage, 0)) if A.c_pw_enrage > 0 else 0
            foe_enrage_list.append(enr_a)
            foe_reattach_list.append(has_reatt)
            f_str = ep.get(A.c_pw_strength, 0) if A.c_pw_strength > 0 else 0
            f_wk = A.c_pw_weak > 0 and A.c_pw_weak in ep
            f_deb = A.c_pw_debilitate > 0 and A.c_pw_debilitate in ep
            f_vuln = A.c_pw_vulnerable > 0 and A.c_pw_vulnerable in ep
            foe_stats.append([f_str, f_wk, False, enr_a, f_deb, f_vuln])

        # 1.3 Orbs + EOT AoE + ConsumingShadow (ObsEncoder.Calc.cs:1519-1782)
        gold_cables = A.c_rel_gold_plated_cables > 0 and A.c_rel_gold_plated_cables in owned_relics
        orbs_det = combat.get("orbs_detailed") or ()
        frost_block = 0
        frost_count = 0
        lightning_passive = 0
        glass_passive = 0
        cs_frost_block = 0
        cs_aoe_dmg = 0
        cs_single_dmg = 0
        cs_dark_per_foe = [0] * len(foes)
        eot_aoe_hit_list = []
        eot_single_hit_list = []
        if player_side:
            for oi, orb in enumerate(orbs_det):
                oname = orb[0]
                pas = max(0, int(orb[1]))
                front = gold_cables and oi == 0
                if oname == "FROST":
                    frost_count += 1
                    frost_block += pas + (pas if front else 0)
                elif oname == "LIGHTNING":
                    lightning_passive += pas + (pas if front else 0)
                    if pas > 0:
                        eot_single_hit_list.append(pas)
                    if front and pas > 0:
                        eot_single_hit_list.append(pas)
                elif oname == "GLASS":
                    pas2 = 0
                    if front:
                        base_after1 = max(0, pas - focus_amt)
                        base_dec = max(0, base_after1 - 1) if pas > 0 else base_after1
                        pas2 = max(0, base_dec + focus_amt) if (pas > 0 or focus_amt > 0) else 0
                    glass_passive += pas + pas2
                    if pas > 0:
                        eot_aoe_hit_list.append(pas)
                    if front and pas2 > 0:
                        eot_aoe_hit_list.append(pas2)
            if frost_count >= 1 and hailstorm_amt > 0:
                eot_aoe_hit_list.append(hailstorm_amt)

        eot_aoe_relic_power = 0
        if player_side:
            if stone_calendar_dmg > 0:
                eot_aoe_relic_power += stone_calendar_dmg
                eot_aoe_hit_list.append(stone_calendar_dmg)
            if screaming_flagon_dmg > 0:
                eot_aoe_relic_power += screaming_flagon_dmg
                eot_aoe_hit_list.append(screaming_flagon_dmg)
            if A.c_pw_the_bomb > 0:
                pp_list = combat.get("player_powers") or ()
                for pr_row in pw:
                    if (
                        int(pr_row[S.PowerCol.OWNER_ROW]) == P
                        and int(pr_row[S.PowerCol.POWER_ID]) == A.c_pw_the_bomb
                        and int(pr_row[S.PowerCol.AMOUNT]) == 1
                    ):
                        p_ord_b = int(pr_row[S.PowerCol.ORDER])
                        p_ctr = int(pp_list[p_ord_b][4]) if 0 <= p_ord_b < len(pp_list) and len(pp_list[p_ord_b]) >= 5 else 0
                        bomb_d = p_ctr if p_ctr > 0 else max(0, int(combat.get("the_bomb_damage", 40)))
                        if bomb_d > 0:
                            eot_aoe_relic_power += bomb_d
                            eot_aoe_hit_list.append(bomb_d)

        aoe_passive = (glass_passive + (hailstorm_amt if frost_count >= 1 else 0) + eot_aoe_relic_power) if player_side else 0

        if player_side and consuming_shadow_amt > 0 and orbs_det:
            to_evoke = min(consuming_shadow_amt, len(orbs_det))
            det_dark = n_hittable == 1 or lightning_passive == 0
            sim_f_hp = list(foe_hp_list)
            sim_f_blk = list(foe_blk_list)
            sim_f_hit = [hittable[e] and foe_hp_list[f] > 0 for f, e in enumerate(foes)]
            if det_dark and n_hittable > 1:
                for f, e in enumerate(foes):
                    if hittable[e] and sim_f_hp[f] < 0:
                        det_dark = False
                        break
                    if hittable[e] and aoe_passive > 0:
                        if guarded_list[f]:
                            det_dark = False
                            break
                        bu = min(sim_f_blk[f], aoe_passive)
                        sim_f_blk[f] -= bu
                        sim_f_hp[f] = max(0, sim_f_hp[f] - (aoe_passive - bu))
                        sim_f_hit[f] = sim_f_hp[f] > 0
            sole_hittable = next((f for f, e in enumerate(foes) if hittable[e]), -1) if n_hittable == 1 else -1
            for ei_cs in range(to_evoke):
                oi_cs = len(orbs_det) - 1 - ei_cs
                oname, pas_raw, evk_raw = orbs_det[oi_cs][0], max(0, int(orbs_det[oi_cs][1])), max(0, int(orbs_det[oi_cs][2]))
                front = gold_cables and oi_cs == 0
                if oname == "FROST":
                    cs_frost_block += evk_raw
                elif oname == "GLASS":
                    p_after = max(0, pas_raw - (2 if front else 1))
                    g_evk = p_after * 2
                    cs_aoe_dmg += g_evk
                    if g_evk > 0:
                        eot_aoe_hit_list.append(g_evk)
                    if det_dark and n_hittable > 1 and g_evk > 0:
                        for f in range(len(foes)):
                            if not sim_f_hit[f]:
                                continue
                            if guarded_list[f]:
                                det_dark = False
                                break
                            bu = min(sim_f_blk[f], g_evk)
                            sim_f_blk[f] -= bu
                            sim_f_hp[f] = max(0, sim_f_hp[f] - (g_evk - bu))
                            if sim_f_hp[f] <= 0:
                                sim_f_hit[f] = False
                elif oname == "LIGHTNING":
                    if n_hittable == 1:
                        cs_single_dmg += evk_raw + thunder_amt
                        if evk_raw > 0:
                            eot_single_hit_list.append(evk_raw)
                        if thunder_amt > 0:
                            eot_single_hit_list.append(thunder_amt)
                    else:
                        det_dark = False
                elif oname == "DARK":
                    post_dark_evk = evk_raw + pas_raw * (2 if front else 1)
                    if n_hittable == 1 and sole_hittable >= 0:
                        cs_dark_per_foe[sole_hittable] += post_dark_evk
                    elif det_dark and n_hittable > 1:
                        best_f = -1
                        best_h_v = 1 << 30
                        for f in range(len(foes)):
                            if sim_f_hit[f] and sim_f_hp[f] < best_h_v:
                                best_h_v = sim_f_hp[f]
                                best_f = f
                        if best_f >= 0:
                            cs_dark_per_foe[best_f] += post_dark_evk
                            if not guarded_list[best_f]:
                                bu = min(sim_f_blk[best_f], post_dark_evk)
                                sim_f_blk[best_f] -= bu
                                sim_f_hp[best_f] = max(0, sim_f_hp[best_f] - (post_dark_evk - bu))
                                if sim_f_hp[best_f] <= 0:
                                    sim_f_hit[best_f] = False
                            else:
                                det_dark = False
        aoe_passive += cs_aoe_dmg

        cs_frost_eff = (
            _apply_shadowmeld(cs_frost_block)
            if (shadowmeld_amt > 0 and consuming_shadow_order >= 0 and consuming_shadow_order < shadowmeld_order)
            else cs_frost_block
        )

        # Turn-end block & hits
        sim_hits = list(early_power_hits) if player_side else []
        end_dmg = magic_bomb_total if player_side else 0
        end_loss = demise_amt if player_side else 0
        player_tainted_amt = max(0, p_pw.get(A.c_pw_tainted, 0)) if A.c_pw_tainted > 0 else 0
        before_doom_hand = player_doom > 0
        draw_count = int(combat.get("draw_count", 0))
        discard_count = int(combat.get("discard_count", 0))
        cards_exhausted_turn = int(combat.get("cards_exhausted_this_turn", 0))
        exhaust_count_combat = int(combat.get("exhaust_count", 0))
        doom_applied_turn = bool(combat.get("doom_applied_this_turn", False))
        has_any_arrows = bool(combat.get("player_has_any_arrows", arrows > 0))
        lost_hp_this_turn = bool(combat.get("lost_hp_this_turn", False))
        osty_missing = bool(combat.get("osty_missing"))
        hand_meta = combat.get("hand_meta") or ()
        hand_target_damage = combat.get("hand_target_damage") or ()

        # Pre-check EscapePlan guaranteed skill draws from draw/discard metadata
        draw_det = combat.get("draw_detailed") or ()
        discard_det = combat.get("discard_detailed") or ()
        top_draw_cnt = max(0, int(combat.get("draw_known_top", 0)))

        def _is_skill_name(cname):
            if not cname:
                return False
            try:
                return bool(A.card_is_skill.get(A.id("card", cname), False))
            except Exception:
                return False

        draw_all_skill = bool(draw_det) and all(_is_skill_name(cd.get("card")) for cd in draw_det)
        discard_all_skill = bool(discard_det) and all(_is_skill_name(cd.get("card")) for cd in discard_det)
        draw_top1_skill = top_draw_cnt >= 1 and len(draw_det) >= 1 and _is_skill_name(draw_det[0].get("card"))
        draw_top2_skill = (
            top_draw_cnt >= 2
            and len(draw_det) >= 2
            and _is_skill_name(draw_det[0].get("card"))
            and _is_skill_name(draw_det[1].get("card"))
        )

        H = []
        free_slots_base = max(0, 10 - (len(hand) - 1))
        non_atk_in_hand = 0
        bound_in_hand_cnt = 0
        bound_playable_cnt = 0

        for c in hand:
            cid = int(cards[c, S.CardCol.CARD_ID])
            un, tg = cv[c]
            if A.c_card_normality > 0 and cid == A.c_card_normality:
                norm_left = un.get(vid_ccards) if vid_ccards > 0 else None
                limits["max_cards"] = min(limits["max_cards"], max(0, norm_left if norm_left is not None else 3 - cards_played_turn))
            upg = int(cards[c, S.CardCol.UPGRADE_LEVEL])
            pos = int(cards[c, S.CardCol.POS])
            meta = hand_meta[pos] if 0 <= pos < len(hand_meta) else {}
            lvs = A.card_lvl_info.get(cid)
            if lvs:
                tt, has_te, rep_base, is_atk = lvs[min(upg, len(lvs) - 1)]
            else:
                tt, has_te, rep_base, is_atk = "None", False, 2, False
            is_mad_sci = A.c_card_mad_science > 0 and cid == A.c_card_mad_science and bool(meta.get("tinker_type"))
            if is_mad_sci:
                tt_ms = int(meta["tinker_type"])
                if tt_ms == 1:
                    tt, is_atk = "AnyEnemy", True
                elif tt_ms in (2, 3):
                    tt, is_atk = "Self", False
            if not is_atk:
                non_atk_in_hand += 1
            if player_side and has_te:
                d_te = un.get(vid_dmg)
                if d_te is not None and d_te > 0:
                    end_dmg += d_te
                    hit_d_te = min(d_te, 1) if (intangible and A.c_card_wither > 0 and cid == A.c_card_wither) else d_te
                    sim_hits.append((hit_d_te, False, False, -1, before_doom_hand))
                l_te = un.get(vid_hpl)
                if l_te is not None and l_te > 0:
                    end_loss += l_te
                    sim_hits.append((l_te, False, True, -1, before_doom_hand))
                if A.c_card_regret > 0 and cid == A.c_card_regret:
                    reg_l = len(hand)
                    end_loss += reg_l
                    sim_hits.append((reg_l, False, True, -1, before_doom_hand))

            aff_id = int(cards[c, S.CardCol.AFFLICTION_ID])
            is_bound_card = A.c_aff_bound > 0 and aff_id == A.c_aff_bound
            if is_bound_card:
                bound_in_hand_cnt += 1
            if not (int(cards[c, S.CardCol.HAND_FLAGS]) & S.HandFlag.CAN_PLAY):
                continue
            if is_bound_card:
                bound_playable_cnt += 1

            cf = int(cards[c, S.CardCol.COST_FLAGS])
            is_x = bool(cf & S.CostFlag.COSTS_X)
            is_sx = bool(cf & S.CostFlag.STAR_X)
            td = hand_target_damage[pos] if 0 <= pos < len(hand_target_damage) else {}
            uses_arrow = bool(meta.get("is_shoot"))

            is_skill = A.card_is_skill.get(cid, False)
            is_power = A.card_is_power.get(cid, False)
            if is_mad_sci:
                tt_ms = int(meta["tinker_type"])
                is_skill = (tt_ms == 2)
                is_power = (tt_ms == 3)
            ctags = A.card_tags.get(cid, ())
            is_wah_cho = ("Wah" in ctags) or ("Cho" in ctags)
            is_osty_atk = bool(meta.get("is_osty_attack"))
            is_osty_sac = (not osty_missing) and ((A.c_card_sacrifice > 0 and cid == A.c_card_sacrifice) or (A.c_card_bone_shards > 0 and cid == A.c_card_bone_shards))
            osty_blocked = osty_missing and (is_osty_atk or (A.c_card_sacrifice > 0 and cid == A.c_card_sacrifice))
            cur_cost = 0 if is_x else max(0, int(cards[c, S.CardCol.ENERGY_COST]))
            cur_star = 0 if is_sx else max(0, int(cards[c, S.CardCol.STAR_COST]))
            kwb = int(cards[c, S.CardCol.KEYWORD_BITS])
            is_ethereal = bool(kwb & A.c_kw_ethereal_bit)
            is_exhaust_kw = bool(kwb & A.c_kw_exhaust_bit)

            # FreeMask matching ObsEncoder.Calc.cs:1968-2019
            fm = 0
            cand_cost = cur_cost
            cand_star = cur_star
            has_waiv = (
                limits["free_both"] > 0 or limits["free_eng"] > 0
                or limits["free_atk"] > 0 or limits["free_skl"] > 0
                or limits["free_pwr"] > 0 or limits["free_eth"] > 0
            )
            if has_waiv and not is_x and not is_sx:
                l_base_c = max(0, int(meta.get("local_cost", meta.get("base_cost", cur_cost))))
                if corruption and is_skill:
                    l_base_c = 0
                b_star_m = max(0, int(meta.get("base_star_cost", -1)))
                l_star = cur_star if meta.get("temp_star_cost_set") else (b_star_m if b_star_m > 0 else cur_star)
                if l_base_c > cur_cost or l_star > cur_star:
                    if limits["free_both"] > 0:
                        fm |= 1
                    if l_base_c > cur_cost:
                        if limits["free_eng"] > 0:
                            fm |= 32
                        if limits["free_atk"] > 0 and is_atk:
                            fm |= 2
                        if limits["free_skl"] > 0 and is_skill:
                            fm |= 4
                        if limits["free_pwr"] > 0 and is_power:
                            fm |= 8
                        if limits["free_eth"] > 0 and is_ethereal:
                            fm |= 16
                if fm != 0:
                    cand_cost = max(cur_cost, l_base_c)
                    cand_star = max(cur_star, l_star)

            is_particle_wall = (
                A.c_card_particle_wall > 0 and cid == A.c_card_particle_wall
                and not corruption and not is_exhaust_kw and not is_x and not is_sx
                and (cand_cost > 0 or cand_star > 0)
            )
            replay_mult = 1 + max(0, int(cards[c, S.CardCol.REPLAY_COUNT]))
            is_tainted = A.c_aff_tainted > 0 and aff_id == A.c_aff_tainted
            is_second_wind = A.c_card_second_wind > 0 and cid == A.c_card_second_wind
            is_fiend_fire = A.c_card_fiend_fire > 0 and cid == A.c_card_fiend_fire
            is_flak_cannon = A.c_card_flak_cannon > 0 and cid == A.c_card_flak_cannon
            is_storm_of_steel = A.c_card_storm_of_steel > 0 and cid == A.c_card_storm_of_steel
            is_the_moon = A.c_card_the_moon > 0 and cid == A.c_card_the_moon
            is_knife_trap = A.c_card_knife_trap > 0 and cid == A.c_card_knife_trap
            is_blood_wall = A.c_card_blood_wall > 0 and cid == A.c_card_blood_wall
            lvl_vars_all = A.card_lvl_vars.get(cid)
            lvl_vars = lvl_vars_all[min(upg, len(lvl_vars_all) - 1)] if lvl_vars_all else {}
            self_hp_loss_raw = 0
            if (is_blood_wall or cid == A.c_card_hemokinesis or cid == A.c_card_breakthrough) and vid_hpl > 0:
                self_hp_loss_raw = un.get(vid_hpl, int((lvl_vars.get("HpLoss") or {}).get("base", 0)))
                self_hp_loss_raw = max(0, self_hp_loss_raw)

            # Block value breakdown (including SecondWind, EscapePlan, Adroit/OnceBlk/Stretch)
            sw_per = sw_s0_per = sw_2x_per = 0
            stretch_bonus = once_s0 = once_2x = blk_single = blk_val = 0
            ep_replay_blocked = False
            gains_blk_lvs = A.card_gains_block.get(cid)
            card_gains_blk = gains_blk_lvs[min(upg, len(gains_blk_lvs) - 1)] if gains_blk_lvs else True
            if A.c_card_sovereign_blade > 0 and cid == A.c_card_sovereign_blade:
                card_gains_blk = (A.c_pw_parry > 0 and A.c_pw_parry in p_pw)
            elif is_mad_sci:
                card_gains_blk = (int(meta["tinker_type"]) == 2)
            if not is_x and not is_sx and tt not in ("AnyAlly", "AllAllies", "AnyPlayer"):
                block_gains = 1
                if self.cmd.flags & S.ResetFlag.CALC_FOOL_DOUBLE_BLOCK:
                    if cid == A.c_card_cho_limbs:
                        block_gains = 2
                    elif cid == A.c_card_cho_firm and has_any_arrows:
                        block_gains = 2
                if cid == A.c_card_deaths_door and doom_applied_turn:
                    block_gains = 1 + max(0, un.get(vid_rep, rep_base))
                if cid == A.c_card_evil_eye and cards_exhausted_turn > 0:
                    block_gains = 2
                own_blk_allowed = card_gains_blk and (not osty_blocked)
                if A.c_card_escape_plan > 0 and cid == A.c_card_escape_plan:
                    ep_play0 = (not has_no_draw) and (
                        (draw_count >= 1 and (draw_top1_skill or draw_all_skill))
                        or (draw_count == 0 and discard_count >= 1 and discard_all_skill)
                    )
                    ep_rep_ok = (not has_no_draw) and (len(hand) < 10) and (
                        (draw_count >= 2 and (draw_top2_skill or draw_all_skill))
                        or (draw_count == 1 and discard_count >= 1 and discard_all_skill)
                        or (draw_count == 0 and discard_count >= 2 and discard_all_skill)
                    )
                    if not ep_play0:
                        own_blk_allowed = False
                    elif not ep_rep_ok:
                        ep_replay_blocked = True

                is_cblk_card = False
                raw_b = un.get(vid_cblk) if own_blk_allowed else None
                if raw_b is not None:
                    is_cblk_card = True
                elif own_blk_allowed:
                    raw_b = un.get(vid_blk)

                # Adroit enchantment block (ObsEncoder.Calc.cs:2154-2285)
                adroit_no = adroit_ws = adroit_s0 = adroit_2x = 0
                is_adroit_card = (
                    A.c_ench_adroit > 0
                    and int(cards[c, S.CardCol.ENCHANT_ID]) == A.c_ench_adroit
                    and not meta.get("enchant_disabled")
                )
                stretch_base_applies = use_stretch_bonus and cid != A.c_card_cho_ki
                has_adroit_block = False
                if is_adroit_card and not is_x and not is_sx:
                    raw_adroit_shown = meta.get("adroit_block")
                    if raw_adroit_shown is not None:
                        if int(raw_adroit_shown) > 0:
                            has_adroit_block = True
                            if once_blk_active:
                                a_no_key = "adroit_block_no_once_no_stretch" if stretch_base_applies else "adroit_block_no_once"
                                adroit_no = max(0, int(meta.get(a_no_key, meta.get("adroit_block_no_stretch", raw_adroit_shown))))
                                adroit_ws = max(0, int(meta.get("adroit_block_no_once", raw_adroit_shown))) if stretch_base_applies else adroit_no
                                adroit_s0 = max(0, int(meta.get("adroit_block_no_stretch", raw_adroit_shown))) if stretch_base_applies else max(0, int(raw_adroit_shown))
                                adroit_2x = max(0, int(meta.get("adroit_block_2x", adroit_s0))) if (extra_2x_slots > 0 and adroit_s0 > adroit_no) else adroit_no
                            elif stretch_base_applies:
                                adroit_ws = max(0, int(raw_adroit_shown))
                                adroit_no = max(0, int(meta.get("adroit_block_no_stretch", raw_adroit_shown)))
                                adroit_s0 = adroit_2x = adroit_no
                            else:
                                adroit_ws = adroit_no = adroit_s0 = adroit_2x = max(0, int(raw_adroit_shown))
                    else:
                        ea = int(cards[c, S.CardCol.ENCHANT_AMOUNT])
                        if ea > 0:
                            has_adroit_block = True
                            adroit_ws = adroit_no = adroit_s0 = adroit_2x = ea

                stretch_applies = stretch_base_applies and ((own_blk_allowed and card_gains_blk) or has_adroit_block)
                # Check card-level block and once/stretch variants
                card_blk_no = card_blk_ws = card_blk_s0 = card_blk_2x = 0
                if raw_b is not None and raw_b >= 0:
                    if once_blk_active:
                        no_key = "calc_block_no_once_no_stretch" if stretch_base_applies else "calc_block_no_once"
                        ns_key = "calc_block_no_stretch" if is_cblk_card else "block_no_stretch"
                        if not is_cblk_card:
                            no_key = "block_no_once_no_stretch" if stretch_base_applies else "block_no_once"
                        card_blk_no = max(0, int(meta.get(no_key, meta.get(ns_key, raw_b))))
                        card_blk_ws = max(0, int(meta.get("calc_block_no_once" if is_cblk_card else "block_no_once", raw_b))) if stretch_base_applies else card_blk_no
                        card_blk_s0 = max(0, int(meta.get(ns_key, raw_b))) if stretch_base_applies else max(0, raw_b)
                    elif stretch_base_applies:
                        ns_key = "calc_block_no_stretch" if is_cblk_card else "block_no_stretch"
                        card_blk_ws = max(0, raw_b)
                        card_blk_no = max(0, int(meta.get(ns_key, raw_b)))
                        card_blk_s0 = card_blk_no
                    else:
                        card_blk_ws = card_blk_no = card_blk_s0 = max(0, raw_b)
                    if extra_2x_slots > 0 and card_blk_s0 > card_blk_no:
                        b2x_key = "calc_block_2x" if is_cblk_card else "block_2x"
                        card_blk_2x = max(0, int(meta.get(b2x_key, card_blk_s0)))
                    else:
                        card_blk_2x = card_blk_no

                if is_second_wind:
                    sw_per = card_blk_no
                    sw_s0_per = max(0, card_blk_s0 - card_blk_no) if once_blk_active else 0
                    sw_2x_per = max(0, card_blk_2x - card_blk_no) if extra_2x_slots > 0 else 0
                    blk_single = adroit_no
                    blk_val = adroit_no * replay_mult
                    stretch_bonus = max(0, (card_blk_ws - card_blk_no) + (adroit_ws - adroit_no)) if stretch_applies else 0
                    once_s0 = max(0, adroit_s0 - adroit_no) if once_blk_active else 0
                    once_2x = max(0, adroit_2x - adroit_no) if extra_2x_slots > 0 else 0
                elif is_osty_sac or ep_replay_blocked:
                    play0_no = card_blk_no * block_gains + adroit_no
                    play0_ws = card_blk_ws * block_gains + adroit_ws
                    play0_s0 = card_blk_s0 * block_gains + adroit_s0
                    play0_2x = card_blk_2x * block_gains + adroit_2x
                    blk_single = adroit_no
                    blk_val = play0_no + adroit_no * max(0, replay_mult - 1)
                    stretch_bonus = max(0, play0_ws - play0_no) if stretch_applies else 0
                    once_s0 = max(0, play0_s0 - play0_no) if once_blk_active else 0
                    once_2x = max(0, play0_2x - play0_no) if extra_2x_slots > 0 else 0
                else:
                    blk_single = card_blk_no * block_gains + adroit_no
                    blk_ws_s = card_blk_ws * block_gains + adroit_ws
                    blk_s0_s = card_blk_s0 * block_gains + adroit_s0
                    blk_2x_s = card_blk_2x * block_gains + adroit_2x
                    blk_val = blk_single * replay_mult
                    stretch_bonus = max(0, blk_ws_s - blk_single) if stretch_applies else 0
                    once_s0 = max(0, blk_s0_s - blk_single) if once_blk_active else 0
                    once_2x = max(0, blk_2x_s - blk_single) if extra_2x_slots > 0 else 0

            # Hit count & damage metadata
            hv = un.get(vid_chits)
            if hv is None:
                hv = un.get(vid_hits)
            if hv is None and A.c_card_twin_shot > 0 and cid == A.c_card_twin_shot:
                hv = 2 + thumb_cnt
            elif hv is None and A.c_card_wah_blast > 0 and cid == A.c_card_wah_blast:
                hv = (2 + thumb_cnt) if (int(seats[s, S.SeatCol.MELODY_BITS]) & 6) else 1
            if A.c_card_spite > 0 and cid == A.c_card_spite and not lost_hp_this_turn:
                hv = 1 + thumb_cnt
            has_hits = hv is not None
            if hv is not None and hv < 0:
                hv = 0

            gen_shiv_raw = 0
            gen_shivs = 0
            extra_dup_shivs = 0
            shiv_kind = 0  # 0=none, 1=HandShiv, 2=GenBase, 3=GenUpg, 4=GenInky, 5=KnifeTrap
            hand_consumed = 1
            gen_shiv_disc_per_play = 0
            if is_knife_trap:
                shiv_kind = 5
            elif "Shiv" in ctags:
                shiv_kind = 1
            elif A.c_card_blade_dance > 0 and cid == A.c_card_blade_dance:
                raw_s = max(0, un.get(vid_cards, int((lvl_vars.get("Cards") or {}).get("base", 3))))
                shiv_kind, gen_shiv_raw = 2, raw_s
                gen_shivs = min(free_slots_base, raw_s * replay_mult)
                extra_dup_shivs = max(0, min(free_slots_base, raw_s * (replay_mult + 1)) - gen_shivs)
            elif A.c_card_cloak_and_dagger > 0 and cid == A.c_card_cloak_and_dagger:
                raw_s = max(0, un.get(vid_cards, int((lvl_vars.get("Cards") or {}).get("base", 1))))
                shiv_kind, gen_shiv_raw = 2, raw_s
                gen_shivs = min(free_slots_base, raw_s * replay_mult)
                extra_dup_shivs = max(0, min(free_slots_base, raw_s * (replay_mult + 1)) - gen_shivs)
            elif A.c_card_leading_strike > 0 and cid == A.c_card_leading_strike:
                raw_s = max(0, un.get(vid_shivs, int((lvl_vars.get("Shivs") or {}).get("base", 1))))
                shiv_kind, gen_shiv_raw = 2, raw_s
                gen_shivs = min(free_slots_base, raw_s * replay_mult)
                extra_dup_shivs = max(0, min(free_slots_base, raw_s * (replay_mult + 1)) - gen_shivs)
            elif A.c_card_up_my_sleeve > 0 and cid == A.c_card_up_my_sleeve:
                raw_s = max(0, un.get(vid_cards, int((lvl_vars.get("Cards") or {}).get("base", 2))))
                shiv_kind, gen_shiv_raw = 2, raw_s
                gen_shivs = min(free_slots_base, raw_s * replay_mult)
                extra_dup_shivs = max(0, min(free_slots_base, raw_s * (replay_mult + 1)) - gen_shivs)
            elif is_storm_of_steel:
                raw_s = max(0, len(hand) - 1)
                shiv_kind = 3 if upg > 0 else 2
                gen_shivs = min(10, raw_s)
            elif A.c_card_hidden_daggers > 0 and cid == A.c_card_hidden_daggers:
                disc_per = max(0, un.get(vid_cards, int((lvl_vars.get("Cards") or {}).get("base", 2))))
                disc = min(max(0, len(hand) - 1), disc_per * replay_mult)
                free_after_d = max(0, 10 - (len(hand) - 1 - disc))
                raw_s = max(0, un.get(vid_shivs, int((lvl_vars.get("Shivs") or {}).get("base", 2))))
                shiv_kind = 3 if upg > 0 else 2
                gen_shiv_raw = raw_s
                gen_shiv_disc_per_play = disc_per
                gen_shivs = min(free_after_d, raw_s * replay_mult)
                disc_plus = min(max(0, len(hand) - 1), disc_per * (replay_mult + 1))
                free_plus = max(0, 10 - (len(hand) - 1 - disc_plus))
                extra_dup_shivs = max(0, min(free_plus, raw_s * (replay_mult + 1)) - gen_shivs)
                hand_consumed = 1 + disc
            elif A.c_card_blade_of_ink > 0 and cid == A.c_card_blade_of_ink:
                raw_s = max(0, un.get(vid_cards, int((lvl_vars.get("Cards") or {}).get("base", 2))))
                shiv_kind, gen_shiv_raw = 4, raw_s
                gen_shivs = min(free_slots_base, raw_s * replay_mult)
                extra_dup_shivs = max(0, min(free_slots_base, raw_s * (replay_mult + 1)) - gen_shivs)
            elif A.c_card_fan_of_knives > 0 and cid == A.c_card_fan_of_knives:
                raw_s = max(0, un.get(vid_shivs, int((lvl_vars.get("Shivs") or {}).get("base", 2))))
                shiv_kind, gen_shiv_raw = 2, raw_s
                gen_shivs = min(free_slots_base, raw_s * replay_mult)
                extra_dup_shivs = max(0, min(free_slots_base, raw_s * (replay_mult + 1)) - gen_shivs)
            elif is_the_moon:
                shiv_kind = 3 if upg > 0 else 2
                gen_shivs = free_slots_base

            # CalcShivs card (e.g. Infinite Blades/etc.)
            calc_shivs_hits = None
            calc_shivs_dmg = None
            if (not is_knife_trap) and vid_cshivs > 0 and un.get(vid_cshivs, 0) > 0:
                calc_shivs_hits = un[vid_cshivs]
                calc_shivs_dmg = max((6 if upg > 0 else 4) + accuracy_amt + strength_amt, 0)

            pacts_end_blocked = (
                A.c_card_pacts_end > 0 and cid == A.c_card_pacts_end
                and exhaust_count_combat < int((lvl_vars.get("Cards") or {}).get("base", 0))
            )

            non_doom_strips = 0
            if tt in ("AnyEnemy", "AllEnemies"):
                for vk in ("WeakPower", "VulnerablePower", "PoisonPower", "FrailPower"):
                    if (lvl_vars.get(vk) or {}).get("base", 0) > 0:
                        non_doom_strips += 1
            doom_kind = 255
            doom_val = 0
            doom_aux = 0
            doom_thresh = 0
            if A.c_card_end_of_days > 0 and cid == A.c_card_end_of_days:
                doom_kind = 4
                doom_val = max(0, int((lvl_vars.get("Doom") or lvl_vars.get("DoomPower") or {}).get("base", 29)))
            elif A.c_card_deathbringer > 0 and cid == A.c_card_deathbringer:
                doom_kind = 2
                doom_val = max(0, int((lvl_vars.get("Doom") or lvl_vars.get("DoomPower") or {}).get("base", 21)))
                doom_aux = 1 if (lvl_vars.get("WeakPower") or {}).get("base", 0) > 0 else 0
            elif (A.c_card_negative_pulse > 0 and cid == A.c_card_negative_pulse) or (A.c_card_scourge > 0 and cid == A.c_card_scourge):
                doom_kind = 1
                doom_val = max(0, int((lvl_vars.get("Doom") or lvl_vars.get("DoomPower") or {}).get("base", 0)))
            elif A.c_card_no_escape > 0 and cid == A.c_card_no_escape:
                doom_kind = 3
                doom_val = max(0, un.get(vid_cbase, int((lvl_vars.get("CalculationBase") or {}).get("base", 10))))
                doom_aux = max(0, un.get(vid_cextra, int((lvl_vars.get("CalculationExtra") or {}).get("base", 5))))
                doom_thresh = max(1, int((lvl_vars.get("DoomThreshold") or {}).get("base", 10)))
            elif A.c_card_blight_strike > 0 and cid == A.c_card_blight_strike:
                doom_kind = 5
            elif A.c_card_oblivion > 0 and cid == A.c_card_oblivion:
                doom_kind = 6
                doom_val = max(0, int((lvl_vars.get("Doom") or lvl_vars.get("DoomPower") or {}).get("base", 0)))

            no_replay_extra = is_flak_cannon or is_fiend_fire or is_osty_sac
            eff_replay = 1 if no_replay_extra else replay_mult
            own_dmg_blocked = osty_blocked or pacts_end_blocked
            dmg_untargeted = 0
            if not own_dmg_blocked:
                if vid_cdmg in un:
                    dmg_untargeted = max(0, un[vid_cdmg])
                elif vid_dmg in un:
                    dmg_untargeted = max(0, un[vid_dmg])
                elif vid_odmg > 0 and vid_odmg in un:
                    dmg_untargeted = max(0, un[vid_odmg])
                elif calc_shivs_dmg is not None:
                    dmg_untargeted = max(0, calc_shivs_dmg)
            calc6_hits = max(1, (calc_shivs_hits if calc_shivs_hits is not None else (hv if has_hits else 1)))
            H.append({
                "row": c,
                "pos": pos,
                "cost": cand_cost,
                "star": cand_star,
                "free_mask": fm,
                "uses_arrow": uses_arrow,
                "is_x": is_x,
                "is_sx": is_sx,
                "is_skill": is_skill,
                "is_attack": is_atk,
                "is_power": is_power,
                "is_wah_cho": is_wah_cho,
                "is_tainted": is_tainted,
                "is_bound": is_bound_card,
                "is_osty_atk": is_osty_atk,
                "is_flak_cannon": is_flak_cannon,
                "is_osty_sac": is_osty_sac,
                "osty_blocked": osty_blocked or pacts_end_blocked,
                "is_second_wind": is_second_wind,
                "sw_per": sw_per,
                "sw_s0_per": sw_s0_per,
                "sw_2x_per": sw_2x_per,
                "leaves_non_atk": (not is_atk) and (not is_particle_wall),
                "is_particle_wall": is_particle_wall,
                "is_blood_wall": is_blood_wall,
                "self_hp_loss": self_hp_loss_raw,
                "single_play_blk": is_osty_sac or ep_replay_blocked,
                "blk_val": blk_val,
                "dup_bonus": blk_single,
                "stretch_bonus": stretch_bonus,
                "once_s0": once_s0,
                "once_2x": once_2x,
                "plays": eff_replay,
                "eff_replay": eff_replay,
                "replay_mult": eff_replay,
                "no_replay_extra": no_replay_extra,
                "tt": tt,
                "un": un,
                "tg": tg,
                "cid": cid,
                "upg": upg,
                "meta": meta,
                "td": td,
                "hv": calc_shivs_hits if calc_shivs_hits is not None else hv,
                "has_hits": has_hits or (calc_shivs_hits is not None),
                "calc6_hits": calc6_hits,
                "dmg_untargeted": dmg_untargeted,
                "orb_tag": A.c_calc6_orb_tag.get(cid),
                "summon_tag": A.c_calc6_summon_tag.get(cid),
                "orb_rep_var": max(0, un.get(vid_rep, int((lvl_vars.get("Repeat") or {}).get("base", 0)))),
                "calc_shivs_dmg": calc_shivs_dmg,
                "is_fiend_fire": is_fiend_fire,
                "is_storm_of_steel": is_storm_of_steel,
                "is_the_moon": is_the_moon,
                "is_knife_trap": is_knife_trap,
                "is_dismantle": A.c_card_dismantle > 0 and cid == A.c_card_dismantle,
                "shiv_kind": shiv_kind,
                "gen_shiv_raw": gen_shiv_raw,
                "gen_shivs": gen_shivs,
                "extra_dup_shivs": extra_dup_shivs,
                "gen_shiv_disc_per_play": gen_shiv_disc_per_play,
                "hand_consumed": hand_consumed,
                "lvl_vars": lvl_vars,
                "doom_kind": doom_kind,
                "doom_val": doom_val,
                "doom_aux": doom_aux,
                "doom_thresh": doom_thresh,
                "non_doom_strips": non_doom_strips,
                "is_plus_one_x": bool(is_x and upg > 0 and cid in A.c_plus_one_x_cards),
                "is_drill": bool(A.c_card_heavenly_drill > 0 and cid == A.c_card_heavenly_drill),
            })

        # Add TurnEnd / Constrict / Insatiable / Disintegration hits (ObsEncoder.Calc.cs:2517-2537)
        if player_side:
            if constrict > 0:
                end_dmg += constrict
                sim_hits.append((constrict, False, False, -1, player_doom > 0 and constrict_order < player_doom_order))
            if insatiable_amt > 0:
                end_dmg += insatiable_amt
                sim_hits.append((1 if intangible else insatiable_amt, False, False, -1, False))
            if disintegration_amt > 0:
                end_dmg += disintegration_amt
                sim_hits.append((1 if intangible else disintegration_amt, False, False, -1, False))

        end_dmg = end_dmg if player_side else 0
        end_loss = end_loss if player_side else 0
        raw_end_blk = (
            plating
            + frost_block
            + (A.c_rel_ori_blk if (orichalcum and block_now == 0) else 0)
            + (A.c_rel_fake_ori_blk if (fake_orichalcum and block_now == 0) else 0)
            + (len(hand) * A.c_rel_cloak_blk if cloak_clasp else 0)
            + (A.c_rel_ripple_blk if (ripple_basin and attacks_played_turn == 0) else 0)
        ) if player_side else 0
        end_block = (_apply_shadowmeld(raw_end_blk) + cs_frost_eff) if player_side else 0

        # Precompute EOT orb + poison kills & surviving incoming intents (ObsEncoder.Calc.cs:2577-2868)
        guar_orb_end_dmg = (aoe_passive + (lightning_passive + cs_single_dmg if n_hittable == 1 else 0)) if player_side else 0
        guar_orb_hits = (len(eot_aoe_hit_list) + (len(eot_single_hit_list) if n_hittable == 1 else 0)) if player_side else 0

        def _calc_post_slip_poison(e_row, e_pw_m, rem_s, hs_r_m, e_has_intang):
            if skip_enemy_turn or not player_side or A.c_pw_poison <= 0:
                return 0
            e_p_stk = max(0, e_pw_m.get(A.c_pw_poison, 0))
            if e_p_stk <= 0:
                return 0
            p_acc = max(0, p_pw.get(A.c_pw_accelerant, 0)) if A.c_pw_accelerant > 0 else 0
            trigs = min(e_p_stk, max(1, 1 + p_acc))
            cs_r = max(0, rem_s)
            s_p = 0
            for ti in range(trigs):
                d_p = min(1, e_p_stk - ti) if e_has_intang else max(0, e_p_stk - ti)
                if d_p <= 0:
                    continue
                if cs_r > 0:
                    s_p += 1
                    cs_r -= 1
                else:
                    s_p += d_p
            return min(s_p, hs_r_m) if hs_r_m < (1 << 29) else s_p

        dies_before_enemy_acts_now = [False] * len(foes)
        dies_to_orb_at_end = [False] * len(foes)
        dies_to_doom_at_enemy_end = [False] * len(foes)
        foe_can_die = [False] * len(foes)
        foe_secondary = [False] * len(foes)
        for f, e in enumerate(foes):
            e_pw = pw_by_owner[e]
            e_hp = foe_hp_list[f]
            e_blk = foe_blk_list[f]
            hit_ok = hittable[e]
            slip_a = foe_slip_list[f]
            hs_r = foe_hs_list[f]
            has_intang = A.c_pw_intangible > 0 and A.c_pw_intangible in e_pw
            has_adap = has_adaptable_list[f]
            guarded = guarded_list[f]
            allow_adap_ko = bool(self.cmd.flags & S.ResetFlag.CALC6_TRUTH) and has_adap and not non_death_dmg_guarded_list[f]
            foe_not_eot_guarded = (not guarded) or (allow_adap_ko and slip_a == 0)
            orb_end_foe = guar_orb_end_dmg + (cs_dark_per_foe[f] if player_side else 0)
            orb_hits_foe = guar_orb_hits + (1 if (player_side and cs_dark_per_foe[f] > 0) else 0)
            orb_eff_e = (orb_hits_foe if has_intang else orb_end_foe) if (player_side and hit_ok) else 0
            poison_raw = 0 if skip_enemy_turn else max(0, int(cre[e, S.CreatureCol.POISON_NEXT_TURN]))
            eff_poison_eot = min(poison_raw, hs_r) if hs_r < (1 << 29) else poison_raw
            doom_a = foe_doom_list[f]

            if slip_a > 0:
                non_slip_free = (not non_slip_guarded_list[f]) or allow_adap_ko
                foe_eot_h = (list(eot_aoe_hit_list) + (list(eot_single_hit_list) if n_hittable == 1 else []) + ([cs_dark_per_foe[f]] if cs_dark_per_foe[f] > 0 else [])) if (player_side and hit_ok) else []
                _, eot_hp_d, slip_after_eot = _sim_slippery_fixed(foe_eot_h, e_blk, slip_a) if foe_eot_h else (0, 0, slip_a)
                post_sp = _calc_post_slip_poison(e, e_pw, slip_after_eot, hs_r, has_intang)
                pure_sp = _calc_post_slip_poison(e, e_pw, slip_a, hs_r, has_intang)
                orb_k = player_side and hit_ok and eot_hp_d > 0 and e_hp >= 0 and non_slip_free and eot_hp_d >= e_hp
                pure_p_k = player_side and not skip_enemy_turn and e_hp >= 0 and non_slip_free and pure_sp >= e_hp
                comb_k = player_side and not skip_enemy_turn and not orb_k and not pure_p_k and eot_hp_d > 0 and post_sp > 0 and hit_ok and e_hp >= 0 and non_slip_free and (e_hp - eot_hp_d) <= post_sp
            else:
                orb_k = player_side and hit_ok and e_hp >= 0 and orb_eff_e > 0 and foe_not_eot_guarded and orb_eff_e >= e_hp + e_blk
                pure_p_k = player_side and not skip_enemy_turn and e_hp >= 0 and foe_not_eot_guarded and eff_poison_eot >= e_hp
                comb_k = player_side and not skip_enemy_turn and not orb_k and not pure_p_k and orb_eff_e > 0 and eff_poison_eot > 0 and hit_ok and e_hp >= 0 and foe_not_eot_guarded and (e_hp - max(0, orb_eff_e - e_blk)) <= eff_poison_eot
            poison_k = pure_p_k or comb_k
            doom_k = player_side and not skip_enemy_turn and foe_explosive_list[f] > 0 and e_hp >= 0 and doom_a > 0 and not foe_heals_list[f] and not orb_k and not poison_k and (
                (not guarded and (e_hp - eff_poison_eot) <= doom_a) or (not death_guarded_list[f] and e_hp <= doom_a)
            )
            can_die = (e_hp >= 0 and (not guarded or allow_adap_ko)) or orb_k or poison_k or doom_k
            if can_die:
                foe_can_die[f] = True
                if orb_k:
                    dies_to_orb_at_end[f] = True
                if poison_k:
                    dies_before_enemy_acts_now[f] = True
                if doom_k:
                    dies_to_doom_at_enemy_end[f] = True
            foe_secondary[f] = A.c_pw_minion > 0 and A.c_pw_minion in e_pw

        # MinionPower combat-win check (ObsEncoder.Calc.cs:2672-2719)
        all_primary_die = False
        if player_side and not skip_enemy_turn and foes:
            n_prim = n_sec = 0
            all_p = True
            for f, e in enumerate(foes):
                if foe_secondary[f]:
                    n_sec += 1
                else:
                    n_prim += 1
                    e_pw = pw_by_owner[e]
                    stop_c = (A.c_pw_reattach > 0 and A.c_pw_reattach in e_pw) or (A.c_pw_infested > 0 and A.c_pw_infested in e_pw) or (A.c_pw_surprise > 0 and A.c_pw_surprise in e_pw)
                    if not ((dies_to_orb_at_end[f] or dies_before_enemy_acts_now[f]) and not death_guarded_list[f] and foe_steam_list[f] == 0 and not stop_c):
                        all_p = False
            if all_p and n_prim > 0 and n_sec > 0:
                dead_stop = any(
                    not em_d.get("alive") and any(pp[0] in ("REATTACH_POWER", "INFESTED_POWER", "SURPRISE_POWER") for pp in em_d.get("powers", ()))
                    for em_d in (combat.get("enemies") or ())
                )
                all_primary_die = not dead_stop

        # Sandpit check (ObsEncoder.Calc.cs:2725-2756)
        sandpit_lethal_foe = [False] * len(foes)
        sandpit_amt_foe = [0] * len(foes)
        sandpit_lethal_now = False
        if player_side and not skip_enemy_turn:
            for f, e in enumerate(foes):
                if dies_to_orb_at_end[f] or dies_before_enemy_acts_now[f] or (all_primary_die and foe_secondary[f]):
                    continue
                if A.c_pw_sandpit > 0:
                    for pr_row in pw:
                        if int(pr_row[S.PowerCol.OWNER_ROW]) == e and int(pr_row[S.PowerCol.POWER_ID]) == A.c_pw_sandpit:
                            sa = max(0, int(pr_row[S.PowerCol.AMOUNT]))
                            if sa > 0:
                                sandpit_amt_foe[f] = sa if sandpit_amt_foe[f] == 0 else min(sandpit_amt_foe[f], sa)
                            if sa <= 1:
                                sandpit_lethal_foe[f] = True
                                sandpit_lethal_now = True
                                break

        # Explosive bursts from EOT Orb / Poison kills
        inc_from = {e: 0 for e in foes}
        if player_side:
            for f, e in enumerate(foes):
                exp_a = foe_explosive_list[f]
                if exp_a <= 0:
                    continue
                exp_h = min(exp_a, 1) if intangible else exp_a
                if dies_to_orb_at_end[f]:
                    end_dmg += exp_a
                    orb_bd = player_doom > 0 and (consuming_shadow_amt == 0 or consuming_shadow_order < player_doom_order)
                    sim_hits.append((exp_h, False, False, -1, orb_bd))
                elif dies_before_enemy_acts_now[f]:
                    inc_from[e] += exp_a
                    sim_hits.append((exp_h, False, False, -1, False))

        # Surviving incoming attacks in T.INTENTS order (ObsEncoder.Calc.cs:2806-2862)
        foe_it_cnt = defaultdict(int)
        hits_meta = []
        death_blow_dmg_foe = [0] * len(foes)
        surviving_atk_hits = 0
        if not skip_enemy_turn:
            for r_it in it:
                e = int(r_it[S.IntentCol.OWNER_ROW])
                if e not in foe_idx_map:
                    foe_it_cnt[e] += 1
                    continue
                f = foe_idx_map[e]
                idx_it = foe_it_cnt[e]
                foe_it_cnt[e] = idx_it + 1
                if dies_before_enemy_acts_now[f] or dies_to_orb_at_end[f] or (all_primary_die and foe_secondary[f]):
                    continue
                it_t = int(r_it[S.IntentCol.INTENT_TYPE])
                if it_t in A.c_intent_unknown:
                    unknown = True
                d_val = int(r_it[dmg_col])
                if d_val >= 0:
                    h_cnt = int(r_it[S.IntentCol.HITS])
                    inc_from[e] += d_val * h_cnt
                    is_db = A.c_intent_death_blow > 0 and it_t == A.c_intent_death_blow
                    if is_db:
                        death_blow_dmg_foe[f] += d_val * h_cnt
                    e_intents = enemy_meta_by_row.get(e, {}).get("intents") or ()
                    imeta = e_intents[idx_it] if idx_it < len(e_intents) else None
                    for _ in range(h_cnt):
                        sim_hits.append((d_val, True, False, f, False))
                        hits_meta.append((d_val, True, False, f, imeta))
                        surviving_atk_hits += 1
                    if is_db and foe_explosive_list[f] > 0:
                        exp_h = min(foe_explosive_list[f], 1) if intangible else foe_explosive_list[f]
                        inc_from[e] += foe_explosive_list[f]
                        sim_hits.append((exp_h, False, False, f, False))
                        hits_meta.append((exp_h, False, False, f, None))

        if player_side and not skip_enemy_turn:
            for f, e in enumerate(foes):
                if foe_explosive_list[f] > 0 and dies_to_doom_at_enemy_end[f]:
                    exp_h = min(foe_explosive_list[f], 1) if intangible else foe_explosive_list[f]
                    inc_from[e] += foe_explosive_list[f]
                    sim_hits.append((exp_h, False, False, f, False))
                    hits_meta.append((exp_h, False, False, f, None))

        # Backfill non-attack early/EOT hits in hits_meta to align length with sim_hits if needed (only powered hits with imeta matter for Surrounded)
        if len(hits_meta) < len(sim_hits):
            hits_meta = [(h[0], h[1], h[2], h[3], None) for h in sim_hits[: len(sim_hits) - len(hits_meta)]] + hits_meta

        incoming = sum(inc_from.values())
        a_now = block_now + end_block
        loss_now = rhc.sim_loss(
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
            flame_barrier=flame_barrier if player_side else 0,
            foe_hp=foe_hp_list,
            foe_blk=foe_blk_list,
            foe_can_die=foe_can_die,
            foe_explosive=foe_explosive_list,
            player_doom=player_doom,
        )

        # Joint block & loss solver (ObsEncoder.Calc.cs:2870-3198)
        non_atk_other = max(0, non_atk_in_hand - 1)
        has_enrage_attacker = any(
            hpow and 0 <= sf < len(foes) and foe_enrage_list[sf] > 0
            for _d, hpow, _u, sf, _bd in sim_hits
        )
        tainted_active = player_side and bool(vital_spark_sources) and surviving_atk_hits > 0 and any(h["is_tainted"] for h in H)
        wither_active = player_side and bool(wither_left) and any(
            h["blk_val"] > 0 or h["stretch_bonus"] > 0 or h["once_s0"] > 0
            or (h["is_second_wind"] and h["sw_per"] > 0 and non_atk_other > 0)
            for h in H
        )
        enrage_active = player_side and has_enrage_attacker and any(h["is_skill"] for h in H)
        blood_wall_active = player_side and any(h["is_blood_wall"] and h["self_hp_loss"] > 0 for h in H)

        def _solve_block_budget_wrapper(b_e, b_st, b_lim, b_hand_cnt, b_non_atk_o, b_blk, b_anow, b_lnow, b_cands, init_p=0, init_tp=0, init_sp=0, force_j=False, b_wither=False):
            eff_taint = tainted_active or force_j and init_tp > 0
            eff_wither = wither_active or b_wither
            eff_enrage = enrage_active or (force_j and player_side and has_enrage_attacker and init_sp > 0)
            has_osac = osty_hp > 0 and any(h["is_osty_sac"] for h in b_cands)
            common_kw = dict(
                energy=b_e,
                stars=b_st,
                arrows=arrows,
                limits=b_lim,
                max_items=S.CALC_MAX_ITEMS,
                hand_count=b_hand_cnt,
                non_atk_other=b_non_atk_o,
                player_side=player_side,
                hp=hp,
                block_now=b_blk,
                end_dmg=end_dmg,
                end_loss=end_loss,
                loss_now=b_lnow,
                plating=plating,
                frost_block=frost_block,
                cs_frost_eff=cs_frost_eff,
                cloak_clasp=cloak_clasp,
                cloak_blk=A.c_rel_cloak_blk,
                ripple_basin=ripple_basin,
                ripple_blk=A.c_rel_ripple_blk,
                attacks_played_turn=attacks_played_turn,
                orichalcum=orichalcum,
                ori_blk=A.c_rel_ori_blk,
                fake_orichalcum=fake_orichalcum,
                fake_ori_blk=A.c_rel_fake_ori_blk,
                shadowmeld_amt=shadowmeld_amt,
                use_stretch_bonus=use_stretch_bonus,
                once_blk_active=once_blk_active,
                extra_2x_slots=extra_2x_slots,
                slot0_mult=slot0_mult,
                replay_budget=replay_budget,
                has_particle_wall=any(h["is_particle_wall"] for h in b_cands),
                wuppy_hp=wuppy_hp,
                osty_hp=osty_hp,
                intangible=intangible,
                tungsten_rod=tungsten_rod,
                beating_rem_cap=beating_rem_cap,
                buffers=buffers,
                thorns=thorns,
                reflect=reflect,
                flame_barrier=flame_barrier if player_side else 0,
                player_doom=player_doom,
                foe_hp=foe_hp_list,
                foe_blk=foe_blk_list,
                foe_can_die=foe_can_die,
                foe_explosive=foe_explosive_list,
                hits=sim_hits,
                intent_metas=[hm[4] for hm in hits_meta],
                foe_stats=foe_stats,
                paper_krane=paper_krane,
                target_vuln=player_vuln,
                cruelty_amt=cruelty_amt,
                vital_spark_sources=vital_spark_sources,
                artifact_amt=artifact_amt,
                wither_left=wither_left,
                wither_hit_dmg=wither_hit_dmg,
                enrage_active=eff_enrage,
                tainted_active=eff_taint,
                wither_active=eff_wither,
                blood_wall_active=blood_wall_active,
                init_plays=init_p,
                init_tainted_plays=init_tp,
                init_skill_plays=init_sp,
                a_now=b_anow,
                player_tainted_amt=player_tainted_amt,
                target_colossus=player_colossus,
            )
            if not has_osac:
                return rhc.solve_block_budget(b_cands, **common_kw)
            cands_no_sac = [h for h in b_cands if not h["is_osty_sac"]]
            br_a, lm_a, cap_a = rhc.solve_block_budget(cands_no_sac, **common_kw)
            # World B: sacrifice Osty (osty_hp=0) using best affordable sacrifice item
            use_joint_b = eff_taint or eff_wither or eff_enrage or blood_wall_active
            best_br_b, best_lm_b, cap_b, any_b = 0, (1 << 30), cap_a, False
            for h_sac in b_cands:
                if not h_sac["is_osty_sac"]:
                    continue
                if h_sac["is_skill"] and b_lim["max_skills"] <= 0:
                    continue
                if h_sac["is_bound"] and b_lim["max_bound"] <= 0:
                    continue
                if b_lim["max_cards"] <= 0:
                    continue
                afford_s, eff_es, eff_ss = rhc.apply_waivers_min_cost(
                    [(h_sac["cost"], h_sac["star"], h_sac["free_mask"])], b_e, b_st, b_lim
                )
                if not afford_s:
                    continue
                rem_lim = dict(b_lim)
                if rem_lim["max_cards"] < (1 << 29):
                    rem_lim["max_cards"] = max(0, rem_lim["max_cards"] - 1)
                if h_sac["is_skill"] and rem_lim["max_skills"] < (1 << 29):
                    rem_lim["max_skills"] = max(0, rem_lim["max_skills"] - 1)
                if h_sac["is_bound"] and rem_lim["max_bound"] < (1 << 29):
                    rem_lim["max_bound"] = max(0, rem_lim["max_bound"] - 1)
                rest_cands = cands_no_sac
                kw_b = dict(common_kw)
                kw_b["energy"] = b_e - eff_es
                kw_b["stars"] = b_st - eff_ss
                kw_b["limits"] = rem_lim
                kw_b["hand_count"] = max(0, b_hand_cnt - 1)
                kw_b["non_atk_other"] = max(0, b_non_atk_o - (0 if h_sac["is_attack"] else 1))
                kw_b["block_now"] = b_blk
                kw_b["osty_hp"] = 0
                kw_b["init_plays"] = init_p + h_sac["plays"]
                kw_b["init_tainted_plays"] = init_tp + (h_sac["plays"] if h_sac["is_tainted"] else 0)
                kw_b["init_skill_plays"] = init_sp + (h_sac["plays"] if h_sac["is_skill"] else 0)
                kw_b["init_blk"] = h_sac["blk_val"]
                kw_b["init_sb"] = h_sac["stretch_bonus"]
                kw_b["init_used_atk"] = bool(h_sac["is_attack"])
                kw_b["a_now"] = -1
                kw_b["init_once_item"] = h_sac
                br_s, lm_s, c_s = rhc.solve_block_budget(rest_cands, **kw_b)
                any_b = True
                if use_joint_b:
                    if lm_s < best_lm_b or (lm_s == best_lm_b and br_s > best_br_b):
                        best_lm_b = lm_s
                        best_br_b = br_s
                else:
                    best_br_b = max(best_br_b, br_s)
                    best_lm_b = min(best_lm_b, lm_s)
                cap_b = cap_b or c_s
            if not any_b:
                return br_a, lm_a, cap_a
            if use_joint_b:
                if best_lm_b < lm_a or (best_lm_b == lm_a and best_br_b > br_a):
                    return best_br_b, best_lm_b, cap_a or cap_b
                return br_a, lm_a, cap_a or cap_b
            return max(br_a, best_br_b), min(lm_a, best_lm_b), cap_a or cap_b

        block_reach, loss_min, block_capped = _solve_block_budget_wrapper(
            E, ST, limits, len(hand), non_atk_other, block_now, a_now, loss_now, H, b_wither=wither_active
        )

        # Shared damage & target helpers (needed by SolveCalc6Orbs + per-foe loop + CARD_X_CALC)
        def per_enemy(un_d, tg_d, e_row, td_d=None, e_slot=None):
            v = tg_d.get((vid_cdmg, e_row))
            if v is not None:
                return max(v, 0)
            v = tg_d.get((vid_dmg, e_row))
            if v is not None:
                return max(v, 0)
            v = tg_d.get((vid_odmg, e_row)) if vid_odmg > 0 else None
            if v is not None:
                return max(v, 0)
            v = un_d.get(vid_cdmg)
            if v is not None:
                return max(v, 0)
            v = un_d.get(vid_dmg)
            if v is not None:
                return max(v, 0)
            v = un_d.get(vid_odmg) if vid_odmg > 0 else None
            return max(v, 0) if v is not None else 0

        memento_mori_target_row = -1
        if n_hittable > 0:
            min_hp_mm = 1 << 30
            min_f_mm = -1
            all_hp_known = True
            for f_i, e_i in enumerate(foes):
                if not hittable[e_i]:
                    continue
                if foe_hp_list[f_i] < 0:
                    all_hp_known = False
                    break
                if foe_hp_list[f_i] < min_hp_mm:
                    min_hp_mm = foe_hp_list[f_i]
                    min_f_mm = f_i
            if all_hp_known and min_f_mm >= 0:
                memento_mori_target_row = foes[min_f_mm]

        # Calc6 Turn Solvers: Bound + Orbs + Summon BEFORE Surrounded (ObsEncoder.Calc.cs:3215-3310)
        orb_cap = int(seats[s, S.SeatCol.ORB_CAPACITY])
        orb_glass_bases = combat.get("orb_glass_bases") or ()
        voltaic_ch = int(combat.get("lightning_channeled_combat", 0))
        zero_base_slots = bool(combat.get("zero_base_slots", True))
        row_to_slot = {erow: slot for slot, erow in obs.foes.items()}
        enemy_meta_by_row = {
            obs.foes[em["slot"]]: em
            for em in (combat.get("enemies") or ())
            if em.get("slot") in obs.foes
        }

        base_loss_min_pre_calc6 = loss_min
        best_bound_blk = 0
        best_bound_dmg = 0
        orb_res = None
        sum_res = None
        calc6_orb_dmg = [0] * len(foes)
        calc6_orb_hp_dmg = [0] * len(foes)
        calc6_orb_comb_dmg = [0] * len(foes)
        calc6_orb_comb_hp_dmg = [0] * len(foes)

        foe_hittable_c6 = [hittable[e] for e in foes]
        foe_buf_c6 = [max(0, pw_by_owner[e].get(A.c_pw_buffer, 0)) if A.c_pw_buffer > 0 else 0 for e in foes]
        foe_intang_c6 = [A.c_pw_intangible > 0 and A.c_pw_intangible in pw_by_owner[e] for e in foes]
        foe_invuln_c6 = [
            foe_hp_list[f] < 0 or int(cre[e, S.CreatureCol.HP_DISPLAY]) == obs.id("enum:HpDisplay", "InfiniteWithoutNumbers")
            for f, e in enumerate(foes)
        ]
        foe_illu_c6 = [A.c_pw_illusion > 0 and A.c_pw_illusion in pw_by_owner[e] for e in foes]
        foe_should_die_c6 = [not foe_invuln_c6[f] for f in range(len(foes))]
        foe_unmod_guard_c6 = [
            any(pid > 0 and pid in pw_by_owner[e] for pid in (A.c_pw_hard_to_kill, A.c_pw_curl_up))
            for e in foes
        ]
        foe_skittish_active_c6 = [
            (A.c_pw_skittish > 0 and pw_by_owner[e].get(A.c_pw_skittish, 0) > 0)
            and not bool(enemy_meta_by_row.get(e, {}).get("skittish_triggered", False))
            for e in foes
        ]
        foe_can_true_kill_orb_c6 = [
            foe_should_die_c6[f]
            and not foe_unmod_guard_c6[f]
            and not foe_illu_c6[f]
            and foe_steam_list[f] == 0
            and not foe_skittish_active_c6[f]
            for f in range(len(foes))
        ]

        if self.cmd.flags & S.ResetFlag.CALC6_TRUTH:
            if bound_playable_cnt > 0:
                for h_b in H:
                    if not h_b["is_bound"]:
                        continue
                    if h_b["blk_val"] > best_bound_blk:
                        best_bound_blk = h_b["blk_val"]
                    b_d = h_b["dmg_untargeted"] * max(1, h_b["calc6_hits"]) * h_b["replay_mult"] if h_b["dmg_untargeted"] > 0 else 0
                    if b_d > best_bound_dmg:
                        best_bound_dmg = b_d

            foe_stops_end_c6 = [
                has_adaptable_list[f]
                or (foe_reattach_list[f] and reattach_alive >= 2)
                or foe_steam_list[f] > 0
                or foe_illu_c6[f]
                or any(pid > 0 and pw_by_owner[e].get(pid, 0) > 0 for pid in (A.c_pw_stock, A.c_pw_infested, A.c_pw_surprise))
                for f, e in enumerate(foes)
            ]
            has_dead_stop_c6 = any(
                (not em_d.get("alive"))
                and any(
                    (
                        normalized(pp[0]).removesuffix("POWER") in ("ADAPTABLE", "ILLUSION", "STEAMERUPTION", "STOCK", "INFESTED", "SURPRISE")
                        or (normalized(pp[0]).removesuffix("POWER") == "REATTACH" and reattach_alive >= 2)
                    )
                    and int(pp[3] if len(pp) > 3 else pp[1]) > 0
                    for pp in (em_d.get("powers") or ())
                )
                for em_d in (combat.get("enemies") or ())
            )
            foe_crab_str_c6 = [
                (pw_by_owner[e][A.c_pw_crab_rage] if pw_by_owner[e][A.c_pw_crab_rage] > 0 else 6)
                if (A.c_pw_crab_rage > 0 and A.c_pw_crab_rage in pw_by_owner[e])
                else 0
                for e in foes
            ]
            per_enemy_cand_dmg_c6 = []
            per_enemy_cand_aims_c6 = []
            for f_c6, e_c6 in enumerate(foes):
                em_c6 = enemy_meta_by_row.get(e_c6, {})
                e_c6_slot = row_to_slot.get(e_c6)
                row_dmgs = []
                row_aims = []
                for h_c6 in H:
                    if h_c6["osty_blocked"]:
                        row_aims.append(False)
                        row_dmgs.append(0)
                        continue
                    cid_h = h_c6["cid"]
                    tt_h = h_c6["tt"]
                    if A.c_card_memento_mori > 0 and cid_h == A.c_card_memento_mori:
                        aims_h = (e_c6 == memento_mori_target_row) if memento_mori_target_row >= 0 else (n_hittable == 1)
                    else:
                        aims_h = tt_h in ("AnyEnemy", "AllEnemies") or (tt_h == "RandomEnemy" and n_hittable == 1)
                    per_h = per_enemy(h_c6["un"], h_c6["tg"], e_c6, h_c6["td"], e_c6_slot)
                    if A.c_card_nail > 0 and cid_h == A.c_card_nail and int(em_c6.get("stuck_arrows", 0)) <= 0:
                        per_h = 0
                    if h_c6["calc_shivs_dmg"] is not None:
                        per_h = h_c6["calc_shivs_dmg"]
                    if per_h <= 0:
                        per_h = h_c6["dmg_untargeted"]
                    row_aims.append(aims_h)
                    row_dmgs.append(per_h)
                per_enemy_cand_dmg_c6.append(row_dmgs)
                per_enemy_cand_aims_c6.append(row_aims)

            orb_res = rhc.solve_calc6_orbs(
                H,
                player_side=player_side,
                orbs_detailed=orbs_det,
                orb_glass_bases=orb_glass_bases,
                orb_capacity=orb_cap,
                focus=focus_amt,
                infused_bonus=infused_bonus,
                thunder_amt=thunder_amt,
                gold_cables=gold_cables,
                cs_amt=consuming_shadow_amt,
                loop_amt=loop_amt,
                zero_base_slots=zero_base_slots,
                voltaic_ch=voltaic_ch,
                energy=E,
                stars=ST,
                arrows=arrows,
                limits=limits,
                replay_budget=replay_budget,
                hp=hp,
                block_now=block_now,
                base_block_reach=block_reach,
                base_loss_min=base_loss_min_pre_calc6,
                plating=plating,
                cloak_clasp=cloak_clasp,
                cloak_blk=A.c_rel_cloak_blk,
                ripple_basin=ripple_basin,
                ripple_blk=A.c_rel_ripple_blk,
                attacks_played_turn=attacks_played_turn,
                orichalcum=orichalcum,
                ori_blk=A.c_rel_ori_blk,
                fake_orichalcum=fake_orichalcum,
                fake_ori_blk=A.c_rel_fake_ori_blk,
                shadowmeld_amt=shadowmeld_amt,
                consuming_shadow_order=consuming_shadow_order,
                shadowmeld_order=shadowmeld_order,
                hand_count=len(hand),
                chem_x_bonus=chem_x_bonus,
                wuppy_hp=wuppy_hp,
                osty_hp=osty_hp,
                intangible=intangible,
                tungsten_rod=tungsten_rod,
                beating_rem_cap=beating_rem_cap,
                buffers=buffers,
                thorns=thorns,
                reflect=reflect,
                flame_barrier=flame_barrier if player_side else 0,
                player_doom=player_doom,
                wither_active=bool(self.cmd.flags & S.ResetFlag.CALC_WITHERING_PRESENCE) and player_side and bool(wither_left),
                wither_left=wither_left,
                next_wither_dmg=next_wither_dmg if ((self.cmd.flags & S.ResetFlag.CALC_WITHERING_PRESENCE) and player_side) else 3,
                tainted_active=bool(self.cmd.flags & S.ResetFlag.CALC_TAINTED) and player_side and bool(vital_spark_sources) and surviving_atk_hits > 0,
                vital_spark_sources=vital_spark_sources,
                artifact_amt=artifact_amt,
                enrage_active=player_side and has_enrage_attacker,
                foe_enrage=foe_enrage_list,
                foe_hp=foe_hp_list,
                foe_blk=foe_blk_list,
                foe_hittable=foe_hittable_c6,
                foe_slip=foe_slip_list,
                foe_buf=foe_buf_c6,
                foe_intang=foe_intang_c6,
                foe_hs=foe_hs_list,
                foe_can_die=foe_can_die,
                foe_explosive=foe_explosive_list,
                foe_should_die=foe_should_die_c6,
                foe_unmodeled_guard=foe_unmod_guard_c6,
                foe_has_illusion=foe_illu_c6,
                foe_stops_end=foe_stops_end_c6,
                foe_is_secondary=foe_secondary,
                foe_crab_str=foe_crab_str_c6,
                has_dead_stop_combat=has_dead_stop_c6,
                sim_hits=sim_hits,
                intent_metas=[hm[4] for hm in hits_meta],
                foe_stats=foe_stats,
                paper_krane=paper_krane,
                target_vuln=player_vuln,
                cruelty_amt=cruelty_amt,
                player_tainted_amt=player_tainted_amt,
                per_enemy_cand_dmg=per_enemy_cand_dmg_c6,
                per_enemy_cand_aims=per_enemy_cand_aims_c6,
                target_colossus=player_colossus,
            )
            if orb_res["orb_total_blk_reach"] > block_reach:
                block_reach = orb_res["orb_total_blk_reach"]
            if orb_res["orb_hp_loss_min"] < loss_min:
                loss_min = orb_res["orb_hp_loss_min"]
            calc6_orb_dmg = orb_res["best_orb_dmg"]
            calc6_orb_hp_dmg = orb_res["best_orb_hp_dmg"]
            calc6_orb_comb_dmg = orb_res["best_orb_comb_dmg"]
            calc6_orb_comb_hp_dmg = orb_res["best_orb_comb_hp_dmg"]
            for cr_ex, fl_ex in orb_res["card_extra_flags"].items():
                cards[cr_ex, S.CardCol.HAND_FLAGS] = int(cards[cr_ex, S.CardCol.HAND_FLAGS]) | int(fl_ex)

            pet_max_hp = int((combat.get("pet") or {}).get("max_hp", 0))
            sum_res = rhc.solve_calc6_summon(
                H,
                player_side=player_side,
                osty_alive=(osty_hp > 0) or bool((combat.get("pet") or {}).get("hp", 0) > 0),
                osty_hp=osty_hp,
                osty_max_hp=pet_max_hp,
                energy=E,
                stars=ST,
                arrows=arrows,
                limits=limits,
                hp=hp,
                block_now=block_now,
                base_loss_min=base_loss_min_pre_calc6,
                plating=plating,
                frost_block=frost_block,
                cloak_clasp=cloak_clasp,
                cloak_blk=A.c_rel_cloak_blk,
                ripple_basin=ripple_basin,
                ripple_blk=A.c_rel_ripple_blk,
                attacks_played_turn=attacks_played_turn,
                orichalcum=orichalcum,
                ori_blk=A.c_rel_ori_blk,
                fake_orichalcum=fake_orichalcum,
                fake_ori_blk=A.c_rel_fake_ori_blk,
                shadowmeld_amt=shadowmeld_amt,
                cs_frost_eff=cs_frost_eff,
                hand_count=len(hand),
                chem_x_bonus=chem_x_bonus,
                wuppy_hp=wuppy_hp,
                intangible=intangible,
                tungsten_rod=tungsten_rod,
                beating_rem_cap=beating_rem_cap,
                buffers=buffers,
                thorns=thorns,
                reflect=reflect,
                flame_barrier=flame_barrier if player_side else 0,
                player_doom=player_doom,
                wither_active=bool(self.cmd.flags & S.ResetFlag.CALC_WITHERING_PRESENCE) and player_side and bool(wither_left),
                wither_left=wither_left,
                next_wither_dmg=next_wither_dmg if ((self.cmd.flags & S.ResetFlag.CALC_WITHERING_PRESENCE) and player_side) else 3,
                tainted_active=bool(self.cmd.flags & S.ResetFlag.CALC_TAINTED) and player_side and bool(vital_spark_sources) and surviving_atk_hits > 0,
                vital_spark_sources=vital_spark_sources,
                artifact_amt=artifact_amt,
                enrage_active=player_side and has_enrage_attacker,
                foe_enrage=foe_enrage_list,
                foe_hp=foe_hp_list,
                foe_blk=foe_blk_list,
                foe_can_die=foe_can_die,
                foe_explosive=foe_explosive_list,
                sim_hits=sim_hits,
                intent_metas=[hm[4] for hm in hits_meta],
                foe_stats=foe_stats,
                paper_krane=paper_krane,
                target_vuln=player_vuln,
                cruelty_amt=cruelty_amt,
                player_tainted_amt=player_tainted_amt,
                target_colossus=player_colossus,
            )
            if sum_res["summon_hp_loss_min"] < loss_min:
                loss_min = sum_res["summon_hp_loss_min"]

        # Surrounded & CrabRage (ObsEncoder.Calc6.cs:3091-3254)
        surr_facing_code = combat.get("surrounded_facing")
        surr = rhc.solve_calc6_surrounded(
            foes,
            pw_by_owner,
            inc_from,
            hits_meta,
            [tuple(fs) for fs in foe_stats],
            facing_code=surr_facing_code,
            back_left_id=A.c_pw_back_left,
            back_right_id=A.c_pw_back_right,
            crab_rage_id=A.c_pw_crab_rage,
            paper_krane=paper_krane,
            target_vuln=player_vuln,
            cruelty_amt=cruelty_amt,
            hittable=hittable,
            player_side=player_side,
            cand_items=[{"is_any_enemy": h["tt"] == "AnyEnemy", **h} for h in H],
            energy=E,
            stars=ST,
            arrows=arrows,
            limits=limits,
            hp=hp,
            a_now=a_now,
            a_best=max(a_now, block_now + end_block + block_reach),
            loss_now=loss_now,
            loss_min=loss_min,
            wuppy_hp=wuppy_hp,
            osty_hp=osty_hp,
            intangible=intangible,
            tungsten_rod=tungsten_rod,
            beating_rem_cap=beating_rem_cap,
            buffers=buffers,
            thorns=thorns,
            reflect=reflect,
            flame_barrier=flame_barrier if player_side else 0,
            player_doom=player_doom,
            foe_hp=foe_hp_list,
            foe_blk=foe_blk_list,
            foe_can_die=foe_can_die,
            foe_explosive=foe_explosive_list,
            sim_hits=sim_hits,
            player_tainted_amt=player_tainted_amt,
            target_colossus=player_colossus,
        )
        for f in range(len(foes)):
            foe_stats[f][2] = surr["foe_is_backstab"][f]

        # Sandpit lethal escape override on TURN (ObsEncoder.Calc.cs:3364-3467)
        sp_escape_loss = hp
        if sandpit_lethal_now:
            loss_now = hp
            sp_escape_loss = hp
            if limits["max_cards"] > 0 and A.c_card_frantic_escape > 0:
                for h_esc in H:
                    if h_esc["cid"] != A.c_card_frantic_escape:
                        continue
                    afford_fe, ee_fe, es_fe = rhc.apply_waivers_min_cost(
                        [(h_esc["cost"], h_esc["star"], h_esc["free_mask"])], E, ST, limits
                    )
                    if not afford_fe:
                        continue
                    fe_lim = dict(limits)
                    if fe_lim["max_cards"] < (1 << 29):
                        fe_lim["max_cards"] = max(0, fe_lim["max_cards"] - 1)
                    if h_esc["is_skill"] and fe_lim["max_skills"] < (1 << 29):
                        fe_lim["max_skills"] = max(0, fe_lim["max_skills"] - 1)
                    if h_esc["is_bound"] and fe_lim["max_bound"] < (1 << 29):
                        fe_lim["max_bound"] = max(0, fe_lim["max_bound"] - 1)
                    fe_blk = block_now + h_esc["blk_val"]
                    fe_hc = max(0, len(hand) - 1)
                    fe_raw_end = (
                        plating + frost_block
                        + (fe_hc * A.c_rel_cloak_blk if cloak_clasp else 0)
                        + (A.c_rel_ripple_blk if (ripple_basin and attacks_played_turn == 0) else 0)
                        + ((A.c_rel_ori_blk if orichalcum else 0) + (A.c_rel_fake_ori_blk if fake_orichalcum else 0) if fe_blk == 0 else 0)
                    )
                    fe_anow = fe_blk + ((_apply_shadowmeld(fe_raw_end) + cs_frost_eff) if player_side else 0)
                    fe_lnow = rhc.sim_loss(
                        sim_hits, fe_anow, hp, wuppy_hp=wuppy_hp, osty_hp=osty_hp, intangible=intangible,
                        tungsten_rod=tungsten_rod, beating_rem_cap=beating_rem_cap, buffers=buffers,
                        thorns=thorns, reflect=reflect, flame_barrier=flame_barrier if player_side else 0,
                        foe_hp=foe_hp_list, foe_blk=foe_blk_list, foe_can_die=foe_can_die,
                        foe_explosive=foe_explosive_list, player_doom=player_doom,
                    )
                    rest_fe = [h for h in H if h is not h_esc]
                    fe_w = bool(player_side and wither_left)
                    fe_t = bool(player_side and vital_spark_sources and surviving_atk_hits > 0 and h_esc["is_tainted"])
                    fe_e = bool(player_side and has_enrage_attacker and h_esc["is_skill"])
                    _, cand_loss, _ = _solve_block_budget_wrapper(
                        E - ee_fe, ST - es_fe, fe_lim, fe_hc, max(0, non_atk_other - 1), fe_blk, fe_anow, fe_lnow, rest_fe,
                        init_p=h_esc["plays"] if fe_w else 0,
                        init_tp=h_esc["plays"] if fe_t else 0,
                        init_sp=h_esc["plays"] if fe_e else 0,
                        force_j=fe_w or fe_t or fe_e,
                        b_wither=fe_w,
                    )
                    if cand_loss < sp_escape_loss:
                        sp_escape_loss = cand_loss
            if not foes:
                loss_min = sp_escape_loss

        # Damage helper shared between foe loop and CARD_X_CALC
        def per_enemy_no_once(un_d, tg_d, meta_h, td_h, e_row, e_slot, slip_a=0):
            if vid_cdmg in un_d or (vid_cdmg, e_row) in tg_d:
                if td_h and e_slot is not None:
                    cno_map = td_h.get("calc_no_once_raw") if slip_a > 0 else None
                    if cno_map is None:
                        cno_map = td_h.get("calc_no_once")
                    if cno_map is not None and e_slot in cno_map:
                        return max(0, int(cno_map[e_slot]))
                if "calc_no_once" in meta_h:
                    return max(0, int(meta_h["calc_no_once"]))
                return per_enemy(un_d, tg_d, e_row, td_h, e_slot)
            if vid_dmg in un_d or (vid_dmg, e_row) in tg_d or (vid_odmg > 0 and (vid_odmg in un_d or (vid_odmg, e_row) in tg_d)):
                if td_h and e_slot is not None:
                    dno_map = td_h.get("damage_no_once_raw") if slip_a > 0 else None
                    if dno_map is None:
                        dno_map = td_h.get("damage_no_once")
                    if dno_map is not None and e_slot in dno_map:
                        return max(0, int(dno_map[e_slot]))
            if "damage_no_once" in meta_h:
                return max(0, int(meta_h["damage_no_once"]))
            return per_enemy(un_d, tg_d, e_row, td_h, e_slot)

        def per_enemy_once_full(un_d, tg_d, td_h, e_row, e_slot, pe_fallback):
            if vid_cdmg in un_d or (vid_cdmg, e_row) in tg_d:
                c_map = td_h.get("calc") if td_h else None
                if c_map is not None and e_slot is not None and e_slot in c_map:
                    return max(0, int(c_map[e_slot]))
                return pe_fallback
            if vid_dmg in un_d or (vid_dmg, e_row) in tg_d or (vid_odmg > 0 and (vid_odmg in un_d or (vid_odmg, e_row) in tg_d)):
                d_map = td_h.get("damage") if td_h else None
                if d_map is not None and e_slot is not None and e_slot in d_map:
                    return max(0, int(d_map[e_slot]))
            return pe_fallback

        def _scale_player_add(raw_add, is_atk_c, foe_vuln, e_slow_amt, e_has_intang):
            if raw_add <= 0:
                return 0
            val_d = Decimal(raw_add)
            if is_atk_c and e_slow_amt > 0:
                val_d *= Decimal(10 + e_slow_amt) / Decimal(10)
            if is_atk_c and foe_vuln:
                if paper_phrog:
                    val_d *= Decimal("1.75")
                else:
                    val_d *= Decimal(150 + cruelty_amt) / Decimal(100)
            if is_atk_c and player_weak:
                val_d *= Decimal("0.75")
            out_i = max(0, int(val_d.to_integral_value(rounding=ROUND_DOWN)))
            return min(1, out_i) if e_has_intang else out_i

        best_judgement_thresh = 0
        if A.c_card_judgement > 0 and limits["max_cards"] > 0 and limits["max_skills"] > 0:
            for h in H:
                if h["cid"] != A.c_card_judgement:
                    continue
                if h["is_bound"] and limits["max_bound"] <= 0:
                    continue
                afford_j, _, _ = rhc.apply_waivers_min_cost([(h["cost"], h["star"], h["free_mask"])], E, ST, limits)
                if afford_j or ((h["is_x"] or h["is_sx"]) and True):
                    j_th = h["un"].get(vid_thresh, int((h["lvl_vars"].get("Threshold") or {}).get("base", 30))) if vid_thresh > 0 else int((h["lvl_vars"].get("Threshold") or {}).get("base", 30))
                    if j_th > best_judgement_thresh:
                        best_judgement_thresh = max(0, j_th)

        # Resolve ProtoShiv damage (base/upg/inky) per foe slot from afterstate.rs export
        proto_shiv_map = combat.get("proto_shiv_dmg") or {}
        exhaust_list = combat.get("exhaust_detailed") or ()
        exhaust_shivs = []
        if exhaust_list:
            for ex_d in exhaust_list:
                ex_name = ex_d.get("card")
                if not ex_name:
                    continue
                try:
                    ex_cid = A.id("card", ex_name)
                except Exception:
                    continue
                if "Shiv" in A.card_tags.get(ex_cid, ()):
                    exhaust_shivs.append((bool(ex_d.get("upgraded")), ex_d.get("enchant_id") == "INKY"))

        foe_rows = []
        foe_calc5_rows = []
        foe_calc6_rows = []
        obs._calc_foe_guarded = {}
        obs._pub_foe_phase_flags = {}

        foe_kill_before_map = {}
        pot_foes_info = []
        all_sandpit_killable_before_act = True
        for f, e in enumerate(foes):
            e_pw = pw_by_owner[e]
            e_slot = row_to_slot.get(e)
            em = enemy_meta_by_row.get(e, {})
            hit_ok = hittable[e]
            e_hp = foe_hp_list[f]
            e_blk = foe_blk_list[f]
            slip_a = foe_slip_list[f]
            hs_rem = foe_hs_list[f] if foe_hs_list[f] < (1 << 29) else -1
            has_adap = has_adaptable_list[f]
            has_intang = A.c_pw_intangible > 0 and A.c_pw_intangible in e_pw
            e_vuln = A.c_pw_vulnerable > 0 and A.c_pw_vulnerable in e_pw
            e_slow_amt = max(0, e_pw.get(A.c_pw_slow, 0)) if A.c_pw_slow > 0 else 0
            foe_steam = foe_steam_list[f]
            steam_g = bool(self.cmd.flags & S.ResetFlag.CALC_STEAM_ERUPTION) and foe_steam > 0
            guarded = guarded_list[f] or steam_g
            death_guarded = death_guarded_list[f]
            non_slip_guarded = non_slip_guarded_list[f] or steam_g
            poison_raw = 0 if skip_enemy_turn else max(0, int(cre[e, S.CreatureCol.POISON_NEXT_TURN]))
            doom_a = foe_doom_list[f]
            htk_amt = e_pw.get(A.c_pw_hard_to_kill, -1) if A.c_pw_hard_to_kill > 0 and A.c_pw_hard_to_kill in e_pw else -1
            art_amt = max(0, e_pw.get(A.c_pw_artifact, 0)) if A.c_pw_artifact > 0 else 0
            ob_amt = max(0, e_pw.get(A.c_pw_oblivion, 0)) if A.c_pw_oblivion > 0 else 0
            e_has_buffer = A.c_pw_buffer > 0 and A.c_pw_buffer in e_pw
            eot_hits_cnt = (len(eot_aoe_hit_list) + (len(eot_single_hit_list) if n_hittable == 1 else 0) + (1 if cs_dark_per_foe[f] > 0 else 0)) if (player_side and hit_ok) else 0
            orb_end_foe = guar_orb_end_dmg + (cs_dark_per_foe[f] if player_side else 0)
            orb_eff_e = (eot_hits_cnt if has_intang else orb_end_foe) if (player_side and hit_ok) else 0

            def _proto_shiv_pair(kind_key):
                d_k = proto_shiv_map.get(kind_key) or proto_shiv_map.get("base") or {}
                pair = d_k.get(e_slot) if e_slot is not None else None
                if pair is not None:
                    if slip_a > 0 and len(pair) >= 4:
                        return int(pair[2]), int(pair[3])
                    return int(pair[0]), int(pair[1])
                base_s = 6 if "upg" in kind_key else 4
                full_s = max(0, base_s + pb_live_amt + accuracy_amt + vigor_amt + strength_amt)
                no_s = max(0, base_s + pb_live_amt + accuracy_amt + strength_amt)
                if e_vuln:
                    full_s = int(Decimal(full_s) * Decimal("1.75" if paper_phrog else str((150 + cruelty_amt) / 100)))
                    no_s = int(Decimal(no_s) * Decimal("1.75" if paper_phrog else str((150 + cruelty_amt) / 100)))
                if has_intang:
                    full_s = min(1, full_s)
                    no_s = min(1, no_s)
                return full_s, no_s

            pb_shiv_scaled = _scale_player_add(pb_live_amt, True, e_vuln, e_slow_amt, has_intang) if pb_live_amt > 0 else 0
            vigor_scaled = _scale_player_add(vigor_amt, True, e_vuln, e_slow_amt, has_intang) if vigor_amt > 0 else 0
            aim_scaled = _scale_player_add(aim_amt, True, e_vuln, e_slow_amt, has_intang) if aim_amt > 0 else 0

            # Build per-foe damage items & KnifeTrap/ProtoShiv values
            foe_items = []
            max_single = 0
            kt_shiv_dmgs_for_max = []
            if hit_ok:
                for h in H:
                    if h["osty_blocked"]:
                        continue
                    cid_h = h["cid"]
                    tt_h = h["tt"]
                    un_h = h["un"]
                    tg_h = h["tg"]
                    if A.c_card_memento_mori > 0 and cid_h == A.c_card_memento_mori:
                        aims = (e == memento_mori_target_row) if memento_mori_target_row >= 0 else (n_hittable == 1)
                    else:
                        aims = tt_h in ("AnyEnemy", "AllEnemies") or (tt_h == "RandomEnemy" and n_hittable == 1)
                    if slip_a > 0 and h["td"]:
                        c_raw_m = h["td"].get("calc_raw")
                        d_raw_m = h["td"].get("damage_raw")
                        if c_raw_m is not None and e_slot is not None and e_slot in c_raw_m:
                            pe = max(0, int(c_raw_m[e_slot]))
                        elif d_raw_m is not None and e_slot is not None and e_slot in d_raw_m:
                            pe = max(0, int(d_raw_m[e_slot]))
                        else:
                            pe = per_enemy(un_h, tg_h, e, h["td"], e_slot)
                    else:
                        pe = per_enemy(un_h, tg_h, e, h["td"], e_slot)
                    if A.c_card_nail > 0 and cid_h == A.c_card_nail and int(em.get("stuck_arrows", 0)) <= 0:
                        pe = 0
                    if h["calc_shivs_dmg"] is not None:
                        pe = h["calc_shivs_dmg"]
                    pe_no = per_enemy_no_once(un_h, tg_h, h["meta"], h["td"], e, e_slot, slip_a=slip_a) if (once_dmg_info["active"] and pe > 0) else pe
                    has_dmg_or_var = (
                        (vid_cdmg in un_h or (vid_cdmg, e) in tg_h)
                        or (vid_dmg in un_h or (vid_dmg, e) in tg_h)
                        or (vid_odmg > 0 and (vid_odmg in un_h or (vid_odmg, e) in tg_h))
                        or (h["calc_shivs_dmg"] is not None)
                    )
                    if h["is_dismantle"] and not e_vuln:
                        card_hits = 1
                    else:
                        card_hits = h["hv"] if h["has_hits"] else 1
                    eff_rep = h["eff_replay"]
                    pe_base = pe_no
                    pb_b = 0
                    o_g = o_a = o_ga = o_s = o_gs = o_gig = o_vig = 0
                    ox_g = ox_a = ox_ga = ox_gig = ox_vig = 0
                    fam = 1 if h["uses_arrow"] else (2 if h["shiv_kind"] == 1 else (3 if h["is_osty_atk"] else 0))

                    if h["shiv_kind"] == 1 and aims and pe_no > 0:
                        s_pb_d = min(pe_no, pb_shiv_scaled) if pb_live_amt > 0 else 0
                        pe_base = max(0, pe_no - s_pb_d)
                        o_s = s_pb_d * card_hits
                        pb_b = s_pb_d * card_hits if not once_dmg_info["active"] else o_s

                    if once_dmg_info["active"] and aims and pe > 0:
                        pe_full = per_enemy_once_full(un_h, tg_h, h["td"], e, e_slot, pe) if slip_a <= 0 else pe
                        tot_d = max(0, pe_full - pe_no)
                        if fam == 1 and aim_amt > 0:
                            part_a = tot_d if not once_dmg_info["general_live"] else min(tot_d, aim_scaled)
                            pe_g_u = max(0, tot_d - part_a)
                            pe_a_u = part_a
                            pe_ga_u = tot_d
                        else:
                            pe_g_u = tot_d
                            pe_a_u = 0
                            pe_ga_u = tot_d
                        pe_vig_u = min(tot_d, vigor_scaled) if (vigor_amt > 0 and not h["is_osty_atk"] and once_dmg_info["general_live"]) else 0
                        pe_gig_u = pe_no if (gigant_rem >= 2 and h["is_attack"]) else 0
                        if h["is_fiend_fire"] or ((h["is_x"] or h["is_sx"]) and not h["has_hits"]):
                            ox_g, ox_a, ox_ga, ox_gig, ox_vig = pe_g_u, pe_a_u, pe_ga_u, pe_gig_u, pe_vig_u
                        else:
                            o_g = pe_g_u * card_hits
                            o_a = pe_a_u * card_hits
                            o_ga = pe_ga_u * card_hits
                            o_gs = o_g + o_s
                            o_gig = pe_gig_u * card_hits
                            o_vig = pe_vig_u * card_hits

                    direct_dup_b = (pe_base * card_hits) if (aims and not (h["no_replay_extra"] or h["is_x"] or h["is_sx"] or h["is_knife_trap"])) else 0
                    v_item = (pe_base * card_hits * eff_rep) if aims else 0
                    dup_b_item = direct_dup_b
                    fiend_hits_v = card_hits if (h["is_fiend_fire"] and aims) else 0
                    fiend_per_v = pe_base if (h["is_fiend_fire"] and aims) else 0

                    is_var_x = (h["is_x"] or h["is_sx"]) and not h["has_hits"]
                    x_per_v = pe_base * eff_rep if (is_var_x and aims) else 0
                    x_dup_per_v = pe_base if (is_var_x and aims and not h["no_replay_extra"]) else 0

                    def _calc_x_cnt(rem_res, plus1=h["is_plus_one_x"], is_x_f=h["is_x"], dr=h["is_drill"]):
                        xv = rem_res + (chem_x_bonus if is_x_f else 0) + (1 if (is_x_f and plus1) else 0)
                        if dr and xv >= 4:
                            xv *= 2
                        return max(0, xv)

                    # Generated shivs & KnifeTrap
                    gen_shivs_cur = 0
                    gen_shiv_dmg = 0
                    kt_shiv_dmgs = []
                    o_sh_g = o_sh_gs = o_sh_gig = o_sh_vig = 0
                    if h["shiv_kind"] in (2, 3, 4) and (h["gen_shivs"] > 0 or h["is_the_moon"]) and limits["max_cards"] > 1:
                        kk = "upg" if h["shiv_kind"] == 3 else ("inky" if h["shiv_kind"] == 4 else "base")
                        sf_d, sn_d = _proto_shiv_pair(kk)
                        s_pb_g = min(sn_d, pb_shiv_scaled) if pb_live_amt > 0 else 0
                        s_nb = max(0, sn_d - s_pb_g)
                        gen_shivs_cur = h["gen_shivs"]
                        gen_shiv_dmg = s_nb
                        v_item += gen_shivs_cur * s_nb
                        dup_b_item += h["extra_dup_shivs"] * s_nb
                        pb_b = max(pb_b, s_pb_g)
                        o_sh_g = max(0, sf_d - sn_d)
                        o_sh_gs = o_sh_g + s_pb_g
                        o_sh_gig = s_nb if gigant_rem >= 2 else 0
                        o_sh_vig = min(o_sh_g, vigor_scaled) if (vigor_amt > 0 and once_dmg_info["general_live"]) else 0
                    elif h["is_knife_trap"] and aims:
                        if limits["max_cards"] > 1 and exhaust_shivs:
                            kt_upg = h["upg"] > 0
                            kt_sum = kt_pb = kt_og = kt_ogs = kt_ogig = kt_ovig = 0
                            for ex_u, ex_inky in exhaust_shivs:
                                kk = "upg" if (kt_upg or ex_u) else ("inky" if ex_inky else "base")
                                sf_d, sn_d = _proto_shiv_pair(kk)
                                s_pb_e = min(sn_d, pb_shiv_scaled) if pb_live_amt > 0 else 0
                                s_nb_e = max(0, sn_d - s_pb_e)
                                kt_sum += s_nb_e
                                kt_shiv_dmgs.append(s_nb_e)
                                if s_pb_e > kt_pb:
                                    kt_pb = s_pb_e
                                eg = max(0, sf_d - sn_d)
                                if eg > kt_og:
                                    kt_og = eg
                                if eg + s_pb_e > kt_ogs:
                                    kt_ogs = eg + s_pb_e
                                if s_nb_e > kt_ogig and gigant_rem >= 2:
                                    kt_ogig = s_nb_e
                                ev = min(eg, vigor_scaled) if (vigor_amt > 0 and once_dmg_info["general_live"]) else 0
                                if ev > kt_ovig:
                                    kt_ovig = ev
                            kt_shiv_dmgs.sort(reverse=True)
                            v_item = kt_sum * eff_rep
                            dup_b_item = kt_sum
                            pb_b = kt_pb
                            o_sh_g, o_sh_gs, o_sh_gig, o_sh_vig = kt_og, kt_ogs, kt_ogig, kt_ovig
                            gen_shivs_cur = len(exhaust_shivs) * eff_rep
                            gen_shiv_dmg = kt_sum // max(1, len(exhaust_shivs)) if kt_sum > 0 else 0

                    # Max single card damage on foe (Calc6.cs:3259-3308)
                    afford_single = (
                        not (h["is_skill"] and limits["max_skills"] <= 0)
                        and not (h["is_bound"] and limits["max_bound"] <= 0)
                        and limits["max_cards"] > 0
                        and (not h["uses_arrow"] or arrows > 0)
                        and rhc.apply_waivers_min_cost([(h["cost"], h["star"], h["free_mask"])], E, ST, limits)[0]
                    )
                    if afford_single and aims:
                        if is_var_x:
                            ms_c = pe * _calc_x_cnt(E if h["is_x"] else ST) * eff_rep
                        else:
                            ms_hits = h["hv"] if h["has_hits"] else 1
                            ms_c = max(v_item + pb_b + o_g + o_a, pe * max(1, ms_hits) * eff_rep)
                        if ms_c > max_single:
                            max_single = ms_c

                    foe_items.append({
                        **h,
                        "aims": aims,
                        "has_dmg_or_var": has_dmg_or_var,
                        "has_explicit_hits": h["has_hits"],
                        "base_hits": card_hits,
                        "est_base_hits": (h["hv"] if h["has_hits"] else 1),
                        "val": v_item,
                        "dup_bonus": dup_b_item,
                        "direct_dup_bonus": direct_dup_b,
                        "pb_bonus": pb_b,
                        "kt_shiv_dmgs": kt_shiv_dmgs,
                        "fam": fam,
                        "once_g": o_g,
                        "once_a": o_a,
                        "once_ga": o_ga,
                        "once_s": o_s,
                        "once_gs": o_gs,
                        "once_gig": o_gig,
                        "once_vig": o_vig,
                        "once_x_per_g": ox_g,
                        "once_x_per_a": ox_a,
                        "once_x_per_ga": ox_ga,
                        "once_x_per_gig": ox_gig,
                        "once_x_per_vig": ox_vig,
                        "once_sh_g": o_sh_g,
                        "once_sh_gs": o_sh_gs,
                        "once_sh_gig": o_sh_gig,
                        "once_sh_vig": o_sh_vig,
                        "once_max": max(pb_b, o_g, o_a, o_ga, o_gs, ox_g * E, ox_a * (E if h["is_x"] else ST), ox_ga * (E if h["is_x"] else ST), o_sh_gs),
                        "fiend_hits": fiend_hits_v,
                        "fiend_per": fiend_per_v,
                        "gen_shivs": gen_shivs_cur,
                        "est_gen_shivs": (0 if h["is_knife_trap"] else h["gen_shivs"]),
                        "gen_shiv_dmg": gen_shiv_dmg,
                        "is_var_x": is_var_x,
                        "x_per": x_per_v,
                        "x_dup_per": x_dup_per_v,
                        "calc_x_cnt": _calc_x_cnt,
                        "pe_full": pe,
                        "pe_base": pe_base,
                        "atk_self_loss": (
                            max(0, (min(h["self_hp_loss"], 1) if intangible else h["self_hp_loss"]) - (1 if tungsten_rod else 0))
                            if (h["self_hp_loss"] > 0 and not h["is_blood_wall"]) else 0
                        ),
                    })

            reach = reach_no_cap = slip_hp_dmg = max_hits_est = 0
            slip_rem_after = slip_a
            post_slip_poison = poison_raw
            capped = False
            if hit_ok and (self.cmd.flags & S.ResetFlag.CALC5_TRUTH) and slip_a > 0:
                foe_eot_h = (list(eot_aoe_hit_list) + (list(eot_single_hit_list) if n_hittable == 1 else []) + ([cs_dark_per_foe[f]] if cs_dark_per_foe[f] > 0 else [])) if player_side else []
                reach, slip_hp_dmg, slip_rem_after, max_hits_est, post_slip_poison, capped = rhc.solve_foe_damage_slippery(
                    foe_items,
                    e_blk=e_blk,
                    slip_amt=slip_a,
                    eot_hits=foe_eot_h,
                    energy=E,
                    stars=ST,
                    arrows=arrows,
                    limits=limits,
                    max_items=S.CALC_MAX_ITEMS,
                    hand_count=len(hand),
                    chem_x_bonus=chem_x_bonus,
                    once_dmg_info=once_dmg_info,
                    sim_slippery_optimal_fn=_sim_slippery_optimal,
                    sim_slippery_fixed_fn=_sim_slippery_fixed,
                    calc_post_slip_poison_fn=lambda rem_s: _calc_post_slip_poison(e, e_pw, rem_s, hs_rem if hs_rem >= 0 else (1 << 30), has_intang),
                    replay_budget=replay_budget,
                    player_hp=hp,
                    buffers=buffers,
                    beating_rem_cap=beating_rem_cap,
                )
                reach_no_cap = reach
                if hs_rem >= 0:
                    reach = min(reach, e_blk + hs_rem)
                    slip_hp_dmg = min(slip_hp_dmg, hs_rem)
            elif hit_ok:
                reach_cards, capped = rhc.solve_foe_damage(
                    foe_items,
                    energy=E,
                    stars=ST,
                    arrows=arrows,
                    limits=limits,
                    max_items=S.CALC_MAX_ITEMS,
                    hand_count=len(hand),
                    chem_x_bonus=chem_x_bonus,
                    replay_budget=replay_budget,
                    once_dmg_info=once_dmg_info,
                    player_hp=hp,
                    buffers=buffers,
                    beating_rem_cap=beating_rem_cap,
                )
                reach = reach_cards + orb_eff_e
                if (self.cmd.flags & S.ResetFlag.CALC6_TRUTH) and calc6_orb_comb_dmg[f] > reach:
                    reach = calc6_orb_comb_dmg[f]
                reach_no_cap = reach
                if hs_rem >= 0:
                    reach = min(reach, e_blk + hs_rem)
                slip_hp_dmg = max(0, reach - e_blk)
                if (self.cmd.flags & S.ResetFlag.CALC5_TRUTH) and (self.cmd.flags & S.ResetFlag.CALC6_TRUTH) and calc6_orb_comb_hp_dmg[f] > slip_hp_dmg:
                    slip_hp_dmg = min(calc6_orb_comb_hp_dmg[f], hs_rem) if hs_rem >= 0 else calc6_orb_comb_hp_dmg[f]
                max_hits_est = rhc.estimate_max_hits_reachable(
                    foe_items,
                    energy=E,
                    stars=ST,
                    arrows=arrows,
                    limits=limits,
                    chem_x_bonus=chem_x_bonus,
                    eot_hits_cnt=eot_hits_cnt,
                )
                if slip_a > 0:
                    post_slip_poison = _calc_post_slip_poison(e, e_pw, slip_a, hs_rem if hs_rem >= 0 else (1 << 30), has_intang)

            to_kill = e_hp + e_blk if e_hp >= 0 else -1
            obs._calc_foe_guarded[e] = guarded or (bool(self.cmd.flags & S.ResetFlag.CALC4_TRUTH) and foe_steam > 0)

            invuln = foe_invuln_c6[f]
            has_reattach = foe_reattach_list[f]
            has_steam = foe_steam > 0 and not invuln
            has_illusion = foe_illu_c6[f]
            would_phase = has_adap or (has_reattach and reattach_alive >= 2) or has_steam or has_illusion
            unmodeled_guard = foe_unmod_guard_c6[f]

            skittish_amt = e_pw.get(A.c_pw_skittish, 0) if A.c_pw_skittish > 0 else 0
            skittish_active = foe_skittish_active_c6[f]

            # Calc6 eff_hp_dmg & eff_poison (ObsEncoder.Calc6.cs:3349-3410)
            orb_evoke_dmg_f = calc6_orb_dmg[f] if hit_ok else 0
            orb_evoke_hp_dmg_f = calc6_orb_hp_dmg[f] if hit_ok else 0
            eff_poison_c6 = 0 if skip_enemy_turn else (post_slip_poison if slip_a > 0 else poison_raw)
            if has_intang and eff_poison_c6 > 1:
                eff_poison_c6 = 1
            if foe_hs_amt_list[f] < (1 << 29) and eff_poison_c6 > foe_hs_amt_list[f]:
                eff_poison_c6 = max(0, foe_hs_amt_list[f])

            raw_hp_dmg_c6 = slip_hp_dmg if slip_a > 0 else max(0, reach - e_blk)
            if orb_evoke_hp_dmg_f > raw_hp_dmg_c6:
                raw_hp_dmg_c6 = orb_evoke_hp_dmg_f
            if has_intang:
                card_plus_eot_max = max(0, reach - e_blk)
                if orb_evoke_hp_dmg_f > card_plus_eot_max:
                    card_plus_eot_max = orb_evoke_hp_dmg_f
                raw_hp_dmg_c6 = max(raw_hp_dmg_c6, min(card_plus_eot_max, raw_hp_dmg_c6 + eot_hits_cnt))
            if hs_rem >= 0:
                raw_hp_dmg_c6 = min(raw_hp_dmg_c6, hs_rem)
            if skittish_active and hit_ok:
                eff_hp_dmg = max(max(0, max_single - e_blk), max(0, reach - (e_blk + skittish_amt)), orb_evoke_hp_dmg_f)
                if hs_rem >= 0:
                    eff_hp_dmg = min(eff_hp_dmg, hs_rem)
            else:
                eff_hp_dmg = raw_hp_dmg_c6

            # Standard KILL & PubFoePassiveFlags
            foe_poison_c5 = post_slip_poison if slip_a > 0 else poison_raw
            kill = False
            kill_before_act = False
            pflags = 0
            can_compute_normal_kill = e_hp >= 0 and ((not guarded) or (slip_a > 0 and not non_slip_guarded and not death_guarded))
            orb_k = dies_to_orb_at_end[f]
            if can_compute_normal_kill:
                hp_after_dmg = e_hp - (slip_hp_dmg if slip_a > 0 else max(0, reach - e_blk))
                judg_kills = bool(hit_ok and best_judgement_thresh > 0 and (e_hp <= best_judgement_thresh or hp_after_dmg <= best_judgement_thresh))
                if judg_kills or hp_after_dmg <= 0 or (player_side and orb_k) or (player_side and not skip_enemy_turn and foe_poison_c5 >= hp_after_dmg):
                    kill = True
                    kill_before_act = True
                elif player_side and not skip_enemy_turn and doom_a > 0 and not foe_heals_list[f] and (hp_after_dmg - foe_poison_c5) <= doom_a:
                    kill = True
                dies_before_now = dies_before_enemy_acts_now[f] or (player_side and orb_k)
                dies_after_now = bool(player_side and not skip_enemy_turn and not dies_before_now and doom_a > 0 and not foe_heals_list[f] and (e_hp - foe_poison_c5) <= doom_a)
                if dies_before_now:
                    pflags |= int(S.PubFoePassiveFlag.DIES_BEFORE_ENEMY_ACTS_NOW)
                if dies_after_now:
                    pflags |= int(S.PubFoePassiveFlag.DIES_AFTER_ENEMY_ACTS_NOW)
                if kill_before_act:
                    pflags |= int(S.PubFoePassiveFlag.KILL_BEFORE_ENEMY_ACTS_REACHABLE)
                if player_side and not skip_enemy_turn and not kill_before_act and doom_a > 0 and not foe_heals_list[f] and (hp_after_dmg - foe_poison_c5) <= doom_a:
                    pflags |= int(S.PubFoePassiveFlag.KILL_AFTER_ENEMY_ACTS_ONLY_REACHABLE)
            elif e_hp >= 0 and guarded and not death_guarded:
                pure_dk = bool(player_side and not skip_enemy_turn and doom_a > 0 and not foe_heals_list[f] and e_hp <= doom_a)
                direct_jk = bool(hit_ok and best_judgement_thresh > 0 and e_hp <= best_judgement_thresh)
                if pure_dk or direct_jk:
                    kill = True
                    kill_before_act = direct_jk
                    if direct_jk:
                        pflags |= int(S.PubFoePassiveFlag.KILL_BEFORE_ENEMY_ACTS_REACHABLE)
                    if pure_dk:
                        pflags |= int(S.PubFoePassiveFlag.DIES_AFTER_ENEMY_ACTS_NOW)
                        if not direct_jk:
                            pflags |= int(S.PubFoePassiveFlag.KILL_AFTER_ENEMY_ACTS_ONLY_REACHABLE)

            # Calc6 Doom & Metrics
            blight_mod_d = None
            for h in H:
                if h["doom_kind"] == 5:
                    td_h = h["td"]
                    td_map = (td_h.get("damage_raw") or td_h.get("damage")) if td_h else None
                    if td_map is not None and e_slot is not None and e_slot in td_map:
                        blight_mod_d = max(0, int(td_map[e_slot]))
                    else:
                        blight_mod_d = max(0, per_enemy(h["un"], h["tg"], e, h["td"], e_slot))
                    break
            raw_doom_a = 0 if A.c_pw_doom <= 0 else max(0, e_pw.get(A.c_pw_doom, 0))
            play_doom6, doom_gap6, doom_lethal6, doom_lethal_before6, art_blocks_doom6 = rhc.solve_calc6_doom_for_foe(
                H,
                e_hp,
                e_blk,
                raw_doom_a,
                foe_heals_list[f],
                hit_ok,
                player_side,
                E,
                ST,
                arrows,
                limits,
                art_amt,
                ob_amt,
                e_has_buffer,
                slip_a,
                hs_rem if hs_rem >= 0 else (1 << 30),
                not invuln,
                blight_mod_d,
            )

            hp_after_pp = e_hp - eff_hp_dmg - (eff_poison_c6 if player_side else 0)
            dmg_or_p_ko = (not unmodeled_guard) and hp_after_pp <= 0
            doom_ko = doom_lethal_before6 or (doom_lethal6 and not foe_heals_list[f])
            can_ko_phase = (not invuln) and hit_ok and (dmg_or_p_ko or doom_ko)
            if invuln:
                ko_gap = -1
            elif can_ko_phase:
                ko_gap = 0
            elif hs_rem == 0 and e_hp > eff_poison_c6:
                ko_gap = -1
            else:
                base_need = e_hp + e_blk + (skittish_amt if skittish_active else 0) - (eff_poison_c6 if player_side else 0)
                reach_tot = max(reach, orb_evoke_dmg_f)
                ko_gap = max(1, base_need - reach_tot)

            if (self.cmd.flags & S.ResetFlag.CALC6_TRUTH) and not invuln and not would_phase and not unmodeled_guard and can_ko_phase:
                kill = True
                unlock_before = dmg_or_p_ko or doom_lethal_before6
                if unlock_before:
                    kill_before_act = True
                    pflags |= int(S.PubFoePassiveFlag.KILL_BEFORE_ENEMY_ACTS_REACHABLE)
                    pflags &= ~int(S.PubFoePassiveFlag.KILL_AFTER_ENEMY_ACTS_ONLY_REACHABLE)
                elif not (pflags & int(S.PubFoePassiveFlag.KILL_BEFORE_ENEMY_ACTS_REACHABLE)):
                    pflags |= int(S.PubFoePassiveFlag.KILL_AFTER_ENEMY_ACTS_ONLY_REACHABLE)

            obs._pub_foe_phase_flags[e] = pflags
            foe_kill_before_map[e] = kill
            can_die_pot = (
                e_hp >= 0
                and not (A.c_pw_hard_to_kill > 0 and A.c_pw_hard_to_kill in e_pw)
                and not (A.c_pw_curl_up > 0 and A.c_pw_curl_up in e_pw)
                and not (A.c_pw_illusion > 0 and A.c_pw_illusion in e_pw)
                and not (A.c_pw_steam_eruption > 0 and A.c_pw_steam_eruption in e_pw)
                and not skittish_active
                and not (foe_reattach_list[f] and reattach_alive >= 2)
            )
            stops_end = (
                has_adap
                or (A.c_pw_illusion > 0 and A.c_pw_illusion in e_pw)
                or (foe_steam > 0)
                or (foe_reattach_list[f] and reattach_alive >= 2)
                or (A.c_pw_stock > 0 and e_pw.get(A.c_pw_stock, 0) > 0)
                or (A.c_pw_infested > 0 and A.c_pw_infested in e_pw)
                or (A.c_pw_surprise > 0 and A.c_pw_surprise in e_pw)
            )
            pot_foes_info.append({
                "row": e,
                "slot": e_slot,
                "hp": e_hp,
                "block": e_blk,
                "hittable": hit_ok,
                "art": art_amt,
                "slippery": slip_a,
                "hs_rem": hs_rem,
                "hp_dmg_reach": eff_hp_dmg if hit_ok else 0,
                "dmg_reach": reach if hit_ok else 0,
                "post_slip_poison": foe_poison_c5,
                "cur_poison": max(0, e_pw.get(A.c_pw_poison, 0)) if A.c_pw_poison > 0 else 0,
                "poison_triggers": (
                    min(cur_p_v, max(1, 1 + (max(0, p_pw.get(A.c_pw_accelerant, 0)) if A.c_pw_accelerant > 0 else 0)))
                    if (cur_p_v := max(0, e_pw.get(A.c_pw_poison, 0)) if A.c_pw_poison > 0 else 0) > 0
                    else 1
                ),
                "cur_doom": max(0, e_pw.get(A.c_pw_doom, 0)) if A.c_pw_doom > 0 else 0,
                "has_vuln": e_vuln,
                "has_weak": A.c_pw_weak > 0 and A.c_pw_weak in e_pw,
                "has_debilitate": A.c_pw_debilitate > 0 and A.c_pw_debilitate in e_pw,
                "has_shrink": A.c_pw_shrink > 0 and A.c_pw_shrink in e_pw,
                "kill_before_act": kill_before_act,
                "is_secondary": foe_secondary[f],
                "is_adaptable": has_adap,
                "stops_combat_end": stops_end,
                "dies_orb": dies_to_orb_at_end[f],
                "dies_poison": dies_before_enemy_acts_now[f],
                "incoming": inc_from[e],
                "can_die_pot": can_die_pot,
                "should_die": e_hp >= 0,
            })
            fl = (
                (int(S.FoeFlag.KILL) if kill else 0)
                | (int(S.FoeFlag.GUARDED) if guarded else 0)
                | (int(S.FoeFlag.HP_HIDDEN) if e_hp < 0 else 0)
                | (int(S.FoeFlag.CAPPED) if capped else 0)
                | (int(S.FoeFlag.UNHITTABLE) if not hit_ok else 0)
            )
            foe_rows.append([e, to_kill, reach, inc_from[e], fl])

            if self.cmd.flags & S.ResetFlag.CALC5_TRUTH:
                exp_dmg = foe_explosive_list[f]
                c_mb = (
                    A.c_pw_magic_bomb > 0
                    and any(
                        int(pr_row[S.PowerCol.POWER_ID]) == A.c_pw_magic_bomb
                        and int(pr_row[S.PowerCol.APPLIER_ROW]) == e
                        and int(pr_row[S.PowerCol.AMOUNT]) > 0
                        for pr_row in pw
                        if int(pr_row[S.PowerCol.OWNER_ROW]) == P
                    )
                )
                sandpit_amt = sandpit_amt_foe[f]
                exp_now = rhc.calc_single_unpowered_self_loss(exp_dmg, block_now, intangible, tungsten_rod, beating_rem_cap, buffers) if exp_dmg > 0 else 0
                exp_min = rhc.calc_single_unpowered_self_loss(exp_dmg, block_now + block_reach, intangible, tungsten_rod, beating_rem_cap, buffers) if exp_dmg > 0 else 0
                exp_end_kill = False
                if exp_dmg > 0 and (dies_to_orb_at_end[f] or dies_before_enemy_acts_now[f] or dies_to_doom_at_enemy_end[f]):
                    exp_end_l = rhc.calc_single_unpowered_self_loss(exp_dmg, block_now + end_block, intangible, tungsten_rod, beating_rem_cap, buffers)
                    exp_end_kill = exp_end_l >= hp
                db_dmg = death_blow_dmg_foe[f]
                cd_turns = 1 if (db_dmg > 0 or c_mb or (sandpit_amt == 1 and not skip_enemy_turn)) else (sandpit_amt if sandpit_amt > 1 else 0)
                can_strip_slip = slip_a > 0 and max_hits_est >= slip_a
                f5_fl = (
                    (int(S.FoeCalc5Flag.HAS_SLIPPERY) if slip_a > 0 else 0)
                    | (int(S.FoeCalc5Flag.CAN_STRIP_ALL_SLIPPERY) if can_strip_slip else 0)
                    | (int(S.FoeCalc5Flag.HAS_EXPLOSIVE) if exp_dmg > 0 else 0)
                    | (int(S.FoeCalc5Flag.DIRECT_KILL_DEALS_HP_LOSS) if (exp_dmg > 0 and exp_now > 0) else 0)
                    | (int(S.FoeCalc5Flag.DIRECT_KILL_LETHAL_NOW) if (exp_dmg > 0 and exp_now >= hp) else 0)
                    | (int(S.FoeCalc5Flag.DIRECT_KILL_LETHAL_EVEN_MAX_BLOCK) if (exp_dmg > 0 and exp_min >= hp) else 0)
                    | (int(S.FoeCalc5Flag.EXPLOSIVE_KILLS_PLAYER_ON_TURN_END) if exp_end_kill else 0)
                    | (int(S.FoeCalc5Flag.IS_DEATH_BLOW_INTENT) if db_dmg > 0 else 0)
                    | (int(S.FoeCalc5Flag.HAS_STEAM_ERUPTION) if foe_steam > 0 else 0)
                    | (int(S.FoeCalc5Flag.IS_SANDPIT_LETHAL_NEXT_TURN) if (sandpit_amt == 1 and not skip_enemy_turn) else 0)
                    | (int(S.FoeCalc5Flag.CANCELS_MAGIC_BOMB_ON_KILL) if c_mb else 0)
                )
                foe_calc5_rows.append([
                    e,
                    slip_a,
                    max(0, max_hits_est),
                    slip_hp_dmg if hit_ok else 0,
                    max(0, foe_poison_c5),
                    exp_dmg,
                    exp_now,
                    exp_min,
                    db_dmg,
                    cd_turns,
                    f5_fl,
                ])

            if self.cmd.flags & S.ResetFlag.CALC6_TRUTH:
                plow_amt = e_pw.get(A.c_pw_plow, 0) if A.c_pw_plow > 0 else 0
                shriek_amt = e_pw.get(A.c_pw_shriek, 0) if A.c_pw_shriek > 0 else 0
                has_plow = A.c_pw_plow > 0 and A.c_pw_plow in e_pw
                has_shriek = A.c_pw_shriek > 0 and A.c_pw_shriek in e_pw
                has_stun = (has_plow or has_shriek) and not invuln
                s_thresh = max(0, plow_amt) if has_plow else (max(0, shriek_amt) if has_shriek else 0)
                hp_to_stun = (e_hp - s_thresh if e_hp > s_thresh else 1) if has_stun else 0
                tot_for_stun = eff_hp_dmg + (eff_poison_c6 if player_side else 0)
                can_stun = has_stun and not unmodeled_guard and hit_ok and tot_for_stun >= hp_to_stun
                stun_def = 0 if (not has_stun or can_stun) else max(1, hp_to_stun - tot_for_stun)
                ko_dmg_col = max(0, eff_hp_dmg) if not invuln else 0
                has_pain = A.c_pw_painful_stabs > 0 and A.c_pw_painful_stabs in e_pw
                has_nem = A.c_pw_nemesis > 0 and A.c_pw_nemesis in e_pw
                nem_next = has_nem and not has_intang
                part_enr = surr["partner_enr"][f]
                part_str = surr["partner_str"][f]
                is_bs = surr["foe_is_backstab"][f]
                inc_flp = surr["foe_inc_flipped"][f]
                f6_fl = (
                    (int(S.FoeCalc6Flag.CAN_KNOCKOUT_PHASE) if can_ko_phase else 0)
                    | (int(S.FoeCalc6Flag.WOULD_REVIVE_OR_PHASE) if would_phase else 0)
                    | (int(S.FoeCalc6Flag.KNOCKOUT_CANCELS_ATTACK) if (not invuln and (has_adap or has_reattach or has_steam or not has_illusion)) else 0)
                    | (int(S.FoeCalc6Flag.IS_INVULNERABLE) if invuln else 0)
                    | (int(S.FoeCalc6Flag.HARDENED_SHELL_CAPPED) if hs_rem == 0 else 0)
                    | (int(S.FoeCalc6Flag.HAS_PAINFUL_STABS) if has_pain else 0)
                    | (int(S.FoeCalc6Flag.HAS_NEMESIS) if has_nem else 0)
                    | (int(S.FoeCalc6Flag.NEMESIS_NEXT_TURN_INTANGIBLE) if nem_next else 0)
                    | (int(S.FoeCalc6Flag.HAS_STUN_THRESHOLD) if has_stun else 0)
                    | (int(S.FoeCalc6Flag.CAN_TRIGGER_STUN_THIS_TURN) if can_stun else 0)
                    | (int(S.FoeCalc6Flag.STUN_REMOVES_STRENGTH) if (has_stun and has_plow) else 0)
                    | (int(S.FoeCalc6Flag.DOOM_LETHAL_WITH_HAND) if doom_lethal6 else 0)
                    | (int(S.FoeCalc6Flag.DOOM_LETHAL_BEFORE_ACT_WITH_HAND) if doom_lethal_before6 else 0)
                    | (int(S.FoeCalc6Flag.ARTIFACT_BLOCKS_DOOM) if art_blocks_doom6 else 0)
                    | (int(S.FoeCalc6Flag.IS_BACKSTABBING) if is_bs else 0)
                    | (int(S.FoeCalc6Flag.PARTNER_DEATH_ENRAGES) if part_enr else 0)
                )
                foe_calc6_rows.append([
                    e,
                    ko_dmg_col,
                    ko_gap,
                    s_thresh,
                    hp_to_stun,
                    stun_def,
                    play_doom6,
                    doom_gap6,
                    art_amt,
                    max(0, orb_evoke_dmg_f),
                    inc_from[e],
                    max(0, inc_flp),
                    part_str,
                    f6_fl,
                ])
            if sandpit_lethal_foe[f]:
                if not (kill_before_act and e_hp >= 0):
                    all_sandpit_killable_before_act = False

        if sandpit_lethal_now and not all_sandpit_killable_before_act:
            loss_min = sp_escape_loss

        # 1.5 TURN row
        reduced = (
            any(pid in p_pw for pid in A.c_reduced_powers)
            or any(rid in owned_relics for rid in A.c_reduced_relics)
            or has_pet
        )
        fl_t = (
            (int(S.TurnFlag.LETHAL_NOW) if loss_now >= hp else 0)
            | (int(S.TurnFlag.LETHAL_UNAVOIDABLE) if loss_min >= hp else 0)
            | (int(S.TurnFlag.UNKNOWN_INCOMING) if unknown else 0)
            | (int(S.TurnFlag.REDUCED) if reduced else 0)
            | (int(S.TurnFlag.CAPPED) if block_capped else 0)
        )
        turn_arr = np.array(
            [[P, hp, block_now, incoming, end_block, end_dmg, end_loss, loss_now, block_reach, loss_min, fl_t]],
            dtype=np.int64,
        )
        foe_arr = np.array(foe_rows, dtype=np.int64).reshape(-1, S.CALC_N_COLS[1])
        obs._calc_end_block = end_block
        obs._calc_hp_loss_min = loss_min
        obs._calc_hp_loss_now = loss_now
        obs._calc_foe_kills = foe_kill_before_map

        if self.cmd.flags & S.ResetFlag.CALC5_TRUTH:
            pot_rows_t = b.rows(T.POTIONS)
            owned_pot_count = sum(
                1 for idx_p in range(len(pot_rows_t))
                if int(pot_rows_t[idx_p, S.PotionCol.ZONE]) == int(S.ItemZone.OWNED)
                and int(pot_rows_t[idx_p, S.PotionCol.SEAT]) == s
            )
            rt_str_gain = 0
            bb_dex_gain = 0
            if A.c_rel_reptile_trinket > 0 and A.c_rel_reptile_trinket in owned_relics:
                rt_str_gain = max(0, int((A.relics.get(str(A.c_rel_reptile_trinket)) or {}).get("vars", {}).get("Strength", {}).get("base", 3)))
            if A.c_rel_belt_buckle > 0 and A.c_rel_belt_buckle in owned_relics and owned_pot_count == 1:
                bb_dex_gain = max(0, int((A.relics.get(str(A.c_rel_belt_buckle)) or {}).get("vars", {}).get("Dexterity", {}).get("base", 2)))
            has_sozu = A.c_rel_sozu > 0 and A.c_rel_sozu in owned_relics

            pot_rows_info = []
            for pr_idx in range(len(pot_rows_t)):
                if int(pot_rows_t[pr_idx, S.PotionCol.ZONE]) != int(S.ItemZone.OWNED):
                    continue
                if int(pot_rows_t[pr_idx, S.PotionCol.SEAT]) != s:
                    continue
                pid = int(pot_rows_t[pr_idx, S.PotionCol.POTION_ID])
                pfl = int(pot_rows_t[pr_idx, S.PotionCol.FLAGS])
                pname = A.vocab.categories["potion"].entries[pid] if pid < len(A.vocab.categories["potion"].entries) else ""
                pcat = A.potions.get(str(pid)) or {}
                pvars = pcat.get("vars", {})
                pusage = pcat.get("usage", "CombatOnly")
                is_auto = pname == "FAIRY_IN_A_BOTTLE" or pusage == "Automatic"
                is_queued = bool(pfl & int(S.PotionFlag.QUEUED))
                usable = (not is_auto) and (not is_queued) and (bool(pfl & int(S.PotionFlag.USABLE)) or (pusage in ("CombatOnly", "AnyTime") and player_side))
                pot_rows_info.append({
                    "pr": pr_idx,
                    "name": pname,
                    "vars": pvars,
                    "usable": usable,
                    "is_auto": is_auto,
                })

            pec = dict(combat.get("pot_eval_ctx") or {})
            pec["_chem_x"] = chem_x_bonus

            def _build_pot_card_extras(meta_list, pot_cards_list):
                out_ex = []
                thumb_cnt = sum(1 for r in owned_relics if r == A.c_rel_thumbscrew) if A.c_rel_thumbscrew > 0 else 0
                exhaust_len_p = int(combat.get("exhaust_count", 0))
                for pos_i, md in enumerate(meta_list):
                    pc_row = pot_cards_list[pos_i] if pos_i < len(pot_cards_list) else {}
                    cname_p = md.get("card") or pc_row.get("card")
                    cid_p = A.id("card", cname_p) if cname_p else 0
                    upg_p = int(md.get("upg", md.get("upgraded", pc_row.get("upgraded", 0))))
                    cat_lvls = A.cards.get(str(cid_p)) or []
                    c_info_p = cat_lvls[min(upg_p, len(cat_lvls) - 1)] if cat_lvls else {}
                    ctype_p = c_info_p.get("type", "")
                    tt_p = c_info_p.get("target_type", "None")
                    cost_s_p = c_info_p.get("cost")
                    can_cost_p = cost_s_p if isinstance(cost_s_p, int) else (-2 if cost_s_p == "X" else -1)
                    is_x_p = cost_s_p == "X"
                    is_sx_p = c_info_p.get("star_cost") == "X"
                    kw_m = int(md.get("kw_mask", 0))
                    tags_p = A.card_tags.get(cid_p, ())
                    lv_vars_all = A.card_lvl_vars.get(cid_p)
                    lv_vars_p = lv_vars_all[min(upg_p, len(lv_vars_all) - 1)] if lv_vars_all else {}
                    hits_p = 1
                    if cid_p == A.c_card_twin_shot:
                        hits_p = 2 + thumb_cnt
                    elif cid_p == A.c_card_wah_blast:
                        hits_p = (2 + thumb_cnt) if (int(seats[s, S.SeatCol.MELODY_BITS]) & 6) else 1
                    else:
                        hv_p = lv_vars_p.get("HitCount") or lv_vars_p.get("CalculatedHits")
                        if hv_p and isinstance(hv_p.get("base"), (int, float)):
                            hits_p = max(1, int(hv_p["base"]))
                        elif md.get("calc_value") is not None and cid_p in A.card_lvl_vars and ("CalculatedHits" in lv_vars_p):
                            hits_p = max(1, int(md["calc_value"]))
                    eff_tt_all = tt_p == "AllEnemies" or (A.c_card_shiv > 0 and cid_p == A.c_card_shiv and A.c_pw_fan_of_knives > 0 and A.c_pw_fan_of_knives in p_pw)
                    eff_tt_any = (tt_p == "AnyEnemy") and not eff_tt_all
                    eff_tt_rnd = (tt_p == "RandomEnemy") and not eff_tt_all
                    b_gains = 2 if (cid_p == A.c_card_cho_limbs or (cid_p == A.c_card_cho_firm and arrows > 0)) else 1
                    pacts_blk = (A.c_card_pacts_end > 0 and cid_p == A.c_card_pacts_end and exhaust_len_p < int((lv_vars_p.get("Cards") or {}).get("base", 3)))
                    gains_b_lvs = A.card_gains_block.get(cid_p)
                    gains_b = (gains_b_lvs[min(upg_p, len(gains_b_lvs) - 1)] if gains_b_lvs else False) or (
                        A.c_card_mad_science > 0
                        and cid_p == A.c_card_mad_science
                        and int(md.get("tinker_type", 0)) == 2
                    )
                    out_ex.append({
                        "playable_type": ctype_p in ("Attack", "Skill", "Power"),
                        "is_unplayable_kw": bool(kw_m & (1 << 3)),
                        "canonical_cost": can_cost_p,
                        "is_x": is_x_p,
                        "is_sx": is_sx_p,
                        "is_skill": ctype_p == "Skill",
                        "is_bound": A.c_aff_bound > 0 and md.get("affliction_id") == "BOUND",
                        "uses_arrow": "Shoot" in tags_p,
                        "is_osty_atk": bool(md.get("is_osty_attack")) or ("OstyAttack" in tags_p),
                        "is_sacrifice": A.c_card_sacrifice > 0 and cid_p == A.c_card_sacrifice,
                        "is_pacts_end": A.c_card_pacts_end > 0 and cid_p == A.c_card_pacts_end,
                        "pacts_end_blocked": pacts_blk,
                        "gains_block": gains_b,
                        "block_gains": b_gains,
                        "eff_cost": int(md.get("effective_cost", 0)),
                        "local_cost": int(md.get("local_cost", md.get("effective_cost", 0))),
                        "star_cost": int(md.get("effective_star_cost", 0)) if int(md.get("effective_star_cost", -1)) >= 0 else 0,
                        "replay": int(md.get("replay_count", 0)),
                        "hits": hits_p,
                        "aims_foe": eff_tt_all or eff_tt_any or eff_tt_rnd,
                        "is_all_enemies": eff_tt_all,
                        "is_any_enemy": eff_tt_any,
                        "is_random": eff_tt_rnd,
                    })
                return out_ex

            hand_ex = _build_pot_card_extras(hand_meta, pec.get("pot_hand_cards") or ()) if pec.get("pot_hand_cards") else []
            disc_ex = _build_pot_card_extras(combat.get("discard_detailed") or (), pec.get("pot_discard_cards") or ()) if pec.get("pot_discard_cards") else []
            draw_ex = _build_pot_card_extras(combat.get("draw_detailed") or (), pec.get("pot_draw_cards") or ()) if pec.get("pot_draw_cards") else []

            dead_stop_pot = any(
                (not em_d.get("alive"))
                and any(
                    (
                        normalized(pp[0]).removesuffix("POWER") in ("ADAPTABLE", "ILLUSION", "STEAMERUPTION", "STOCK", "INFESTED", "SURPRISE")
                        or (normalized(pp[0]).removesuffix("POWER") == "REATTACH" and reattach_alive >= 2)
                    )
                    and int(pp[3] if len(pp) > 3 else pp[1]) > 0
                    for pp in em_d.get("powers", ())
                )
                for em_d in (combat.get("enemies") or ())
            )
            n_prim_pot = sum(1 for fi in pot_foes_info if not fi["is_secondary"])
            use_prim_pot = (n_prim_pot > 0) and (not dead_stop_pot)
            req_tot_pot = n_prim_pot if use_prim_pot else len(pot_foes_info)
            all_req_end_pot = (not dead_stop_pot) and all(
                not (((not fi["is_secondary"]) if use_prim_pot else True) and fi["stops_combat_end"])
                for fi in pot_foes_info
            )
            base_kills_pot = sum(1 for fi in pot_foes_info if fi["kill_before_act"])
            base_req_k_pot = sum(1 for fi in pot_foes_info if (((not fi["is_secondary"]) if use_prim_pot else True) and fi["kill_before_act"]))
            base_req_pk_pot = sum(
                1 for fi in pot_foes_info
                if (((not fi["is_secondary"]) if use_prim_pot else True) and (not fi["stops_combat_end"]) and (fi["dies_orb"] or fi["dies_poison"]))
            )
            any_sec_atk_pot = any(fi["is_secondary"] and fi["incoming"] > 0 for fi in pot_foes_info)

            pot_calc_rows = rhc.encode_pot_calc(
                pot_rows_info=pot_rows_info,
                pot_eval_ctx=pec,
                player_side=player_side,
                hp=hp,
                max_hp=max(1, int(cre[P, S.CreatureCol.MAX_HP])),
                cur_block=block_now,
                base_block_reach=block_reach,
                base_end_block=end_block,
                base_loss_min=loss_min,
                energy=E,
                stars=ST,
                arrows=arrows,
                limits=limits,
                intangible=intangible,
                wuppy_hp=wuppy_hp,
                osty_hp=osty_hp,
                osty_missing=osty_missing,
                tungsten_rod=tungsten_rod,
                beating_rem_cap=beating_rem_cap,
                buffers=buffers,
                thorns=thorns,
                reflect=reflect,
                flame_barrier=flame_barrier if player_side else 0,
                player_doom=player_doom,
                skip_enemy_turn=skip_enemy_turn,
                shadowmeld_amt=shadowmeld_amt,
                orichalcum=orichalcum,
                ori_blk=A.c_rel_ori_blk,
                fake_orichalcum=fake_orichalcum,
                fake_ori_blk=A.c_rel_fake_ori_blk,
                paper_krane=paper_krane,
                target_vuln=player_vuln,
                cruelty_amt=cruelty_amt,
                player_tainted_amt=player_tainted_amt,
                has_no_draw=has_no_draw,
                hand_cnt=len(hand),
                draw_cnt=draw_count,
                disc_cnt=discard_count,
                orb_capacity=orb_cap,
                potion_slots_count=max(0, int(combat.get("potion_slot_count", obs.s.get("potion_slots", len(obs.s.get("potions", ())))))),
                owned_pot_count=owned_pot_count,
                rt_str_gain=rt_str_gain,
                bb_dex_gain=bb_dex_gain,
                has_sozu=has_sozu,
                foes_info=pot_foes_info,
                foe_hp_list=foe_hp_list,
                foe_blk_list=foe_blk_list,
                foe_can_die=foe_can_die,
                foe_explosive_list=foe_explosive_list,
                sim_hits=sim_hits,
                hits_meta=hits_meta,
                foe_stats=foe_stats,
                all_req_can_end=all_req_end_pot,
                use_primary_rule=use_prim_pot,
                req_total_foes=req_tot_pot,
                base_foe_kills=base_kills_pot,
                base_req_kills=base_req_k_pot,
                base_req_passive_kills=base_req_pk_pot,
                any_secondary_attacking=any_sec_atk_pot,
                hand_extra=hand_ex,
                discard_extra=disc_ex,
                draw_extra=draw_ex,
                sim_slippery_fixed_fn=_sim_slippery_fixed,
                flags_cls=S.PotCalcFlag,
                use_calc6r5=bool((self.cmd.flags & S.ResetFlag.CALC6_TRUTH) and (self.cmd.flags & S.ResetFlag.CALC6R6_TRUTH)),
                target_colossus=player_colossus,
            )

            card_x_rows = []
            for cr in hand:
                cf = int(cards[cr, S.CardCol.COST_FLAGS])
                is_ex = bool(cf & S.CostFlag.COSTS_X)
                is_sx = bool(cf & S.CostFlag.STAR_X)
                if not (is_ex or is_sx):
                    continue
                cid = int(cards[cr, S.CardCol.CARD_ID])
                upg = int(cards[cr, S.CardCol.UPGRADE_LEVEL])
                un, tg = cv[cr]
                raw_res = max(0, E) if is_ex else max(0, ST)
                plus_one = upg > 0 and cid in A.c_plus_one_x_cards
                base_x = raw_res + chem_x_bonus
                eff_x = base_x + (1 if plus_one else 0)
                is_hd = False
                eff_hits = eff_x
                if A.c_card_heavenly_drill > 0 and cid == A.c_card_heavenly_drill and base_x >= 4:
                    is_hd = True
                    eff_hits = base_x * 2
                rep_m = 1 + max(0, int(cards[cr, S.CardCol.REPLAY_COUNT]))
                tot_hits = max(0, eff_hits) * rep_m
                best_f_row, best_tdmg, can_k_best = -1, 0, False
                if tot_hits > 0:
                    pos_cr = int(cards[cr, S.CardCol.POS])
                    td_x = hand_target_damage[pos_cr] if 0 <= pos_cr < len(hand_target_damage) else {}
                    d_raw_x = td_x.get("damage_raw") if td_x else None
                    c_raw_x = td_x.get("calc_raw") if td_x else None
                    for fi_x, fe in enumerate(foes):
                        if not hittable[fe]:
                            continue
                        fe_slot = row_to_slot.get(fe)
                        slip_x = foe_slip_list[fi_x]
                        per_hit_x = None
                        if td_x and fe_slot is not None:
                            if c_raw_x is not None and fe_slot in c_raw_x:
                                per_hit_x = max(0, int(c_raw_x[fe_slot]))
                            elif d_raw_x is not None and fe_slot in d_raw_x:
                                per_hit_x = max(0, int(d_raw_x[fe_slot]))
                            else:
                                cx_map = td_x.get("calc")
                                dx_map = td_x.get("damage")
                                if cx_map is not None and fe_slot in cx_map:
                                    per_hit_x = max(0, int(cx_map[fe_slot]))
                                elif dx_map is not None and fe_slot in dx_map:
                                    per_hit_x = max(0, int(dx_map[fe_slot]))
                        if per_hit_x is None:
                            per_hit_x = per_enemy(un, tg, fe, td_x, fe_slot)
                        if per_hit_x <= 0:
                            continue
                        ep_x = pw_by_owner[fe]
                        e_blk_x = max(0, int(cre[fe, S.CreatureCol.BLOCK]))
                        e_hp_x = int(cre[fe, S.CreatureCol.HP])
                        if slip_x > 0:
                            cur_b_x, cur_s_x, b_l_x, h_l_x = e_blk_x, slip_x, 0, 0
                            for _ in range(tot_hits):
                                b_x = min(cur_b_x, per_hit_x)
                                cur_b_x -= b_x
                                b_l_x += b_x
                                rem_x = per_hit_x - b_x
                                if rem_x <= 0:
                                    continue
                                if cur_s_x > 0:
                                    h_l_x += 1
                                    cur_s_x -= 1
                                else:
                                    h_l_x += rem_x
                            tot_d_x, hp_d_x = b_l_x + h_l_x, h_l_x
                        else:
                            cur_b_x = e_blk_x
                            cur_buf_x = max(0, ep_x.get(A.c_pw_buffer, 0)) if A.c_pw_buffer > 0 else 0
                            e_intang_x = A.c_pw_intangible > 0 and A.c_pw_intangible in ep_x
                            hs_r_x = foe_hs_list[fi_x] if foe_hs_list[fi_x] < (1 << 29) else (1 << 30)
                            cur_hs_x = hs_r_x
                            b_l_x = h_l_x = 0
                            for _ in range(tot_hits):
                                d_x = 1 if (e_intang_x and per_hit_x > 1) else per_hit_x
                                b_x = min(cur_b_x, d_x)
                                cur_b_x -= b_x
                                b_l_x += b_x
                                rem_x = d_x - b_x
                                if rem_x <= 0:
                                    continue
                                if cur_buf_x > 0:
                                    cur_buf_x -= 1
                                    continue
                                if cur_hs_x < (1 << 29):
                                    rem_x = min(rem_x, cur_hs_x)
                                    cur_hs_x -= rem_x
                                h_l_x += rem_x
                            tot_d_x, hp_d_x = b_l_x + h_l_x, h_l_x
                        kills_x = (
                            e_hp_x >= 0
                            and hp_d_x >= e_hp_x
                            and not foe_unmod_guard_c6[fi_x]
                            and foe_should_die_c6[fi_x]
                            and not foe_skittish_active_c6[fi_x]
                            and not foe_illu_c6[fi_x]
                            and foe_steam_list[fi_x] == 0
                            and not has_adaptable_list[fi_x]
                            and not (foe_reattach_list[fi_x] and reattach_alive >= 2)
                        )
                        if (best_f_row < 0) or (kills_x and not can_k_best) or (kills_x == can_k_best and tot_d_x > best_tdmg):
                            best_f_row = fe
                            best_tdmg = tot_d_x
                            can_k_best = kills_x
                if best_f_row < 0 and (self.cmd.flags & S.ResetFlag.CALC6_TRUTH) and eff_x > 0 and cid in (A.c_card_multi_cast, A.c_card_tempest):
                    o_tag_x = A.c_calc6_orb_tag[cid]
                    lvs_x = A.card_lvl_vars.get(cid) or [{}]
                    best_f_row, best_tdmg, can_k_best = rhc.calc_card_x_orb_preview(
                        o_tag_x,
                        upg,
                        lvs_x[min(upg, len(lvs_x) - 1)],
                        eff_x,
                        rep_m,
                        orbs_detailed=orbs_det,
                        orb_glass_bases=orb_glass_bases,
                        orb_capacity=orb_cap,
                        focus=focus_amt,
                        infused_bonus=infused_bonus,
                        thunder_amt=thunder_amt,
                        cs_amt=consuming_shadow_amt,
                        zero_base_slots=zero_base_slots,
                        voltaic_ch=voltaic_ch,
                        foe_rows=foes,
                        foe_hp=foe_hp_list,
                        foe_blk=foe_blk_list,
                        foe_hittable=foe_hittable_c6,
                        foe_slip=foe_slip_list,
                        foe_buf=foe_buf_c6,
                        foe_intang=foe_intang_c6,
                        foe_hs=foe_hs_list,
                        foe_can_true_kill_orb=foe_can_true_kill_orb_c6,
                    )
                kwb = int(cards[cr, S.CardCol.KEYWORD_BITS])
                is_ret = bool(kwb & (1 << 4))
                is_exh = bool(kwb & (1 << 0))
                is_pl = bool(int(cards[cr, S.CardCol.HAND_FLAGS]) & int(S.HandFlag.CAN_PLAY))
                cx_fl = (
                    (int(S.CardXCalcFlag.IS_ENERGY_X) if is_ex else 0)
                    | (int(S.CardXCalcFlag.IS_STAR_X) if is_sx else 0)
                    | (int(S.CardXCalcFlag.IS_ZERO_EFFECT_X) if eff_x == 0 else 0)
                    | (int(S.CardXCalcFlag.IS_ZERO_EFFECT_RETAIN_OR_EXHAUST) if (eff_x == 0 and (is_ret or is_exh)) else 0)
                    | (int(S.CardXCalcFlag.HAS_CHEMICAL_X) if chem_x_bonus > 0 else 0)
                    | (int(S.CardXCalcFlag.HAS_PLUS_ONE_UPGRADE) if plus_one else 0)
                    | (int(S.CardXCalcFlag.IS_RETAIN) if is_ret else 0)
                    | (int(S.CardXCalcFlag.IS_EXHAUST) if is_exh else 0)
                    | (int(S.CardXCalcFlag.IS_HEAVENLY_DRILL_DOUBLED) if is_hd else 0)
                    | (int(S.CardXCalcFlag.CAN_KILL_BEST_FOE) if can_k_best else 0)
                    | (int(S.CardXCalcFlag.IS_PLAYABLE) if is_pl else 0)
                )
                card_x_rows.append([
                    cr,
                    int(S.CardXSentinel.ENERGY_X if is_ex else S.CardXSentinel.STAR_X),
                    raw_res,
                    max(0, eff_x),
                    max(0, tot_hits),
                    best_f_row,
                    max(0, best_tdmg),
                    cx_fl,
                ])

            obs._calc5_tables = (
                np.array(pot_calc_rows, dtype=np.int64).reshape(-1, S.CALC5_N_COLS[0]),
                np.array(card_x_rows, dtype=np.int64).reshape(-1, S.CALC5_N_COLS[1]),
                np.array(foe_calc5_rows, dtype=np.int64).reshape(-1, S.CALC5_N_COLS[2]),
            )

        if self.cmd.flags & S.ResetFlag.CALC6_TRUTH:
            f_orb_k = int(orb_res["orb_front_kind"])
            f_orb_ev = max(0, int(orb_res["orb_front_evoke_val"]))
            orb_full = bool(orb_res["orb_full_slots"])
            orb_net_fr = max(0, int(orb_res["orb_net_frost_blk"]))
            orb_net_pl = max(0, int(orb_res["orb_net_plasma_eng"]))
            orb_best_dmg = max(0, int(orb_res["orb_evoke_dmg_best_foe"]))
            orb_hp_min = max(0, int(orb_res["orb_hp_loss_min"]))
            orb_dark_lth = bool(orb_res["orb_dark_lethal_now"])
            orb_kills_any = bool(orb_res["orb_evoke_kills_any"])
            sum_osty_r = max(0, int(sum_res["summon_osty_hp_reach"]))
            sum_hp_min = max(0, int(sum_res["summon_hp_loss_min"]))
            has_sum_hand = bool(sum_res["has_summon_in_hand"])
            unpowered_inc = max(0, int(sum_res["unpowered_incoming_dmg"]))
            s_fac = surr["surrounded_facing"]
            ff_delta = surr["face_flip_delta"]
            hln_f = max(0, surr["hp_loss_now_if_flipped"])
            hlm_f = max(0, surr["hp_loss_min_if_flipped"])
            can_ff = bool(surr["can_flip_facing"])
            t6_fl = (
                (int(S.TurnCalc6Flag.HAS_CHAINS_OF_BINDING) if has_chains else 0)
                | (int(S.TurnCalc6Flag.BOUND_SLOT_OPEN) if (has_chains and bound_remaining > 0) else 0)
                | (int(S.TurnCalc6Flag.BOUND_LOCKED_OUT) if (has_chains and bound_remaining <= 0 and bound_in_hand_cnt > 0) else 0)
                | (int(S.TurnCalc6Flag.BOUND_MULTIPLE_PLAYABLE) if (has_chains and bound_remaining > 0 and bound_playable_cnt >= 2) else 0)
                | (int(S.TurnCalc6Flag.ORB_FULL_SLOTS) if orb_full else 0)
                | (int(S.TurnCalc6Flag.ORB_DARK_LETHAL_NOW) if orb_dark_lth else 0)
                | (int(S.TurnCalc6Flag.ORB_FROST_SAVES_LETHAL) if (base_loss_min_pre_calc6 >= hp and orb_hp_min < hp) else 0)
                | (int(S.TurnCalc6Flag.ORB_FROST_REDUCES_HP_LOSS) if (orb_hp_min < base_loss_min_pre_calc6) else 0)
                | (int(S.TurnCalc6Flag.ORB_EVOKE_KILLS_ANY_FOE) if orb_kills_any else 0)
                | (int(S.TurnCalc6Flag.HAS_SUMMON_IN_HAND) if has_sum_hand else 0)
                | (int(S.TurnCalc6Flag.SUMMON_SAVES_LETHAL) if (base_loss_min_pre_calc6 >= hp and sum_hp_min < hp) else 0)
                | (int(S.TurnCalc6Flag.SUMMON_REDUCES_HP_LOSS) if (sum_hp_min < base_loss_min_pre_calc6) else 0)
                | (int(S.TurnCalc6Flag.UNPOWERED_BYPASSES_OSTY) if (unpowered_inc > 0 and (osty_hp > 0 or sum_osty_r > 0)) else 0)
                | (int(S.TurnCalc6Flag.FACE_FLIP_REDUCES_DAMAGE) if (s_fac != int(S.SurroundedFacing6.NONE) and ff_delta > 0) else 0)
                | (int(S.TurnCalc6Flag.CAN_FLIP_FACING_WITH_HAND) if (s_fac != int(S.SurroundedFacing6.NONE) and can_ff) else 0)
            )
            turn_calc6_arr = np.array(
                [[
                    P, bound_in_hand_cnt, bound_playable_cnt, bound_remaining, best_bound_blk, best_bound_dmg,
                    f_orb_k, f_orb_ev, orb_net_fr, orb_net_pl, orb_best_dmg, orb_hp_min,
                    sum_osty_r, sum_hp_min, unpowered_inc, s_fac, ff_delta, hln_f, hlm_f, t6_fl,
                ]],
                dtype=np.int64,
            )
            obs._calc6_tables = (
                np.array(foe_calc6_rows, dtype=np.int64).reshape(-1, S.CALC6_N_COLS[0]),
                turn_calc6_arr,
            )

        return turn_arr, foe_arr, route

    def _commit_virtual_enchant(self, finish=False):
        ve = self.virtual_enchant_state
        self.virtual_enchant_state = None
        if ve is None:
            return
        for didx in ve["picked"]:
            cur_acts = self._filtered_actions()
            match = next(
                (a for a in cur_acts if a["kind"] == "EnchantDeckCard" and a.get("deck_idx") == didx),
                None,
            )
            if match is not None:
                self.advance(match["index"])
        if finish:
            pe_now = (self.state.get("deck_select") or {}).get("pending_enchant")
            if pe_now and pe_now[2]:
                self.sim.confirm_optional_enchant()
                self.state = self.sim.summary()
                self._record_room_state()
                if (
                    self.state["phase"] == "MapChoice"
                    and not _has_ooc_deck_select(self.state)
                    and len(self.state["potions"]) > 0
                    and self.last_event_name
                    and (self.state.get("current_room") or {}).get("room_type") in (None, "Event")
                ):
                    self.virtual_event_proceed = {"event": self.last_event_name, "opt_suffix": self.last_event_opt_suffix}
        self.virtual_enchant_picked = 0
        self._virtual_enchant_sig = None

    def _commit_virtual_grant(self, finish=False):
        vg = self.virtual_grant_state
        self.virtual_grant_state = None
        if vg is None:
            return
        done = []
        opts = vg["options"]
        for orig_i in vg["picked"]:
            cur_acts = self._filtered_actions()
            adj_i = orig_i - sum(1 for p in done if p < orig_i)
            match = None
            for a in cur_acts:
                if a["kind"] == "GrantDeckCard" and a.get("card") and a.get("idx") == adj_i:
                    match = a
                    break
            if match is None and 0 <= orig_i < len(opts):
                od = opts[orig_i]
                for a in cur_acts:
                    if (
                        a["kind"] == "GrantDeckCard"
                        and a.get("card") == od["card"]
                        and bool(a.get("upgraded", False)) == bool(od.get("upgraded", False))
                        and a.get("enchant_id") == od.get("enchant_id")
                    ):
                        match = a
                        break
            if match is not None:
                self.advance(match["index"])
                done.append(orig_i)
        if finish:
            cur_acts = self._filtered_actions()
            for a in cur_acts:
                if a["kind"] == "GrantDeckCard" and not a.get("card"):
                    self.advance(a["index"])
                    break

    def error(self, code):
        return error_frame(
            code,
            episode_id=self.episode,
            step_id=self.step_id,
            vocab_hash=self.assets.vocab.hash,
            catalog_hash=self.assets.hash,
        )

    def replies(self, cmd):
        if isinstance(cmd, ResetCmd):
            try:
                yield self.reset(cmd)
            except (ValueError, IndexError) as exc:
                print(f"RESET failed: {exc}", file=sys.stderr, flush=True)
                self.mapping, self.last = [], None
                yield self.error(S.ErrorCode.BAD_MESSAGE)
        elif cmd.step_id != self.step_id or not 0 <= cmd.action_index < len(self.mapping):
            yield self.error(
                S.ErrorCode.STALE_STEP if cmd.step_id != self.step_id else S.ErrorCode.BAD_INDEX
            )
            if self.mapping:
                yield self.last
        else:
            target = self.mapping[cmd.action_index]
            if target == ("ENTER_SHOP_REMOVE",):
                self.virtual_shop_remove = True
                self.virtual_shop_remove_selected = None
                self.step_id += 1
                yield self.observe()
            elif isinstance(target, tuple) and len(target) == 2 and target[0] == "SELECT_SHOP_REMOVE":
                self.virtual_shop_remove_selected = target[1]
                self.step_id += 1
                yield self.observe()
            elif target == ("CONFIRM_SHOP_REMOVE",):
                act_idx = self.virtual_shop_remove_selected
                self.advance(act_idx)
                self.step_id += 1
                yield self.observe()
            elif target == ("CANCEL_SHOP_REMOVE",):
                self.virtual_shop_remove = False
                self.virtual_shop_remove_selected = None
                self.step_id += 1
                yield self.observe()
            elif target == ("VIRTUAL_EVENT_PROCEED",):
                self.virtual_event_proceed = None
                self.step_id += 1
                yield self.observe()
            elif isinstance(target, tuple) and len(target) == 2 and target[0] == "SELECT_SMITH_CARD":
                self.virtual_smith_selected = target[1]
                self.step_id += 1
                yield self.observe()
            elif target == ("CONFIRM_SMITH_CARD",):
                act_idx = self.virtual_smith_selected
                self.advance(act_idx)
                self.step_id += 1
                yield self.observe()
            elif isinstance(target, tuple) and len(target) == 2 and target[0] == "SELECT_COOK_FINAL":
                self.virtual_cook_final_selected = target[1]
                self.step_id += 1
                yield self.observe()
            elif target == ("CONFIRM_COOK_FINAL",):
                act_idx = self.virtual_cook_final_selected
                self.advance(act_idx)
                self.step_id += 1
                yield self.observe()
            elif isinstance(target, tuple) and len(target) == 2 and target[0] == "ENCHANT_PICK":
                ve = self.virtual_enchant_state
                didx = int(target[1])
                if ve is not None and didx not in ve["picked"]:
                    ve["picked"].append(didx)
                    if len(ve["picked"]) >= ve["max_pick"]:
                        self._commit_virtual_enchant(finish=False)
                self.step_id += 1
                yield self.observe()
            elif target == ("CONFIRM_OPTIONAL_ENCHANT",):
                if self.virtual_enchant_state is not None:
                    self._commit_virtual_enchant(finish=True)
                else:
                    self.sim.confirm_optional_enchant()
                    self.virtual_enchant_picked = 0
                    self._virtual_enchant_sig = None
                    self.state = self.sim.summary()
                    self._record_room_state()
                self.step_id += 1
                yield self.observe()
            elif target == ("VIRTUAL_REST_PROCEED",):
                self.virtual_rest_proceed = False
                self.step_id += 1
                yield self.observe()
            elif target == ("VIRTUAL_TREASURE_PROCEED",):
                self.virtual_treasure_proceed = False
                self.step_id += 1
                yield self.observe()
            elif target == ("ARCHITECT_NEXT",):
                self.virtual_architect["step"] += 1
                self.step_id += 1
                yield self.observe()
            elif target == ("ARCHITECT_PROCEED",):
                self.virtual_architect = None
                self.reason = S.TerminalReason.WIN
                self.step_id += 1
                yield self.observe()
            elif isinstance(target, tuple) and len(target) == 2 and target[0] == "GRANT_PICK":
                vg = self.virtual_grant_state
                orig_i = int(target[1])
                if vg is not None and orig_i not in vg["picked"]:
                    vg["picked"].append(orig_i)
                    if vg["min_pick"] == vg["max_pick"] and len(vg["picked"]) >= vg["max_pick"]:
                        self._commit_virtual_grant(finish=False)
                self.step_id += 1
                yield self.observe()
            elif target == ("CONFIRM_GRANT",):
                if self.virtual_grant_state is not None:
                    self._commit_virtual_grant(finish=True)
                self.step_id += 1
                yield self.observe()
            elif (
                isinstance(target, tuple)
                and len(target) == 2
                and target[0] in ("ARCHITECT_USE_POTION", "ARCHITECT_DISCARD_POTION")
            ):
                pidx = target[1]
                va = self.virtual_architect
                if va is not None and 0 <= pidx < len(va["potions"]):
                    self.sim.architect_potion_action(pidx, target[0] == "ARCHITECT_USE_POTION")
                    self.state = self.sim.summary()
                    pots = list(self.state.get("potions") or [])
                    slots = list(self.state.get("potion_slot_indices") or range(len(pots)))
                    va["potions"] = pots
                    va["potion_slot_indices"] = slots
                    va["hp"] = int(self.state["hp"])
                    va["max_hp"] = int(self.state["max_hp"])
                self.step_id += 1
                yield self.observe()
            else:
                self.advance(target)
                self.step_id += 1
                yield self.observe()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab")
    parser.add_argument("--catalog")
    parser.add_argument("--max-decisions", type=int, default=20000)
    parser.add_argument("--turn-cap", type=int, default=0)
    args = parser.parse_args()
    if (args.vocab is None) != (args.catalog is None):
        parser.error("--vocab and --catalog must be supplied together")
    if args.vocab is None:
        spec = real_host_spec()
        args.vocab, args.catalog = spec.vocab, spec.catalog
    server = Server(Assets(args.vocab, args.catalog), args.max_decisions, args.turn_cap)
    while (payload := read_message(sys.stdin.buffer)) is not None:
        cmd = decode_command(payload)
        if isinstance(cmd, QuitCmd):
            break
        for reply in server.replies(cmd):
            write_message(sys.stdout.buffer, frame_message(reply))


if __name__ == "__main__":
    main()
