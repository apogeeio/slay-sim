"""Exercise the Rust environment through the same HostProcess used by SpireNet actors."""
import argparse
import random
from collections import Counter

import slay_sim
from spire import schema as S
from spire.host import ActionRejected, HostConfig, HostProcess, real_host_spec
from spire.proto import ResetCmd, check_frame, verify_table_hashes
from spire.vocab import Catalog, Vocab


def check(config):
    spec = real_host_spec(config)
    vocab = Vocab.load(spec.vocab)
    hashes = vocab.hash, Catalog.load(spec.catalog, vocab).hash
    flags = int(S.ResetFlag.MAP_IN_COMBAT | S.ResetFlag.DECK_IN_COMBAT | S.ResetFlag.FORECAST | S.ResetFlag.CALC)
    cfg = HostConfig(command=spec.command, env=spec.process_env(), expected_hashes=hashes, verify_hashes=True)
    kinds = Counter()
    with HostProcess(cfg) as host:
        for char in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
            characters = (vocab.id("character", char),)
            cmd = ResetCmd(characters, 10, 1, flags=flags)
            f = host.reset_with(cmd)
            for index, step_id, code in ((f.n_actions, 0, S.ErrorCode.BAD_INDEX), (0, 1, S.ErrorCode.STALE_STEP)):
                try:
                    host.step(index, step_id=step_id)
                except ActionRejected as e:
                    assert e.code == code and bytes(e.frame.payload) == bytes(f.payload)
                else:
                    raise AssertionError("invalid STEP was accepted")

            # Independently decode wire actions into native actions and compare
            # the opening event, travel and first combat against the native API.
            sim = slay_sim.SimRun("000000000001", char, 10, "standard", True)
            played = 0
            for _ in range(40):
                state = sim.summary()
                check_frame(f)
                hp = (state.get("combat") or {}).get("player_hp", state["hp"])
                assert f.table(S.Table.SEATS)[0, S.SeatCol.HP] == hp
                native = sim.legal_actions()
                candidates = []
                for i, row in enumerate(f.table(S.Table.ACTIONS)):
                    verb, _, _, src, tgt, _, _ = map(int, row)
                    if verb == S.Verb.PLAY_CARD:
                        hand = int(f.table(S.Table.CARDS)[src, S.CardCol.POS])
                        target = int(f.table(S.Table.CREATURES)[tgt, S.CreatureCol.POS]) if tgt >= 0 else None
                        match = [a for a in native if a["kind"] == "PlayCard" and (a["hand_idx"], a["target"]) == (hand, target)]
                    elif verb == S.Verb.TRAVEL:
                        col = int(f.table(S.Table.MAP_NODES)[src, S.MapNodeCol.COL])
                        match = [a for a in native if a["kind"] == "Move" and a["col"] == col]
                    elif verb == S.Verb.CHOOSE_OPTION and f.glob[S.G.KIND] == S.Kind.EVENT:
                        pos = int(f.table(S.Table.OPTIONS)[src, S.OptionCol.POS])
                        match = [a for a in native if a["kind"] == "EventChoice" and a["idx"] == pos]
                    elif verb == S.Verb.END_TURN:
                        match = [a for a in native if a["kind"] == "EndTurn"]
                    else:
                        continue
                    assert len(match) == 1, (char, row, native)
                    candidates.append((verb == S.Verb.END_TURN, i, match[0]))
                if not candidates:
                    break
                _, i, action = min(candidates, key=lambda item: item[:2])
                sim.step(action["index"])
                f = host.step(i)
                if action["kind"] == "PlayCard":
                    played += 1
                    c = sim.summary().get("combat")
                    if c:
                        foes = f.table(S.Table.CREATURES)
                        for e in c["enemies"]:
                            enemy = foes[(foes[:, S.CreatureCol.KIND] == S.CreatureKind.ENEMY)
                                         & (foes[:, S.CreatureCol.POS] == e["slot"])]
                            assert len(enemy) == 1 and enemy[0, S.CreatureCol.HP] == e["hp"]
                if played >= 3 or f.is_terminal:
                    break
            assert played > 0, f"{char} did not exercise combat action mapping"

            capped = host.reset_with(ResetCmd(characters, 10, 1, flags=flags, max_decisions=1))
            capped = host.step(0)
            assert capped.is_terminal and capped.glob[S.G.TERMINAL_REASON] == S.TerminalReason.DECISION_CAP
            # Exercise auto-single, terminal counters and deep schema checks through natural game end.
            rng = random.Random(19)
            f = host.reset_with(ResetCmd(characters, 10, 2, flags=flags | S.ResetFlag.AUTO_SINGLE, max_decisions=2000))
            while f.is_obs:
                check_frame(f)
                kinds[S.Kind(int(f.glob[S.G.KIND])).name] += 1
                f = host.step(rng.randrange(f.n_actions))
            check_frame(f)
            verify_table_hashes(f)
            assert f.result in (S.Result.LOSS, S.Result.WIN) and f.glob[S.G.TERMINAL_REASON] in (
                S.TerminalReason.WIN, S.TerminalReason.DEATH)
            print(char, "native plays checked", played, "episode decisions", f.step_id)
    print("Decision screens", dict(kinds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-config", required=True)
    check(parser.parse_args().host_config)
