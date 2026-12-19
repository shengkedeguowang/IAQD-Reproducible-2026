from __future__ import annotations

import copy
import csv
import hashlib
import inspect
import io
import json
import secrets as pysecrets
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = ROOT / "tests"
sys.path[:0] = [str(SRC), str(TESTS)]

from bell_truth_table_v6 import branch_fixture, expected_observations  # noqa: E402
import protocol_v7 as pv7  # noqa: E402
from protocol_v6 import build_complete_decoy_disclosure, complete_decoy_disclosure_is_valid  # noqa: E402
from protocol_v7 import (  # noqa: E402
    BASIC,
    CANON_ID,
    ID_A,
    ID_B,
    RELEASE,
    SPEC_ID,
    IAQDSession,
    ProtocolViolation,
    _SystemDecoyRandomSource,
    _build_record,
    _decoy_random_bits,
    _expand,
    _key_bits,
    build_decoy_disclosure_from_source,
    ce1_decode,
    ce1_encode,
    compute_final_tq,
    derive_local_keys,
    first_leader_for,
    leader_for_block_id,
    parse_record,
    record_with_changes,
    state_json,
    validate_record,
)
from protocol_v7_scenarios import (  # noqa: E402
    _ack_fixture,
    _confirm_fixture,
    _opening_fixture,
    run_ablation_catalog,
    run_attack_catalog,
    short_tag_exhaustive_check,
)
from quantum_common_v6 import BELL_LABELS  # noqa: E402


def finish_release(session: IAQDSession):
    commit_a = session.send_commit_set(ID_A)
    commit_b = session.send_commit_set(ID_B)
    if not session.deliver(commit_a, ID_B).accepted:
        return session.result()
    if not session.deliver(commit_b, ID_A).accepted:
        return session.result()
    for j in range(1, int(session.params["r"]) + 1):
        leader = session.leader_for_block(j)
        follower = ID_B if leader == ID_A else ID_A
        first = session.send_open(leader, j)
        if not session.deliver(first, follower).accepted:
            return session.result()
        second = session.send_open(follower, j)
        if not session.deliver(second, leader).accepted:
            return session.result()
    confirm_b = session.send_confirm(ID_B)
    confirm_a = session.send_confirm(ID_A)
    session.deliver(confirm_b, ID_A)
    session.deliver(confirm_a, ID_B)
    return session.result()


def release_prelude_with_leader(leader: str) -> IAQDSession:
    for _ in range(64):
        session = IAQDSession(mode=RELEASE, message_a="001011", message_b="110100", lambda_bits=4)
        if session.run_prelude() and session.first_leader() == leader:
            return session
    raise AssertionError(f"could not sample first leader {leader}")


def release_ready_with_leader(leader: str) -> IAQDSession:
    session = release_prelude_with_leader(leader)
    commit_a = session.send_commit_set(ID_A)
    commit_b = session.send_commit_set(ID_B)
    assert session.deliver(commit_a, ID_B).accepted
    assert session.deliver(commit_b, ID_A).accepted
    return session


class ProtocolV7Tests(unittest.TestCase):
    def test_01_ce1_is_typed_injective_and_rejects_floats(self) -> None:
        values = [None, False, True, 0, 256, b"x", "x", [1, "1"], {"b": 1, "a": 2}]
        encodings = [ce1_encode(value) for value in values]
        self.assertEqual(len(encodings), len(set(encodings)))
        self.assertEqual([ce1_decode(raw) for raw in encodings], values)
        with self.assertRaises(TypeError):
            ce1_encode(0.1)
        with self.assertRaises(ValueError):
            ce1_decode(ce1_encode("ok") + b"x")

    def test_02_honest_basic_completes_with_bob_first_and_one_auth_per_record(self) -> None:
        session = IAQDSession(mode=BASIC, message_a="0011", message_b="1100")
        result = session.run_honest()
        self.assertTrue(result.success)
        self.assertEqual(result.recovered_by_alice, "1100")
        self.assertEqual(result.recovered_by_bob, "0011")
        self.assertEqual(result.metrics["post_ke_record_count"], 6)
        self.assertEqual(result.metrics["mac_record_count"], 4)
        self.assertEqual(result.metrics["prf_confirm_count"], 2)
        records = [parse_record(raw) for raw in result.wire_records]
        self.assertTrue(all(set(record) == {"hdr", "payload", "auth"} for record in records))
        self.assertTrue(all("record_mac" not in record for record in records))
        dialogue_order = [record["hdr"]["type"] for record in records if record["hdr"]["seq"] == 1]
        self.assertEqual(dialogue_order, ["DIALOGUE_B_QPASS", "DIALOGUE_A"])
        confirms = [record for record in records if record["hdr"]["type"] == "CONFIRM"]
        self.assertTrue(all(record["auth"]["kind"] == "PRF" for record in confirms))
        self.assertTrue(all(set(record["payload"]) == {"message_bits", "confirm_label"} for record in confirms))

    def test_03_honest_release_nondivisible_last_block_completes(self) -> None:
        session = IAQDSession(mode=RELEASE, message_a="001011", message_b="110100", lambda_bits=4)
        result = session.run_honest()
        self.assertTrue(result.success)
        self.assertEqual(session.params["release_lengths"], [4, 2])
        self.assertEqual(result.metrics["post_ke_record_count"], 12)
        self.assertEqual(result.metrics["causal_layers_core_spec"], 10)
        for state in (result.alice_state, result.bob_state):
            self.assertEqual(state["S"], 6)
            self.assertEqual(state["V"], 6)
            self.assertLessEqual(state["max_gap"], 4)

    def test_04_lambda_one_and_full_length_boundaries_complete(self) -> None:
        for lam, expected in ((1, [1] * 6), (6, [6])):
            session = IAQDSession(mode=RELEASE, message_a="001011", message_b="110100", lambda_bits=lam)
            result = session.run_honest()
            self.assertTrue(result.success)
            self.assertEqual(session.params["release_lengths"], expected)
            self.assertLessEqual(result.alice_state["max_gap"], lam)
            self.assertLessEqual(result.bob_state["max_gap"], lam)

    def test_05_both_first_leaders_have_complete_honest_traces(self) -> None:
        seen: dict[str, str] = {}
        for leader in (ID_A, ID_B):
            session = release_prelude_with_leader(leader)
            result = finish_release(session)
            self.assertTrue(result.success)
            seen[leader] = result.sid
        self.assertEqual(set(seen), {ID_A, ID_B})

    def test_06_local_states_are_independent_and_qber_never_appears_at_alice(self) -> None:
        session = IAQDSession(mode=BASIC, message_a="0011", message_b="1100")
        self.assertIsNot(session.alice.params, session.bob.params)
        self.assertIsNot(session.alice.keys, session.bob.keys)
        self.assertIsNot(session.alice.private_local, session.bob.private_local)
        self.assertNotIn("own_mask", session.alice.private_local)
        self.assertTrue(session.send_quantum())
        ack = session.send_qrecv_ack()
        self.assertTrue(session.deliver(ack, ID_A).accepted)
        decoy = session.send_decoy_info()
        self.assertTrue(session.deliver(decoy, ID_B).accepted)
        self.assertTrue(session.bob_detection(errors=0))
        self.assertIn("detection_counts", session.bob.private_local)
        self.assertNotIn("detection_counts", session.alice.private_local)
        self.assertFalse(session.alice.detection_passed)
        session.perform_quantum_core()
        raw = session.send_dialogue_b_qpass()
        self.assertIsNone(session.alice.t_q)
        self.assertFalse(session.alice.qpass_authenticated)
        self.assertTrue(session.deliver(raw, ID_A).accepted)
        self.assertEqual(session.alice.t_q, session.bob.t_q)
        self.assertTrue(session.alice.qpass_authenticated)

    def test_07_validator_has_only_record_and_local_state_inputs(self) -> None:
        parameters = list(inspect.signature(validate_record).parameters)
        self.assertEqual(parameters, ["raw_record", "receiver_state"])
        source = inspect.getsource(validate_record)
        self.assertNotIn("attack_name", source)
        self.assertNotIn("is_malicious", source)
        self.assertNotIn("expected_result", source)

    def test_08_tq_domain_has_no_numeric_qber_and_is_publicly_reconstructed(self) -> None:
        signature = list(inspect.signature(compute_final_tq).parameters)
        self.assertEqual(signature, ["sid", "params_hash", "length_s3", "length_s4", "h_ack", "h_dist"])
        source = inspect.getsource(compute_final_tq)
        self.assertNotIn("measured_qber", source)
        session = IAQDSession(mode=BASIC, message_a="00", message_b="11")
        self.assertTrue(session.run_prelude())
        self.assertEqual(session.alice.t_q, session.bob.t_q)

    def test_09_qrecv_missing_forged_and_replayed_are_local_failures(self) -> None:
        missing = IAQDSession(mode=BASIC, message_a="00", message_b="11")
        missing.send_quantum()
        missing.local_timeout(ID_A, "QRECV_ACK")
        self.assertTrue(missing.alice.terminated)
        self.assertTrue(missing.bob.active)
        with self.assertRaises(ProtocolViolation):
            missing.send_decoy_info()

        forged, raw, receiver = _ack_fixture()
        altered = record_with_changes(raw, {("auth", "tag"): "00" * 32})
        before_seq = forged.alice.next_recv_seq
        result = forged.deliver(altered, receiver)
        self.assertFalse(result.accepted)
        self.assertEqual(forged.alice.next_recv_seq, before_seq)
        self.assertFalse(forged.alice.qrecv_accepted)
        self.assertTrue(forged.bob.active)

        replay, raw, receiver = _ack_fixture()
        self.assertTrue(replay.deliver(raw, receiver).accepted)
        self.assertFalse(replay.deliver(raw, receiver).accepted)

    def test_10_decoy_cannot_be_sent_before_local_ack_acceptance(self) -> None:
        session = IAQDSession(mode=BASIC, message_a="00", message_b="11")
        session.send_quantum()
        session.send_qrecv_ack()
        with self.assertRaisesRegex(ProtocolViolation, "decoy_requires_locally_verified_qrecv"):
            session.send_decoy_info()

    def test_11_mode_downgrade_reflection_replay_order_and_lengths_are_covered(self) -> None:
        attacks = {item.name: item for item in run_attack_catalog()}
        selected = {
            "parameter_replacement",
            "direction_reflection",
            "same_session_replay",
            "future_sequence",
            "qrecv_L3_tamper",
            "wrong_T_Q",
        }
        self.assertTrue(all(attacks[name].passed for name in selected))
        self.assertTrue(all(not attacks[name].accepted for name in selected))

    def test_12_early_and_duplicate_confirmation_are_rejected(self) -> None:
        early = IAQDSession(mode=BASIC, message_a="00", message_b="11")
        with self.assertRaisesRegex(ProtocolViolation, "confirmation_requires_complete_local_recovery"):
            early.send_confirm(ID_A)
        session, raw, receiver = _confirm_fixture()
        self.assertTrue(session.deliver(raw, receiver).accepted)
        duplicate = session.deliver(raw, receiver)
        self.assertFalse(duplicate.accepted)
        self.assertIn(duplicate.reason, {"unexpected_type_or_stage", "replayed_or_old_sequence", "duplicate_record"})

    def test_13_invalid_opening_never_increments_v_and_replay_never_double_counts(self) -> None:
        session, raw, receiver = _opening_fixture()
        state = session.bob if receiver == ID_B else session.alice
        before_v = state.V
        parsed = parse_record(raw)
        parsed["payload"]["chunk"] = ("1" if parsed["payload"]["chunk"][0] == "0" else "0") + parsed["payload"]["chunk"][1:]
        result = session.deliver(ce1_encode(parsed), receiver)
        self.assertFalse(result.accepted)
        self.assertEqual(state.V, before_v)

        replay, raw, receiver = _opening_fixture()
        replay_state = replay.bob if receiver == ID_B else replay.alice
        self.assertTrue(replay.deliver(raw, receiver).accepted)
        accepted_v = replay_state.V
        self.assertFalse(replay.deliver(raw, receiver).accepted)
        self.assertEqual(replay_state.V, accepted_v)

    def test_14_each_honest_party_preserves_bound_when_either_side_leads_then_peer_stops(self) -> None:
        for honest in (ID_A, ID_B):
            corrupt = ID_B if honest == ID_A else ID_A
            for first_leader in (ID_A, ID_B):
                session = release_ready_with_leader(first_leader)
                if first_leader != honest:
                    corrupt_open = session.send_open(corrupt, 1)
                    self.assertTrue(session.deliver(corrupt_open, honest).accepted)
                honest_open = session.send_open(honest, 1)
                honest_state = session.alice if honest == ID_A else session.bob
                self.assertLessEqual(honest_state.S - honest_state.V, 4)
                self.assertLessEqual(honest_state.max_gap, 4)
                session.local_abort(corrupt)
                session.local_timeout(honest, "NEXT_OPEN")
                saved = (honest_state.S, honest_state.V, honest_state.max_gap, len(session.wire_records))
                with self.assertRaises(ProtocolViolation):
                    session.send_open(honest, 2)
                self.assertEqual((honest_state.S, honest_state.V, honest_state.max_gap, len(session.wire_records)), saved)

    def test_15_mismatched_mask_is_not_misclassified_as_release_invariant_failure(self) -> None:
        session = IAQDSession(mode=RELEASE, message_a="001011", message_b="110100", lambda_bits=4)
        self.assertTrue(session.run_prelude())
        original_mask = session.bob.private_local["own_mask"]
        session.bob.private_local["own_mask"] = ("1" if original_mask[0] == "0" else "0") + original_mask[1:]
        commit_a = session.send_commit_set(ID_A)
        commit_b = session.send_commit_set(ID_B)
        self.assertTrue(session.deliver(commit_a, ID_B).accepted)
        self.assertTrue(session.deliver(commit_b, ID_A).accepted)
        for j in range(1, int(session.params["r"]) + 1):
            leader = session.leader_for_block(j)
            follower = ID_B if leader == ID_A else ID_A
            first = session.send_open(leader, j)
            self.assertTrue(session.deliver(first, follower).accepted)
            second = session.send_open(follower, j)
            self.assertTrue(session.deliver(second, leader).accepted)
        self.assertNotEqual(session.alice.recovered_peer_message, session.bob.own_message())
        self.assertLessEqual(session.alice.max_gap, 4)
        self.assertEqual((session.alice.S, session.alice.V), (6, 6))
        confirm_a = session.send_confirm(ID_A)
        self.assertTrue(session.deliver(confirm_a, ID_B).accepted)
        confirm_b = session.send_confirm(ID_B)
        result = session.deliver(confirm_b, ID_A)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "authentication_tag_invalid")

    def test_16_detection_failure_is_not_teleported_to_alice(self) -> None:
        session = IAQDSession(mode=BASIC, message_a="00", message_b="11")
        session.send_quantum()
        ack = session.send_qrecv_ack()
        self.assertTrue(session.deliver(ack, ID_A).accepted)
        decoy = session.send_decoy_info()
        self.assertTrue(session.deliver(decoy, ID_B).accepted)
        self.assertFalse(session.bob_detection(errors=1, trials=2))
        self.assertTrue(session.bob.terminated)
        self.assertTrue(session.alice.active)
        self.assertIsNone(session.alice.t_q)
        session.local_timeout(ID_A, "DIALOGUE_B_QPASS")
        self.assertTrue(session.alice.terminated)

    def test_17_new_sessions_have_fresh_sid_key_handles_and_masks(self) -> None:
        message_a = "01" * 32
        message_b = "10" * 32
        first = IAQDSession(mode=RELEASE, message_a=message_a, message_b=message_b, lambda_bits=16)
        second = IAQDSession(mode=RELEASE, message_a=message_a, message_b=message_b, lambda_bits=16)
        self.assertTrue(first.run_prelude())
        self.assertTrue(second.run_prelude())
        self.assertNotEqual(first.sid, second.sid)
        self.assertNotEqual(first.alice.keys.key_handle, second.alice.keys.key_handle)
        self.assertNotEqual(first.alice.private_local["own_mask"], second.alice.private_local["own_mask"])
        self.assertNotEqual(first.bob.private_local["own_mask"], second.bob.private_local["own_mask"])

    def test_18_all_42_legacy_attacks_are_migrated_to_actual_checks(self) -> None:
        outcomes = run_attack_catalog()
        self.assertEqual(len(outcomes), 42)
        self.assertEqual(len({item.name for item in outcomes}), 42)
        self.assertTrue(all(item.passed and not item.accepted and item.reason for item in outcomes))
        self.assertTrue(all(item.validation_trace for item in outcomes))

    def test_19_nine_legacy_ablations_are_mapped_without_forcing_failure(self) -> None:
        outcomes = run_ablation_catalog()
        self.assertEqual(len(outcomes), 9)
        by_name = {item.legacy_name: item for item in outcomes}
        self.assertEqual(by_name["no_mac"].migration_status, "NOT_APPLICABLE_AS_STATED")
        self.assertEqual(by_name["public_message_hash_confirmation"].migration_status, "ORIGINAL_AQD_ONLY")
        self.assertTrue(all(item.evidence and item.interpretation for item in outcomes))

    def test_20_short_tag_enumeration_calls_actual_prf_verifier(self) -> None:
        result = short_tag_exhaustive_check()
        self.assertEqual(result["candidate_count"], 256)
        self.assertEqual(result["actual_validator_calls_reaching_prf"], 256)
        self.assertEqual(result["accepted_count"], 1)
        self.assertEqual(result["reason_counts"]["authentication_tag_invalid"], 255)
        self.assertIn("not a preset probability", result["method"])

    def test_21_all_128_independent_bell_branches_recover_correctly(self) -> None:
        checked = 0
        for cluster in ("phi1", "phi2"):
            for message_a in BELL_LABELS:
                for message_b in BELL_LABELS:
                    for observed in expected_observations(cluster, message_a, message_b):
                        block = branch_fixture(cluster, message_a, message_b, observed)
                        session = IAQDSession(mode=BASIC, message_a=message_a, message_b=message_b, quantum_blocks=[block])
                        result = session.run_honest()
                        self.assertTrue(result.success)
                        self.assertEqual(result.recovered_by_alice, message_b)
                        self.assertEqual(result.recovered_by_bob, message_a)
                        checked += 1
        self.assertEqual(checked, 128)

    def test_22_event_log_has_local_before_after_evidence_without_secret_values(self) -> None:
        session = IAQDSession(mode=RELEASE, message_a="001011", message_b="110100", lambda_bits=4)
        result = session.run_honest()
        send_or_deliver = [event for event in result.event_log if event["event"] in {"RECORD_SEND", "RECORD_DELIVER_VERIFY"}]
        self.assertTrue(send_or_deliver)
        self.assertTrue(all("state_before" in event and "state_after" in event for event in send_or_deliver))
        serialized = json.dumps(result.event_log, ensure_ascii=False, sort_keys=True)
        for forbidden in (session.alice.private_local["own_mask"], session.bob.private_local["own_mask"]):
            self.assertNotIn(forbidden, serialized)
        self.assertNotIn("detection_counts\": [", serialized)

    def test_23_unknown_fields_and_wrong_lengths_do_not_partially_accept(self) -> None:
        session, raw, receiver = _ack_fixture()
        record = parse_record(raw)
        record["hdr"]["unknown"] = "x"
        before = copy.deepcopy(session.alice.snapshot())
        result = session.deliver(ce1_encode(record), receiver)
        self.assertFalse(result.accepted)
        self.assertEqual(session.alice.next_recv_seq, before["next_recv_seq"])
        self.assertEqual(session.alice.accepted_tokens, set())
        self.assertFalse(session.alice.qrecv_accepted)

    def test_24_record_headers_bind_reviewed_version_canon_mode_and_parameters(self) -> None:
        result = IAQDSession(mode=BASIC, message_a="00", message_b="11").run_honest()
        for raw in result.wire_records:
            header = parse_record(raw)["hdr"]
            self.assertEqual(header["spec_id"], SPEC_ID)
            self.assertEqual(header["canon_id"], CANON_ID)
            self.assertEqual(header["mode"], BASIC)
            self.assertEqual(len(header["params_hash"]), 64)


def release_ready_custom_leader(leader: str, message_a: str, message_b: str, lambda_bits: int) -> IAQDSession:
    for _ in range(512):
        session = IAQDSession(mode=RELEASE, message_a=message_a, message_b=message_b, lambda_bits=lambda_bits)
        if session.run_prelude() and session.first_leader() == leader:
            commit_a = session.send_commit_set(ID_A)
            commit_b = session.send_commit_set(ID_B)
            assert session.deliver(commit_a, ID_B).accepted
            assert session.deliver(commit_b, ID_A).accepted
            return session
    raise AssertionError(f"could not sample first leader {leader}")


def raw_open_from(sender_state, j: int) -> bytes:
    opening = copy.deepcopy(sender_state.private_local["own_openings"][j])
    opening["commit_set_hash"] = sender_state.public_hashes["own_commit_set_hash"]
    return _build_record(sender_state, "OPEN", opening, str(sender_state.t_q), 2 + j)


def basic_session_ready_for_decoy(**kwargs) -> IAQDSession:
    session = IAQDSession(mode=BASIC, message_a="0011", message_b="1100", **kwargs)
    assert session.send_quantum()
    ack = session.send_qrecv_ack()
    assert session.deliver(ack, ID_A).accepted
    return session


class _TestDeterministicSource:
    def __init__(self, seed: int):
        self.seed = seed
        self.counter = 0
        self.requests: list[int] = []

    def token_bytes(self, length: int) -> bytes:
        self.requests.append(length)
        output = bytearray()
        while len(output) < length:
            output.extend(
                hashlib.sha256(f"decoy-test-source:{self.seed}:{self.counter}".encode("utf-8")).digest()
            )
            self.counter += 1
        return bytes(output[:length])


class ProtocolV7RepairTests(unittest.TestCase):
    def test_25_open_sender_rotation_follows_first_and_alternates(self) -> None:
        for first in (ID_A, ID_B):
            session = release_ready_custom_leader(first, "00101101", "11010010", 2)
            peer = ID_B if first == ID_A else ID_A
            self.assertEqual(session.first_leader(), first)
            self.assertEqual(
                leader_for_block_id(session.sid, session.params_hash, session.alice.t_q, 1),
                first_leader_for(session.sid, session.params_hash, session.alice.t_q),
            )
            self.assertEqual(session.params["r"], 4)
            for j in range(1, 5):
                self.assertEqual(session.leader_for_block(j), first if j % 2 == 1 else peer)
                leader = session.leader_for_block(j)
                follower = ID_B if leader == ID_A else ID_A
                first_open = session.send_open(leader, j)
                self.assertTrue(session.deliver(first_open, follower).accepted)
                second_open = session.send_open(follower, j)
                self.assertTrue(session.deliver(second_open, leader).accepted)
            self.assertEqual((session.alice.S, session.alice.V), (8, 8))
            self.assertEqual((session.bob.S, session.bob.V), (8, 8))
            confirm_b = session.send_confirm(ID_B)
            confirm_a = session.send_confirm(ID_A)
            self.assertTrue(session.deliver(confirm_b, ID_A).accepted)
            self.assertTrue(session.deliver(confirm_a, ID_B).accepted)
            self.assertTrue(session.result().success)

    def test_26_consecutive_same_sender_open_is_rejected(self) -> None:
        for first in (ID_A, ID_B):
            session = release_ready_with_leader(first)
            follower = ID_B if first == ID_A else ID_A
            self.assertTrue(session.deliver(session.send_open(first, 1), follower).accepted)
            receiver = session._party(follower)
            before = receiver.snapshot()
            raw_next = raw_open_from(session._party(first), 2)
            result = session.deliver(raw_next, follower)
            self.assertFalse(result.accepted)
            self.assertEqual(result.reason, "opening_sender_turn_invalid")
            after = receiver.snapshot()
            self.assertEqual(after["V"], before["V"])
            self.assertEqual(after["S"], before["S"])
            self.assertEqual(after["peer_open_accepted"], before["peer_open_accepted"])
            self.assertEqual(after["next_recv_seq"], before["next_recv_seq"])
            self.assertTrue(after["terminated"])
            self.assertNotIn(2, receiver.peer_open_accepted)
            self.assertEqual(len(receiver.peer_mask_bits), int(session.params["release_lengths"][0]))

    def test_27_wrong_initial_sender_open_is_rejected(self) -> None:
        for first in (ID_A, ID_B):
            session = release_ready_with_leader(first)
            follower = ID_B if first == ID_A else ID_A
            receiver = session._party(first)
            raw_early = raw_open_from(session._party(follower), 1)
            before = receiver.snapshot()
            result = session.deliver(raw_early, first)
            self.assertFalse(result.accepted)
            self.assertEqual(result.reason, "opening_sender_turn_invalid")
            after = receiver.snapshot()
            self.assertEqual(after["V"], before["V"])
            self.assertEqual(after["S"], before["S"])
            self.assertEqual(after["peer_open_accepted"], before["peer_open_accepted"])
            self.assertEqual(after["next_recv_seq"], before["next_recv_seq"])
            self.assertTrue(after["terminated"])
            self.assertFalse(after["completed"])

    def test_28_out_of_turn_open_never_updates_recovery_or_release_state(self) -> None:
        session = release_ready_with_leader(ID_A)
        follower = ID_B
        receiver = session.alice
        self.assertEqual(session.leader_for_block(1), ID_A)
        before_commit_indices = sorted(receiver.peer_commit_set)
        raw_early = raw_open_from(session._party(follower), 1)
        result = session.deliver(raw_early, ID_A)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "opening_sender_turn_invalid")
        self.assertEqual((receiver.S, receiver.V), (0, 0))
        self.assertEqual(receiver.peer_open_accepted, set())
        self.assertEqual(receiver.own_open_sent, set())
        self.assertEqual(receiver.peer_mask_bits, "")
        self.assertIsNone(receiver.recovered_peer_message)
        self.assertEqual(receiver.next_recv_seq, 3)
        self.assertEqual(sorted(receiver.peer_commit_set), before_commit_indices)
        self.assertTrue(receiver.terminated)

    def test_29_kdf_key_bits_controls_fixed_purpose_key_lengths(self) -> None:
        master = hashlib.sha256(b"repair-kdf-master").digest()
        sid = "repair-kdf-sid"
        for key_bits, expected_bytes in ((128, 16), (256, 32)):
            keys = derive_local_keys(master, sid, 10, key_bits=key_bits)
            for name in ("ack", "dist", "mac_a", "mac_b", "conf_a", "conf_b"):
                self.assertEqual(len(getattr(keys, name)), expected_bytes)
            self.assertEqual(keys.otp_valid_bits, 10)
            self.assertEqual(len(keys.otp_a), 2)
            self.assertEqual(len(keys.otp_b), 2)
        keys_128 = derive_local_keys(master, sid, 8, key_bits=128)
        keys_256 = derive_local_keys(master, sid, 8, key_bits=256)
        self.assertEqual(keys_128.ack, keys_256.ack[:16])
        self.assertEqual(keys_128.otp_a, keys_256.otp_a)
        session = IAQDSession(mode=BASIC, message_a="0011", message_b="1100", key_bits=128)
        result = session.run_honest()
        self.assertTrue(result.success)
        self.assertEqual(session.params["key_bits"], 128)
        for name in ("ack", "dist", "mac_a", "mac_b", "conf_a", "conf_b"):
            self.assertEqual(len(getattr(session.alice.keys, name)), 16)
            self.assertEqual(len(getattr(session.bob.keys, name)), 16)

    def test_30_kdf_rejects_invalid_key_bits_parameters(self) -> None:
        master = hashlib.sha256(b"repair-invalid-kdf").digest()
        for invalid in (0, -8, 7, 130, 255, True, False, 256.0, "256", None):
            with self.assertRaises(ValueError):
                derive_local_keys(master, "sid", 8, key_bits=invalid)
        for invalid_message_bits in (0, -2, 3, True):
            with self.assertRaises(ValueError):
                derive_local_keys(master, "sid", invalid_message_bits)
        for invalid in (0, -8, 12, 255):
            with self.assertRaises(ValueError):
                pv7.make_params(
                    mode=BASIC,
                    n=2,
                    ell=4,
                    lambda_bits=None,
                    qber_threshold_num=11,
                    qber_threshold_den=100,
                    key_bits=invalid,
                )
        valid_params = pv7.make_params(
            mode=BASIC,
            n=2,
            ell=4,
            lambda_bits=None,
            qber_threshold_num=11,
            qber_threshold_den=100,
            key_bits=128,
        )
        self.assertEqual(valid_params["key_bits"], 128)

    def test_31_kdf_binds_context_label_and_counter_mode(self) -> None:
        master = hashlib.sha256(b"repair-kdf-binding").digest()
        sid_a, sid_b = "repair-sid-a", "repair-sid-b"
        keys_a = derive_local_keys(master, sid_a, 16)
        keys_a_again = derive_local_keys(master, sid_a, 16)
        keys_b = derive_local_keys(master, sid_b, 16)
        fields = ("ack", "dist", "mac_a", "mac_b", "conf_a", "conf_b", "otp_a", "otp_b")
        for name in fields:
            self.assertEqual(getattr(keys_a, name), getattr(keys_a_again, name))
            self.assertNotEqual(getattr(keys_a, name), getattr(keys_b, name))
        values = [getattr(keys_a, name) for name in fields]
        self.assertEqual(len(set(values)), len(values))
        keys_explicit_256 = derive_local_keys(master, sid_a, 16, key_bits=256)
        for name in fields:
            self.assertEqual(getattr(keys_a, name), getattr(keys_explicit_256, name))
        self.assertNotEqual(_expand(master, sid_a, "K_ack", 32), _expand(master, sid_a, "K_dist", 32))
        expected = b""
        for counter in (1, 2, 3):
            expected += pv7.hmac.new(
                master,
                ce1_encode(["IAQD-KDF", sid_a, "K_long", counter]),
                hashlib.sha256,
            ).digest()
        self.assertEqual(_expand(master, sid_a, "K_long", 70), expected[:70])

    def test_32_otp_valid_bits_equal_2n_and_odd_n_boundaries(self) -> None:
        master = hashlib.sha256(b"repair-otp-master").digest()
        for n in (1, 2, 3, 5, 17):
            message_bits = 2 * n
            keys = derive_local_keys(master, "repair-otp-sid", message_bits)
            self.assertEqual(keys.otp_valid_bits, 2 * n)
            self.assertEqual(len(keys.otp_a), max(1, (message_bits + 7) // 8))
            for sender in (ID_A, ID_B):
                bits = keys.otp_bits_for(sender, 2 * n)
                self.assertEqual(len(bits), 2 * n)
                self.assertEqual(bits, _key_bits(keys.otp_for(sender), 2 * n))
        keys6 = derive_local_keys(master, "repair-otp-odd-3", 6)
        original_bits = keys6.otp_bits_for(ID_A, 6)
        original_byte = keys6.otp_a[0]
        keys6.otp_a = bytes([0b11000000 | (original_byte & 0b00111111)])
        self.assertEqual(keys6.otp_bits_for(ID_A, 6), original_bits)
        keys6.otp_a = bytes([original_byte ^ 0b00100000])
        self.assertNotEqual(keys6.otp_bits_for(ID_A, 6), original_bits)
        keys10 = derive_local_keys(master, "repair-otp-odd-5", 10)
        original_bits10 = keys10.otp_bits_for(ID_A, 10)
        keys10.otp_a = bytes([keys10.otp_a[0] | 0xFC]) + keys10.otp_a[1:]
        self.assertEqual(keys10.otp_bits_for(ID_A, 10), original_bits10)
        keys10.otp_a = keys10.otp_a[:1] + bytes([keys10.otp_a[1] ^ 0x01])
        self.assertNotEqual(keys10.otp_bits_for(ID_A, 10), original_bits10)
        for message_a, message_b in (("001101", "110010"), ("0011010110", "1100101001")):
            session = IAQDSession(mode=BASIC, message_a=message_a, message_b=message_b)
            result = session.run_honest()
            self.assertTrue(result.success)
            self.assertEqual(result.recovered_by_alice, message_b)
            self.assertEqual(result.recovered_by_bob, message_a)
            self.assertEqual(session.alice.keys.otp_valid_bits, len(message_a))
            self.assertEqual(len(session.alice.keys.otp_bits_for(ID_B, len(message_a))), len(message_a))
            self.assertEqual(len(session.bob.keys.otp_bits_for(ID_A, len(message_b))), len(message_b))

    def test_33_otp_bits_rejects_logical_or_storage_mismatch(self) -> None:
        master = hashlib.sha256(b"repair-otp-mismatch").digest()
        keys = derive_local_keys(master, "repair-otp-mismatch-sid", 10)
        with self.assertRaises(ValueError):
            keys.otp_bits_for(ID_A, 8)
        with self.assertRaises(ValueError):
            keys.otp_bits_for(ID_A, 12)
        with self.assertRaises(ValueError):
            keys.otp_bits_for(ID_A, 0)
        with self.assertRaises(ValueError):
            keys.otp_bits_for(ID_A, True)
        keys.otp_a = keys.otp_a[:-1]
        with self.assertRaises(ValueError):
            keys.otp_bits_for(ID_A, 10)

    def test_34_decoy_production_path_uses_csprng_not_64_bit_seed(self) -> None:
        class _Spy:
            def __init__(self):
                self.token_bytes_calls = 0

            def token_bytes(self, length: int) -> bytes:
                self.token_bytes_calls += 1
                return pysecrets.token_bytes(length)

            def token_hex(self, length: int | None = None) -> str:
                return pysecrets.token_hex(length)

        spy = _Spy()
        previous = pv7.secrets
        try:
            pv7.secrets = spy
            session = basic_session_ready_for_decoy()
            before = spy.token_bytes_calls
            raw = session.send_decoy_info()
            self.assertGreater(spy.token_bytes_calls, before)
            self.assertTrue(complete_decoy_disclosure_is_valid(parse_record(raw)["payload"]["D_decoy"], 2, 4))
        finally:
            pv7.secrets = previous

        class _ProbeError(RuntimeError):
            pass

        class _Probe:
            def token_bytes(self, length: int) -> bytes:
                raise _ProbeError("csprng_token_bytes_called")

        session = basic_session_ready_for_decoy()
        previous = pv7.secrets
        try:
            pv7.secrets = _Probe()
            with self.assertRaises(_ProbeError):
                session.send_decoy_info()
        finally:
            pv7.secrets = previous

    def test_35_decoy_production_outputs_vary_and_keep_v6_encoding_format(self) -> None:
        first = basic_session_ready_for_decoy()
        second = basic_session_ready_for_decoy()
        self.assertIsInstance(first.decoy_random_source, _SystemDecoyRandomSource)
        first_payload = parse_record(first.send_decoy_info())["payload"]
        second_payload = parse_record(second.send_decoy_info())["payload"]
        self.assertNotEqual(first_payload["D_decoy"], second_payload["D_decoy"])
        disclosure = first_payload["D_decoy"]
        self.assertEqual(first_payload["decoy_count"], 2 * 4)
        self.assertTrue(complete_decoy_disclosure_is_valid(disclosure, 2, 4))
        reference = build_complete_decoy_disclosure(12345, 2, 4)
        self.assertEqual(set(disclosure), set(reference))
        for name, reference_entry in reference.items():
            entry = disclosure[name]
            self.assertEqual(set(entry), set(reference_entry))
            self.assertEqual(entry["length"], 4)
            self.assertEqual(entry["element_type"], reference_entry["element_type"])
            self.assertEqual(len(entry["values"]), 4)
            if name.startswith("positions_"):
                self.assertEqual(len(set(entry["values"])), 4)
                self.assertTrue(all(isinstance(value, int) and 0 <= value < 6 for value in entry["values"]))
            elif name.startswith("bases_"):
                self.assertTrue(all(value in {"Z", "X"} for value in entry["values"]))
            else:
                self.assertTrue(all(value in {0, 1} for value in entry["values"]))
        event_text = json.dumps(first.event_log, ensure_ascii=False, sort_keys=True)
        self.assertNotIn("D_decoy", event_text)
        self.assertNotIn("positions_S3", event_text)

    def test_36_decoy_deterministic_source_requires_explicit_injection(self) -> None:
        def run(seed: int):
            source = _TestDeterministicSource(seed)
            session = basic_session_ready_for_decoy(decoy_random_source=source)
            payload = parse_record(session.send_decoy_info())["payload"]
            return payload, source

        payload_one, source_one = run(7)
        payload_two, source_two = run(7)
        payload_three, _ = run(8)
        self.assertEqual(payload_one["D_decoy"], payload_two["D_decoy"])
        self.assertNotEqual(payload_one["D_decoy"], payload_three["D_decoy"])
        self.assertEqual(payload_one["decoy_count"], payload_two["decoy_count"])
        self.assertTrue(source_one.requests)
        self.assertGreater(source_one.counter, 0)
        for bad_source in (7, "fixed-seed", b"seed"):
            with self.assertRaises(ValueError):
                IAQDSession(
                    mode=BASIC,
                    message_a="0011",
                    message_b="1100",
                    decoy_random_source=bad_source,
                )
        source_high = _TestDeterministicSource(1)
        source_low = _TestDeterministicSource(1)
        self.assertEqual(_decoy_random_bits(source_high, 5), _decoy_random_bits(source_low, 5))
        self.assertEqual(len(_decoy_random_bits(source_low, 5)), 5)

        class _FixedBytes:
            def __init__(self, raw: bytes):
                self.raw = raw
                self.requests: list[int] = []

            def token_bytes(self, length: int) -> bytes:
                self.requests.append(length)
                return self.raw[:length]

        padded_ones = _FixedBytes(b"\xff")
        padded_low = _FixedBytes(b"\x1f")
        self.assertEqual(_decoy_random_bits(padded_ones, 5), "11111")
        self.assertEqual(_decoy_random_bits(padded_low, 5), "11111")
        self.assertEqual(padded_ones.requests, [1])
        built = build_decoy_disclosure_from_source(_TestDeterministicSource(9), 3, 5)
        self.assertTrue(complete_decoy_disclosure_is_valid(built, 3, 5))

    def test_37_no_otp_or_key_material_in_logs_snapshots_json_csv_repr_trace_or_errors(self) -> None:
        session = IAQDSession(mode=BASIC, message_a="0011", message_b="1100")
        result = session.run_honest()
        self.assertTrue(result.success)
        self.assertNotIn("master", session.__dict__)
        real_fixed_hex = [
            getattr(session.alice.keys, name).hex()
            for name in ("ack", "dist", "mac_a", "mac_b", "conf_a", "conf_b")
        ]
        self.assertTrue(all(len(value) == 64 for value in real_fixed_hex))
        markers = [
            b"CANARY-SECRET-OTP-A-9f3c2b1a7d4e6c8f",
            b"CANARY-SECRET-OTP-B-18ab34cd56ef7091",
            b"CANARY-SECRET-ACK-3d9f1c2b7a4e6f80",
            b"CANARY-SECRET-DIST-4e8a2c1b9d7f3051",
            b"CANARY-SECRET-MAC-A-6c1e9f3a2b4d7051",
            b"CANARY-SECRET-MAC-B-7d2f8c4b1a3e6095",
            b"CANARY-SECRET-CONF-A-8e3a1d5c2b4f7091",
            b"CANARY-SECRET-CONF-B-9f4b2e6d3c5a8012",
            b"CANARY-SECRET-MASTER-10a2b3c4d5e6f708",
        ]
        key_names = ("ack", "dist", "mac_a", "mac_b", "conf_a", "conf_b", "otp_a", "otp_b")
        for name, marker in zip(key_names, markers):
            setattr(session.alice.keys, name, marker)
        session.alice.private_local["own_message"] = markers[0].decode("ascii")
        session.alice.private_local["own_mask"] = markers[1].decode("ascii")
        session.alice.private_local["own_openings"] = {
            1: {"j": 1, "u_j": 4, "chunk": markers[2].decode("ascii"), "salt": markers[3].hex()}
        }
        session.alice.recovered_peer_message = markers[4].decode("ascii")
        session.alice.peer_mask_bits = markers[5].decode("ascii")
        session.alice.quantum_view = {
            "shared_M_own": markers[6].decode("ascii"),
            "shared_M_peer": markers[7].decode("ascii"),
            "tilde_own": markers[8].decode("ascii"),
        }
        session.local_timeout(ID_A, "LEAK_CANARY_CHECK")
        snapshot = session.alice.snapshot()
        csv_buffer = io.StringIO()
        writer = csv.DictWriter(csv_buffer, fieldnames=list(snapshot))
        writer.writeheader()
        writer.writerow(snapshot)
        wire_blob = b"".join(result.wire_records)
        text_haystacks = {
            "event_log": json.dumps(session.event_log, ensure_ascii=False, sort_keys=True),
            "result_alice_state": json.dumps(result.alice_state, ensure_ascii=False, sort_keys=True),
            "snapshot_json": json.dumps(snapshot, ensure_ascii=False, sort_keys=True),
            "state_json_alice": state_json(session.alice),
            "state_json_bob": state_json(session.bob),
            "metrics": json.dumps(result.metrics, ensure_ascii=False, sort_keys=True),
            "csv": csv_buffer.getvalue(),
            "repr_alice": repr(session.alice),
            "repr_alice_keys": repr(session.alice.keys),
            "str_bob_keys": str(session.bob.keys),
            "wire_hex": wire_blob.hex(),
        }
        for name, text in text_haystacks.items():
            for marker in markers:
                self.assertNotIn(marker.decode("ascii"), text, f"ascii marker leaked into {name}")
                self.assertNotIn(marker.hex(), text, f"hex marker leaked into {name}")
            for secret_hex in real_fixed_hex:
                self.assertNotIn(secret_hex, text, f"real key hex leaked into {name}")
        for marker in markers:
            self.assertNotIn(marker, wire_blob)

        bad = IAQDSession(mode=BASIC, message_a="0011", message_b="1100")
        bad.send_quantum()
        ack = bad.send_qrecv_ack()
        bad.alice.keys.ack = markers[2]
        failed = bad.deliver(ack, ID_A)
        self.assertFalse(failed.accepted)
        self.assertEqual(failed.reason, "authentication_tag_invalid")
        failure_haystacks = (failed.reason, json.dumps(failed.trace), repr(failed))
        for text in failure_haystacks:
            for marker in markers:
                self.assertNotIn(marker.decode("ascii"), text)
                self.assertNotIn(marker.hex(), text)

        fresh = IAQDSession(mode=BASIC, message_a="0011", message_b="1100")
        fresh.alice.keys.otp_a = markers[0]
        fresh.alice.private_local["own_message"] = markers[1].decode("ascii")
        with self.assertRaises(ProtocolViolation) as caught:
            fresh.send_confirm(ID_A)
        error_haystacks = (
            str(caught.exception),
            repr(caught.exception),
            str(getattr(caught.exception, "reason", "")),
            state_json(fresh.alice),
            json.dumps(fresh.event_log, ensure_ascii=False, sort_keys=True),
        )
        for text in error_haystacks:
            for marker in markers:
                self.assertNotIn(marker.decode("ascii"), text)
                self.assertNotIn(marker.hex(), text)

    def test_38_confirm_requires_ordered_prior_recovery_and_is_not_buffered(self) -> None:
        session, raw, receiver = _confirm_fixture()
        bob = session.bob
        self.assertEqual(receiver, ID_B)
        bob.recovered_peer_message = None
        before = bob.snapshot()
        result = session.deliver(raw, receiver)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "confirmation_before_recovery")
        self.assertTrue(bob.terminated)
        self.assertFalse(bob.completed)
        self.assertFalse(bob.peer_confirm_accepted)
        self.assertEqual(bob.next_recv_seq, before["next_recv_seq"])
        self.assertEqual(bob.phase, "TERMINATED")
        bob.recovered_peer_message = "late-recovery-not-buffered"
        retry = session.deliver(raw, receiver)
        self.assertFalse(retry.accepted)
        self.assertEqual(retry.reason, "session_already_terminated")


if __name__ == "__main__":
    unittest.main(verbosity=2)
