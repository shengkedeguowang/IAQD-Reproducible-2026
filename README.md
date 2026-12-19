# IAQD Core Analysis

This cleaned package retains only the material needed to study:

- the AQD protocol and its security weaknesses;
- the IAQD protocol improvement and its authenticated transcript;
- security analysis, attack regression, quantum simulation, and finite-state
  model checking; and
- quantum, classical-communication, authentication, and round-resource
  accounting.

Removed material includes duplicated source inputs, the original manuscript
attachments and PDF, patch/review material, audit histories, change logs,
failure logs, report snapshots, checksums that only described those artifacts,
and duplicate LaTeX copies. The retained manuscript source is `paper/main.tex`
together with `paper/references.bib`, `paper/generated/` and `paper/figures/`.
The journal's class/style files, the Wiley/ORCID logos, and the figure-source
driver scripts are not redistributed here; compile within the AQT template.

## Retained layout

- `paper/` — revised manuscript LaTeX source, bibliography, generated numbers
  and resource table, and the three figure PDFs.
- `src/` — AQD and IAQD protocol, quantum-core, security, and resource code.
- `experiments/` — fixed-parameter drivers for the retained analyses.
- `prism/` and `tools/` — DTMC/MDP models and PRISM runner.
- `tests/` — semantic and attack-regression tests.
- `results/` — raw and derived outputs for the retained analyses.
- `scripts/quick_check.ps1` — read-only reference-data and V7 semantic check.

## Relation to the submitted version (V7 executor repair)

The revised manuscript (Sections 4.1, 4.2, 4.4 and 5.5) documents a repair of
the V7 reference executor. The shipped `src/protocol_v7.py` is the repaired
version (SHA-256 `4C7AB33F8BB9E5413289AD0F23DE7274A5DD0038A89FA976300AD035E95AE313`);
the pre-repair executor that produced the archived September 2026 release
experiments has SHA-256 `BB2378E19F4C17A81610DCDFF10F935A9D20A2404092A5A48A01E4F1E4E185BE`.
The repair consists of five changes, all covered by `tests/test_protocol_v7.py`
(24 existing tests plus 14 `ProtocolV7RepairTests`, 38 passing):

| Repair (manuscript location) | Implementation | Regression tests |
|---|---|---|
| Receiver rejects an `OPEN` that is not sent by the prescribed party for that block (§4.4) | `validate_record` OPEN branch: sender-turn check `opening_sender_turn_invalid` before any state update; `first_leader_for` / `leader_for_block_id` | `test_25`–`test_28` |
| `key_bits` (positive multiple of 8) controls the six fixed-purpose keys (§4.1) | `make_params(..., key_bits=256)`, `derive_local_keys(..., key_bits=256)`, `_fixed_key_bytes`, `validate_params` | `test_29`–`test_31` |
| Logical OTP length `2n` separated from its `ceil(2n/8)`-byte storage; padding never enters XOR (§4.1) | `LocalKeys.otp_valid_bits`, `LocalKeys.otp_bits_for`, `_key_bits` | `test_32`–`test_33` |
| Decoy disclosure sampled directly from the OS CSPRNG, not expanded from a 64-bit seed (§4.2) | `_SystemDecoyRandomSource`, rejection-sampled Fisher–Yates, `build_decoy_disclosure_from_source`; deterministic sources only when explicitly injected for tests | `test_34`–`test_36` |
| Secret material kept out of repr, logs, snapshots, JSON/CSV exports, traces and errors (§4.1) | `LocalKeys` secret fields use `field(repr=False)`; canary coverage in the test suite | `test_37` |

A premature `CONFIRM` is rejected (`confirmation_before_recovery`) and
terminates the local session; it is not buffered (§4.3, §5.5.3, `test_38`).
There is still no pending queue for arbitrary asynchronous arrival.

Archive boundaries:

- `results/derived/step05_protocol_v7/` is the regression snapshot regenerated
  with the repaired executor: 38 tests pass, the same 42/42 attack cases are
  rejected with the same reasons, and the same boundary behaviours are
  observed. Only `tests_run`, the random 8-bit accepted confirmation tag and
  per-run nonces/event logs differ from the September snapshot.
- `results/raw/experiment_release_v7_20260905T203845_CST/`,
  `results/derived/experiment_release_v7_20260905T203845_CST/` and the PRISM
  results are the archived September 2026 set, generated with the pre-repair
  executor. `experiments/experiment_manifest_release_v7.yaml` records that
  pre-repair executor hash (`executor_sha256`), matching
  `results/derived/experiment_release_v7_20260905T203845_CST/f_release_prism_manifest_audit_release_v7.csv`.
  Rerunning `experiments/run_dfg_release_v7.py` with the current executor
  therefore reports `invalidated_pending_rerun` by design; treat any fresh run
  as a new experiment rather than a reuse of the archived one.

## V7 execution boundaries

- **Ordered processing only.** `src/protocol_v7.py` has no pending queue. A
  record must arrive in the prescribed sequence order; a `CONFIRM` that
  arrives before the receiver has completed its prior transcript steps and
  local recovery is rejected and terminates that local session rather than
  being buffered. FIFO delivery is an ordering premise, not support for
  arbitrary asynchronous arrival.
- **OPEN sender turn.** Block `j` has one leader according to the public
  `leader_for_block(1)` value (`FIRST`: Alice or Bob) and alternates every
  block, matching `prism/iaqd_release_protocol_v7.nm`. Receiving validation
  rejects an `OPEN` whose sender is not the prescribed sender for that local
  turn; rejected records do not change `V`, accepted indices or release
  progress.
- **KDF and OTP lengths.** `key_bits` (positive multiple of 8) controls the
  six fixed-purpose keys (`ack`, `dist`, `mac_a`, `mac_b`, `conf_a`, `conf_b`);
  the default 256 keeps the previous derivation. OTP storage is
  `ceil(2n/8)` bytes but the logical OTP length is exactly `2n` bits and
  padding bits never enter XOR. Extension length is not additional independent
  entropy; the ideal session master remains a 256-bit test fixture.
- **Decoy randomness.** Decoy disclosures are generated directly from the
  operating-system CSPRNG through `secrets` (no 64-bit seed expands the whole
  sequence). Deterministic random sources are only accepted when a caller
  explicitly passes a source object for tests.
- **Secret output.** Snapshots, event logs, CSV/JSON exports, validation traces
  and repr output do not include session masters, OTP bit streams or derived
  key bytes.
- **Not claimed.** There is no real key-exchange protocol, no reliable
  physical zeroization of Python `bytes`, and no security proof for HMAC,
  MAC, PRF, commitment hiding/binding or quantum resistance. The V6 legacy
  source/CSV under `src/run_e4_v6.py` and
  `results/raw/e4_basic_end_to_end_128_branches_v6.csv` still contain frozen
  OTP hex fields for historical reproducibility; they are legacy artifacts
  and are not repaired or regenerated here.

## Requirements and check

The reference environment uses Python 3.12, Qiskit 2.5.2, Qiskit Aer 0.17.2,
and PRISM 4.10.1. Python dependencies are pinned in `requirements.txt`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.\scripts\quick_check.ps1
```

`python -m pytest` by default runs only the maintained V7 suite
(`tests/test_protocol_v7.py`, 38 tests). The legacy `tests/test_v6_semantics.py`
suite is kept for reference but is not run by default: 41 tests pass and 24
require archived V6 deliverables (counterexample JSONs, provenance reports and
the original `outputs/` layout) that were not included in this clean package.

Install PRISM separately if you need to rerun the finite-state models. The
stored result data are preserved; full experiment drivers may regenerate
outputs, so run them in a disposable working copy.
