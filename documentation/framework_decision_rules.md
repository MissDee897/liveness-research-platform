# Conceptual framework decision rules

This is a research scenario module, not a production banking system. It does
not perform a second biometric check, prove video provenance, or change the
experiment validity and approval gates.

## Layers and rule table

1. **Virtual-camera/source check:** compares a recorded friendly name when one
   exists. A name match is a name-based check only, not proof of provenance.
   File-based experiment results do not contain a verified camera friendly
   name.
2. **Passive rPPG:** reports `LIVE`, `INCONCLUSIVE`, or `ERROR`. It never
   classifies a video as `FAKE`.
3. **Secondary verification:** a stub that represents "an additional factor
   is required." No biometric is collected or evaluated.

| Source name match | rPPG outcome | Secondary-verification interpretation | Final decision |
|---|---|---|---|
| Either | `ERROR` | Required; the stub does not perform it | `STEP_UP` |
| Either | `INCONCLUSIVE` | Required; the stub does not perform it | `STEP_UP` |
| No | `LIVE` | Not required | `ACCEPT` |
| Yes | `LIVE` | Scenario assumes the additional factor stops the attacker | `REJECT` |
| Yes | `LIVE` | Required but unresolved by the stub, including an assumed unsuccessful step-up | `STEP_UP` |

The `REJECT` row is a scenario rule, not a measured result. The decision
function defaults to `STEP_UP` for a source-name match because the stub cannot
establish that a factor succeeded. It returns `REJECT` only when a caller
explicitly supplies the scenario value `step_up_stopped=true`.

## What-if analysis

The API accepts exactly one experiment ID or batch ID. It obtains result rows
only through the existing single-experiment or batch validity and review
gates. Batch children must pass the existing batch gate; this module does not
weaken or replace it.

The analysis is scenario arithmetic, not measured framework performance:

- `virtual_camera_detection_rate` (default `0.8`) is the assumed fraction of
  FAKE videos that were rPPG `LIVE`/BYPASS rows for which Layer 1 flags a
  source.
- `virtual_camera_false_positive_rate` (default `0.05`) is the assumed
  fraction of REAL `LIVE` rows for which Layer 1 incorrectly triggers a
  step-up. These are assumption inputs, not measured error rates.
- `step_up_attack_stop_rate` (default `0.8`) is the assumed fraction of
  source-flagged FAKE rPPG bypasses rejected by the additional factor. The
  remaining flagged cases stay at `STEP_UP`; this stub does not actually
  evaluate an additional factor.

For `n` FAKE rPPG bypasses, assumed source-flag rate `d`, and assumed
step-up stop rate `s`, expected counts are `n*d` source-flagged, `n*d*s`
rejected, `n*d*(1-s)` still at step-up, and `n*(1-d)` accepted after the
source check. The expected number of unnecessary REAL step-ups is the number
of REAL `LIVE` rows times the assumed false-positive rate. REAL inconclusive
and error rows are counted separately as requiring step-up, not as unnecessary
step-ups. ERROR and unsupported/NULL outcomes remain explicit and are never
counted as LIVE.

The response echoes all assumptions and reports expected counts (which may be
fractional). File-based experiments have no verified camera friendly name, so
the source-check rates are explicitly adjustable assumptions. A missing or
weak signal is not proof of synthetic origin.
