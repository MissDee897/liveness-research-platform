"""Conceptual, non-production decision rules and approved-evidence what-if analysis."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional


DEFAULT_ASSUMPTIONS = {
    'virtual_camera_detection_rate': 0.8,
    'virtual_camera_false_positive_rate': 0.05,
    'step_up_attack_stop_rate': 0.8,
}

# LIVE with a matching source requires step-up; only an assumed successful
# step-up rejects. INCONCLUSIVE and ERROR always require step-up.
RULE_TABLE = [
    {
        'source_name_match': 'either',
        'rppg_outcome': 'ERROR',
        'secondary_verification': 'required; stub does not perform it',
        'final_decision': 'STEP_UP',
    },
    {
        'source_name_match': 'either',
        'rppg_outcome': 'INCONCLUSIVE',
        'secondary_verification': 'required; stub does not perform it',
        'final_decision': 'STEP_UP',
    },
    {
        'source_name_match': False,
        'rppg_outcome': 'LIVE',
        'secondary_verification': 'not required',
        'final_decision': 'ACCEPT',
    },
    {
        'source_name_match': True,
        'rppg_outcome': 'LIVE',
        'secondary_verification': 'assumed to stop the attacker',
        'final_decision': 'REJECT',
    },
    {
        'source_name_match': True,
        'rppg_outcome': 'LIVE',
        'secondary_verification': 'required; not resolved by the stub',
        'final_decision': 'STEP_UP',
    },
]

_VALID_OUTCOMES = {'LIVE', 'INCONCLUSIVE', 'ERROR'}


class EvidenceNotApprovedError(ValueError):
    """Raised when an evidence source fails the existing analysis/review gates."""


def validate_assumptions(assumptions: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    if assumptions is None:
        assumptions = {}
    if not isinstance(assumptions, dict):
        raise ValueError('assumptions must be an object')

    validated = dict(DEFAULT_ASSUMPTIONS)
    for name in DEFAULT_ASSUMPTIONS:
        if name not in assumptions:
            continue
        value = assumptions[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'{name} must be a number from 0 to 1')
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{name} must be a finite number from 0 to 1')
        validated[name] = value
    unknown = set(assumptions) - set(DEFAULT_ASSUMPTIONS)
    if unknown:
        raise ValueError('Unknown assumption(s): ' + ', '.join(sorted(unknown)))
    return validated


def evaluate_decision(
    virtual_camera_name_match: bool,
    detector_outcome: str,
    *,
    step_up_stopped: Optional[bool] = None,
) -> Dict[str, Any]:
    """Apply the conceptual rule table; the secondary-factor step is only a stub."""
    if not isinstance(virtual_camera_name_match, bool):
        raise ValueError('virtual_camera_name_match must be a boolean')
    if not isinstance(detector_outcome, str) or detector_outcome not in _VALID_OUTCOMES:
        raise ValueError('detector_outcome must be LIVE, INCONCLUSIVE, or ERROR')
    if step_up_stopped is not None and not isinstance(step_up_stopped, bool):
        raise ValueError('step_up_stopped must be a boolean or None')

    if detector_outcome in ('ERROR', 'INCONCLUSIVE'):
        return {
            'layer_1_source_name_match': virtual_camera_name_match,
            'layer_2_rppg_outcome': detector_outcome,
            'layer_3_secondary_verification': 'required; stub only',
            'final_decision': 'STEP_UP',
        }

    if not virtual_camera_name_match:
        return {
            'layer_1_source_name_match': False,
            'layer_2_rppg_outcome': 'LIVE',
            'layer_3_secondary_verification': 'not required',
            'final_decision': 'ACCEPT',
        }
    if step_up_stopped is True:
        return {
            'layer_1_source_name_match': True,
            'layer_2_rppg_outcome': 'LIVE',
            'layer_3_secondary_verification': 'assumed to stop attacker; stub only',
            'final_decision': 'REJECT',
        }
    return {
        'layer_1_source_name_match': True,
        'layer_2_rppg_outcome': 'LIVE',
        'layer_3_secondary_verification': 'required; stub only',
        'final_decision': 'STEP_UP',
    }


def _class_label(result: Dict[str, Any]) -> Optional[str]:
    label = str(result.get('true_class') or result.get('class') or '').strip().upper()
    if label == 'TRUE':
        return 'REAL'
    return label if label in ('REAL', 'FAKE') else None


def _detector_outcome(result: Dict[str, Any]) -> Optional[str]:
    outcome = result.get('detector_outcome')
    if not isinstance(outcome, str) or outcome not in _VALID_OUTCOMES:
        outcome = result.get('prediction')
    if not isinstance(outcome, str) or outcome not in _VALID_OUTCOMES:
        attack_outcome = result.get('attack_outcome')
        if attack_outcome in ('BYPASS', 'ACCEPTED'):
            outcome = 'LIVE'
        elif attack_outcome in ('INCONCLUSIVE', 'ERROR'):
            outcome = attack_outcome
    return outcome if outcome in _VALID_OUTCOMES else None


def _expected_count(value: float) -> float:
    return round(float(value), 2)


def _condition_summary(
    condition: Dict[str, Any],
    assumptions: Dict[str, float],
) -> Dict[str, Any]:
    rows = condition.get('results') or []
    counts = {
        'fake_total': 0,
        'fake_bypass_rppg': 0,
        'fake_inconclusive_rppg': 0,
        'fake_errors': 0,
        'real_total': 0,
        'real_live': 0,
        'real_inconclusive_rppg': 0,
        'real_errors': 0,
        'unsupported_rows': 0,
    }
    for row in rows:
        class_label = _class_label(row)
        outcome = _detector_outcome(row)
        if class_label not in ('REAL', 'FAKE'):
            counts['unsupported_rows'] += 1
            continue
        counts[f'{class_label.lower()}_total'] += 1
        if outcome is None:
            counts['unsupported_rows'] += 1
        elif outcome == 'ERROR':
            counts[f'{class_label.lower()}_errors'] += 1
        elif outcome == 'INCONCLUSIVE':
            counts[f'{class_label.lower()}_inconclusive_rppg'] += 1
        elif class_label == 'FAKE':
            counts['fake_bypass_rppg'] += 1
        else:
            counts['real_live'] += 1

    fake_bypass = counts['fake_bypass_rppg']
    source_flagged = fake_bypass * assumptions['virtual_camera_detection_rate']
    rejected = source_flagged * assumptions['step_up_attack_stop_rate']
    stepped_up = source_flagged - rejected
    real_unnecessary_step_up = (
        counts['real_live'] * assumptions['virtual_camera_false_positive_rate']
    )
    return {
        'condition_id': condition['condition_id'],
        'device_profile': condition.get('device_profile'),
        'lighting_condition': condition.get('lighting_condition'),
        'detector_configuration': condition.get('detector_configuration'),
        'baseline_counts': counts,
        'scenario_counts': {
            'fake_bypass_flagged_by_source_check_expected': _expected_count(source_flagged),
            'fake_bypass_rejected_after_step_up_expected': _expected_count(rejected),
            'fake_bypass_stepped_up_expected': _expected_count(stepped_up),
            'fake_bypass_accepted_after_source_check_expected': _expected_count(
                fake_bypass - source_flagged
            ),
            'real_unnecessarily_stepped_up_expected': _expected_count(
                real_unnecessary_step_up
            ),
            'real_inconclusive_or_error_routed_to_step_up': (
                counts['real_inconclusive_rppg'] + counts['real_errors']
            ),
        },
    }


def _analyze_conditions(
    conditions: Iterable[Dict[str, Any]],
    assumptions: Dict[str, float],
    source: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        'analysis_type': 'Scenario analysis - not measured performance',
        'source': source,
        'assumptions': {
            **assumptions,
            'assumption_status': 'explicit, user-adjustable scenario assumptions',
            'file_based_source_check': (
                'File-based experiment results contain no verified camera friendly name; '
                'the source-check rates are assumptions.'
            ),
            'secondary_verification': (
                'Stub only: no additional biometric is collected or evaluated.'
            ),
            'step_up_attack_stop_rate_interpretation': (
                'Assumed fraction of source-flagged FAKE rPPG bypasses rejected; '
                'the remaining flagged cases stay at STEP_UP.'
            ),
        },
        'rule_table': RULE_TABLE,
        'conditions': [
            _condition_summary(condition, assumptions)
            for condition in conditions
        ],
        'notes': [
            'rPPG reports LIVE, INCONCLUSIVE, or ERROR; it does not classify FAKE.',
            'A name-based camera match is not proof of frame provenance.',
            'Expected counts can be fractional because rates are scenario assumptions.',
            'A missing or weak signal is not proof of synthetic origin.',
        ],
    }


def analyze_approved_evidence(
    experiment_runner,
    *,
    experiment_id: Optional[str] = None,
    batch_id: Optional[str] = None,
    assumptions: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Analyze only one evidence source after reusing the existing approval gates."""
    for name, value in (('experiment_id', experiment_id), ('batch_id', batch_id)):
        if value is not None and not isinstance(value, str):
            raise ValueError(f'{name} must be a string')
    experiment_id = experiment_id.strip() if experiment_id else None
    batch_id = batch_id.strip() if batch_id else None
    experiment_id = experiment_id or None
    batch_id = batch_id or None
    if bool(experiment_id) == bool(batch_id):
        raise ValueError('Provide exactly one experiment_id or batch_id.')
    validated_assumptions = validate_assumptions(assumptions)

    if experiment_id:
        valid = experiment_runner.get_valid_results(experiment_id)
        if not valid.get('valid'):
            raise EvidenceNotApprovedError(
                valid.get('reason') or 'The experiment is not approved for analysis.'
            )
        experiment = experiment_runner.experiments.get(experiment_id, {})
        config = experiment.get('config') or {}
        condition = {
            'condition_id': (
                f"{config.get('device', 'unknown')}|{config.get('lighting', 'unknown')}|"
                f"{config.get('detector_config_name', 'CHROM-default')}"
            ),
            'device_profile': config.get('device'),
            'lighting_condition': config.get('lighting'),
            'detector_configuration': config.get('detector_config_name', 'CHROM-default'),
            'results': valid.get('results') or [],
        }
        return _analyze_conditions(
            [condition],
            validated_assumptions,
            {'type': 'single_approved_experiment', 'experiment_id': experiment_id},
        )

    valid_batch = experiment_runner.get_valid_experiment_batch(batch_id)
    if not valid_batch.get('valid'):
        raise EvidenceNotApprovedError(
            valid_batch.get('reason') or 'The batch is not approved for analysis.'
        )
    conditions = [
        {
            'condition_id': (
                f"{child['device_profile']}|{child['lighting_condition']}|"
                f"{child['detector_configuration']}"
            ),
            'device_profile': child['device_profile'],
            'lighting_condition': child['lighting_condition'],
            'detector_configuration': child['detector_configuration'],
            'results': child.get('results') or [],
        }
        for child in valid_batch.get('children', [])
    ]
    return _analyze_conditions(
        conditions,
        validated_assumptions,
        {'type': 'single_approved_batch', 'batch_id': batch_id},
    )
