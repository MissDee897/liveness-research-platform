"""
Statistical Analysis - Research statistical analysis module
Academic Research Prototype - Not for Production Use
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
from typing import Dict, List, Optional, Any, Tuple
import logging
import json
from datetime import datetime

from pathlib import Path

logger = logging.getLogger(__name__)

RESEARCH_NOTE = 'A missing or weak signal is not proof of synthetic origin.'
_DETECTOR_OUTCOMES = {'LIVE', 'INCONCLUSIVE', 'ERROR'}


def _to_finite_score(value):
    """Return a finite numeric score, or None for missing/invalid values."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        score = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return score if np.isfinite(score) else None



class StatisticalAnalyzer:
    """
    Statistical analysis for liveness detection experiments
    
    Provides:
    - Accuracy metrics (accuracy, precision, recall, F1)
    - FAR and FRR calculations
    - Confusion matrix
    - ANOVA analysis
    - Export functionality
    """
    
    def __init__(self):
        self.significance_level = 0.05
        self.analysis_history = []

    @staticmethod
    def _class_label(result: Dict) -> Optional[str]:
        label = str(result.get('true_class') or '').strip().upper()
        if label == 'TRUE':
            return 'REAL'
        return label if label in ('REAL', 'FAKE') else None

    @staticmethod
    def _detector_outcome(result: Dict) -> Optional[str]:
        outcome = result.get('detector_outcome')
        if outcome not in _DETECTOR_OUTCOMES:
            outcome = result.get('prediction')
        if outcome not in _DETECTOR_OUTCOMES:
            attack_outcome = result.get('attack_outcome')
            if attack_outcome in ('BYPASS', 'ACCEPTED'):
                outcome = 'LIVE'
            elif attack_outcome in ('INCONCLUSIVE', 'ERROR'):
                outcome = attack_outcome
        return outcome if outcome in _DETECTOR_OUTCOMES else None

    @staticmethod
    def wilson_confidence_interval(successes: int, total: int) -> Optional[Dict[str, float]]:
        """Return a two-sided 95% Wilson score interval for a binomial rate."""
        if total <= 0:
            return None
        if successes < 0 or successes > total:
            raise ValueError('successes must be between zero and total')

        z = 1.959963984540054
        proportion = successes / total
        denominator = 1.0 + z * z / total
        center = (proportion + z * z / (2.0 * total)) / denominator
        margin = (
            z
            * np.sqrt(
                proportion * (1.0 - proportion) / total
                + z * z / (4.0 * total * total)
            )
            / denominator
        )
        return {
            'lower': float(max(0.0, center - margin)),
            'upper': float(min(1.0, center + margin)),
        }

    @classmethod
    def _rate_result(
        cls,
        numerator: int,
        denominator: int,
        error_count: int = 0,
        excluded_count: int = 0,
    ) -> Dict:
        return {
            'rate': numerator / denominator if denominator else None,
            'numerator': numerator,
            'denominator': denominator,
            'confidence_interval_95_wilson': cls.wilson_confidence_interval(
                numerator,
                denominator,
            ),
            'error_count': error_count,
            'excluded_count': excluded_count,
        }
        
    def outcome_summary(self, results: List[Dict]) -> Dict:
        """Summarise explicit prediction outcomes without inferring missing values."""
        total_count = len(results)
        outcomes = [self._detector_outcome(result) for result in results]
        live_count = sum(1 for outcome in outcomes if outcome == 'LIVE')
        inconclusive_count = sum(1 for outcome in outcomes if outcome == 'INCONCLUSIVE')
        error_count = sum(1 for outcome in outcomes if outcome == 'ERROR')
        unsupported_count = sum(1 for outcome in outcomes if outcome is None)
        valid_count = live_count + inconclusive_count

        return {
            'live_count': live_count,
            'inconclusive_count': inconclusive_count,
            'error_count': error_count,
            'unsupported_outcome_count': unsupported_count,
            'valid_count': valid_count,
            'resolved_count': live_count,
            'total_count': total_count,
            'inconclusive_rate': (
                inconclusive_count / valid_count if valid_count else 0.0
            ),
            'denominator_policy': (
                'Rates use LIVE and INCONCLUSIVE outcomes; ERROR and unsupported '
                'outcomes are reported separately. The detector does not classify FAKE.'
            ),
        }

    def calculate_accuracy(self, results: List[Dict]) -> Dict:
        """Calculate LIVE-outcome agreement with the labelled video class."""
        summary = self.outcome_summary(results)
        resolved = []

        for result in results:
            true_class = self._class_label(result)
            prediction = self._detector_outcome(result)

            if true_class not in ('REAL', 'FAKE'):
                continue
            if prediction != 'LIVE':
                continue

            genuine = true_class == 'REAL'
            resolved.append((genuine, prediction == 'LIVE'))

        resolved_count = len(resolved)
        if resolved_count == 0:
            return {
                'accuracy': None,
                'precision': None,
                'recall': None,
                'f1_score': None,
                'sample_size': 0,
                'resolved_count': 0,
                'total_count': summary['total_count'],
                'inconclusive_count': summary['inconclusive_count'],
                'inconclusive_rate': summary['inconclusive_rate'],
                'confidence_interval': None,
                'true_positives': 0,
                'true_negatives': 0,
                'false_positives': 0,
                'false_negatives': 0,
                'denominator_policy': (
                    'LIVE-outcome agreement with labelled video class; INCONCLUSIVE, '
                    'ERROR, and unsupported outcomes are excluded.'
                ),
            }

        y_true_binary = [1 if genuine else 0 for genuine, _ in resolved]
        y_pred_binary = [1 if predicted_live else 0 for _, predicted_live in resolved]

        accuracy = accuracy_score(y_true_binary, y_pred_binary)
        precision = precision_score(y_true_binary, y_pred_binary, zero_division=0)
        recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

        bootstrap_accuracies = []
        for _ in range(1000):
            indices = np.random.choice(resolved_count, resolved_count, replace=True)
            bootstrap_acc = accuracy_score(
                np.array(y_true_binary)[indices],
                np.array(y_pred_binary)[indices],
            )
            bootstrap_accuracies.append(bootstrap_acc)

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'sample_size': resolved_count,
            'resolved_count': resolved_count,
            'total_count': summary['total_count'],
            'inconclusive_count': summary['inconclusive_count'],
            'inconclusive_rate': summary['inconclusive_rate'],
            'confidence_interval': {
                'lower': float(np.percentile(bootstrap_accuracies, 2.5)),
                'upper': float(np.percentile(bootstrap_accuracies, 97.5)),
            },
            'true_positives': sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 1 and p == 1),
            'true_negatives': sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 0 and p == 0),
            'false_positives': sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 0 and p == 1),
            'false_negatives': sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 1 and p == 0),
            'denominator_policy': (
                'LIVE-outcome agreement with labelled video class; INCONCLUSIVE, '
                'ERROR, and unsupported outcomes are excluded.'
            ),
        }
    
    def calculate_policy_rates(self, results: List[Dict]) -> Dict:
        """Calculate FAR/FRR under fail-closed and fail-open interpretations.

        Only LIVE and INCONCLUSIVE detector outcomes are valid rate observations.
        ERROR and unsupported/missing outcomes are excluded and counted.
        """
        class_rows = {
            label: [
                (result, self._detector_outcome(result))
                for result in results
                if self._class_label(result) == label
            ]
            for label in ('REAL', 'FAKE')
        }
        counts = {}
        for label, rows in class_rows.items():
            valid_rows = [row for row in rows if row[1] in ('LIVE', 'INCONCLUSIVE')]
            counts[label] = {
                'rows': rows,
                'valid_rows': valid_rows,
                'error_count': sum(1 for _, outcome in rows if outcome == 'ERROR'),
                'excluded_count': sum(
                    1 for _, outcome in rows
                    if outcome not in ('LIVE', 'INCONCLUSIVE', 'ERROR')
                ),
            }

        fake = counts['FAKE']
        real = counts['REAL']
        fake_valid = fake['valid_rows']
        real_valid = real['valid_rows']
        bypass_count = sum(1 for _, outcome in fake_valid if outcome == 'LIVE')
        fake_inconclusive_count = sum(
            1 for _, outcome in fake_valid if outcome == 'INCONCLUSIVE'
        )
        real_inconclusive_count = sum(
            1 for _, outcome in real_valid if outcome == 'INCONCLUSIVE'
        )

        fail_closed = {
            'policy_name': 'fail-closed',
            'far': self._rate_result(
                bypass_count,
                len(fake_valid),
                fake['error_count'],
                fake['excluded_count'],
            ),
            'frr': self._rate_result(
                real_inconclusive_count,
                len(real_valid),
                real['error_count'],
                real['excluded_count'],
            ),
        }
        fail_open = {
            'policy_name': 'fail-open',
            'far': self._rate_result(
                bypass_count + fake_inconclusive_count,
                len(fake_valid),
                fake['error_count'],
                fake['excluded_count'],
            ),
            'frr': self._rate_result(
                0,
                len(real_valid),
                real['error_count'],
                real['excluded_count'],
            ),
        }
        return {
            'fail_closed': fail_closed,
            'fail_open': fail_open,
            'error_count': {
                'REAL': real['error_count'],
                'FAKE': fake['error_count'],
                'total': real['error_count'] + fake['error_count'],
            },
            'policy_note': (
                'Fail-closed treats INCONCLUSIVE as not accepted; fail-open treats '
                'INCONCLUSIVE as accepted. ERROR rows are excluded from both rates.'
            ),
        }

    def calculate_attack_rates(self, results: List[Dict]) -> Dict:
        """Calculate class-specific inconclusive/bypass rates and type summaries."""
        policies = self.calculate_policy_rates(results)
        fake_rows = [
            (result, self._detector_outcome(result))
            for result in results
            if self._class_label(result) == 'FAKE'
        ]
        real_rows = [
            (result, self._detector_outcome(result))
            for result in results
            if self._class_label(result) == 'REAL'
        ]
        fake_valid = [outcome for _, outcome in fake_rows if outcome in ('LIVE', 'INCONCLUSIVE')]
        real_valid = [outcome for _, outcome in real_rows if outcome in ('LIVE', 'INCONCLUSIVE')]
        bypass_count = sum(1 for outcome in fake_valid if outcome == 'LIVE')
        fake_inconclusive_count = sum(
            1 for outcome in fake_valid if outcome == 'INCONCLUSIVE'
        )
        real_inconclusive_count = sum(
            1 for outcome in real_valid if outcome == 'INCONCLUSIVE'
        )
        fake_errors = sum(1 for _, outcome in fake_rows if outcome == 'ERROR')
        real_errors = sum(1 for _, outcome in real_rows if outcome == 'ERROR')

        by_type = {}
        for result, outcome in fake_rows:
            manipulation_type = str(result.get('manipulation_type') or 'Unknown')
            group = by_type.setdefault(manipulation_type, [])
            group.append(outcome)

        manipulation_breakdown = {}
        for manipulation_type, outcomes in sorted(by_type.items()):
            valid = [outcome for outcome in outcomes if outcome in ('LIVE', 'INCONCLUSIVE')]
            errors = sum(1 for outcome in outcomes if outcome == 'ERROR')
            excluded = len(outcomes) - len(valid) - errors
            type_bypasses = sum(1 for outcome in valid if outcome == 'LIVE')
            type_inconclusives = sum(
                1 for outcome in valid if outcome == 'INCONCLUSIVE'
            )
            manipulation_breakdown[manipulation_type] = {
                'total_count': len(outcomes),
                'valid_count': len(valid),
                'error_count': errors,
                'excluded_count': excluded,
                'bypass_rate': self._rate_result(
                    type_bypasses,
                    len(valid),
                    errors,
                    excluded,
                ),
                'inconclusive_rate': self._rate_result(
                    type_inconclusives,
                    len(valid),
                    errors,
                    excluded,
                ),
            }

        return {
            'bypass_rate': self._rate_result(
                bypass_count,
                len(fake_valid),
                fake_errors,
                len(fake_rows) - len(fake_valid) - fake_errors,
            ),
            'inconclusive_rate_fake': self._rate_result(
                fake_inconclusive_count,
                len(fake_valid),
                fake_errors,
                len(fake_rows) - len(fake_valid) - fake_errors,
            ),
            'inconclusive_rate_real': self._rate_result(
                real_inconclusive_count,
                len(real_valid),
                real_errors,
                len(real_rows) - len(real_valid) - real_errors,
            ),
            'per_manipulation_type': manipulation_breakdown,
            'error_count': policies['error_count'],
            'research_note': RESEARCH_NOTE,
        }

    def analyze_factorial_batch(
        self,
        batch_id: str,
        children: List[Dict],
        design: Dict,
    ) -> Dict:
        """Summarise reviewed, video-paired factorial conditions."""
        condition_metrics = []
        values_by_condition = {}
        raw_measurements = (
            'heart_rate_bpm',
            'snr',
            'signal_quality',
            'physiological_consistency',
            'signal_length',
            'face_detection_rate',
            'bvp_present',
        )

        for child in children:
            results = child['results']
            attack_rates = self.calculate_attack_rates(results)
            policies = self.calculate_policy_rates(results)
            outcome_by_video = {}
            for result in results:
                video_id = result.get('video_id')
                if video_id is None:
                    continue
                outcome_by_video[video_id] = {
                    'class': self._class_label(result),
                    'outcome': self._detector_outcome(result),
                }

            condition_id = (
                f"{child['device_profile']}|{child['lighting_condition']}|"
                f"{child['detector_configuration']}"
            )
            values_by_condition[condition_id] = outcome_by_video
            summary = self.outcome_summary(results)
            condition_metrics.append({
                'condition_id': condition_id,
                'experiment_id': child['experiment_id'],
                'device_profile': child['device_profile'],
                'lighting_condition': child['lighting_condition'],
                'detector_configuration': child['detector_configuration'],
                'bypass_rate': attack_rates['bypass_rate'],
                'inconclusive_rate_fake': attack_rates['inconclusive_rate_fake'],
                'inconclusive_rate_real': attack_rates['inconclusive_rate_real'],
                'real_false_rejection_fail_closed': policies['fail_closed']['frr'],
                'real_false_rejection_fail_open': policies['fail_open']['frr'],
                'exclusions': {
                    'error_outcomes': summary['error_count'],
                    'null_or_unsupported_outcomes': summary['unsupported_outcome_count'],
                    'null_measurements': {
                        field: sum(
                            1 for result in results if result.get(field) is None
                        )
                        for field in raw_measurements
                    },
                },
            })

        condition_ids = [
            item['condition_id'] for item in condition_metrics
        ]
        if not condition_ids:
            raise ValueError('A batch needs at least one valid child condition.')
        all_video_ids = set(values_by_condition[condition_ids[0]])
        class_labels = {
            entry['class']
            for entry in values_by_condition[condition_ids[0]].values()
            if entry['class'] in ('REAL', 'FAKE')
        }
        paired_tests = {}
        posthoc_records = []
        metric_specs = (
            ('fake_bypass', 'FAKE', lambda outcome: float(outcome == 'LIVE')),
            (
                'fake_inconclusive',
                'FAKE',
                lambda outcome: float(outcome == 'INCONCLUSIVE'),
            ),
            (
                'real_false_rejection_fail_closed',
                'REAL',
                lambda outcome: float(outcome == 'INCONCLUSIVE'),
            ),
        )
        for metric_name, class_label, value_for_outcome in metric_specs:
            candidate_ids = sorted(
                video_id
                for video_id in all_video_ids
                if values_by_condition[condition_ids[0]][video_id]['class']
                == class_label
            )
            paired_ids = [
                video_id
                for video_id in candidate_ids
                if all(
                    values_by_condition[condition_id].get(video_id, {}).get('outcome')
                    in ('LIVE', 'INCONCLUSIVE')
                    for condition_id in condition_ids
                )
                and all(
                    values_by_condition[condition_id].get(video_id, {}).get('class')
                    == class_label
                    for condition_id in condition_ids
                )
            ]
            excluded_error = sum(
                1
                for video_id in candidate_ids
                if any(
                    values_by_condition[condition_id].get(video_id, {}).get('outcome')
                    == 'ERROR'
                    for condition_id in condition_ids
                )
            )
            excluded_null = sum(
                1
                for video_id in candidate_ids
                if any(
                    values_by_condition[condition_id].get(video_id, {}).get('outcome')
                    is None
                    for condition_id in condition_ids
                )
            )
            arrays = [
                np.asarray([
                    value_for_outcome(
                        values_by_condition[condition_id][video_id]['outcome']
                    )
                    for video_id in paired_ids
                ], dtype=float)
                for condition_id in condition_ids
            ]
            test_result = {
                'metric': metric_name,
                'class': class_label,
                'condition_count': len(condition_ids),
                'paired_video_count': len(paired_ids),
                'excluded_video_count': len(candidate_ids) - len(paired_ids),
                'excluded_error_video_count': excluded_error,
                'excluded_null_video_count': excluded_null,
                'posthoc_method': 'Exact paired sign test for binary differences; Holm correction across all reported pairwise tests.',
                'posthoc_comparisons': [],
            }

            if len(condition_ids) < 3 or len(paired_ids) < 2:
                test_result.update({
                    'available': False,
                    'reason': (
                        'Friedman analysis requires at least three conditions and '
                        'two complete paired videos.'
                    ),
                    'statistic': None,
                    'p_value': None,
                    'kendall_w': None,
                })
                paired_tests[metric_name] = test_result
                continue

            try:
                friedman = stats.friedmanchisquare(*arrays)
                statistic = float(friedman.statistic)
                p_value = float(friedman.pvalue)
            except (ValueError, FloatingPointError) as error:
                test_result.update({
                    'available': False,
                    'reason': f'Friedman test could not be calculated: {error}',
                    'statistic': None,
                    'p_value': None,
                    'kendall_w': None,
                })
                paired_tests[metric_name] = test_result
                continue

            test_result.update({
                'available': True,
                'statistic': statistic,
                'p_value': p_value,
                'kendall_w': (
                    statistic / (len(paired_ids) * (len(condition_ids) - 1))
                ),
                'assumptions': (
                    'The same videos are measured in every condition; video blocks '
                    'are independent; the outcome is ranked within each video. '
                    'Outcomes are binary, so ties are common and power may be limited.'
                ),
            })
            for first_index in range(len(condition_ids)):
                for second_index in range(first_index + 1, len(condition_ids)):
                    first_values = arrays[first_index]
                    second_values = arrays[second_index]
                    differences = first_values - second_values
                    if np.all(differences == 0):
                        statistic_pair, pair_p_value = 0.0, 1.0
                    else:
                        nonzero_differences = differences[differences != 0]
                        positive_count = int(np.sum(nonzero_differences > 0))
                        pair_test = stats.binomtest(
                            positive_count,
                            len(nonzero_differences),
                            p=0.5,
                            alternative='two-sided',
                        )
                        statistic_pair = float(positive_count)
                        pair_p_value = float(pair_test.pvalue)
                    record = {
                        'metric': metric_name,
                        'condition_a': condition_ids[first_index],
                        'condition_b': condition_ids[second_index],
                        'statistic': statistic_pair,
                        'p_value': pair_p_value,
                    }
                    test_result['posthoc_comparisons'].append(record)
                    posthoc_records.append(record)
            paired_tests[metric_name] = test_result

        if posthoc_records:
            adjusted = multipletests(
                [record['p_value'] for record in posthoc_records],
                method='holm',
            )[1]
            for record, adjusted_p in zip(posthoc_records, adjusted):
                record['p_value_holm'] = float(adjusted_p)
                record['significant_holm_0_05'] = bool(adjusted_p < 0.05)

        design_devices = design.get('device_profiles', [])
        design_lightings = design.get('lighting_conditions', [])
        design_detectors = design.get('detector_configurations', [])
        metric_by_factor = {
            (
                item['device_profile'],
                item['lighting_condition'],
                item['detector_configuration'],
            ): item
            for item in condition_metrics
        }
        heatmap_ready = []
        for detector_configuration in design_detectors:
            cells = []
            for device_profile in design_devices:
                for lighting_condition in design_lightings:
                    item = metric_by_factor.get((
                        device_profile,
                        lighting_condition,
                        detector_configuration,
                    ))
                    cells.append({
                        'device_profile': device_profile,
                        'lighting_condition': lighting_condition,
                        'detector_configuration': detector_configuration,
                        'bypass_rate': (
                            item['bypass_rate'] if item else None
                        ),
                        'inconclusive_rate_fake': (
                            item['inconclusive_rate_fake'] if item else None
                        ),
                        'inconclusive_rate_real': (
                            item['inconclusive_rate_real'] if item else None
                        ),
                    })
            heatmap_ready.append({
                'detector_configuration': detector_configuration,
                'device_profiles': design_devices,
                'lighting_conditions': design_lightings,
                'cells': cells,
            })

        return {
            'batch_id': batch_id,
            'paired_video_count': len(all_video_ids),
            'class_labels': sorted(class_labels),
            'conditions': condition_metrics,
            'factorial_tests': paired_tests,
            'heatmap_ready': heatmap_ready,
            'posthoc_correction': 'Holm-Bonferroni across all pairwise tests in this batch.',
            'research_note': RESEARCH_NOTE,
        }

    def calculate_far(self, results: List[Dict]) -> Dict:
        """Return fail-closed FAR for backward-compatible callers."""
        metrics = self.calculate_policy_rates(results)['fail_closed']['far']
        inconclusive = self.calculate_attack_rates(results)['inconclusive_rate_fake']['numerator']
        return {
            'far': metrics['rate'],
            'far_percentage': metrics['rate'] * 100 if metrics['rate'] is not None else None,
            'false_acceptances': metrics['numerator'],
            'correctly_rejected': metrics['denominator'] - metrics['numerator'],
            'inconclusive_attacks': inconclusive,
            'resolved_attacks': metrics['denominator'],
            'total_attacks': sum(1 for result in results if self._class_label(result) == 'FAKE'),
            'denominator': metrics['denominator'],
            'error_count': metrics['error_count'],
            'excluded_count': metrics['excluded_count'],
            'confidence_interval_95_wilson': metrics['confidence_interval_95_wilson'],
            'policy_name': 'fail-closed',
            'formula': 'FAR = FAKE rows with LIVE / valid FAKE rows (LIVE or INCONCLUSIVE).',
            'denominator_policy': 'INCONCLUSIVE is in the denominator; ERROR and unsupported outcomes are excluded.',
        }

    def calculate_frr(self, results: List[Dict]) -> Dict:
        """Return fail-closed FRR for backward-compatible callers."""
        metrics = self.calculate_policy_rates(results)['fail_closed']['frr']
        inconclusive = self.calculate_attack_rates(results)['inconclusive_rate_real']['numerator']
        return {
            'frr': metrics['rate'],
            'frr_percentage': metrics['rate'] * 100 if metrics['rate'] is not None else None,
            'false_rejections': metrics['numerator'],
            'correctly_accepted': metrics['denominator'] - metrics['numerator'],
            'inconclusive_genuine': inconclusive,
            'resolved_genuine': metrics['denominator'],
            'total_genuine': sum(1 for result in results if self._class_label(result) == 'REAL'),
            'denominator': metrics['denominator'],
            'error_count': metrics['error_count'],
            'excluded_count': metrics['excluded_count'],
            'confidence_interval_95_wilson': metrics['confidence_interval_95_wilson'],
            'policy_name': 'fail-closed',
            'formula': 'FRR = REAL rows with INCONCLUSIVE / valid REAL rows (LIVE or INCONCLUSIVE).',
            'denominator_policy': 'INCONCLUSIVE is not accepted; ERROR and unsupported outcomes are excluded.',
        }

    def compare_physiological_metrics(self, results: List[Dict]) -> Dict:
        """Compare finite REAL/FAKE raw measurements using Mann-Whitney U."""
        fields = (
            'heart_rate_bpm',
            'snr',
            'signal_quality',
            'physiological_consistency',
        )
        comparisons = {}
        for field in fields:
            values = {'REAL': [], 'FAKE': []}
            null_excluded = 0
            error_excluded = 0
            for result in results:
                label = self._class_label(result)
                if label is None:
                    continue
                if self._detector_outcome(result) == 'ERROR':
                    error_excluded += 1
                    continue
                value = _to_finite_score(result.get(field))
                if value is None:
                    null_excluded += 1
                    continue
                values[label].append(value)

            real_values = values['REAL']
            fake_values = values['FAKE']
            comparison = {
                'test': 'Mann-Whitney U',
                'variable': field,
                'real_count': len(real_values),
                'fake_count': len(fake_values),
                'sample_size': len(real_values) + len(fake_values),
                'null_excluded_count': null_excluded,
                'error_excluded_count': error_excluded,
                'excluded_count': null_excluded + error_excluded,
                'u_statistic': None,
                'p_value': None,
                'rank_biserial_effect_size': None,
                'effect_size_direction': (
                    'Positive values indicate higher ranks in REAL than FAKE.'
                ),
            }
            if not real_values or not fake_values:
                comparison.update({
                    'status': 'insufficient_data',
                    'error': 'At least one finite REAL and one finite FAKE measurement are required.',
                })
            else:
                test = stats.mannwhitneyu(
                    real_values,
                    fake_values,
                    alternative='two-sided',
                    method='auto',
                )
                comparison.update({
                    'status': 'completed',
                    'u_statistic': float(test.statistic),
                    'p_value': float(test.pvalue),
                    'rank_biserial_effect_size': float(
                        2.0 * test.statistic / (len(real_values) * len(fake_values)) - 1.0
                    ),
                })
            comparisons[field] = comparison

        return {
            'comparisons': comparisons,
            'effect_size': 'Rank-biserial correlation; positive means REAL values tend to rank higher.',
            'research_note': RESEARCH_NOTE,
        }

    def confusion_matrix(self, results: List[Dict]) -> Dict:
        """Generate a class-by-detector matrix retaining INCONCLUSIVE and ERROR."""
        row_labels = ['REAL', 'FAKE']
        column_labels = ['LIVE', 'INCONCLUSIVE', 'ERROR']
        matrix = [[0, 0, 0], [0, 0, 0]]
        ignored = 0

        row_index = {'REAL': 0, 'FAKE': 1}
        column_index = {label: index for index, label in enumerate(column_labels)}

        for result in results:
            true_class = self._class_label(result)
            prediction = self._detector_outcome(result)

            if true_class not in row_index or prediction not in column_index:
                ignored += 1
                continue

            matrix[row_index[true_class]][column_index[prediction]] += 1

        return {
            'matrix': matrix,
            'row_labels': row_labels,
            'column_labels': column_labels,
            'labels': column_labels,
            'sample_size': sum(sum(row) for row in matrix),
            'ignored_count': ignored
        }

    def perform_anova(self, results: List[Dict], variable: str = 'device') -> Dict:
        """Perform ANOVA using valid finite liveness scores."""
        if not results:
            return {'test': 'ANOVA', 'status': 'insufficient_data',
                    'error': 'No results provided'}

        variable_key = {
            'device': 'device_condition',
            'lighting': 'lighting_condition',
            'class': 'true_class',
        }.get(variable, variable)

        groups = {}
        excluded = 0

        for result in results:
            key = result.get(variable_key)
            score = _to_finite_score(result.get('liveness_score'))
            if key is None or str(key).strip().lower() == 'none' or score is None:
                excluded += 1
                continue
            groups.setdefault(key, []).append(score)

        retained_groups = {}
        for key, values in groups.items():
            if len(values) >= 2:
                retained_groups[key] = values
            else:
                excluded += len(values)
        groups = retained_groups

        if len(groups) < 2:
            return {
                'test': 'ANOVA',
                'status': 'insufficient_data',
                'error': 'At least two groups with two valid scores each are required.',
                'groups_found': list(groups.keys()),
                'excluded_score_count': excluded,
            }

        group_list = list(groups.values())
        try:
            f_stat, p_value = stats.f_oneway(*group_list)
            if not np.isfinite(f_stat) or not np.isfinite(p_value):
                raise ValueError('ANOVA returned a non-finite result.')
        except Exception as exc:
            return {'test': 'ANOVA', 'status': 'analysis_failed',
                    'error': str(exc), 'excluded_score_count': excluded}

        significant = bool(p_value < self.significance_level)
        all_scores = [score for values in group_list for score in values]
        grand_mean = float(np.mean(all_scores))
        ss_between = sum(
            len(values) * (float(np.mean(values)) - grand_mean) ** 2
            for values in group_list
        )
        ss_total = sum(
            (score - grand_mean) ** 2 for score in all_scores
        )
        eta_squared = float(ss_between / ss_total) if ss_total > 0 else 0.0

        return {
            'test': 'ANOVA',
            'status': 'completed',
            'variable': variable,
            'groups': {str(key): len(values) for key, values in groups.items()},
            'f_statistic': float(f_stat),
            'p_value': float(p_value),
            'significant': significant,
            'significance_level': self.significance_level,
            'eta_squared': eta_squared,
            'assumptions': {
                'independence': 'Assumed - based on the experiment design',
                'normality': 'Not formally tested - visual inspection recommended',
                'homogeneity_of_variance': self._test_homogeneity(groups),
            },
            'posthoc': self._perform_tukey_hsd(groups),
            'excluded_score_count': excluded,
            'sample_size': len(all_scores),
        }

    def _test_homogeneity(self, groups: Dict) -> Dict:
        """Test homogeneity of variance (Levene's test)"""
        group_list = [groups[key] for key in groups.keys()]
        
        try:
            stat, p_value = stats.levene(*group_list)
            return {
                'test': "Levene's test",
                'statistic': stat,
                'p_value': p_value,
                'homogeneous': p_value >= 0.05,
                'interpretation': "Variances are homogeneous" if p_value >= 0.05 else "Variances are not homogeneous"
            }
        except Exception as e:
            return {
                'test': "Levene's test",
                'error': str(e),
                'homogeneous': None
            }
    
    def perform_tukey_hsd(self, results: List[Dict], variable: str = 'device') -> Dict:
        """Run Tukey HSD using valid finite scores."""
        variable_key = {
            'device': 'device_condition',
            'lighting': 'lighting_condition',
            'class': 'true_class',
        }.get(variable, variable)

        groups = {}
        excluded = 0
        for result in results:
            group = result.get(variable_key)
            score = _to_finite_score(result.get('liveness_score'))
            if group is None or score is None:
                excluded += 1
                continue
            groups.setdefault(group, []).append(score)

        outcome = self._perform_tukey_hsd(groups)
        outcome['excluded_score_count'] = excluded
        return outcome

    def _perform_tukey_hsd(self, groups: Dict) -> Dict:
        """Perform Tukey HSD after filtering invalid numeric values."""
        clean = {}
        for key, values in groups.items():
            valid = [score for value in values
                     if (score := _to_finite_score(value)) is not None]
            if valid:
                clean[str(key)] = valid

        if len(clean) < 2:
            return {'test': 'Tukey HSD', 'status': 'insufficient_groups',
                    'groups': {k: len(v) for k, v in clean.items()},
                    'comparisons': []}

        observations = [(name, score) for name, values in clean.items()
                        for score in values]
        if any(len(values) < 2 for values in clean.values()):
            return {'test': 'Tukey HSD', 'status': 'insufficient_data',
                    'groups': {k: len(v) for k, v in clean.items()},
                    'comparisons': []}

        try:
            frame = pd.DataFrame(observations, columns=['group', 'score'])
            result = pairwise_tukeyhsd(
                endog=frame['score'].to_numpy(),
                groups=frame['group'].to_numpy(),
                alpha=self.significance_level
            )
            comparisons = []
            for row in result.summary().data[1:]:
                comparisons.append({
                    'group1': row[0], 'group2': row[1],
                    'mean_difference': float(row[2]),
                    'p_value': float(row[3]),
                    'confidence_interval_lower': float(row[4]),
                    'confidence_interval_upper': float(row[5]),
                    'reject': bool(row[6]),
                })
            return {
                'test': 'Tukey HSD', 'status': 'completed',
                'groups': {k: len(v) for k, v in clean.items()},
                'comparisons': comparisons,
                'alpha': self.significance_level,
                'sample_size': len(observations),
            }
        except Exception as exc:
            return {'test': 'Tukey HSD', 'status': 'analysis_failed',
                    'error': str(exc), 'comparisons': []}

    def export_csv(self, data: List[Dict], export_type: str) -> str:
        """Export records to CSV with nested dictionaries expanded into columns."""
        import os
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = Path("data/results")
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = output_dir / f"{export_type}_{timestamp}.csv"
        pd.json_normalize(data, sep="_").to_csv(filename, index=False)
        return str(filename)

