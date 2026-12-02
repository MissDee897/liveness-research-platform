"""
Statistical Analysis - Research statistical analysis module
Academic Research Prototype - Not for Production Use
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from typing import Dict, List, Optional, Any, Tuple
import logging
import json
from datetime import datetime

from pathlib import Path

logger = logging.getLogger(__name__)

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
        
    def outcome_summary(self, results: List[Dict]) -> Dict:
        """Summarise explicit prediction outcomes without inferring missing values."""
        total_count = len(results)
        live_count = sum(1 for r in results if r.get('prediction') == 'LIVE')
        fake_count = sum(1 for r in results if r.get('prediction') == 'FAKE')
        inconclusive_count = sum(1 for r in results if r.get('prediction') == 'INCONCLUSIVE')
        resolved_count = live_count + fake_count

        return {
            'live_count': live_count,
            'fake_count': fake_count,
            'inconclusive_count': inconclusive_count,
            'resolved_count': resolved_count,
            'total_count': total_count,
            'inconclusive_rate': inconclusive_count / total_count if total_count else 0.0,
            'denominator_policy': 'LIVE and FAKE are resolved outcomes; INCONCLUSIVE is excluded from resolved-only metrics.',
        }

    def calculate_accuracy(self, results: List[Dict]) -> Dict:
        """Calculate binary accuracy only across explicit LIVE and FAKE outcomes."""
        summary = self.outcome_summary(results)
        resolved = []

        for result in results:
            true_class = result.get('true_class')
            prediction = result.get('prediction')

            if true_class not in ('REAL', 'TRUE', 'FAKE'):
                continue
            if prediction not in ('LIVE', 'FAKE'):
                continue

            genuine = true_class in ('REAL', 'TRUE')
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
                'denominator_policy': 'Resolved-only binary accuracy; INCONCLUSIVE predictions are excluded.',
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
            'denominator_policy': 'Resolved-only binary accuracy; INCONCLUSIVE predictions are excluded.',
        }
    
    def calculate_far(self, results: List[Dict]) -> Dict:
        """Calculate FAR using resolved fake attempts only."""
        fake = [r for r in results if r.get('true_class') == 'FAKE']
        false_acceptances = sum(1 for r in fake if r.get('prediction') == 'LIVE')
        correctly_rejected = sum(1 for r in fake if r.get('prediction') == 'FAKE')
        inconclusive = sum(1 for r in fake if r.get('prediction') == 'INCONCLUSIVE')
        resolved = false_acceptances + correctly_rejected

        far = false_acceptances / resolved if resolved else None

        return {
            'far': far,
            'far_percentage': far * 100 if far is not None else None,
            'false_acceptances': false_acceptances,
            'correctly_rejected': correctly_rejected,
            'inconclusive_attacks': inconclusive,
            'resolved_attacks': resolved,
            'total_attacks': len(fake),
            'formula': 'FAR = False Acceptances / Resolved Fake Attempts',
            'denominator_policy': 'INCONCLUSIVE fake attempts are excluded.'
        }

    def calculate_frr(self, results: List[Dict]) -> Dict:
        """Calculate FRR using resolved genuine attempts only."""
        genuine = [r for r in results if r.get('true_class') in ('REAL', 'TRUE')]
        false_rejections = sum(1 for r in genuine if r.get('prediction') == 'FAKE')
        correctly_accepted = sum(1 for r in genuine if r.get('prediction') == 'LIVE')
        inconclusive = sum(1 for r in genuine if r.get('prediction') == 'INCONCLUSIVE')
        resolved = false_rejections + correctly_accepted

        frr = false_rejections / resolved if resolved else None

        return {
            'frr': frr,
            'frr_percentage': frr * 100 if frr is not None else None,
            'false_rejections': false_rejections,
            'correctly_accepted': correctly_accepted,
            'inconclusive_genuine': inconclusive,
            'resolved_genuine': resolved,
            'total_genuine': len(genuine),
            'formula': 'FRR = False Rejections / Resolved Genuine Attempts',
            'denominator_policy': 'INCONCLUSIVE genuine attempts are excluded.'
        }

    def confusion_matrix(self, results: List[Dict]) -> Dict:
        """Generate a 2 x 3 confusion matrix, retaining inconclusive outcomes."""
        row_labels = ['REAL', 'FAKE']
        column_labels = ['LIVE', 'FAKE', 'INCONCLUSIVE']
        matrix = [[0, 0, 0], [0, 0, 0]]
        ignored = 0

        row_index = {'REAL': 0, 'TRUE': 0, 'FAKE': 1}
        column_index = {'LIVE': 0, 'FAKE': 1, 'INCONCLUSIVE': 2}

        for result in results:
            true_class = result.get('true_class')
            prediction = result.get('prediction')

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

