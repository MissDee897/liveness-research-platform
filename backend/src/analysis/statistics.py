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

logger = logging.getLogger(__name__)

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
        
    def calculate_accuracy(self, results: List[Dict]) -> Dict:
        """
        Calculate accuracy metrics from experiment results
        
        Args:
            results: List of experiment results
            
        Returns:
            Dictionary with accuracy metrics
        """
        if not results:
            return {
                'error': 'No results provided',
                'accuracy': None,
                'precision': None,
                'recall': None,
                'f1': None,
                'sample_size': 0
            }
            
        # Extract true and predicted labels
        y_true = [r.get('true_class') for r in results]
        y_pred = [r.get('prediction') for r in results]
        
        # Map classes to binary
        y_true_binary = [1 if label in ('LIVE', 'REAL') else 0 for label in y_true]
        y_pred_binary = [1 if label == 'LIVE' else 0 for label in y_pred]
        
        # Calculate metrics
        accuracy = accuracy_score(y_true_binary, y_pred_binary)
        
        try:
            precision = precision_score(y_true_binary, y_pred_binary, zero_division=0)
        except:
            precision = 0.0
            
        try:
            recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        except:
            recall = 0.0
            
        f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
        
        # Calculate confidence intervals using bootstrap
        n_bootstrap = 1000
        bootstrap_accuracies = []
        
        for _ in range(n_bootstrap):
            indices = np.random.choice(len(y_true_binary), len(y_true_binary), replace=True)
            bootstrap_acc = accuracy_score(
                np.array(y_true_binary)[indices],
                np.array(y_pred_binary)[indices]
            )
            bootstrap_accuracies.append(bootstrap_acc)
            
        ci_lower = np.percentile(bootstrap_accuracies, 2.5)
        ci_upper = np.percentile(bootstrap_accuracies, 97.5)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'sample_size': len(results),
            'confidence_interval': {
                'lower': ci_lower,
                'upper': ci_upper
            },
            'true_positives': sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 1 and p == 1),
            'true_negatives': sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 0 and p == 0),
            'false_positives': sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 0 and p == 1),
            'false_negatives': sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 1 and p == 0)
        }
        
        return metrics
    
    def calculate_far(self, results: List[Dict]) -> Dict:
        """
        Calculate False Acceptance Rate
        
        FAR = False Acceptances / Total Attack Attempts
        
        Where:
        - False Acceptances: Fake videos incorrectly classified as LIVE
        - Total Attack Attempts: Total number of fake videos
        """
        if not results:
            return {
                'error': 'No results provided',
                'far': None,
                'false_acceptances': 0,
                'total_attacks': 0
            }
            
        # Filter to fake videos (attack attempts)
        fake_results = [r for r in results if r.get('true_class') == 'FAKE']
        
        if not fake_results:
            return {
                'error': 'No fake videos in results',
                'far': None,
                'false_acceptances': 0,
                'total_attacks': 0
            }
            
        # Count false acceptances (fake classified as LIVE)
        false_acceptances = sum(1 for r in fake_results 
                              if r.get('prediction') == 'LIVE')
        
        total_attacks = len(fake_results)
        far = false_acceptances / total_attacks if total_attacks > 0 else 0
        
        return {
            'far': far,
            'far_percentage': far * 100,
            'false_acceptances': false_acceptances,
            'total_attacks': total_attacks,
            'formula': 'FAR = False Acceptances / Total Attack Attempts',
            'interpretation': f"{false_acceptances} out of {total_attacks} fake videos were incorrectly accepted"
        }
    
    def calculate_frr(self, results: List[Dict]) -> Dict:
        """
        Calculate False Rejection Rate
        
        FRR = False Rejections / Total Genuine Attempts
        
        Where:
        - False Rejections: Genuine videos incorrectly classified as FAKE
        - Total Genuine Attempts: Total number of genuine videos
        """
        if not results:
            return {
                'error': 'No results provided',
                'frr': None,
                'false_rejections': 0,
                'total_genuine': 0
            }
            
        # Filter to genuine videos
        genuine_results = [r for r in results if r.get('true_class') == 'REAL']
        
        if not genuine_results:
            return {
                'error': 'No genuine videos in results',
                'frr': None,
                'false_rejections': 0,
                'total_genuine': 0
            }
            
        # Count false rejections (genuine classified as FAKE)
        false_rejections = sum(1 for r in genuine_results 
                             if r.get('prediction') == 'FAKE')
        
        total_genuine = len(genuine_results)
        frr = false_rejections / total_genuine if total_genuine > 0 else 0
        
        return {
            'frr': frr,
            'frr_percentage': frr * 100,
            'false_rejections': false_rejections,
            'total_genuine': total_genuine,
            'formula': 'FRR = False Rejections / Total Genuine Attempts',
            'interpretation': f"{false_rejections} out of {total_genuine} genuine videos were incorrectly rejected"
        }
    
    def confusion_matrix(self, results: List[Dict]) -> Dict:
        """
        Generate confusion matrix
        
        Matrix layout:
        [TP, FP]
        [FN, TN]
        """
        if not results:
            return {
                'error': 'No results provided',
                'matrix': None
            }
            
        # Extract true and predicted labels
        y_true = [r.get('true_class') for r in results]
        y_pred = [r.get('prediction') for r in results]
        
        # Map to binary (LIVE = positive)
        y_true_binary = [1 if label in ('LIVE', 'REAL') else 0 for label in y_true]
        y_pred_binary = [1 if label == 'LIVE' else 0 for label in y_pred]
        
        # Calculate confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_true_binary, y_pred_binary).ravel()
        
        return {
            'true_positives': tp,
            'false_positives': fp,
            'false_negatives': fn,
            'true_negatives': tn,
            'matrix': [
                [tp, fp],
                [fn, tn]
            ],
            'labels': ['LIVE', 'FAKE'],
            'positive_class': 'LIVE',
            'sample_size': len(results)
        }
    
    def perform_anova(self, results: List[Dict], variable: str = 'device') -> Dict:
        """
        Perform ANOVA analysis
        
        Args:
            results: Experiment results
            variable: 'device', 'lighting', or 'class'
            
        Returns:
            Dictionary with ANOVA results
        """
        if not results:
            return {
                'error': 'No results provided',
                'test': 'ANOVA'
            }
            
        # Group results by the specified variable
        groups = {}
        variable_key = {
            'device': 'device_condition',
            'lighting': 'lighting_condition',
            'class': 'true_class',
        }.get(variable, variable)
        for r in results:
            key = r.get(variable_key)
            if key is not None and key != 'none':
                score = r.get('liveness_score', 0)
                if key not in groups:
                    groups[key] = []
                groups[key].append(score)
                
        if len(groups) < 2:
            return {
                'error': 'Insufficient groups for ANOVA',
                'groups_found': list(groups.keys()),
                'test': 'ANOVA'
            }
            
        # Check assumptions
        group_sizes = [len(g) for g in groups.values()]
        min_size = min(group_sizes)
        
        assumptions = {
            'independence': 'Assumed - random sampling and assignment',
            'normality': 'Not formally tested - visual inspection recommended',
            'homogeneity_of_variance': self._test_homogeneity(groups)
        }
        
        # Perform ANOVA
        group_list = [groups[key] for key in groups.keys()]
        
        try:
            f_stat, p_value = stats.f_oneway(*group_list)
        except Exception as e:
            return {
                'error': f'ANOVA failed: {str(e)}',
                'test': 'ANOVA'
            }
            
        # Determine significance
        significant = p_value < self.significance_level
        
        # Calculate effect size (eta squared)
        total_var = np.var([score for scores in groups.values() for score in scores])
        between_var = np.var([np.mean(scores) for scores in groups.values()])
        eta_squared = between_var / (total_var + 1e-6)
        
        # Post-hoc analysis (Tukey HSD)
        posthoc = self._perform_tukey_hsd(groups)
        
        return {
            'test': 'ANOVA',
            'variable': variable,
            'groups': {key: len(groups[key]) for key in groups.keys()},
            'f_statistic': f_stat,
            'p_value': p_value,
            'significant': significant,
            'significance_level': self.significance_level,
            'eta_squared': eta_squared,
            'assumptions': assumptions,
            'posthoc': posthoc,
            'interpretation': f"ANOVA {'shows' if significant else 'does not show'} significant differences across {variable} conditions (F({len(groups)-1}, {sum(group_sizes)-len(groups)}) = {f_stat:.3f}, p = {p_value:.4f})"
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
        """Run Tukey HSD directly on experiment result records."""
        variable_key = {
            'device': 'device_condition',
            'lighting': 'lighting_condition',
            'class': 'true_class',
        }.get(variable, variable)
        groups = {}
        for result in results:
            group = result.get(variable_key)
            score = result.get('liveness_score')
            if group is not None and score is not None:
                groups.setdefault(group, []).append(score)
        return self._perform_tukey_hsd(groups)

    def _perform_tukey_hsd(self, groups: Dict) -> Dict:
        """Perform Tukey's HSD post-hoc test for all pairwise comparisons."""
        if len(groups) < 2:
            return {
                'test': 'Tukey HSD',
                'status': 'insufficient_groups',
                'comparisons': []
            }

        group_names = []
        group_values = []
        for key, values in groups.items():
            if values:
                group_names.append(str(key))
                group_values.extend([(str(key), float(v)) for v in values])

        if not group_values:
            return {
                'test': 'Tukey HSD',
                'status': 'empty_groups',
                'comparisons': []
            }

        df = pd.DataFrame(group_values, columns=['group', 'score'])
        tukey = pairwise_tukeyhsd(endog=df['score'].to_numpy(), groups=df['group'].to_numpy(), alpha=self.significance_level)
        result = tukey.summary()

        comparison_rows = []
        for row in result.data[1:]:
            comparison_rows.append({
                'group1': row[0],
                'group2': row[1],
                'mean_difference': float(row[2]),
                'p_value': float(row[3]),
                'confidence_interval_lower': float(row[4]),
                'confidence_interval_upper': float(row[5]),
                'reject': bool(row[6]),
            })

        return {
            'test': 'Tukey HSD',
            'groups': group_names,
            'comparisons': comparison_rows,
            'alpha': self.significance_level,
        }
    
    def export_csv(self, data: List[Dict], export_type: str) -> str:
        """Export data as CSV file"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"data/results/{export_type}_{timestamp}.csv"
        
        df = pd.DataFrame(data)
        df.to_csv(filename, index=False)
        
        return filename