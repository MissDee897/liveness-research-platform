import unittest

from src.framework.decision import (
    DEFAULT_ASSUMPTIONS,
    EvidenceNotApprovedError,
    analyze_approved_evidence,
    evaluate_decision,
)


class FakeExperimentRunner:
    def __init__(self, *, experiment_valid=True, batch_valid=True):
        self.experiment_valid = experiment_valid
        self.batch_valid = batch_valid
        self.experiments = {
            'EXP-APPROVED': {
                'config': {
                    'device': 'mid',
                    'lighting': 'normal',
                    'detector_config_name': 'CHROM-default',
                },
            },
        }
        self.results = []
        self.children = []

    def get_valid_results(self, experiment_id):
        if not self.experiment_valid:
            return {'valid': False, 'reason': 'This experiment requires explicit review.'}
        return {'valid': True, 'results': self.results}

    def get_valid_experiment_batch(self, batch_id):
        if not self.batch_valid:
            return {'valid': False, 'reason': 'A batch child is unapproved.'}
        return {'valid': True, 'children': self.children}


class FrameworkDecisionTests(unittest.TestCase):
    def test_rule_table_decisions_cover_source_outcome_and_step_up_combinations(self):
        for source_match in (False, True):
            for outcome in ('LIVE', 'INCONCLUSIVE', 'ERROR'):
                for step_up_stopped in (None, False, True):
                    with self.subTest(
                        source_match=source_match,
                        outcome=outcome,
                        step_up_stopped=step_up_stopped,
                    ):
                        result = evaluate_decision(
                            source_match,
                            outcome,
                            step_up_stopped=step_up_stopped,
                        )
                        if outcome != 'LIVE':
                            expected = 'STEP_UP'
                        elif not source_match:
                            expected = 'ACCEPT'
                        elif step_up_stopped is True:
                            expected = 'REJECT'
                        else:
                            expected = 'STEP_UP'
                        self.assertEqual(result['final_decision'], expected)

    def test_what_if_arithmetic_uses_fake_bypasses_and_echoes_assumptions(self):
        runner = FakeExperimentRunner()
        runner.results = (
            [{'true_class': 'FAKE', 'detector_outcome': 'LIVE'} for _ in range(4)]
            + [
                {'true_class': 'FAKE', 'detector_outcome': 'INCONCLUSIVE'},
                {'true_class': 'FAKE', 'detector_outcome': 'ERROR'},
                {'true_class': 'REAL', 'detector_outcome': 'LIVE'},
                {'true_class': 'REAL', 'detector_outcome': 'LIVE'},
                {'true_class': 'REAL', 'detector_outcome': 'INCONCLUSIVE'},
                {'true_class': 'REAL', 'detector_outcome': 'ERROR'},
            ]
        )
        assumptions = {
            'virtual_camera_detection_rate': 0.5,
            'virtual_camera_false_positive_rate': 0.25,
            'step_up_attack_stop_rate': 0.75,
        }

        result = analyze_approved_evidence(
            runner,
            experiment_id='EXP-APPROVED',
            assumptions=assumptions,
        )

        condition = result['conditions'][0]
        scenario = condition['scenario_counts']
        self.assertEqual(condition['baseline_counts']['fake_bypass_rppg'], 4)
        self.assertEqual(scenario['fake_bypass_flagged_by_source_check_expected'], 2.0)
        self.assertEqual(scenario['fake_bypass_rejected_after_step_up_expected'], 1.5)
        self.assertEqual(scenario['fake_bypass_stepped_up_expected'], 0.5)
        self.assertEqual(scenario['fake_bypass_accepted_after_source_check_expected'], 2.0)
        self.assertEqual(scenario['real_unnecessarily_stepped_up_expected'], 0.5)
        self.assertEqual(scenario['real_inconclusive_or_error_routed_to_step_up'], 2)
        self.assertEqual(result['assumptions']['virtual_camera_detection_rate'], 0.5)
        self.assertEqual(result['assumptions']['virtual_camera_false_positive_rate'], 0.25)
        self.assertEqual(result['assumptions']['step_up_attack_stop_rate'], 0.75)
        self.assertIn('not measured performance', result['analysis_type'])
        self.assertIn(
            'A missing or weak signal is not proof of synthetic origin.',
            result['notes'],
        )

    def test_unapproved_experiment_is_refused(self):
        runner = FakeExperimentRunner(experiment_valid=False)

        with self.assertRaisesRegex(EvidenceNotApprovedError, 'requires explicit review'):
            analyze_approved_evidence(runner, experiment_id='EXP-APPROVED')

    def test_unapproved_batch_is_refused(self):
        runner = FakeExperimentRunner(batch_valid=False)

        with self.assertRaisesRegex(EvidenceNotApprovedError, 'unapproved'):
            analyze_approved_evidence(runner, batch_id='BATCH-UNAPPROVED')

    def test_approved_batch_reports_each_condition(self):
        runner = FakeExperimentRunner()
        runner.children = [
            {
                'device_profile': 'low',
                'lighting_condition': 'dim',
                'detector_configuration': 'CHROM-default',
                'results': [{'true_class': 'FAKE', 'detector_outcome': 'LIVE'}],
            },
            {
                'device_profile': 'high',
                'lighting_condition': 'bright',
                'detector_configuration': 'CHROM-strict',
                'results': [{'true_class': 'REAL', 'detector_outcome': 'LIVE'}],
            },
        ]

        result = analyze_approved_evidence(runner, batch_id='BATCH-APPROVED')

        self.assertEqual(len(result['conditions']), 2)
        self.assertEqual(result['conditions'][0]['condition_id'], 'low|dim|CHROM-default')
        self.assertEqual(
            result['assumptions']['virtual_camera_detection_rate'],
            DEFAULT_ASSUMPTIONS['virtual_camera_detection_rate'],
        )

    def test_assumptions_must_be_finite_rates(self):
        runner = FakeExperimentRunner()
        for value in (-0.1, 1.1, float('nan'), True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    analyze_approved_evidence(
                        runner,
                        experiment_id='EXP-APPROVED',
                        assumptions={'virtual_camera_detection_rate': value},
                    )


if __name__ == '__main__':
    unittest.main()
