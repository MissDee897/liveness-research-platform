import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analysis.statistics import RESEARCH_NOTE, StatisticalAnalyzer
from src.experiments.runner import ExperimentRunner


class BatchDataset:
    def __init__(self):
        self.videos = []
        for index in range(6):
            self.videos.append({
                'video_id': f'real-{index}',
                'path': f'real-{index}.mp4',
                'class': 'REAL',
            })
        for index in range(12):
            self.videos.append({
                'video_id': f'fake-{index}',
                'path': f'fake-{index}.mp4',
                'class': 'FAKE',
                'manipulation_type': ('Deepfakes', 'FaceSwap', 'Face2Face')[index % 3],
            })

    def get_videos(self, class_filter=None):
        return [
            video for video in self.videos
            if class_filter is None or video['class'] == class_filter
        ]


class FakeSimulator:
    def simulate(self, video_path, profile, custom_params=None, **kwargs):
        return {'processed_path': video_path}


class FakeDetector:
    def detect(self, video_path, config=None):
        return {
            'success': True,
            'predicted_class': 'LIVE',
            'liveness_score': 0.8,
            'signal_quality': 0.7,
            'processing_time': 0.01,
        }


class ExperimentBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.runner = ExperimentRunner(
            BatchDataset(),
            object(),
            FakeSimulator(),
            FakeSimulator(),
            FakeDetector(),
            db_path=str(Path(self.temp_dir.name) / 'experiments.db'),
        )

    def tearDown(self):
        self.runner.close()
        self.temp_dir.cleanup()

    def design(self, **overrides):
        design = {
            'dataset': 'research_dataset',
            'class': 'BOTH',
            'max_videos': 6,
            'random_seed': 31,
            'balance_mode': 'balanced',
            'manipulation_types': [],
            'device_profiles': ['low', 'mid'],
            'lighting_conditions': ['normal', 'dim'],
            'detector_configurations': ['CHROM-default'],
        }
        design.update(overrides)
        return design

    def make_batch_without_worker(self, design=None):
        with patch('src.experiments.runner.threading.Thread') as thread:
            batch = self.runner.create_experiment_batch(design or self.design())
        self.assertTrue(thread.called)
        return batch

    def complete_child(self, batch_id, child_id, approve=True, outcome='LIVE'):
        child_row = self.runner._execute(
            """
            SELECT condition_json, config_json
            FROM experiment_batch_children
            WHERE batch_id = ? AND experiment_id = ?
            """,
            (batch_id, child_id),
            fetch=True,
        )[0]
        config = json.loads(child_row['config_json'])
        selected_ids = config['selected_video_ids']
        videos_by_id = {
            video['video_id']: video for video in self.runner.dataset_manager.videos
        }
        started = '2026-12-03T02:00:00'
        experiment = {
            'id': child_id,
            'batch_id': batch_id,
            'config': {**config, 'experiment_id': child_id, 'batch_id': batch_id},
            'status': 'completed',
            'start_time': started,
            'end_time': started,
            'results': [],
            'errors': [],
            'error_history_known': True,
            'processed_count': len(selected_ids),
            'total_count': len(selected_ids),
            'progress': 100.0,
        }
        self.runner.experiments[child_id] = experiment
        self.runner._persist_experiment(experiment)
        for video_id in selected_ids:
            video = videos_by_id[video_id]
            row_outcome = outcome(video_id) if callable(outcome) else outcome
            self.runner.save_experiment_result(child_id, {
                'experiment_id': child_id,
                'video_id': video_id,
                'true_class': video['class'],
                'manipulation_type': video.get('manipulation_type'),
                'device_condition': config['device'],
                'lighting_condition': config['lighting'],
                'prediction': row_outcome,
                'detector_outcome': row_outcome,
                'success': True,
                'timestamp': started,
                'processing_time': 0.01,
            })
        self.runner._persist_batch_child_status(batch_id, child_id, 'completed')
        if approve:
            self.runner.review_experiment(
                child_id,
                'approved',
                'Test reviewer',
                'Synthetic fixture integrity verified.',
            )

    def complete_batch(self, batch_id, approve=True):
        child_rows = self.runner._execute(
            """
            SELECT experiment_id FROM experiment_batch_children
            WHERE batch_id = ? ORDER BY position
            """,
            (batch_id,),
            fetch=True,
        )
        for child in child_rows:
            self.complete_child(batch_id, child['experiment_id'], approve=approve)
        self.runner._persist_batch_status(batch_id, 'completed')
        return [child['experiment_id'] for child in child_rows]

    def test_batch_children_share_seed_and_exact_selected_video_ids(self):
        batch = self.make_batch_without_worker()
        rows = self.runner._execute(
            """
            SELECT experiment_id, config_json, condition_json
            FROM experiment_batch_children
            WHERE batch_id = ? ORDER BY position
            """,
            (batch['batch_id'],),
            fetch=True,
        )
        self.assertEqual(len(rows), 4)
        configs = [json.loads(row['config_json']) for row in rows]
        selected_ids = configs[0]['selected_video_ids']
        self.assertEqual(len(selected_ids), 6)
        self.assertTrue(all(config['selected_video_ids'] == selected_ids for config in configs))
        self.assertTrue(all(config['random_seed'] == 31 for config in configs))
        self.assertEqual(batch['design']['selected_video_ids'], selected_ids)

    def test_new_experiment_persists_empty_processing_error_history(self):
        with patch('src.experiments.runner.threading.Thread'):
            self.runner.run_experiment('EXP-ERROR-HISTORY', {
                'class': 'BOTH',
                'dataset': 'research_dataset',
                'device': 'mid',
                'lighting': 'normal',
                'max_videos': 2,
                'random_seed': 3,
            })
        row = self.runner._execute(
            'SELECT errors_json FROM experiments WHERE id = ?',
            ('EXP-ERROR-HISTORY',),
            fetch=True,
        )[0]
        self.assertEqual(json.loads(row['errors_json']), [])

    def test_pooled_gate_lists_children_without_approval(self):
        batch = self.make_batch_without_worker(self.design(
            device_profiles=['low'],
            lighting_conditions=['normal', 'dim'],
        ))
        child_ids = self.complete_batch(batch['batch_id'], approve=False)
        self.runner.review_experiment(
            child_ids[0],
            'approved',
            'Test reviewer',
            'Verified one child.',
        )

        validation = self.runner.get_valid_experiment_batch(batch['batch_id'])

        self.assertFalse(validation['valid'])
        self.assertEqual(
            [item['experiment_id'] for item in validation['unapproved_children']],
            [child_ids[1]],
        )
        self.assertIn(child_ids[1], validation['reason'])

    def test_pooled_gate_rejects_child_linked_to_another_batch(self):
        batch = self.make_batch_without_worker(self.design(
            device_profiles=['low'],
            lighting_conditions=['normal', 'dim'],
        ))
        child_ids = self.complete_batch(batch['batch_id'])
        self.runner._execute(
            'UPDATE experiments SET batch_id = ? WHERE id = ?',
            ('UNRELATED-BATCH', child_ids[1]),
        )

        validation = self.runner.get_valid_experiment_batch(batch['batch_id'])

        self.assertFalse(validation['valid'])
        self.assertTrue(any(
            item['experiment_id'] == child_ids[1]
            and 'not linked to this batch' in item['reason']
            for item in validation['invalid_children']
        ))

    def test_batch_cancellation_cannot_be_reported_complete_or_pooled(self):
        batch = self.make_batch_without_worker(self.design(
            device_profiles=['low'],
            lighting_conditions=['normal', 'dim'],
        ))
        cancelled = self.runner.cancel_experiment_batch(batch['batch_id'])
        self.assertEqual(cancelled['status'], 'cancelling')

        self.runner._run_experiment_batch(
            batch['batch_id'],
            self.runner._batch_cancel_events[batch['batch_id']],
        )
        status = self.runner.get_experiment_batch_status(batch['batch_id'])
        validation = self.runner.get_valid_experiment_batch(batch['batch_id'])

        self.assertEqual(status['status'], 'cancelled')
        self.assertFalse(validation['valid'])
        self.assertIn('only completed batches can be pooled', validation['reason'])
        self.assertTrue(all(child['status'] == 'cancelled' for child in status['children']))

    def test_cancelled_initialized_child_stays_cancelled(self):
        config = {
            'class': 'BOTH',
            'dataset': 'research_dataset',
            'device': 'mid',
            'lighting': 'normal',
            'max_videos': 2,
            'random_seed': 3,
        }
        with patch('src.experiments.runner.threading.Thread'):
            experiment = self.runner.run_experiment('EXP-CANCELLED', config)
        selected, _ = self.runner._select_videos(config)
        self.runner.cancel_experiment(experiment['id'])
        self.runner._run_experiment_thread(experiment['id'], selected)

        self.assertEqual(self.runner.experiments[experiment['id']]['status'], 'cancelled')
        self.assertFalse(self.runner.get_experiment_validity(experiment['id'])['valid_for_analysis'])


class FactorialStatisticsTests(unittest.TestCase):
    def make_children(self):
        fake_ids = [f'fake-{index}' for index in range(4)]
        real_ids = [f'real-{index}' for index in range(2)]
        outcomes = (
            ['LIVE'] * 4 + ['LIVE'] * 2,
            ['INCONCLUSIVE'] * 4 + ['INCONCLUSIVE'] * 2,
            ['INCONCLUSIVE', 'INCONCLUSIVE', 'LIVE', 'LIVE', 'LIVE', 'INCONCLUSIVE'],
            ['LIVE', 'INCONCLUSIVE', 'LIVE', 'INCONCLUSIVE', 'INCONCLUSIVE', 'LIVE'],
        )
        conditions = [
            ('low', 'normal'),
            ('low', 'dim'),
            ('mid', 'normal'),
            ('mid', 'dim'),
        ]
        children = []
        for index, ((device, lighting), labels) in enumerate(zip(conditions, outcomes)):
            results = []
            for video_id, outcome in zip(fake_ids + real_ids, labels):
                true_class = 'REAL' if video_id.startswith('real') else 'FAKE'
                results.append({
                    'video_id': video_id,
                    'true_class': true_class,
                    'detector_outcome': outcome,
                    'prediction': outcome,
                    'heart_rate_bpm': None,
                    'snr': None,
                    'signal_quality': None,
                    'physiological_consistency': None,
                })
            children.append({
                'experiment_id': f'EXP-{index}',
                'device_profile': device,
                'lighting_condition': lighting,
                'detector_configuration': 'CHROM-default',
                'results': results,
            })
        return children

    def test_friedman_uses_video_paired_outcomes_and_holm_posthoc(self):
        children = self.make_children()[:3]
        for result in children[0]['results']:
            result['detector_outcome'] = result['prediction'] = 'LIVE'
        for child in children[1:]:
            for result in child['results']:
                result['detector_outcome'] = result['prediction'] = 'INCONCLUSIVE'
        result = StatisticalAnalyzer().analyze_factorial_batch(
            'BATCH-TEST',
            children,
            {
                'device_profiles': ['low', 'mid'],
                'lighting_conditions': ['normal', 'dim'],
                'detector_configurations': ['CHROM-default'],
            },
        )
        test = result['factorial_tests']['fake_bypass']

        self.assertTrue(test['available'])
        self.assertEqual(test['paired_video_count'], 4)
        self.assertAlmostEqual(test['statistic'], 8.0, places=6)
        self.assertAlmostEqual(test['kendall_w'], 1.0, places=6)
        self.assertTrue(test['posthoc_comparisons'])
        self.assertTrue(all(
            'p_value_holm' in comparison
            for comparison in test['posthoc_comparisons']
        ))
        self.assertIn('same videos', test['assumptions'])

    def test_heatmap_shape_exclusions_wilson_intervals_and_research_note(self):
        children = self.make_children()
        children[0]['results'][0]['detector_outcome'] = 'ERROR'
        children[0]['results'][1]['detector_outcome'] = None
        children[0]['results'][1]['prediction'] = None
        result = StatisticalAnalyzer().analyze_factorial_batch(
            'BATCH-TEST',
            children,
            {
                'device_profiles': ['low', 'mid'],
                'lighting_conditions': ['normal', 'dim'],
                'detector_configurations': ['CHROM-default'],
            },
        )
        heatmap = result['heatmap_ready'][0]

        self.assertEqual(len(heatmap['cells']), 4)
        self.assertEqual(
            {(cell['device_profile'], cell['lighting_condition']) for cell in heatmap['cells']},
            {('low', 'normal'), ('low', 'dim'), ('mid', 'normal'), ('mid', 'dim')},
        )
        self.assertIsNotNone(result['conditions'][0]['bypass_rate']['confidence_interval_95_wilson'])
        self.assertEqual(result['conditions'][0]['exclusions']['error_outcomes'], 1)
        self.assertEqual(result['conditions'][0]['exclusions']['null_or_unsupported_outcomes'], 1)
        self.assertEqual(
            result['conditions'][0]['exclusions']['null_measurements']['heart_rate_bpm'],
            6,
        )
        self.assertEqual(result['research_note'], RESEARCH_NOTE)


if __name__ == '__main__':
    unittest.main()
