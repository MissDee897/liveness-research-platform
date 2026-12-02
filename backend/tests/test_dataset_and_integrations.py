import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src.analysis.statistics import StatisticalAnalyzer, _to_finite_score
from src.dataset.manager import DatasetManager
from src.deepfake_generator import DeepFakeGenerator
from src.obs_injector import OBSInjector


class Stage2AAnalysisTests(unittest.TestCase):
    def test_finite_score_validation(self):
        self.assertEqual(_to_finite_score(0.75), 0.75)
        self.assertEqual(_to_finite_score('0.25'), 0.25)
        self.assertIsNone(_to_finite_score(None))
        self.assertIsNone(_to_finite_score(True))
        self.assertIsNone(_to_finite_score('not-a-number'))
        self.assertIsNone(_to_finite_score(np.nan))
        self.assertIsNone(_to_finite_score(np.inf))
        self.assertIsNone(_to_finite_score(-np.inf))

    def test_anova_excludes_invalid_scores_and_keeps_inconclusive_scores(self):
        results = [
            {'device_condition': 'high', 'liveness_score': 0.9, 'prediction': 'LIVE'},
            {'device_condition': 'high', 'liveness_score': '0.8', 'prediction': 'LIVE'},
            {'device_condition': 'high', 'liveness_score': None, 'prediction': 'INCONCLUSIVE'},
            {'device_condition': 'low', 'liveness_score': 0.4, 'prediction': 'INCONCLUSIVE'},
            {'device_condition': 'low', 'liveness_score': 0.3, 'prediction': 'FAKE'},
            {'device_condition': 'low', 'liveness_score': np.nan, 'prediction': 'INCONCLUSIVE'},
            {'device_condition': 'low', 'liveness_score': np.inf, 'prediction': 'LIVE'},
        ]

        output = StatisticalAnalyzer().perform_anova(results, 'device')
        self.assertEqual(output['status'], 'completed')
        self.assertEqual(output['groups'], {'high': 2, 'low': 2})
        self.assertEqual(output['sample_size'], 4)
        self.assertEqual(output['excluded_score_count'], 3)

    def test_anova_insufficient_data_has_clear_status(self):
        output = StatisticalAnalyzer().perform_anova([
            {'device_condition': 'high', 'liveness_score': None},
            {'device_condition': 'low', 'liveness_score': np.inf},
            {'device_condition': 'low', 'liveness_score': 'invalid'},
        ], 'device')
        self.assertEqual(output['status'], 'insufficient_data')
        self.assertIn('at least two groups', output['error'].lower())
        self.assertEqual(output['excluded_score_count'], 3)

    def test_anova_empty_results_has_clear_status(self):
        output = StatisticalAnalyzer().perform_anova([], 'device')
        self.assertEqual(output['status'], 'insufficient_data')
        self.assertIn('no results', output['error'].lower())

    def test_tukey_filters_invalid_scores_and_includes_inconclusive(self):
        results = [
            {'device_condition': 'high', 'liveness_score': 0.9, 'prediction': 'LIVE'},
            {'device_condition': 'high', 'liveness_score': 0.8, 'prediction': 'INCONCLUSIVE'},
            {'device_condition': 'low', 'liveness_score': 0.4, 'prediction': 'INCONCLUSIVE'},
            {'device_condition': 'low', 'liveness_score': 0.3, 'prediction': 'FAKE'},
            {'device_condition': 'low', 'liveness_score': np.nan},
            {'device_condition': 'high', 'liveness_score': np.inf},
        ]

        output = StatisticalAnalyzer().perform_tukey_hsd(results, 'device')
        self.assertEqual(output['status'], 'completed')
        self.assertEqual(output['groups'], {'high': 2, 'low': 2})
        self.assertEqual(output['sample_size'], 4)
        self.assertEqual(output['excluded_score_count'], 2)
        self.assertTrue(output['comparisons'])

    def test_tukey_insufficient_data_has_clear_status(self):
        output = StatisticalAnalyzer().perform_tukey_hsd([
            {'device_condition': 'high', 'liveness_score': None},
            {'device_condition': 'low', 'liveness_score': np.inf},
        ], 'device')
        self.assertIn(output['status'], ('insufficient_groups', 'insufficient_data'))
        self.assertEqual(output['excluded_score_count'], 2)
        self.assertEqual(output['comparisons'], [])

    def test_csv_experiment_export_preserves_decisions_and_expands_nested_fields(self):
        record = {
            'experiment_id': 'EXP-TEST',
            'video_id': 'VID-1',
            'true_class': 'FAKE',
            'prediction': 'INCONCLUSIVE',
            'raw_detector_decision': 'LIVE',
            'detector_decision': None,
            'detector_success': False,
            'success': True,
            'liveness_score': 0.82,
            'device_condition': 'low',
            'lighting_condition': 'poor',
            'liveness_result': {
                'signal_quality': 0.75,
                'snr': 4.5,
                'heart_rate_bpm': 72.0,
                'physiological_consistency': 0.68,
                'peak_frequency': 1.2,
                'frames_processed': 300,
                'frames_detected': 290,
                'face_detected': True,
            },
        }

        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                os.chdir(tmpdir)
                filename = StatisticalAnalyzer().export_csv([record], 'experiment_results')
                with open(filename, newline='', encoding='utf-8') as handle:
                    rows = list(csv.DictReader(handle))
            finally:
                os.chdir(old_cwd)

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row['experiment_id'], 'EXP-TEST')
        self.assertEqual(row['prediction'], 'INCONCLUSIVE')
        self.assertEqual(row['raw_detector_decision'], 'LIVE')
        self.assertEqual(row['detector_decision'], '')
        self.assertEqual(row['liveness_score'], '0.82')
        self.assertEqual(row['liveness_result_signal_quality'], '0.75')
        self.assertEqual(row['liveness_result_snr'], '4.5')
        self.assertEqual(row['liveness_result_heart_rate_bpm'], '72.0')


class DatasetAndIntegrationTests(unittest.TestCase):
    def test_faceforensics_scan_maps_nested_paths_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / 'ff++'
            index_root = Path(tmpdir) / 'index'
            (root / 'original_sequences/youtube/c23/videos').mkdir(parents=True)
            (root / 'manipulated_sequences/DeepFakes/c23/videos').mkdir(parents=True)
            (root / 'original_sequences/youtube/c23/videos/real.mp4').touch()
            (root / 'manipulated_sequences/DeepFakes/c23/videos/fake.mp4').touch()
            manager = DatasetManager(str(index_root), dataset_root=str(root))

            with patch.object(manager, '_extract_video_info', side_effect=lambda path, label, split, manipulation_type=None, compression=None, dataset_source='FaceForensics++': {
                'path': str(path), 'class': label, 'manipulation_type': manipulation_type, 'compression': compression,
                'source': dataset_source, 'citation': manager.CITATION,
            }):
                result = manager.scan_faceforensics()

            self.assertEqual(result['summary']['real_count'], 1)
            self.assertEqual(result['summary']['fake_count'], 1)
            videos = manager.get_videos()
            self.assertEqual(videos[1]['manipulation_type'], 'DeepFakes')
            self.assertEqual(videos[1]['compression'], 'c23')
            with open(index_root / 'dataset_index.json', encoding='utf-8') as handle:
                self.assertEqual(json.load(handle)['source'], 'FaceForensics++')

    def test_tukey_hsd_output_format(self):
        results = [
            {'device_condition': 'high', 'liveness_score': 0.9},
            {'device_condition': 'high', 'liveness_score': 0.8},
            {'device_condition': 'low', 'liveness_score': 0.3},
            {'device_condition': 'low', 'liveness_score': 0.4},
        ]
        output = StatisticalAnalyzer().perform_tukey_hsd(results, 'device')
        self.assertEqual(output['test'], 'Tukey HSD')
        self.assertIn('comparisons', output)
        self.assertIn('group1', output['comparisons'][0])
        self.assertIn('reject', output['comparisons'][0])

    def test_obs_missing_installation_falls_back(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video = Path(tmpdir) / 'video.mp4'
            video.touch()
            injector = OBSInjector(config_path=str(Path(tmpdir) / 'missing.json'))
            with patch.object(injector, 'detect_obs', return_value={'installed': False, 'executable': None, 'message': 'missing'}):
                result = injector.inject_video(str(video))
            self.assertEqual(result['status'], 'fallback')
            self.assertTrue(result['used_direct_file_input'])

    def test_obs_status_states(self):
        injector = OBSInjector()
        with patch.object(injector, 'detect_obs', return_value={'installed': False}):
            self.assertEqual(injector.get_status()['status'], 'not_installed')
        with patch.object(injector, 'detect_obs', return_value={'installed': True}), patch.object(injector, '_connect_websocket', return_value=None):
            self.assertEqual(injector.get_status()['status'], 'not_running')
        websocket = MagicMock()
        with patch.object(injector, 'detect_obs', return_value={'installed': True}), patch.object(injector, '_connect_websocket', return_value=websocket), patch.object(injector, 'capture_virtual_camera', side_effect=RuntimeError('camera off')):
            self.assertEqual(injector.get_status()['status'], 'virtual_camera_not_started')

    def test_deepfake_missing_tool_fails_clearly(self):
        generator = DeepFakeGenerator()
        with patch.object(generator, '_resolve_tool', return_value=''):
            with self.assertRaises(FileNotFoundError) as error:
                generator.generate_with_deepfacelab('source.mp4', 'faces', 'output.mp4')
        self.assertIn('DeepFaceLab is not installed', str(error.exception))

    def test_deepfake_installed_tool_is_attempted(self):
        generator = DeepFakeGenerator()
        with patch.object(generator, '_resolve_tool', return_value='deepfacelab.exe'), patch.object(generator, '_check_gpu', return_value=True), patch('src.deepfake_generator.subprocess.run') as run:
            result = generator.generate_with_deepfacelab('source.mp4', 'faces', 'output.mp4')
        run.assert_called_once()
        self.assertEqual(result['tool'], 'DeepFaceLab')

    def test_to_finite_score(self):
        self.assertEqual(_to_finite_score(0.9), 0.9)
        self.assertEqual(_to_finite_score(1.2), 1.2)
        self.assertEqual(_to_finite_score(-0.1), -0.1)
        self.assertIsNone(_to_finite_score(np.nan))
        self.assertIsNone(_to_finite_score(np.inf))
        self.assertIsNone(_to_finite_score(-np.inf))

    def test_anova_and_tukey_on_finite_scores(self):
        results = [
            {'device_condition': 'high', 'liveness_score': 0.9},
            {'device_condition': 'high', 'liveness_score': 0.8},
            {'device_condition': 'low', 'liveness_score': 0.3},
            {'device_condition': 'low', 'liveness_score': 0.4},
        ]
        anova_result = StatisticalAnalyzer().perform_anova(results, 'device')
        self.assertEqual(anova_result['status'], 'completed')
        self.assertIn('f_statistic', anova_result)
        self.assertIn('p_value', anova_result)
        tukey_result = StatisticalAnalyzer().perform_tukey_hsd(results, 'device')
        self.assertIn('comparisons', tukey_result)
        self.assertGreater(len(tukey_result['comparisons']), 0)

    def test_csv_flattening(self):
        nested_data = [
            {'id': 1, 'name': 'Alice', 'scores': {'math': 90, 'science': 85}},
            {'id': 2, 'name': 'Bob', 'scores': {'math': 80, 'science': 90}},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            old_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                file_path = StatisticalAnalyzer().export_csv(nested_data, 'nested_test')
                with open(file_path, newline='', encoding='utf-8') as csvfile:
                    reader = csv.DictReader(csvfile)
                    rows = list(reader)
            finally:
                os.chdir(old_cwd)
            self.assertEqual(len(rows), 2)
            self.assertIn('id', rows[0])
            self.assertIn('name', rows[0])
            self.assertIn('scores_math', rows[0])
            self.assertIn('scores_science', rows[0])
            self.assertEqual(rows[0]['name'], 'Alice')
            self.assertEqual(rows[1]['name'], 'Bob')


class Stage2BApiTests(unittest.TestCase):
    def setUp(self):
        from app import app
        self.app = app
        self.client = app.test_client()

    def test_statistics_payload_contains_outcomes_and_resolved_metrics(self):
        import app as app_module
        records = [
            {'true_class': 'REAL', 'prediction': 'LIVE', 'device_condition': 'high', 'lighting_condition': 'optimal', 'liveness_score': 0.9},
            {'true_class': 'REAL', 'prediction': 'INCONCLUSIVE', 'device_condition': 'low', 'lighting_condition': 'poor', 'liveness_score': 0.4},
            {'true_class': 'FAKE', 'prediction': 'LIVE', 'device_condition': 'mid', 'lighting_condition': 'moderate', 'liveness_score': 0.7},
            {'true_class': 'FAKE', 'prediction': 'FAKE', 'device_condition': 'mid', 'lighting_condition': 'moderate', 'liveness_score': 0.2},
        ]
        with patch.object(app_module.experiment_runner, 'get_results', return_value=records):
            response = self.client.get('/api/statistics')

        self.assertEqual(response.status_code, 200)
        data = response.get_json()['data']
        self.assertEqual(data['outcome_summary']['live_count'], 2)
        self.assertEqual(data['outcome_summary']['fake_count'], 1)
        self.assertEqual(data['outcome_summary']['inconclusive_count'], 1)
        self.assertAlmostEqual(data['far']['far'], 0.5)
        self.assertAlmostEqual(data['frr']['frr'], 0.0)
        self.assertEqual(data['confusion_matrix']['row_labels'], ['REAL', 'FAKE'])
        self.assertEqual(data['confusion_matrix']['column_labels'], ['LIVE', 'FAKE', 'INCONCLUSIVE'])

    def test_dashboard_payload_contains_separate_outcome_counts_and_rates(self):
        import app as app_module
        records = [
            {'true_class': 'REAL', 'prediction': 'LIVE'},
            {'true_class': 'REAL', 'prediction': 'INCONCLUSIVE'},
            {'true_class': 'FAKE', 'prediction': 'FAKE'},
        ]
        with patch.object(app_module.experiment_runner, 'get_results', return_value=records), \
             patch.object(app_module.dataset_manager, 'get_dataset_info', return_value={
                 'video_counts': {'total': 400, 'real': 200, 'fake': 200},
                 'source': 'FaceForensics++',
                 'citation': 'Rössler et al. (2019)',
             }):
            response = self.client.get('/api/dashboard')

        self.assertEqual(response.status_code, 200)
        results = response.get_json()['data']['results']
        self.assertEqual(results['live_count'], 1)
        self.assertEqual(results['fake_count'], 1)
        self.assertEqual(results['inconclusive_count'], 1)
        self.assertEqual(results['far'], 0.0)
        self.assertEqual(results['frr'], 0.0)
        self.assertEqual(results['outcome_summary']['resolved_count'], 2)


if __name__ == '__main__':
    unittest.main()