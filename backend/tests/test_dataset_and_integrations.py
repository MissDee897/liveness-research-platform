import csv
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src.analysis.statistics import StatisticalAnalyzer, _to_finite_score
from src.dataset.manager import DatasetManager, IndexOverwriteError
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

    def test_wilson_interval_matches_known_five_of_ten_value(self):
        interval = StatisticalAnalyzer.wilson_confidence_interval(5, 10)

        self.assertAlmostEqual(interval['lower'], 0.2366, places=4)
        self.assertAlmostEqual(interval['upper'], 0.7634, places=4)

    def test_both_policy_rates_use_valid_denominators_and_count_errors(self):
        results = [
            {'true_class': 'FAKE', 'detector_outcome': 'LIVE'},
            {'true_class': 'FAKE', 'detector_outcome': 'INCONCLUSIVE'},
            {'true_class': 'FAKE', 'detector_outcome': 'ERROR'},
            {'true_class': 'REAL', 'detector_outcome': 'LIVE'},
            {'true_class': 'REAL', 'detector_outcome': 'INCONCLUSIVE'},
            {'true_class': 'REAL', 'detector_outcome': 'ERROR'},
        ]

        output = StatisticalAnalyzer().calculate_policy_rates(results)
        self.assertEqual(output['fail_closed']['policy_name'], 'fail-closed')
        self.assertEqual(output['fail_open']['policy_name'], 'fail-open')
        self.assertEqual(output['fail_closed']['far']['numerator'], 1)
        self.assertEqual(output['fail_closed']['far']['denominator'], 2)
        self.assertEqual(output['fail_closed']['far']['rate'], 0.5)
        self.assertEqual(output['fail_open']['far']['numerator'], 2)
        self.assertEqual(output['fail_open']['far']['denominator'], 2)
        self.assertEqual(output['fail_open']['far']['rate'], 1.0)
        self.assertEqual(output['fail_closed']['frr']['rate'], 0.5)
        self.assertEqual(output['fail_open']['frr']['rate'], 0.0)
        self.assertEqual(output['error_count'], {'REAL': 1, 'FAKE': 1, 'total': 2})
        self.assertEqual(output['fail_closed']['far']['error_count'], 1)
        self.assertIsNotNone(output['fail_closed']['far']['confidence_interval_95_wilson'])

    def test_mann_whitney_comparison_counts_null_and_error_exclusions(self):
        results = [
            {'true_class': 'REAL', 'detector_outcome': 'LIVE', 'heart_rate_bpm': 60.0},
            {'true_class': 'REAL', 'detector_outcome': 'LIVE', 'heart_rate_bpm': None},
            {'true_class': 'REAL', 'detector_outcome': 'ERROR', 'heart_rate_bpm': 80.0},
            {'true_class': 'FAKE', 'detector_outcome': 'LIVE', 'heart_rate_bpm': 72.0},
            {'true_class': 'FAKE', 'detector_outcome': 'LIVE', 'heart_rate_bpm': None},
        ]

        comparison = StatisticalAnalyzer().compare_physiological_metrics(
            results
        )['comparisons']['heart_rate_bpm']
        self.assertEqual(comparison['status'], 'completed')
        self.assertEqual(comparison['real_count'], 1)
        self.assertEqual(comparison['fake_count'], 1)
        self.assertEqual(comparison['null_excluded_count'], 2)
        self.assertEqual(comparison['error_excluded_count'], 1)
        self.assertEqual(comparison['excluded_count'], 3)
        self.assertEqual(comparison['rank_biserial_effect_size'], -1.0)

    def test_per_manipulation_rates_keep_error_count_separate(self):
        results = [
            {'true_class': 'FAKE', 'detector_outcome': 'LIVE', 'manipulation_type': 'Deepfakes'},
            {'true_class': 'FAKE', 'detector_outcome': 'INCONCLUSIVE', 'manipulation_type': 'Deepfakes'},
            {'true_class': 'FAKE', 'detector_outcome': 'ERROR', 'manipulation_type': 'Deepfakes'},
            {'true_class': 'FAKE', 'detector_outcome': 'LIVE', 'manipulation_type': 'FaceSwap'},
        ]

        breakdown = StatisticalAnalyzer().calculate_attack_rates(
            results
        )['per_manipulation_type']
        self.assertEqual(breakdown['Deepfakes']['total_count'], 3)
        self.assertEqual(breakdown['Deepfakes']['valid_count'], 2)
        self.assertEqual(breakdown['Deepfakes']['error_count'], 1)
        self.assertEqual(breakdown['Deepfakes']['bypass_rate']['rate'], 0.5)
        self.assertEqual(breakdown['Deepfakes']['inconclusive_rate']['rate'], 0.5)
        self.assertEqual(breakdown['FaceSwap']['bypass_rate']['denominator'], 1)

    def test_confusion_matrix_retains_inconclusive_and_error(self):
        analyzer = StatisticalAnalyzer()
        results = [
            {'true_class': 'REAL', 'detector_outcome': 'INCONCLUSIVE'},
            {'true_class': 'FAKE', 'detector_outcome': 'ERROR'},
            {'true_class': 'FAKE', 'detector_outcome': 'FAKE'},
        ]
        matrix = analyzer.confusion_matrix(results)

        self.assertEqual(
            matrix['column_labels'],
            ['LIVE', 'INCONCLUSIVE', 'ERROR'],
        )
        self.assertEqual(matrix['matrix'], [[0, 1, 0], [0, 0, 1]])
        self.assertEqual(matrix['ignored_count'], 1)
        summary = analyzer.outcome_summary(results)
        self.assertEqual(summary['unsupported_outcome_count'], 1)
        self.assertNotIn('fake_count', summary)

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

    def test_obs_never_reports_injection_without_switching_a_source(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video = Path(tmpdir) / 'video.mp4'
            video.touch()
            injector = OBSInjector(config_path=str(Path(tmpdir) / 'missing.json'))
            with patch.object(injector, 'detect_obs', return_value={'installed': True, 'executable': 'obs64.exe'}), \
                    patch.object(injector, 'launch_obs') as launch_obs, \
                    patch.object(injector, '_connect_websocket') as connect_websocket:
                result = injector.inject_video(str(video))
            self.assertEqual(result['status'], 'not_injected')
            self.assertFalse(result['success'])
            self.assertFalse(result['used_direct_file_input'])
            self.assertIn('not implemented', result['message'])
            launch_obs.assert_not_called()
            connect_websocket.assert_not_called()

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


class DatasetIntegrityPhaseOneTests(unittest.TestCase):
    def create_manager(self, root: Path, count: int = 100):
        data_path = root / 'data'
        data_path.mkdir(parents=True)
        dataset_root = root / 'dataset-original'
        videos = [
            {
                'video_id': f'video-{index}',
                'path': str(dataset_root / f'video-{index}.mp4'),
                'class': 'REAL' if index % 2 == 0 else 'FAKE',
                'label': 'REAL' if index % 2 == 0 else 'FAKE',
                'manipulation_type': 'Face2Face' if index % 2 else None,
            }
            for index in range(count)
        ]
        index_path = data_path / 'dataset_index.json'
        index_path.write_text(json.dumps({
            'dataset_path': str(dataset_root),
            'videos': videos,
        }), encoding='utf-8')
        return DatasetManager(base_path=str(data_path)), index_path

    @staticmethod
    def scanned_videos(count: int):
        return [
            {
                'video_id': f'new-{index}',
                'path': f'new-{index}.mp4',
                'class': 'REAL' if index % 2 == 0 else 'FAKE',
            }
            for index in range(count)
        ]

    def test_rescan_refuses_empty_result_even_when_forced(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager, index_path = self.create_manager(Path(tmpdir))
            original = index_path.read_bytes()

            with self.assertRaises(IndexOverwriteError) as raised:
                manager._finish_scan([], [], [], force=True, scanned_root='temporary-root')

            self.assertEqual(raised.exception.current_count, 100)
            self.assertEqual(raised.exception.new_count, 0)
            self.assertEqual(raised.exception.threshold, 50)
            self.assertIn('temporary-root', str(raised.exception))
            self.assertEqual(index_path.read_bytes(), original)
            self.assertEqual(list(index_path.parent.glob('dataset_index_backup_*.json')), [])

    def test_rescan_rejects_49_percent_and_accepts_50_percent_with_verified_backup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager, index_path = self.create_manager(Path(tmpdir))
            original = index_path.read_bytes()
            with self.assertRaises(IndexOverwriteError):
                manager._finish_scan(self.scanned_videos(49), self.scanned_videos(25), self.scanned_videos(24))
            self.assertEqual(index_path.read_bytes(), original)

            videos = self.scanned_videos(50)
            result = manager._finish_scan(videos, videos[:25], videos[25:])
            backup_path = Path(result['backup_path'])
            self.assertTrue(backup_path.is_file())
            self.assertEqual(backup_path.read_bytes(), original)
            self.assertEqual(
                hashlib.sha256(backup_path.read_bytes()).hexdigest(),
                hashlib.sha256(original).hexdigest(),
            )
            self.assertEqual(len(manager.get_videos()), 50)
            self.assertEqual(result['threshold'], 50)

    def test_forced_small_rescan_is_logged_and_allowed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager, _ = self.create_manager(Path(tmpdir))
            videos = self.scanned_videos(49)
            with self.assertLogs('src.dataset.manager', level='WARNING') as logs:
                manager._finish_scan(
                    videos,
                    videos[:24],
                    videos[24:],
                    force=True,
                    scanned_root='explicit-forced-root',
                )
            self.assertTrue(any('Forced dataset-index overwrite' in line for line in logs.output))
            self.assertTrue(any('explicit-forced-root' in line for line in logs.output))

    def test_rescan_dry_run_reports_refusal_without_writing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager, index_path = self.create_manager(Path(tmpdir))
            original = index_path.read_bytes()
            videos = self.scanned_videos(49)
            result = manager._finish_scan(
                videos,
                videos[:24],
                videos[24:],
                dry_run=True,
                scanned_root='temporary-dry-run-root',
            )
            self.assertFalse(result['write_allowed'])
            self.assertEqual(result['current_count'], 100)
            self.assertEqual(result['new_count'], 49)
            self.assertEqual(result['threshold'], 50)
            self.assertIn('temporary-dry-run-root', result['write_refusal'])
            self.assertEqual(index_path.read_bytes(), original)
            self.assertEqual(list(index_path.parent.glob('dataset_index_backup_*.json')), [])
            self.assertEqual(list(index_path.parent.glob('*.tmp')), [])

    def test_file_verification_reports_missing_indexed_paths_without_opening_media(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager, _ = self.create_manager(Path(tmpdir), count=2)
            existing_path = Path(manager.get_videos()[0]['path'])
            existing_path.parent.mkdir(parents=True, exist_ok=True)
            existing_path.write_bytes(b'not-opened-as-media')

            result = manager.verify_files()

            self.assertEqual(result['indexed_count'], 2)
            self.assertEqual(result['existing_file_count'], 1)
            self.assertEqual(result['missing_file_count'], 1)
            self.assertFalse(result['verified'])
            self.assertEqual(result['missing_files'][0]['video_id'], 'video-1')

    def test_index_replace_is_atomic_and_paths_follow_configured_dataset_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manager, index_path = self.create_manager(root)
            old_root = root / 'dataset-original'
            new_root = root / 'dataset-rebased'
            with patch.dict(os.environ, {'FACEFORENSICS_ROOT': str(new_root)}):
                rebased_manager = DatasetManager(base_path=str(index_path.parent))
                indexed = rebased_manager.get_videos()[0]
                self.assertEqual(
                    Path(indexed['path']),
                    new_root / 'video-0.mp4',
                )
                self.assertFalse((new_root / 'original').exists())
                self.assertFalse((new_root / 'manipulated').exists())

            videos = self.scanned_videos(50)
            original_replace = os.replace
            observed = {}

            def verify_before_replace(source, destination):
                with index_path.open('r', encoding='utf-8') as handle:
                    observed['old_count'] = len(json.load(handle)['videos'])
                with open(source, 'r', encoding='utf-8') as handle:
                    observed['new_count'] = len(json.load(handle)['videos'])
                return original_replace(source, destination)

            with patch('src.dataset.manager.os.replace', side_effect=verify_before_replace):
                manager._finish_scan(videos, videos[:25], videos[25:])
            self.assertEqual(observed, {'old_count': 100, 'new_count': 50})

    def test_rescan_fraction_configuration_must_be_between_zero_and_one(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.dict(os.environ, {'RESCAN_MIN_RETAIN_FRACTION': '1.1'}):
                with self.assertRaisesRegex(ValueError, 'from 0 to 1'):
                    DatasetManager(base_path=str(Path(tmpdir) / 'data'))


class Stage2BApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = tempfile.TemporaryDirectory()
        cls.previous_data_path = os.environ.get('DATA_PATH')
        cls.previous_experiment_db_path = os.environ.get('EXPERIMENT_DB_PATH')
        os.environ['DATA_PATH'] = str(Path(cls.tempdir.name) / 'data')
        os.environ['EXPERIMENT_DB_PATH'] = str(Path(cls.tempdir.name) / 'experiments.db')

        from app import app
        import app as app_module
        cls.app = app
        cls.app_module = app_module

    @classmethod
    def tearDownClass(cls):
        cls.app_module.experiment_runner.close()
        if cls.previous_data_path is None:
            os.environ.pop('DATA_PATH', None)
        else:
            os.environ['DATA_PATH'] = cls.previous_data_path
        if cls.previous_experiment_db_path is None:
            os.environ.pop('EXPERIMENT_DB_PATH', None)
        else:
            os.environ['EXPERIMENT_DB_PATH'] = cls.previous_experiment_db_path
        cls.tempdir.cleanup()

    def setUp(self):
        self.client = self.app.test_client()

    def test_dataset_scan_routes_validate_force_and_report_safe_refusals(self):
        manager = self.app_module.dataset_manager
        with patch.object(manager, 'scan_dataset', return_value={'new_count': 100}) as scan:
            response = self.client.post('/api/dataset/scan', json={'force': True})
        self.assertEqual(response.status_code, 200)
        scan.assert_called_once_with(None, None, force=True)

        invalid = self.client.post('/api/dataset/scan', json={'force': 'true'})
        self.assertEqual(invalid.status_code, 400)

        refusal = IndexOverwriteError(
            100,
            49,
            50,
            'temporary-dataset-root',
            'Refusing unsafe scan.',
        )
        with patch.object(manager, 'rescan', side_effect=refusal):
            rejected = self.client.post('/api/dataset/rescan', json={})
        self.assertEqual(rejected.status_code, 409)
        self.assertEqual(rejected.get_json()['data']['current_count'], 100)
        self.assertEqual(rejected.get_json()['data']['new_count'], 49)
        self.assertEqual(rejected.get_json()['data']['threshold'], 50)
        self.assertIn('temporary-dataset-root', rejected.get_json()['error'])

    def test_rescan_dry_run_and_force_are_passed_to_manager(self):
        manager = self.app_module.dataset_manager
        with patch.object(manager, 'rescan', return_value={
            'dry_run': True,
            'write_allowed': False,
            'current_count': 100,
            'new_count': 49,
        }) as rescan:
            response = self.client.post(
                '/api/dataset/rescan',
                json={'dry_run': True, 'force': True},
            )
        self.assertEqual(response.status_code, 200)
        rescan.assert_called_once_with(dry_run=True, force=True)
        self.assertFalse(response.get_json()['data']['write_allowed'])

    def test_dataset_file_verification_route_is_read_only(self):
        expected = {
            'indexed_count': 2,
            'existing_file_count': 1,
            'missing_file_count': 1,
            'verified': False,
        }
        with patch.object(
            self.app_module.dataset_manager,
            'verify_files',
            return_value=expected,
        ) as verify:
            response = self.client.get('/api/dataset/verify-files')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['data'], expected)
        verify.assert_called_once_with()

    def test_selection_preview_returns_counts_without_creating_an_experiment(self):
        videos = [
            {'video_id': 'real-1', 'class': 'REAL'},
            {'video_id': 'real-2', 'class': 'REAL'},
            {'video_id': 'fake-1', 'class': 'FAKE', 'manipulation_type': 'Deepfakes'},
            {'video_id': 'fake-2', 'class': 'FAKE', 'manipulation_type': 'FaceSwap'},
        ]
        runner = self.app_module.experiment_runner
        existing_ids = set(runner.experiments)
        with patch.object(self.app_module.dataset_manager, 'get_videos', return_value=videos):
            response = self.client.post('/api/experiments/preview-selection', json={
                'config': {
                    'class': 'BOTH',
                    'dataset': 'research_dataset',
                    'max_videos': 4,
                    'random_seed': 17,
                    'balance_mode': 'balanced',
                    'manipulation_types': [],
                },
            })
        self.assertEqual(response.status_code, 200)
        selection = response.get_json()['data']
        self.assertEqual(selection['total_selected'], 4)
        self.assertEqual(selection['class_counts'], {'REAL': 2, 'FAKE': 2})
        self.assertEqual(set(selection['selected_video_ids']), {
            'real-1', 'real-2', 'fake-1', 'fake-2',
        })
        self.assertEqual(set(runner.experiments), existing_ids)

    def add_experiment(self, experiment_id, records, status='completed', total_count=None):
        runner = self.app_module.experiment_runner
        total_count = len(records) if total_count is None else total_count
        experiment = {
            'id': experiment_id,
            'config': {
                'class': 'BOTH',
                'device': 'mid',
                'lighting': 'optimal',
            },
            'status': status,
            'start_time': '2026-12-02T00:00:00',
            'end_time': '2026-12-02T00:01:00',
            'results': [],
            'errors': [],
            'error_history_known': True,
            'processed_count': len(records),
            'total_count': total_count,
            'progress': 100.0,
        }
        runner.experiments[experiment_id] = experiment
        runner._persist_experiment(experiment)
        for index, record in enumerate(records):
            stored = {
                'experiment_id': experiment_id,
                'video_id': f'{experiment_id}-video-{index}',
                'device_condition': 'mid',
                'lighting_condition': 'optimal',
                'success': True,
                **record,
            }
            runner.save_experiment_result(experiment_id, stored)
            experiment['results'].append(stored)
        return experiment

    def test_statistics_payload_contains_outcomes_and_resolved_metrics(self):
        records = [
            {'true_class': 'REAL', 'prediction': 'LIVE', 'device_condition': 'high', 'lighting_condition': 'optimal', 'liveness_score': 0.9},
            {'true_class': 'REAL', 'prediction': 'INCONCLUSIVE', 'device_condition': 'low', 'lighting_condition': 'poor', 'liveness_score': 0.4},
            {'true_class': 'FAKE', 'prediction': 'LIVE', 'detector_outcome': 'LIVE', 'attack_outcome': 'BYPASS', 'device_condition': 'mid', 'lighting_condition': 'moderate', 'liveness_score': 0.7},
            {'true_class': 'FAKE', 'prediction': 'INCONCLUSIVE', 'detector_outcome': 'INCONCLUSIVE', 'attack_outcome': 'INCONCLUSIVE', 'device_condition': 'mid', 'lighting_condition': 'moderate', 'liveness_score': 0.2},
        ]
        experiment_id = 'EXP-API-STATISTICS'
        self.add_experiment(experiment_id, records)
        review = self.client.post(
            f'/api/experiments/{experiment_id}/review',
            json={
                'decision': 'approved',
                'reviewer': 'Researcher',
                'reason': 'Verified sample records.',
            },
        )
        self.assertEqual(review.status_code, 200)
        response = self.client.get('/api/statistics', query_string={'experiment_id': experiment_id})

        self.assertEqual(response.status_code, 200)
        data = response.get_json()['data']
        self.assertEqual(data['experiment_id'], experiment_id)
        self.assertEqual(data['outcome_summary']['live_count'], 2)
        self.assertEqual(data['outcome_summary']['unsupported_outcome_count'], 0)
        self.assertEqual(data['outcome_summary']['inconclusive_count'], 2)
        self.assertAlmostEqual(data['far']['far'], 0.5)
        self.assertAlmostEqual(data['frr']['frr'], 0.5)
        self.assertEqual(data['policy_rates']['fail_open']['far']['rate'], 1.0)
        self.assertEqual(data['policy_rates']['fail_open']['frr']['rate'], 0.0)
        self.assertEqual(data['attack_metrics']['bypass_rate']['denominator'], 2)
        self.assertEqual(data['research_note'], 'A missing or weak signal is not proof of synthetic origin.')
        self.assertEqual(data['confusion_matrix']['row_labels'], ['REAL', 'FAKE'])
        self.assertEqual(data['confusion_matrix']['column_labels'], ['LIVE', 'INCONCLUSIVE', 'ERROR'])

    def test_dashboard_payload_contains_separate_outcome_counts_and_rates(self):
        records = [
            {'true_class': 'REAL', 'prediction': 'LIVE'},
            {'true_class': 'REAL', 'prediction': 'INCONCLUSIVE'},
            {'true_class': 'FAKE', 'prediction': 'INCONCLUSIVE'},
        ]
        experiment_id = 'EXP-API-DASHBOARD'
        self.add_experiment(experiment_id, records)
        self.app_module.experiment_runner.review_experiment(
            experiment_id, 'approved', 'Researcher', 'Verified sample records.'
        )
        with patch.object(self.app_module.dataset_manager, 'get_dataset_info', return_value={
                 'video_counts': {'total': 400, 'real': 200, 'fake': 200},
                 'source': 'FaceForensics++',
                 'citation': 'Rössler et al. (2019)',
             }):
            response = self.client.get(
                '/api/dashboard',
                query_string={'experiment_id': experiment_id},
            )

        self.assertEqual(response.status_code, 200)
        results = response.get_json()['data']['results']
        self.assertEqual(results['live_count'], 1)
        self.assertEqual(results['unsupported_outcome_count'], 0)
        self.assertEqual(results['inconclusive_count'], 2)
        self.assertEqual(results['far'], 0.0)
        self.assertEqual(results['frr'], 0.5)
        self.assertEqual(results['outcome_summary']['resolved_count'], 1)
        self.assertIn('policy_rates', results)
        self.assertEqual(results['error_count'], 0)

    def test_analysis_endpoints_reject_caller_supplied_results(self):
        endpoints = (
            '/api/analysis/accuracy',
            '/api/analysis/far',
            '/api/analysis/frr',
            '/api/analysis/anova',
            '/api/analysis/tukey-hsd',
            '/api/analysis/confusion-matrix',
        )
        for endpoint in endpoints:
            with self.subTest(endpoint=endpoint):
                response = self.client.post(endpoint, json={
                    'results': [
                        {'true_class': 'FAKE', 'prediction': 'LIVE'},
                    ],
                    'experiment_id': 'EXP-UNREVIEWED',
                })
                self.assertEqual(response.status_code, 400)
                self.assertIn('loaded and validated by the server', response.get_json()['error'])

    def test_result_export_rejects_caller_supplied_rows_and_unreviewed_runs(self):
        supplied_rows = self.client.post('/api/export/csv', json={
            'type': 'results',
            'experiment_id': 'EXP-API-UNREVIEWED',
            'data': [{'experiment_id': 'EXP-API-UNREVIEWED', 'prediction': 'LIVE'}],
        })
        self.assertEqual(supplied_rows.status_code, 400)
        self.assertIn('loaded and validated by the server', supplied_rows.get_json()['error'])

        custom_type_rows = self.client.post('/api/export/csv', json={
            'type': 'custom_export',
            'data': [{'experiment_id': 'EXP-API-UNREVIEWED', 'prediction': 'LIVE'}],
        })
        self.assertEqual(custom_type_rows.status_code, 400)

        experiment_id = 'EXP-API-EXPORT-UNREVIEWED'
        self.add_experiment(experiment_id, [
            {'true_class': 'REAL', 'prediction': 'LIVE'},
        ])
        unreviewed = self.client.post('/api/export/csv', json={
            'type': 'results',
            'experiment_id': experiment_id,
        })
        self.assertEqual(unreviewed.status_code, 409)
        self.assertEqual(
            unreviewed.get_json()['data']['review_status'],
            'review_required',
        )

    def test_unreviewed_experiment_is_rejected_by_all_analysis_endpoints(self):
        experiment_id = 'EXP-API-UNREVIEWED'
        self.add_experiment(experiment_id, [
            {'true_class': 'REAL', 'prediction': 'LIVE', 'liveness_score': 0.8},
            {'true_class': 'FAKE', 'prediction': 'INCONCLUSIVE', 'liveness_score': 0.4},
        ])
        endpoints = (
            '/api/analysis/accuracy',
            '/api/analysis/far',
            '/api/analysis/frr',
            '/api/analysis/anova',
            '/api/analysis/tukey-hsd',
            '/api/analysis/confusion-matrix',
        )
        for endpoint in endpoints:
            with self.subTest(endpoint=endpoint):
                response = self.client.post(endpoint, json={'experiment_id': experiment_id})
                self.assertEqual(response.status_code, 409)
                self.assertEqual(response.get_json()['data']['review_status'], 'review_required')

    def test_analysis_endpoint_rejects_experiment_with_failed_persisted_result(self):
        experiment_id = 'EXP-API-FAILED-RESULT'
        self.add_experiment(experiment_id, [
            {'true_class': 'REAL', 'prediction': 'LIVE'},
            {'true_class': 'FAKE', 'prediction': 'INCONCLUSIVE'},
        ])
        runner = self.app_module.experiment_runner
        runner._connection.execute(
            """
            UPDATE experiment_results
            SET success = 0
            WHERE experiment_id = ? AND video_id = ?
            """,
            (experiment_id, f'{experiment_id}-video-0'),
        )
        runner._connection.commit()

        response = self.client.post(
            '/api/analysis/accuracy',
            json={'experiment_id': experiment_id},
        )

        self.assertEqual(response.status_code, 409)
        data = response.get_json()['data']
        self.assertFalse(data['valid_for_analysis'])
        self.assertEqual(data['review_status'], 'invalid_integrity')
        self.assertEqual(data['integrity']['failed_result_count'], 1)

    def test_invalid_historical_run_is_preserved_and_excluded_from_analysis(self):
        experiment_id = 'EXP-20261202-155914'
        records = [
            {'true_class': 'FAKE', 'prediction': 'FAKE'}
            for _ in range(20)
        ]
        self.add_experiment(
            experiment_id,
            records,
            status='cancelled',
            total_count=400,
        )
        runner = self.app_module.experiment_runner
        before = runner._connection.execute(
            'SELECT COUNT(*) FROM experiment_results WHERE experiment_id = ?',
            (experiment_id,),
        ).fetchone()[0]

        statistics = self.client.get(
            '/api/statistics',
            query_string={'experiment_id': experiment_id},
        )
        raw_results = self.client.get(
            '/api/results',
            query_string={'experiment_id': experiment_id},
        )
        after = runner._connection.execute(
            'SELECT COUNT(*) FROM experiment_results WHERE experiment_id = ?',
            (experiment_id,),
        ).fetchone()[0]

        self.assertEqual(statistics.status_code, 409)
        self.assertEqual(raw_results.status_code, 200)
        self.assertEqual(len(raw_results.get_json()['data']), 20)
        self.assertEqual(
            raw_results.get_json()['research_status']['review_status'],
            'invalid_known_defect',
        )
        self.assertEqual(before, 20)
        self.assertEqual(after, before)

        clear_response = self.client.delete('/api/experiments/clear')
        self.assertEqual(clear_response.status_code, 409)
        preserved_after_clear = runner._connection.execute(
            'SELECT COUNT(*) FROM experiment_results WHERE experiment_id = ?',
            (experiment_id,),
        ).fetchone()[0]
        self.assertEqual(preserved_after_clear, 20)

    def test_statistics_dashboard_and_report_require_a_reviewed_run(self):
        experiment_id = 'EXP-API-REVIEW-GATE'
        self.add_experiment(experiment_id, [
            {'true_class': 'REAL', 'prediction': 'LIVE', 'liveness_score': 0.8},
        ])

        for path in ('/api/statistics', '/api/dashboard', '/api/report'):
            with self.subTest(path=path):
                missing_id = self.client.get(path)
                self.assertEqual(missing_id.status_code, 400)
                unreviewed = self.client.get(path, query_string={'experiment_id': experiment_id})
                self.assertEqual(unreviewed.status_code, 409)

        raw = self.client.get('/api/results', query_string={'experiment_id': experiment_id})
        self.assertEqual(raw.status_code, 200)
        self.assertEqual(len(raw.get_json()['data']), 1)
        self.assertFalse(raw.get_json()['research_status']['valid_for_analysis'])

    def test_review_endpoint_rejects_integrity_failures(self):
        experiment_id = 'EXP-API-INCOMPLETE-REVIEW'
        self.add_experiment(
            experiment_id,
            [{'true_class': 'REAL', 'prediction': 'LIVE'}],
            total_count=2,
        )
        response = self.client.post(
            f'/api/experiments/{experiment_id}/review',
            json={
                'decision': 'approved',
                'reviewer': 'Researcher',
                'reason': 'Attempted review.',
            },
        )
        self.assertEqual(response.status_code, 409)
        self.assertFalse(
            self.app_module.experiment_runner.get_experiment_validity(
                experiment_id
            )['valid_for_analysis']
        )

    def test_approved_analysis_is_isolated_by_experiment_id(self):
        first_id = 'EXP-API-ISOLATED-FIRST'
        second_id = 'EXP-API-ISOLATED-SECOND'
        self.add_experiment(first_id, [
            {'true_class': 'REAL', 'prediction': 'LIVE', 'liveness_score': 0.9},
        ])
        self.add_experiment(second_id, [
            {'true_class': 'FAKE', 'prediction': 'LIVE', 'liveness_score': 0.2},
        ])
        self.app_module.experiment_runner.review_experiment(
            first_id,
            'approved',
            'Researcher',
            'First experiment reviewed.',
        )

        response = self.client.post(
            '/api/analysis/accuracy',
            json={'experiment_id': first_id},
        )
        result_response = self.client.get(
            '/api/results',
            query_string={'experiment_id': first_id},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['data']['experiment_id'], first_id)
        self.assertEqual(response.get_json()['data']['sample_size'], 1)
        self.assertTrue(all(
            row['experiment_id'] == first_id
            for row in result_response.get_json()['data']
        ))
        self.assertFalse(
            self.app_module.experiment_runner.get_valid_results(second_id)['valid']
        )

    def test_approved_experiment_results_can_be_retrieved_and_exported(self):
        experiment_id = 'EXP-API-APPROVED-EXPORT'
        self.add_experiment(experiment_id, [
            {'true_class': 'REAL', 'prediction': 'LIVE'},
            {'true_class': 'FAKE', 'prediction': 'FAKE'},
            {'true_class': 'REAL', 'prediction': 'INCONCLUSIVE'},
        ])
        self.app_module.experiment_runner.review_experiment(
            experiment_id,
            'approved',
            'Researcher',
            'Verified sample records.',
        )

        retrieval = self.client.get(
            '/api/results',
            query_string={'experiment_id': experiment_id},
        )
        self.assertEqual(retrieval.status_code, 200)
        self.assertEqual(
            [row['prediction'] for row in retrieval.get_json()['data']],
            ['LIVE', 'FAKE', 'INCONCLUSIVE'],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / 'approved-results.csv'
            csv_path.write_text('experiment_id,prediction\n', encoding='utf-8')
            with patch.object(
                self.app_module.statistical_analyzer,
                'export_csv',
                return_value=str(csv_path),
            ) as export_csv:
                response = self.client.post('/api/export/csv', json={
                    'type': 'results',
                    'experiment_id': experiment_id,
                })

            self.assertEqual(response.status_code, 200)
            response.close()
            exported_rows, export_type = export_csv.call_args.args
            self.assertEqual(export_type, 'results')
            self.assertEqual(
                [row['prediction'] for row in exported_rows],
                ['LIVE', 'FAKE', 'INCONCLUSIVE'],
            )


if __name__ == '__main__':
    unittest.main()