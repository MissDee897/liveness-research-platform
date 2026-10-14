import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.analysis.statistics import StatisticalAnalyzer
from src.dataset.manager import DatasetManager
from src.deepfake_generator import DeepFakeGenerator
from src.obs_injector import OBSInjector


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


if __name__ == '__main__':
    unittest.main()