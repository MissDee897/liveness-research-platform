import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path

from src.experiments.runner import ExperimentRunner


class RunnerSqliteThreadLockTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        db_path = Path(self.temp_dir.name) / 'experiments.db'
        self.runner = ExperimentRunner(
            object(),
            object(),
            object(),
            object(),
            object(),
            db_path=str(db_path),
        )
        self.addCleanup(self.runner.close)

        self.experiment = {
            'id': 'EXP-THREAD-LOCK-TEST',
            'batch_id': None,
            'config': {},
            'status': 'completed',
            'start_time': '2026-01-01T00:00:00',
            'end_time': '2026-01-01T00:00:01',
            'progress': 100.0,
            'processed_count': 1,
            'total_count': 1,
            'errors': [],
            'error_history_known': True,
            'results': [],
        }
        self.runner.experiments[self.experiment['id']] = self.experiment
        self.runner._persist_experiment(self.experiment)
        self.runner.save_experiment_result(
            self.experiment['id'],
            {
                'video_id': 'video-1',
                'true_class': 'REAL',
                'detector_outcome': 'LIVE',
                'success': True,
                'timestamp': '2026-01-01T00:00:01',
            },
        )
        self.runner.review_experiment(
            self.experiment['id'],
            'approved',
            'test reviewer',
            'Concurrency regression fixture',
        )

    def test_worker_style_writer_and_repeated_validity_reads_share_connection_lock(self):
        start = threading.Barrier(2)
        errors = []
        errors_lock = threading.Lock()

        def capture_error(error):
            with errors_lock:
                errors.append(error)

        def worker_style_writer():
            try:
                start.wait(timeout=5)
                for index in range(120):
                    with self.runner._state_lock:
                        self.experiment['progress'] = float(index % 101)
                        self.runner._persist_experiment(self.experiment)
                    if index % 4 == 0:
                        time.sleep(0)
            except BaseException as error:
                capture_error(error)

        def repeated_reader():
            try:
                start.wait(timeout=5)
                for _ in range(240):
                    integrity = self.runner._get_experiment_integrity(
                        self.experiment['id']
                    )
                    validity = self.runner.get_experiment_validity(
                        self.experiment['id']
                    )
                    if integrity is None or validity['integrity'] is None:
                        raise AssertionError('Expected persisted integrity data')
                    if not validity['valid_for_analysis']:
                        raise AssertionError('Expected the approved fixture to stay valid')
                    time.sleep(0)
            except BaseException as error:
                capture_error(error)

        writer = threading.Thread(target=worker_style_writer)
        reader = threading.Thread(target=repeated_reader)
        writer.start()
        reader.start()
        writer.join(timeout=60)
        reader.join(timeout=60)

        self.assertFalse(writer.is_alive(), 'Writer thread did not finish')
        self.assertFalse(reader.is_alive(), 'Reader thread did not finish')
        self.assertFalse(
            any(isinstance(error, sqlite3.InterfaceError) for error in errors),
            f'SQLite InterfaceError occurred: {errors!r}',
        )
        self.assertEqual(errors, [])


if __name__ == '__main__':
    unittest.main()
