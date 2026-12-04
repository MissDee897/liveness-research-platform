"""
Experiment Runner - Manages and executes experiments
Academic Research Prototype - Not for Production Use
"""

import json
import uuid
import threading
import time
import random
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging

from src.liveness.rppg import (
    get_detector_configurations,
    resolve_detector_configuration,
)
from src.simulation_profiles import load_simulation_profiles

logger = logging.getLogger(__name__)


def _map_research_outcomes(true_class: Optional[str], detector_outcome: str) -> Dict[str, Any]:
    """Map detector evidence to research outcomes and two explicit policy readings.

    The detector never emits FAKE. BLOCKED is only a fail-closed interpretation
    of an INCONCLUSIVE result for a known FAKE video; it is not stored as the
    attack outcome.
    """
    normalized_class = str(true_class or '').strip().upper()
    if normalized_class == 'TRUE':
        normalized_class = 'REAL'

    if detector_outcome == 'ERROR':
        return {
            'attack_outcome': 'ERROR',
            'policy_decision': {
                'fail-closed': 'ERROR',
                'fail-open': 'ERROR',
            },
        }

    if normalized_class not in ('REAL', 'FAKE'):
        return {'attack_outcome': None, 'policy_decision': None}

    if detector_outcome == 'LIVE':
        outcome = 'BYPASS' if normalized_class == 'FAKE' else 'ACCEPTED'
        return {
            'attack_outcome': outcome,
            'policy_decision': {
                'fail-closed': outcome,
                'fail-open': outcome,
            },
        }

    if detector_outcome == 'INCONCLUSIVE':
        fail_closed = 'BLOCKED' if normalized_class == 'FAKE' else 'STEP_UP_OR_REJECTED'
        return {
            'attack_outcome': 'INCONCLUSIVE',
            'policy_decision': {
                'fail-closed': fail_closed,
                'fail-open': 'ACCEPTED',
            },
        }

    return {'attack_outcome': None, 'policy_decision': None}


class ExperimentRunner:
    """
    Runs controlled experiments for liveness detection research
    
    Supports:
    - Running experiments with different configurations
    - Pause/resume functionality
    - Progress tracking
    - Error logging
    """
    
    KNOWN_INVALID_EXPERIMENT_IDS = {
        'EXP-20261202-155914': 'Known defective threshold-based runner; INCONCLUSIVE detector results were incorrectly stored as FAKE.',
    }

    def __init__(self, dataset_manager, video_processor, 
                 device_simulator, lighting_simulator, liveness_detector,
                 db_path: Optional[str] = None):
        self.dataset_manager = dataset_manager
        self.video_processor = video_processor
        self.device_simulator = device_simulator
        self.lighting_simulator = lighting_simulator
        self.liveness_detector = liveness_detector
        self.simulation_profiles = load_simulation_profiles()
        project_root = Path(__file__).resolve().parents[3]
        self.db_path = Path(db_path) if db_path else project_root / 'data' / 'experiments.db'
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_lock = threading.RLock()
        with self._state_lock:
            self._connection = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
            )
            self._connection.row_factory = sqlite3.Row
        
        self.experiments = {}
        self.results = {}
        self.running = False
        self.current_experiment = None
        self._batch_threads = {}
        self._batch_cancel_events = {}
        self._init_db()
        self._load_experiments()
        
        # Configuration templates
        self.configurations = {
            'device_conditions': list(self.simulation_profiles['device']['profiles']),
            'lighting_conditions': list(self.simulation_profiles['lighting']['profiles']),
            'video_classes': ['REAL', 'FAKE'],
        }
        
    def _init_db(self):
        with self._state_lock:
            self._init_db_locked()

    def _init_db_locked(self):
        """Create SQLite tables used to persist experiments and results."""
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                config TEXT NOT NULL,
                start_time TEXT,
                end_time TEXT,
                progress REAL DEFAULT 0,
                processed_count INTEGER DEFAULT 0,
                total_count INTEGER DEFAULT 0,
                errors_json TEXT,
                batch_id TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        experiment_columns = {
            row['name']
            for row in self._connection.execute('PRAGMA table_info(experiments)')
        }
        if 'errors_json' not in experiment_columns:
            self._connection.execute(
                'ALTER TABLE experiments ADD COLUMN errors_json TEXT'
            )
        if 'batch_id' not in experiment_columns:
            self._connection.execute(
                'ALTER TABLE experiments ADD COLUMN batch_id TEXT'
            )
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id TEXT NOT NULL,
                video_id TEXT,
                true_class TEXT,
                device_condition TEXT,
                lighting_condition TEXT,
                prediction TEXT,
                liveness_score REAL,
                confidence REAL,
                processing_time REAL,
                timestamp TEXT,
                success INTEGER DEFAULT 1,
                raw_result TEXT,
                detector_outcome TEXT,
                policy_decision TEXT,
                attack_outcome TEXT,
                heart_rate_bpm REAL,
                snr REAL,
                signal_quality REAL,
                physiological_consistency REAL,
                signal_length INTEGER,
                face_detection_rate REAL,
                bvp_present INTEGER,
                FOREIGN KEY(experiment_id) REFERENCES experiments(id)
            )
            """
        )
        result_columns = {
            row['name']
            for row in self._connection.execute('PRAGMA table_info(experiment_results)')
        }
        for column in ('detector_outcome', 'policy_decision', 'attack_outcome'):
            if column not in result_columns:
                self._connection.execute(
                    f'ALTER TABLE experiment_results ADD COLUMN {column} TEXT'
                )
                result_columns.add(column)
        measurement_columns = {
            'heart_rate_bpm': 'REAL',
            'snr': 'REAL',
            'signal_quality': 'REAL',
            'physiological_consistency': 'REAL',
            'signal_length': 'INTEGER',
            'face_detection_rate': 'REAL',
            'bvp_present': 'INTEGER',
        }
        for column, column_type in measurement_columns.items():
            if column not in result_columns:
                self._connection.execute(
                    f'ALTER TABLE experiment_results ADD COLUMN {column} {column_type}'
                )
                result_columns.add(column)
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id TEXT NOT NULL,
                decision TEXT NOT NULL CHECK(decision IN ('approved', 'rejected')),
                reviewer TEXT NOT NULL,
                reason TEXT NOT NULL,
                reviewed_at TEXT NOT NULL,
                FOREIGN KEY(experiment_id) REFERENCES experiments(id)
            )
            """
        )
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_batches (
                batch_id TEXT PRIMARY KEY,
                design_json TEXT NOT NULL,
                status TEXT NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_batch_children (
                batch_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                position INTEGER NOT NULL,
                condition_json TEXT NOT NULL,
                config_json TEXT NOT NULL,
                status TEXT NOT NULL,
                error TEXT,
                PRIMARY KEY (batch_id, experiment_id),
                FOREIGN KEY (batch_id) REFERENCES experiment_batches(batch_id)
            )
            """
        )
        self._connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_experiment_batch_children_order
            ON experiment_batch_children(batch_id, position)
            """
        )
        self._connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_experiment_reviews_latest
            ON experiment_reviews(experiment_id, id)
            """
        )
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS expert_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                respondent TEXT,
                rating REAL,
                comments TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        self._connection.commit()

    def _connect(self) -> sqlite3.Connection:
        with self._state_lock:
            return self._connection

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def close(self):
        """Close the SQLite connection. Useful during tests or shutdown."""
        try:
            with self._state_lock:
                if hasattr(self, '_connection'):
                    self._connection.close()
        except Exception:
            pass

    def _execute(self, query: str, params: tuple = (), fetch: bool = False):
        with self._state_lock:
            cursor = self._connection.execute(query, params)
            try:
                rows = cursor.fetchall() if fetch else None
                self._connection.commit()
                return rows
            finally:
                cursor.close()

    def _persist_experiment(self, experiment: Dict):
        self._execute(
            """
            INSERT INTO experiments (
                id, status, config, start_time, end_time, progress, processed_count,
                total_count, errors_json, batch_id, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status=excluded.status,
                config=excluded.config,
                start_time=excluded.start_time,
                end_time=excluded.end_time,
                progress=excluded.progress,
                processed_count=excluded.processed_count,
                total_count=excluded.total_count,
                errors_json=excluded.errors_json,
                batch_id=excluded.batch_id
            """,
            (
                experiment['id'],
                experiment['status'],
                json.dumps(experiment['config']),
                experiment.get('start_time'),
                experiment.get('end_time'),
                experiment.get('progress', 0.0),
                experiment.get('processed_count', 0),
                experiment.get('total_count', 0),
                (
                    json.dumps(experiment.get('errors', []))
                    if experiment.get('error_history_known', True)
                    else None
                ),
                experiment.get('batch_id'),
                experiment.get('start_time') or datetime.now().isoformat(),
            ),
        )

    def _load_experiments(self):
        rows = self._execute(
            "SELECT * FROM experiments ORDER BY created_at DESC",
            fetch=True,
        )

        for row in rows:
            errors_json = row['errors_json']
            error_history_known = errors_json is not None
            try:
                errors = json.loads(errors_json) if error_history_known else []
                if not isinstance(errors, list):
                    errors = [{'error': 'Persisted processing-error data is invalid.'}]
                    error_history_known = True
            except (TypeError, json.JSONDecodeError):
                errors = [{'error': 'Persisted processing-error data is invalid.'}]
                error_history_known = True

            experiment = {
                'id': row['id'],
                'batch_id': row['batch_id'],
                'config': json.loads(row['config']) if row['config'] else {},
                'status': row['status'],
                'start_time': row['start_time'],
                'end_time': row['end_time'],
                'results': self._load_results(row['id']),
                'errors': errors,
                'error_history_known': error_history_known,
                'processed_count': row['processed_count'],
                'total_count': row['total_count'],
                'progress': row['progress'],
            }
            self.experiments[row['id']] = experiment

    def _load_results(self, experiment_id: str) -> List[Dict]:
        rows = self._execute(
            "SELECT * FROM experiment_results WHERE experiment_id = ? ORDER BY id ASC",
            (experiment_id,),
            fetch=True,
        )

        results = []
        for row in rows:
            item = {
                'experiment_id': row['experiment_id'],
                'video_id': row['video_id'],
                'true_class': row['true_class'],
                'device_condition': row['device_condition'],
                'lighting_condition': row['lighting_condition'],
                'prediction': row['prediction'],
                'liveness_score': row['liveness_score'],
                'confidence': row['confidence'],
                'processing_time': row['processing_time'],
                'timestamp': row['timestamp'],
                'success': bool(row['success']),
                'detector_outcome': row['detector_outcome'],
                'policy_decision': row['policy_decision'],
                'attack_outcome': row['attack_outcome'],
                'heart_rate_bpm': row['heart_rate_bpm'],
                'snr': row['snr'],
                'signal_quality': row['signal_quality'],
                'physiological_consistency': row['physiological_consistency'],
                'signal_length': row['signal_length'],
                'face_detection_rate': row['face_detection_rate'],
                'bvp_present': (
                    bool(row['bvp_present'])
                    if row['bvp_present'] is not None
                    else None
                ),
            }
            if row['raw_result']:
                try:
                    item.update(json.loads(row['raw_result']))
                except json.JSONDecodeError:
                    pass
            results.append(item)
        return results

    def save_experiment_result(self, experiment_id: str, result: Dict):
        """Persist a result entry to SQLite and keep memory state in sync."""
        self._execute(
            """
            INSERT INTO experiment_results (
                experiment_id, video_id, true_class, device_condition, lighting_condition,
                prediction, liveness_score, confidence, processing_time, timestamp,
                success, raw_result, detector_outcome, policy_decision, attack_outcome,
                heart_rate_bpm, snr, signal_quality, physiological_consistency,
                signal_length, face_detection_rate, bvp_present
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                experiment_id,
                result.get('video_id'),
                result.get('true_class'),
                result.get('device_condition'),
                result.get('lighting_condition'),
                result.get('prediction'),
                result.get('liveness_score'),
                result.get('confidence'),
                result.get('processing_time'),
                result.get('timestamp'),
                1 if result.get('success', True) else 0,
                json.dumps(result),
                result.get('detector_outcome'),
                (
                    json.dumps(result['policy_decision'])
                    if result.get('policy_decision') is not None
                    else None
                ),
                result.get('attack_outcome'),
                result.get('heart_rate_bpm'),
                result.get('snr'),
                result.get('signal_quality'),
                result.get('physiological_consistency'),
                result.get('signal_length'),
                result.get('face_detection_rate'),
                (
                    int(result['bvp_present'])
                    if result.get('bvp_present') is not None
                    else None
                ),
            ),
        )

        self.results.setdefault(experiment_id, []).append(result)

    def get_configurations(self) -> Dict:
        """Get available experiment configurations"""
        return {
            'available_conditions': self.configurations,
            'device_profiles': self.simulation_profiles['device']['profiles'],
            'lighting_profiles': self.simulation_profiles['lighting']['profiles'],
            'detector_configurations': get_detector_configurations(),
            'experiment_matrix': self._generate_matrix()
        }
    
    def _generate_matrix(self) -> List[Dict]:
        """Generate the 2x3x2 experiment matrix"""
        matrix = []
        
        for device in self.configurations['device_conditions']:
            for lighting in self.configurations['lighting_conditions']:
                for video_class in self.configurations['video_classes']:
                    matrix.append({
                        'device': device,
                        'lighting': lighting,
                        'class': video_class,
                        'condition_id': f"{device}_{lighting}_{video_class}"
                    })
                    
        return matrix

    def _select_videos(self, config: Dict):
        """Select a seeded, class-aware sample and describe the exact selection."""
        all_videos = self.dataset_manager.get_videos()
        dataset = config.get('dataset', 'research_dataset')
        dataset_class = {
            'research_dataset': config.get('class', 'BOTH'),
            'genuine_dataset': 'REAL',
            'ai_dataset': 'FAKE',
        }
        if dataset not in dataset_class:
            raise ValueError(f'Unsupported dataset selection: {dataset}')
        class_filter = dataset_class[dataset]

        fake_types = sorted({
            str(video.get('manipulation_type') or 'Unknown')
            for video in all_videos
            if str(video.get('class') or video.get('label', '')).upper() == 'FAKE'
        })
        requested_types = config.get('manipulation_types')
        if requested_types is not None and not isinstance(requested_types, list):
            raise ValueError('manipulation_types must be a list of strings')
        if requested_types:
            if any(not isinstance(item, str) for item in requested_types):
                raise ValueError('manipulation_types must be a list of strings')
            unknown_types = sorted(set(requested_types) - set(fake_types))
            if unknown_types:
                raise ValueError(
                    f'Unknown manipulation type(s): {", ".join(unknown_types)}'
                )
            selected_types = set(requested_types)
        else:
            selected_types = set(fake_types)

        real_videos = []
        fake_videos = []
        requested_class = class_filter
        if requested_class not in ('REAL', 'FAKE', 'BOTH'):
            raise ValueError(f'Invalid class: {requested_class}')
        video_id_filter = config.get('video_id')
        for video in all_videos:
            video_class = str(video.get('class') or video.get('label') or '').upper()
            if video_id_filter and video.get('video_id') != video_id_filter:
                continue
            if video_class == 'REAL' and requested_class in ('REAL', 'BOTH'):
                real_videos.append(video)
            elif (
                video_class == 'FAKE'
                and requested_class in ('FAKE', 'BOTH')
                and str(video.get('manipulation_type') or 'Unknown') in selected_types
            ):
                fake_videos.append(video)

        max_videos = config.get('max_videos')
        if max_videos is None:
            max_videos = len(real_videos) + len(fake_videos)
        if isinstance(max_videos, bool) or not isinstance(max_videos, int) or max_videos < 1:
            raise ValueError('max_videos must be a positive integer')
        seed = config.get('random_seed', config.get('seed', 0))
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError('random_seed must be an integer')
        balance_mode = config.get('balance_mode', 'balanced')
        if balance_mode not in ('balanced', 'natural'):
            raise ValueError("balance_mode must be 'balanced' or 'natural'")

        rng = random.Random(seed)
        fixed_video_ids = config.get('selected_video_ids')
        if fixed_video_ids is not None:
            if (
                not isinstance(fixed_video_ids, list)
                or any(not isinstance(video_id, str) or not video_id for video_id in fixed_video_ids)
                or len(fixed_video_ids) != len(set(fixed_video_ids))
            ):
                raise ValueError('selected_video_ids must be a list of unique video IDs')
            if len(fixed_video_ids) > max_videos:
                raise ValueError('selected_video_ids cannot exceed max_videos')
            available_by_id = {
                video.get('video_id'): video
                for video in real_videos + fake_videos
                if isinstance(video.get('video_id'), str)
            }
            missing_video_ids = [
                video_id for video_id in fixed_video_ids
                if video_id not in available_by_id
            ]
            if missing_video_ids:
                raise ValueError(
                    'Selected video IDs are no longer available for this dataset: '
                    + ', '.join(missing_video_ids)
                )
            selected_videos = [
                available_by_id[video_id] for video_id in fixed_video_ids
            ]
        elif requested_class == 'REAL':
            selected_videos = rng.sample(real_videos, min(max_videos, len(real_videos)))
        elif requested_class == 'FAKE':
            selected_videos = self._sample_fake_by_type(fake_videos, max_videos, rng)
        elif balance_mode == 'natural':
            candidates = real_videos + fake_videos
            selected_videos = rng.sample(candidates, min(max_videos, len(candidates)))
        else:
            pair_count = min(max_videos // 2, len(real_videos), len(fake_videos))
            selected_videos = (
                rng.sample(real_videos, pair_count)
                + self._sample_fake_by_type(fake_videos, pair_count, rng)
            )
            if max_videos % 2 and pair_count == max_videos // 2:
                extra_classes = []
                if len(real_videos) > pair_count:
                    extra_classes.append('REAL')
                if len(fake_videos) > pair_count:
                    extra_classes.append('FAKE')
                if extra_classes:
                    extra_class = rng.choice(extra_classes)
                    if extra_class == 'REAL':
                        remaining_real = [
                            video for video in real_videos if video not in selected_videos
                        ]
                        selected_videos.extend(rng.sample(remaining_real, 1))
                    else:
                        remaining_fake = [
                            video for video in fake_videos if video not in selected_videos
                        ]
                        selected_videos.extend(
                            self._sample_fake_by_type(remaining_fake, 1, rng)
                        )

        rng.shuffle(selected_videos)
        class_counts = {
            'REAL': sum(
                str(video.get('class') or video.get('label') or '').upper() == 'REAL'
                for video in selected_videos
            ),
            'FAKE': sum(
                str(video.get('class') or video.get('label') or '').upper() == 'FAKE'
                for video in selected_videos
            ),
        }
        manipulation_type_counts = {}
        for video in selected_videos:
            if str(video.get('class') or video.get('label') or '').upper() != 'FAKE':
                continue
            manipulation_type = str(video.get('manipulation_type') or 'Unknown')
            manipulation_type_counts[manipulation_type] = (
                manipulation_type_counts.get(manipulation_type, 0) + 1
            )

        metadata = {
            'dataset': dataset,
            'class': requested_class,
            'random_seed': seed,
            'balance_mode': balance_mode,
            'total_selected': len(selected_videos),
            'class_counts': class_counts,
            'manipulation_type_counts': dict(sorted(manipulation_type_counts.items())),
            'selected_manipulation_types': sorted(manipulation_type_counts),
            'selected_video_ids': [video.get('video_id') for video in selected_videos],
        }
        return selected_videos, metadata

    @staticmethod
    def _sample_fake_by_type(videos: List[Dict], count: int, rng: random.Random) -> List[Dict]:
        """Round-robin fake manipulation categories after deterministic shuffling."""
        grouped = {}
        for video in videos:
            manipulation_type = str(video.get('manipulation_type') or 'Unknown')
            grouped.setdefault(manipulation_type, []).append(video)
        categories = sorted(grouped)
        rng.shuffle(categories)
        for category in categories:
            grouped[category] = rng.sample(grouped[category], len(grouped[category]))

        selected = []
        while len(selected) < count:
            added = False
            for category in categories:
                if grouped[category] and len(selected) < count:
                    selected.append(grouped[category].pop())
                    added = True
            if not added:
                break
        return selected

    def _prepare_batch_design(self, design: Dict):
        if not isinstance(design, dict):
            raise ValueError('Batch design must be a JSON object')

        device_profiles = design.get('device_profiles')
        lighting_conditions = design.get('lighting_conditions')
        detector_configurations = design.get('detector_configurations')
        for field, values in (
            ('device_profiles', device_profiles),
            ('lighting_conditions', lighting_conditions),
            ('detector_configurations', detector_configurations),
        ):
            if (
                not isinstance(values, list)
                or not values
                or any(not isinstance(value, str) or not value for value in values)
                or len(values) != len(set(values))
            ):
                raise ValueError(f'{field} must be a non-empty list of unique names')

        available_devices = set(self.simulation_profiles['device']['profiles'])
        available_lighting = set(self.simulation_profiles['lighting']['profiles'])
        unknown_devices = sorted(set(device_profiles) - available_devices)
        unknown_lighting = sorted(set(lighting_conditions) - available_lighting)
        if unknown_devices:
            raise ValueError('Unknown device profile(s): ' + ', '.join(unknown_devices))
        if unknown_lighting:
            raise ValueError(
                'Unknown lighting condition(s): ' + ', '.join(unknown_lighting)
            )
        for name in detector_configurations:
            resolve_detector_configuration(name)

        selection_config = {
            'dataset': design.get('dataset', 'research_dataset'),
            'class': design.get('class', 'BOTH'),
            'max_videos': design.get('max_videos', 30),
            'random_seed': design.get('random_seed', 42),
            'balance_mode': design.get('balance_mode', 'balanced'),
            'manipulation_types': design.get('manipulation_types', []),
        }
        selected_videos, selection = self._select_videos(selection_config)
        if not selected_videos:
            raise ValueError('The batch selection contains no videos to process')

        selected_video_ids = list(selection['selected_video_ids'])
        normalized_design = {
            **selection_config,
            'device_profiles': list(device_profiles),
            'lighting_conditions': list(lighting_conditions),
            'detector_configurations': [
                resolve_detector_configuration(name)['name']
                for name in detector_configurations
            ],
            'selected_video_ids': selected_video_ids,
            'selection': selection,
        }
        child_specs = []
        for device_profile in normalized_design['device_profiles']:
            for lighting_condition in normalized_design['lighting_conditions']:
                for detector_configuration in normalized_design['detector_configurations']:
                    condition = {
                        'device_profile': device_profile,
                        'lighting_condition': lighting_condition,
                        'detector_configuration': detector_configuration,
                    }
                    config = {
                        **selection_config,
                        'device': device_profile,
                        'lighting': lighting_condition,
                        'detector_config_name': detector_configuration,
                        'selected_video_ids': list(selected_video_ids),
                    }
                    child_specs.append({'condition': condition, 'config': config})

        return normalized_design, selected_videos, child_specs

    def preview_experiment_batch(self, design: Dict) -> Dict:
        normalized_design, selected_videos, child_specs = self._prepare_batch_design(
            design
        )
        selected_count = len(selected_videos)
        child_count = len(child_specs)
        total_video_runs = selected_count * child_count
        return {
            'design': normalized_design,
            'child_count': child_count,
            'selected_video_count': selected_count,
            'total_video_runs': total_video_runs,
            'estimated_duration_seconds': total_video_runs * 5,
            'estimate_basis': 'Rough estimate at 5 seconds per video-condition run; excludes setup overhead.',
            'conditions': [spec['condition'] for spec in child_specs],
        }

    def create_experiment_batch(self, design: Dict) -> Dict:
        normalized_design, _, child_specs = self._prepare_batch_design(design)
        timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        batch_id = f'BATCH-{timestamp}-{uuid.uuid4().hex[:8].upper()}'
        created_at = datetime.now().isoformat()
        child_rows = []
        for position, spec in enumerate(child_specs):
            experiment_id = f'EXP-BATCH-{uuid.uuid4().hex[:12].upper()}'
            child_rows.append({
                'batch_id': batch_id,
                'experiment_id': experiment_id,
                'position': position,
                'condition': spec['condition'],
                'config': spec['config'],
            })

        with self._state_lock:
            try:
                self._connection.execute('BEGIN IMMEDIATE')
                self._connection.execute(
                    """
                    INSERT INTO experiment_batches
                        (batch_id, design_json, status, error, created_at, updated_at)
                    VALUES (?, ?, 'queued', NULL, ?, ?)
                    """,
                    (
                        batch_id,
                        json.dumps(normalized_design),
                        created_at,
                        created_at,
                    ),
                )
                self._connection.executemany(
                    """
                    INSERT INTO experiment_batch_children
                        (batch_id, experiment_id, position, condition_json,
                         config_json, status, error)
                    VALUES (?, ?, ?, ?, ?, 'planned', NULL)
                    """,
                    [
                        (
                            row['batch_id'],
                            row['experiment_id'],
                            row['position'],
                            json.dumps(row['condition']),
                            json.dumps(row['config']),
                        )
                        for row in child_rows
                    ],
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

        cancel_event = threading.Event()
        worker = threading.Thread(
            target=self._run_experiment_batch,
            args=(batch_id, cancel_event),
            daemon=True,
        )
        self._batch_cancel_events[batch_id] = cancel_event
        self._batch_threads[batch_id] = worker
        try:
            worker.start()
        except Exception as error:
            self._persist_batch_status(batch_id, 'failed', str(error))
            raise
        return self.get_experiment_batch_status(batch_id)

    def _persist_batch_status(
        self,
        batch_id: str,
        status: str,
        error: Optional[str] = None,
    ) -> None:
        self._execute(
            """
            UPDATE experiment_batches
            SET status = ?, error = ?, updated_at = ?
            WHERE batch_id = ?
            """,
            (status, error, datetime.now().isoformat(), batch_id),
        )

    def _persist_batch_child_status(
        self,
        batch_id: str,
        experiment_id: str,
        status: str,
        error: Optional[str] = None,
    ) -> None:
        self._execute(
            """
            UPDATE experiment_batch_children
            SET status = ?, error = ?
            WHERE batch_id = ? AND experiment_id = ?
            """,
            (status, error, batch_id, experiment_id),
        )

    def _cancel_unstarted_batch_children(self, batch_id: str) -> None:
        self._execute(
            """
            UPDATE experiment_batch_children
            SET status = 'cancelled'
            WHERE batch_id = ? AND status IN ('planned', 'starting')
            """,
            (batch_id,),
        )

    def _run_experiment_batch(
        self,
        batch_id: str,
        cancel_event: threading.Event,
    ) -> None:
        self._persist_batch_status(batch_id, 'running')
        children = self._execute(
            """
            SELECT experiment_id, config_json
            FROM experiment_batch_children
            WHERE batch_id = ?
            ORDER BY position
            """,
            (batch_id,),
            fetch=True,
        )
        try:
            for child in children:
                experiment_id = child['experiment_id']
                if cancel_event.is_set():
                    self._cancel_unstarted_batch_children(batch_id)
                    self._persist_batch_status(batch_id, 'cancelled')
                    return

                self._persist_batch_child_status(batch_id, experiment_id, 'starting')
                try:
                    self.run_experiment(
                        experiment_id,
                        json.loads(child['config_json']),
                        batch_id=batch_id,
                    )
                except Exception as error:
                    self._persist_batch_child_status(
                        batch_id,
                        experiment_id,
                        'failed',
                        str(error),
                    )
                    self._persist_batch_status(batch_id, 'failed', str(error))
                    return

                while True:
                    child_experiment = self.experiments.get(experiment_id)
                    child_status = (
                        child_experiment.get('status')
                        if child_experiment
                        else 'missing'
                    )
                    if cancel_event.is_set() and child_status in (
                        'initialized',
                        'running',
                        'paused',
                    ):
                        try:
                            self.cancel_experiment(experiment_id)
                        except ValueError:
                            pass
                        child_status = self.experiments[experiment_id]['status']

                    if child_status in ('completed', 'failed', 'cancelled'):
                        self._persist_batch_child_status(
                            batch_id,
                            experiment_id,
                            child_status,
                        )
                        break
                    if child_status == 'missing':
                        self._persist_batch_child_status(
                            batch_id,
                            experiment_id,
                            'failed',
                            'Child experiment record is missing.',
                        )
                        self._persist_batch_status(
                            batch_id,
                            'failed',
                            f'Child experiment {experiment_id} is missing.',
                        )
                        return
                    time.sleep(0.05)

                if child_status != 'completed':
                    if child_status == 'cancelled' or cancel_event.is_set():
                        self._cancel_unstarted_batch_children(batch_id)
                        self._persist_batch_status(batch_id, 'cancelled')
                    else:
                        self._persist_batch_status(
                            batch_id,
                            'failed',
                            f'Child experiment {experiment_id} ended as {child_status}.',
                        )
                    return

            if cancel_event.is_set():
                self._persist_batch_status(batch_id, 'cancelled')
            else:
                self._persist_batch_status(batch_id, 'completed')
        except Exception as error:
            logger.exception('Experiment batch %s failed', batch_id)
            self._persist_batch_status(batch_id, 'failed', str(error))

    def get_experiment_batch_status(self, batch_id: str) -> Optional[Dict]:
        rows = self._execute(
            'SELECT * FROM experiment_batches WHERE batch_id = ?',
            (batch_id,),
            fetch=True,
        )
        if not rows:
            return None
        row = rows[0]
        child_rows = self._execute(
            """
            SELECT experiment_id, position, condition_json, status, error
            FROM experiment_batch_children
            WHERE batch_id = ?
            ORDER BY position
            """,
            (batch_id,),
            fetch=True,
        )
        children = []
        for child in child_rows:
            child_experiment = self.experiments.get(child['experiment_id'])
            children.append({
                'experiment_id': child['experiment_id'],
                'position': child['position'],
                'condition': json.loads(child['condition_json']),
                'status': (
                    child_experiment['status']
                    if child_experiment
                    else child['status']
                ),
                'recorded_status': child['status'],
                'error': child['error'],
            })

        status = row['status']
        if status in ('queued', 'running', 'cancelling') and batch_id not in self._batch_threads:
            status = 'interrupted'
        return {
            'batch_id': row['batch_id'],
            'design': json.loads(row['design_json']),
            'status': status,
            'error': row['error'],
            'created_at': row['created_at'],
            'updated_at': row['updated_at'],
            'cancel_requested': row['status'] == 'cancelling',
            'children': children,
            'child_ids': [child['experiment_id'] for child in children],
        }

    def get_experiment_batches(self) -> List[Dict]:
        rows = self._execute(
            'SELECT batch_id FROM experiment_batches ORDER BY created_at DESC',
            fetch=True,
        )
        return [
            self.get_experiment_batch_status(row['batch_id'])
            for row in rows
        ]

    def cancel_experiment_batch(self, batch_id: str) -> Dict:
        batch = self.get_experiment_batch_status(batch_id)
        if batch is None:
            raise KeyError(f'Experiment batch {batch_id} not found.')
        if batch['status'] in ('completed', 'failed', 'cancelled'):
            raise ValueError(f'Experiment batch {batch_id} cannot be cancelled.')

        self._persist_batch_status(batch_id, 'cancelling')
        cancel_event = self._batch_cancel_events.get(batch_id)
        if cancel_event is None:
            for child in batch['children']:
                child_status = child['status']
                if child_status in ('initialized', 'running', 'paused'):
                    try:
                        self.cancel_experiment(child['experiment_id'])
                    except ValueError:
                        pass
                elif child_status in ('planned', 'starting'):
                    self._persist_batch_child_status(
                        batch_id,
                        child['experiment_id'],
                        'cancelled',
                    )
            self._persist_batch_status(batch_id, 'cancelled')
        else:
            cancel_event.set()
            active_children = [
                child for child in batch['children']
                if child['status'] in ('initialized', 'running', 'paused')
            ]
            if active_children:
                try:
                    self.cancel_experiment(active_children[0]['experiment_id'])
                except ValueError:
                    pass
        return self.get_experiment_batch_status(batch_id)

    def get_valid_experiment_batch(self, batch_id: str) -> Dict:
        batch = self.get_experiment_batch_status(batch_id)
        if batch is None:
            return {
                'valid': False,
                'reason': f'Experiment batch {batch_id} not found.',
                'batch_id': batch_id,
                'missing_children': [],
                'unapproved_children': [],
                'invalid_children': [],
                'children': [],
            }

        missing_children = []
        unapproved_children = []
        invalid_children = []
        validated_children = []
        paired_class_by_video = None
        if batch['status'] != 'completed':
            invalid_children.append({
                'experiment_id': None,
                'reason': f'Batch status is {batch["status"]}; only completed batches can be pooled.',
            })

        design_video_ids = batch['design'].get('selected_video_ids', [])
        if not batch['children']:
            invalid_children.append({
                'experiment_id': None,
                'reason': 'Batch has no registered child experiments.',
            })

        for child in batch['children']:
            experiment_id = child['experiment_id']
            if (
                child['status'] != 'completed'
                or child['recorded_status'] != 'completed'
            ):
                invalid_children.append({
                    'experiment_id': experiment_id,
                    'reason': (
                        f'Child status is {child["status"]} '
                        f'(batch record: {child["recorded_status"]}).'
                    ),
                })
                continue
            experiment_rows = self._execute(
                'SELECT batch_id FROM experiments WHERE id = ?',
                (experiment_id,),
                fetch=True,
            )
            if not experiment_rows:
                missing_children.append(experiment_id)
                continue
            if experiment_rows[0]['batch_id'] != batch_id:
                invalid_children.append({
                    'experiment_id': experiment_id,
                    'reason': 'Child experiment is not linked to this batch.',
                })
                continue

            validity = self.get_experiment_validity(experiment_id)
            if not validity['valid_for_analysis']:
                blocker = {
                    'experiment_id': experiment_id,
                    'reason': validity['invalid_reason'],
                    'review_status': validity['review_status'],
                }
                if validity['review_status'] in ('review_required', 'rejected'):
                    unapproved_children.append(blocker)
                else:
                    invalid_children.append(blocker)
                continue

            results = self.get_results(experiment_id=experiment_id)
            result_video_ids = [result.get('video_id') for result in results]
            if (
                len(result_video_ids) != len(set(result_video_ids))
                or set(result_video_ids) != set(design_video_ids)
            ):
                invalid_children.append({
                    'experiment_id': experiment_id,
                    'reason': 'Child result video IDs do not match the paired batch selection.',
                })
                continue
            result_classes = {
                result.get('video_id'): str(
                    result.get('true_class') or ''
                ).strip().upper()
                for result in results
            }
            result_classes = {
                video_id: ('REAL' if label == 'TRUE' else label)
                for video_id, label in result_classes.items()
            }
            if paired_class_by_video is None:
                paired_class_by_video = result_classes
            elif result_classes != paired_class_by_video:
                invalid_children.append({
                    'experiment_id': experiment_id,
                    'reason': 'Child class labels do not match across paired conditions.',
                })
                continue

            condition = child['condition']
            validated_children.append({
                'experiment_id': experiment_id,
                'device_profile': condition['device_profile'],
                'lighting_condition': condition['lighting_condition'],
                'detector_configuration': condition['detector_configuration'],
                'results': results,
            })

        valid = not (
            missing_children or unapproved_children or invalid_children
        )
        reasons = []
        if missing_children:
            reasons.append(
                'missing children: ' + ', '.join(missing_children)
            )
        if unapproved_children:
            reasons.append(
                'unapproved children: '
                + ', '.join(item['experiment_id'] for item in unapproved_children)
            )
        if invalid_children:
            reasons.append(
                'invalid/incomplete children: '
                + ', '.join(
                    item['experiment_id'] or item['reason']
                    for item in invalid_children
                )
            )
        return {
            'valid': valid,
            'reason': (
                None
                if valid
                else 'Pooled analysis blocked; ' + '; '.join(reasons) + '.'
            ),
            'batch_id': batch_id,
            'missing_children': missing_children,
            'unapproved_children': unapproved_children,
            'invalid_children': invalid_children,
            'children': validated_children,
            'design': batch['design'],
        }

    def preview_selection(self, config: Dict) -> Dict:
        """Return the deterministic sample summary without creating an experiment."""
        _, metadata = self._select_videos(config)
        return metadata
    
    def run_experiment(
        self,
        experiment_id: str,
        config: Dict,
        *,
        batch_id: Optional[str] = None,
    ) -> Dict:
        """
        Run an experiment with the given configuration
        
        Args:
            experiment_id: Unique experiment identifier
            config: Experiment configuration
            
        Returns:
            Dictionary with experiment results
        """
        if experiment_id in self.experiments:
            raise ValueError(f"Experiment {experiment_id} already exists")
            
        # Validate configuration
        self._validate_config(config)
        config = {**config, 'experiment_id': experiment_id}
        if batch_id is not None:
            batch_child = self._execute(
                """
                SELECT 1 FROM experiment_batch_children
                WHERE batch_id = ? AND experiment_id = ?
                """,
                (batch_id, experiment_id),
                fetch=True,
            )
            if not batch_child:
                raise ValueError(
                    f'Experiment {experiment_id} is not registered in batch {batch_id}'
                )
            config['batch_id'] = batch_id
        detector_configuration = resolve_detector_configuration(
            config.get('detector_config_name', 'CHROM-default')
        )
        config['detector_config_name'] = detector_configuration['name']
        config['detector_configuration'] = detector_configuration
        selected_videos, selection = self._select_videos(config)
        if not selected_videos:
            raise ValueError('The selected dataset filters contain no videos to process')
        config.update(selection)
        
        # Initialize experiment
        experiment = {
            'id': experiment_id,
            'batch_id': batch_id,
            'config': config,
            'status': 'initialized',
            'start_time': datetime.now().isoformat(),
            'end_time': None,
            'results': [],
            'errors': [],
            'error_history_known': True,
            'processed_count': 0,
            'total_count': 0,
            'progress': 0.0
        }
        
        self.experiments[experiment_id] = experiment
        self._persist_experiment(experiment)
        
        # Start experiment in a separate thread
        thread = threading.Thread(
            target=self._run_experiment_thread,
            args=(experiment_id, selected_videos)
        )
        thread.daemon = True
        thread.start()
        
        return experiment
    
    def _run_experiment_thread(self, experiment_id: str, selected_videos: Optional[List[Dict]] = None):
        """Run experiment in background thread"""
        experiment = self.experiments[experiment_id]
        config = experiment['config']
        with self._state_lock:
            if experiment['status'] == 'cancelled':
                return
            experiment['status'] = 'running'
            self.running = True
            self.current_experiment = experiment_id

        try:
            videos = selected_videos if selected_videos is not None else []
            
            experiment['total_count'] = len(videos)
            
            for idx, video in enumerate(videos):
                if experiment['status'] == 'paused':
                    # Wait for resume
                    while experiment['status'] == 'paused':
                        time.sleep(0.1)
                        
                if experiment['status'] == 'cancelled':
                    break
                    
                try:
                    result = self._process_video(video, config)
                    experiment['results'].append(result)
                    self.save_experiment_result(experiment_id, result)
                    experiment['processed_count'] += 1
                    
                    # Update progress
                    experiment['progress'] = ((idx + 1) / len(videos) * 100) if videos else 0.0
                    self._persist_experiment(experiment)
                    
                except Exception as e:
                    error_entry = {
                        'video_id': video.get('video_id', 'unknown'),
                        'error': str(e),
                        'timestamp': datetime.now().isoformat()
                    }
                    experiment['errors'].append(error_entry)
                    self._persist_experiment(experiment)
                    logger.error(f"Error processing video: {str(e)}")
                    
            # Mark as completed
            with self._state_lock:
                if experiment['status'] != 'cancelled':
                    experiment['status'] = 'completed'
                self._persist_experiment(experiment)
                
        except Exception as e:
            experiment['status'] = 'failed'
            experiment['errors'].append({
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            })
            logger.error(f"Experiment {experiment_id} failed: {str(e)}")
            
        finally:
            with self._state_lock:
                experiment['end_time'] = datetime.now().isoformat()
                self._persist_experiment(experiment)
                self.running = False
                self.current_experiment = None
    
    def _process_video(self, video: Dict, config: Dict) -> Dict:
        """
        Process a single video through the pipeline
        
        Pipeline:
        1. Device simulation (if applicable)
        2. Lighting simulation (if applicable)
        3. Liveness detection
        4. Result logging
        """
        video_path = video['path']
        video_id = video['video_id']
        
        # Apply device simulation
        device_profile = config.get('device', 'mid')
        if device_profile and device_profile != 'none':
            device_custom_params = (
                config.get('device_custom_params')
                if device_profile == 'custom'
                else None
            )
            device_result = self.device_simulator.simulate(
                video_path,
                device_profile,
                device_custom_params,
                seed=config.get('random_seed', config.get('seed', 0)),
                video_id=video_id,
            )
            processed_path = device_result['processed_path']
        else:
            processed_path = video_path
            
        # Apply lighting simulation
        lighting_profile = config.get('lighting', 'optimal')
        if lighting_profile and lighting_profile != 'none':
            lighting_result = self.lighting_simulator.simulate(
                processed_path,
                lighting_profile,
                config.get('lighting_custom_params')
                if lighting_profile == 'custom'
                else None,
                seed=config.get('random_seed', config.get('seed', 0)),
                video_id=video_id,
            )
            final_path = lighting_result['processed_path']
        else:
            final_path = processed_path
            
        # Run liveness detection
        liveness_config = {
            'detector_config_name': config.get(
                'detector_config_name',
                'CHROM-default',
            )
        }
        liveness_result = self.liveness_detector.detect(
            final_path, liveness_config
        )
        score = liveness_result.get('liveness_score')

        # Determine prediction from the detector itself.
        # The liveness score is continuous diagnostic information, not an
        # independent LIVE/FAKE classifier.  Do not convert it to a class.
        detector_success = liveness_result.get('success') is True
        raw_decision = liveness_result.get('predicted_class')
        raw_detector_decision = (
            raw_decision if isinstance(raw_decision, str) else None
        )
        accepted_detector_decision = (
            str(raw_decision).strip().upper()
            if isinstance(raw_decision, str)
            else None
        )

        detector_error = liveness_result.get('error')
        if not detector_success and isinstance(detector_error, str) and detector_error.strip():
            detector_outcome = 'ERROR'
        elif detector_success and accepted_detector_decision in ('LIVE', 'INCONCLUSIVE'):
            detector_outcome = accepted_detector_decision
        else:
            detector_outcome = 'INCONCLUSIVE'

        # A detector error is a recorded ERROR, not an inconclusive detection.
        # Unsupported labels (including FAKE) are not treated as detector classes.
        prediction = detector_outcome
        detector_decision = (
            accepted_detector_decision
            if detector_success and accepted_detector_decision in ('LIVE', 'INCONCLUSIVE')
            else None
        )
        mapped_outcomes = _map_research_outcomes(
            video.get('class') or video.get('label'),
            detector_outcome,
        )

        # Build result entry.  Preserve the complete detector response and
        # expose the main metrics at top level for database/API/CSV use.
        result = {
            'experiment_id': config.get('experiment_id'),
            'video_id': video_id,
            'true_class': video.get('class') or video.get('label'),
            'manipulation_type': video.get('manipulation_type'),
            'device_condition': device_profile,
            'lighting_condition': lighting_profile,
            'attack_type': config.get('attack_type'),
            'injection_source': config.get('injection_source'),
            'prediction': prediction,
            'raw_detector_decision': raw_detector_decision,
            'detector_decision': detector_decision,
            'detector_outcome': detector_outcome,
            'policy_decision': mapped_outcomes['policy_decision'],
            'attack_outcome': mapped_outcomes['attack_outcome'],
            'detector_success': bool(detector_success),
            'detector_error': detector_error if detector_outcome == 'ERROR' else None,
            'liveness_score': score,
            'confidence': liveness_result.get('signal_quality'),
            'signal_quality': liveness_result.get('signal_quality'),
            'snr': liveness_result.get('snr'),
            'heart_rate_bpm': liveness_result.get('heart_rate_bpm', liveness_result.get('heart_rate_estimate')),
            'physiological_consistency': liveness_result.get('physiological_consistency'),
            'peak_frequency': liveness_result.get('peak_frequency'),
            'frames_processed': liveness_result.get('frames_processed'),
            'frames_detected': liveness_result.get('frames_detected'),
            'signal_length': liveness_result.get('signal_length'),
            'face_detection_rate': liveness_result.get('face_detection_rate'),
            'bvp_present': liveness_result.get('bvp_present'),
            'face_detected': liveness_result.get('face_detected'),
            'processing_time': liveness_result.get('processing_time', 0),
            'timestamp': datetime.now().isoformat(),
            'algorithm_version': liveness_result.get('algorithm_version'),
            'success': True,
            'device_result': device_result if device_profile and device_profile != 'none' else None,
            'lighting_result': lighting_result if lighting_profile and lighting_profile != 'none' else None,
            'liveness_result': liveness_result
        }
        
        return result
    
    def _validate_config(self, config: Dict):
        """Validate experiment configuration"""
        reserved_fields = {
            'valid_for_analysis',
            'review_status',
            'review_decision',
            'batch_id',
        }
        supplied_review_fields = reserved_fields.intersection(config)
        if supplied_review_fields:
            fields = ', '.join(sorted(supplied_review_fields))
            raise ValueError(f"Experiment configuration cannot set review fields: {fields}")

        required_fields = ['class', 'device', 'lighting']
        for field in required_fields:
            if field not in config:
                raise ValueError(f"Missing required config field: {field}")
                
        # Validate class
        if config['class'] not in ['REAL', 'FAKE', 'BOTH']:
            raise ValueError(f"Invalid class: {config['class']}")
            
        # Validate device
        device_profiles = set(self.simulation_profiles['device']['profiles'])
        if config['device'] not in device_profiles | {'custom', 'none'}:
            raise ValueError(f"Invalid device profile: {config['device']}")
        if config['device'] == 'custom':
            self.device_simulator.validate_custom_params(
                config.get('device_custom_params'),
                require_all=True,
            )
        elif config.get('device_custom_params') is not None:
            raise ValueError('device_custom_params requires device="custom"')
            
        # Validate lighting
        lighting_profiles = set(self.simulation_profiles['lighting']['profiles'])
        lighting_aliases = set(
            self.simulation_profiles['lighting'].get('aliases', {})
        )
        if config['lighting'] not in lighting_profiles | lighting_aliases | {'custom', 'none'}:
            raise ValueError(f"Invalid lighting profile: {config['lighting']}")
        if config['lighting'] == 'custom':
            self.lighting_simulator.validate_custom_params(
                config.get('lighting_custom_params')
            )
        elif config.get('lighting_custom_params') is not None:
            raise ValueError('lighting_custom_params requires lighting="custom"')

        if config.get('dataset', 'research_dataset') not in (
            'research_dataset',
            'genuine_dataset',
            'ai_dataset',
        ):
            raise ValueError(f"Invalid dataset selection: {config['dataset']}")
        if 'max_videos' in config and (
            isinstance(config['max_videos'], bool)
            or not isinstance(config['max_videos'], int)
            or config['max_videos'] < 1
        ):
            raise ValueError('max_videos must be a positive integer')
        if 'random_seed' in config and (
            isinstance(config['random_seed'], bool)
            or not isinstance(config['random_seed'], int)
        ):
            raise ValueError('random_seed must be an integer')
        if config.get('balance_mode', 'balanced') not in ('balanced', 'natural'):
            raise ValueError("balance_mode must be 'balanced' or 'natural'")
        detector_config_name = config.get('detector_config_name', 'CHROM-default')
        if not isinstance(detector_config_name, str):
            raise ValueError('detector_config_name must be a string')
        resolve_detector_configuration(detector_config_name)
    
    def get_status(self, experiment_id: str) -> Optional[Dict]:
        """Get experiment status"""
        if experiment_id not in self.experiments:
            return None
            
        experiment = self.experiments[experiment_id]
        validity = self.get_experiment_validity(experiment_id)
        
        return {
            'id': experiment['id'],
            'batch_id': experiment.get('batch_id'),
            'status': experiment['status'],
            'config': experiment['config'],
            'progress': experiment['progress'],
            'processed_count': experiment['processed_count'],
            'total_count': experiment['total_count'],
            'start_time': experiment['start_time'],
            'end_time': experiment.get('end_time'),
            'errors_count': len(experiment.get('errors', [])),
            'valid_for_analysis': validity['valid_for_analysis'],
            'invalid_reason': validity['invalid_reason'],
            'review_status': validity['review_status'],
            'integrity': validity.get('integrity'),
            'latest_review': validity.get('latest_review'),
        }
    
    def pause_experiment(self, experiment_id: str) -> Dict:
        """Pause a running experiment"""
        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        with self._state_lock:
            experiment = self.experiments[experiment_id]
            if experiment['status'] != 'running':
                raise ValueError(f"Experiment {experiment_id} is not running")
            experiment['status'] = 'paused'
            self._persist_experiment(experiment)
        return {
            'id': experiment_id,
            'status': 'paused',
            'progress': experiment['progress']
        }
    
    def resume_experiment(self, experiment_id: str) -> Dict:
        """Resume a paused experiment"""
        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        with self._state_lock:
            experiment = self.experiments[experiment_id]
            if experiment['status'] != 'paused':
                raise ValueError(f"Experiment {experiment_id} is not paused")
            batch_id = experiment.get('batch_id')
            if batch_id:
                batch_rows = self._execute(
                    'SELECT status FROM experiment_batches WHERE batch_id = ?',
                    (batch_id,),
                    fetch=True,
                )
                if (
                    not batch_rows
                    or batch_rows[0]['status'] != 'running'
                    or batch_id not in self._batch_threads
                    or self._batch_cancel_events.get(batch_id, threading.Event()).is_set()
                ):
                    raise ValueError(
                        f'Experiment batch {batch_id} is no longer resumable.'
                    )
            experiment['status'] = 'running'
            self._persist_experiment(experiment)
        return {
            'id': experiment_id,
            'status': 'running',
            'progress': experiment['progress']
        }
    
    def cancel_experiment(self, experiment_id: str) -> Dict:
        """Cancel an initialized, running, or paused experiment."""
        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        with self._state_lock:
            experiment = self.experiments[experiment_id]
            if experiment['status'] not in ('initialized', 'running', 'paused'):
                raise ValueError(f"Experiment {experiment_id} cannot be cancelled")
            experiment['status'] = 'cancelled'
            experiment['end_time'] = datetime.now().isoformat()
            self._persist_experiment(experiment)
            batch_id = experiment.get('batch_id')
            if batch_id:
                batch_rows = self._execute(
                    'SELECT status FROM experiment_batches WHERE batch_id = ?',
                    (batch_id,),
                    fetch=True,
                )
                if batch_rows and batch_rows[0]['status'] not in (
                    'completed',
                    'failed',
                    'cancelled',
                ):
                    self._persist_batch_status(batch_id, 'cancelling')
                    cancel_event = self._batch_cancel_events.get(batch_id)
                    if cancel_event:
                        cancel_event.set()
        
        return {
            'id': experiment_id,
            'status': 'cancelled'
        }
    
    def get_results(self, experiment_id: Optional[str] = None,
                   device: Optional[str] = None,
                   lighting: Optional[str] = None,
                   class_filter: Optional[str] = None,
                   created_after: Optional[str] = None,
                   created_before: Optional[str] = None) -> List[Dict]:
        """Get filtered experiment results, including experiment creation dates."""
        results = []

        def in_date_range(created_at: Optional[str]) -> bool:
            if created_after and (not created_at or created_at < created_after):
                return False
            if created_before and (not created_at or created_at > created_before):
                return False
            return True

        if experiment_id:
            if experiment_id in self.experiments:
                experiment = self.experiments[experiment_id]
                if in_date_range(experiment.get('start_time')):
                    results = experiment.get('results', [])
            else:
                rows = self._execute(
                    'SELECT created_at FROM experiments WHERE id = ?',
                    (experiment_id,),
                    fetch=True,
                )
                if not rows and not created_after and not created_before:
                    results = self._load_results(experiment_id)
                elif rows and in_date_range(rows[0]['created_at']):
                    results = self._load_results(experiment_id)
        else:
            for experiment in self.experiments.values():
                if in_date_range(experiment.get('start_time')):
                    results.extend(experiment.get('results', []))
            if not results:
                query = 'SELECT DISTINCT r.experiment_id FROM experiment_results r JOIN experiments e ON e.id = r.experiment_id'
                clauses = []
                params = []
                if created_after:
                    clauses.append('e.created_at >= ?')
                    params.append(created_after)
                if created_before:
                    clauses.append('e.created_at <= ?')
                    params.append(created_before)
                if clauses:
                    query += ' WHERE ' + ' AND '.join(clauses)
                exp_rows = self._execute(query, tuple(params), fetch=True)
                for row in exp_rows:
                    results.extend(self._load_results(row['experiment_id']))

        # Apply existing result-level filters
        if device:
            results = [r for r in results if r.get('device_condition') == device]
            
        if lighting:
            results = [r for r in results if r.get('lighting_condition') == lighting]
            
        if class_filter:
            results = [r for r in results if r.get('true_class') == class_filter]
            
        return results
    
    def get_experiment_count(self) -> int:
        """Get total number of experiments"""
        return len(self.experiments)
    
    def get_completed_count(self) -> int:
        """Get number of completed experiments"""
        return sum(1 for e in self.experiments.values() 
                  if e['status'] == 'completed')

    def clear_experiments(self) -> Dict:
        """Delete all persisted and in-memory experiment sessions and results."""
        if self.running:
            raise RuntimeError('Cannot clear experiments while an experiment is running')

        with self._state_lock:
            result_count = self._connection.execute(
                'SELECT COUNT(*) FROM experiment_results'
            ).fetchone()[0]
            experiment_count = self._connection.execute(
                'SELECT COUNT(*) FROM experiments'
            ).fetchone()[0]

        if experiment_count or result_count:
            raise RuntimeError(
                'Historical experiment records are retained for research traceability and cannot be cleared.'
            )

        self._execute('DELETE FROM experiment_results')
        self._execute('DELETE FROM experiments')
        self.experiments.clear()
        self.results.clear()

        return {
            'deleted_experiments': experiment_count,
            'deleted_results': result_count,
        }

    def add_feedback(self, feedback: Dict) -> Dict:
        """Persist anonymised expert feedback for framework evaluation."""
        created_at = datetime.now().isoformat()
        with self._state_lock:
            cursor = self._connection.execute(
                'INSERT INTO expert_feedback (respondent, rating, comments, created_at) VALUES (?, ?, ?, ?)',
                (feedback.get('respondent', 'anonymous'), feedback.get('rating'), feedback.get('comments', ''), created_at),
            )
            self._connection.commit()
            feedback_id = cursor.lastrowid
        return {'id': feedback_id, 'respondent': feedback.get('respondent', 'anonymous'), 'rating': feedback.get('rating'), 'comments': feedback.get('comments', ''), 'created_at': created_at}

    def get_feedback(self) -> List[Dict]:
        """Load anonymised expert feedback."""
        rows = self._execute('SELECT * FROM expert_feedback ORDER BY id DESC', fetch=True)
        return [dict(row) for row in rows]

    def _get_experiment_integrity(self, experiment_id: str) -> Optional[Dict]:
        with self._state_lock:
            row = self._connection.execute(
                """
                SELECT status, processed_count, total_count, errors_json
                FROM experiments
                WHERE id = ?
                """,
                (experiment_id,),
            ).fetchone()
            if row is None:
                return None

            persisted_count = self._connection.execute(
                'SELECT COUNT(*) FROM experiment_results WHERE experiment_id = ?',
                (experiment_id,),
            ).fetchone()[0]
            failed_result_count = self._connection.execute(
                """
                SELECT COUNT(*) FROM experiment_results
                WHERE experiment_id = ? AND success IS NOT 1
                """,
                (experiment_id,),
            ).fetchone()[0]
        expected_count = int(row['total_count'] or 0)
        processed_count = int(row['processed_count'] or 0)
        error_history_available = row['errors_json'] is not None
        error_log_valid = False
        processing_errors = []

        if error_history_available:
            try:
                processing_errors = json.loads(row['errors_json'])
                if not isinstance(processing_errors, list):
                    raise ValueError('Processing-error data must be a list.')
                error_log_valid = True
            except (TypeError, json.JSONDecodeError, ValueError):
                processing_errors = [{'error': 'Persisted processing-error data is invalid.'}]

        processing_error_count = (
            len(processing_errors)
            if error_history_available and error_log_valid
            else None
        )
        count_match = (
            expected_count > 0
            and processed_count == expected_count
            and persisted_count == processed_count
        )
        no_processing_errors = (
            error_history_available
            and error_log_valid
            and processing_error_count == 0
            and failed_result_count == 0
        )
        eligible = (
            row['status'] == 'completed'
            and count_match
            and no_processing_errors
        )

        return {
            'status': row['status'],
            'expected_count': expected_count,
            'processed_count': processed_count,
            'persisted_result_count': persisted_count,
            'failed_result_count': failed_result_count,
            'processing_error_count': processing_error_count,
            'error_history_available': error_history_available,
            'error_history_valid': error_log_valid,
            'processing_errors': processing_errors,
            'counts_match': count_match,
            'eligible': eligible,
        }

    def get_experiment_validity(self, experiment_id: str) -> Dict:
        """Apply one validity policy to research analysis and historical review."""
        integrity = self._get_experiment_integrity(experiment_id)
        if integrity is None:
            return {
                'valid_for_analysis': False,
                'invalid_reason': 'Experiment not found.',
                'review_status': 'missing',
                'integrity': None,
                'latest_review': None,
            }

        if experiment_id in self.KNOWN_INVALID_EXPERIMENT_IDS:
            return {
                'valid_for_analysis': False,
                'invalid_reason': self.KNOWN_INVALID_EXPERIMENT_IDS[experiment_id],
                'review_status': 'invalid_known_defect',
                'integrity': integrity,
                'latest_review': None,
            }

        if integrity['status'] != 'completed':
            return {
                'valid_for_analysis': False,
                'invalid_reason': (
                    f"Experiment status is '{integrity['status']}'; "
                    'only completed experiments may be reviewed for analysis.'
                ),
                'review_status': 'invalid_incomplete',
                'integrity': integrity,
                'latest_review': None,
            }

        if not integrity['eligible']:
            if not integrity['error_history_available']:
                reason = 'Processing-error history is unavailable; it cannot be verified.'
            elif not integrity['error_history_valid']:
                reason = 'Processing-error history is invalid and cannot be verified.'
            elif integrity['processing_error_count'] != 0:
                reason = 'Processing errors were recorded.'
            elif integrity['failed_result_count'] != 0:
                reason = 'Failed persisted result rows were recorded.'
            elif not integrity['counts_match']:
                reason = (
                    'Completion counts and persisted result counts do not match.'
                )
            else:
                reason = 'Experiment integrity checks failed.'
            return {
                'valid_for_analysis': False,
                'invalid_reason': reason,
                'review_status': 'invalid_integrity',
                'integrity': integrity,
                'latest_review': None,
            }

        with self._state_lock:
            review_row = self._connection.execute(
                """
                SELECT decision, reviewer, reason, reviewed_at
                FROM experiment_reviews
                WHERE experiment_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (experiment_id,),
            ).fetchone()
        latest_review = dict(review_row) if review_row else None

        if latest_review is None:
            return {
                'valid_for_analysis': False,
                'invalid_reason': 'This experiment requires explicit review.',
                'review_status': 'review_required',
                'integrity': integrity,
                'latest_review': None,
            }
        if latest_review['decision'] != 'approved':
            return {
                'valid_for_analysis': False,
                'invalid_reason': latest_review['reason'],
                'review_status': 'rejected',
                'integrity': integrity,
                'latest_review': latest_review,
            }

        return {
            'valid_for_analysis': True,
            'invalid_reason': None,
            'review_status': 'approved',
            'integrity': integrity,
            'latest_review': latest_review,
        }

    def review_experiment(
        self,
        experiment_id: str,
        decision: str,
        reviewer: str,
        reason: str,
    ) -> Dict:
        """Append a human review after validating the experiment's persisted evidence."""
        decision = decision.strip().lower()
        reviewer = reviewer.strip()
        reason = reason.strip()

        if decision not in ('approved', 'rejected'):
            raise ValueError("Review decision must be 'approved' or 'rejected'.")
        if not reviewer or not reason:
            raise ValueError('Reviewer and review reason are required.')
        if experiment_id not in self.experiments:
            raise KeyError(f'Experiment {experiment_id} not found.')
        if decision == 'approved':
            validity = self.get_experiment_validity(experiment_id)
            if experiment_id in self.KNOWN_INVALID_EXPERIMENT_IDS:
                raise ValueError(validity['invalid_reason'])
            if not validity['integrity'] or not validity['integrity']['eligible']:
                raise ValueError(
                    validity['invalid_reason']
                    or 'Experiment integrity checks failed.'
                )

        with self._state_lock:
            self._connection.execute(
                """
                INSERT INTO experiment_reviews
                    (experiment_id, decision, reviewer, reason, reviewed_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    decision,
                    reviewer,
                    reason,
                    datetime.now().isoformat(),
                ),
            )
            self._connection.commit()
        return self.get_experiment_validity(experiment_id)

    def get_valid_results(self, experiment_id: Optional[str] = None) -> Dict:
        """Return isolated valid results or an explicit explanation; never combine experiments."""
        if not experiment_id:
            return {
                'valid': False,
                'reason': 'Select an experiment.',
                'experiment_id': None,
                'results': [],
            }

        validity = self.get_experiment_validity(experiment_id)
        if not validity['valid_for_analysis']:
            return {
                'valid': False,
                'reason': validity['invalid_reason'],
                'experiment_id': experiment_id,
                'review_status': validity['review_status'],
                'integrity': validity.get('integrity'),
                'results': [],
            }

        return {
            'valid': True,
            'reason': None,
            'experiment_id': experiment_id,
            'review_status': validity['review_status'],
            'integrity': validity.get('integrity'),
            'results': self.get_results(experiment_id=experiment_id),
        }