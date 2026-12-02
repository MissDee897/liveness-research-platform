"""
Experiment Runner - Manages and executes experiments
Academic Research Prototype - Not for Production Use
"""

import json
import uuid
import threading
import time
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)

class ExperimentRunner:
    """
    Runs controlled experiments for liveness detection research
    
    Supports:
    - Running experiments with different configurations
    - Pause/resume functionality
    - Progress tracking
    - Error logging
    """
    
    def __init__(self, dataset_manager, video_processor, 
                 device_simulator, lighting_simulator, liveness_detector,
                 db_path: Optional[str] = None):
        self.dataset_manager = dataset_manager
        self.video_processor = video_processor
        self.device_simulator = device_simulator
        self.lighting_simulator = lighting_simulator
        self.liveness_detector = liveness_detector
        project_root = Path(__file__).resolve().parents[3]
        self.db_path = Path(db_path) if db_path else project_root / 'data' / 'experiments.db'
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        
        self.experiments = {}
        self.results = {}
        self.running = False
        self.current_experiment = None
        self._init_db()
        self._load_experiments()
        
        # Configuration templates
        self.configurations = {
            'device_conditions': ['high', 'mid', 'low'],
            'lighting_conditions': ['optimal', 'moderate', 'poor'],
            'video_classes': ['REAL', 'FAKE'],
            'default_threshold': 0.5
        }
        
    def _init_db(self):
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
                created_at TEXT NOT NULL
            )
            """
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
                FOREIGN KEY(experiment_id) REFERENCES experiments(id)
            )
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
        return self._connection

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def close(self):
        """Close the SQLite connection. Useful during tests or shutdown."""
        try:
            if hasattr(self, '_connection'):
                self._connection.close()
        except Exception:
            pass

    def _execute(self, query: str, params: tuple = (), fetch: bool = False):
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
            INSERT INTO experiments (id, status, config, start_time, end_time, progress, processed_count, total_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status=excluded.status,
                config=excluded.config,
                start_time=excluded.start_time,
                end_time=excluded.end_time,
                progress=excluded.progress,
                processed_count=excluded.processed_count,
                total_count=excluded.total_count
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
                experiment.get('start_time') or datetime.now().isoformat(),
            ),
        )

    def _load_experiments(self):
        rows = self._execute(
            "SELECT * FROM experiments ORDER BY created_at DESC",
            fetch=True,
        )

        for row in rows:
            experiment = {
                'id': row['id'],
                'config': json.loads(row['config']) if row['config'] else {},
                'status': row['status'],
                'start_time': row['start_time'],
                'end_time': row['end_time'],
                'results': self._load_results(row['id']),
                'errors': [],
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
                success, raw_result
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            ),
        )

        self.results.setdefault(experiment_id, []).append(result)

    def get_configurations(self) -> Dict:
        """Get available experiment configurations"""
        return {
            'available_conditions': self.configurations,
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
    
    def run_experiment(self, experiment_id: str, config: Dict) -> Dict:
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
        
        # Initialize experiment
        experiment = {
            'id': experiment_id,
            'config': config,
            'status': 'initialized',
            'start_time': datetime.now().isoformat(),
            'end_time': None,
            'results': [],
            'errors': [],
            'processed_count': 0,
            'total_count': 0,
            'progress': 0.0
        }
        
        self.experiments[experiment_id] = experiment
        self._persist_experiment(experiment)
        
        # Start experiment in a separate thread
        thread = threading.Thread(
            target=self._run_experiment_thread,
            args=(experiment_id,)
        )
        thread.daemon = True
        thread.start()
        
        return experiment
    
    def _run_experiment_thread(self, experiment_id: str):
        """Run experiment in background thread"""
        experiment = self.experiments[experiment_id]
        config = experiment['config']
        
        try:
            experiment['status'] = 'running'
            self.running = True
            self.current_experiment = experiment_id
            
            # Get videos based on class selection
            class_filter = config.get('class')
            if class_filter == 'BOTH':
                videos = self.dataset_manager.get_videos()
            else:
                videos = self.dataset_manager.get_videos(class_filter=class_filter)

            selected_video_id = config.get('video_id')
            if selected_video_id:
                videos = [video for video in videos if video.get('video_id') == selected_video_id]
                if not videos:
                    raise ValueError(f"Video not found in dataset: {selected_video_id}")
            
            # Apply video limit
            max_videos = config.get('max_videos', len(videos))
            videos = videos[:max_videos]
            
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
                    logger.error(f"Error processing video: {str(e)}")
                    
            # Mark as completed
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
            device_result = self.device_simulator.simulate(
                video_path, device_profile
            )
            processed_path = device_result['processed_path']
        else:
            processed_path = video_path
            
        # Apply lighting simulation
        lighting_profile = config.get('lighting', 'optimal')
        if lighting_profile and lighting_profile != 'none':
            lighting_result = self.lighting_simulator.simulate(
                processed_path, lighting_profile
            )
            final_path = lighting_result['processed_path']
        else:
            final_path = processed_path
            
        # Run liveness detection
        liveness_config = {
            'threshold': config.get('threshold', 0.5)
        }
        liveness_result = self.liveness_detector.detect(
            final_path, liveness_config
        )
        score = liveness_result.get('liveness_score', 0)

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

        if not detector_success:
            prediction = 'INCONCLUSIVE'
            detector_decision = None
        elif accepted_detector_decision in ('LIVE', 'FAKE', 'INCONCLUSIVE'):
            prediction = accepted_detector_decision
            detector_decision = accepted_detector_decision
        else:
            prediction = 'INCONCLUSIVE'
            detector_decision = None

        # Build result entry.  Preserve the complete detector response and
        # expose the main metrics at top level for database/API/CSV use.
        result = {
            'experiment_id': config.get('experiment_id'),
            'video_id': video_id,
            'true_class': video.get('class') or video.get('label'),
            'device_condition': device_profile,
            'lighting_condition': lighting_profile,
            'attack_type': config.get('attack_type'),
            'injection_source': config.get('injection_source'),
            'prediction': prediction,
            'raw_detector_decision': raw_detector_decision,
            'detector_decision': detector_decision,
            'detector_success': bool(detector_success),
            'liveness_score': score,
            'confidence': liveness_result.get('signal_quality', 0),
            'signal_quality': liveness_result.get('signal_quality'),
            'snr': liveness_result.get('snr'),
            'heart_rate_bpm': liveness_result.get('heart_rate_bpm', liveness_result.get('heart_rate_estimate')),
            'physiological_consistency': liveness_result.get('physiological_consistency'),
            'peak_frequency': liveness_result.get('peak_frequency'),
            'frames_processed': liveness_result.get('frames_processed'),
            'frames_detected': liveness_result.get('frames_detected'),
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
        required_fields = ['class', 'device', 'lighting']
        for field in required_fields:
            if field not in config:
                raise ValueError(f"Missing required config field: {field}")
                
        # Validate class
        if config['class'] not in ['REAL', 'FAKE', 'BOTH']:
            raise ValueError(f"Invalid class: {config['class']}")
            
        # Validate device
        if config['device'] not in ['high', 'mid', 'low', 'none']:
            raise ValueError(f"Invalid device profile: {config['device']}")
            
        # Validate lighting
        if config['lighting'] not in ['optimal', 'moderate', 'poor', 'none']:
            raise ValueError(f"Invalid lighting profile: {config['lighting']}")
    
    def get_status(self, experiment_id: str) -> Optional[Dict]:
        """Get experiment status"""
        if experiment_id not in self.experiments:
            return None
            
        experiment = self.experiments[experiment_id]
        
        return {
            'id': experiment['id'],
            'status': experiment['status'],
            'config': experiment['config'],
            'progress': experiment['progress'],
            'processed_count': experiment['processed_count'],
            'total_count': experiment['total_count'],
            'start_time': experiment['start_time'],
            'end_time': experiment.get('end_time'),
            'errors_count': len(experiment.get('errors', []))
        }
    
    def pause_experiment(self, experiment_id: str) -> Dict:
        """Pause a running experiment"""
        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
            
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
            
        experiment = self.experiments[experiment_id]
        if experiment['status'] != 'paused':
            raise ValueError(f"Experiment {experiment_id} is not paused")
            
        experiment['status'] = 'running'
        self._persist_experiment(experiment)
        return {
            'id': experiment_id,
            'status': 'running',
            'progress': experiment['progress']
        }
    
    def cancel_experiment(self, experiment_id: str) -> Dict:
        """Cancel a running or paused experiment"""
        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
            
        experiment = self.experiments[experiment_id]
        if experiment['status'] not in ['running', 'paused']:
            raise ValueError(f"Experiment {experiment_id} cannot be cancelled")
            
        experiment['status'] = 'cancelled'
        experiment['end_time'] = datetime.now().isoformat()
        self._persist_experiment(experiment)
        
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

        result_count = self._connection.execute(
            'SELECT COUNT(*) FROM experiment_results'
        ).fetchone()[0]
        experiment_count = self._connection.execute(
            'SELECT COUNT(*) FROM experiments'
        ).fetchone()[0]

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
        cursor = self._connection.execute(
            'INSERT INTO expert_feedback (respondent, rating, comments, created_at) VALUES (?, ?, ?, ?)',
            (feedback.get('respondent', 'anonymous'), feedback.get('rating'), feedback.get('comments', ''), created_at),
        )
        self._connection.commit()
        return {'id': cursor.lastrowid, 'respondent': feedback.get('respondent', 'anonymous'), 'rating': feedback.get('rating'), 'comments': feedback.get('comments', ''), 'created_at': created_at}

    def get_feedback(self) -> List[Dict]:
        """Load anonymised expert feedback."""
        rows = self._execute('SELECT * FROM expert_feedback ORDER BY id DESC', fetch=True)
        return [dict(row) for row in rows]