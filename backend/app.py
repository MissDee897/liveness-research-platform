"""
Liveness Detection Research Platform - Backend API
Academic Research Prototype - Not for Production Use
"""

from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import csv
import io
import importlib.metadata
import os
import json
import platform
import sqlite3
import subprocess
import uuid
from urllib.parse import quote
from datetime import datetime, timezone
from time import perf_counter
from pathlib import Path
import logging
import cv2
from werkzeug.utils import secure_filename

# Import modules
from src.dataset.manager import DatasetManager, IndexOverwriteError
from src.video_processing.processor import VideoProcessor
from src.device_simulation.simulator import DeviceSimulator
from src.lighting_simulation.simulator import LightingSimulator
from src.liveness.rppg import RPPGLivenessDetector
from src.liveness.live_camera_test import LiveCameraTestService
from src.liveness.live_camera_api import create_live_camera_test_blueprint
from src.experiments.runner import ExperimentRunner
from src.analysis.statistics import RESEARCH_NOTE, StatisticalAnalyzer
from src.framework.decision import (
    DEFAULT_ASSUMPTIONS,
    RULE_TABLE,
    EvidenceNotApprovedError,
    analyze_approved_evidence,
)
from src.objectives import (
    make_objective_card,
)
from src.obs_injector import OBSInjector
from src.deepfake_generator import DeepFakeGenerator
from src.utils.logger import ResearchLogger

# Initialize Flask app
app = Flask(__name__)
CORS_ORIGIN = os.getenv('FRONTEND_ORIGIN', 'http://localhost:3000').strip()
if not CORS_ORIGIN:
    raise ValueError('FRONTEND_ORIGIN must be a non-empty origin')
CORS(app, origins=[CORS_ORIGIN])

HOST = os.getenv('HOST', '127.0.0.1')
PORT = int(os.getenv('PORT', '5001'))
DEBUG = os.getenv('FLASK_DEBUG', '0').lower() in ('1', 'true', 'yes')
BACKEND_DIR = Path(__file__).resolve().parent
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = Path(BASE_DIR).parent
DEFAULT_DATA_PATH = BACKEND_DIR.parent / 'data'
DATA_PATH = Path(os.getenv('DATA_PATH', str(DEFAULT_DATA_PATH)))
EXPERIMENT_DB_PATH = Path(
    os.getenv('EXPERIMENT_DB_PATH', str(PROJECT_ROOT / 'data' / 'experiments.db'))
).expanduser().resolve()
LIVE_CAMERA_TEST_DB_PATH = Path(
    os.getenv('LIVE_CAMERA_TEST_DB_PATH', str(DATA_PATH / 'live_camera_tests.db'))
).expanduser().resolve()
if os.path.normcase(str(EXPERIMENT_DB_PATH)) == os.path.normcase(str(LIVE_CAMERA_TEST_DB_PATH)):
    raise ValueError('Live-camera tests and experiments must use separate database files.')
PROCESSED_DIR = Path(os.path.abspath(os.path.join(BASE_DIR, '..', 'data', 'processed')))
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
print(f'[INIT] PROCESSED_DIR = {PROCESSED_DIR}', flush=True)
print(f'[INIT] Exists: {os.path.exists(PROCESSED_DIR)}', flush=True)

# Configuration
app.config['UPLOAD_FOLDER'] = str(DATA_PATH / 'processed')
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024  # 1GB max
app.config['DATASET_PATH'] = str(DATA_PATH)
app.config['RESULTS_PATH'] = str(DATA_PATH / 'results')

# Initialize components
dataset_manager = DatasetManager(app.config['DATASET_PATH'])
video_processor = VideoProcessor()
device_simulator = DeviceSimulator()
lighting_simulator = LightingSimulator()
liveness_detector = RPPGLivenessDetector()
live_camera_test_service = LiveCameraTestService(
    liveness_detector,
    db_path=str(LIVE_CAMERA_TEST_DB_PATH),
    experiment_db_path=str(EXPERIMENT_DB_PATH),
    dataset_video_lookup=dataset_manager.get_video_metadata,
)
app.register_blueprint(create_live_camera_test_blueprint(live_camera_test_service))
experiment_runner = ExperimentRunner(
    dataset_manager, 
    video_processor,
    device_simulator,
    lighting_simulator,
    liveness_detector,
    db_path=str(EXPERIMENT_DB_PATH),
)
statistical_analyzer = StatisticalAnalyzer()
obs_injector = OBSInjector()
deepfake_generator = DeepFakeGenerator()
research_logger = ResearchLogger()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.info('Project root: %s', PROJECT_ROOT)

# Auto-scan dataset on startup (no-op if no videos present yet)
try:
    dataset_manager.auto_scan_if_needed()
    logger.info(f"Dataset status on startup: {dataset_manager.get_status()}")
except Exception as _e:
    logger.warning(f"Auto-scan on startup skipped: {_e}")

# ============================================
# API ROUTES
# ============================================

@app.route('/', methods=['GET'])
def api_root():
    """Provide a helpful response when the backend URL is opened directly."""
    return jsonify({
        'name': 'Liveness Detection Research Platform API',
        'status': 'online',
        'health': '/api/health',
        'frontend': 'http://localhost:3000'
    })

@app.route('/api', methods=['GET'])
def api_index():
    """List the main API areas for users opening the backend directly."""
    return jsonify({
        'name': 'Liveness Detection Research Platform API',
        'status': 'online',
        'endpoints': ['/api/dataset/videos', '/api/dataset/verify-files', '/api/experiments/preview-selection', '/api/run-experiment', '/api/results', '/api/statistics', '/api/report'],
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'online',
        'version': '1.0.0',
        'timestamp': datetime.now().isoformat(),
        'environment': 'research-prototype'
    })

@app.route('/api/media', methods=['GET'])
def get_media():
    """Serve local dataset and processed media within the data directory."""
    requested_path = request.args.get('path', '')
    root = DATA_PATH.resolve()
    candidate = Path(requested_path).resolve()
    if root not in candidate.parents and candidate != root:
        return jsonify({'success': False, 'error': 'Media path is outside the data directory'}), 400
    if not candidate.is_file():
        return jsonify({'success': False, 'error': 'Media file not found'}), 404
    return send_file(candidate, conditional=True)

def resolve_processed_path(processed_path: str) -> Path:
    """Resolve only paths inside the canonical project processed directory."""
    candidate = Path(processed_path)
    resolved = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    return resolved.resolve()

@app.route('/api/processed', methods=['GET'])
def serve_processed_media():
    """Serve a processed simulator output from an approved project data directory."""
    requested_path = request.args.get('path', '')
    candidate = resolve_processed_path(requested_path)
    processed_root = PROCESSED_DIR.resolve()
    if processed_root != candidate and processed_root not in candidate.parents:
        return jsonify({'success': False, 'error': 'Processed path is outside data/processed'}), 400
    if not candidate.is_file():
        return jsonify({'success': False, 'error': 'Processed media file not found'}), 404
    return send_file(candidate, conditional=True)

@app.route('/api/video/processed/<path:filename>', methods=['GET'])
def serve_processed_video(filename):
    """Serve a processed video from data/processed with byte-range support."""
    logger.info('Serving processed video: %s', filename)
    processed_root = PROCESSED_DIR.resolve()
    safe_filename = secure_filename(filename)
    logger.info('Looking in: %s', processed_root)
    if safe_filename != filename:
        return jsonify({'success': False, 'error': 'Invalid processed video filename'}), 400
    candidate = next(
        (path.resolve() for path in processed_root.rglob(safe_filename) if path.is_file()),
        None,
    )
    if candidate is None or processed_root not in candidate.parents:
        return jsonify({'success': False, 'error': 'Processed video not found'}), 404
    logger.info('Full path: %s', candidate)
    download_requested = request.args.get('download') == '1'
    return send_from_directory(
        str(candidate.parent),
        candidate.name,
        mimetype='video/mp4',
        conditional=True,
        as_attachment=download_requested,
        download_name=candidate.name if download_requested else None,
    )

def processed_media_url(processed_path: str) -> str:
    """Build the browser URL for a processed simulator output."""
    candidate = resolve_processed_path(processed_path)
    return f"{request.host_url.rstrip('/')}/api/video/processed/{quote(candidate.name)}"

def original_media_url(original_path: str) -> str:
    """Build the browser URL for an original video stored under the data root."""
    return f"{request.host_url.rstrip('/')}/api/media?path={quote(str(Path(original_path).resolve()))}"

# ============================================
# DATASET MANAGEMENT
# ============================================

@app.route('/api/dataset/scan', methods=['POST'])
def scan_dataset():
    """Scan and index the dataset"""
    try:
        data = request.get_json(silent=True) or {}
        if not isinstance(data, dict):
            return jsonify({'success': False, 'error': 'Request body must be a JSON object'}), 400
        original_path = data.get('original_path')
        manipulated_path = data.get('manipulated_path')
        force = data.get('force', False)
        if not isinstance(force, bool):
            return jsonify({'success': False, 'error': 'force must be a boolean'}), 400
        result = dataset_manager.scan_dataset(original_path, manipulated_path, force=force)
        return jsonify({
            'success': True,
            'data': result,
            'message': 'Dataset scanned successfully'
        })
    except IndexOverwriteError as e:
        logger.warning('Dataset scan refused: %s', e)
        return jsonify({
            'success': False,
            'error': str(e),
            'data': e.as_dict(),
            'message': 'Dataset index was not changed'
        }), 409
    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        logger.error(f"Dataset scan failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e),
            'message': 'Failed to scan dataset'
        }), 500

@app.route('/api/dataset/rescan', methods=['POST'])
def rescan_dataset():
    """Re-scan the dataset using the current configured paths."""
    try:
        data = request.get_json(silent=True) or {}
        if not isinstance(data, dict):
            return jsonify({'success': False, 'error': 'Request body must be a JSON object'}), 400
        force = data.get('force', False)
        dry_run = data.get('dry_run', False)
        if not isinstance(force, bool) or not isinstance(dry_run, bool):
            return jsonify({
                'success': False,
                'error': 'force and dry_run must be booleans'
            }), 400
        result = dataset_manager.rescan(dry_run=dry_run, force=force)
        return jsonify({
            'success': True,
            'data': result,
            'message': 'Dataset re-scan completed'
        })
    except IndexOverwriteError as e:
        logger.warning('Dataset re-scan refused: %s', e)
        return jsonify({
            'success': False,
            'error': str(e),
            'data': e.as_dict(),
            'message': 'Dataset index was not changed'
        }), 409
    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        logger.error(f"Dataset rescan failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e),
            'message': 'Failed to re-scan dataset'
        }), 500

@app.route('/api/dataset/verify-files', methods=['GET'])
def verify_dataset_files():
    """Report which indexed video files are present without opening them."""
    try:
        return jsonify({
            'success': True,
            'data': dataset_manager.verify_files(),
        })
    except Exception as e:
        logger.error('Dataset file verification failed: %s', e)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/dataset/info', methods=['GET'])
def get_dataset_info():
    """Return dataset identity, counts, manipulation types, and citation."""
    try:
        return jsonify({'success': True, 'data': dataset_manager.get_dataset_info()})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/attack/obs/status', methods=['GET'])
def get_obs_status():
    """Report OBS installation, WebSocket, and virtual-camera readiness."""
    return jsonify({'success': True, 'data': obs_injector.get_status()})

@app.route('/api/dataset/status', methods=['GET'])
def get_dataset_status():
    """Get current dataset status"""
    try:
        status = dataset_manager.get_status()
        return jsonify({
            'success': True,
            'data': status
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/dataset/videos', methods=['GET'])
def get_videos():
    """Search and paginate indexed videos on the server."""
    try:
        class_filter = request.args.get('class')
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 20))
        search = request.args.get('search', '').strip().casefold()
        if page < 1:
            return jsonify({'success': False, 'error': 'page must be at least 1'}), 400
        if per_page < 1 or per_page > 100:
            return jsonify({
                'success': False,
                'error': 'per_page must be between 1 and 100',
            }), 400
        if len(search) > 200:
            return jsonify({
                'success': False,
                'error': 'search must be at most 200 characters',
            }), 400
        
        videos = dataset_manager.get_videos(class_filter=class_filter)
        if search:
            def searchable_text(video):
                return ' '.join(
                    str(video.get(field) or '')
                    for field in ('video_id', 'filename', 'manipulation_type', 'path')
                ).casefold()

            videos = [video for video in videos if search in searchable_text(video)]

        start = (page - 1) * per_page
        end = start + per_page
        
        return jsonify({
            'success': True,
            'data': {
                'videos': videos[start:end],
                'total': len(videos),
                'page': page,
                'per_page': per_page,
                'total_pages': (len(videos) + per_page - 1) // per_page
            }
        })
    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/dataset/video/<video_id>', methods=['GET'])
@app.route('/api/dataset/video/<video_id>/metadata', methods=['GET'])
def get_video_metadata(video_id):
    """Get detailed metadata for a specific video"""
    try:
        metadata = dataset_manager.get_video_metadata(video_id)
        if not metadata:
            return jsonify({
                'success': False,
                'error': 'Video not found'
            }), 404
        return jsonify({
            'success': True,
            'data': metadata
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/dataset/inspect', methods=['POST'])
def inspect_video():
    """Run detailed inspection on a video"""
    try:
        data = request.json
        video_id = data.get('video_id')
        
        if not video_id:
            return jsonify({
                'success': False,
                'error': 'video_id required'
            }), 400
            
        inspection = dataset_manager.inspect_video(video_id)
        return jsonify({
            'success': True,
            'data': inspection
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# ============================================
# DEVICE SIMULATION
# ============================================

@app.route('/api/device-profiles', methods=['GET'])
@app.route('/api/device/profiles', methods=['GET'])
def get_device_profiles():
    """Get available device profiles"""
    try:
        profiles = device_simulator.get_profiles()
        return jsonify({
            'success': True,
            'data': profiles
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/run-device-simulation', methods=['POST'])
@app.route('/api/device/process', methods=['POST'])
def process_video_device():
    """Apply device simulation to a video"""
    try:
        data = request.get_json(silent=True) or {}
        video_path = data.get('video_path')
        profile = data.get('profile', 'mid')
        custom_params = data.get('custom_params', {})
        if not video_path:
            return jsonify({'success': False, 'error': 'video_path required'}), 400

        result = device_simulator.simulate(
            video_path,
            profile,
            custom_params,
            seed=data.get('seed', 0),
            video_id=data.get('video_id'),
        )
        result['processed_url'] = processed_media_url(result['processed_path'])
        return jsonify({'success': True, 'data': result})
    except FileNotFoundError as e:
        return jsonify({'success': False, 'error': str(e)}), 404
    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        logger.error(f"Device simulation failed: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================
# LIGHTING SIMULATION
# ============================================

@app.route('/api/lighting-conditions', methods=['GET'])
@app.route('/api/lighting/profiles', methods=['GET'])
def get_lighting_profiles():
    """Get available lighting profiles"""
    try:
        profiles = lighting_simulator.get_profiles()
        return jsonify({
            'success': True,
            'data': profiles
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/run-lighting-simulation', methods=['POST'])
@app.route('/api/lighting/process', methods=['POST'])
@app.route('/api/simulate/lighting', methods=['POST'])
def process_video_lighting():
    """Apply the shared lighting simulator to a video."""
    try:
        data = request.get_json(silent=True) or {}
        video_id = data.get('video_id')
        video_path = data.get('video_path')
        profile = data.get(
            'lighting_condition',
            data.get('condition', data.get('profile', 'normal')),
        )
        if not isinstance(profile, str):
            return jsonify({'success': False, 'error': 'lighting profile must be a string'}), 400
        profile = profile.strip().lower()

        if video_id and not video_path:
            video = dataset_manager.get_video_metadata(str(video_id))
            if not video:
                return jsonify({'success': False, 'error': f'Video {video_id} not found'}), 404
            video_path = video.get('path')
        if not video_path:

            return jsonify({'success': False, 'error': 'video_path or video_id required'}), 400

        source = Path(video_path).resolve()
        if not source.is_file():
            return jsonify({'success': False, 'error': 'Original video file not found'}), 404

        result = lighting_simulator.simulate(
            str(source),
            profile,
            data.get('custom_params'),
            seed=data.get('seed', 0),
            video_id=str(video_id) if video_id else source.stem,
        )
        result.update({
            'processed_video_url': processed_media_url(result['processed_path']),
            'original_video_url': original_media_url(str(source)),
            'condition': result['profile'],
            'brightness': result['parameters']['brightness'],
            'beta': (result['parameters']['brightness'] - 1.0) * 100.0,
        })
        logger.info('Processed lighting video saved to: %s', result['processed_path'])
        return jsonify({'success': True, **result, 'data': result})
    except FileNotFoundError as e:
        return jsonify({'success': False, 'error': str(e)}), 404
    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        logger.error(f"Lighting simulation failed: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================
# LIVENESS DETECTION
# ============================================

@app.route('/api/run-liveness-detection', methods=['POST'])
@app.route('/api/liveness/detect', methods=['POST'])
def detect_liveness():
    """Run liveness detection on a video"""
    try:
        data = request.json
        video_path = data.get('video_path')
        config = data.get('config', {})
        
        if not video_path:
            return jsonify({
                'success': False,
                'error': 'video_path required'
            }), 400
            
        result = liveness_detector.detect(video_path, config)
        if not result.get('success'):
            return jsonify({
                'success': False,
                'error': result.get('error', 'rPPG analysis could not be completed'),
                'data': result,
            }), 422
        return jsonify({
            'success': True,
            **result,
            'data': result,
        })
    except Exception as e:
        logger.error(f"Liveness detection failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/liveness/status', methods=['GET'])
def get_liveness_status():
    """Get liveness detector status"""
    try:
        status = liveness_detector.get_status()
        return jsonify({
            'success': True,
            'data': status
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# ============================================
# EXPERIMENTS
# ============================================

@app.route('/api/experiments/configurations', methods=['GET'])
def get_experiment_configurations():
    """Get available experiment configurations"""
    try:
        configs = experiment_runner.get_configurations()
        return jsonify({
            'success': True,
            'data': configs
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/experiments/preview-selection', methods=['POST'])
def preview_experiment_selection():
    """Preview a seeded experiment sample without creating a run or writing data."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'error': 'Request body must be a JSON object'}), 400
    try:
        config = data.get('config', data)
        if not isinstance(config, dict):
            return jsonify({'success': False, 'error': 'config must be a JSON object'}), 400
        selection = experiment_runner.preview_selection(config)
        return jsonify({'success': True, 'data': selection})
    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        logger.error('Experiment selection preview failed: %s', e)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/run-experiment', methods=['POST'])
@app.route('/api/experiments/run', methods=['POST'])
def run_experiment():
    """Run an experiment"""
    try:
        data = request.get_json(silent=True) or {}
        if not isinstance(data, dict):
            return jsonify({'success': False, 'error': 'Request body must be a JSON object'}), 400
        config = data.get('config', {})
        if not isinstance(config, dict):
            return jsonify({'success': False, 'error': 'config must be a JSON object'}), 400
        
        # Generate experiment ID
        experiment_id = f"EXP-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        
        # Start experiment
        result = experiment_runner.run_experiment(experiment_id, config)
        
        return jsonify({
            'success': True,
            'data': result,
            'experiment_id': experiment_id
        })
    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        logger.error(f"Experiment failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/experiments/<experiment_id>/status', methods=['GET'])
def get_experiment_status(experiment_id):
    """Get experiment status"""
    try:
        status = experiment_runner.get_status(experiment_id)
        if not status:
            return jsonify({
                'success': False,
                'error': 'Experiment not found'
            }), 404
        return jsonify({
            'success': True,
            'data': status
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/experiments/<experiment_id>/pause', methods=['POST'])
def pause_experiment(experiment_id):
    """Pause an experiment"""
    try:
        result = experiment_runner.pause_experiment(experiment_id)
        return jsonify({
            'success': True,
            'data': result
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/experiments/<experiment_id>/resume', methods=['POST'])
def resume_experiment(experiment_id):
    """Resume an experiment"""
    try:
        result = experiment_runner.resume_experiment(experiment_id)
        return jsonify({
            'success': True,
            'data': result
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/experiments/<experiment_id>/cancel', methods=['POST'])
def cancel_experiment(experiment_id):
    """Cancel an experiment"""
    try:
        result = experiment_runner.cancel_experiment(experiment_id)
        return jsonify({
            'success': True,
            'data': result
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/experiments/clear', methods=['DELETE'])
def clear_experiments():
    """Delete all historical experiment sessions and result rows."""
    try:
        result = experiment_runner.clear_experiments()
        return jsonify({
            'success': True,
            'data': result,
            'message': 'Historical experiments cleared successfully'
        })
    except RuntimeError as error:
        return jsonify({
            'success': False,
            'error': str(error)
        }), 409
    except Exception as error:
        return jsonify({
            'success': False,
            'error': str(error)
        }), 500

@app.route('/api/results', methods=['GET'])
@app.route('/api/experiments/results', methods=['GET'])
def get_experiment_results():
    """Get experiment results with filtering"""
    try:
        experiment_id = request.args.get('experiment_id')
        device = request.args.get('device')
        lighting = request.args.get('lighting')
        class_filter = request.args.get('class')
        created_after = request.args.get('created_after')
        created_before = request.args.get('created_before')
        
        results = experiment_runner.get_results(
            experiment_id=experiment_id,
            device=device,
            lighting=lighting,
            class_filter=class_filter,
            created_after=created_after,
            created_before=created_before,
        )
        experiment_ids = {
            row.get('experiment_id')
            for row in results
            if row.get('experiment_id')
        }
        if experiment_id:
            experiment_ids.add(experiment_id)
        research_statuses = {
            run_id: experiment_runner.get_experiment_validity(run_id)
            for run_id in sorted(experiment_ids)
        }
        
        return jsonify({
            'success': True,
            'data': results,
            'research_status': (
                research_statuses.get(experiment_id)
                if experiment_id
                else research_statuses
            ),
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/experiments', methods=['GET'])
def get_experiments():
    """List persisted experiment runs."""
    experiments = list(experiment_runner.experiments.values())
    return jsonify({'success': True, 'data': [experiment_runner.get_status(item['id']) for item in experiments]})

@app.route('/api/experiment-batches/preview', methods=['POST'])
def preview_experiment_batch():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'error': 'Request body must be a JSON object'}), 400
    design = data.get('design', data)
    try:
        preview = experiment_runner.preview_experiment_batch(design)
        return jsonify({'success': True, 'data': preview})
    except ValueError as error:
        return jsonify({'success': False, 'error': str(error)}), 400
    except Exception as error:
        logger.exception('Experiment batch preview failed')
        return jsonify({'success': False, 'error': str(error)}), 500

@app.route('/api/experiment-batches', methods=['GET'])
def get_experiment_batches():
    return jsonify({
        'success': True,
        'data': experiment_runner.get_experiment_batches(),
    })

@app.route('/api/experiment-batches', methods=['POST'])
def create_experiment_batch():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'error': 'Request body must be a JSON object'}), 400
    design = data.get('design', data)
    try:
        batch = experiment_runner.create_experiment_batch(design)
        return jsonify({'success': True, 'data': batch}), 202
    except ValueError as error:
        return jsonify({'success': False, 'error': str(error)}), 400
    except Exception as error:
        logger.exception('Experiment batch creation failed')
        return jsonify({'success': False, 'error': str(error)}), 500

@app.route('/api/experiment-batches/<batch_id>', methods=['GET'])
def get_experiment_batch(batch_id):
    batch = experiment_runner.get_experiment_batch_status(batch_id)
    if batch is None:
        return jsonify({'success': False, 'error': f'Experiment batch {batch_id} not found.'}), 404
    return jsonify({'success': True, 'data': batch})

@app.route('/api/experiment-batches/<batch_id>/cancel', methods=['POST'])
def cancel_experiment_batch(batch_id):
    try:
        batch = experiment_runner.cancel_experiment_batch(batch_id)
        return jsonify({'success': True, 'data': batch})
    except KeyError as error:
        return jsonify({'success': False, 'error': str(error)}), 404
    except ValueError as error:
        return jsonify({'success': False, 'error': str(error)}), 409

@app.route('/api/experiment-batches/<batch_id>/analysis', methods=['GET'])
def analyze_experiment_batch(batch_id):
    validated = experiment_runner.get_valid_experiment_batch(batch_id)
    if not validated['valid']:
        return jsonify({
            'success': False,
            'error': validated['reason'],
            'data': {
                'batch_id': batch_id,
                'missing_children': validated['missing_children'],
                'unapproved_children': validated['unapproved_children'],
                'invalid_children': validated['invalid_children'],
            },
        }), 409
    try:
        analysis = statistical_analyzer.analyze_factorial_batch(
            batch_id,
            validated['children'],
            validated['design'],
        )
        return jsonify({'success': True, 'data': analysis})
    except ValueError as error:
        return jsonify({'success': False, 'error': str(error)}), 400


@app.route('/api/framework/evidence', methods=['GET'])
def get_framework_evidence():
    """List only single experiments and batches that pass existing approval gates."""
    approved_experiments = []
    for experiment in experiment_runner.experiments.values():
        status = experiment_runner.get_status(experiment['id'])
        if status and status['valid_for_analysis'] and status['review_status'] == 'approved':
            approved_experiments.append({
                'id': status['id'],
                'config': status['config'],
                'completed_at': status.get('end_time'),
            })

    approved_batches = []
    for batch in experiment_runner.get_experiment_batches():
        validity = experiment_runner.get_valid_experiment_batch(batch['batch_id'])
        if validity['valid']:
            approved_batches.append({
                'id': batch['batch_id'],
                'status': batch['status'],
                'child_count': len(validity['children']),
            })

    return jsonify({
        'success': True,
        'data': {
            'experiments': approved_experiments,
            'batches': approved_batches,
            'has_evidence': bool(approved_experiments or approved_batches),
            'rule_table': RULE_TABLE,
            'default_assumptions': DEFAULT_ASSUMPTIONS,
        },
    })


@app.route('/api/framework/what-if', methods=['POST'])
def analyze_framework_what_if():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'success': False, 'error': 'Request body must be a JSON object.'}), 400
    if 'results' in data or 'children' in data:
        return jsonify({
            'success': False,
            'error': 'Submit an experiment_id or batch_id; approved results are loaded by the server.',
        }), 400

    try:
        analysis = analyze_approved_evidence(
            experiment_runner,
            experiment_id=data.get('experiment_id'),
            batch_id=data.get('batch_id'),
            assumptions=data.get('assumptions'),
        )
        return jsonify({'success': True, 'data': analysis})
    except EvidenceNotApprovedError as error:
        return jsonify({'success': False, 'error': str(error)}), 409
    except ValueError as error:
        return jsonify({'success': False, 'error': str(error)}), 400


def _read_live_camera_evidence():
    """Read injection records without creating or migrating the live-camera DB."""
    database_path = LIVE_CAMERA_TEST_DB_PATH
    if not database_path.is_file():
        return {'records': [], 'warning': None}

    connection = sqlite3.connect(
        f'{database_path.as_uri()}?mode=ro',
        uri=True,
    )
    connection.row_factory = sqlite3.Row
    try:
        table_exists = connection.execute(
            """
            SELECT 1 FROM sqlite_master
            WHERE type = 'table' AND name = 'live_camera_tests'
            """
        ).fetchone()
        if table_exists is None:
            return {
                'records': [],
                'warning': (
                    'The live-camera database has no live_camera_tests table; '
                    'no live-camera evidence was counted.'
                ),
            }

        columns = {
            row['name']
            for row in connection.execute(
                'PRAGMA table_info(live_camera_tests)'
            )
        }
        required_columns = {
            'test_id',
            'dataset_video_id',
            'dataset_video_class',
            'capture_mode',
            'status',
            'injection_detector_outcome',
            'attack_outcome',
            'source_verification_json',
            'error_code',
            'started_at',
        }
        missing_columns = sorted(required_columns - columns)
        if missing_columns:
            legacy_count = connection.execute(
                'SELECT COUNT(*) FROM live_camera_tests'
            ).fetchone()[0]
            warning = (
                f'{legacy_count} legacy live-camera record(s) were excluded '
                'from Objective 1 evidence because injection metadata could '
                'not be verified. Missing columns: '
                f'{", ".join(missing_columns)}.'
            )
            return {'records': [], 'warning': warning}

        rows = connection.execute(
            """
            SELECT test_id, dataset_video_id, dataset_video_class, capture_mode,
                   status, injection_detector_outcome, attack_outcome,
                   source_verification_json, error_code
            FROM live_camera_tests
            WHERE capture_mode = 'virtual_camera_injection'
            ORDER BY started_at, test_id
            """
        ).fetchall()
    finally:
        connection.close()

    records = []
    for row in rows:
        record = dict(row)
        source_json = record.pop('source_verification_json')
        record['source_verification'] = json.loads(source_json) if source_json else None
        records.append(record)
    return {'records': records, 'warning': None}


def _source_name(identifier, label):
    return {'id': identifier, 'label': label}


@app.route('/api/objectives/evidence', methods=['GET'])
def get_objectives_evidence():
    """Return only approved, valid evidence, grouped without pooling unrelated runs."""
    approved_experiments = []
    for experiment in experiment_runner.experiments.values():
        experiment_id = experiment['id']
        validated = experiment_runner.get_valid_results(experiment_id)
        if not validated['valid']:
            continue
        status = experiment_runner.get_status(experiment_id)
        if not status or status.get('review_status') != 'approved':
            continue
        approved_experiments.append({
            'id': experiment_id,
            'config': status.get('config') or experiment.get('config') or {},
            'results': validated['results'],
        })

    approved_batches = []
    for batch in experiment_runner.get_experiment_batches():
        batch_id = batch['batch_id']
        validated = experiment_runner.get_valid_experiment_batch(batch_id)
        if not validated['valid']:
            continue
        analysis = statistical_analyzer.analyze_factorial_batch(
            batch_id,
            validated['children'],
            validated['design'],
        )
        scenario = analyze_approved_evidence(
            experiment_runner,
            batch_id=batch_id,
        )
        approved_batches.append({
            'id': batch_id,
            'children': validated['children'],
            'analysis': analysis,
            'scenario': scenario,
        })

    file_sources = []
    comparison_sources = []
    scenario_sources = []
    objective_two_sources = []
    for experiment in approved_experiments:
        experiment_id = experiment['id']
        results = experiment['results']
        config = experiment['config']
        comparison = statistical_analyzer.compare_physiological_metrics(results)
        file_sources.append({
            'id': experiment_id,
            'source_type': 'experiment',
            'label': 'simulated injection',
            'device_profile': config.get('device'),
            'lighting_profile': config.get('lighting'),
            'attack_metrics': statistical_analyzer.calculate_attack_rates(results),
            'policy_rates': statistical_analyzer.calculate_policy_rates(results),
        })
        comparison_sources.append({
            'id': experiment_id,
            'label': 'approved experiment',
            'comparisons': comparison['comparisons'],
            'effect_size': comparison['effect_size'],
            'research_note': comparison['research_note'],
        })
        scenario_sources.append({
            'id': experiment_id,
            'label': 'approved experiment',
            'analysis': analyze_approved_evidence(
                experiment_runner,
                experiment_id=experiment_id,
            ),
        })

    for batch in approved_batches:
        batch_id = batch['id']
        objective_two_sources.append({
            'id': batch_id,
            'heatmap_ready': batch['analysis']['heatmap_ready'],
            'factorial_tests': batch['analysis']['factorial_tests'],
            'conditions': batch['analysis']['conditions'],
        })
        file_sources.extend({
            'id': child['experiment_id'],
            'batch_id': batch_id,
            'condition_id': (
                f"{child['device_profile']}|{child['lighting_condition']}|"
                f"{child['detector_configuration']}"
            ),
            'source_type': 'batch_condition',
            'label': 'simulated injection',
            'device_profile': child['device_profile'],
            'lighting_profile': child['lighting_condition'],
            'attack_metrics': statistical_analyzer.calculate_attack_rates(
                child['results']
            ),
            'policy_rates': statistical_analyzer.calculate_policy_rates(
                child['results']
            ),
        } for child in batch['children'])
        comparison_sources.extend({
            'id': child['experiment_id'],
            'batch_id': batch_id,
            'condition_id': (
                f"{child['device_profile']}|{child['lighting_condition']}|"
                f"{child['detector_configuration']}"
            ),
            'label': 'approved batch condition',
            'comparisons': statistical_analyzer.compare_physiological_metrics(
                child['results']
            )['comparisons'],
        } for child in batch['children'])
        scenario_sources.append({
            'id': batch_id,
            'label': 'approved batch',
            'analysis': batch['scenario'],
        })

    live_evidence = _read_live_camera_evidence()
    live_records = live_evidence['records']
    live_camera_summary = None
    if live_records:
        outcomes = (
            'BYPASS',
            'INCONCLUSIVE',
            'ERROR',
            'ACCEPTED',
            'UNKNOWN',
        )
        outcome_counts = {outcome: 0 for outcome in outcomes}
        name_match_count = 0
        for record in live_records:
            attack_outcome = record.get('attack_outcome')
            outcome_counts[
                attack_outcome if attack_outcome in outcome_counts else 'UNKNOWN'
            ] += 1
            verification = record.get('source_verification') or {}
            name_match_count += int(
                verification.get('matches_known_virtual_camera') is True
            )
        live_camera_summary = {
            'record_count': len(live_records),
            'outcome_counts': outcome_counts,
            'name_match_count': name_match_count,
            'source_check_label': (
                'supervised proof of concept, name-based source check only; '
                'not proof of provenance'
            ),
        }

    objective_one_sources = [
        _source_name(item['id'], item['label'])
        for item in file_sources
    ]
    if live_camera_summary:
        objective_one_sources.append(
            _source_name('live_camera_tests', 'supervised virtual-camera records')
        )
    objective_one_metrics = {
        'file_based_results': file_sources or None,
        'live_camera_records': live_camera_summary,
    }

    objective_three_sources = [
        _source_name(item['id'], item['label'])
        for item in comparison_sources
    ]
    comparison_complete = any(
        comparison.get('u_statistic') is not None
        for source in comparison_sources
        for comparison in source['comparisons'].values()
    )
    objective_two_complete = any(
        test.get('available')
        for batch in objective_two_sources
        for test in batch['factorial_tests'].values()
    )
    objective_four_sources = [
        _source_name(item['id'], item['label'])
        for item in scenario_sources
    ]
    scenario_complete = any(
        source['analysis'].get('conditions')
        for source in scenario_sources
    )

    objectives = [
        make_objective_card(
            1,
            objective_one_sources,
            objective_one_metrics,
            complete=bool(file_sources and live_camera_summary),
        ),
        make_objective_card(
            2,
            [_source_name(item['id'], 'approved factorial batch') for item in objective_two_sources],
            {'batches': objective_two_sources or None},
            complete=objective_two_complete,
        ),
        make_objective_card(
            3,
            objective_three_sources,
            {'comparisons': comparison_sources or None},
            complete=comparison_complete,
        ),
        make_objective_card(
            4,
            objective_four_sources,
            {'scenarios': scenario_sources or None},
            complete=scenario_complete,
        ),
    ]
    return jsonify({
        'success': True,
        'data': {
            'objectives': objectives,
            'has_evidence': any(
                objective['status'] != 'No valid approved data'
                for objective in objectives
            ),
            'research_note': RESEARCH_NOTE,
            'warnings': (
                [live_evidence['warning']]
                if live_evidence['warning']
                else []
            ),
        },
    })


@app.route('/api/experiments/<experiment_id>', methods=['GET'])
def get_experiment(experiment_id):
    """Return one persisted experiment and its results."""
    experiment = experiment_runner.experiments.get(experiment_id)
    if not experiment:
        return jsonify({'success': False, 'error': 'Experiment not found'}), 404
    return jsonify({
        'success': True,
        'data': experiment,
        'research_status': experiment_runner.get_experiment_validity(experiment_id),
    })


@app.route('/api/experiments/<experiment_id>/review', methods=['POST'])
def review_experiment(experiment_id):
    """Record an explicit, auditable research review for one experiment."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    if 'valid_for_analysis' in data:
        return jsonify({
            'success': False,
            'error': 'Use an explicit review decision; valid_for_analysis is not accepted.',
        }), 400
    decision = data.get('decision')
    reviewer = data.get('reviewer')
    reason = data.get('reason')
    if not all(isinstance(value, str) and value.strip() for value in (decision, reviewer, reason)):
        return jsonify({
            'success': False,
            'error': 'decision, reviewer, and reason are required.',
        }), 400

    try:
        validity = experiment_runner.review_experiment(
            experiment_id,
            decision,
            reviewer,
            reason,
        )
    except KeyError as error:
        return jsonify({'success': False, 'error': str(error)}), 404
    except ValueError as error:
        return jsonify({'success': False, 'error': str(error)}), 409

    return jsonify({
        'success': True,
        'data': {
            'experiment_id': experiment_id,
            **validity,
        },
    })


def _validated_experiment_results(experiment_id):
    if not experiment_id:
        return None, ({
            'success': False,
            'error': 'Select an experiment.',
            'data': {'experiment_id': None, 'valid_for_analysis': False},
        }, 400)

    valid = experiment_runner.get_valid_results(experiment_id)
    if not valid['valid']:
        return None, ({
            'success': False,
            'error': valid['reason'],
            'data': {
                'experiment_id': experiment_id,
                'valid_for_analysis': False,
                'review_status': valid.get('review_status'),
                'integrity': valid.get('integrity'),
            },
        }, 409)

    return valid['results'], None


def _validated_analysis_request():
    data = request.get_json(silent=True)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        return None, None, ({
            'success': False,
            'error': 'A JSON object with experiment_id is required.',
        }, 400)
    if 'results' in data:
        return None, None, ({
            'success': False,
            'error': 'Submit an experiment_id; result arrays are loaded and validated by the server.',
        }, 400)

    experiment_id = data.get('experiment_id')
    results, error = _validated_experiment_results(experiment_id)
    return experiment_id, results, error


def _statistics_payload(experiment_id):
    results, error = _validated_experiment_results(experiment_id)
    if error:
        return None, error
    outcome_metrics = statistical_analyzer.calculate_attack_rates(results)
    policy_rates = statistical_analyzer.calculate_policy_rates(results)
    physiological_comparison = statistical_analyzer.compare_physiological_metrics(results)
    if not results:
        return {
            'experiment_id': experiment_id,
            'valid_for_analysis': True,
            'sample_size': 0,
            'outcome_summary': statistical_analyzer.outcome_summary([]),
            'attack_metrics': outcome_metrics,
            'policy_rates': policy_rates,
            'physiological_comparison': physiological_comparison,
            'research_note': RESEARCH_NOTE,
            'message': 'No results recorded for this experiment.',
        }, None

    return {
        'experiment_id': experiment_id,
        'valid_for_analysis': True,
        'sample_size': len(results),
        'outcome_summary': statistical_analyzer.outcome_summary(results),
        'accuracy': statistical_analyzer.calculate_accuracy(results),
        'far': statistical_analyzer.calculate_far(results),
        'frr': statistical_analyzer.calculate_frr(results),
        'confusion_matrix': statistical_analyzer.confusion_matrix(results),
        'attack_metrics': outcome_metrics,
        'policy_rates': policy_rates,
        'physiological_comparison': physiological_comparison,
        'research_note': RESEARCH_NOTE,
        'device_anova': statistical_analyzer.perform_anova(results, 'device'),
        'lighting_anova': statistical_analyzer.perform_anova(results, 'lighting'),
    }, None


@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Return statistics for one explicitly selected valid experiment."""
    experiment_id = request.args.get('experiment_id')
    payload, error = _statistics_payload(experiment_id)
    if error:
        body, status = error
        return jsonify(body), status
    return jsonify({'success': True, 'data': payload})

@app.route('/api/security', methods=['GET'])
def get_security_framework():
    """Return the defence-in-depth recommendations for this study."""
    return jsonify({'success': True, 'data': {
        'title': 'Defence-in-depth liveness security framework',
        'risk_levels': ['Low', 'Medium', 'High'],
        'recommendations': [
            {'priority': 1, 'control': 'Virtual camera and injection-source detection', 'risk': 'High', 'benefit': 'Blocks software-level video injection before biometric analysis.'},
            {'priority': 2, 'control': 'rPPG signal quality and physiological consistency checks', 'risk': 'High', 'benefit': 'Identifies missing or inconsistent blood-volume-pulse signals.'},
            {'priority': 3, 'control': 'Multimodal fallback verification', 'risk': 'Medium', 'benefit': 'Maintains access for genuine users when device or lighting degrades rPPG.'},
        ]
    }})

@app.route('/api/methodology', methods=['GET'])
def get_methodology():
    return jsonify({'success': True, 'data': {'design': 'Quantitative controlled experiment', 'population': 'FaceForensics++ open-source REAL and FAKE facial-video dataset', 'factors': ['device resource tier', 'lighting condition'], 'metrics': ['fail-closed and fail-open FAR/FRR with 95% Wilson intervals', 'bypass and inconclusive rates', 'INCONCLUSIVE/ERROR confusion matrix', 'Mann-Whitney U with rank-biserial effect size', 'ANOVA', 'Tukey HSD'], 'ethics': ['POPIA-aware data handling', 'anonymised expert feedback', 'no real banking customers']}})

@app.route('/api/architecture', methods=['GET'])
def get_architecture():
    return jsonify({'success': True, 'data': {'layers': [{'name': 'Research console', 'technology': 'React, TypeScript, MUI'}, {'name': 'API orchestration', 'technology': 'Flask REST API'}, {'name': 'Analysis pipeline', 'technology': 'OpenCV, rPPG, NumPy, SciPy'}, {'name': 'Persistence', 'technology': 'SQLite and indexed dataset metadata'}]}})

@app.route('/api/expert-feedback', methods=['POST'])
def add_expert_feedback():
    data = request.json or {}
    if not data.get('comments') and data.get('rating') is None:
        return jsonify({'success': False, 'error': 'Provide a rating or comments'}), 400
    return jsonify({'success': True, 'data': experiment_runner.add_feedback(data)}), 201

@app.route('/api/expert-feedback', methods=['GET'])
def get_expert_feedback():
    return jsonify({'success': True, 'data': experiment_runner.get_feedback()})

@app.route('/api/dashboard', methods=['GET'])
def get_dashboard():
    experiment_id = request.args.get('experiment_id')
    results, error = _validated_experiment_results(experiment_id)
    if error:
        body, status = error
        return jsonify(body), status

    dataset_info = dataset_manager.get_dataset_info()
    counts = dataset_info['video_counts']
    dataset_status = {
        'scanned': True,
        'total_videos': counts['total'],
        'original_count': counts['real'],
        'manipulated_count': counts['fake'],
        'source': dataset_info['source'],
        'citation': dataset_info['citation'],
    }
    accuracy_metrics = statistical_analyzer.calculate_accuracy(results)
    far_metrics = statistical_analyzer.calculate_far(results)
    frr_metrics = statistical_analyzer.calculate_frr(results)
    outcome_summary = statistical_analyzer.outcome_summary(results)
    attack_metrics = statistical_analyzer.calculate_attack_rates(results)
    policy_rates = statistical_analyzer.calculate_policy_rates(results)

    return jsonify({'success': True, 'data': {
        'experiment_id': experiment_id,
        'valid_for_analysis': True,
        'dataset': dataset_status,
        'experiments': {
            'total': 1,
            'completed': 1 if experiment_runner.experiments[experiment_id]['status'] == 'completed' else 0,
        },
        'results': {
            'total': len(results),
            'accuracy': accuracy_metrics.get('accuracy') if results else None,
            'far': far_metrics.get('far'),
            'frr': frr_metrics.get('frr'),
            'error_count': outcome_summary['error_count'],
            'outcome_summary': outcome_summary,
            'attack_metrics': attack_metrics,
            'policy_rates': policy_rates,
            'research_note': RESEARCH_NOTE,
            'live_count': outcome_summary['live_count'],
            'inconclusive_count': outcome_summary['inconclusive_count'],
            'unsupported_outcome_count': outcome_summary['unsupported_outcome_count'],
        }
    }})
@app.route('/api/report', methods=['GET'])
def get_report():
    experiment_id = request.args.get('experiment_id')
    statistics, error = _statistics_payload(experiment_id)
    if error:
        body, status = error
        return jsonify(body), status
    return jsonify({'success': True, 'data': {
        'title': 'Passive Liveness Detection Research Prototype',
        'proposal_context': 'South African low-resource mobile banking',
        'experiment_id': experiment_id,
        'statistics': statistics,
        'security': get_security_framework().json.get('data'),
    }})

# ============================================
# ATTACK INJECTION & GENERATION
# ============================================

@app.route('/api/attack/inject', methods=['POST'])
def trigger_obs_injection():
    """Report that automated OBS source switching is not implemented."""
    try:
        data = request.get_json(silent=True) or {}
        video_path = data.get('video_path')
        if not video_path:
            return jsonify({'success': False, 'error': 'video_path required'}), 400
        result = obs_injector.inject_video(video_path)
        if result.get('status') != 'injected':
            return jsonify({'success': False, 'data': result}), 409
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        logger.exception('OBS source switching was not performed: %s', e)
        return jsonify({
            'success': False,
            'error': f'OBS source switching was not performed: {e}',
        }), 500


@app.route('/api/generate/deepfacelab', methods=['POST'])
def generate_deepfacelab_video():
    try:
        data = request.json or {}
        source_video = data.get('source_video')
        target_faces = data.get('target_faces')
        output_path = data.get('output_path')
        if not source_video or not target_faces or not output_path:
            return jsonify({'success': False, 'error': 'source_video, target_faces, and output_path are required'}), 400
        result = deepfake_generator.generate_with_deepfacelab(source_video, target_faces, output_path)
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/generate/faceswap', methods=['POST'])
def generate_faceswap_video():
    try:
        data = request.json or {}
        source_video = data.get('source_video')
        target_faces = data.get('target_faces')
        output_path = data.get('output_path')
        if not source_video or not target_faces or not output_path:
            return jsonify({'success': False, 'error': 'source_video, target_faces, and output_path are required'}), 400
        result = deepfake_generator.generate_with_faceswap(source_video, target_faces, output_path)
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================
# STATISTICAL ANALYSIS
# ============================================

@app.route('/api/analysis/accuracy', methods=['POST'])
def calculate_accuracy():
    """Calculate accuracy metrics"""
    try:
        experiment_id, results, error = _validated_analysis_request()
        if error:
            body, status = error
            return jsonify(body), status
        
        if not results:
            return jsonify({
                'success': False,
                'error': 'No results provided'
            }), 400
            
        metrics = statistical_analyzer.calculate_accuracy(results)
        return jsonify({
            'success': True,
            'data': {'experiment_id': experiment_id, **metrics}
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/analysis/far', methods=['POST'])
def calculate_far():
    """Calculate False Acceptance Rate"""
    try:
        experiment_id, results, error = _validated_analysis_request()
        if error:
            body, status = error
            return jsonify(body), status
        
        if not results:
            return jsonify({
                'success': False,
                'error': 'No results provided'
            }), 400
            
        far_metrics = statistical_analyzer.calculate_far(results)
        policy_rates = statistical_analyzer.calculate_policy_rates(results)
        return jsonify({
            'success': True,
            'data': {
                'experiment_id': experiment_id,
                **far_metrics,
                'policy_rates': policy_rates,
            }
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/analysis/frr', methods=['POST'])
def calculate_frr():
    """Calculate False Rejection Rate"""
    try:
        experiment_id, results, error = _validated_analysis_request()
        if error:
            body, status = error
            return jsonify(body), status
        
        if not results:
            return jsonify({
                'success': False,
                'error': 'No results provided'
            }), 400
            
        frr_metrics = statistical_analyzer.calculate_frr(results)
        policy_rates = statistical_analyzer.calculate_policy_rates(results)
        return jsonify({
            'success': True,
            'data': {
                'experiment_id': experiment_id,
                **frr_metrics,
                'policy_rates': policy_rates,
            }
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/analysis/anova', methods=['POST'])
def perform_anova():
    """Perform ANOVA analysis"""
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            data = {}
        variable = data.get('variable', 'device')  # device, lighting, or class
        experiment_id, results, error = _validated_analysis_request()
        if error:
            body, status = error
            return jsonify(body), status
        
        if not results:
            return jsonify({
                'success': False,
                'error': 'No results provided'
            }), 400
            
        anova_results = statistical_analyzer.perform_anova(results, variable)
        anova_results['tukey_hsd'] = statistical_analyzer.perform_tukey_hsd(results, variable)
        anova_results['experiment_id'] = experiment_id
        return jsonify({
            'success': True,
            'data': anova_results
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/analysis/tukey-hsd', methods=['POST'])
def get_tukey_hsd():
    """Perform Tukey HSD on a chosen grouping variable."""
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            data = {}
        variable = data.get('variable', 'device')
        experiment_id, results, error = _validated_analysis_request()
        if error:
            body, status = error
            return jsonify(body), status
        if not results:
            return jsonify({'success': False, 'error': 'No results provided'}), 400
        outcome = statistical_analyzer.perform_tukey_hsd(results, variable)
        return jsonify({
            'success': True,
            'data': {'experiment_id': experiment_id, **outcome},
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/analysis/confusion-matrix', methods=['POST'])
def get_confusion_matrix():
    """Generate confusion matrix"""
    try:
        experiment_id, results, error = _validated_analysis_request()
        if error:
            body, status = error
            return jsonify(body), status
        
        if not results:
            return jsonify({
                'success': False,
                'error': 'No results provided'
            }), 400
            
        matrix = statistical_analyzer.confusion_matrix(results)
        return jsonify({
            'success': True,
            'data': {'experiment_id': experiment_id, **matrix}
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# ============================================
# RESEARCH LOG
# ============================================

@app.route('/api/logs', methods=['GET'])
def get_logs():
    """Get research logs"""
    try:
        experiment_id = request.args.get('experiment_id')
        logs = research_logger.get_logs(experiment_id)
        return jsonify({
            'success': True,
            'data': logs
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/logs', methods=['POST'])
def add_log():
    """Add a research log entry"""
    try:
        data = request.json
        log_entry = research_logger.add_entry(data)
        return jsonify({
            'success': True,
            'data': log_entry
        })
    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


def _export_result_row(result, condition_id=None, experiment_id=None, config=None):
    config = config or {}
    device_result = result.get('device_result') or {}
    lighting_result = result.get('lighting_result') or {}
    return {
        'condition_id': condition_id,
        'experiment_id': experiment_id or result.get('experiment_id'),
        'video_id': result.get('video_id'),
        'class': result.get('true_class'),
        'manipulation_type': result.get('manipulation_type'),
        'detector_outcome': result.get('detector_outcome'),
        'policy_decision': result.get('policy_decision'),
        'attack_outcome': result.get('attack_outcome'),
        'heart_rate_bpm': result.get('heart_rate_bpm'),
        'snr': result.get('snr'),
        'quality': result.get('signal_quality'),
        'consistency': result.get('physiological_consistency'),
        'signal_length': result.get('signal_length'),
        'face_detection_rate': result.get('face_detection_rate'),
        'bvp_present': result.get('bvp_present'),
        'device_profile': config.get('device') or result.get('device_condition'),
        'lighting_profile': config.get('lighting') or result.get('lighting_condition'),
        'effective_device_parameters': device_result.get('parameters'),
        'effective_lighting_parameters': lighting_result.get('parameters'),
    }


_EXPORT_VIDEO_FIELDS = (
    'condition_id',
    'experiment_id',
    'video_id',
    'class',
    'manipulation_type',
    'detector_outcome',
    'policy_decision',
    'attack_outcome',
    'heart_rate_bpm',
    'snr',
    'quality',
    'consistency',
    'signal_length',
    'face_detection_rate',
    'bvp_present',
    'device_profile',
    'lighting_profile',
    'effective_device_parameters',
    'effective_lighting_parameters',
)


def _experiment_export_config(experiment_id):
    experiment = experiment_runner.experiments.get(experiment_id) or {}
    status = experiment_runner.get_status(experiment_id) or {}
    config = status.get('config') or experiment.get('config') or {}
    return config if isinstance(config, dict) else {}


def _selected_ids(config, results):
    selection = config.get('selection')
    if not isinstance(selection, dict):
        selection = {}
    selected = config.get('selected_video_ids') or selection.get('selected_video_ids')
    return list(selected) if isinstance(selected, list) else [
        result.get('video_id') for result in results
    ]


def _detector_configuration_metadata(config):
    configuration = config.get('detector_configuration')
    if isinstance(configuration, dict):
        return configuration
    return {
        'name': config.get('detector_config_name'),
        'parameters': config.get('detector_parameters'),
        'hash': config.get('detector_configuration_hash'),
    }


def _statistics_for_export(results):
    outcome_summary = statistical_analyzer.outcome_summary(results)
    measurement_fields = (
        'heart_rate_bpm',
        'snr',
        'signal_quality',
        'physiological_consistency',
        'signal_length',
        'face_detection_rate',
        'bvp_present',
    )
    return {
        'outcome_summary': outcome_summary,
        'attack_rates': statistical_analyzer.calculate_attack_rates(results),
        'policy_rates': statistical_analyzer.calculate_policy_rates(results),
        'physiological_comparison': statistical_analyzer.compare_physiological_metrics(
            results
        ),
        'exclusion_counts': {
            'error_outcomes': outcome_summary['error_count'],
            'unsupported_outcomes': outcome_summary['unsupported_outcome_count'],
            'null_measurements': {
                field: sum(result.get(field) is None for result in results)
                for field in measurement_fields
            },
        },
    }


def _export_library_versions():
    return {
        'Python': platform.python_version(),
        'OpenCV': cv2.__version__,
        'NumPy': importlib.metadata.version('numpy'),
        'SciPy': importlib.metadata.version('scipy'),
    }


def _export_git_metadata():
    commit = subprocess.run(
        ['git', 'rev-parse', 'HEAD'],
        cwd=str(PROJECT_ROOT),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ['git', 'status', '--porcelain', '--untracked-files=all'],
        cwd=str(PROJECT_ROOT),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return {'commit_hash': commit, 'worktree_dirty': bool(status.strip())}


def _json_export_default(value):
    if hasattr(value, 'item'):
        return value.item()
    if hasattr(value, 'tolist'):
        return value.tolist()
    raise TypeError(f'Value of type {type(value).__name__} is not JSON serializable')


def _csv_value(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, allow_nan=False, default=_json_export_default)
    return value


def _send_reproducible_export(format_name, metadata, rows, statistics, filename):
    if format_name == 'json':
        payload = {
            'metadata': metadata,
            'rows': rows,
            'statistics': statistics,
        }
        content = json.dumps(
            payload,
            indent=2,
            allow_nan=False,
            default=_json_export_default,
        ).encode('utf-8')
        mimetype = 'application/json'
    else:
        stream = io.StringIO(newline='')
        fieldnames = ['record_type', 'metadata_key', 'metadata_value']
        fieldnames.extend(_EXPORT_VIDEO_FIELDS)
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for key, value in metadata.items():
            writer.writerow({
                'record_type': 'metadata',
                'metadata_key': key,
                'metadata_value': json.dumps(
                    value,
                    allow_nan=False,
                    default=_json_export_default,
                ),
            })
        for row in rows:
            writer.writerow({
                'record_type': 'video',
                **{key: _csv_value(row.get(key)) for key in _EXPORT_VIDEO_FIELDS},
            })
        content = stream.getvalue().encode('utf-8')
        mimetype = 'text/csv'
    return send_file(
        io.BytesIO(content),
        mimetype=mimetype,
        as_attachment=True,
        download_name=filename,
    )


def _single_experiment_export(experiment_id):
    results, error = _validated_experiment_results(experiment_id)
    if error:
        return None, error

    config = _experiment_export_config(experiment_id)
    rows = [
        _export_result_row(result, experiment_id=experiment_id, config=config)
        for result in results
    ]
    metadata = {
        'experiment_id': experiment_id,
        'batch_id': config.get('batch_id'),
        'random_seed': config.get('random_seed'),
        'selected_video_ids': _selected_ids(config, results),
        'detector_configuration': _detector_configuration_metadata(config),
        'device_profile': config.get('device'),
        'lighting_profile': config.get('lighting'),
        'effective_simulator_parameters': [
            {
                'video_id': row['video_id'],
                'device': row['effective_device_parameters'],
                'lighting': row['effective_lighting_parameters'],
            }
            for row in rows
        ],
        'library_versions': _export_library_versions(),
        'git': _export_git_metadata(),
        'export_timestamp': datetime.now(timezone.utc).isoformat(),
        'research_note': RESEARCH_NOTE,
    }
    return {
        'metadata': metadata,
        'rows': rows,
        'statistics': {
            'experiment': _statistics_for_export(results),
        },
    }, None


def _batch_export(batch_id):
    validated = experiment_runner.get_valid_experiment_batch(batch_id)
    if not validated['valid']:
        return None, ({
            'success': False,
            'error': validated['reason'],
            'data': {
                'batch_id': batch_id,
                'missing_children': validated['missing_children'],
                'unapproved_children': validated['unapproved_children'],
                'invalid_children': validated['invalid_children'],
            },
        }, 409)

    design = validated['design']
    rows = []
    condition_metadata = []
    condition_statistics = []
    for child in validated['children']:
        experiment_id = child['experiment_id']
        config = _experiment_export_config(experiment_id)
        condition_id = (
            f"{child['device_profile']}|{child['lighting_condition']}|"
            f"{child['detector_configuration']}"
        )
        child_rows = [
            _export_result_row(
                result,
                condition_id=condition_id,
                experiment_id=experiment_id,
                config=config,
            )
            for result in child['results']
        ]
        rows.extend(child_rows)
        condition_metadata.append({
            'experiment_id': experiment_id,
            'condition_id': condition_id,
            'device_profile': child['device_profile'],
            'lighting_profile': child['lighting_condition'],
            'detector_configuration': _detector_configuration_metadata(config),
        })
        condition_statistics.append({
            'experiment_id': experiment_id,
            'condition_id': condition_id,
            **_statistics_for_export(child['results']),
        })

    metadata = {
        'batch_id': batch_id,
        'design': design,
        'random_seed': design.get('random_seed'),
        'selected_video_ids': design.get('selected_video_ids'),
        'conditions': condition_metadata,
        'effective_simulator_parameters': [
            {
                'experiment_id': row['experiment_id'],
                'video_id': row['video_id'],
                'device': row['effective_device_parameters'],
                'lighting': row['effective_lighting_parameters'],
            }
            for row in rows
        ],
        'library_versions': _export_library_versions(),
        'git': _export_git_metadata(),
        'export_timestamp': datetime.now(timezone.utc).isoformat(),
        'research_note': RESEARCH_NOTE,
    }
    return {
        'metadata': metadata,
        'rows': rows,
        'statistics': {
            'conditions': condition_statistics,
            'pooled_batch_analysis': statistical_analyzer.analyze_factorial_batch(
                batch_id,
                validated['children'],
                design,
            ),
        },
    }, None


@app.route('/api/export/experiments/<experiment_id>/<format_name>', methods=['GET'])
def export_approved_experiment(experiment_id, format_name):
    if format_name not in ('csv', 'json'):
        return jsonify({'success': False, 'error': 'Format must be csv or json.'}), 400
    try:
        export_data, error = _single_experiment_export(experiment_id)
        if error:
            body, status = error
            return jsonify(body), status
        return _send_reproducible_export(
            format_name,
            export_data['metadata'],
            export_data['rows'],
            export_data['statistics'],
            f'{experiment_id}.{format_name}',
        )
    except Exception as error:
        logger.exception('Approved experiment export failed')
        return jsonify({'success': False, 'error': str(error)}), 500


@app.route('/api/export/batches/<batch_id>/<format_name>', methods=['GET'])
def export_approved_batch(batch_id, format_name):
    if format_name not in ('csv', 'json'):
        return jsonify({'success': False, 'error': 'Format must be csv or json.'}), 400
    try:
        export_data, error = _batch_export(batch_id)
        if error:
            body, status = error
            return jsonify(body), status
        return _send_reproducible_export(
            format_name,
            export_data['metadata'],
            export_data['rows'],
            export_data['statistics'],
            f'{batch_id}.{format_name}',
        )
    except Exception as error:
        logger.exception('Approved batch export failed')
        return jsonify({'success': False, 'error': str(error)}), 500


# ============================================
# EXPORT
# ============================================

@app.route('/api/export/csv', methods=['POST'])
def export_csv():
    """Export data as CSV"""
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({
                'success': False,
                'error': 'A JSON object is required.',
            }), 400

        export_type = data.get('type', 'results')
        is_result_export = (
            isinstance(export_type, str)
            and export_type.strip().lower() in ('results', 'experiment_results')
        )
        client_data = data.get('data', [])
        contains_experiment_rows = (
            isinstance(client_data, list)
            and any(
                isinstance(row, dict) and 'experiment_id' in row
                for row in client_data
            )
        )
        if contains_experiment_rows and not is_result_export:
            return jsonify({
                'success': False,
                'error': 'Experiment result exports must be loaded and validated by the server.',
            }), 400

        if is_result_export:
            if 'data' in data:
                return jsonify({
                    'success': False,
                    'error': 'Experiment result exports must be loaded and validated by the server.',
                }), 400
            export_data, validation_error = _validated_experiment_results(
                data.get('experiment_id')
            )
            if validation_error:
                body, status = validation_error
                return jsonify(body), status
        else:
            export_data = client_data
        
        if not export_data:
            return jsonify({
                'success': False,
                'error': 'No data to export'
            }), 400
            
        filename = statistical_analyzer.export_csv(export_data, export_type)
        return send_file(filename, as_attachment=True)
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# ============================================
# SYSTEM STATUS
# ============================================

@app.route('/api/system/status', methods=['GET'])
def get_system_status():
    """Get overall system status"""
    try:
        dataset_status = dataset_manager.get_status()
        experiment_count = experiment_runner.get_experiment_count()
        
        return jsonify({
            'success': True,
            'data': {
                'dataset': dataset_status,
                'experiments': {
                    'total': experiment_count,
                    'completed': experiment_runner.get_completed_count()
                },
                'device_profiles': len(device_simulator.get_profiles()),
                'lighting_profiles': len(lighting_simulator.get_profiles()),
                'liveness_status': liveness_detector.get_status(),
                'timestamp': datetime.now().isoformat()
            }
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# ============================================
# MAIN
# ============================================

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs(DATA_PATH / 'original', exist_ok=True)
    os.makedirs(DATA_PATH / 'manipulated', exist_ok=True)
    os.makedirs(DATA_PATH / 'processed', exist_ok=True)
    os.makedirs(DATA_PATH / 'results', exist_ok=True)
    
    # Run the app
    app.run(host=HOST, port=PORT, debug=DEBUG)