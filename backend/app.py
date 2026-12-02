"""
Liveness Detection Research Platform - Backend API
Academic Research Prototype - Not for Production Use
"""

from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import os
import json
import uuid
from urllib.parse import quote
from datetime import datetime
from time import perf_counter
from pathlib import Path
import logging
import cv2
from werkzeug.utils import secure_filename

# Import modules
from src.dataset.manager import DatasetManager
from src.video_processing.processor import VideoProcessor
from src.device_simulation.simulator import DeviceSimulator
from src.lighting_simulation.simulator import LightingSimulator
from src.liveness.rppg import RPPGLivenessDetector
from src.experiments.runner import ExperimentRunner
from src.analysis.statistics import StatisticalAnalyzer
from src.obs_injector import OBSInjector
from src.deepfake_generator import DeepFakeGenerator
from src.utils.logger import ResearchLogger

# Initialize Flask app
app = Flask(__name__)
CORS(app)

HOST = os.getenv('HOST', '0.0.0.0')
PORT = int(os.getenv('PORT', '5001'))
DEBUG = os.getenv('FLASK_DEBUG', '0').lower() in ('1', 'true', 'yes')
BACKEND_DIR = Path(__file__).resolve().parent
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = Path(BASE_DIR).parent
DEFAULT_DATA_PATH = BACKEND_DIR.parent / 'data'
DATA_PATH = Path(os.getenv('DATA_PATH', str(DEFAULT_DATA_PATH)))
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
experiment_runner = ExperimentRunner(
    dataset_manager, 
    video_processor,
    device_simulator,
    lighting_simulator,
    liveness_detector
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
        'endpoints': ['/api/dataset/videos', '/api/run-experiment', '/api/results', '/api/statistics', '/api/report'],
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
    return send_from_directory(
        str(candidate.parent),
        candidate.name,
        mimetype='video/mp4',
        conditional=True,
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
        data = request.json
        original_path = data.get('original_path')
        manipulated_path = data.get('manipulated_path')
        result = dataset_manager.scan_dataset(original_path, manipulated_path)
        return jsonify({
            'success': True,
            'data': result,
            'message': 'Dataset scanned successfully'
        })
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
        result = dataset_manager.rescan()
        return jsonify({
            'success': True,
            'data': result,
            'message': 'Dataset re-scanned successfully'
        })
    except Exception as e:
        logger.error(f"Dataset rescan failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e),
            'message': 'Failed to re-scan dataset'
        }), 500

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
    """Get videos with filtering"""
    try:
        class_filter = request.args.get('class')
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 50))
        
        videos = dataset_manager.get_videos(class_filter=class_filter)
        
        # Pagination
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
        data = request.json
        video_path = data.get('video_path')
        profile = data.get('profile', 'mid')
        custom_params = data.get('custom_params', {})
        
        if not video_path:
            return jsonify({
                'success': False,
                'error': 'video_path required'
            }), 400
            
        result = device_simulator.simulate(video_path, profile, custom_params)
        result['processed_url'] = processed_media_url(result['processed_path'])
        return jsonify({
            'success': True,
            'data': result
        })
    except Exception as e:
        logger.error(f"Device simulation failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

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
    """Transform every frame and save a verified MP4 in data/processed."""
    try:
        data = request.get_json(silent=True) or {}
        video_id = data.get('video_id')
        video_path = data.get('video_path')
        condition = data.get('lighting_condition', data.get('condition'))
        condition_parameters = {
            'dim': (0.5, 0),
            'moderate': (0.7, 10),
            'bright': (1.5, 30),
            'poor': (0.5, 0),
            'normal': (0.7, 10),
            'optimal': (1.5, 30),
        }
        if condition is None:
            condition = data.get('profile', 'moderate')
        condition = str(condition).lower()
        if condition not in condition_parameters:
            return jsonify({'success': False, 'error': 'lighting_condition must be dim, moderate, or bright'}), 400
        canonical_condition = {'poor': 'dim', 'normal': 'moderate', 'optimal': 'bright'}.get(condition, condition)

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

        alpha, beta = condition_parameters[condition]
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        started_at = perf_counter()
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            capture.release()
            return jsonify({'success': False, 'error': 'Could not open original video'}), 400

        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        filename = f'lighting_{canonical_condition}_{timestamp}.mp4'
        output_path = (PROCESSED_DIR / filename).resolve()
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.CAP_MSMF,
            cv2.VideoWriter_fourcc(*'avc1'),
            fps,
            (width, height),
        )
        writer_opened = writer.isOpened()
        frames_processed = 0
        try:
            if writer_opened:
                while True:
                    success, frame = capture.read()
                    if not success:
                        break
                    writer.write(cv2.convertScaleAbs(frame, alpha=alpha, beta=beta))
                    frames_processed += 1
        finally:
            capture.release()
            writer.release()

        logger.info('Processed lighting video saved to: %s', output_path)
        print(f'Processed lighting video saved to: {output_path}', flush=True)
        if not output_path.is_file() or output_path.stat().st_size <= 0:
            return jsonify({'success': False, 'error': 'File was not written to disk'}), 500
        if frames_processed == 0:
            output_path.unlink(missing_ok=True)
            return jsonify({'success': False, 'error': 'No video frames were processed'}), 400

        processing_time = round(perf_counter() - started_at, 3)
        processed_video_url = f'/api/video/processed/{filename}'
        result = {
            'processed_video_url': processed_video_url,
            'original_video_url': original_media_url(str(source)),
            'condition': canonical_condition,
            'brightness': alpha,
            'beta': beta,
            'processing_time': processing_time,
            'frames_processed': frames_processed,
            'processed_path': str(output_path),
        }
        return jsonify({'success': True, **result, 'data': result})
    except Exception as e:
        logger.error(f"Lighting simulation failed: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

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

@app.route('/api/run-experiment', methods=['POST'])
@app.route('/api/experiments/run', methods=['POST'])
def run_experiment():
    """Run an experiment"""
    try:
        data = request.json
        config = data.get('config', {})
        
        # Generate experiment ID
        experiment_id = f"EXP-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        
        # Start experiment
        result = experiment_runner.run_experiment(experiment_id, config)
        
        return jsonify({
            'success': True,
            'data': result,
            'experiment_id': experiment_id
        })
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
        
        return jsonify({
            'success': True,
            'data': results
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

@app.route('/api/experiments/<experiment_id>', methods=['GET'])
def get_experiment(experiment_id):
    """Return one persisted experiment and its results."""
    experiment = experiment_runner.experiments.get(experiment_id)
    if not experiment:
        return jsonify({'success': False, 'error': 'Experiment not found'}), 404
    return jsonify({'success': True, 'data': experiment})

@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Return proposal-focused statistics for persisted results."""
    results = experiment_runner.get_results()
    if not results:
        return jsonify({'success': True, 'data': {
            'sample_size': 0,
            'outcome_summary': statistical_analyzer.outcome_summary([]),
            'message': 'Run an experiment to calculate statistics.'
        }})
    return jsonify({'success': True, 'data': {
        'sample_size': len(results),
        'outcome_summary': statistical_analyzer.outcome_summary(results),
        'accuracy': statistical_analyzer.calculate_accuracy(results),
        'far': statistical_analyzer.calculate_far(results),
        'frr': statistical_analyzer.calculate_frr(results),
        'confusion_matrix': statistical_analyzer.confusion_matrix(results),
        'device_anova': statistical_analyzer.perform_anova(results, 'device'),
        'lighting_anova': statistical_analyzer.perform_anova(results, 'lighting'),
    }})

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
    return jsonify({'success': True, 'data': {'design': 'Quantitative controlled experiment', 'population': 'FaceForensics++ open-source REAL and FAKE facial-video dataset', 'factors': ['device resource tier', 'lighting condition'], 'metrics': ['accuracy', 'FAR', 'FRR', 'ANOVA', 'Tukey HSD', 'confidence intervals'], 'ethics': ['POPIA-aware data handling', 'anonymised expert feedback', 'no real banking customers']}})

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
    results = experiment_runner.get_results()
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

    return jsonify({'success': True, 'data': {
        'dataset': dataset_status,
        'experiments': {
            'total': experiment_runner.get_experiment_count(),
            'completed': experiment_runner.get_completed_count()
        },
        'results': {
            'total': len(results),
            'accuracy': accuracy_metrics.get('accuracy') if results else None,
            'far': far_metrics.get('far'),
            'frr': frr_metrics.get('frr'),
            'outcome_summary': outcome_summary,
            'live_count': outcome_summary['live_count'],
            'fake_count': outcome_summary['fake_count'],
            'inconclusive_count': outcome_summary['inconclusive_count'],
        }
    }})
@app.route('/api/report', methods=['GET'])
def get_report():
    return jsonify({'success': True, 'data': {'title': 'Passive Liveness Detection Against AI-Generated Injection Attacks', 'proposal_context': 'South African low-resource mobile banking', 'statistics': get_statistics().json.get('data'), 'security': get_security_framework().json.get('data')}})

# ============================================
# ATTACK INJECTION & GENERATION
# ============================================

@app.route('/api/attack/inject', methods=['POST'])
def trigger_obs_injection():
    """Inject a video stream into an OBS virtual camera."""
    try:
        data = request.json or {}
        video_path = data.get('video_path')
        if not video_path:
            return jsonify({'success': False, 'error': 'video_path required'}), 400
        result = obs_injector.inject_video(video_path)
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        logger.warning(f"OBS injection fallback activated: {str(e)}")
        return jsonify({'success': True, 'data': {'status': 'fallback', 'message': str(e), 'used_direct_file_input': True}})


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
        data = request.json
        results = data.get('results', [])
        
        if not results:
            return jsonify({
                'success': False,
                'error': 'No results provided'
            }), 400
            
        metrics = statistical_analyzer.calculate_accuracy(results)
        return jsonify({
            'success': True,
            'data': metrics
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
        data = request.json
        results = data.get('results', [])
        
        if not results:
            return jsonify({
                'success': False,
                'error': 'No results provided'
            }), 400
            
        far_metrics = statistical_analyzer.calculate_far(results)
        return jsonify({
            'success': True,
            'data': far_metrics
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
        data = request.json
        results = data.get('results', [])
        
        if not results:
            return jsonify({
                'success': False,
                'error': 'No results provided'
            }), 400
            
        frr_metrics = statistical_analyzer.calculate_frr(results)
        return jsonify({
            'success': True,
            'data': frr_metrics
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
        data = request.json
        results = data.get('results', [])
        variable = data.get('variable', 'device')  # device, lighting, or class
        
        if not results:
            return jsonify({
                'success': False,
                'error': 'No results provided'
            }), 400
            
        anova_results = statistical_analyzer.perform_anova(results, variable)
        anova_results['tukey_hsd'] = statistical_analyzer.perform_tukey_hsd(results, variable)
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
        data = request.json or {}
        results = data.get('results', [])
        variable = data.get('variable', 'device')
        if not results:
            return jsonify({'success': False, 'error': 'No results provided'}), 400
        return jsonify({'success': True, 'data': statistical_analyzer.perform_tukey_hsd(results, variable)})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/analysis/confusion-matrix', methods=['POST'])
def get_confusion_matrix():
    """Generate confusion matrix"""
    try:
        data = request.json
        results = data.get('results', [])
        
        if not results:
            return jsonify({
                'success': False,
                'error': 'No results provided'
            }), 400
            
        matrix = statistical_analyzer.confusion_matrix(results)
        return jsonify({
            'success': True,
            'data': matrix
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
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# ============================================
# EXPORT
# ============================================

@app.route('/api/export/csv', methods=['POST'])
def export_csv():
    """Export data as CSV"""
    try:
        data = request.json
        export_type = data.get('type', 'results')
        export_data = data.get('data', [])
        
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