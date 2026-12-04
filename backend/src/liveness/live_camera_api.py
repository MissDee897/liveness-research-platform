"""Local-only HTTP routes for isolated live-camera research tests."""

from ipaddress import ip_address
import logging
from urllib.parse import urlsplit

from flask import Blueprint, jsonify, request

logger = logging.getLogger(__name__)


def _is_loopback_request() -> bool:
    if any(request.headers.get(name) for name in ('Forwarded', 'X-Forwarded-For', 'X-Real-IP')):
        return False
    remote_addr = request.remote_addr
    if not remote_addr:
        return False
    try:
        address = ip_address(remote_addr)
    except ValueError:
        return False
    if address.is_loopback:
        return True
    mapped_address = getattr(address, 'ipv4_mapped', None)
    return bool(mapped_address and mapped_address.is_loopback)


def _has_local_origin() -> bool:
    origin = request.headers.get('Origin')
    if not origin:
        return True
    parsed_origin = urlsplit(origin)
    if parsed_origin.scheme not in ('http', 'https') or not parsed_origin.hostname:
        return False
    try:
        origin_address = ip_address(parsed_origin.hostname)
    except ValueError:
        return parsed_origin.hostname.lower().rstrip('.') == 'localhost'
    if origin_address.is_loopback:
        return True
    mapped_address = getattr(origin_address, 'ipv4_mapped', None)
    return bool(mapped_address and mapped_address.is_loopback)


def create_live_camera_test_blueprint(service):
    blueprint = Blueprint('live_camera_tests', __name__)

    @blueprint.before_request
    def require_loopback_client():
        if not _is_loopback_request() or not _has_local_origin():
            return jsonify({
                'success': False,
                'error': 'Live-camera test endpoints require a loopback client and a local origin.',
            }), 403
        return None

    @blueprint.route('/api/live-camera-devices', methods=['GET'])
    def list_live_camera_devices():
        try:
            devices = service.list_devices()
        except Exception:
            logger.exception('Could not enumerate DirectShow cameras')
            return jsonify({
                'success': False,
                'error': 'Could not enumerate DirectShow cameras.',
            }), 500
        return jsonify({'success': True, 'data': devices})

    @blueprint.route('/api/live-camera-tests', methods=['POST'])
    def start_live_camera_test():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'success': False, 'error': 'A JSON object is required.'}), 400

        try:
            test = service.start_test(
                device_index=data.get('device_index'),
                duration_seconds=data.get('duration_seconds', 20),
                max_frames=data.get('max_frames', 600),
                device_name=data.get('device_name'),
                capture_mode=data.get('capture_mode', 'live_camera_test'),
                dataset_video_id=data.get('dataset_video_id'),
                attack_type=data.get('attack_type'),
                detector_config_name=data.get('detector_config_name', 'CHROM-default'),
            )
        except ValueError as exc:
            return jsonify({'success': False, 'error': str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({'success': False, 'error': str(exc)}), 409
        except Exception:
            logger.exception('Could not start live-camera test')
            return jsonify({
                'success': False,
                'error': 'Could not start live-camera test.',
            }), 500

        return jsonify({'success': True, 'data': test}), 202

    @blueprint.route('/api/live-camera-tests/<test_id>', methods=['GET'])
    def get_live_camera_test(test_id):
        try:
            test = service.get_test(test_id)
        except Exception:
            logger.exception('Could not retrieve live-camera test %s', test_id)
            return jsonify({
                'success': False,
                'error': 'Could not retrieve live-camera test.',
            }), 500
        if not test:
            return jsonify({'success': False, 'error': 'Live-camera test not found.'}), 404
        return jsonify({'success': True, 'data': test})

    @blueprint.route('/api/live-camera-tests/<test_id>/stop', methods=['POST'])
    def stop_live_camera_test(test_id):
        try:
            test = service.stop_test(test_id)
        except Exception:
            logger.exception('Could not stop live-camera test %s', test_id)
            return jsonify({
                'success': False,
                'error': 'Could not stop live-camera test.',
            }), 500
        if not test:
            return jsonify({'success': False, 'error': 'Live-camera test not found.'}), 404
        status_code = 202 if test.get('stop_requested') else 200
        return jsonify({'success': True, 'data': test}), status_code

    return blueprint
