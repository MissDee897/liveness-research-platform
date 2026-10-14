"""
Device Simulator - Simulates different mobile device resource conditions
Academic Research Prototype - Not for Production Use
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging
import json
from datetime import datetime

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'
DEVICE_DIR = PROCESSED_DIR / 'device_simulations'

class DeviceSimulator:
    """
    Simulates mobile device resource conditions for video processing.

    Device profiles:
    - high: flagship smartphone profile
    - mid: mid-range smartphone profile
    - low: low-resource smartphone profile
    """
    
    def __init__(self):
        self.profiles = {
            'high': {
                'name': 'High Resource',
                'description': 'High-end smartphone (e.g., flagship device)',
                'params': {
                    'resolution_scale': 1.0,
                    'fps': 30,
                    'compression_quality': 95,
                    'noise_level': 0.01,
                    'brightness': 1.0,
                    'contrast': 1.0,
                    'saturation': 1.0
                }
            },
            'mid': {
                'name': 'Mid Resource',
                'description': 'Mid-range smartphone',
                'params': {
                    'resolution_scale': 0.7,
                    'fps': 24,
                    'compression_quality': 75,
                    'noise_level': 0.05,
                    'brightness': 0.95,
                    'contrast': 0.95,
                    'saturation': 0.95
                }
            },
            'low': {
                'name': 'Low Resource',
                'description': 'Low-end/entry-level smartphone',
                'params': {
                    'resolution_scale': 0.4,
                    'fps': 15,
                    'compression_quality': 50,
                    'noise_level': 0.10,
                    'brightness': 0.85,
                    'contrast': 0.85,
                    'saturation': 0.85
                }
            }
        }
        
        self.processed_videos = {}
        self.processing_history = []
        
    def get_profiles(self) -> Dict:
        """Get available device profiles"""
        return {
            profile_id: {
                'id': profile_id,
                **profile
            }
            for profile_id, profile in self.profiles.items()
        }
    
    def simulate(self, video_path: str, profile: str = 'mid', 
                 custom_params: Optional[Dict] = None) -> Dict:
        """
        Apply device simulation to a video
        
        Args:
            video_path: Path to the video file
            profile: 'high', 'mid', or 'low'
            custom_params: Custom parameter overrides
            
        Returns:
            Dictionary with simulation results
        """
        if profile not in self.profiles:
            raise ValueError(f"Unknown device profile: {profile}")
            
        # Get base parameters
        params = self.profiles[profile]['params'].copy()
        
        # Apply custom overrides
        if custom_params:
            params.update(custom_params)
            
        # Process the video
        result = self._process_video(video_path, params)
        
        # Record processing
        self.processing_history.append({
            'timestamp': datetime.now().isoformat(),
            'video_path': video_path,
            'profile': profile,
            'params': params,
            'result': result
        })
        
        return result
    
    def _process_video(self, video_path: str, params: Dict) -> Dict:
        """
        Process a video with the given parameters
        
        This is a computational simulation and does not perfectly reproduce
        all physical camera and environmental effects.
        """
        video_path = Path(video_path)
        
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
            
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
            
        # Get original properties
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        original_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Apply resolution scaling
        scale = params['resolution_scale']
        new_width = int(original_width * scale)
        new_height = int(original_height * scale)
        
        # Use target FPS
        target_fps = params['fps']
        
        # Create output path
        DEVICE_DIR.mkdir(parents=True, exist_ok=True)
        
        output_filename = f"{video_path.stem}_device_{params.get('profile', 'default')}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.mp4"
        output_path = DEVICE_DIR / output_filename
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(
            str(output_path),
            cv2.CAP_MSMF,
            fourcc,
            target_fps,
            (new_width, new_height),
        )
        if not out.isOpened():
            cap.release()
            raise ValueError(f'Cannot create processed video: {output_path}')
        
        frame_count = 0
        frames_processed = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Process every nth frame for FPS simulation
            if target_fps < original_fps:
                frame_interval = int(original_fps / target_fps)
                if frame_count % frame_interval != 0:
                    frame_count += 1
                    continue
            
            # Resize frame
            if scale != 1.0:
                frame = cv2.resize(frame, (new_width, new_height))
                
            # Add Gaussian noise (sensor noise simulation)
            noise_level = params.get('noise_level', 0.0)
            if noise_level > 0:
                noise = np.random.normal(0, noise_level * 50, frame.shape).astype(np.float32)
                frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                
            # Adjust brightness, contrast, saturation
            brightness = params.get('brightness', 1.0)
            contrast = params.get('contrast', 1.0)
            saturation = params.get('saturation', 1.0)
            
            if brightness != 1.0 or contrast != 1.0:
                frame = cv2.convertScaleAbs(frame, alpha=contrast, beta=(brightness - 1.0) * 50)
                
            # Apply compression simulation
            quality = params.get('compression_quality', 75)
            
            out.write(frame)
            frames_processed += 1
            frame_count += 1
            
        cap.release()
        out.release()
        
        # Get processed video info
        processed_info = self._get_video_info(str(output_path))
        
        return {
            'original_path': str(video_path),
            'processed_path': str(output_path),
            'processed_filename': output_filename,
            'parameters': params,
            'profile': params.get('profile', 'unknown'),
            'summary': {
                'original_width': original_width,
                'original_height': original_height,
                'new_width': new_width,
                'new_height': new_height,
                'scale_factor': scale,
                'original_fps': original_fps,
                'target_fps': target_fps,
                'frames_original': original_frame_count,
                'frames_processed': frames_processed,
                'frame_ratio': frames_processed / original_frame_count if original_frame_count > 0 else 0
            },
            **processed_info,
            'timestamp': datetime.now().isoformat()
        }
    
    def _get_video_info(self, video_path: str) -> Dict:
        """Extract video information"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return {'error': 'Cannot open processed video'}
                
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            cap.release()
            
            return {
                'width': width,
                'height': height,
                'fps': fps,
                'frame_count': frame_count,
                'resolution': f"{width}x{height}",
                'duration': frame_count / fps if fps > 0 else 0
            }
        except Exception as e:
            return {'error': str(e)}
    
    def get_processing_history(self) -> List[Dict]:
        """Get processing history"""
        return self.processing_history