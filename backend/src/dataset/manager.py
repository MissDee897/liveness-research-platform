"""
Dataset Manager - Handles dataset scanning, indexing, and metadata extraction
Academic Research Prototype - Not for Production Use
"""

import os
import cv2
import json
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)

class DatasetManager:
    """Manage FaceForensics++ data while retaining legacy folder compatibility."""

    CITATION = 'Rössler et al. (2019)'
    DESCRIPTION = 'FaceForensics++ open-source REAL and FAKE facial-video dataset (Rössler et al., 2019)'
    MANIPULATION_TYPES = ('DeepFakes', 'Face2Face', 'FaceSwap', 'NeuralTextures', 'FaceShifter')

    def __init__(self, base_path: str = 'data', dataset_name: str = 'FaceForensics++', dataset_root: Optional[str] = None):
        self.base_path = Path(base_path)
        self.dataset_name = dataset_name
        configured_root = dataset_root or os.getenv('FACEFORENSICS_ROOT')
        self.dataset_root = Path(configured_root) if configured_root else self.base_path / 'datasets' / 'faceforensics'
        self.faceforensics_root = self.dataset_root
        self.original_path = self.dataset_root / 'original'
        self.manipulated_path = self.dataset_root / 'manipulated'
        backend_index = Path(__file__).resolve().parents[2] / 'dataset_index.json'
        project_data = Path(__file__).resolve().parents[3] / 'data'
        self.index_file = backend_index if self.base_path.resolve() == project_data.resolve() and backend_index.exists() else self.base_path / 'dataset_index.json'
        self.video_cache = {}
        self.status = {
            'scanned': False,
            'total_videos': 0,
            'original_count': 0,
            'manipulated_count': 0,
            'last_scan': None
        }
        
        # Create directories if they don't exist
        os.makedirs(self.original_path, exist_ok=True)
        os.makedirs(self.manipulated_path, exist_ok=True)
        
    def scan_dataset(self, original_path: Optional[str] = None, manipulated_path: Optional[str] = None) -> Dict:
        """
        Scan and index the dataset
        
        Args:
            original_path: Path to original/real videos
            manipulated_path: Path to manipulated/fake videos
            
        Returns:
            Dictionary with scan results
        """
        if original_path is None and manipulated_path is None:
            return self.scan_faceforensics()

        self.original_path = Path(original_path or self.original_path)
        self.manipulated_path = Path(manipulated_path or self.manipulated_path)
        original_videos = self._scan_directory(self.original_path, 'REAL', dataset_split='original')
        manipulated_videos = self._scan_directory(self.manipulated_path, 'FAKE', dataset_split='manipulated')
        videos = original_videos + manipulated_videos

        return self._finish_scan(videos, original_videos, manipulated_videos, dataset_source='FaceForensics++')

    def scan_faceforensics(self, root: Optional[str] = None, compression: str = 'c23') -> Dict:
        """Scan the official nested FaceForensics++ folder layout."""
        self.faceforensics_root = Path(root) if root else self.faceforensics_root
        real_path = self.faceforensics_root / 'original_sequences' / 'youtube' / compression / 'videos'
        manipulated_root = self.faceforensics_root / 'manipulated_sequences'
        original_videos = self._scan_directory(real_path, 'REAL', dataset_split='original', compression=compression)
        manipulated_videos = []
        if manipulated_root.exists():
            for manipulation_path in sorted(manipulated_root.iterdir()):
                videos_path = manipulation_path / compression / 'videos'
                manipulated_videos.extend(self._scan_directory(
                    videos_path,
                    'FAKE',
                    dataset_split='manipulated',
                    manipulation_type=manipulation_path.name,
                    compression=compression,
                ))

        videos = original_videos + manipulated_videos
        return self._finish_scan(videos, original_videos, manipulated_videos)

    def scan_dfdc(self, root: str) -> Dict:
        """Optionally index a DFDC folder using its real/fake subdirectories."""
        dfdc_root = Path(root)
        real_path = dfdc_root / 'real'
        fake_path = dfdc_root / 'fake'
        original_videos = self._scan_directory(real_path, 'REAL', dataset_split='original', dataset_source='DFDC')
        manipulated_videos = self._scan_directory(fake_path, 'FAKE', dataset_split='manipulated', dataset_source='DFDC', manipulation_type='DFDC')
        return self._finish_scan(original_videos + manipulated_videos, original_videos, manipulated_videos, dataset_source='DFDC')

    def _finish_scan(self, videos: List[Dict], original_videos: List[Dict], manipulated_videos: List[Dict], dataset_source: str = 'FaceForensics++') -> Dict:
        
        # Save index
        self._save_index(videos, dataset_source)
        
        # Update status
        self.status.update({
            'scanned': True,
            'total_videos': len(videos),
            'original_count': len(original_videos),
            'manipulated_count': len(manipulated_videos),
            'last_scan': datetime.now().isoformat()
        })
        
        # Check for class imbalance
        imbalance_warning = None
        if len(original_videos) > 0 and len(manipulated_videos) > 0:
            ratio = len(original_videos) / len(manipulated_videos)
            if ratio < 0.5 or ratio > 2.0:
                imbalance_warning = f"Class imbalance detected: Real:{len(original_videos)}, Fake:{len(manipulated_videos)}. Ratio: {ratio:.2f}"
                logger.warning(imbalance_warning)
        
        return {
            'videos': videos,
            'summary': {
                'real_count': len(original_videos),
                'fake_count': len(manipulated_videos),
                'total_count': len(videos),
                'imbalance_warning': imbalance_warning
            },
            'status': self.status
        }
    
    # Supported video extensions
    SUPPORTED_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv'}

    def _scan_directory(self, directory: Path, class_label: str, dataset_split: str, manipulation_type: Optional[str] = None, compression: Optional[str] = None, dataset_source: str = 'FaceForensics++') -> List[Dict]:
        """Recursively scan a dataset directory and attach benchmark metadata."""
        videos = []

        if not directory.exists():
            logger.warning(f"Directory not found: {directory}")
            return videos

        for file_path in directory.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    video_info = self._extract_video_info(file_path, class_label, dataset_split, manipulation_type, compression, dataset_source)
                    if video_info:
                        videos.append(video_info)
                except Exception as e:
                    logger.error(f"Failed to process {file_path}: {str(e)}")

        return videos

    def rescan(self) -> Dict:
        """Re-scan using the last configured paths (convenience method)."""
        if (self.faceforensics_root / 'original_sequences').exists():
            return self.scan_faceforensics()
        return self.scan_dataset(str(self.original_path), str(self.manipulated_path))

    def auto_scan_if_needed(self) -> bool:
        """
        Automatically scan if:
        - No index file exists yet, AND
        - At least one video file is present in the data directories.
        Returns True if a scan was performed.
        """
        if self.index_file.exists():
            # Load existing index into status
            try:
                with open(self.index_file, 'r') as f:
                    data = json.load(f)
                videos = data.get('videos', [])
                original_count = sum(1 for v in videos if v.get('class', v.get('label')) == 'REAL')
                manip_count = sum(1 for v in videos if v.get('class', v.get('label')) == 'FAKE')
                self.status.update({
                    'scanned': True,
                    'total_videos': len(videos),
                    'original_count': original_count,
                    'manipulated_count': manip_count,
                    'last_scan': data.get('scanned_at'),
                })
            except Exception:
                pass
            return False

        # Check whether any video files are present
        has_faceforensics = (self.faceforensics_root / 'original_sequences').exists()
        has_originals = any(
            p.suffix.lower() in self.SUPPORTED_EXTENSIONS
            for p in self.original_path.rglob('*') if p.is_file()
        ) if self.original_path.exists() else False

        has_manipulated = any(
            p.suffix.lower() in self.SUPPORTED_EXTENSIONS
            for p in self.manipulated_path.rglob('*') if p.is_file()
        ) if self.manipulated_path.exists() else False

        if has_faceforensics:
            logger.info("FaceForensics++ files detected - running automatic dataset scan.")
            self.scan_faceforensics()
            return True

        if has_originals or has_manipulated:
            logger.info("Video files detected — running automatic dataset scan.")
            self.rescan()
            return True

        return False
    
    def _extract_video_info(self, file_path: Path, class_label: str, dataset_split: str = '', manipulation_type: Optional[str] = None, compression: Optional[str] = None, dataset_source: str = 'FaceForensics++') -> Dict:
        """Extract metadata from a video file"""
        try:
            cap = cv2.VideoCapture(str(file_path))
            
            if not cap.isOpened():
                logger.warning(f"Cannot open video: {file_path}")
                return None
                
            # Get video properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if fps <= 0:
                fps = 0
                
            duration = frame_count / fps if fps > 0 else 0
            
            # Get file info
            file_size = file_path.stat().st_size
            file_size_mb = file_size / (1024 * 1024)
            
            # Generate video ID
            video_id = hashlib.md5(str(file_path).encode()).hexdigest()[:12]
            
            cap.release()
            
            return {
                'video_id': video_id,
                'filename': file_path.name,
                'path': str(file_path),
                'class': class_label,
                'width': width,
                'height': height,
                'fps': fps,
                'frame_count': frame_count,
                'duration': duration,
                'file_size': file_size,
                'file_size_mb': round(file_size_mb, 2),
                'resolution': f"{width}x{height}",
                'extension': file_path.suffix,
                'source': dataset_source,
                'citation': self.CITATION if dataset_source == 'FaceForensics++' else None,
                'dataset_split': dataset_split,
                'manipulation_type': manipulation_type,
                'compression': compression
            }
            
        except Exception as e:
            logger.error(f"Error extracting info from {file_path}: {str(e)}")
            return None
    
    def _save_index(self, videos: List[Dict], dataset_source: str = 'FaceForensics++'):
        """Save the video index to file."""
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_file, 'w') as f:
            json.dump({
                'scanned_at': datetime.now().isoformat(),
                'source': dataset_source,
                'citation': self.CITATION if dataset_source == 'FaceForensics++' else None,
                'dataset_source': dataset_source,
                'dataset_name': self.dataset_name,
                'dataset_path': str(self.dataset_root),
                'description': self.DESCRIPTION if dataset_source == 'FaceForensics++' else dataset_source,
                'total_videos': len(videos),
                'videos': videos
            }, f, indent=2)
    
    def get_status(self) -> Dict:
        """Get current dataset status"""
        return self.status

    def get_dataset_info(self) -> Dict:
        """Return dataset identity, counts, manipulation types, and citation."""
        videos = self.get_videos()
        labels = [video.get('class', video.get('label')) for video in videos]
        return {
            'name': self.dataset_name,
            'source': 'FaceForensics++',
            'description': self.DESCRIPTION,
            'citation': self.CITATION,
            'video_counts': {
                'total': len(videos),
                'real': labels.count('REAL'),
                'fake': labels.count('FAKE'),
            },
            'manipulation_types': sorted({video.get('manipulation_type') for video in videos if video.get('manipulation_type')}),
            'compression': sorted({video.get('compression') for video in videos if video.get('compression')}),
            'dataset_path': str(self.dataset_root),
        }
    
    def get_videos(self, class_filter: Optional[str] = None) -> List[Dict]:
        """Get videos with optional class filtering"""
        if not self.index_file.exists():
            return []
            
        with open(self.index_file, 'r') as f:
            data = json.load(f)
            videos = [self._normalize_video(video) for video in data.get('videos', [])]
            
        if class_filter:
            videos = [v for v in videos if v.get('class', v.get('label')) == class_filter]
            
        return videos

    @staticmethod
    def _normalize_video(video: Dict) -> Dict:
        """Return a dataset record with canonical class, label, and video_id fields."""
        normalized = dict(video)
        video_class = normalized.get('class') or normalized.get('label')
        if video_class:
            normalized['class'] = video_class
            normalized['label'] = video_class
        if not normalized.get('video_id'):
            source = normalized.get('path') or normalized.get('filename', '')
            normalized['video_id'] = hashlib.md5(str(source).encode('utf-8')).hexdigest()[:12]
        if normalized.get('path'):
            video_path = Path(normalized['path'])
            if not video_path.is_absolute():
                project_root = Path(__file__).resolve().parents[3]
                normalized['path'] = str((project_root / video_path).resolve())
        return normalized
    
    def get_video_metadata(self, video_id: str) -> Optional[Dict]:
        """Get metadata for a specific video"""
        videos = self.get_videos()
        for video in videos:
            if video['video_id'] == video_id:
                return video
        return None
    
    def inspect_video(self, video_id: str) -> Dict:
        """
        Perform detailed inspection of a video
        
        Returns detailed metrics including:
        - Frame-by-frame analysis
        - Resolution distribution
        - FPS consistency
        - Codec information
        """
        video_meta = self.get_video_metadata(video_id)
        if not video_meta:
            raise ValueError(f"Video {video_id} not found")
            
        video_path = Path(video_meta['path'])
        
        inspection = {
            'video_id': video_id,
            'filename': video_meta['filename'],
            'class': video_meta['class'],
            'timestamp': datetime.now().isoformat()
        }
        
        try:
            cap = cv2.VideoCapture(str(video_path))
            
            if not cap.isOpened():
                inspection['error'] = 'Cannot open video'
                return inspection
                
            # Detailed analysis
            frames = []
            frame_count = 0
            fps_values = []
            resolutions = set()
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_count += 1
                height, width = frame.shape[:2]
                resolutions.add(f"{width}x{height}")
                
                if frame_count % 30 == 0:  # Sample every 30 frames
                    fps_values.append(cap.get(cv2.CAP_PROP_FPS))
                    
            cap.release()
            
            inspection.update({
                'frame_count': frame_count,
                'fps_consistency': {
                    'mean': sum(fps_values) / len(fps_values) if fps_values else 0,
                    'min': min(fps_values) if fps_values else 0,
                    'max': max(fps_values) if fps_values else 0
                },
                'resolutions_found': list(resolutions),
                'resolution_stable': len(resolutions) == 1
            })
            
        except Exception as e:
            inspection['error'] = str(e)
            
        return inspection