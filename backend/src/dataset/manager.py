"""
Dataset Manager - Handles dataset scanning, indexing, and metadata extraction
Academic Research Prototype - Not for Production Use
"""

import os
import cv2
import json
import hashlib
import shutil
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


class IndexOverwriteError(ValueError):
    """Raised when a scan would replace a populated index unsafely."""

    def __init__(
        self,
        current_count: int,
        new_count: int,
        threshold: float,
        scanned_root: str,
        reason: str,
    ):
        self.current_count = current_count
        self.new_count = new_count
        self.threshold = threshold
        self.scanned_root = scanned_root
        self.reason = reason
        super().__init__(
            f'{reason} Current index count: {current_count}; new count: {new_count}; '
            f'minimum threshold: {threshold:g}; scanned root: {scanned_root}.'
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            'current_count': self.current_count,
            'new_count': self.new_count,
            'threshold': self.threshold,
            'scanned_root': self.scanned_root,
        }


class DatasetManager:
    """Manage FaceForensics++ data while retaining legacy folder compatibility."""

    CITATION = 'Rössler et al. (2019)'
    DESCRIPTION = 'FaceForensics++ open-source REAL and FAKE facial-video dataset (Rössler et al., 2019)'
    MANIPULATION_TYPES = (
        'DeepFakeDetection',
        'Deepfakes',
        'Face2Face',
        'FaceShifter',
        'FaceSwap',
        'NeuralTextures',
    )
    DEFAULT_RESCAN_MIN_RETAIN_FRACTION = 0.5

    def __init__(self, base_path: str = 'data', dataset_name: str = 'FaceForensics++', dataset_root: Optional[str] = None):
        self.base_path = Path(base_path).expanduser().resolve()
        self.dataset_name = dataset_name
        backend_index = Path(__file__).resolve().parents[2] / 'dataset_index.json'
        project_data = Path(__file__).resolve().parents[3] / 'data'
        self.index_file = (
            backend_index
            if self.base_path == project_data.resolve() and backend_index.exists()
            else self.base_path / 'dataset_index.json'
        )
        configured_root = dataset_root or os.getenv('FACEFORENSICS_ROOT')
        self._index_dataset_root = self._read_index_dataset_root()
        if configured_root:
            self.dataset_root = Path(configured_root).expanduser().resolve()
        elif self._index_dataset_root:
            self.dataset_root = self._index_dataset_root
        else:
            self.dataset_root = (self.base_path / 'datasets' / 'faceforensics').resolve()
        self.faceforensics_root = self.dataset_root
        self.original_path = self.dataset_root / 'original'
        self.manipulated_path = self.dataset_root / 'manipulated'
        fraction_value = os.getenv(
            'RESCAN_MIN_RETAIN_FRACTION',
            str(self.DEFAULT_RESCAN_MIN_RETAIN_FRACTION),
        )
        try:
            self.rescan_min_retain_fraction = float(fraction_value)
        except (TypeError, ValueError) as exc:
            raise ValueError('RESCAN_MIN_RETAIN_FRACTION must be a number from 0 to 1') from exc
        if not 0 <= self.rescan_min_retain_fraction <= 1:
            raise ValueError('RESCAN_MIN_RETAIN_FRACTION must be a number from 0 to 1')
        self.video_cache = {}
        self.status = {
            'scanned': False,
            'total_videos': 0,
            'original_count': 0,
            'manipulated_count': 0,
            'last_scan': None
        }
        
    def _read_index_dataset_root(self) -> Optional[Path]:
        if not self.index_file.is_file():
            return None
        try:
            with self.index_file.open('r', encoding='utf-8') as handle:
                root = json.load(handle).get('dataset_path')
            return Path(root).expanduser().resolve() if root else None
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning('Could not read dataset root from index %s: %s', self.index_file, exc)
            return None

    def scan_dataset(
        self,
        original_path: Optional[str] = None,
        manipulated_path: Optional[str] = None,
        force: bool = False,
    ) -> Dict:
        """
        Scan and index the dataset
        
        Args:
            original_path: Path to original/real videos
            manipulated_path: Path to manipulated/fake videos
            
        Returns:
            Dictionary with scan results
        """
        if original_path is None and manipulated_path is None:
            return self.scan_faceforensics(force=force)

        self.original_path = Path(original_path or self.original_path)
        self.manipulated_path = Path(manipulated_path or self.manipulated_path)
        original_videos = self._scan_directory(self.original_path, 'REAL', dataset_split='original')
        manipulated_videos = self._scan_directory(self.manipulated_path, 'FAKE', dataset_split='manipulated')
        videos = original_videos + manipulated_videos

        scanned_root = (
            f'original={self.original_path.resolve()}; '
            f'manipulated={self.manipulated_path.resolve()}'
        )
        return self._finish_scan(
            videos,
            original_videos,
            manipulated_videos,
            dataset_source='FaceForensics++',
            force=force,
            scanned_root=scanned_root,
        )

    def scan_faceforensics(
        self,
        root: Optional[str] = None,
        compression: str = 'c23',
        force: bool = False,
        dry_run: bool = False,
    ) -> Dict:
        """Scan the official nested FaceForensics++ folder layout."""
        self.faceforensics_root = (
            Path(root).expanduser().resolve() if root else self.faceforensics_root
        )
        self.dataset_root = self.faceforensics_root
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
        return self._finish_scan(
            videos,
            original_videos,
            manipulated_videos,
            force=force,
            dry_run=dry_run,
            scanned_root=str(self.faceforensics_root),
        )

    def scan_dfdc(self, root: str) -> Dict:
        """Optionally index a DFDC folder using its real/fake subdirectories."""
        dfdc_root = Path(root)
        real_path = dfdc_root / 'real'
        fake_path = dfdc_root / 'fake'
        original_videos = self._scan_directory(real_path, 'REAL', dataset_split='original', dataset_source='DFDC')
        manipulated_videos = self._scan_directory(fake_path, 'FAKE', dataset_split='manipulated', dataset_source='DFDC', manipulation_type='DFDC')
        return self._finish_scan(
            original_videos + manipulated_videos,
            original_videos,
            manipulated_videos,
            dataset_source='DFDC',
            scanned_root=str(dfdc_root.resolve()),
        )

    def _finish_scan(
        self,
        videos: List[Dict],
        original_videos: List[Dict],
        manipulated_videos: List[Dict],
        dataset_source: str = 'FaceForensics++',
        force: bool = False,
        dry_run: bool = False,
        scanned_root: Optional[str] = None,
    ) -> Dict:
        scanned_root = scanned_root or str(self.dataset_root)
        new_count = len(videos)
        current_count = self._current_index_count()
        threshold = current_count * self.rescan_min_retain_fraction
        write_refusal = None
        if current_count > 0 and new_count == 0:
            write_refusal = IndexOverwriteError(
                current_count,
                new_count,
                threshold,
                scanned_root,
                'Refusing to replace a non-empty dataset index with an empty result.',
            )
        elif current_count > 0 and new_count < threshold and not force:
            write_refusal = IndexOverwriteError(
                current_count,
                new_count,
                threshold,
                scanned_root,
                'Refusing to replace a non-empty dataset index with a much smaller result.',
            )

        backup_path = None
        if not dry_run:
            if write_refusal:
                raise write_refusal
            if force and current_count > 0 and new_count < threshold:
                logger.warning(
                    'Forced dataset-index overwrite: current_count=%s new_count=%s '
                    'threshold=%s scanned_root=%s',
                    current_count,
                    new_count,
                    threshold,
                    scanned_root,
                )
            backup_path = self._save_index(
                videos,
                dataset_source,
                force=force,
                scanned_root=scanned_root,
            )

            self.status.update({
                'scanned': True,
                'total_videos': new_count,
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
        
        result = {
            'videos': videos,
            'summary': {
                'real_count': len(original_videos),
                'fake_count': len(manipulated_videos),
                'total_count': len(videos),
                'imbalance_warning': imbalance_warning
            },
            'status': self.status
        }
        if dry_run:
            result.update({
                'dry_run': True,
                'write_allowed': write_refusal is None,
                'write_refusal': str(write_refusal) if write_refusal else None,
                'current_count': current_count,
                'new_count': new_count,
                'threshold': threshold,
                'scanned_root': scanned_root,
            })
        else:
            result.update({
                'dry_run': False,
                'backup_path': str(backup_path) if backup_path else None,
                'current_count': current_count,
                'new_count': new_count,
                'threshold': threshold,
                'scanned_root': scanned_root,
            })
        return result
    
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

    def rescan(self, dry_run: bool = False, force: bool = False) -> Dict:
        """Re-scan using the last configured paths (convenience method)."""
        if (self.faceforensics_root / 'original_sequences').exists():
            return self.scan_faceforensics(force=force, dry_run=dry_run)
        original_videos = self._scan_directory(
            self.original_path,
            'REAL',
            dataset_split='original',
        )
        manipulated_videos = self._scan_directory(
            self.manipulated_path,
            'FAKE',
            dataset_split='manipulated',
        )
        return self._finish_scan(
            original_videos + manipulated_videos,
            original_videos,
            manipulated_videos,
            force=force,
            dry_run=dry_run,
            scanned_root=str(self.faceforensics_root),
        )

    def verify_files(self) -> Dict[str, Any]:
        """Check indexed paths without opening media or changing the index."""
        videos = self.get_videos()
        missing = [
            {
                'video_id': video['video_id'],
                'path': video.get('path'),
            }
            for video in videos
            if not video.get('path') or not Path(video['path']).is_file()
        ]
        return {
            'dataset_root': str(self.dataset_root),
            'index_path': str(self.index_file),
            'indexed_count': len(videos),
            'existing_file_count': len(videos) - len(missing),
            'missing_file_count': len(missing),
            'missing_files': missing,
            'verified': not missing,
        }

    def _current_index_count(self) -> int:
        if not self.index_file.is_file():
            return 0
        try:
            with self.index_file.open('r', encoding='utf-8') as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f'Cannot safely overwrite unreadable dataset index {self.index_file}: {exc}'
            ) from exc
        videos = data.get('videos')
        if not isinstance(videos, list):
            raise ValueError(
                f'Cannot safely overwrite dataset index without a videos list: {self.index_file}'
            )
        return len(videos)

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()

    def _backup_existing_index(self) -> Optional[Path]:
        if not self.index_file.is_file():
            return None
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        backup_path = self.index_file.with_name(
            f'{self.index_file.stem}_backup_{timestamp}{self.index_file.suffix}'
        )
        shutil.copy2(self.index_file, backup_path)
        if self._file_sha256(self.index_file) != self._file_sha256(backup_path):
            raise IOError(f'Dataset index backup failed SHA-256 verification: {backup_path}')
        return backup_path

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
    
    def _save_index(
        self,
        videos: List[Dict],
        dataset_source: str = 'FaceForensics++',
        force: bool = False,
        scanned_root: Optional[str] = None,
    ) -> Optional[Path]:
        """Save the video index to file."""
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        current_count = self._current_index_count()
        threshold = current_count * self.rescan_min_retain_fraction
        new_count = len(videos)
        scanned_root = scanned_root or str(self.dataset_root)
        if current_count > 0 and new_count == 0:
            raise IndexOverwriteError(
                current_count,
                new_count,
                threshold,
                scanned_root,
                'Refusing to replace a non-empty dataset index with an empty result.',
            )
        if current_count > 0 and new_count < threshold and not force:
            raise IndexOverwriteError(
                current_count,
                new_count,
                threshold,
                scanned_root,
                'Refusing to replace a non-empty dataset index with a much smaller result.',
            )

        backup_path = self._backup_existing_index()
        payload = {
            'scanned_at': datetime.now().isoformat(),
            'source': dataset_source,
            'citation': self.CITATION if dataset_source == 'FaceForensics++' else None,
            'dataset_source': dataset_source,
            'dataset_name': self.dataset_name,
            'dataset_path': str(self.dataset_root),
            'description': self.DESCRIPTION if dataset_source == 'FaceForensics++' else dataset_source,
            'total_videos': new_count,
            'videos': videos
        }

        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f'{self.index_file.name}.',
            suffix='.tmp',
            dir=str(self.index_file.parent),
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(file_descriptor, 'w', encoding='utf-8') as handle:
                json.dump(payload, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(str(temporary_path), str(self.index_file))
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        self._index_dataset_root = self.dataset_root.resolve()
        return backup_path
    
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

    def _normalize_video(self, video: Dict) -> Dict:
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
            video_path = Path(normalized['path']).expanduser()
            if video_path.is_absolute() and self._index_dataset_root:
                try:
                    relative_path = video_path.resolve().relative_to(self._index_dataset_root)
                except ValueError:
                    pass
                else:
                    video_path = self.dataset_root / relative_path
            elif not video_path.is_absolute():
                project_root = Path(__file__).resolve().parents[3]
                video_path = project_root / video_path
            normalized['path'] = str(video_path.resolve())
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