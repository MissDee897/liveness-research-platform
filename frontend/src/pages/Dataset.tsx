/**
 * @deprecated This legacy page is not routed. Use DatasetLab.tsx instead.
 * Dataset management is backed by backend/dataset_index.json.
 */

import React, { useState, useEffect } from 'react';
import {
  Box,
  Typography,
  Card,
  CardContent,
  Grid,
  Button,
  TextField,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Paper,
  Chip,
  Alert,
  CircularProgress,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  IconButton,
  LinearProgress,
  Pagination,
  Tabs,
  Tab,
  TableSortLabel,
} from '@mui/material';
import {
  FolderOpen,
  Refresh,
  Search,
  Visibility,
  Download,
  Warning,
} from '@mui/icons-material';

import { api } from '../services/api';

interface VideoRecord {
  video_id: string;
  filename: string;
  class: 'REAL' | 'FAKE';
  duration: number;
  resolution: string;
  fps: number;
  frame_count: number;
  file_size_mb: number;
  path: string;
}

interface DatasetStats {
  real_count: number;
  fake_count: number;
  total_count: number;
  imbalance_warning: string | null;
  scanned: boolean;
}

const DatasetPage: React.FC = () => {
  const [videos, setVideos] = useState<VideoRecord[]>([]);
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [searchTerm, setSearchTerm] = useState('');
  const [classFilter, setClassFilter] = useState<string>('ALL');
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [selectedVideo, setSelectedVideo] = useState<VideoRecord | null>(null);
  const [videoDetailOpen, setVideoDetailOpen] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [videoDetails, setVideoDetails] = useState<any>(null);

  const perPage = 20;

  useEffect(() => {
    fetchDatasetStatus();
    fetchVideos();
  }, []);

  useEffect(() => {
    fetchVideos();
  }, [classFilter, page, searchTerm]);

  const fetchDatasetStatus = async () => {
    try {
      const response = await api.get('/dataset/status');
      setStats({
        real_count: response.data.data.original_count || 0,
        fake_count: response.data.data.manipulated_count || 0,
        total_count: response.data.data.total_videos || 0,
        imbalance_warning: response.data.data.imbalance_warning || null,
        scanned: response.data.data.scanned || false,
      });
    } catch (err) {
      console.error('Failed to fetch dataset status:', err);
    }
  };

  const fetchVideos = async () => {
    try {
      setLoading(true);
      const filter = classFilter !== 'ALL' ? classFilter : undefined;
      const response = await api.get('/dataset/videos', {
        params: { class: filter, page, per_page: perPage },
      });
      
      setVideos(response.data.data.videos || []);
      setTotalPages(response.data.data.total_pages || 1);
    } catch (err: any) {
      setError(err.message || 'Failed to load videos');
    } finally {
      setLoading(false);
    }
  };

  const handleScanDataset = async () => {
    try {
      setScanning(true);
      setError(null);
      
      const result = await api.post('/dataset/rescan');
      
      await fetchDatasetStatus();
      await fetchVideos();
    } catch (err: any) {
      setError(err.message || 'Failed to scan dataset');
    } finally {
      setScanning(false);
    }
  };

  const handleViewVideo = async (video: VideoRecord) => {
    setSelectedVideo(video);
    setVideoDetailOpen(true);
    
    try {
      const response = await api.post('/dataset/inspect', {
        video_id: video.video_id,
      });
      setVideoDetails(response.data.data);
    } catch (err) {
      console.error('Failed to fetch video details:', err);
    }
  };

  const handleExportCSV = async () => {
    try {
      setExporting(true);
      const response = await api.post('/export/csv', {
        type: 'dataset_inventory',
        data: videos,
      });
      // Download the CSV file
      const blob = new Blob([response.data], { type: 'text/csv' });
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'dataset_inventory.csv';
      a.click();
    } catch (err) {
      console.error('Failed to export CSV:', err);
    } finally {
      setExporting(false);
    }
  };

  const filteredVideos = videos.filter(v => 
    v.filename.toLowerCase().includes(searchTerm.toLowerCase())
  );

  const getClassChip = (cls: string) => {
    return (
      <Chip
        label={cls}
        color={cls === 'REAL' ? 'success' : 'error'}
        size="small"
      />
    );
  };

  if (loading && !videos.length) {
    return (
      <Box display="flex" justifyContent="center" alignItems="center" minHeight="400px">
        <CircularProgress />
      </Box>
    );
  }

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Dataset Manager
      </Typography>

      {!stats?.scanned && (
        <Alert severity="warning" sx={{ mb: 3 }}>
          Dataset not scanned. Please scan your dataset directory to begin.
          <Button
            variant="contained"
            size="small"
            onClick={handleScanDataset}
            disabled={scanning}
            sx={{ ml: 2 }}
          >
            {scanning ? <CircularProgress size={20} /> : 'Scan Dataset'}
          </Button>
        </Alert>
      )}

      {stats?.imbalance_warning && (
        <Alert severity="warning" sx={{ mb: 2 }}>
          <Warning sx={{ mr: 1 }} />
          {stats.imbalance_warning}
        </Alert>
      )}

      {/* Stats Cards */}
      <Grid container spacing={3} sx={{ mb: 3 }}>
        <Grid item xs={12} sm={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" color="success.main">
                {stats?.real_count || 0}
              </Typography>
              <Typography variant="caption">REAL Videos</Typography>
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={12} sm={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" color="error.main">
                {stats?.fake_count || 0}
              </Typography>
              <Typography variant="caption">FAKE Videos</Typography>
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={12} sm={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" color="primary">
                {stats?.total_count || 0}
              </Typography>
              <Typography variant="caption">Total Videos</Typography>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Controls */}
      <Box sx={{ mb: 3, display: 'flex', gap: 2, flexWrap: 'wrap' }}>
        <TextField
          placeholder="Search videos..."
          size="small"
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.target.value)}
          InputProps={{ startAdornment: <Search sx={{ mr: 1, color: 'text.secondary' }} /> }}
          sx={{ minWidth: 200 }}
        />
        
        <Box sx={{ display: 'flex', gap: 1 }}>
          <Button
            variant={classFilter === 'ALL' ? 'contained' : 'outlined'}
            size="small"
            onClick={() => setClassFilter('ALL')}
          >
            All
          </Button>
          <Button
            variant={classFilter === 'REAL' ? 'contained' : 'outlined'}
            size="small"
            color="success"
            onClick={() => setClassFilter('REAL')}
          >
            REAL
          </Button>
          <Button
            variant={classFilter === 'FAKE' ? 'contained' : 'outlined'}
            size="small"
            color="error"
            onClick={() => setClassFilter('FAKE')}
          >
            FAKE
          </Button>
        </Box>

        <Box sx={{ ml: 'auto', display: 'flex', gap: 1 }}>
          <Button
            variant="outlined"
            size="small"
            startIcon={<Refresh />}
            onClick={fetchVideos}
          >
            Refresh
          </Button>
          <Button
            variant="outlined"
            size="small"
            startIcon={<Download />}
            onClick={handleExportCSV}
            disabled={exporting}
          >
            Export CSV
          </Button>
        </Box>
      </Box>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}

      {/* Video Table */}
      <TableContainer component={Paper}>
        <Table>
          <TableHead>
            <TableRow>
              <TableCell>Video ID</TableCell>
              <TableCell>Filename</TableCell>
              <TableCell>Class</TableCell>
              <TableCell align="right">Duration (s)</TableCell>
              <TableCell>Resolution</TableCell>
              <TableCell align="right">FPS</TableCell>
              <TableCell align="right">Frames</TableCell>
              <TableCell align="right">Size (MB)</TableCell>
              <TableCell align="center">Actions</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {filteredVideos.length === 0 ? (
              <TableRow>
                <TableCell colSpan={9} align="center" sx={{ py: 4 }}>
                  {loading ? 'Loading...' : 'No videos found'}
                </TableCell>
              </TableRow>
            ) : (
              filteredVideos.map((video) => (
                <TableRow key={video.video_id}>
                  <TableCell>{video.video_id}</TableCell>
                  <TableCell>{video.filename}</TableCell>
                  <TableCell>{getClassChip(video.class)}</TableCell>
                  <TableCell align="right">{video.duration?.toFixed(1) || 'N/A'}</TableCell>
                  <TableCell>{video.resolution || 'N/A'}</TableCell>
                  <TableCell align="right">{video.fps?.toFixed(1) || 'N/A'}</TableCell>
                  <TableCell align="right">{video.frame_count || 'N/A'}</TableCell>
                  <TableCell align="right">{video.file_size_mb?.toFixed(1) || 'N/A'}</TableCell>
                  <TableCell align="center">
                    <IconButton
                      size="small"
                      onClick={() => handleViewVideo(video)}
                    >
                      <Visibility fontSize="small" />
                    </IconButton>
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </TableContainer>

      {/* Pagination */}
      {totalPages > 1 && (
        <Box sx={{ mt: 2, display: 'flex', justifyContent: 'center' }}>
          <Pagination
            count={totalPages}
            page={page}
            onChange={(_, value) => setPage(value)}
            color="primary"
          />
        </Box>
      )}

      {/* Video Detail Dialog */}
      <Dialog
        open={videoDetailOpen}
        onClose={() => setVideoDetailOpen(false)}
        maxWidth="md"
        fullWidth
      >
        <DialogTitle>
          Video Details
          <IconButton
            sx={{ position: 'absolute', right: 8, top: 8 }}
            onClick={() => setVideoDetailOpen(false)}
          >
            ×
          </IconButton>
        </DialogTitle>
        <DialogContent dividers>
          {selectedVideo && (
            <Box>
              <Typography variant="subtitle2">Filename</Typography>
              <Typography variant="body2" gutterBottom>{selectedVideo.filename}</Typography>
              
              <Typography variant="subtitle2">Video ID</Typography>
              <Typography variant="body2" gutterBottom>{selectedVideo.video_id}</Typography>
              
              <Typography variant="subtitle2">Class</Typography>
              <Box sx={{ mb: 2 }}>{getClassChip(selectedVideo.class)}</Box>
              
              <Typography variant="subtitle2">Metadata</Typography>
              <Grid container spacing={2}>
                <Grid item xs={6}>
                  <Typography variant="caption" color="textSecondary">Duration</Typography>
                  <Typography variant="body2">{selectedVideo.duration?.toFixed(1) || 'N/A'} seconds</Typography>
                </Grid>
                <Grid item xs={6}>
                  <Typography variant="caption" color="textSecondary">Resolution</Typography>
                  <Typography variant="body2">{selectedVideo.resolution || 'N/A'}</Typography>
                </Grid>
                <Grid item xs={6}>
                  <Typography variant="caption" color="textSecondary">FPS</Typography>
                  <Typography variant="body2">{selectedVideo.fps?.toFixed(1) || 'N/A'}</Typography>
                </Grid>
                <Grid item xs={6}>
                  <Typography variant="caption" color="textSecondary">Frame Count</Typography>
                  <Typography variant="body2">{selectedVideo.frame_count || 'N/A'}</Typography>
                </Grid>
                <Grid item xs={12}>
                  <Typography variant="caption" color="textSecondary">File Size</Typography>
                  <Typography variant="body2">{selectedVideo.file_size_mb?.toFixed(1) || 'N/A'} MB</Typography>
                </Grid>
                <Grid item xs={12}>
                  <Typography variant="caption" color="textSecondary">Path</Typography>
                  <Typography variant="body2" sx={{ wordBreak: 'break-all', fontSize: '0.75rem' }}>
                    {selectedVideo.path}
                  </Typography>
                </Grid>
              </Grid>

              {videoDetails?.error && (
                <Alert severity="error" sx={{ mt: 2 }}>
                  Inspection error: {videoDetails.error}
                </Alert>
              )}

              {videoDetails?.frame_count && (
                <Box sx={{ mt: 2 }}>
                  <Typography variant="subtitle2">Inspection Results</Typography>
                  <Grid container spacing={1}>
                    <Grid item xs={6}>
                      <Typography variant="caption" color="textSecondary">Total Frames</Typography>
                      <Typography variant="body2">{videoDetails.frame_count}</Typography>
                    </Grid>
                    <Grid item xs={6}>
                      <Typography variant="caption" color="textSecondary">FPS Consistency</Typography>
                      <Typography variant="body2">
                        {videoDetails.fps_consistency?.mean?.toFixed(1) || 'N/A'} FPS
                      </Typography>
                    </Grid>
                    <Grid item xs={12}>
                      <Typography variant="caption" color="textSecondary">Resolution Stability</Typography>
                      <Typography variant="body2">
                        {videoDetails.resolution_stable ? 'Stable ✓' : 'Variable'}
                      </Typography>
                    </Grid>
                  </Grid>
                </Box>
              )}
            </Box>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setVideoDetailOpen(false)}>Close</Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
};

export default DatasetPage;