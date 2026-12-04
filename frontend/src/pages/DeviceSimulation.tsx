import React from 'react';
import { Box, Card, CardContent, Typography, Grid, Button, Stack, Chip, Alert, CircularProgress, LinearProgress, Link } from '@mui/material';
import { Smartphone, CheckCircleOutline, PlayArrow } from '@mui/icons-material';
import VideoSelector, { SelectableVideo } from '../components/VideoSelector';
import { deviceAPI, mediaUrl } from '../services/api';
import { useExperiment } from '../context/ExperimentContext';

const measuredOutputLine = (result: any): string => {
  const duration = Number(result.duration);
  const durationLabel = Number.isFinite(duration)
    ? `${duration.toFixed(2)} seconds`
    : 'N/A duration';
  return `Measured output: ${result.resolution || 'N/A'}, ${result.fps ?? 'N/A'} FPS, ${result.frame_count ?? 'N/A'} frames, ${durationLabel} · ${result.codec || 'N/A'} · ${result.output_verified ? 'verified' : 'unverified'}`;
};

const downloadUrl = (url: string): string => {
  const parsedUrl = new URL(url, window.location.origin);
  parsedUrl.searchParams.set('download', '1');
  return parsedUrl.toString();
};

const DeviceSimulationPage: React.FC = () => {
  const { state, updateState } = useExperiment();
  const selectedProfile = state.deviceProfile;
  const [selectedVideo, setSelectedVideo] = React.useState<SelectableVideo | null>(state.selectedVideo);
  const [result, setResult] = React.useState<any>(state.result);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [previewError, setPreviewError] = React.useState(false);

  const profiles = [
    {
      id: 'low',
      name: 'LOW RESOURCE',
      resolution: '480p',
      fps: 15,
      compression: 'High',
      noise: 'High',
      color: '#ef4444'
    },
    {
      id: 'mid',
      name: 'MID RESOURCE',
      resolution: '720p',
      fps: 24,
      compression: 'Medium',
      noise: 'Medium',
      color: '#f59e0b'
    },
    {
      id: 'high',
      name: 'HIGH RESOURCE',
      resolution: '1080p',
      fps: 30,
      compression: 'Low',
      noise: 'Low',
      color: '#10b981'
    }
  ];

  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">Device Profile Simulation</h1>
          <p className="page-subtitle">Apply device-specific constraints to evaluate liveness detection under varying hardware capabilities.</p>
        </div>
      </header>

      <Grid container spacing={3} justifyContent="center">
        {profiles.map((profile) => {
          const isSelected = selectedProfile === profile.id;
          return (
            <Grid item xs={12} md={4} key={profile.id}>
              <Card sx={{ height: '100%', cursor: 'pointer', transition: 'all 0.2s', border: isSelected ? `2px solid ${profile.color}` : '2px solid transparent', backgroundColor: isSelected ? 'rgba(255,255,255,0.05)' : '#111827', '&:hover': { transform: 'translateY(-4px)', boxShadow: `0 8px 16px -4px ${profile.color}40` } }} onClick={() => updateState({ deviceProfile: profile.id })}>
                <CardContent sx={{ p: 4, textAlign: 'center' }}>
                  <Typography variant="subtitle2" sx={{ color: profile.color, letterSpacing: '1px', fontWeight: 700, mb: 2 }}>{profile.name}</Typography>
                  <Smartphone sx={{ fontSize: 60, color: isSelected ? profile.color : '#9CA3AF', mb: 3 }} />
                  <Stack spacing={2} alignItems="center" sx={{ mb: 4 }}>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', width: '100%', maxWidth: 200 }}><Typography color="text.secondary">Resolution:</Typography><Typography sx={{ fontFamily: 'monospace' }}>{profile.resolution}</Typography></Box>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', width: '100%', maxWidth: 200 }}><Typography color="text.secondary">FPS:</Typography><Typography sx={{ fontFamily: 'monospace' }}>{profile.fps}</Typography></Box>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', width: '100%', maxWidth: 200 }}><Typography color="text.secondary">Compression:</Typography><Typography sx={{ fontFamily: 'monospace' }}>{profile.compression}</Typography></Box>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', width: '100%', maxWidth: 200 }}><Typography color="text.secondary">Noise:</Typography><Typography sx={{ fontFamily: 'monospace' }}>{profile.noise}</Typography></Box>
                  </Stack>
                  <Button variant={isSelected ? 'contained' : 'outlined'} fullWidth sx={{ bgcolor: isSelected ? profile.color : 'transparent', color: isSelected ? '#000' : profile.color, borderColor: profile.color, '&:hover': { bgcolor: isSelected ? profile.color : `${profile.color}20`, borderColor: profile.color } }} startIcon={isSelected ? <CheckCircleOutline /> : null}>{isSelected ? 'SELECTED' : 'SELECT'}</Button>
                </CardContent>
              </Card>
            </Grid>
          );
        })}
      </Grid>
      <Card sx={{ mt: 4 }} className="panel">
        <CardContent>
          <Stack spacing={2}>
            <VideoSelector value={selectedVideo} onChange={(video) => { setSelectedVideo(video); updateState({ selectedVideo: video }); }} />
            <Button
              variant="contained"
              startIcon={loading ? <CircularProgress size={18} color="inherit" /> : <PlayArrow />}
              disabled={!selectedVideo || !selectedProfile || loading}
              onClick={async () => {
                if (!selectedVideo) return;
                setLoading(true);
                setError(null);
                setResult(null);
                setPreviewError(false);
                try {
                  const response = await deviceAPI.process({ video_path: selectedVideo.path, profile: selectedProfile });
                  setResult(response.data.data);
                  updateState({ result: response.data.data, confidence: response.data.data?.confidence || null, status: 'ANALYSED' });
                } catch (err: any) {
                  setError(err.response?.data?.error || 'Device simulation failed.');
                } finally {
                  setLoading(false);
                }
              }}
            >
              {loading ? 'Applying device profile...' : 'Run device simulation'}
            </Button>
            {loading && <Box><LinearProgress /><Typography variant="caption" color="text.secondary">Processing video frames...</Typography></Box>}
            {error && <Alert severity="error">{error}</Alert>}
            {result && <Box>
              <Chip label="ACTUAL PROCESSED OUTPUT" color="success" sx={{ mb: 1 }} />
              <Typography>Profile: {selectedProfile.toUpperCase()}</Typography>
              <Typography>Frames processed: {result.summary?.frames_processed ?? 'N/A'}</Typography>
              <Typography variant="body2" color="text.secondary">
                Applied parameters: {JSON.stringify(result.parameters || {})}
              </Typography>
              <Typography variant="body2" color="text.secondary">
                {measuredOutputLine(result)}
              </Typography>
              {result.processed_url && (
                <Link href={downloadUrl(result.processed_url)} download>
                  Download processed video
                </Link>
              )}
              <Grid container spacing={2} sx={{ mt: 1 }}>
                <Grid item xs={12} md={6}>
                  <Typography variant="subtitle2">ORIGINAL VIDEO</Typography>
                  <video controls width="100%" src={mediaUrl(result.original_path || selectedVideo?.path)} />
                </Grid>
                <Grid item xs={12} md={6}>
                  <Typography variant="subtitle2">PROCESSED VIDEO</Typography>
                  <video
                    controls
                    width="100%"
                    src={result.processed_url}
                    onError={() => setPreviewError(true)}
                  />
                  {previewError && (
                    <Alert severity="warning" sx={{ mt: 1 }}>
                      <Typography>
                        {result.output_verified
                          ? 'Preview not supported by this browser for this codec; file verified'
                          : 'Preview could not be played; output has not been verified'}
                      </Typography>
                      <Typography variant="body2">{measuredOutputLine(result)}</Typography>
                    </Alert>
                  )}
                </Grid>
              </Grid>
            </Box>}
          </Stack>
        </CardContent>
      </Card>
    </Box>
  );
};

export default DeviceSimulationPage;
