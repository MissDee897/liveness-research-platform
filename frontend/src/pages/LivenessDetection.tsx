import React from 'react';
import {
  Box, Card, CardContent, Typography, Grid, Stack, Button, Divider, CircularProgress, Alert
} from '@mui/material';
import { Analytics, CheckCircle, Search } from '@mui/icons-material';
import { LineChart, Line, ResponsiveContainer } from 'recharts';
import VideoSelector, { SelectableVideo } from '../components/VideoSelector';
import { livenessAPI } from '../services/api';
import { mediaUrl } from '../services/api';
import { useExperiment } from '../context/ExperimentContext';

const LivenessDetectionPage: React.FC = () => {
  const { state, updateState } = useExperiment();
  const [selectedVideo, setSelectedVideo] = React.useState<SelectableVideo | null>(state.selectedVideo);
  const [analyzed, setAnalyzed] = React.useState(false);
  const [result, setResult] = React.useState<any>(null);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">rPPG Analysis</h1>
          <p className="page-subtitle">Analyze remote photoplethysmography (rPPG) signals to detect physiological inconsistencies.</p>
        </div>
      </header>

      <Grid container spacing={4} justifyContent="center">
        <Grid item xs={12} md={8}>
          <Card className="panel">
            <CardContent sx={{ p: { xs: 2, md: 5 } }}>
              <Box sx={{ textAlign: 'center', mb: 4 }}>
                <Typography variant="h6" sx={{ letterSpacing: '2px', color: '#3b82f6', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 1 }}>
                  <Analytics /> rPPG ANALYSIS ENGINE
                </Typography>
              </Box>
              <VideoSelector value={selectedVideo} onChange={(video) => { setSelectedVideo(video); updateState({ selectedVideo: video }); }} />
              <Box sx={{ height: 250, bgcolor: '#000', border: '1px solid rgba(59, 130, 246, 0.3)', borderRadius: 2, display: 'flex', alignItems: 'center', justifyContent: 'center', mb: 4 }}>
                {selectedVideo ? <video controls width="100%" src={mediaUrl(selectedVideo.path)} /> : <Typography color="text.secondary" sx={{ fontFamily: 'monospace' }}>NO VIDEO SELECTED</Typography>}
              </Box>

              {!analyzed ? (
                <Button variant="contained" fullWidth size="large" onClick={async () => { if (!selectedVideo) { setError('Select a video before running rPPG analysis.'); return; } setLoading(true); setError(null); try { const response = await livenessAPI.detect({ video_path: selectedVideo.path, config: { threshold: 0.5 } }); const resultData = response.data.data || response.data; if (!resultData.success) throw new Error(resultData.error || 'Insufficient video or face frames for analysis.'); setResult(resultData); setAnalyzed(true); updateState({ result: resultData, confidence: resultData.signal_quality || null, status: 'ANALYSED' }); } catch (err: any) { setError(err.response?.data?.error || err.message || 'rPPG analysis failed.'); } finally { setLoading(false); } }} disabled={loading || !selectedVideo} startIcon={loading ? <CircularProgress size={18} color="inherit" /> : <Search />}>
                  {loading ? 'ANALYSING VIDEO FRAMES...' : 'RUN ANALYSIS'}
                </Button>
              ) : (
                <Stack spacing={3}>
                  <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', p: 2, bgcolor: 'rgba(255,255,255,0.03)', borderRadius: 1 }}>
                    <Typography>{result?.face_detected ? 'Face Detected' : 'No Face Detected'}</Typography>
                    {result?.face_detected ? <CheckCircle color="success" /> : <Typography color="error">NOT AVAILABLE</Typography>}
                  </Box>
                  <Box sx={{ p: 2, bgcolor: 'rgba(255,255,255,0.03)', borderRadius: 1 }}>
                    <Typography gutterBottom>BVP Signal · Extracted from detected face-region color</Typography>
                    <Box sx={{ height: 60, width: '100%' }}>
                      {result?.bvp_signal?.length ? <ResponsiveContainer width="100%" height="100%"><LineChart data={result.bvp_signal.map((value: number, index: number) => ({ time: index, value }))}><Line type="monotone" dataKey="value" stroke="#10b981" strokeWidth={2} dot={false} /></LineChart></ResponsiveContainer> : <Typography color="text.secondary">No valid signal extracted.</Typography>}
                    </Box>
                  </Box>
                  <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', p: 2, bgcolor: 'rgba(255,255,255,0.03)', borderRadius: 1 }}>
                    <Typography>Heart-rate estimate</Typography>
                    <Typography variant="h6" color="primary" sx={{ fontFamily: 'monospace' }}>{result?.heart_rate_bpm ? `${Number(result.heart_rate_bpm).toFixed(1)} BPM` : 'No peak'}</Typography>
                  </Box>
                  <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', p: 2, bgcolor: 'rgba(255,255,255,0.03)', borderRadius: 1 }}>
                    <Typography>Signal quality · physiological consistency</Typography>
                    <Typography variant="h6" color="primary" sx={{ fontFamily: 'monospace' }}>{result ? `${Math.round((result.signal_quality || 0) * 100)}% · ${Math.round((result.physiological_consistency || 0) * 100)}%` : 'N/A'}</Typography>
                  </Box>
                  <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', p: 2, bgcolor: 'rgba(255,255,255,0.03)', borderRadius: 1 }}>
                    <Typography>SNR · Peak frequency</Typography>
                    <Typography variant="h6" color="primary" sx={{ fontFamily: 'monospace' }}>{result ? `${Number(result.snr || 0).toFixed(1)} dB · ${Number(result.peak_frequency || 0).toFixed(2)} Hz` : 'N/A'}</Typography>
                  </Box>
                  <Divider sx={{ my: 2, borderColor: 'rgba(255,255,255,0.1)' }} />
                  <Box sx={{ p: 3, border: '1px solid rgba(255,255,255,0.14)', borderRadius: 2, bgcolor: 'rgba(255,255,255,0.03)', textAlign: 'center' }}>
                    <Typography variant="caption" color="text.secondary" sx={{ letterSpacing: '1px', fontWeight: 700 }}>OBSERVED PHYSIOLOGICAL SIGNAL</Typography>
                    <Typography variant="h5" sx={{ mt: 1, fontWeight: 700 }}>{result?.predicted_class === 'LIVE' ? 'PULSE-LIKE SIGNAL DETECTED' : result?.predicted_class === 'FAKE' ? 'NO CLEAR PULSE-LIKE SIGNAL' : 'INCONCLUSIVE'}</Typography>
                    <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>This experimental signal-presence result does not establish identity or prove that a video is genuine or synthetic.</Typography>
                  </Box>
                  <Button variant="outlined" fullWidth onClick={() => { setAnalyzed(false); setResult(null); }} sx={{ mt: 2 }}>RESET ANALYSIS</Button>
                </Stack>
              )}
              {error && <Typography color="error" sx={{ mt: 2 }}>{error}</Typography>}
            </CardContent>
          </Card>
        </Grid>
      </Grid>
    </Box>
  );
};

export default LivenessDetectionPage;
