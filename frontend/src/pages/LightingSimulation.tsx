import React, { useState } from 'react';
import {
  Box, Card, CardContent, Typography, Grid, RadioGroup, FormControlLabel, Radio, Slider,
  Button, Divider, Stack, Chip, Alert, CircularProgress, LinearProgress
} from '@mui/material';
import { Save, Tune, PlayArrow } from '@mui/icons-material';
import VideoSelector, { SelectableVideo } from '../components/VideoSelector';
import { absoluteMediaUrl, lightingAPI, mediaUrl } from '../services/api';
import { useExperiment } from '../context/ExperimentContext';

const LightingSimulationPage: React.FC = () => {
  const { state, updateState } = useExperiment();
  const [condition, setCondition] = useState(state.lightingCondition);
  const [brightness, setBrightness] = useState<number>(state.brightness);
  const [noise, setNoise] = useState<number>(state.environmentalNoise);
  const [selectedVideo, setSelectedVideo] = useState<SelectableVideo | null>(state.selectedVideo);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const handleConditionChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = e.target.value;
    setCondition(val);
    updateState({ lightingCondition: val });
    if (val === 'optimal') { setBrightness(90); setNoise(5); }
    else if (val === 'moderate') { setBrightness(50); setNoise(30); }
    else if (val === 'poor') { setBrightness(25); setNoise(65); }
  };

  const handleApplySimulation = async () => {
    if (!selectedVideo) {
      setError('Please select a video first.');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      // ============================================
      // DEBUG: Log what we have
      // ============================================
      console.log('=== DEBUG START ===');
      console.log('Selected video object:', selectedVideo);
      console.log('video_id field:', (selectedVideo as any).video_id);
      console.log('id field:', (selectedVideo as any).id);
      console.log('filename field:', (selectedVideo as any).filename);
      
      // Get video ID with fallbacks
      const videoId = 
        (selectedVideo as any).video_id || 
        (selectedVideo as any).id || 
        (selectedVideo as any).videoId;

      if (!videoId) {
        throw new Error('Video ID is missing. Cannot process video.');
      }
      console.log('Resolved video ID:', videoId);

      // Map condition
      const conditionMap: Record<string, string> = {
        optimal: 'bright',
        moderate: 'normal',
        poor: 'dim',
      };
      const lightingCondition = 
        conditionMap[condition] || 
        (brightness <= 33 ? 'dim' : brightness <= 70 ? 'normal' : 'bright');
      
      const requestBody = {
        video_id: videoId,
        lighting_condition: lightingCondition,
        custom_params: {
          brightness: brightness / 100,
          contrast: 0.7 + brightness / 333,
          noise_level: noise / 100,
        },
      };
      
      console.log('Request body:', requestBody);
      console.log('Calling lightingAPI.process...');

      // Call API
      const response = await lightingAPI.process(requestBody);

      console.log('Response status:', response.status);
      console.log('Response data:', response.data);
      console.log('Response data.data:', response.data?.data);

      // Handle different response shapes
      const resultData = response.data?.data || response.data;

      if (!resultData) {
        throw new Error('Backend returned empty response.');
      }

      console.log('Final result data:', resultData);
      console.log('processed_video_url:', resultData.processed_video_url);
      console.log('processed_url:', resultData.processed_url);
      console.log('=== DEBUG END ===');

      setResult(resultData);
    } catch (err: any) {
      console.error('=== ERROR ===');
      console.error('Full error:', err);
      console.error('Error response:', err.response);
      console.error('Error data:', err.response?.data);
      console.error('Error message:', err.message);

      setError(
        err.response?.data?.error ||
        err.response?.data?.message ||
        err.message ||
        'Lighting simulation failed. Check console for details.'
      );
    } finally {
      setLoading(false);
    }
  };

  // ============================================
  // Build processed video URL safely
  // ============================================
  const getProcessedVideoUrl = (): string | null => {
    if (!result) return null;
    
    const url = result.processed_video_url || result.processed_url;
    if (!url) {
      console.warn('No processed video URL in result:', result);
      return null;
    }

    console.log('Raw processed URL from backend:', url);

    // absoluteMediaUrl should handle prefixing with backend origin
    const fullUrl = absoluteMediaUrl(url);
    console.log('Full processed URL:', fullUrl);
    
    return fullUrl;
  };

  const getOriginalVideoUrl = (): string | null => {
    if (!result) return null;

    // Try various fields
    if (result.original_video_url) {
      return absoluteMediaUrl(result.original_video_url);
    }
    if (result.original_path) {
      return mediaUrl(result.original_path);
    }
    if (selectedVideo?.path) {
      return mediaUrl(selectedVideo.path);
    }
    return null;
  };

  const processedUrl = getProcessedVideoUrl();
  const originalUrl = getOriginalVideoUrl();

  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">Lighting Simulation</h1>
          <p className="page-subtitle">
            Simulate environmental lighting conditions to evaluate the robustness of rPPG signal extraction.
          </p>
        </div>
      </header>

      <Grid container spacing={4} justifyContent="center">
        <Grid item xs={12} md={8}>
          <Card className="panel">
            <CardContent sx={{ p: 4 }}>
              <Typography
                variant="h6"
                gutterBottom
                sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 3 }}
              >
                <Tune color="primary" /> LIGHTING CONDITION
              </Typography>

              <RadioGroup value={condition} onChange={handleConditionChange} sx={{ mb: 4 }}>
                <FormControlLabel
                  value="optimal"
                  control={<Radio color="success" />}
                  label="Optimal lighting (Studio / Daylight)"
                />
                <FormControlLabel
                  value="moderate"
                  control={<Radio color="primary" />}
                  label="Moderate lighting (Office / Indoor)"
                />
                <FormControlLabel
                  value="poor"
                  control={<Radio color="warning" />}
                  label="Poor lighting (Dimly lit room)"
                />
              </RadioGroup>

              <Divider sx={{ my: 4, borderColor: 'rgba(255,255,255,0.05)' }} />

              <Stack spacing={4}>
                <Box>
                  <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                    <Typography gutterBottom>Brightness Level</Typography>
                    <Typography color="secondary" sx={{ fontFamily: 'monospace' }}>
                      {brightness}%
                    </Typography>
                  </Box>
                  <Slider
                    value={brightness}
                    onChange={(_, v) => {
                      setBrightness(v as number);
                      setCondition('custom');
                      updateState({ brightness: v as number, lightingCondition: 'custom' });
                    }}
                    color="secondary"
                  />
                </Box>
                <Box>
                  <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                    <Typography gutterBottom>Low-Light Sensor Noise</Typography>
                    <Typography color="secondary" sx={{ fontFamily: 'monospace' }}>
                      {noise}%
                    </Typography>
                  </Box>
                  <Slider
                    value={noise}
                    onChange={(_, v) => {
                      setNoise(v as number);
                      setCondition('custom');
                      updateState({ environmentalNoise: v as number, lightingCondition: 'custom' });
                    }}
                    color="secondary"
                  />
                </Box>
              </Stack>

              <Box sx={{ mt: 5, display: 'flex', justifyContent: 'flex-end' }}>
                <Button
                  variant="contained"
                  color="secondary"
                  startIcon={<Save />}
                  onClick={() =>
                    updateState({
                      lightingCondition: condition,
                      brightness,
                      environmentalNoise: noise,
                    })
                  }
                >
                  Apply Environmental Settings
                </Button>
              </Box>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* ============================================ */}
      {/* SIMULATION RUN PANEL */}
      {/* ============================================ */}
      <Card sx={{ mt: 4 }} className="panel">
        <CardContent>
          <Stack spacing={2}>
            <VideoSelector
              value={selectedVideo}
              onChange={(video) => {
                setSelectedVideo(video);
                updateState({ selectedVideo: video });
              }}
            />

            <Button
              variant="outlined"
              startIcon={
                loading ? <CircularProgress size={18} color="inherit" /> : <PlayArrow />
              }
              disabled={!selectedVideo || loading}
              onClick={handleApplySimulation}
            >
              {loading ? 'Applying...' : 'Apply lighting simulation'}
            </Button>

            {loading && (
              <Box>
                <LinearProgress />
                <Typography variant="caption" color="text.secondary">
                  Processing video frames...
                </Typography>
              </Box>
            )}

            {error && <Alert severity="error">{error}</Alert>}

            {result && (
              <>
                <Chip label="ACTUAL PROCESSED OUTPUT" color="success" />
                <Typography>Condition: {condition}</Typography>
                <Typography>
                  Brightness: {brightness}% · Environmental noise: {noise}%
                </Typography>

                <Grid container spacing={2}>
                  <Grid item xs={12} md={6}>
                    <Typography variant="subtitle2">ORIGINAL VIDEO</Typography>
                    {originalUrl ? (
                      <video
                        controls
                        width="100%"
                        src={originalUrl}
                        onError={(e) => console.error('Original video error:', e)}
                      />
                    ) : (
                      <Box
                        sx={{
                          width: '100%',
                          height: 240,
                          bgcolor: 'grey.900',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                        }}
                      >
                        <Typography color="text.secondary">
                          No original video available
                        </Typography>
                      </Box>
                    )}
                  </Grid>

                  <Grid item xs={12} md={6}>
                    <Typography variant="subtitle2">PROCESSED VIDEO</Typography>
                    {processedUrl ? (
                      <video
                        key={processedUrl}
                        controls
                        autoPlay
                        playsInline
                        width="100%"
                        src={processedUrl}
                        onError={(e) => {
                          console.error('Processed video error:', e);
                          console.error('Failed URL:', processedUrl);
                        }}
                        onLoadedData={() => {
                          console.log('✅ Processed video loaded successfully!');
                        }}
                      />
                    ) : (
                      <Box
                        sx={{
                          width: '100%',
                          height: 240,
                          bgcolor: 'grey.900',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          border: '1px dashed',
                          borderColor: 'grey.700',
                          borderRadius: 1,
                        }}
                      >
                        <Typography color="text.secondary">
                          Processed video URL is missing from response.
                          <br />
                          Check browser console for details.
                        </Typography>
                      </Box>
                    )}
                  </Grid>
                </Grid>

                {/* Debug info box — remove later */}
                <Box
                  sx={{
                    mt: 2,
                    p: 2,
                    bgcolor: 'grey.900',
                    borderRadius: 1,
                    fontFamily: 'monospace',
                    fontSize: 12,
                  }}
                >
                  <Typography variant="caption" color="text.secondary">
                    Debug info:
                  </Typography>
                  <pre style={{ margin: 0, color: '#8888aa' }}>
                    {JSON.stringify(
                      {
                        processed_video_url: result.processed_video_url,
                        processed_url: result.processed_url,
                        original_video_url: result.original_video_url,
                        original_path: result.original_path,
                        resolved_original: originalUrl,
                        resolved_processed: processedUrl,
                      },
                      null,
                      2
                    )}
                  </pre>
                </Box>
              </>
            )}
          </Stack>
        </CardContent>
      </Card>
    </Box>
  );
};

export default LightingSimulationPage;