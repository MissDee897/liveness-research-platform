import React, { useEffect, useState } from 'react';
import {
  Box, Card, CardContent, Typography, Grid, RadioGroup, FormControlLabel, Radio, Slider,
  Button, Divider, Stack, Chip, Alert, CircularProgress, LinearProgress, Link
} from '@mui/material';
import { Save, Tune, PlayArrow } from '@mui/icons-material';
import VideoSelector, { SelectableVideo } from '../components/VideoSelector';
import { absoluteMediaUrl, lightingAPI, mediaUrl } from '../services/api';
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

const LightingSimulationPage: React.FC = () => {
  const { state, updateState } = useExperiment();
  const [condition, setCondition] = useState(state.lightingCondition);
  const [brightness, setBrightness] = useState<number>(state.brightness);
  const [contrast, setContrast] = useState<number>(100);
  const [noise, setNoise] = useState<number>(state.environmentalNoise);
  const [profileDefinitions, setProfileDefinitions] = useState<Record<string, any>>({});
  const [profilesError, setProfilesError] = useState('');
  const [selectedVideo, setSelectedVideo] = useState<SelectableVideo | null>(state.selectedVideo);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [previewError, setPreviewError] = useState(false);

  useEffect(() => {
    lightingAPI.profiles()
      .then((response) => {
        const definitions = response.data.data || {};
        setProfileDefinitions(definitions);
        const selected = definitions[state.lightingCondition]
          ? state.lightingCondition
          : 'normal';
        const params = definitions[selected]?.params;
        if (params) {
          setCondition(selected);
          setBrightness(Math.round(params.brightness * 100));
          setContrast(Math.round(params.contrast * 100));
          setNoise(Math.round(params.noise_level * 500));
          updateState({
            lightingCondition: selected,
            brightness: Math.round(params.brightness * 100),
            environmentalNoise: Math.round(params.noise_level * 500),
          });
        }
        setProfilesError('');
      })
      .catch((err: any) => {
        setProfilesError(err.response?.data?.error || 'Could not load lighting profiles.');
      });
  }, []);

  const handleConditionChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = e.target.value;
    setCondition(val);
    const params = profileDefinitions[val]?.params;
    if (params) {
      const nextBrightness = Math.round(params.brightness * 100);
      const nextContrast = Math.round(params.contrast * 100);
      const nextNoise = Math.round(params.noise_level * 500);
      setBrightness(nextBrightness);
      setContrast(nextContrast);
      setNoise(nextNoise);
      updateState({
        lightingCondition: val,
        brightness: nextBrightness,
        environmentalNoise: nextNoise,
      });
    } else {
      updateState({ lightingCondition: val });
    }
  };

  const handleApplySimulation = async () => {
    if (!selectedVideo) {
      setError('Please select a video first.');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);
    setPreviewError(false);

    try {
      const videoId = 
        (selectedVideo as any).video_id || 
        (selectedVideo as any).id || 
        (selectedVideo as any).videoId;

      if (!videoId) {
        throw new Error('Video ID is missing. Cannot process video.');
      }

      const requestBody = {
        video_id: videoId,
        lighting_condition: condition === 'custom' ? 'normal' : condition,
        ...(condition === 'custom' ? {
          custom_params: {
            brightness: brightness / 100,
            contrast: contrast / 100,
            noise_level: noise / 500,
          },
        } : {}),
      };
      const response = await lightingAPI.process(requestBody);
      const resultData = response.data?.data || response.data;
      if (!resultData) {
        throw new Error('Backend returned empty response.');
      }
      setResult(resultData);
    } catch (err: any) {
      setError(
        err.response?.data?.error ||
        err.response?.data?.message ||
        err.message ||
        'Lighting simulation failed.'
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
  const processedDownloadUrl = processedUrl ? downloadUrl(processedUrl) : null;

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
                {Object.entries(profileDefinitions).map(([name, profile]: [string, any]) => (
                  <FormControlLabel
                    key={name}
                    value={name}
                    control={<Radio color="primary" />}
                    label={`${profile.name} — ${profile.description}`}
                  />
                ))}
              </RadioGroup>
              {profilesError && <Alert severity="error">{profilesError}</Alert>}

              <Divider sx={{ my: 4, borderColor: 'rgba(255,255,255,0.05)' }} />

              <Stack spacing={4}>
                <Box>
                  <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                    <Typography gutterBottom>Brightness multiplier</Typography>
                    <Typography color="secondary" sx={{ fontFamily: 'monospace' }}>
                      {(brightness / 100).toFixed(2)}x
                    </Typography>
                  </Box>
                  <Slider
                    value={brightness}
                    min={30}
                    max={150}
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
                    <Typography gutterBottom>Contrast multiplier</Typography>
                    <Typography color="secondary" sx={{ fontFamily: 'monospace' }}>
                      {(contrast / 100).toFixed(2)}x
                    </Typography>
                  </Box>
                  <Slider
                    value={contrast}
                    min={30}
                    max={150}
                    onChange={(_, v) => {
                      setContrast(v as number);
                      setCondition('custom');
                      updateState({ lightingCondition: 'custom' });
                    }}
                    color="secondary"
                  />
                </Box>
                <Box>
                  <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                    <Typography gutterBottom>Sensor noise level</Typography>
                    <Typography color="secondary" sx={{ fontFamily: 'monospace' }}>
                      {(noise / 500).toFixed(3)}
                    </Typography>
                  </Box>
                  <Slider
                    value={noise}
                    min={0}
                    max={100}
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
                <Typography>Condition: {result.profile}</Typography>
                <Typography variant="body2" color="text.secondary">
                  Applied parameters: {JSON.stringify(result.parameters)}
                </Typography>
                <Typography variant="body2" color="text.secondary">
                  {measuredOutputLine(result)}
                </Typography>
                {processedDownloadUrl && (
                  <Link href={processedDownloadUrl} download>
                    Download processed video
                  </Link>
                )}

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
                          setPreviewError(true);
                          console.error('Processed video error:', e);
                          console.error('Failed URL:', processedUrl);
                        }}
                        onLoadedData={() => {
                          setPreviewError(false);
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

              </>
            )}
          </Stack>
        </CardContent>
      </Card>
    </Box>
  );
};

export default LightingSimulationPage;