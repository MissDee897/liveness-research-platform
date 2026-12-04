import React from 'react';
import {
  Alert, Box, Card, CardContent, Typography, Grid, FormControl, InputLabel, Select, MenuItem, Button, Stack, LinearProgress, Chip
} from '@mui/material';
import { BugReport, PlayCircleFilled } from '@mui/icons-material';
import VideoSelector, { SelectableVideo } from '../components/VideoSelector';
import { experimentsAPI, liveCameraAPI } from '../services/api';
import { useExperiment } from '../context/ExperimentContext';

const AttackSimulationPage: React.FC = () => {
  const { state, updateState } = useExperiment();
  const [selectedVideo, setSelectedVideo] = React.useState<SelectableVideo | null>(state.selectedVideo);
  const [attackType, setAttackType] = React.useState('ai_generated_injection');
  const [mode, setMode] = React.useState<'simulated_file' | 'virtual_camera_injection'>('simulated_file');
  const [devices, setDevices] = React.useState<any[]>([]);
  const [deviceName, setDeviceName] = React.useState('');
  const [deviceError, setDeviceError] = React.useState('');
  const [detectorConfigName, setDetectorConfigName] = React.useState('CHROM-default');
  const [detectorConfigurations, setDetectorConfigurations] = React.useState<any[]>([]);
  const [detectorConfigurationError, setDetectorConfigurationError] = React.useState('');
  const [running, setRunning] = React.useState(false);
  const [stage, setStage] = React.useState('Ready to start');
  const [error, setError] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<any>(null);

  React.useEffect(() => {
    if (mode !== 'virtual_camera_injection') return undefined;
    let active = true;
    setDeviceError('');
    liveCameraAPI.devices()
      .then((response) => {
        if (!active) return;
        const availableDevices = response.data.data;
        if (!Array.isArray(availableDevices)) {
          throw new Error('The backend returned an invalid camera list.');
        }
        setDevices(availableDevices);
        if (!availableDevices.some((device) => device.name === deviceName)) {
          setDeviceName('');
        }
      })
      .catch((loadError: unknown) => {
        if (!active) return;
        setDevices([]);
        setDeviceName('');
        setDeviceError(
          loadError instanceof Error
            ? loadError.message
            : 'Could not enumerate DirectShow cameras.',
        );
      });
    return () => {
      active = false;
    };
  }, [mode]);

  React.useEffect(() => {
    experimentsAPI.configurations()
      .then((response) => {
        const configurations = response.data.data?.detector_configurations;
        if (!Array.isArray(configurations) || !configurations.some((item) => item.name === 'CHROM-default')) {
          throw new Error('The backend did not return the named detector configurations.');
        }
        setDetectorConfigurations(configurations);
        setDetectorConfigurationError('');
      })
      .catch((loadError: unknown) => {
        setDetectorConfigurations([]);
        setDetectorConfigurationError(
          loadError instanceof Error
            ? loadError.message
            : 'Could not load detector configurations.',
        );
      });
  }, []);

  const startTest = async () => {
    if (!selectedVideo) return;
    setRunning(true);
    setError(null);
    setResult(null);
    setStage(mode === 'simulated_file' ? 'Analyzing the selected file' : 'Capturing from the selected virtual camera');
    updateState({ attackType, injectionSource: mode, status: 'RUNNING' });
    try {
      if (mode === 'simulated_file') {
        const response = await experimentsAPI.run({ config: {
          class: selectedVideo.class,
          video_id: selectedVideo.video_id,
          device: 'none',
          lighting: 'none',
          max_videos: 1,
          detector_config_name: detectorConfigName,
          attack_type: attackType,
          injection_source: 'simulated_file',
        }});
        const experimentId = response.data.experiment_id || response.data.data?.id;
        if (!experimentId) throw new Error('The backend did not return an experiment ID.');
        let status = 'running';
        while (status === 'running' || status === 'initialized' || status === 'paused') {
          await new Promise((resolve) => setTimeout(resolve, 1000));
          const statusResponse = await experimentsAPI.status(experimentId);
          status = statusResponse.data.data?.status;
          setStage(`File analysis ${Math.round(statusResponse.data.data?.progress || 0)}% complete`);
        }
        if (status !== 'completed') throw new Error(`Experiment ${status || 'failed'}.`);
        const resultsResponse = await experimentsAPI.results({ experiment_id: experimentId });
        const analysisResult = resultsResponse.data.data?.[0];
        setResult(analysisResult);
        setStage('File-based analysis complete; no camera injection was performed');
        updateState({ status: 'COMPLETED', experimentId, result: analysisResult });
      } else {
        const response = await liveCameraAPI.start({
          capture_mode: 'virtual_camera_injection',
          device_name: deviceName,
          dataset_video_id: selectedVideo.video_id,
          attack_type: attackType,
          detector_config_name: detectorConfigName,
          duration_seconds: 20,
          max_frames: 600,
        });
        let cameraTest = response.data.data;
        if (!cameraTest?.test_id) throw new Error('The backend did not return a live-camera test ID.');
        while (cameraTest.status === 'running') {
          setStage(`OBS Virtual Camera capture: ${cameraTest.frames_received || 0} frames`);
          await new Promise((resolve) => setTimeout(resolve, 1000));
          const statusResponse = await liveCameraAPI.status(cameraTest.test_id);
          cameraTest = statusResponse.data.data;
        }
        setResult(cameraTest);
        setStage(`Capture ended with status: ${cameraTest.status}`);
        updateState({
          status: cameraTest.status === 'completed' ? 'COMPLETED' : 'ERROR',
          result: cameraTest,
        });
      }
    } catch (err: any) {
      setError(err.response?.data?.error || err.message || 'Attack analysis failed.');
      setStage('Analysis failed');
      updateState({ status: 'ERROR' });
    } finally {
      setRunning(false);
    }
  };

  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">Attack Simulation</h1>
          <p className="page-subtitle">Compare file-based simulated analysis with a separately recorded virtual-camera capture.</p>
        </div>
      </header>

      <Grid container spacing={4} justifyContent="center">
        <Grid item xs={12} md={8}>
          <Card className="panel">
            <CardContent sx={{ p: 4 }}>
              <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 3 }}><BugReport color="error" /> ATTACK SIMULATION</Typography>
              <Box sx={{ border: '1px solid rgba(255,255,255,0.1)', borderRadius: 2, p: 3, mb: 4, bgcolor: 'rgba(0,0,0,0.3)', textAlign: 'center' }}>
                <VideoSelector value={selectedVideo} onChange={(video) => { setSelectedVideo(video); updateState({ selectedVideo: video }); }} />
                <Box sx={{ height: 200, bgcolor: '#000', border: '1px dashed rgba(255,255,255,0.2)', display: 'flex', alignItems: 'center', justifyContent: 'center', mb: 2, borderRadius: 1 }}>
                  <Typography color="text.disabled">{selectedVideo ? selectedVideo.filename : 'NO VIDEO SELECTED'}</Typography>
                </Box>
                <Typography variant="body2" sx={{ color: '#10b981', fontFamily: 'monospace' }}>Status: {selectedVideo ? 'Ready for simulation' : 'Select a video'}</Typography>
              </Box>
              <Stack spacing={4}>
                <Box>
                  <Typography variant="subtitle2" color="text.secondary" gutterBottom>Attack Type</Typography>
                  <FormControl fullWidth variant="outlined" sx={{ mt: 1 }}>
                    <InputLabel>Select Attack Vector</InputLabel>
                    <Select value={attackType} onChange={(e) => setAttackType(e.target.value)} label="Select Attack Vector">
                      <MenuItem value="ai_generated_injection">AI-Generated Video Injection</MenuItem>
                    </Select>
                  </FormControl>
                </Box>
                <Box>
                  <Typography variant="subtitle2" color="text.secondary" gutterBottom>Mode</Typography>
                  <FormControl fullWidth variant="outlined" sx={{ mt: 1 }}>
                    <InputLabel>Select Mode</InputLabel>
                    <Select value={mode} onChange={(e) => setMode(e.target.value as typeof mode)} label="Select Mode">
                      <MenuItem value="simulated_file">Simulated injection (file-based)</MenuItem>
                      <MenuItem value="virtual_camera_injection">Virtual camera injection (OBS)</MenuItem>
                    </Select>
                  </FormControl>
                  {mode === 'simulated_file' && (
                    <Alert severity="info" sx={{ mt: 1 }}>
                      Simulated mode analyzes the selected video file directly. It does not inject video into OBS or a camera.
                    </Alert>
                  )}
                  {mode === 'virtual_camera_injection' && (
                    <Stack spacing={1} sx={{ mt: 1 }}>
                      <Alert severity="warning">
                        Manually add the selected video as a looping Media Source in OBS and start OBS Virtual Camera. This app does not start OBS or switch its source; it records and analyzes the selected camera capture.
                      </Alert>
                      <FormControl fullWidth variant="outlined">
                        <InputLabel>Virtual camera device</InputLabel>
                        <Select value={deviceName} onChange={(e) => setDeviceName(e.target.value)} label="Virtual camera device">
                          {devices.map((device) => (
                            <MenuItem key={`${device.name}-${device.device_index}`} value={device.name}>
                              {device.name}
                            </MenuItem>
                          ))}
                        </Select>
                      </FormControl>
                      {deviceError && <Alert severity="error">{deviceError}</Alert>}
                      {!deviceError && devices.length === 0 && (
                        <Typography variant="caption" color="text.secondary">
                          No DirectShow cameras were enumerated. Connect or start the intended virtual camera, then revisit this mode.
                        </Typography>
                      )}
                    </Stack>
                  )}
                </Box>
                <Box>
                  <Typography variant="subtitle2" color="text.secondary" gutterBottom>rPPG detector configuration</Typography>
                  <FormControl fullWidth variant="outlined" sx={{ mt: 1 }} disabled={detectorConfigurations.length === 0}>
                    <InputLabel>Detector configuration</InputLabel>
                    <Select value={detectorConfigName} onChange={(e) => setDetectorConfigName(e.target.value)} label="Detector configuration">
                      {detectorConfigurations.map((configuration) => (
                        <MenuItem key={configuration.name} value={configuration.name}>{configuration.name}</MenuItem>
                      ))}
                    </Select>
                  </FormControl>
                </Box>
                {detectorConfigurationError && <Alert severity="error">{detectorConfigurationError}</Alert>}
                <Button variant="contained" color="error" size="large" startIcon={<PlayCircleFilled />} disabled={!selectedVideo || running || detectorConfigurations.length === 0 || (mode === 'virtual_camera_injection' && !deviceName)} onClick={startTest} sx={{ py: 2, fontWeight: 700, fontSize: '1.1rem', letterSpacing: '1px', mt: 2 }}>
                  {running ? 'RUNNING...' : mode === 'simulated_file' ? 'RUN FILE-BASED SIMULATION' : 'CAPTURE OBS VIRTUAL CAMERA'}
                </Button>
                {running && <Box><LinearProgress color="error" /><Typography variant="caption" color="text.secondary">{stage}</Typography></Box>}
                {error && <Alert severity="error">{error}</Alert>}
                {!running && stage !== 'Ready to start' && !error && (
                  <Chip
                    label={mode === 'simulated_file' ? 'SIMULATED FILE RESULT' : 'LIVE CAMERA CAPTURE RECORD'}
                    color="success"
                    variant="outlined"
                  />
                )}
                {result && <Card variant="outlined" sx={{ mt: 2 }}><CardContent>
                  <Typography variant="subtitle2" color="text.secondary">
                    {mode === 'simulated_file' ? 'FILE-BASED ANALYSIS' : 'VIRTUAL-CAMERA CAPTURE EVIDENCE'}
                  </Typography>
                  {mode === 'simulated_file' ? (
                    <>
                      <Typography variant="h5" sx={{ mt: 1 }}>{result.prediction || result.detector_outcome || 'UNKNOWN'}</Typography>
                      <Typography color="text.secondary">Liveness score: {result.liveness_score == null ? 'N/A' : Number(result.liveness_score).toFixed(3)}</Typography>
                      <Typography color="text.secondary">Frames processed: {result.liveness_result?.frames_processed ?? 'N/A'}</Typography>
                      <Typography color="text.secondary">Mode: simulated injection (file-based); {attackType}</Typography>
                    </>
                  ) : (
                    <>
                      <Typography>Test ID: {result.test_id}</Typography>
                      <Typography>Dataset video ID: {result.dataset_video_id}</Typography>
                      <Typography>Camera: {result.device_name}</Typography>
                      <Typography>Frames captured: {result.frames_received}</Typography>
                      <Typography>Timing validation: {result.timing_validation_result?.status || 'not evaluated'}</Typography>
                      <Typography>Detector: {result.detector_configuration_name} ({result.detector_configuration_hash})</Typography>
                      <Typography>Detector outcome: {result.detector_outcome || 'ERROR'}</Typography>
                      <Typography>Attack outcome: {result.attack_outcome || 'ERROR'}</Typography>
                      <Typography>
                        Virtual-camera name match: {result.source_verification?.matches_known_virtual_camera ? 'yes' : 'no'} — {result.source_verification?.label || 'name-based check only, not proof of provenance'}
                      </Typography>
                      {result.error && <Alert severity="error" sx={{ mt: 1 }}>{result.error_code || 'Capture error'}: {result.error}</Alert>}
                    </>
                  )}
                </CardContent></Card>}
              </Stack>
            </CardContent>
          </Card>
        </Grid>
      </Grid>
    </Box>
  );
};

export default AttackSimulationPage;
