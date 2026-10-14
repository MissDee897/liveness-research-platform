import React from 'react';
import {
  Alert, Box, Card, CardContent, Typography, Grid, FormControl, InputLabel, Select, MenuItem, Button, Stack, LinearProgress, Chip
} from '@mui/material';
import { BugReport, PlayCircleFilled } from '@mui/icons-material';
import VideoSelector, { SelectableVideo } from '../components/VideoSelector';
import { experimentsAPI } from '../services/api';
import { useExperiment } from '../context/ExperimentContext';

const AttackSimulationPage: React.FC = () => {
  const { state, updateState } = useExperiment();
  const [selectedVideo, setSelectedVideo] = React.useState<SelectableVideo | null>(state.selectedVideo);
  const [attackType, setAttackType] = React.useState('ai_generated_injection');
  const [injectionSource, setInjectionSource] = React.useState('simulated');
  const [running, setRunning] = React.useState(false);
  const [stage, setStage] = React.useState('Ready to start');
  const [error, setError] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<any>(null);

  const startTest = async () => {
    if (!selectedVideo) return;
    setRunning(true);
    setError(null);
    setResult(null);
    setStage('Sending video to analysis pipeline');
    updateState({ attackType, injectionSource, status: 'RUNNING' });
    try {
      const response = await experimentsAPI.run({ config: {
        class: selectedVideo.class,
        video_id: selectedVideo.video_id,
        device: 'none',
        lighting: 'none',
        max_videos: 1,
        threshold: 0.5,
        attack_type: attackType,
        injection_source: injectionSource,
      }});
      const experimentId = response.data.experiment_id || response.data.data?.id;
      if (!experimentId) throw new Error('The backend did not return an experiment ID.');
      let status = 'running';
      while (status === 'running' || status === 'initialized' || status === 'paused') {
        await new Promise((resolve) => setTimeout(resolve, 1000));
        const statusResponse = await experimentsAPI.status(experimentId);
        status = statusResponse.data.data?.status;
        setStage(`Analysis ${Math.round(statusResponse.data.data?.progress || 0)}% complete`);
      }
      if (status !== 'completed') throw new Error(`Experiment ${status || 'failed'}.`);
      const resultsResponse = await experimentsAPI.results({ experiment_id: experimentId });
      const analysisResult = resultsResponse.data.data?.[0];
      setResult(analysisResult);
      setStage('Analysis complete');
      updateState({ status: 'COMPLETED', experimentId, result: analysisResult });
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
          <p className="page-subtitle">Controlled AI-generated video injection experiment for the research simulation environment.</p>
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
                  <Typography variant="subtitle2" color="text.secondary" gutterBottom>Injection Source</Typography>
                  <FormControl fullWidth variant="outlined" sx={{ mt: 1 }}>
                    <InputLabel>Select Pipeline Source</InputLabel>
                    <Select value={injectionSource} onChange={(e) => setInjectionSource(e.target.value)} label="Select Pipeline Source">
                      <MenuItem value="obs">OBS Virtual Camera</MenuItem>
                      <MenuItem value="simulated">Simulated Virtual Camera</MenuItem>
                      <MenuItem value="research">Research Simulation Source</MenuItem>
                    </Select>
                  </FormControl>
                </Box>
                <Button variant="contained" color="error" size="large" startIcon={<PlayCircleFilled />} disabled={!selectedVideo || running} onClick={startTest} sx={{ py: 2, fontWeight: 700, fontSize: '1.1rem', letterSpacing: '1px', mt: 2 }}>
                  {running ? 'RUNNING SIMULATION...' : 'START TEST'}
                </Button>
                {running && <Box><LinearProgress color="error" /><Typography variant="caption" color="text.secondary">{stage}</Typography></Box>}
                {error && <Alert severity="error">{error}</Alert>}
                {!running && stage !== 'Ready to start' && !error && <Chip label="REAL ANALYSIS RESULT" color="success" variant="outlined" />}
                {result && <Card variant="outlined" sx={{ mt: 2 }}><CardContent><Typography variant="subtitle2" color="text.secondary">LIVENESS ANALYSIS</Typography><Typography variant="h5" sx={{ mt: 1 }}>{result.prediction || 'UNKNOWN'}</Typography><Typography color="text.secondary">Liveness score: {Number(result.liveness_score || 0).toFixed(3)}</Typography><Typography color="text.secondary">Frames processed: {result.liveness_result?.frames_processed ?? 'N/A'}</Typography></CardContent></Card>}
              </Stack>
            </CardContent>
          </Card>
        </Grid>
      </Grid>
    </Box>
  );
};

export default AttackSimulationPage;
