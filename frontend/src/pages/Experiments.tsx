import React, { useState } from 'react';
import {
  Box,
  Button,
  Card,
  CardContent,
  Divider,
  FormControl,
  FormControlLabel,
  Grid,
  InputLabel,
  MenuItem,
  Radio,
  RadioGroup,
  Select,
  SelectChangeEvent,
  Slider,
  Stack,
  Typography,
} from '@mui/material';
import { PlayArrow, Save } from '@mui/icons-material';
import { datasetAPI, experimentsAPI } from '../services/api';
import { useExperiment } from '../context/ExperimentContext';

const formatCount = (value: number | undefined) =>
  value === undefined ? '...' : value.toLocaleString();

const ExperimentsPage: React.FC = () => {
  const { state, updateState, startNewExperiment } = useExperiment();
  const [dataset, setDataset] = useState('research_dataset');
  const [videoType, setVideoType] = useState('both');
  const [deviceProfile, setDeviceProfile] = useState('low');
  const [lighting, setLighting] = useState('optimal');
  const [maxVideos, setMaxVideos] = useState<number>(30);
  const [resolution, setResolution] = useState<number>(40);
  const [frameRate, setFrameRate] = useState<number>(30);
  const [compression, setCompression] = useState<number>(80);
  const [sensorNoise, setSensorNoise] = useState<number>(60);
  const [datasetInfo, setDatasetInfo] = useState<any>(null);

  React.useEffect(() => {
    datasetAPI.info().then((response) => setDatasetInfo(response.data.data)).catch(() => setDatasetInfo(null));
  }, []);

  const handleProfileChange = (e: SelectChangeEvent) => {
    const profile = e.target.value as string;
    setDeviceProfile(profile);

    if (profile === 'low') {
      setResolution(30); setFrameRate(15); setCompression(85); setSensorNoise(80);
    } else if (profile === 'mid') {
      setResolution(60); setFrameRate(24); setCompression(50); setSensorNoise(40);
    } else if (profile === 'high') {
      setResolution(100); setFrameRate(60); setCompression(10); setSensorNoise(10);
    }
  };

  const createExperiment = async () => {
    startNewExperiment();
    try {
      const validDeviceProfile = ['high', 'mid', 'low'].includes(deviceProfile) ? deviceProfile : 'mid';
      const response = await experimentsAPI.run({
        config: {
          class: videoType === 'genuine' ? 'REAL' : videoType === 'ai' ? 'FAKE' : 'BOTH',
          device: validDeviceProfile,
          lighting,
          max_videos: maxVideos,
          threshold: 0.5,
        },
      });
      updateState({ experimentId: response.data.experiment_id, status: 'RUNNING' });
    } catch {
      updateState({ status: 'READY' });
    }
  };

  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">Experiment Setup</h1>
          <p className="page-subtitle">Configure the next evaluation batch across device, lighting, and class conditions.</p>
        </div>
        <Button variant="contained" color="primary" onClick={createExperiment} sx={{ px: 2.5, py: 1.1, borderRadius: 10 }}>
          Run Experiment
        </Button>
      </header>

      <section className="panel">
        <div className="section-header">
          <div>
            <div className="section-kicker">Benchmark</div>
            <h3 className="section-title">Configuration</h3>
          </div>
        </div>

        <Grid container spacing={4}>
          <Grid item xs={12} md={6}>
            <Stack spacing={3}>
              <Box>
                <Typography variant="subtitle2" color="text.secondary" gutterBottom>
                  Dataset
                </Typography>
                <FormControl fullWidth>
                  <InputLabel>Select dataset</InputLabel>
                  <Select value={dataset} label="Select dataset" onChange={(e) => setDataset(e.target.value)}>
                    <MenuItem value="research_dataset">{datasetInfo?.name || 'FaceForensics++'} ({formatCount(datasetInfo?.video_counts?.total)} videos)</MenuItem>
                    <MenuItem value="genuine_dataset">Genuine only ({formatCount(datasetInfo?.video_counts?.real)} videos)</MenuItem>
                    <MenuItem value="ai_dataset">AI-generated only ({formatCount(datasetInfo?.video_counts?.fake)} videos)</MenuItem>
                  </Select>
                </FormControl>
              </Box>

              <Box>
                <Typography variant="subtitle2" color="text.secondary" gutterBottom>
                  Video class
                </Typography>
                <RadioGroup value={videoType} onChange={(e) => setVideoType(e.target.value)} row>
                  <FormControlLabel value="genuine" control={<Radio color="success" />} label="Genuine" />
                  <FormControlLabel value="ai" control={<Radio color="error" />} label="AI-generated" />
                  <FormControlLabel value="both" control={<Radio color="primary" />} label="Both" />
                </RadioGroup>
              </Box>

              <Box>
                <Typography variant="subtitle2" color="text.secondary" gutterBottom>
                  Device profile
                </Typography>
                <FormControl fullWidth>
                  <InputLabel>Select profile</InputLabel>
                  <Select value={deviceProfile} label="Select profile" onChange={handleProfileChange}>
                    <MenuItem value="low">Low-resource</MenuItem>
                    <MenuItem value="mid">Mid-resource</MenuItem>
                    <MenuItem value="high">High-resource</MenuItem>
                    <MenuItem value="custom">Custom</MenuItem>
                  </Select>
                </FormControl>
              </Box>

              <Box>
                <Typography variant="subtitle2" color="text.secondary" gutterBottom>
                  Lighting condition
                </Typography>
                <FormControl fullWidth>
                  <InputLabel>Select lighting</InputLabel>
                  <Select value={lighting} label="Select lighting" onChange={(e) => setLighting(e.target.value)}>
                    <MenuItem value="optimal">Optimal</MenuItem>
                    <MenuItem value="moderate">Moderate</MenuItem>
                    <MenuItem value="poor">Poor</MenuItem>
                  </Select>
                </FormControl>
              </Box>
            </Stack>
          </Grid>

          <Grid item xs={12} md={6}>
            <Stack spacing={3}>
              <Box>
                <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
                  <Typography>Resolution penalty</Typography>
                  <span className="mono muted">{resolution}%</span>
                </Box>
                <Slider value={resolution} onChange={(_, value) => { setResolution(value as number); setDeviceProfile('custom'); }} />
              </Box>

              <Box>
                <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
                  <Typography>Frame rate</Typography>
                  <span className="mono muted">{frameRate} FPS</span>
                </Box>
                <Slider min={5} max={60} value={frameRate} onChange={(_, value) => { setFrameRate(value as number); setDeviceProfile('custom'); }} />
              </Box>

              <Box>
                <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
                  <Typography>Compression artifacts</Typography>
                  <span className="mono muted">{compression}%</span>
                </Box>
                <Slider value={compression} onChange={(_, value) => { setCompression(value as number); setDeviceProfile('custom'); }} />
              </Box>

              <Box>
                <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
                  <Typography>Sensor noise</Typography>
                  <span className="mono muted">{sensorNoise}%</span>
                </Box>
                <Slider value={sensorNoise} onChange={(_, value) => { setSensorNoise(value as number); setDeviceProfile('custom'); }} />
              </Box>
            </Stack>
          </Grid>
        </Grid>

        <Divider sx={{ my: 3 }} />

        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 2, flexWrap: 'wrap' }}>
          <Typography variant="body2" color="text.secondary">
            Dataset: {datasetInfo?.name || 'FaceForensics++'} · {formatCount(datasetInfo?.video_counts?.total)} videos total
          </Typography>
          <Stack direction="row" spacing={2}>
            <Button variant="outlined" startIcon={<Save />} color="inherit">
              Save presets
            </Button>
            <Button variant="contained" startIcon={<PlayArrow />} onClick={createExperiment}>
              Create experiment
            </Button>
          </Stack>
        </Box>
      </section>
    </Box>
  );
};

export default ExperimentsPage;
