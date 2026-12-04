import React, { useState } from 'react';
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Checkbox,
  Divider,
  FormControl,
  FormControlLabel,
  FormGroup,
  Grid,
  InputLabel,
  MenuItem,
  Radio,
  RadioGroup,
  Select,
  SelectChangeEvent,
  Slider,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import { PlayArrow } from '@mui/icons-material';
import {
  datasetAPI,
  experimentBatchesAPI,
  experimentsAPI,
  ExperimentBatchDesign,
} from '../services/api';
import { useExperiment } from '../context/ExperimentContext';

const formatCount = (value: number | undefined) =>
  value === undefined ? '...' : value.toLocaleString();

const getApiErrorMessage = (error: unknown, fallback: string) => {
  if (typeof error === 'object' && error !== null && 'response' in error) {
    const response = (error as { response?: { data?: { error?: string } } }).response;
    if (response?.data?.error) return response.data.error;
  }
  return fallback;
};

const ExperimentsPage: React.FC = () => {
  const { state, updateState, startNewExperiment } = useExperiment();
  const [dataset, setDataset] = useState('research_dataset');
  const [videoType, setVideoType] = useState<'REAL' | 'FAKE' | 'BOTH'>('BOTH');
  const [deviceProfile, setDeviceProfile] = useState('low');
  const [lighting, setLighting] = useState('normal');
  const [maxVideos, setMaxVideos] = useState<number>(30);
  const [randomSeed, setRandomSeed] = useState<number>(42);
  const [balanceMode, setBalanceMode] = useState<'balanced' | 'natural'>('balanced');
  const [manipulationTypes, setManipulationTypes] = useState<string[]>([]);
  const [resolution, setResolution] = useState<number>(40);
  const [frameRate, setFrameRate] = useState<number>(15);
  const [compression, setCompression] = useState<number>(50);
  const [sensorNoise, setSensorNoise] = useState<number>(80);
  const [deviceProfiles, setDeviceProfiles] = useState<Record<string, any>>({});
  const [lightingProfiles, setLightingProfiles] = useState<Record<string, any>>({});
  const [datasetInfo, setDatasetInfo] = useState<any>(null);
  const [selectionPreview, setSelectionPreview] = useState<any>(null);
  const [detectorConfigurations, setDetectorConfigurations] = useState<any[]>([]);
  const [detectorConfigurationError, setDetectorConfigurationError] = useState('');
  const [detectorConfigName, setDetectorConfigName] = useState('CHROM-default');
  const [previewError, setPreviewError] = useState('');
  const [previewLoading, setPreviewLoading] = useState(false);
  const [runError, setRunError] = useState('');
  const [batchDevices, setBatchDevices] = useState<string[]>(['low', 'mid', 'high']);
  const [batchLightings, setBatchLightings] = useState<string[]>(['normal', 'dim', 'bright']);
  const [batchDetectors, setBatchDetectors] = useState<string[]>(['CHROM-default']);
  const [batchPreview, setBatchPreview] = useState<any>(null);
  const [batchPreviewKey, setBatchPreviewKey] = useState('');
  const [batchId, setBatchId] = useState('');
  const [batchStatus, setBatchStatus] = useState<any>(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchError, setBatchError] = useState('');

  const selectionConfig = React.useMemo(() => {
    const effectiveClass = dataset === 'genuine_dataset'
      ? 'REAL'
      : dataset === 'ai_dataset'
        ? 'FAKE'
        : videoType;
    return {
      class: effectiveClass as 'REAL' | 'FAKE' | 'BOTH',
      dataset: dataset as 'research_dataset' | 'genuine_dataset' | 'ai_dataset',
      max_videos: maxVideos,
      random_seed: randomSeed,
      balance_mode: balanceMode,
      manipulation_types: manipulationTypes,
    };
  }, [dataset, videoType, maxVideos, randomSeed, balanceMode, manipulationTypes]);

  const batchDesign = React.useMemo<ExperimentBatchDesign>(() => ({
    ...selectionConfig,
    device_profiles: batchDevices,
    lighting_conditions: batchLightings,
    detector_configurations: batchDetectors,
  }), [selectionConfig, batchDevices, batchLightings, batchDetectors]);
  const batchDesignKey = JSON.stringify(batchDesign);

  React.useEffect(() => {
    datasetAPI.info().then((response) => setDatasetInfo(response.data.data)).catch(() => setDatasetInfo(null));
  }, []);

  React.useEffect(() => {
    experimentsAPI.configurations()
      .then((response) => {
        const configurations = response.data.data?.detector_configurations;
        if (!Array.isArray(configurations) || !configurations.some((item) => item.name === 'CHROM-default')) {
          throw new Error('The backend did not return the named detector configurations.');
        }
        const deviceDefinitions = response.data.data?.device_profiles || {};
        const lightingDefinitions = response.data.data?.lighting_profiles || {};
        setDeviceProfiles(deviceDefinitions);
        setLightingProfiles(lightingDefinitions);
        const lowParams = deviceDefinitions.low?.params;
        if (lowParams) {
          setResolution(Math.round(lowParams.resolution_scale * 100));
          setFrameRate(lowParams.fps);
          setCompression(100 - lowParams.compression_quality);
          setSensorNoise(Math.round(lowParams.noise_level * 800));
        }
        setDetectorConfigurations(configurations);
        setDetectorConfigurationError('');
      })
      .catch((error: unknown) => {
        setDetectorConfigurations([]);
        setDetectorConfigurationError(getApiErrorMessage(
          error,
          error instanceof Error ? error.message : 'Could not load detector configurations.',
        ));
      });
  }, []);

  React.useEffect(() => {
    let active = true;
    const timer = window.setTimeout(() => {
      setPreviewLoading(true);
      setPreviewError('');
      experimentsAPI.previewSelection(selectionConfig)
        .then((response) => {
          if (active) setSelectionPreview(response.data.data);
        })
        .catch((error: unknown) => {
          if (active) {
            setSelectionPreview(null);
            setPreviewError(getApiErrorMessage(error, 'Could not preview the selected sample.'));
          }
        })
        .finally(() => {
          if (active) setPreviewLoading(false);
        });
    }, 250);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [selectionConfig]);

  React.useEffect(() => {
    if (!batchId) return undefined;
    let active = true;
    let timer: number | undefined;
    const pollStatus = async () => {
      try {
        const response = await experimentBatchesAPI.status(batchId);
        if (!active) return;
        const status = response.data.data;
        setBatchStatus(status);
        if (
          timer !== undefined
          && ['completed', 'failed', 'cancelled', 'interrupted'].includes(status.status)
        ) {
          window.clearInterval(timer);
        }
      } catch (error: unknown) {
        if (active) {
          setBatchError(getApiErrorMessage(error, 'Could not load batch status.'));
        }
      }
    };
    pollStatus();
    timer = window.setInterval(pollStatus, 2000);
    return () => {
      active = false;
      if (timer !== undefined) window.clearInterval(timer);
    };
  }, [batchId]);

  const previewBatch = async () => {
    setBatchLoading(true);
    setBatchError('');
    setBatchPreview(null);
    try {
      const response = await experimentBatchesAPI.preview(batchDesign);
      setBatchPreview(response.data.data);
      setBatchPreviewKey(batchDesignKey);
    } catch (error: unknown) {
      setBatchError(getApiErrorMessage(error, 'Could not preview the factorial batch.'));
    } finally {
      setBatchLoading(false);
    }
  };

  const createBatch = async () => {
    if (batchPreviewKey !== batchDesignKey) {
      setBatchError('Preview the current batch design before starting it.');
      return;
    }
    setBatchLoading(true);
    setBatchError('');
    try {
      const response = await experimentBatchesAPI.create(batchDesign);
      setBatchStatus(response.data.data);
      setBatchId(response.data.data.batch_id);
    } catch (error: unknown) {
      setBatchError(getApiErrorMessage(error, 'Could not create the factorial batch.'));
    } finally {
      setBatchLoading(false);
    }
  };

  const cancelBatch = async () => {
    if (!batchId) return;
    setBatchLoading(true);
    setBatchError('');
    try {
      const response = await experimentBatchesAPI.cancel(batchId);
      setBatchStatus(response.data.data);
    } catch (error: unknown) {
      setBatchError(getApiErrorMessage(error, 'Could not cancel the batch.'));
    } finally {
      setBatchLoading(false);
    }
  };

  const toggleManipulationType = (type: string) => {
    const availableTypes: string[] = datasetInfo?.manipulation_types || [];
    setManipulationTypes((current) => {
      const selected = current.length === 0 ? [...availableTypes] : current;
      const next = selected.includes(type)
        ? selected.filter((item) => item !== type)
        : [...selected, type];
      return next.length === availableTypes.length ? [] : next;
    });
  };

  const handleProfileChange = (e: SelectChangeEvent) => {
    const profile = e.target.value as string;
    setDeviceProfile(profile);
    const params = deviceProfiles[profile]?.params;
    if (params) {
      setResolution(Math.round(params.resolution_scale * 100));
      setFrameRate(params.fps);
      setCompression(100 - params.compression_quality);
      setSensorNoise(Math.round(params.noise_level * 800));
    }
  };

  const createExperiment = async () => {
    setRunError('');
    startNewExperiment();
    try {
      const response = await experimentsAPI.run({
        config: {
          ...selectionConfig,
          device: deviceProfile,
          ...(deviceProfile === 'custom' ? {
            device_custom_params: {
              resolution_scale: resolution / 100,
              fps: frameRate,
              compression_quality: 100 - compression,
              noise_level: sensorNoise / 800,
            },
          } : {}),
          lighting,
          detector_config_name: detectorConfigName,
        },
      });
      updateState({ experimentId: response.data.experiment_id, status: 'RUNNING' });
    } catch (error: unknown) {
      updateState({ status: 'READY' });
      setRunError(getApiErrorMessage(error, 'Could not start the experiment.'));
    }
  };

  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">Experiment Setup</h1>
          <p className="page-subtitle">Configure the next evaluation batch across device, lighting, and class conditions.</p>
        </div>
        <Button variant="contained" color="primary" onClick={createExperiment} disabled={previewLoading || !selectionPreview?.total_selected || detectorConfigurations.length === 0} sx={{ px: 2.5, py: 1.1, borderRadius: 10 }}>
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
                    <MenuItem value="ai_dataset">FAKE / manipulated only ({formatCount(datasetInfo?.video_counts?.fake)} videos)</MenuItem>
                  </Select>
                </FormControl>
              </Box>

              <Box>
                <Typography variant="subtitle2" color="text.secondary" gutterBottom>
                  Video class
                </Typography>
                <RadioGroup value={videoType} onChange={(e) => setVideoType(e.target.value as 'REAL' | 'FAKE' | 'BOTH')} row>
                  <FormControlLabel disabled={dataset !== 'research_dataset'} value="REAL" control={<Radio color="success" />} label="Genuine" />
                  <FormControlLabel disabled={dataset !== 'research_dataset'} value="FAKE" control={<Radio color="error" />} label="FAKE / manipulated" />
                  <FormControlLabel disabled={dataset !== 'research_dataset'} value="BOTH" control={<Radio color="primary" />} label="Both" />
                </RadioGroup>
              </Box>

              <Box>
                <Typography variant="subtitle2" color="text.secondary" gutterBottom>
                  Sample size and reproducibility
                </Typography>
                <Stack spacing={2}>
                  <Box>
                    <Typography variant="body2">Maximum videos: {maxVideos}</Typography>
                    <Slider
                      min={1}
                      max={Math.max(1, datasetInfo?.video_counts?.total || 400)}
                      value={maxVideos}
                      onChange={(_, value) => setMaxVideos(value as number)}
                    />
                  </Box>
                  <TextField
                    label="Random seed"
                    type="number"
                    size="small"
                    value={randomSeed}
                    onChange={(event) => setRandomSeed(Number(event.target.value))}
                  />
                  <FormControl fullWidth>
                    <InputLabel>Class sampling</InputLabel>
                    <Select
                      value={balanceMode}
                      label="Class sampling"
                      onChange={(event) => setBalanceMode(event.target.value as 'balanced' | 'natural')}
                    >
                      <MenuItem value="balanced">Balanced REAL and FAKE</MenuItem>
                      <MenuItem value="natural">Preserve available class ratio</MenuItem>
                    </Select>
                  </FormControl>
                </Stack>
              </Box>

              <Box>
                <Typography variant="subtitle2" color="text.secondary" gutterBottom>
                  FAKE manipulation categories
                </Typography>
                {datasetInfo?.manipulation_types?.length ? (
                  <FormGroup>
                    {datasetInfo.manipulation_types.map((type: string) => (
                      <FormControlLabel
                        key={type}
                        control={
                          <Checkbox
                            checked={manipulationTypes.length === 0 || manipulationTypes.includes(type)}
                            onChange={() => toggleManipulationType(type)}
                          />
                        }
                        label={type}
                      />
                    ))}
                  </FormGroup>
                ) : (
                  <Typography variant="body2" color="text.secondary">No indexed manipulation categories.</Typography>
                )}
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
                    {Object.entries(lightingProfiles).map(([name, profile]: [string, any]) => (
                      <MenuItem key={name} value={name}>{profile.name || name}</MenuItem>
                    ))}
                  </Select>
                </FormControl>
              </Box>

              <Box>
                <Typography variant="subtitle2" color="text.secondary" gutterBottom>
                  rPPG detector configuration
                </Typography>
                <FormControl fullWidth disabled={detectorConfigurations.length === 0}>
                  <InputLabel>Detector configuration</InputLabel>
                  <Select
                    value={detectorConfigName}
                    label="Detector configuration"
                    onChange={(event) => setDetectorConfigName(event.target.value)}
                  >
                    {detectorConfigurations.map((configuration) => (
                      <MenuItem key={configuration.name} value={configuration.name}>
                        {configuration.name}
                      </MenuItem>
                    ))}
                  </Select>
                </FormControl>
              </Box>
            </Stack>
          </Grid>

          <Grid item xs={12} md={6}>
            <Stack spacing={3}>
              <Box>
                <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
                  <Typography>Resolution scale</Typography>
                  <span className="mono muted">{resolution}%</span>
                </Box>
                <Slider min={25} max={100} value={resolution} onChange={(_, value) => { setResolution(value as number); setDeviceProfile('custom'); }} />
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
                <Slider min={0} max={90} value={compression} onChange={(_, value) => { setCompression(value as number); setDeviceProfile('custom'); }} />
              </Box>

              <Box>
                <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
                  <Typography>Sensor noise</Typography>
                  <span className="mono muted">{(sensorNoise / 800).toFixed(3)}</span>
                </Box>
                <Slider min={0} max={160} value={sensorNoise} onChange={(_, value) => { setSensorNoise(value as number); setDeviceProfile('custom'); }} />
              </Box>
            </Stack>
          </Grid>
        </Grid>

        <Divider sx={{ my: 3 }} />

        <Box sx={{ mb: 3 }}>
          <Typography variant="subtitle2" gutterBottom>Selection preview</Typography>
          <Typography variant="body2" color="text.secondary">
            The fixed seed and exact selected video IDs are saved with the experiment configuration.
          </Typography>
          {previewLoading && <Typography variant="body2">Updating sample preview...</Typography>}
          {previewError && <Alert severity="error" sx={{ mt: 1 }}>{previewError}</Alert>}
          {detectorConfigurationError && <Alert severity="error" sx={{ mt: 1 }}>{detectorConfigurationError}</Alert>}
          {selectionPreview && (
            <Typography variant="body2" sx={{ mt: 1 }}>
              Selected {selectionPreview.total_selected} of up to {maxVideos}:&nbsp;
              {selectionPreview.class_counts.REAL} REAL, {selectionPreview.class_counts.FAKE} FAKE.
              {Object.entries(selectionPreview.manipulation_type_counts).map(([type, count]) => (
                <React.Fragment key={type}> {type}: {count as number}.</React.Fragment>
              ))}
            </Typography>
          )}
          {runError && <Alert severity="error" sx={{ mt: 1 }}>{runError}</Alert>}
        </Box>

        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 2, flexWrap: 'wrap' }}>
          <Typography variant="body2" color="text.secondary">
            Dataset: {datasetInfo?.name || 'FaceForensics++'} · {formatCount(datasetInfo?.video_counts?.total)} videos total
          </Typography>
          <Stack direction="row" spacing={2}>
            <Button variant="contained" startIcon={<PlayArrow />} onClick={createExperiment} disabled={previewLoading || !selectionPreview?.total_selected || detectorConfigurations.length === 0}>
              Create experiment
            </Button>
          </Stack>
        </Box>
      </section>

      <Card sx={{ mt: 4 }} className="panel">
        <CardContent>
          <Typography variant="h6" gutterBottom>Paired factorial experiment batch</Typography>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 3 }}>
            Every condition uses the same seeded video sample. Each child experiment is reviewed independently before pooled analysis.
          </Typography>
          <Grid container spacing={3}>
            {[
              {
                label: 'Device profiles',
                values: batchDevices,
                options: deviceProfiles,
                onChange: setBatchDevices,
              },
              {
                label: 'Lighting conditions',
                values: batchLightings,
                options: lightingProfiles,
                onChange: setBatchLightings,
              },
              {
                label: 'Detector configurations',
                values: batchDetectors,
                options: Object.fromEntries(
                  detectorConfigurations.map((item) => [item.name, { name: item.name }]),
                ),
                onChange: setBatchDetectors,
              },
            ].map(({ label, values, options, onChange }) => (
              <Grid item xs={12} md={4} key={label}>
                <FormControl fullWidth>
                  <InputLabel>{label}</InputLabel>
                  <Select
                    multiple
                    value={values}
                    label={label}
                    onChange={(event) => {
                      const next = event.target.value;
                      onChange(typeof next === 'string' ? next.split(',') : next);
                    }}
                    renderValue={(selected) => selected.join(', ')}
                  >
                    {Object.entries(options).map(([name, definition]: [string, any]) => (
                      <MenuItem key={name} value={name}>
                        <Checkbox checked={values.includes(name)} />
                        {definition.name || name}
                      </MenuItem>
                    ))}
                  </Select>
                </FormControl>
              </Grid>
            ))}
          </Grid>
          {batchError && <Alert severity="error" sx={{ mt: 2 }}>{batchError}</Alert>}
          {batchPreview && (
            <Alert severity="info" sx={{ mt: 2 }}>
              {batchPreview.child_count} child runs × {batchPreview.selected_video_count} selected videos
              {' '}= {batchPreview.total_video_runs} video-condition runs; estimated&nbsp;
              {Math.ceil(batchPreview.estimated_duration_seconds / 60)} minutes.
              {' '}{batchPreview.estimate_basis}
              {' '}Sample: {batchPreview.design.selection.class_counts.REAL} REAL and&nbsp;
              {batchPreview.design.selection.class_counts.FAKE} FAKE.
            </Alert>
          )}
          {batchStatus && (
            <Box sx={{ mt: 2 }}>
              <Typography variant="body2">
                Batch {batchStatus.batch_id}: <strong>{batchStatus.status}</strong>
              </Typography>
              {batchStatus.children?.map((child: any) => (
                <Typography variant="caption" display="block" key={child.experiment_id}>
                  {child.experiment_id} · {child.condition.device_profile} /&nbsp;
                  {child.condition.lighting_condition} / {child.condition.detector_configuration}
                  {' '}— {child.status}
                </Typography>
              ))}
            </Box>
          )}
          <Stack direction="row" spacing={2} sx={{ mt: 3 }} flexWrap="wrap">
            <Button
              variant="outlined"
              onClick={previewBatch}
              disabled={batchLoading || batchDevices.length === 0 || batchLightings.length === 0 || batchDetectors.length === 0}
            >
              {batchLoading ? 'Working...' : 'Preview batch'}
            </Button>
            <Button
              variant="contained"
              onClick={createBatch}
              disabled={batchLoading || batchPreviewKey !== batchDesignKey || Boolean(batchStatus && !['completed', 'failed', 'cancelled', 'interrupted'].includes(batchStatus.status))}
            >
              Start batch
            </Button>
            <Button
              color="warning"
              onClick={cancelBatch}
              disabled={batchLoading || !batchId || !batchStatus || ['completed', 'failed', 'cancelled', 'interrupted'].includes(batchStatus.status)}
            >
              Cancel batch
            </Button>
            {batchId && <Button href="/results">Open batch results</Button>}
          </Stack>
        </CardContent>
      </Card>
    </Box>
  );
};

export default ExperimentsPage;
