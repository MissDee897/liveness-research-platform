import React, { useEffect, useState } from 'react';
import axios from 'axios';
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  CircularProgress,
  FormControl,
  Grid,
  InputLabel,
  MenuItem,
  Paper,
  Select,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from '@mui/material';
import { ArrowDownward, Security } from '@mui/icons-material';
import { FrameworkAssumptions, frameworkAPI } from '../services/api';

interface FrameworkRule {
  source_name_match: boolean | 'either';
  rppg_outcome: string;
  secondary_verification: string;
  final_decision: string;
}

interface FrameworkEvidence {
  experiments: Array<{ id: string; config: Record<string, unknown> }>;
  batches: Array<{ id: string; status: string; child_count: number }>;
  has_evidence: boolean;
  rule_table: FrameworkRule[];
  default_assumptions: FrameworkAssumptions;
}

interface FrameworkConditionResult {
  condition_id: string;
  baseline_counts: {
    fake_bypass_rppg: number;
    fake_inconclusive_rppg: number;
    fake_errors: number;
    real_inconclusive_rppg: number;
    real_errors: number;
    unsupported_rows: number;
  };
  scenario_counts: {
    fake_bypass_rejected_after_step_up_expected: number;
    fake_bypass_stepped_up_expected: number;
    fake_bypass_accepted_after_source_check_expected: number;
    real_unnecessarily_stepped_up_expected: number;
    real_inconclusive_or_error_routed_to_step_up: number;
  };
}

interface FrameworkWhatIf {
  analysis_type: string;
  assumptions: FrameworkAssumptions & Record<string, unknown>;
  conditions: FrameworkConditionResult[];
  notes: string[];
}

const errorMessage = (error: unknown): string => {
  if (axios.isAxiosError(error)) {
    return error.response?.data?.error || error.message;
  }
  return error instanceof Error ? error.message : 'Framework analysis failed.';
};

const FrameworkPage: React.FC = () => {
  const [evidence, setEvidence] = useState<FrameworkEvidence | null>(null);
  const [sourceType, setSourceType] = useState<'experiment' | 'batch'>('experiment');
  const [sourceId, setSourceId] = useState('');
  const [assumptions, setAssumptions] = useState<FrameworkAssumptions>({
    virtual_camera_detection_rate: 0.8,
    virtual_camera_false_positive_rate: 0.05,
    step_up_attack_stop_rate: 0.8,
  });
  const [analysis, setAnalysis] = useState<FrameworkWhatIf | null>(null);
  const [loadingEvidence, setLoadingEvidence] = useState(true);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    frameworkAPI.evidence()
      .then((response) => {
        if (!active) return;
        const data = response.data.data as FrameworkEvidence;
        setEvidence(data);
        setAssumptions(data.default_assumptions);
        if (data.experiments.length > 0) {
          setSourceType('experiment');
          setSourceId(data.experiments[0].id);
        } else if (data.batches.length > 0) {
          setSourceType('batch');
          setSourceId(data.batches[0].id);
        } else {
          setSourceId('');
        }
      })
      .catch((requestError: unknown) => {
        if (active) setError(errorMessage(requestError));
      })
      .finally(() => {
        if (active) setLoadingEvidence(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const sourceOptions = sourceType === 'experiment'
    ? evidence?.experiments.map((experiment) => ({
      id: experiment.id,
      label: `${experiment.id} - ${String(experiment.config.device || 'device unknown')} / ${String(experiment.config.lighting || 'lighting unknown')}`,
    })) || []
    : evidence?.batches.map((batch) => ({
      id: batch.id,
      label: `${batch.id} - ${batch.child_count} approved conditions`,
    })) || [];

  const updateSourceType = (type: 'experiment' | 'batch') => {
    setSourceType(type);
    setSourceId(type === 'experiment'
      ? evidence?.experiments[0]?.id || ''
      : evidence?.batches[0]?.id || '');
    setAnalysis(null);
    setError('');
  };

  const updateAssumption = (name: keyof FrameworkAssumptions, value: string) => {
    setAssumptions((current) => ({ ...current, [name]: Number(value) }));
    setAnalysis(null);
  };

  const runWhatIf = async () => {
    if (!sourceId) return;
    setAnalyzing(true);
    setError('');
    try {
      const request = sourceType === 'experiment'
        ? { experiment_id: sourceId, assumptions }
        : { batch_id: sourceId, assumptions };
      const response = await frameworkAPI.whatIf(request);
      setAnalysis(response.data.data as FrameworkWhatIf);
    } catch (requestError: unknown) {
      setError(errorMessage(requestError));
      setAnalysis(null);
    } finally {
      setAnalyzing(false);
    }
  };

  const ruleLabel = (match: FrameworkRule['source_name_match']) => (
    match === 'either' ? 'Either' : match ? 'Name match' : 'No name match'
  );

  const numberInput = (
    name: keyof FrameworkAssumptions,
    label: string,
    value: number,
    disabled = false,
  ) => (
    <TextField
      fullWidth
      type="number"
      label={label}
      value={value}
      disabled={disabled}
      onChange={(event) => updateAssumption(name, event.target.value)}
      inputProps={{ min: 0, max: 1, step: 0.05 }}
      helperText="Scenario assumption (0-1), not a measured rate"
    />
  );

  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">Conceptual Defence Framework</h1>
          <p className="page-subtitle">
            Conceptual framework - not a production banking system
          </p>
        </div>
      </header>

      <Stack spacing={3}>
        <Alert severity="info">
          The rPPG detector reports LIVE, INCONCLUSIVE, or ERROR; it never
          independently detects FAKE. A camera-name match is not proof of
          provenance, and the secondary-verification layer is a stub only.
        </Alert>

        <Card className="panel">
          <CardContent>
            <Typography variant="h6" gutterBottom>
              <Security color="primary" sx={{ verticalAlign: 'middle', mr: 1 }} />
              Three-layer flow
            </Typography>
            <Grid container spacing={2} alignItems="stretch">
              {[
                ['Video input', 'Recorded dataset video'],
                ['Layer 1: source check', 'Friendly-name match only; not provenance proof'],
                ['Layer 2: passive rPPG', 'LIVE / INCONCLUSIVE / ERROR; no FAKE outcome'],
                ['Layer 3: secondary step-up', 'Stub: represents an additional factor required'],
                ['Final decision', 'ACCEPT / STEP_UP / REJECT (scenario rule)'],
              ].map(([title, detail], index) => (
                <Grid item xs={12} key={title}>
                  <Paper variant="outlined" sx={{ p: 2, textAlign: 'center' }}>
                    <Typography fontWeight={700}>{title}</Typography>
                    <Typography variant="body2" color="text.secondary">
                      {detail}
                    </Typography>
                  </Paper>
                  {index < 4 && (
                    <Box sx={{ display: 'flex', justifyContent: 'center', py: 0.5 }}>
                      <ArrowDownward color="primary" />
                    </Box>
                  )}
                </Grid>
              ))}
            </Grid>
          </CardContent>
        </Card>

        <Card className="panel">
          <CardContent>
            <Typography variant="h6" gutterBottom>Decision rule table</Typography>
            {evidence?.rule_table?.length ? (
              <Table size="small">
                <TableHead>
                  <TableRow>
                    <TableCell>Source-name check</TableCell>
                    <TableCell>rPPG outcome</TableCell>
                    <TableCell>Secondary verification</TableCell>
                    <TableCell>Final decision</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {evidence.rule_table.map((rule, index) => (
                    <TableRow key={`${rule.rppg_outcome}-${index}`}>
                      <TableCell>{ruleLabel(rule.source_name_match)}</TableCell>
                      <TableCell>{rule.rppg_outcome}</TableCell>
                      <TableCell>{rule.secondary_verification}</TableCell>
                      <TableCell>{rule.final_decision}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            ) : (
              <Typography color="text.secondary">Loading rules...</Typography>
            )}
          </CardContent>
        </Card>

        <Card className="panel">
          <CardContent>
            <Typography variant="h6" gutterBottom>Visible scenario assumptions</Typography>
            <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
              File-based runs have no verified camera friendly name. These
              adjustable values are assumptions, not observed measurements.
              They remain visible when there is no approved evidence.
            </Typography>
            <Grid container spacing={2}>
              <Grid item xs={12} md={4}>
                {numberInput(
                  'virtual_camera_detection_rate',
                  'Assumed source detection rate (FAKE bypass)',
                  assumptions.virtual_camera_detection_rate,
                  !evidence?.has_evidence,
                )}
              </Grid>
              <Grid item xs={12} md={4}>
                {numberInput(
                  'virtual_camera_false_positive_rate',
                  'Assumed source false-positive rate (REAL LIVE)',
                  assumptions.virtual_camera_false_positive_rate,
                  !evidence?.has_evidence,
                )}
              </Grid>
              <Grid item xs={12} md={4}>
                {numberInput(
                  'step_up_attack_stop_rate',
                  'Assumed attacker stop rate at step-up',
                  assumptions.step_up_attack_stop_rate,
                  !evidence?.has_evidence,
                )}
              </Grid>
            </Grid>
          </CardContent>
        </Card>

        {loadingEvidence ? (
          <Box sx={{ display: 'flex', justifyContent: 'center', p: 3 }}>
            <CircularProgress size={28} />
          </Box>
        ) : !evidence?.has_evidence ? (
          error
            ? <Alert severity="error">{error}</Alert>
            : <Alert severity="info">no evidence yet</Alert>
        ) : (
          <>
            <Card className="panel">
              <CardContent>
                <Typography variant="h6" gutterBottom>Approved evidence what-if</Typography>
                <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
                  Results load only after the backend rechecks the existing validity
                  and approval gates. This is scenario analysis, not measured framework
                  performance.
                </Typography>
                <Grid container spacing={2}>
                  <Grid item xs={12} md={3}>
                    <FormControl fullWidth>
                      <InputLabel id="evidence-type-label">Evidence type</InputLabel>
                      <Select
                        labelId="evidence-type-label"
                        value={sourceType}
                        label="Evidence type"
                        onChange={(event) => updateSourceType(event.target.value as 'experiment' | 'batch')}
                      >
                        <MenuItem value="experiment" disabled={!evidence.experiments.length}>
                          Approved experiment
                        </MenuItem>
                        <MenuItem value="batch" disabled={!evidence.batches.length}>
                          Approved batch
                        </MenuItem>
                      </Select>
                    </FormControl>
                  </Grid>
                  <Grid item xs={12} md={9}>
                    <FormControl fullWidth>
                      <InputLabel id="evidence-source-label">Approved evidence</InputLabel>
                      <Select
                        labelId="evidence-source-label"
                        value={sourceId}
                        label="Approved evidence"
                        onChange={(event) => {
                          setSourceId(event.target.value);
                          setAnalysis(null);
                          setError('');
                        }}
                      >
                        {sourceOptions.map((option) => (
                          <MenuItem key={option.id} value={option.id}>{option.label}</MenuItem>
                        ))}
                      </Select>
                    </FormControl>
                  </Grid>

                  <Grid item xs={12}>
                    <Button
                      variant="contained"
                      onClick={runWhatIf}
                      disabled={!sourceId || analyzing}
                    >
                      {analyzing ? 'Analyzing...' : 'Run what-if scenario'}
                    </Button>
                  </Grid>
                </Grid>
              </CardContent>
            </Card>

            {error && <Alert severity="error">{error}</Alert>}

            {analysis && (
              <Card className="panel">
                <CardContent>
                  <Typography variant="h6" gutterBottom>{analysis.analysis_type}</Typography>
                  <Alert severity="warning" sx={{ mb: 2 }}>
                    Assumptions echoed from this scenario: source detection{' '}
                    {analysis.assumptions.virtual_camera_detection_rate}, source
                    false-positive{' '}
                    {analysis.assumptions.virtual_camera_false_positive_rate}, and
                    attacker stop{' '}
                    {analysis.assumptions.step_up_attack_stop_rate}. The step-up
                    remains a stub, not a measured biometric check.
                  </Alert>
                  <Table size="small">
                    <TableHead>
                      <TableRow>
                        <TableCell>Condition</TableCell>
                        <TableCell>FAKE rPPG bypasses</TableCell>
                        <TableCell>Expected rejected</TableCell>
                        <TableCell>Expected stepped up</TableCell>
                        <TableCell>Expected accepted</TableCell>
                        <TableCell>REAL unnecessary step-ups</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {analysis.conditions.map((condition) => (
                        <TableRow key={condition.condition_id}>
                          <TableCell>{condition.condition_id}</TableCell>
                          <TableCell>{condition.baseline_counts.fake_bypass_rppg}</TableCell>
                          <TableCell>
                            {condition.scenario_counts.fake_bypass_rejected_after_step_up_expected}
                          </TableCell>
                          <TableCell>
                            {condition.scenario_counts.fake_bypass_stepped_up_expected}
                          </TableCell>
                          <TableCell>
                            {condition.scenario_counts.fake_bypass_accepted_after_source_check_expected}
                          </TableCell>
                          <TableCell>
                            {condition.scenario_counts.real_unnecessarily_stepped_up_expected}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                  {analysis.conditions.map((condition) => (
                    <Typography
                      key={`${condition.condition_id}-exclusions`}
                      variant="body2"
                      color="text.secondary"
                      sx={{ mt: 1 }}
                    >
                      {condition.condition_id}: FAKE inconclusive{' '}
                      {condition.baseline_counts.fake_inconclusive_rppg}, FAKE ERROR{' '}
                      {condition.baseline_counts.fake_errors}, REAL inconclusive{' '}
                      {condition.baseline_counts.real_inconclusive_rppg}, REAL ERROR{' '}
                      {condition.baseline_counts.real_errors}, unsupported/NULL{' '}
                      {condition.baseline_counts.unsupported_rows}; REAL inconclusive
                      or error rows routed to step-up{' '}
                      {condition.scenario_counts.real_inconclusive_or_error_routed_to_step_up}.
                    </Typography>
                  ))}
                  {analysis.notes.map((note) => (
                    <Typography key={note} variant="body2" color="text.secondary" sx={{ mt: 1 }}>
                      {note}
                    </Typography>
                  ))}
                </CardContent>
              </Card>
            )}
          </>
        )}
      </Stack>
    </Box>
  );
};

export default FrameworkPage;
