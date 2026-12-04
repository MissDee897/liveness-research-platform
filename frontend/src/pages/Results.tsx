import React, { useEffect, useState } from 'react';
import {
  Box, Card, CardContent, Typography, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Paper, Chip, CircularProgress, Alert, Button, FormControl, InputLabel, Select, MenuItem, Stack, TextField, Dialog, DialogActions, DialogContent, DialogTitle
} from '@mui/material';
import { Assessment } from '@mui/icons-material';
import {
  datasetAPI,
  experimentBatchesAPI,
  experimentsAPI,
  api,
  systemAPI,
} from '../services/api';
import ResultsExportButtons from '../components/ResultsExportButtons';

const detectorOutcomeLabel = (row: any) => {
  const outcome = row.detector_outcome || row.prediction;
  return ['LIVE', 'INCONCLUSIVE', 'ERROR'].includes(outcome) ? outcome : 'UNSUPPORTED';
};

const formatBatchRate = (metric: any) => {
  if (!metric || metric.rate == null) return `N/A (${metric?.numerator ?? 0}/${metric?.denominator ?? 0})`;
  const interval = metric.confidence_interval_95_wilson;
  const wilson = interval
    ? `; 95% Wilson ${(interval.lower * 100).toFixed(1)}-${(interval.upper * 100).toFixed(1)}%`
    : '';
  return `${(metric.rate * 100).toFixed(1)}% (${metric.numerator}/${metric.denominator})${wilson}`;
};

const ResultsPage: React.FC = () => {
  const [results, setResults] = useState<any[]>([]);
  const [metrics, setMetrics] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);
  const [datasetInfo, setDatasetInfo] = useState<any>(null);
  const [dateRange, setDateRange] = useState('all');
  const [customAfter, setCustomAfter] = useState('');
  const [customBefore, setCustomBefore] = useState('');
  const [sessionId, setSessionId] = useState('all');
  const [experiments, setExperiments] = useState<any[]>([]);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [reviewDecision, setReviewDecision] = useState<'approved' | 'rejected'>('approved');
  const [reviewer, setReviewer] = useState('');
  const [reviewReason, setReviewReason] = useState('');
  const [batches, setBatches] = useState<any[]>([]);
  const [selectedBatchId, setSelectedBatchId] = useState('');
  const [batchAnalysis, setBatchAnalysis] = useState<any>(null);
  const [batchAnalysisError, setBatchAnalysisError] = useState<string | null>(null);
  const [batchBlockers, setBatchBlockers] = useState<any>(null);
  const [batchAnalysisLoading, setBatchAnalysisLoading] = useState(false);

  const dateParams = () => {
    if (dateRange === 'custom') {
      return {
        created_after: customAfter || undefined,
        created_before: customBefore ? `${customBefore}T23:59:59` : undefined,
      };
    }
    if (dateRange === 'all') return {};
    const days = Number(dateRange);
    const after = new Date();
    after.setDate(after.getDate() - days);
    return { created_after: after.toISOString().slice(0, 10) };
  };

  const selectedExperiment = experiments.find((item) => item.id === sessionId);
  const integrity = selectedExperiment?.integrity;
  const errorHistoryVerifiable =
    integrity?.error_history_available === true
    && integrity?.error_history_valid === true;
  const canApproveSelectedExperiment =
    integrity?.eligible === true
    && selectedExperiment?.review_status !== 'invalid_known_defect';

  const loadResults = async () => {
    const params = { ...dateParams(), ...(sessionId === 'all' ? {} : { experiment_id: sessionId }) };
    const response = await experimentsAPI.results(params);
    const data = response.data.data || [];
    setResults(data);
    const selected = sessionId === 'all' ? null : experiments.find((item) => item.id === sessionId);
    setAnalysisError(null);
    if (selected?.valid_for_analysis) {
      try {
        const stats = await systemAPI.statistics(sessionId);
        const values = stats.data.data;
        setMetrics({
          accuracy: values.accuracy,
          far: values.far,
          frr: values.frr,
        });
      } catch (err: any) {
        setMetrics(null);
        setAnalysisError(err.response?.data?.error || 'Approved statistics could not be loaded.');
      }
    } else {
      setMetrics(null);
    }
  };

  useEffect(() => {
    Promise.all([experimentsAPI.results(), datasetAPI.info(), api.get('/experiments')]).then(([resultsResponse, infoResponse, experimentsResponse]) => {
      setDatasetInfo(infoResponse.data.data);
      const data = resultsResponse.data.data || [];
      setResults(data);
      setExperiments(experimentsResponse.data.data || []);
    }).catch((err) => setError(err.response?.data?.error || 'Unable to load experimental results.')).finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    experimentBatchesAPI.list()
      .then((response) => setBatches(response.data.data || []))
      .catch(() => setBatches([]));
  }, []);

  useEffect(() => {
    if (loading) return;
    loadResults().catch((err) => setError(err.response?.data?.error || 'Unable to load filtered results.'));
  }, [dateRange, customAfter, customBefore, sessionId, experiments]);

  const openReview = (decision: 'approved' | 'rejected') => {
    setReviewDecision(decision);
    setReviewReason('');
    setReviewOpen(true);
  };

  const submitReview = async () => {
    try {
      await experimentsAPI.review(sessionId, {
        decision: reviewDecision,
        reviewer,
        reason: reviewReason,
      });
      setReviewOpen(false);
      setSuccess(`Experiment ${sessionId} review recorded.`);
      const response = await api.get('/experiments');
      setExperiments(response.data.data || []);
    } catch (err: any) {
      setAnalysisError(err.response?.data?.error || 'Unable to record the experiment review.');
    }
  };

  const analyzeBatch = async () => {
    if (!selectedBatchId) return;
    setBatchAnalysisLoading(true);
    setBatchAnalysisError(null);
    setBatchBlockers(null);
    setBatchAnalysis(null);
    try {
      const response = await experimentBatchesAPI.analysis(selectedBatchId);
      setBatchAnalysis(response.data.data);
    } catch (err: any) {
      const payload = err.response?.data;
      setBatchAnalysisError(payload?.error || 'Pooled batch analysis could not be loaded.');
      setBatchBlockers(payload?.data || null);
    } finally {
      setBatchAnalysisLoading(false);
    }
  };

  if (loading) return <Box display="flex" justifyContent="center" py={8}><CircularProgress /></Box>;
  if (error) return <Alert severity="error">{error}</Alert>;
  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">Experimental Results</h1>
          <p className="page-subtitle">Review detailed test logs and statistical evaluation measures (FAR, FRR, Accuracy).</p>
        </div>
      </header>

      {success && <Alert severity="success" sx={{ mb: 2 }} onClose={() => setSuccess(null)}>{success}</Alert>}
      {error && <Alert severity="error" sx={{ mb: 2 }} onClose={() => setError(null)}>{error}</Alert>}

      <Card sx={{ mb: 3 }} className="panel">
        <CardContent>
          <Stack direction={{ xs: 'column', md: 'row' }} spacing={2} alignItems={{ md: 'center' }}>
            <FormControl size="small" sx={{ minWidth: 190 }}>
              <InputLabel>Show results from</InputLabel>
              <Select value={dateRange} label="Show results from" onChange={(event) => setDateRange(event.target.value)}>
                <MenuItem value="0">Today</MenuItem>
                <MenuItem value="7">Last 7 days</MenuItem>
                <MenuItem value="30">Last 30 days</MenuItem>
                <MenuItem value="all">All time</MenuItem>
                <MenuItem value="custom">Custom date range</MenuItem>
              </Select>
            </FormControl>
            {dateRange === 'custom' && <>
              <TextField size="small" type="date" label="From" value={customAfter} onChange={(event) => setCustomAfter(event.target.value)} InputLabelProps={{ shrink: true }} />
              <TextField size="small" type="date" label="To" value={customBefore} onChange={(event) => setCustomBefore(event.target.value)} InputLabelProps={{ shrink: true }} />
            </>}
            <FormControl size="small" sx={{ minWidth: 230 }}>
              <InputLabel>Filter by experiment</InputLabel>
              <Select value={sessionId} label="Filter by experiment" onChange={(event) => setSessionId(event.target.value)}>
                <MenuItem value="all">All experiments</MenuItem>
                {experiments.map((experiment) => (
                  <MenuItem key={experiment.id} value={experiment.id}>
                    {experiment.id} — {experiment.status} — {experiment.review_status}
                  </MenuItem>
                ))}
              </Select>
            </FormControl>
            <Button disabled={!canApproveSelectedExperiment} onClick={() => openReview('approved')}>
              Review for research
            </Button>
            <Button disabled={!selectedExperiment} color="warning" onClick={() => openReview('rejected')}>
              Exclude from research
            </Button>
            {sessionId !== 'all' && (
              <ResultsExportButtons
                targetType="experiment"
                targetId={sessionId}
                disabled={!selectedExperiment?.valid_for_analysis}
              />
            )}
            <Box sx={{ flexGrow: 1 }} />
            {/* <Button variant="outlined" color="error" onClick={clearAllResults}>CLEAR ALL RESULTS</Button> */}
          </Stack>
        </CardContent>
      </Card>

      {sessionId === 'all' ? (
        <Alert severity="info" sx={{ mb: 2 }}>
          Historical results are available for investigation. Statistical results require an explicitly reviewed experiment; runs are not pooled.
        </Alert>
      ) : (
        <Alert severity={selectedExperiment?.valid_for_analysis ? 'success' : 'warning'} sx={{ mb: 2 }}>
          {selectedExperiment?.valid_for_analysis
            ? `Approved for research analysis. Reviewer name recorded as "${selectedExperiment.latest_review?.reviewer || 'not supplied'}" (not authenticated).`
            : `Investigation only — ${selectedExperiment?.invalid_reason || 'this experiment has not been approved for research analysis.'}`}
        </Alert>
      )}
      {sessionId !== 'all' && selectedExperiment && (
        <Alert severity={errorHistoryVerifiable ? 'info' : 'warning'} sx={{ mb: 2 }}>
          {errorHistoryVerifiable
            ? `Processing-error history is available and valid (${integrity.processing_error_count} recorded errors).`
            : 'Processing-error history is unavailable or invalid. Approval is blocked until it can be verified.'}
        </Alert>
      )}
      {analysisError && <Alert severity="error" sx={{ mb: 2 }}>{analysisError}</Alert>}
      {sessionId !== 'all' && (
        <Typography variant="caption" color="text.secondary" display="block" sx={{ mb: 2 }}>
          Statistics summarize the complete selected experiment; date filters affect only the visible result rows.
        </Typography>
      )}

      <div className="stats-grid" style={{ marginBottom: 18 }}>
        <article className="stat-card blue"><div className="stat-head"><span className="stat-label">LIVE outcome agreement</span></div><div className="stat-value">{metrics?.accuracy?.accuracy != null ? `${(metrics.accuracy.accuracy * 100).toFixed(1)}%` : 'N/A'}</div><div className="stat-foot"><span className="muted">LIVE outcomes compared with video labels</span></div></article>
        <article className="stat-card red"><div className="stat-head"><span className="stat-label">Fail-closed FAR</span></div><div className="stat-value">{metrics?.far?.far != null ? `${(metrics.far.far * 100).toFixed(1)}%` : 'N/A'}</div><div className="stat-foot"><span className="muted">INCONCLUSIVE counts as not accepted</span></div></article>
        <article className="stat-card amber"><div className="stat-head"><span className="stat-label">Fail-closed FRR</span></div><div className="stat-value">{metrics?.frr?.frr != null ? `${(metrics.frr.frr * 100).toFixed(1)}%` : 'N/A'}</div><div className="stat-foot"><span className="muted">INCONCLUSIVE counts as not accepted</span></div></article>
        <article className="stat-card green"><div className="stat-head"><span className="stat-label">LIVE detector outcomes</span></div><div className="stat-value">{results.filter((row) => detectorOutcomeLabel(row) === 'LIVE').length}</div><div className="stat-foot"><span className="muted">Detector accepts</span></div></article>
        <article className="stat-card red"><div className="stat-head"><span className="stat-label">FAKE video bypasses</span></div><div className="stat-value">{results.filter((row) => row.attack_outcome === 'BYPASS').length}</div><div className="stat-foot"><span className="muted">FAKE videos with LIVE outcome</span></div></article>
        <article className="stat-card"><div className="stat-head"><span className="stat-label">INCONCLUSIVE</span></div><div className="stat-value">{results.filter((row) => detectorOutcomeLabel(row) === 'INCONCLUSIVE').length}</div><div className="stat-foot"><span className="muted">Separate detector outcome</span></div></article>
        <article className="stat-card red"><div className="stat-head"><span className="stat-label">ERROR</span></div><div className="stat-value">{results.filter((row) => detectorOutcomeLabel(row) === 'ERROR').length}</div><div className="stat-foot"><span className="muted">Excluded from rate denominators</span></div></article>
      </div>

      <Card className="panel">
        <CardContent>
          <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1 }}>
            <Assessment color="primary" /> Test Execution Logs
          </Typography>
          <Typography variant="caption" color="warning.main">STORED EXPERIMENT RESULTS · No demo findings are shown</Typography>

          <TableContainer component={Paper} sx={{ bgcolor: 'transparent', boxShadow: 'none' }}>
            <Table sx={{ minWidth: 650 }}>
              <TableHead>
                <TableRow sx={{ '& th': { borderBottom: '1px solid rgba(255,255,255,0.1)', color: 'text.secondary', fontWeight: 600 } }}>
                  <TableCell>Test ID</TableCell>
                  <TableCell>Device</TableCell>
                  <TableCell>Lighting</TableCell>
                  <TableCell>Video Type</TableCell>
                  <TableCell align="center">Detector outcome</TableCell>
                  <TableCell align="right">Confidence</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {results.length === 0 ? <TableRow><TableCell colSpan={6} align="center">Run an experiment to populate this table.</TableCell></TableRow> : results.map((row, index) => (
                  <TableRow key={`${row.experiment_id}-${row.video_id}-${index}`} sx={{ '& td': { borderBottom: '1px solid rgba(255,255,255,0.05)' }, '&:last-child td': { border: 0 } }}>
                    <TableCell sx={{ fontFamily: 'monospace', color: '#3b82f6' }}>{row.experiment_id || 'N/A'}</TableCell>
                    <TableCell>{row.device_condition || 'N/A'}</TableCell>
                    <TableCell>{row.lighting_condition || 'N/A'}</TableCell>
                    <TableCell>{row.true_class || 'N/A'}</TableCell>
                    <TableCell align="center"><Chip label={detectorOutcomeLabel(row)} size="small" sx={{ bgcolor: detectorOutcomeLabel(row) === 'LIVE' ? 'rgba(16, 185, 129, 0.1)' : detectorOutcomeLabel(row) === 'ERROR' ? 'rgba(239, 68, 68, 0.1)' : 'rgba(148, 163, 184, 0.14)', color: detectorOutcomeLabel(row) === 'LIVE' ? '#10b981' : detectorOutcomeLabel(row) === 'ERROR' ? '#ef4444' : '#94a3b8', fontWeight: 700, borderRadius: 1 }} /></TableCell>
                    <TableCell align="right" sx={{ fontFamily: 'monospace' }}>{row.confidence != null ? `${(row.confidence * 100).toFixed(1)}%` : 'N/A'}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </CardContent>
      </Card>

      <Card className="panel" sx={{ mt: 3 }}>
        <CardContent>
          <Typography variant="h6" gutterBottom>Paired factorial batch analysis</Typography>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
            Pooled analysis is available only when every child in the same batch is individually complete, valid, and approved.
          </Typography>
          <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2} sx={{ mb: 2 }}>
            <FormControl size="small" sx={{ minWidth: 280 }}>
              <InputLabel>Select experiment batch</InputLabel>
              <Select
                value={selectedBatchId}
                label="Select experiment batch"
                onChange={(event) => {
                  setSelectedBatchId(event.target.value);
                  setBatchAnalysis(null);
                  setBatchAnalysisError(null);
                  setBatchBlockers(null);
                }}
              >
                {batches.map((batch) => (
                  <MenuItem key={batch.batch_id} value={batch.batch_id}>
                    {batch.batch_id} — {batch.status} — {batch.child_ids.length} children
                  </MenuItem>
                ))}
              </Select>
            </FormControl>
            <Button
              variant="contained"
              onClick={analyzeBatch}
              disabled={!selectedBatchId || batchAnalysisLoading}
            >
              {batchAnalysisLoading ? 'Checking review gates...' : 'Run pooled analysis'}
            </Button>
            <ResultsExportButtons targetType="batch" targetId={selectedBatchId} />
          </Stack>
          {batches.length === 0 && (
            <Alert severity="info">No experiment batches have been created.</Alert>
          )}
          {batchAnalysisError && (
            <Alert severity="warning" sx={{ mb: 2 }}>
              {batchAnalysisError}
              {batchBlockers && (
                <Box component="div" sx={{ mt: 1 }}>
                  <Typography variant="caption" display="block">
                    Missing children: {batchBlockers.missing_children?.join(', ') || 'none'}
                  </Typography>
                  <Typography variant="caption" display="block">
                    Unapproved children: {batchBlockers.unapproved_children?.map((item: any) => item.experiment_id).join(', ') || 'none'}
                  </Typography>
                  <Typography variant="caption" display="block">
                    Invalid/incomplete children: {batchBlockers.invalid_children?.map((item: any) => `${item.experiment_id || 'batch'}: ${item.reason}`).join('; ') || 'none'}
                  </Typography>
                </Box>
              )}
            </Alert>
          )}
          {batchAnalysis && (
            <>
              <Alert severity="info" sx={{ mb: 2 }}>
                {batchAnalysis.paired_video_count} shared video IDs · {batchAnalysis.posthoc_correction}
              </Alert>
              <Typography variant="subtitle1" gutterBottom>Condition rates</Typography>
              <TableContainer component={Paper} sx={{ bgcolor: 'transparent', boxShadow: 'none' }}>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>Condition</TableCell>
                      <TableCell>FAKE bypass</TableCell>
                      <TableCell>FAKE inconclusive</TableCell>
                      <TableCell>REAL FRR (fail-closed)</TableCell>
                      <TableCell>REAL FRR (fail-open)</TableCell>
                      <TableCell>Excluded ERROR / NULL</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {batchAnalysis.conditions.map((condition: any) => (
                      <TableRow key={condition.condition_id}>
                        <TableCell>
                          {condition.device_profile} / {condition.lighting_condition} / {condition.detector_configuration}
                        </TableCell>
                        <TableCell>{formatBatchRate(condition.bypass_rate)}</TableCell>
                        <TableCell>{formatBatchRate(condition.inconclusive_rate_fake)}</TableCell>
                        <TableCell>{formatBatchRate(condition.real_false_rejection_fail_closed)}</TableCell>
                        <TableCell>{formatBatchRate(condition.real_false_rejection_fail_open)}</TableCell>
                        <TableCell>
                          {condition.exclusions.error_outcomes} ERROR /&nbsp;
                          {condition.exclusions.null_or_unsupported_outcomes} NULL outcomes
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>

              <Typography variant="subtitle1" sx={{ mt: 3 }} gutterBottom>
                Paired Friedman tests and post-hoc comparisons
              </Typography>
              {Object.values(batchAnalysis.factorial_tests).map((test: any) => (
                <Box key={test.metric} sx={{ mb: 2 }}>
                  <Typography variant="body2" fontWeight={700}>{test.metric}</Typography>
                  <Typography variant="body2" color="text.secondary">
                    {test.available
                      ? `Friedman χ²=${test.statistic.toFixed(3)}, p=${test.p_value.toFixed(4)}, Kendall's W=${test.kendall_w.toFixed(3)}; ${test.paired_video_count} paired videos, ${test.excluded_video_count} excluded (ERROR: ${test.excluded_error_video_count}, NULL: ${test.excluded_null_video_count}).`
                      : test.reason}
                  </Typography>
                  {test.posthoc_comparisons?.map((comparison: any) => (
                    <Typography variant="caption" display="block" key={`${comparison.condition_a}-${comparison.condition_b}`}>
                      {comparison.condition_a} vs {comparison.condition_b}: Holm-adjusted p={comparison.p_value_holm?.toFixed(4) ?? 'N/A'}
                    </Typography>
                  ))}
                </Box>
              ))}

              <Typography variant="subtitle1" sx={{ mt: 3 }} gutterBottom>
                Heatmap-ready device × lighting table
              </Typography>
              {batchAnalysis.heatmap_ready.map((heatmap: any) => (
                <Box key={heatmap.detector_configuration} sx={{ mb: 2 }}>
                  <Typography variant="body2" fontWeight={700}>{heatmap.detector_configuration}</Typography>
                  <TableContainer component={Paper} sx={{ bgcolor: 'transparent', boxShadow: 'none' }}>
                    <Table size="small">
                      <TableHead>
                        <TableRow>
                          <TableCell>Device</TableCell>
                          <TableCell>Lighting</TableCell>
                          <TableCell>Bypass rate</TableCell>
                          <TableCell>FAKE inconclusive rate</TableCell>
                          <TableCell>REAL inconclusive rate</TableCell>
                        </TableRow>
                      </TableHead>
                      <TableBody>
                        {heatmap.cells.map((cell: any) => (
                          <TableRow key={`${cell.device_profile}-${cell.lighting_condition}`}>
                            <TableCell>{cell.device_profile}</TableCell>
                            <TableCell>{cell.lighting_condition}</TableCell>
                            <TableCell>{formatBatchRate(cell.bypass_rate)}</TableCell>
                            <TableCell>{formatBatchRate(cell.inconclusive_rate_fake)}</TableCell>
                            <TableCell>{formatBatchRate(cell.inconclusive_rate_real)}</TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </TableContainer>
                </Box>
              ))}
              <Typography variant="caption" color="text.secondary">
                Friedman assumes the same videos are measured in each condition and independent video blocks; binary outcomes create ties and may limit power. {batchAnalysis.research_note}
              </Typography>
            </>
          )}
        </CardContent>
      </Card>

      <Dialog open={reviewOpen} onClose={() => setReviewOpen(false)} maxWidth="sm" fullWidth>
        <DialogTitle>
          {reviewDecision === 'approved' ? 'Approve research analysis' : 'Exclude from research analysis'}
        </DialogTitle>
        <DialogContent>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
            The server will check completion, persisted result counts, and processing errors before accepting an approval.
            Historical results remain available regardless of this decision. Reviewer names are supplied text and are not authenticated.
          </Typography>
          <TextField
            autoFocus
            fullWidth
            required
            label="Reviewer name (not authenticated)"
            value={reviewer}
            onChange={(event) => setReviewer(event.target.value)}
            sx={{ mb: 2 }}
          />
          <TextField
            fullWidth
            required
            multiline
            minRows={3}
            label="Review reason"
            value={reviewReason}
            onChange={(event) => setReviewReason(event.target.value)}
          />
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setReviewOpen(false)}>Cancel</Button>
          <Button
            variant="contained"
            color={reviewDecision === 'approved' ? 'primary' : 'warning'}
            disabled={!reviewer.trim() || !reviewReason.trim()}
            onClick={submitReview}
          >
            {reviewDecision === 'approved' ? 'Approve' : 'Exclude'}
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
};

export default ResultsPage;
