import React, { useEffect, useState } from 'react';
import {
  Box, Card, CardContent, Typography, Grid, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Paper, Chip, CircularProgress, Alert, Button, FormControl, InputLabel, Select, MenuItem, Stack, TextField
} from '@mui/material';
import { Assessment } from '@mui/icons-material';
import { analysisAPI, datasetAPI, experimentsAPI } from '../services/api';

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

  const loadResults = async () => {
    const params = { ...dateParams(), ...(sessionId === 'all' ? {} : { experiment_id: sessionId }) };
    const response = await experimentsAPI.results(params);
    const data = response.data.data || [];
    setResults(data);
    if (data.length) {
      const [accuracy, far, frr] = await Promise.all([analysisAPI.accuracy({ results: data }), analysisAPI.far({ results: data }), analysisAPI.frr({ results: data })]);
      setMetrics({ accuracy: accuracy.data.data, far: far.data.data, frr: frr.data.data });
    } else {
      setMetrics(null);
    }
  };

  useEffect(() => {
    Promise.all([experimentsAPI.results(), datasetAPI.info()]).then(async ([resultsResponse, infoResponse]) => {
      setDatasetInfo(infoResponse.data.data);
      const data = resultsResponse.data.data || [];
      setResults(data);
      if (data.length) {
        const [accuracy, far, frr] = await Promise.all([analysisAPI.accuracy({ results: data }), analysisAPI.far({ results: data }), analysisAPI.frr({ results: data })]);
        setMetrics({ accuracy: accuracy.data.data, far: far.data.data, frr: frr.data.data });
      }
    }).catch((err) => setError(err.response?.data?.error || 'Unable to load experimental results.')).finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (loading) return;
    loadResults().catch((err) => setError(err.response?.data?.error || 'Unable to load filtered results.'));
  }, [dateRange, customAfter, customBefore, sessionId]);

  const clearAllResults = async () => {
    const confirmed = window.confirm('This will permanently delete all experiment results and sessions. A backup was created automatically. Continue?');
    if (!confirmed) return;
    setError(null);
    try {
      const response = await experimentsAPI.clear();
      const data = response.data.data;
      setSuccess(`Cleared ${data.deleted_experiments} experiments and ${data.deleted_results} results.`);
      setSessionId('all');
      await loadResults();
    } catch (err: any) {
      setError(err.response?.data?.error || 'Unable to clear historical results.');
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
                {Array.from(new Set(results.map((row) => row.experiment_id).filter(Boolean))).map((id) => <MenuItem key={id} value={id}>{id}</MenuItem>)}
              </Select>
            </FormControl>
            <Box sx={{ flexGrow: 1 }} />
            <Button variant="outlined" color="error" onClick={clearAllResults}>CLEAR ALL RESULTS</Button>
          </Stack>
        </CardContent>
      </Card>

      <div className="stats-grid" style={{ marginBottom: 18 }}>
        <article className="stat-card blue"><div className="stat-head"><span className="stat-label">Accuracy</span></div><div className="stat-value">{metrics?.accuracy?.accuracy != null ? `${(metrics.accuracy.accuracy * 100).toFixed(1)}%` : 'N/A'}</div><div className="stat-foot"><span className="muted">Resolved LIVE/FAKE score</span></div></article>
        <article className="stat-card red"><div className="stat-head"><span className="stat-label">FAR</span></div><div className="stat-value">{metrics?.far?.far != null ? `${(metrics.far.far * 100).toFixed(1)}%` : 'N/A'}</div><div className="stat-foot"><span className="muted">Resolved fake attempts</span></div></article>
        <article className="stat-card amber"><div className="stat-head"><span className="stat-label">FRR</span></div><div className="stat-value">{metrics?.frr?.frr != null ? `${(metrics.frr.frr * 100).toFixed(1)}%` : 'N/A'}</div><div className="stat-foot"><span className="muted">Resolved genuine attempts</span></div></article>
        <article className="stat-card green"><div className="stat-head"><span className="stat-label">LIVE</span></div><div className="stat-value">{results.filter((row) => row.prediction === 'LIVE').length}</div><div className="stat-foot"><span className="muted">Resolved outcomes</span></div></article>
        <article className="stat-card red"><div className="stat-head"><span className="stat-label">FAKE</span></div><div className="stat-value">{results.filter((row) => row.prediction === 'FAKE').length}</div><div className="stat-foot"><span className="muted">Resolved outcomes</span></div></article>
        <article className="stat-card"><div className="stat-head"><span className="stat-label">INCONCLUSIVE</span></div><div className="stat-value">{results.filter((row) => row.prediction === 'INCONCLUSIVE').length}</div><div className="stat-foot"><span className="muted">Separate outcome</span></div></article>
      </div>

      <Card className="panel">
        <CardContent>
          <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1 }}>
            <Assessment color="primary" /> Test Execution Logs
          </Typography>
          <Typography variant="caption" color="warning.main">LIVE DATABASE RESULTS · No demo findings are shown</Typography>

          <TableContainer component={Paper} sx={{ bgcolor: 'transparent', boxShadow: 'none' }}>
            <Table sx={{ minWidth: 650 }}>
              <TableHead>
                <TableRow sx={{ '& th': { borderBottom: '1px solid rgba(255,255,255,0.1)', color: 'text.secondary', fontWeight: 600 } }}>
                  <TableCell>Test ID</TableCell>
                  <TableCell>Device</TableCell>
                  <TableCell>Lighting</TableCell>
                  <TableCell>Video Type</TableCell>
                  <TableCell align="center">Decision</TableCell>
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
                    <TableCell align="center"><Chip label={row.prediction || 'N/A'} size="small" sx={{ bgcolor: row.prediction === 'LIVE' ? 'rgba(16, 185, 129, 0.1)' : row.prediction === 'FAKE' ? 'rgba(239, 68, 68, 0.1)' : 'rgba(148, 163, 184, 0.14)', color: row.prediction === 'LIVE' ? '#10b981' : row.prediction === 'FAKE' ? '#ef4444' : '#94a3b8', fontWeight: 700, borderRadius: 1 }} /></TableCell>
                    <TableCell align="right" sx={{ fontFamily: 'monospace' }}>{row.confidence != null ? `${(row.confidence * 100).toFixed(1)}%` : 'N/A'}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </CardContent>
      </Card>
    </Box>
  );
};

export default ResultsPage;
