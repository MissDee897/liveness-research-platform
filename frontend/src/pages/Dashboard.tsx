import React, { useState, useEffect } from 'react';
import {
  Grid, Card, CardContent, Typography, Box, CircularProgress, Alert, Chip, Button,
  FormControl, InputLabel, Select, MenuItem,
} from '@mui/material';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, Legend, ResponsiveContainer, Cell
} from 'recharts';
import {
  Analytics as AnalyticsIcon,
  Assessment as AssessmentIcon,
  Science as ScienceIcon,
  VideoFile as VideoFileIcon,
} from '@mui/icons-material';
import { api } from '../services/api';

const formatRate = (metric: any) =>
  metric?.rate != null
    ? `${(metric.rate * 100).toFixed(1)}% (${metric.numerator}/${metric.denominator})`
    : `N/A (${metric?.numerator ?? 0}/${metric?.denominator ?? 0})`;

const formatWilsonInterval = (metric: any) => {
  const interval = metric?.confidence_interval_95_wilson;
  return interval
    ? `95% Wilson: ${(interval.lower * 100).toFixed(1)}-${(interval.upper * 100).toFixed(1)}%`
    : '95% Wilson: N/A';
};

const DashboardPage: React.FC = () => {
  const [loading, setLoading] = useState(false);
  const [dashboard, setDashboard] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [experimentId, setExperimentId] = useState('');
  const [experiments, setExperiments] = useState<any[]>([]);

  useEffect(() => {
    api.get('/experiments').then((response) => setExperiments(response.data.data || [])).catch(() => setExperiments([]));
  }, []);

  useEffect(() => {
    if (!experimentId) {
      setDashboard(null);
      setError(null);
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    api.get('/dashboard', { params: { experiment_id: experimentId } })
      .then((response) => setDashboard(response.data.data))
      .catch((err) => {
        setDashboard(null);
        setError(err.response?.data?.error || 'Unable to load dashboard metrics.');
      })
      .finally(() => setLoading(false));
  }, [experimentId]);

  if (loading) {
    return (
      <Box display="flex" justifyContent="center" alignItems="center" minHeight="50vh">
        <CircularProgress color="primary" />
      </Box>
    );
  }

  if (error) return <Alert severity="error">{error}</Alert>;

  const dataset = dashboard?.dataset || {};
  const results = dashboard?.results || {};
  const resultsLabel = results.total ? 'PERSISTED RESULTS' : 'NO PERSISTED RESULTS';

  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">Research Dashboard</h1>
          <p className="page-subtitle">High-level overview of liveness detection performance and attack simulation metrics.</p>
        </div>
        <Button variant="contained" href="/experiments">Start new experiment</Button>
      </header>

      <FormControl fullWidth variant="outlined" style={{ marginBottom: 24 }}>
        <InputLabel id="experiment-select-label">Select Experiment</InputLabel>
        <Select
          labelId="experiment-select-label"
          value={experimentId}
          onChange={(e) => setExperimentId(e.target.value)}
          label="Select Experiment"
        >
          <MenuItem value=""><em>None</em></MenuItem>
          {experiments.map((exp) => (
            <MenuItem key={exp.id} value={exp.id}>
              {exp.id} — {exp.status} — {exp.valid_for_analysis ? 'Valid for analysis' : (exp.invalid_reason || 'Review required')}
            </MenuItem>
          ))}
        </Select>
      </FormControl>

      {!experimentId && (
        <Alert severity="info" sx={{ mb: 3 }}>Select an experiment.</Alert>
      )}

      {experimentId && (
        <div className="stats-grid">
          <article className="stat-card blue"><div className="stat-head"><span className="stat-label">Total tests</span></div><div className="stat-value">{results.total != null ? results.total : 0}</div><div className="stat-foot"><span className="muted">Persisted experiment results</span><span className="trend-chip up">{results.completed || 0} completed</span></div></article>
          <article className="stat-card green"><div className="stat-head"><span className="stat-label">LIVE detector outcomes</span></div><div className="stat-value">{results.live_count != null ? results.live_count : 0}</div><div className="stat-foot"><span className="muted">Detector accepts</span></div></article>
          <article className="stat-card red"><div className="stat-head"><span className="stat-label">FAKE video bypasses</span></div><div className="stat-value">{results.attack_metrics?.bypass_rate?.numerator ?? 0}</div><div className="stat-foot"><span className="muted">FAKE videos with LIVE outcome</span></div></article>
          <article className="stat-card amber"><div className="stat-head"><span className="stat-label">INCONCLUSIVE</span></div><div className="stat-value">{results.inconclusive_count != null ? results.inconclusive_count : 0}</div><div className="stat-foot"><span className="muted">Separate detector outcome</span></div></article>
          <article className="stat-card red"><div className="stat-head"><span className="stat-label">ERROR outcomes</span></div><div className="stat-value">{results.error_count ?? 0}</div><div className="stat-foot"><span className="muted">Excluded from rate denominators</span></div></article>
          <article className="stat-card blue"><div className="stat-head"><span className="stat-label">LIVE outcome agreement</span></div><div className="stat-value">{results.accuracy != null ? `${(results.accuracy * 100).toFixed(1)}%` : 'N/A'}</div><div className="stat-foot"><span className="muted">LIVE outcomes compared with video labels</span></div></article>
          <article className="stat-card red"><div className="stat-head"><span className="stat-label">Fail-closed FAR</span></div><div className="stat-value">{results.far != null ? `${(results.far * 100).toFixed(1)}%` : 'N/A'}</div><div className="stat-foot"><span className="muted">INCONCLUSIVE counts as not accepted</span></div></article>
          <article className="stat-card amber"><div className="stat-head"><span className="stat-label">Fail-closed FRR</span></div><div className="stat-value">{results.frr != null ? `${(results.frr * 100).toFixed(1)}%` : 'N/A'}</div><div className="stat-foot"><span className="muted">INCONCLUSIVE counts as not accepted</span></div></article>
        </div>
      )}

      {experimentId && (
        <div className="two-up-grid">
          <section className="panel chart-panel">
            <div className="chart-header"><h3>Detection Performance</h3><Chip size="small" label={resultsLabel} color={results.total ? 'success' : 'warning'} /></div>
            <Box sx={{ height: 250 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={results.accuracy != null ? [{ name: 'Accuracy', value: results.accuracy * 100, fill: '#3b82f6' }] : []} margin={{ top: 20, right: 30, left: 0, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                  <XAxis dataKey="name" stroke="#9CA3AF" />
                  <YAxis stroke="#9CA3AF" domain={[0, 100]} />
                  <RechartsTooltip contentStyle={{ backgroundColor: '#111827', borderColor: 'rgba(255,255,255,0.1)' }} formatter={(value: number) => [`${value}%`, 'Score']} />
                  <Bar dataKey="value" radius={[6, 6, 0, 0]}>
                    {[{ fill: '#4a9eff' }].map((entry, index) => (<Cell key={`cell-${index}`} fill={entry.fill} />))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </Box>
          </section>

          <section className="panel chart-panel">
            <div className="chart-header"><h3>Performance by Device Tier</h3></div>
            <Box sx={{ height: 250, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Typography variant="body2" color="text.secondary">No device-breakdown data is available yet.</Typography>
            </Box>
          </section>
        </div>
      )}

      {experimentId && results.policy_rates && (
        <section className="panel" style={{ marginTop: 18 }}>
          <div className="section-header"><h3 className="section-title">Policy interpretations</h3><span className="section-kicker">Same approved experiment</span></div>
          <div className="stats-grid">
            {[
              ['Fail-closed FAR', results.policy_rates.fail_closed?.far],
              ['Fail-open FAR', results.policy_rates.fail_open?.far],
              ['Fail-closed FRR', results.policy_rates.fail_closed?.frr],
              ['Fail-open FRR', results.policy_rates.fail_open?.frr],
              ['FAKE bypass rate', results.attack_metrics?.bypass_rate],
              ['FAKE inconclusive rate', results.attack_metrics?.inconclusive_rate_fake],
              ['REAL inconclusive rate', results.attack_metrics?.inconclusive_rate_real],
            ].map(([label, metric]: any) => (
              <article className="stat-card blue" key={label}>
                <div className="stat-head"><span className="stat-label">{label}</span></div>
                <div className="stat-value">{formatRate(metric)}</div>
                <div className="stat-foot"><span className="muted">{formatWilsonInterval(metric)}</span></div>
              </article>
            ))}
          </div>
          <Typography variant="caption" color="text.secondary">
            ERROR rows excluded: {results.policy_rates.error_count?.total ?? 0}. {results.research_note}
          </Typography>
        </section>
      )}

      <div className="panel" style={{ marginTop: 18 }}>
        <div className="section-header"><h3 className="section-title">Quick actions</h3><span className="section-kicker">Operations</span></div>
        <div className="action-grid">
          <a className="quick-action" href="/dataset"><span className="quick-action-icon"><VideoFileIcon /></span><span className="action-label">Dataset Lab</span><span className="action-meta">Inspect video corpus</span></a>
          <a className="quick-action" href="/experiments"><span className="quick-action-icon"><ScienceIcon /></span><span className="action-label">Experiments</span><span className="action-meta">Launch benchmark run</span></a>
          <a className="quick-action" href="/liveness"><span className="quick-action-icon"><AnalyticsIcon /></span><span className="action-label">rPPG</span><span className="action-meta">Signal quality review</span></a>
          <a className="quick-action" href="/results"><span className="quick-action-icon"><AssessmentIcon /></span><span className="action-label">Results</span><span className="action-meta">Review outcomes</span></a>
        </div>
      </div>
    </Box>
  );
};

export default DashboardPage;