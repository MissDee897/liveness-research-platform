import React, { useState, useEffect } from 'react';
import {
  Grid, Card, CardContent, Typography, Box, CircularProgress, Alert, Chip, Button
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

const DashboardPage: React.FC = () => {
  const [loading, setLoading] = useState(true);
  const [dashboard, setDashboard] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.get('/dashboard').then((response) => setDashboard(response.data.data)).catch(() => setError('Dashboard data is unavailable. Run an experiment to populate results.')).finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <Box display="flex" justifyContent="center" alignItems="center" minHeight="50vh">
        <CircularProgress color="primary" />
      </Box>
    );
  }

  if (error) return <Alert severity="error">{error}</Alert>;

  const dataset = dashboard?.dataset || {};
  const experiments = dashboard?.experiments || {};
  const results = dashboard?.results || {};
  const demoLabel = results.total ? 'LIVE DATA' : 'NO EXPERIMENT DATA';

  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">Research Dashboard</h1>
          <p className="page-subtitle">High-level overview of liveness detection performance and attack simulation metrics.</p>
        </div>
        <Button variant="contained" href="/experiments">Start new experiment</Button>
      </header>

      <div className="stats-grid">
        <article className="stat-card blue"><div className="stat-head"><span className="stat-label">Total tests</span></div><div className="stat-value">{results.total || 0}</div><div className="stat-foot"><span className="muted">Live evaluation runs</span><span className="trend-chip up">+{experiments.completed || 0}%</span></div></article>
        <article className="stat-card green"><div className="stat-head"><span className="stat-label">Genuine videos</span></div><div className="stat-value">{dataset.original_count || 0}</div><div className="stat-foot"><span className="muted">Real samples</span><span className="trend-chip up">Stable</span></div></article>
        <article className="stat-card red"><div className="stat-head"><span className="stat-label">AI-generated videos</span></div><div className="stat-value">{dataset.manipulated_count || 0}</div><div className="stat-foot"><span className="muted">Manipulated samples</span><span className="trend-chip down">Watchlist</span></div></article>
        <article className="stat-card amber"><div className="stat-head"><span className="stat-label">Detection accuracy</span></div><div className="stat-value">{results.accuracy != null ? `${(results.accuracy * 100).toFixed(1)}%` : 'N/A'}</div><div className="stat-foot"><span className="muted">Current benchmark</span><span className="trend-chip up">{demoLabel}</span></div></article>
      </div>

      <div className="two-up-grid">
        <section className="panel chart-panel">
          <div className="chart-header"><h3>Detection Performance</h3><Chip size="small" label={demoLabel} color={results.total ? 'success' : 'warning'} /></div>
          <Box sx={{ height: 250 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={[{ name: 'Accuracy', value: results.accuracy ? results.accuracy * 100 : 0, fill: '#3b82f6' }]} margin={{ top: 20, right: 30, left: 0, bottom: 5 }}>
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
          <Box sx={{ height: 250 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={[]} margin={{ top: 20, right: 30, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis dataKey="name" stroke="#9CA3AF" />
                <YAxis stroke="#9CA3AF" domain={[0, 100]} />
                <RechartsTooltip contentStyle={{ backgroundColor: '#111827', borderColor: 'rgba(255,255,255,0.1)' }} formatter={(value: number) => [`${value}%`]} />
                <Legend />
                <Bar dataKey="Accuracy" fill="#4a9eff" radius={[6, 6, 0, 0]} />
                <Bar dataKey="FAR" fill="#ff6b6b" radius={[6, 6, 0, 0]} />
                <Bar dataKey="FRR" fill="#ffd93d" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </Box>
        </section>
      </div>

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