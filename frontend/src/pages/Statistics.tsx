import React, { useEffect, useState } from 'react';
import {
  Alert,
  Box,
  Card,
  CardContent,
  CircularProgress,
  Grid,
  Typography,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Paper,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
} from '@mui/material';
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { experimentsAPI, api, systemAPI } from '../services/api';

const COLORS = ['#4caf50', '#f44336', '#ff9800', '#2196f3'];

const formatRate = (metric: any) =>
  metric?.rate != null ? `${(metric.rate * 100).toFixed(2)}%` : 'N/A';

const formatRateCount = (metric: any) =>
  `${metric?.numerator ?? 0}/${metric?.denominator ?? 0}`;

const formatWilsonInterval = (metric: any) => {
  const interval = metric?.confidence_interval_95_wilson;
  return interval
    ? `${(interval.lower * 100).toFixed(2)}%-${(interval.upper * 100).toFixed(2)}%`
    : 'N/A';
};

const StatisticsPage: React.FC = () => {
  const [results, setResults] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);
  const [experimentsLoading, setExperimentsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<any>(null);
  const [experimentId, setExperimentId] = useState('');
  const [experiments, setExperiments] = useState<any[]>([]);

  useEffect(() => {
    api.get('/experiments')
      .then((response) => setExperiments(response.data.data || []))
      .catch((err) => setError(err.response?.data?.error || 'Unable to load experiment review status.'))
      .finally(() => setExperimentsLoading(false));
  }, []);

  useEffect(() => {
    const fetchData = async () => {
      if (!experimentId) {
        setResults([]);
        setSummary(null);
        return;
      }

      try {
        setLoading(true);
        setError(null);
        const selected = experiments.find((item) => item.id === experimentId);
        if (!selected) {
          throw new Error('Experiment review status is unavailable; reload the experiment list.');
        }
        if (!selected.valid_for_analysis) {
          setResults([]);
          setSummary(null);
          setError(selected.invalid_reason || 'This experiment is not valid for research analysis.');
          return;
        }

        const [resultsResponse, statisticsResponse] = await Promise.all([
          experimentsAPI.results({ experiment_id: experimentId }),
          systemAPI.statistics(experimentId),
        ]);
        setResults(resultsResponse.data.data || []);
        const data = statisticsResponse.data.data;
        setSummary({
          accuracy: data.accuracy,
          far: data.far,
          frr: data.frr,
          confusion: data.confusion_matrix,
          anova: data.device_anova,
          policyRates: data.policy_rates,
          attackMetrics: data.attack_metrics,
          physiologicalComparison: data.physiological_comparison,
          researchNote: data.research_note,
        });
      } catch (err: any) {
        setError(err.response?.data?.error || 'Failed to load statistics.');
      } finally {
        setLoading(false);
      }
    };

    fetchData();
  }, [experimentId, experiments]);

  const handleExperimentChange = (event: any) => {
    setExperimentId(event.target.value as string);
  };

  if (loading || experimentsLoading) {
    return (
      <Box display="flex" justifyContent="center" alignItems="center" minHeight="300px">
        <CircularProgress />
      </Box>
    );
  }

  if (error) {
    return <Alert severity="error">{error}</Alert>;
  }

  const classDistribution = [
    { name: 'REAL / TRUE', value: results.filter((row) => ['REAL', 'TRUE'].includes(row.true_class)).length },
    { name: 'FAKE', value: results.filter((row) => row.true_class === 'FAKE').length },
  ];

  const deviceBreakdown = Array.from(
    new Set(results.map((row) => row.device_condition || 'unknown'))
  ).map((device) => ({
    name: device,
    value: results.filter((row) => (row.device_condition || 'unknown') === device).length,
  }));

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Statistics
      </Typography>
      <Alert severity="info" sx={{ mb: 3 }}>
        {summary?.researchNote || 'A missing or weak signal is not proof of synthetic origin.'}
      </Alert>

      <FormControl fullWidth variant="outlined" sx={{ mb: 3 }}>
        <InputLabel id="experiment-select-label">Select Experiment</InputLabel>
        <Select
          labelId="experiment-select-label"
          value={experimentId}
          onChange={handleExperimentChange}
          label="Select Experiment"
        >
          <MenuItem value="">
            <em>None</em>
          </MenuItem>
          {experiments.map((experiment) => (
            <MenuItem key={experiment.id} value={experiment.id}>
              {experiment.id} — {experiment.status} — {experiment.valid_for_analysis ? 'Valid for analysis' : (experiment.invalid_reason || 'Review required')}
            </MenuItem>
          ))}
        </Select>
      </FormControl>

      {experimentId === '' && (
        <Alert severity="info" sx={{ mb: 3 }}>Select an experiment.</Alert>
      )}

      {results.length === 0 ? (
        <Card>
          <CardContent>
            <Typography>No statistics available because there are no recorded results.</Typography>
          </CardContent>
        </Card>
      ) : (
        <>
          <Grid container spacing={3} sx={{ mb: 3 }}>
            <Grid item xs={12} md={3}>
              <Card>
                <CardContent>
                  <Typography variant="caption">LIVE outcome agreement</Typography>
                  <Typography variant="h5">{summary?.accuracy?.accuracy != null ? `${(summary.accuracy.accuracy * 100).toFixed(2)}%` : 'N/A'}</Typography>
                </CardContent>
              </Card>
            </Grid>
            <Grid item xs={12} md={3}>
              <Card>
                <CardContent>
                  <Typography variant="caption">FAR (fail-closed)</Typography>
                  <Typography variant="h5">{summary?.far?.far != null ? `${(summary.far.far * 100).toFixed(2)}%` : 'N/A'}</Typography>
                </CardContent>
              </Card>
            </Grid>
            <Grid item xs={12} md={3}>
              <Card>
                <CardContent>
                  <Typography variant="caption">FRR (fail-closed)</Typography>
                  <Typography variant="h5">{summary?.frr?.frr != null ? `${(summary.frr.frr * 100).toFixed(2)}%` : 'N/A'}</Typography>
                </CardContent>
              </Card>
            </Grid>
            <Grid item xs={12} md={3}>
              <Card>
                <CardContent>
                  <Typography variant="caption">ANOVA</Typography>
                  <Typography variant="h5">{summary?.anova?.significant !== undefined ? (summary.anova.significant ? 'Significant' : 'Not Sig.') : 'N/A'}</Typography>
                </CardContent>
              </Card>
            </Grid>
          </Grid>

          <Grid container spacing={3} sx={{ mb: 3 }}>
            <Grid item xs={12} md={3}>
              <Card><CardContent>
                <Typography variant="caption">LIVE detector outcomes</Typography>
                <Typography variant="h5">{results.filter((row) => row.prediction === 'LIVE').length}</Typography>
              </CardContent></Card>
            </Grid>
            <Grid item xs={12} md={3}>
              <Card><CardContent>
                <Typography variant="caption">FAKE video bypasses</Typography>
                <Typography variant="h5">{results.filter((row) => row.attack_outcome === 'BYPASS').length}</Typography>
              </CardContent></Card>
            </Grid>
            <Grid item xs={12} md={3}>
              <Card><CardContent>
                <Typography variant="caption">INCONCLUSIVE outcomes</Typography>
                <Typography variant="h5">{results.filter((row) => row.prediction === 'INCONCLUSIVE').length}</Typography>
              </CardContent></Card>
            </Grid>
            <Grid item xs={12} md={3}>
              <Card><CardContent>
                <Typography variant="caption">ERROR outcomes</Typography>
                <Typography variant="h5">{results.filter((row) => row.detector_outcome === 'ERROR').length}</Typography>
              </CardContent></Card>
            </Grid>
          </Grid>

          <Card sx={{ mb: 3 }}>
            <CardContent>
              <Typography variant="h6" gutterBottom>Fail-closed and fail-open policy rates</Typography>
              <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
                INCONCLUSIVE is not accepted under fail-closed and is accepted under fail-open. ERROR rows are excluded and counted.
              </Typography>
              <TableContainer component={Paper}>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>Policy</TableCell>
                      <TableCell>FAR</TableCell>
                      <TableCell>FAR 95% Wilson CI</TableCell>
                      <TableCell>FRR</TableCell>
                      <TableCell>FRR 95% Wilson CI</TableCell>
                      <TableCell>Errors excluded</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {[
                      summary?.policyRates?.fail_closed,
                      summary?.policyRates?.fail_open,
                    ].filter(Boolean).map((policy: any) => (
                      <TableRow key={policy.policy_name}>
                        <TableCell>{policy.policy_name}</TableCell>
                        <TableCell>{formatRate(policy.far)} ({formatRateCount(policy.far)})</TableCell>
                        <TableCell>{formatWilsonInterval(policy.far)}</TableCell>
                        <TableCell>{formatRate(policy.frr)} ({formatRateCount(policy.frr)})</TableCell>
                        <TableCell>{formatWilsonInterval(policy.frr)}</TableCell>
                        <TableCell>{policy.far.error_count}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            </CardContent>
          </Card>

          <Card sx={{ mb: 3 }}>
            <CardContent>
              <Typography variant="h6" gutterBottom>Attack and inconclusive rates</Typography>
              <TableContainer component={Paper}>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>Measure</TableCell>
                      <TableCell>Rate (numerator/denominator)</TableCell>
                      <TableCell>95% Wilson CI</TableCell>
                      <TableCell>ERROR excluded</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {[
                      ['FAKE bypass', summary?.attackMetrics?.bypass_rate],
                      ['FAKE inconclusive', summary?.attackMetrics?.inconclusive_rate_fake],
                      ['REAL inconclusive', summary?.attackMetrics?.inconclusive_rate_real],
                    ].map(([label, metric]: any) => (
                      <TableRow key={label}>
                        <TableCell>{label}</TableCell>
                        <TableCell>{formatRate(metric)} ({formatRateCount(metric)})</TableCell>
                        <TableCell>{formatWilsonInterval(metric)}</TableCell>
                        <TableCell>{metric?.error_count ?? 0}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            </CardContent>
          </Card>

          <Grid container spacing={3} sx={{ mb: 3 }}>
            <Grid item xs={12} md={6}>
              <Card><CardContent>
                <Typography variant="h6" gutterBottom>By manipulation type</Typography>
                {Object.entries(summary?.attackMetrics?.per_manipulation_type || {}).length ? (
                  <TableContainer component={Paper}>
                    <Table size="small">
                      <TableHead><TableRow>
                        <TableCell>Type</TableCell><TableCell>Bypass</TableCell>
                        <TableCell>Inconclusive</TableCell><TableCell>Errors</TableCell>
                      </TableRow></TableHead>
                      <TableBody>
                        {Object.entries(summary.attackMetrics.per_manipulation_type).map(([type, value]: [string, any]) => (
                          <TableRow key={type}>
                            <TableCell>{type}</TableCell>
                            <TableCell>{formatRate(value.bypass_rate)} ({formatRateCount(value.bypass_rate)})</TableCell>
                            <TableCell>{formatRate(value.inconclusive_rate)} ({formatRateCount(value.inconclusive_rate)})</TableCell>
                            <TableCell>{value.error_count}</TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </TableContainer>
                ) : <Typography color="text.secondary">No FAKE manipulation-type data is available.</Typography>}
              </CardContent></Card>
            </Grid>
            <Grid item xs={12} md={6}>
              <Card><CardContent>
                <Typography variant="h6" gutterBottom>REAL vs FAKE raw measurements</Typography>
                <Typography variant="caption" color="text.secondary" display="block" sx={{ mb: 1 }}>
                  Mann-Whitney U; rank-biserial effect size is positive when REAL values tend to rank higher.
                </Typography>
                <TableContainer component={Paper}>
                  <Table size="small">
                    <TableHead><TableRow>
                      <TableCell>Measurement</TableCell><TableCell>REAL / FAKE n</TableCell>
                      <TableCell>p-value</TableCell><TableCell>Rank-biserial</TableCell>
                      <TableCell>Excluded</TableCell>
                    </TableRow></TableHead>
                    <TableBody>
                      {Object.entries(summary?.physiologicalComparison?.comparisons || {}).map(([field, comparison]: [string, any]) => (
                        <TableRow key={field}>
                          <TableCell>{field}</TableCell>
                          <TableCell>{comparison.real_count} / {comparison.fake_count}</TableCell>
                          <TableCell>{comparison.p_value == null ? 'N/A' : Number(comparison.p_value).toFixed(4)}</TableCell>
                          <TableCell>{comparison.rank_biserial_effect_size == null ? 'N/A' : Number(comparison.rank_biserial_effect_size).toFixed(3)}</TableCell>
                          <TableCell>{comparison.excluded_count} (NULL {comparison.null_excluded_count}, ERROR {comparison.error_excluded_count})</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </TableContainer>
              </CardContent></Card>
            </Grid>
          </Grid>

          <Grid container spacing={3} sx={{ mb: 3 }}>
            <Grid item xs={12} md={6}>
              <Card><CardContent>
                <Typography variant="h6" gutterBottom>ANOVA status</Typography>
                {summary?.anova?.status === 'completed' ? (
                  <>
                    <Typography>{summary.anova.significant ? 'Significant' : 'Not significant'}</Typography>
                    <Typography variant="body2" color="text.secondary">Excluded scores: {summary.anova.excluded_score_count ?? 0}</Typography>
                  </>
                ) : (
                  <Typography color="text.secondary">{summary?.anova?.error || 'Insufficient data for ANOVA.'}</Typography>
                )}
              </CardContent></Card>
            </Grid>
            <Grid item xs={12} md={6}>
              <Card><CardContent>
                <Typography variant="h6" gutterBottom>Confusion matrix</Typography>
                {summary?.confusion?.matrix ? (
                  <TableContainer component={Paper}>
                    <Table size="small">
                      <TableHead>
                        <TableRow>
                          <TableCell>Video class \ Detector outcome</TableCell>
                          {summary.confusion.column_labels.map((column: string) => <TableCell align="center" key={column}>{column}</TableCell>)}
                        </TableRow>
                      </TableHead>
                      <TableBody>
                        {summary.confusion.row_labels.map((rowLabel: string, rowIndex: number) => (
                          <TableRow key={rowLabel}>
                            <TableCell><strong>{rowLabel}</strong></TableCell>
                            {(summary.confusion.matrix[rowIndex] || []).map((value: number, columnIndex: number) => (
                              <TableCell align="center" key={columnIndex}>{value}</TableCell>
                            ))}
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </TableContainer>
                ) : <Typography color="text.secondary">No confusion matrix data available.</Typography>}
              </CardContent></Card>
            </Grid>
          </Grid>

          <Grid container spacing={3}>
            <Grid item xs={12} md={6}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>Class Distribution</Typography>
                  <ResponsiveContainer width="100%" height={260}>
                    <PieChart>
                      <Pie data={classDistribution} dataKey="value" nameKey="name" outerRadius={80} label>
                        {classDistribution.map((entry, index) => (
                          <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                        ))}
                      </Pie>
                      <Tooltip />
                    </PieChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            </Grid>

            <Grid item xs={12} md={6}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>Device Coverage</Typography>
                  <ResponsiveContainer width="100%" height={260}>
                    <BarChart data={deviceBreakdown}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="name" />
                      <YAxis />
                      <Tooltip />
                      <Bar dataKey="value" fill="#1976d2" />
                    </BarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            </Grid>
          </Grid>

        </>
      )}
    </Box>
  );
};

export default StatisticsPage;
