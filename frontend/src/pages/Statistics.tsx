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
} from '@mui/material';
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { analysisAPI, experimentsAPI } from '../services/api';

const COLORS = ['#4caf50', '#f44336', '#ff9800', '#2196f3'];

const StatisticsPage: React.FC = () => {
  const [results, setResults] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<any>(null);

  useEffect(() => {
    const fetchData = async () => {
      try {
        setLoading(true);
        const response = await experimentsAPI.results();
        const data = response.data.data || [];
        setResults(data);

        if (data.length > 0) {
          const [accuracy, far, frr, confusion, anova] = await Promise.all([
            analysisAPI.accuracy({ results: data }),
            analysisAPI.far({ results: data }),
            analysisAPI.frr({ results: data }),
            analysisAPI.confusionMatrix({ results: data }),
            analysisAPI.anova({ results: data, variable: 'device' }),
          ]);

          setSummary({
            accuracy: accuracy.data.data,
            far: far.data.data,
            frr: frr.data.data,
            confusion: confusion.data.data,
            anova: anova.data.data,
          });
        }
      } catch (err: any) {
        setError(err.response?.data?.error || 'Failed to load statistics.');
      } finally {
        setLoading(false);
      }
    };

    fetchData();
  }, []);

  if (loading) {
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
    { name: 'REAL', value: results.filter((row) => row.true_class === 'REAL').length },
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
                  <Typography variant="caption">Accuracy</Typography>
                  <Typography variant="h5">{summary?.accuracy?.accuracy != null ? `${(summary.accuracy.accuracy * 100).toFixed(2)}%` : 'N/A'}</Typography>
                </CardContent>
              </Card>
            </Grid>
            <Grid item xs={12} md={3}>
              <Card>
                <CardContent>
                  <Typography variant="caption">FAR</Typography>
                  <Typography variant="h5">{summary?.far?.far != null ? `${(summary.far.far * 100).toFixed(2)}%` : 'N/A'}</Typography>
                </CardContent>
              </Card>
            </Grid>
            <Grid item xs={12} md={3}>
              <Card>
                <CardContent>
                  <Typography variant="caption">FRR</Typography>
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
            <Grid item xs={12} md={4}>
              <Card><CardContent>
                <Typography variant="caption">LIVE outcomes</Typography>
                <Typography variant="h5">{results.filter((row) => row.prediction === 'LIVE').length}</Typography>
              </CardContent></Card>
            </Grid>
            <Grid item xs={12} md={4}>
              <Card><CardContent>
                <Typography variant="caption">FAKE outcomes</Typography>
                <Typography variant="h5">{results.filter((row) => row.prediction === 'FAKE').length}</Typography>
              </CardContent></Card>
            </Grid>
            <Grid item xs={12} md={4}>
              <Card><CardContent>
                <Typography variant="caption">INCONCLUSIVE outcomes</Typography>
                <Typography variant="h5">{results.filter((row) => row.prediction === 'INCONCLUSIVE').length}</Typography>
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
                          <TableCell>True \ Predicted</TableCell>
                          {['LIVE', 'FAKE', 'INCONCLUSIVE'].map((column) => <TableCell align="center" key={column}>{column}</TableCell>)}
                        </TableRow>
                      </TableHead>
                      <TableBody>
                        {['REAL', 'FAKE'].map((rowLabel, rowIndex) => (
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

          <Grid container spacing={3} sx={{ mt: 3 }}>
            <Grid item xs={12}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>Confusion Matrix</Typography>
                  <TableContainer component={Paper}>
                    <Table>
                      <TableHead>
                        <TableRow>
                          <TableCell>True / Predicted</TableCell>
                          <TableCell>REAL</TableCell>
                          <TableCell>FAKE</TableCell>
                        </TableRow>
                      </TableHead>
                      <TableBody>
                        {summary?.confusion?.map((row: any, index: number) => (
                          <TableRow key={index}>
                            <TableCell>{row.true_class}</TableCell>
                            <TableCell>{row.predicted_class === 'REAL' ? '✔️' : '❌'}</TableCell>
                            <TableCell>{row.predicted_class === 'FAKE' ? '✔️' : '❌'}</TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </TableContainer>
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
