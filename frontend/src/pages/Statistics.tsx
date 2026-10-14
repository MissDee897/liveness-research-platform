import React, { useEffect, useState } from 'react';
import {
  Alert,
  Box,
  Card,
  CardContent,
  CircularProgress,
  Grid,
  Typography,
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
                  <Typography variant="h5">{summary?.accuracy?.accuracy ? `${(summary.accuracy.accuracy * 100).toFixed(2)}%` : 'N/A'}</Typography>
                </CardContent>
              </Card>
            </Grid>
            <Grid item xs={12} md={3}>
              <Card>
                <CardContent>
                  <Typography variant="caption">FAR</Typography>
                  <Typography variant="h5">{summary?.far?.far ? `${(summary.far.far * 100).toFixed(2)}%` : 'N/A'}</Typography>
                </CardContent>
              </Card>
            </Grid>
            <Grid item xs={12} md={3}>
              <Card>
                <CardContent>
                  <Typography variant="caption">FRR</Typography>
                  <Typography variant="h5">{summary?.frr?.frr ? `${(summary.frr.frr * 100).toFixed(2)}%` : 'N/A'}</Typography>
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
