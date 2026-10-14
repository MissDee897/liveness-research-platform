import React, { useEffect, useState } from 'react';
import { Alert, Box, Card, CardContent, CircularProgress, Stack, Typography } from '@mui/material';
import { logsAPI } from '../services/api';

const LogsPage: React.FC = () => {
  const [logs, setLogs] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchLogs = async () => {
      try {
        const response = await logsAPI.get();
        setLogs(response.data.data || []);
      } catch (err: any) {
        setError(err.response?.data?.error || 'Unable to load logs.');
      } finally {
        setLoading(false);
      }
    };

    fetchLogs();
  }, []);

  if (loading) {
    return (
      <Box display="flex" justifyContent="center" alignItems="center" minHeight="200px">
        <CircularProgress />
      </Box>
    );
  }

  return (
    <Box>
      <Typography variant="h4" gutterBottom>
        Research Logs
      </Typography>
      {error && <Alert severity="error" sx={{ mb: 2 }}>{error}</Alert>}
      <Card>
        <CardContent>
          {logs.length === 0 ? (
            <Typography color="text.secondary">No log entries recorded yet.</Typography>
          ) : (
            <Stack spacing={1}>
              {logs.map((log, index) => (
                <Box key={`${log.timestamp || index}-${index}`} sx={{ borderBottom: '1px solid #eee', pb: 1 }}>
                  <Typography variant="caption" color="text.secondary">{log.timestamp || 'unknown'}</Typography>
                  <Typography variant="body2">{log.message || JSON.stringify(log)}</Typography>
                </Box>
              ))}
            </Stack>
          )}
        </CardContent>
      </Card>
    </Box>
  );
};

export default LogsPage;
