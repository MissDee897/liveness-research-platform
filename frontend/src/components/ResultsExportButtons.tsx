import React, { useState } from 'react';
import axios from 'axios';
import { Alert, Button, Stack } from '@mui/material';
import { exportAPI } from '../services/api';

interface ResultsExportButtonsProps {
  targetType: 'experiment' | 'batch';
  targetId: string;
  disabled?: boolean;
}

const ResultsExportButtons: React.FC<ResultsExportButtonsProps> = ({
  targetType,
  targetId,
  disabled = false,
}) => {
  const [busyFormat, setBusyFormat] = useState<'csv' | 'json' | null>(null);
  const [error, setError] = useState('');

  const download = async (format: 'csv' | 'json') => {
    if (!targetId || busyFormat) return;
    setBusyFormat(format);
    setError('');
    try {
      const response = targetType === 'experiment'
        ? await exportAPI.experiment(targetId, format)
        : await exportAPI.batch(targetId, format);
      const url = window.URL.createObjectURL(response.data);
      const link = document.createElement('a');
      link.href = url;
      link.download = `${targetId}.${format}`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(url);
    } catch (requestError: unknown) {
      if (axios.isAxiosError(requestError)) {
        const responseData = requestError.response?.data;
        if (responseData instanceof Blob) {
          try {
            const body = JSON.parse(await responseData.text()) as { error?: string };
            setError(body.error || 'Export was refused.');
          } catch {
            setError(`Export failed with status ${requestError.response?.status || 'unknown'}.`);
          }
        } else {
          setError(responseData?.error || requestError.message);
        }
      } else {
        setError(requestError instanceof Error ? requestError.message : 'Export failed.');
      }
    } finally {
      setBusyFormat(null);
    }
  };

  return (
    <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap">
      <Button
        size="small"
        variant="outlined"
        disabled={disabled || !targetId || busyFormat !== null}
        onClick={() => download('csv')}
      >
        {busyFormat === 'csv' ? 'Preparing CSV…' : 'Export CSV'}
      </Button>
      <Button
        size="small"
        variant="outlined"
        disabled={disabled || !targetId || busyFormat !== null}
        onClick={() => download('json')}
      >
        {busyFormat === 'json' ? 'Preparing JSON…' : 'Export JSON'}
      </Button>
      {error && <Alert severity="warning" sx={{ py: 0 }}>{error}</Alert>}
    </Stack>
  );
};

export default ResultsExportButtons;
