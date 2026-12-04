import React, { useEffect, useState } from 'react';
import axios from 'axios';
import {
  Alert,
  Box,
  Card,
  CardContent,
  Chip,
  CircularProgress,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography,
} from '@mui/material';
import { objectivesAPI } from '../services/api';

interface Rate {
  rate: number | null;
  numerator: number;
  denominator: number;
  confidence_interval_95_wilson?: { lower: number; upper: number } | null;
}

interface Objective {
  id: number;
  text: string;
  status: 'No valid approved data' | 'Partial' | 'Evidence available';
  wording_limits: string;
  supported_sources: Array<{ id: string; label: string }>;
  empty_message: string | null;
  metrics: Record<string, any> | null;
}

const formatRate = (metric?: Rate) => {
  if (!metric || metric.rate === null) return 'Not estimable';
  const interval = metric.confidence_interval_95_wilson;
  const rate = `${(metric.rate * 100).toFixed(1)}% (${metric.numerator}/${metric.denominator})`;
  return interval
    ? `${rate}; 95% Wilson ${(interval.lower * 100).toFixed(1)}–${(interval.upper * 100).toFixed(1)}%`
    : rate;
};

const statusColor = (status: Objective['status']): 'default' | 'warning' | 'success' =>
  status === 'Evidence available'
    ? 'success'
    : status === 'Partial'
      ? 'warning'
      : 'default';

const ObjectiveCard: React.FC<{ objective: Objective; researchNote: string }> = ({
  objective,
  researchNote,
}) => {
  const metrics = objective.metrics;

  return (
    <Card className="panel">
      <CardContent>
        <Stack direction="row" justifyContent="space-between" spacing={2} alignItems="flex-start">
          <Typography variant="h6">Objective {objective.id}</Typography>
          <Chip label={objective.status} color={statusColor(objective.status)} />
        </Stack>
        <Typography sx={{ mt: 1 }}>{objective.text}</Typography>
        <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>
          Wording limits: {objective.wording_limits}
        </Typography>

        {objective.empty_message ? (
          <Alert severity="info" sx={{ mt: 2 }}>{objective.empty_message}</Alert>
        ) : (
          <>
            <Typography variant="subtitle2" sx={{ mt: 2 }}>Supporting approved evidence</Typography>
            <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap sx={{ mt: 1 }}>
              {objective.supported_sources.map((source, index) => (
                <Chip key={`${source.id}-${index}`} size="small" label={`${source.label}: ${source.id}`} />
              ))}
            </Stack>
            {objective.id === 1 && metrics && (
              <Stack spacing={2} sx={{ mt: 2 }}>
                {metrics.file_based_results?.map((source: any, index: number) => (
                  <Box key={`${source.id}-${source.condition_id || index}`}>
                    <Typography variant="subtitle2">
                      {source.id}{source.condition_id ? ` · ${source.condition_id}` : ''}
                      {' — simulated injection'}
                    </Typography>
                    <Typography variant="body2" color="text.secondary">
                      FAKE bypass: {formatRate(source.attack_metrics?.bypass_rate)} ·
                      {' '}FAKE inconclusive: {formatRate(source.attack_metrics?.inconclusive_rate_fake)} ·
                      {' '}REAL inconclusive: {formatRate(source.attack_metrics?.inconclusive_rate_real)}
                    </Typography>
                  </Box>
                ))}
                {metrics.live_camera_records ? (
                  <Box>
                    <Typography variant="subtitle2">
                      Supervised proof of concept — name-based source check only
                    </Typography>
                    <Typography variant="body2" color="text.secondary">
                      {metrics.live_camera_records.record_count} records ·{' '}
                      {Object.entries(metrics.live_camera_records.outcome_counts)
                        .map(([outcome, count]) => `${outcome}: ${count}`)
                        .join(' · ')}
                      {' · '}known-name matches: {metrics.live_camera_records.name_match_count}
                    </Typography>
                  </Box>
                ) : (
                  <Typography variant="body2" color="text.secondary">
                    No supervised virtual-camera records are available.
                  </Typography>
                )}
              </Stack>
            )}
            {objective.id === 2 && metrics?.batches?.map((batch: any) => (
              <Box key={batch.id} sx={{ mt: 2 }}>
                <Typography variant="subtitle2">Batch {batch.id}: heatmap-ready rates</Typography>
                {batch.heatmap_ready.map((table: any) => (
                  <Table size="small" key={table.detector_configuration}>
                    <TableHead>
                      <TableRow>
                        <TableCell>{table.detector_configuration}</TableCell>
                        <TableCell>Device</TableCell>
                        <TableCell>Lighting</TableCell>
                        <TableCell>FAKE bypass</TableCell>
                        <TableCell>FAKE inconclusive</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {table.cells.map((cell: any, index: number) => (
                        <TableRow key={`${cell.device_profile}-${cell.lighting_condition}-${index}`}>
                          <TableCell />
                          <TableCell>{cell.device_profile}</TableCell>
                          <TableCell>{cell.lighting_condition}</TableCell>
                          <TableCell>{formatRate(cell.bypass_rate)}</TableCell>
                          <TableCell>{formatRate(cell.inconclusive_rate_fake)}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                ))}
                {Object.values(batch.factorial_tests).map((test: any) => (
                  <Typography variant="body2" color="text.secondary" key={test.metric}>
                    {test.metric}: {test.available
                      ? `Friedman χ²=${Number(test.statistic).toFixed(3)}, p=${Number(test.p_value).toFixed(4)}, Kendall's W=${Number(test.kendall_w).toFixed(3)}`
                      : 'Omnibus test not estimable'}
                    {` · excluded videos: ${test.excluded_video_count} (ERROR ${test.excluded_error_video_count}, NULL ${test.excluded_null_video_count})`}
                  </Typography>
                ))}
              </Box>
            ))}
            {objective.id === 3 && metrics?.comparisons?.map((source: any, index: number) => (
              <Box key={`${source.id}-${source.condition_id || index}`} sx={{ mt: 2 }}>
                <Typography variant="subtitle2">
                  {source.id}{source.condition_id ? ` · ${source.condition_id}` : ''}
                </Typography>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>Measurement</TableCell>
                      <TableCell>REAL / FAKE n</TableCell>
                      <TableCell>Mann–Whitney U</TableCell>
                      <TableCell>p-value</TableCell>
                      <TableCell>Rank-biserial</TableCell>
                      <TableCell>NULL excluded</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {Object.entries(source.comparisons).map(([name, result]: [string, any]) => (
                      <TableRow key={name}>
                        <TableCell>{name}</TableCell>
                        <TableCell>{result.real_count} / {result.fake_count}</TableCell>
                        <TableCell>{result.u_statistic ?? 'Not estimable'}</TableCell>
                        <TableCell>{result.p_value ?? 'Not estimable'}</TableCell>
                        <TableCell>{result.rank_biserial_effect_size ?? 'Not estimable'}</TableCell>
                        <TableCell>{result.null_excluded_count}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </Box>
            ))}
            {objective.id === 4 && metrics?.scenarios?.map((source: any) => (
              <Box key={source.id} sx={{ mt: 2 }}>
                <Typography variant="subtitle2">{source.label}: {source.id}</Typography>
                <Typography variant="body2" color="text.secondary">
                  Scenario analysis under stated assumptions; not measured performance.
                  Assumptions: {JSON.stringify(source.analysis.assumptions)}
                </Typography>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>Condition</TableCell>
                      <TableCell>FAKE rPPG bypass</TableCell>
                      <TableCell>Expected rejected</TableCell>
                      <TableCell>Expected stepped up</TableCell>
                      <TableCell>Expected accepted</TableCell>
                      <TableCell>REAL unnecessary step-up</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {source.analysis.conditions.map((condition: any) => (
                      <TableRow key={condition.condition_id}>
                        <TableCell>{condition.condition_id}</TableCell>
                        <TableCell>{condition.baseline_counts.fake_bypass_rppg}</TableCell>
                        <TableCell>{condition.scenario_counts.fake_bypass_rejected_after_step_up_expected}</TableCell>
                        <TableCell>{condition.scenario_counts.fake_bypass_stepped_up_expected}</TableCell>
                        <TableCell>{condition.scenario_counts.fake_bypass_accepted_after_source_check_expected}</TableCell>
                        <TableCell>{condition.scenario_counts.real_unnecessarily_stepped_up_expected}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </Box>
            ))}
          </>
        )}
        {objective.id === 3 && <Alert severity="info" sx={{ mt: 2 }}>{researchNote}</Alert>}
      </CardContent>
    </Card>
  );
};

const ObjectivesPage: React.FC = () => {
  const [objectives, setObjectives] = useState<Objective[]>([]);
  const [researchNote, setResearchNote] = useState('');
  const [warnings, setWarnings] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    objectivesAPI.evidence()
      .then((response) => {
        if (!active) return;
        setObjectives(response.data.data.objectives || []);
        setResearchNote(response.data.data.research_note || '');
        setWarnings(response.data.data.warnings || []);
      })
      .catch((requestError: unknown) => {
        if (!active) return;
        setError(
          axios.isAxiosError(requestError)
            ? requestError.response?.data?.error || requestError.message
            : requestError instanceof Error ? requestError.message : 'Unable to load research evidence.',
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">Research Objectives</h1>
          <p className="page-subtitle">
            These are concise summaries from the Phase 7 scope, not verbatim dissertation quotations.
            Evidence is read only from valid, approved experiments and batches, plus recorded live-camera tests.
          </p>
        </div>
      </header>
      {loading ? (
        <Box display="flex" justifyContent="center" py={6}><CircularProgress /></Box>
      ) : error ? (
        <Alert severity="error">{error}</Alert>
      ) : (
        <Stack spacing={2}>
          {warnings.map((warning, index) => (
            <Alert severity="warning" key={`${warning}-${index}`}>{warning}</Alert>
          ))}
          {objectives.map((objective) => (
            <ObjectiveCard
              key={objective.id}
              objective={objective}
              researchNote={researchNote}
            />
          ))}
        </Stack>
      )}
    </Box>
  );
};

export default ObjectivesPage;
