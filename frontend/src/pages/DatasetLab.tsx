import React, { useCallback, useEffect, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  CircularProgress,
  Divider,
  Grid,
  IconButton,
  LinearProgress,
  Pagination,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TextField,
  Tooltip,
  Typography,
} from "@mui/material";
import {
  FolderOpen,
  Refresh,
  VideoFile,
  CheckCircle,
  Info,
  PlayArrow,
  Science,
} from "@mui/icons-material";
import { datasetAPI, mediaUrl } from "../services/api";
import { useExperiment } from "../context/ExperimentContext";

interface VideoRecord {
  video_id: string;
  filename: string;
  path: string;
  class: "REAL" | "FAKE" | string;
  label?: "REAL" | "FAKE" | string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration: number;
  file_size: number;
  file_size_mb: number;
  resolution: string;
  extension: string;
}

type ClassFilter = "ALL" | "REAL" | "FAKE";

const fmt = (n: number | undefined, digits = 1) =>
  n !== undefined && n !== null ? Number(n).toFixed(digits) : "—";

const DatasetLab: React.FC = () => {
  const { state, updateState } = useExperiment();

  const [videos, setVideos] = useState<VideoRecord[]>([]);
  const [status, setStatus] = useState<any>(null);
  const [datasetInfo, setDatasetInfo] = useState<any>(null);
  const [classFilter, setClassFilter] = useState<ClassFilter>("ALL");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [loading, setLoading] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<VideoRecord | null>(
    state.selectedVideo as VideoRecord | null
  );
  const [previewOpen, setPreviewOpen] = useState(false);
  const [inspecting, setInspecting] = useState<string | null>(null);
  const [inspectResult, setInspectResult] = useState<any>(null);

  const loadVideos = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [infoRes, statusRes, videosRes] = await Promise.all([
        datasetAPI.info(),
        datasetAPI.status(),
        datasetAPI.videos({
          page,
          per_page: 100,
          class: classFilter === "ALL" ? undefined : classFilter,
          search: search.trim() || undefined,
        }),
      ]);
      setDatasetInfo(infoRes.data.data);
      setStatus(statusRes.data.data);
      setVideos(videosRes.data.data?.videos || []);
      setTotalPages(videosRes.data.data?.total_pages || 1);
    } catch (err: any) {
      setError(
        err.response?.data?.error ||
          "Could not connect to the backend. Ensure the Flask server is running on port 5001."
      );
    } finally {
      setLoading(false);
    }
  }, [classFilter, page, search]);

  useEffect(() => {
    loadVideos();
  }, [loadVideos]);

  const handleScan = async () => {
    setScanning(true);
    setError(null);
    try {
      await datasetAPI.rescan();
      await loadVideos();
    } catch (err: any) {
      setError(err.response?.data?.error || "Dataset scan failed.");
    } finally {
      setScanning(false);
    }
  };

  const handleSelect = (video: VideoRecord) => {
    setSelected(video);
    setPreviewOpen(true);
    updateState({ selectedVideo: video as any });
  };

  const handleInspect = async (video: VideoRecord) => {
    setInspecting(video.video_id);
    setInspectResult(null);
    try {
      const res = await datasetAPI.inspect({ video_id: video.video_id });
      setInspectResult(res.data.data);
    } catch {
      setInspectResult({ error: "Inspection failed." });
    } finally {
      setInspecting(null);
    }
  };

  const getVideoClass = (video: VideoRecord) => video.class || video.label || "UNKNOWN";

  const totalCount = datasetInfo?.video_counts?.total ?? status?.total_videos ?? 0;
  const realCount = datasetInfo?.video_counts?.real ?? status?.original_count ?? 0;
  const fakeCount = datasetInfo?.video_counts?.fake ?? status?.manipulated_count ?? 0;

  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">Dataset Laboratory</h1>
          <p className="page-subtitle">Browse and inspect the actual video files used in this research. Place genuine facial dataset managed by backend/dataset_index.json (FaceForensics++). Click Scan / Refresh after adding or completing downloads.</p>
        </div>
      </header>

      <div className="stats-grid">
        {[
          { label: "TOTAL VIDEOS", value: totalCount, color: "#4a9eff" },
          { label: "GENUINE (REAL)", value: realCount, color: "#6bcb77" },
          { label: "AI-GENERATED (FAKE)", value: fakeCount, color: "#ff6b6b" },
          { label: "LAST SCAN", value: status?.last_scan ? new Date(status.last_scan).toLocaleTimeString() : "Never", color: "#ffd93d" },
        ].map(({ label, value, color }) => (
          <article className="stat-card" key={label} style={{ borderColor: `${color}55` }}>
            <div className="stat-head"><span className="stat-label">{label}</span></div>
            <div className="stat-value" style={{ color }}>{value}</div>
            <div className="stat-foot"><span className="muted">Dataset snapshot</span><span className="trend-chip up">Live</span></div>
          </article>
        ))}
      </div>

      <Card sx={{ mb: 3 }} className="panel">
        <CardContent>
          <Stack direction={{ xs: "column", sm: "row" }} spacing={2} alignItems="center">
            <FolderOpen sx={{ color: "#3b82f6" }} />
            <Box sx={{ flexGrow: 1 }}>
              <Typography variant="subtitle2">Dataset Directories</Typography>
              <Typography variant="caption" color="text.secondary">
                {datasetInfo?.source || "FaceForensics++"} · {datasetInfo?.citation || "Rössler et al. (2019)"}
              </Typography>
            </Box>
            <Button
              variant="outlined"
              startIcon={scanning ? <CircularProgress size={16} /> : <Refresh />}
              onClick={handleScan}
              disabled={scanning || loading}
            >
              {scanning ? "Scanning…" : "Scan / Refresh"}
            </Button>
          </Stack>
          {scanning && <LinearProgress sx={{ mt: 2 }} />}
        </CardContent>
      </Card>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }} onClose={() => setError(null)}>
          {error}
        </Alert>
      )}

      <Card className="panel">
        <CardContent>
          <Typography variant="h6" gutterBottom sx={{ display: "flex", alignItems: "center", gap: 1 }}>
            <VideoFile color="primary" />
            Video Library
          </Typography>

          <Stack direction={{ xs: "column", sm: "row" }} spacing={2} sx={{ mb: 2 }}>
            <Stack direction="row" spacing={1}>
              {(["ALL", "REAL", "FAKE"] as ClassFilter[]).map((f) => (
                <Button
                  key={f}
                  size="small"
                  variant={classFilter === f ? "contained" : "outlined"}
                  color={f === "REAL" ? "success" : f === "FAKE" ? "error" : "primary"}
                  onClick={() => {
                    setClassFilter(f);
                    setPage(1);
                  }}
                >
                  {f === "ALL"
                    ? `All (${totalCount})`
                    : f === "REAL"
                    ? `Genuine (${realCount})`
                    : `AI-Generated (${fakeCount})`}
                </Button>
              ))}
            </Stack>
            <TextField
              size="small"
              label="Search by filename"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(1);
              }}
              sx={{ minWidth: 240 }}
            />
            <IconButton onClick={loadVideos} disabled={loading} title="Reload">
              <Refresh />
            </IconButton>
          </Stack>

          {loading && <LinearProgress sx={{ mb: 2 }} />}

          {!loading && videos.length === 0 && (
            <Box sx={{ py: 3, textAlign: "center" }}>
              <Typography color="text.secondary">No videos matched the current filters.</Typography>
            </Box>
          )}

          {!loading && videos.length > 0 && (
            <TableContainer>
              <Table>
                <TableHead>
                  <TableRow>
                    <TableCell>Filename</TableCell>
                    <TableCell>Class</TableCell>
                    <TableCell>Resolution</TableCell>
                    <TableCell>FPS</TableCell>
                    <TableCell>Duration</TableCell>
                    <TableCell align="right">Actions</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {videos.map((video) => (
                    <TableRow key={video.video_id}>
                      <TableCell>{video.filename}</TableCell>
                      <TableCell>
                        <Chip label={getVideoClass(video)} color={getVideoClass(video) === 'REAL' ? 'success' : 'error'} size="small" />
                      </TableCell>
                      <TableCell>{video.resolution}</TableCell>
                      <TableCell>{fmt(video.fps)}</TableCell>
                      <TableCell>{fmt(video.duration, 2)}s</TableCell>
                      <TableCell align="right">
                        <Stack direction="row" spacing={1} justifyContent="flex-end">
                          <Tooltip title="Inspect metadata">
                            <IconButton onClick={() => handleInspect(video)} size="small">
                              <Info />
                            </IconButton>
                          </Tooltip>
                          <Tooltip title="Open preview">
                            <IconButton onClick={() => handleSelect(video)} size="small">
                              <PlayArrow />
                            </IconButton>
                          </Tooltip>
                        </Stack>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </TableContainer>
          )}

          {totalPages > 1 && (
            <Box sx={{ mt: 2, display: "flex", justifyContent: "center" }}>
              <Pagination
                count={totalPages}
                page={page}
                onChange={(_, value) => setPage(value)}
                color="primary"
              />
            </Box>
          )}

          {inspectResult && (
            <Box sx={{ mt: 3 }}>
              <Divider sx={{ mb: 2 }} />
              <Typography variant="subtitle2" gutterBottom>Inspection Result</Typography>
              <Typography variant="body2" color="text.secondary">
                {inspectResult.error || JSON.stringify(inspectResult, null, 2)}
              </Typography>
            </Box>
          )}
        </CardContent>
      </Card>
    </Box>
  );
};

export default DatasetLab;
