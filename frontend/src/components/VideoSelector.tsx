import React, { useEffect, useState } from 'react';
import {
  Alert,
  Box,
  Card,
  CardActionArea,
  CardContent,
  Chip,
  CircularProgress,
  Button,
  Pagination,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import { datasetAPI } from '../services/api';

export interface SelectableVideo {
  video_id: string;
  filename: string;
  path: string;
  class: 'REAL' | 'FAKE' | string;
  label?: 'REAL' | 'FAKE' | string;
  duration?: number;
  resolution?: string;
  width?: number;
  height?: number;
}

interface VideoSelectorProps {
  value: SelectableVideo | null;
  onChange: (video: SelectableVideo) => void;
}

const VideoSelector: React.FC<VideoSelectorProps> = ({ value, onChange }) => {
  const [videos, setVideos] = useState<SelectableVideo[]>([]);
  const [videoClass, setVideoClass] = useState<'ALL' | 'REAL' | 'FAKE'>('ALL');
  const [search, setSearch] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(0);
  const [totalVideos, setTotalVideos] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setSearchQuery(search.trim());
      setPage(1);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [search]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    datasetAPI.videos({
      page,
      per_page: 20,
      class: videoClass === 'ALL' ? undefined : videoClass,
      search: searchQuery || undefined,
    })
      .then((response) => {
        if (!active) return;
        const data = response.data.data || {};
        setVideos(data.videos || []);
        setTotalPages(data.total_pages || 0);
        setTotalVideos(data.total || 0);
      })
      .catch(() => {
        if (active) setError('Unable to load videos from the dataset.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [videoClass, page, searchQuery]);

  return (
    <Stack spacing={1.5}>
      <Typography variant="subtitle1" fontWeight={600}>Select a video</Typography>
      <Stack direction="row" spacing={1}>
        {(['ALL', 'REAL', 'FAKE'] as const).map((filter) => (
          <Button
            key={filter}
            size="small"
            variant={videoClass === filter ? 'contained' : 'outlined'}
            color={filter === 'REAL' ? 'success' : filter === 'FAKE' ? 'error' : 'primary'}
            onClick={() => {
              setVideoClass(filter);
              setPage(1);
            }}
          >
            {filter === 'ALL' ? 'All videos' : filter}
          </Button>
        ))}
      </Stack>
      <TextField
        size="small"
        label="Search videos"
        value={search}
        onChange={(event) => setSearch(event.target.value)}
        fullWidth
      />
      {loading && <Box display="flex" justifyContent="center" py={2}><CircularProgress size={24} /></Box>}
      {error && <Alert severity="error">{error}</Alert>}
      {!loading && !error && videos.length === 0 && (
        <Typography color="text.secondary">No matching videos found.</Typography>
      )}
      {!loading && !error && (
        <Typography variant="caption" color="text.secondary">
          {totalVideos.toLocaleString()} matching videos
        </Typography>
      )}
      <Box sx={{ maxHeight: 320, overflowY: 'auto', pr: 0.5 }}>
        <Stack spacing={1}>
          {videos.map((video) => {
            const videoClass = video.class || video.label || 'UNKNOWN';
            const resolution = video.resolution || `${video.width || '?'}x${video.height || '?'}`;
            return (
              <Card
                key={video.video_id}
                variant="outlined"
                sx={{ borderColor: value?.video_id === video.video_id ? 'primary.main' : undefined, borderWidth: value?.video_id === video.video_id ? 2 : 1 }}
              >
                <CardActionArea onClick={() => onChange(video)}>
                  <CardContent sx={{ py: 1.25, '&:last-child': { pb: 1.25 } }}>
                    <Stack direction="row" justifyContent="space-between" alignItems="flex-start" spacing={1}>
                      <Typography variant="body2" fontWeight={600} noWrap>{video.filename}</Typography>
                      <Chip label={videoClass} size="small" color={videoClass === 'REAL' ? 'success' : 'error'} />
                    </Stack>
                    <Typography variant="caption" color="text.secondary">
                      {video.duration ? `${Number(video.duration).toFixed(1)}s` : 'Duration unavailable'} · {resolution}
                    </Typography>
                  </CardContent>
                </CardActionArea>
              </Card>
            );
          })}
        </Stack>
      </Box>
      {totalPages > 1 && (
        <Pagination
          count={totalPages}
          page={page}
          onChange={(_, selectedPage) => setPage(selectedPage)}
          color="primary"
          size="small"
          aria-label="Video pages"
        />
      )}
      {value && <Typography variant="caption" color="primary">Selected: {value.filename}</Typography>}
    </Stack>
  );
};

export default VideoSelector;
