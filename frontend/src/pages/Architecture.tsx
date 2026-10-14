import React from 'react';
import { Box, Card, CardContent, Grid, Typography } from '@mui/material';

const ArchitecturePage: React.FC = () => (
  <Box>
    <Typography variant="h4" gutterBottom>
      Architecture
    </Typography>
    <Grid container spacing={3}>{[
      ['React research console', 'Route-based MUI interface for dataset inspection, simulations, experiments, results, and analysis.'],
      ['Flask API', 'CORS-enabled REST endpoints coordinate dataset indexing, simulations, liveness detection, experiments, and exports.'],
      ['Processing pipeline', 'OpenCV video processing, device and lighting condition simulation, and the rPPG detector produce auditable outputs.'],
      ['SQLite persistence', 'Experiment metadata and individual result records survive restarts and can be filtered for analysis.'],
    ].map(([title, text]) => <Grid item xs={12} md={6} key={title}><Card><CardContent><Typography variant="h6">{title}</Typography><Typography sx={{ mt: 1 }}>{text}</Typography></CardContent></Card></Grid>)}</Grid>
  </Box>
);

export default ArchitecturePage;
