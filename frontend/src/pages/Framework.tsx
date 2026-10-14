import React from 'react';
import {
  Box, Card, CardContent, Typography, Grid, Paper
} from '@mui/material';
import { Security, ArrowDownward, ArrowForward } from '@mui/icons-material';

const FrameworkPage: React.FC = () => {
  return (
    <Box className="page-shell">
      <header className="page-header">
        <div>
          <h1 className="page-title">Proposed Defence Framework</h1>
          <p className="page-subtitle">Conceptual framework involving virtual-camera source verification, rPPG physiological verification, and secondary biometric modalities.</p>
        </div>
      </header>

      <Grid container spacing={4} justifyContent="center">
        <Grid item xs={12} md={10}>
          <Card className="panel">
            <CardContent sx={{ p: 5 }}>
              <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 5, justifyContent: 'center' }}>
                <Security color="primary" /> PROPOSED DEFENCE FRAMEWORK
              </Typography>
              
              {/* Flowchart Container */}
              <Box sx={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 2 }}>
                
                <Paper sx={{ p: 2, bgcolor: '#1e293b', border: '1px solid rgba(255,255,255,0.1)', minWidth: 200, textAlign: 'center' }}>
                  <Typography sx={{ fontWeight: 600, letterSpacing: '1px' }}>VIDEO INPUT</Typography>
                </Paper>

                <ArrowDownward color="primary" />

                <Paper sx={{ p: 2, bgcolor: 'rgba(59, 130, 246, 0.1)', border: '1px solid #3b82f6', minWidth: 250, textAlign: 'center' }}>
                  <Typography sx={{ fontWeight: 600, color: '#3b82f6' }}>Virtual Camera Detection</Typography>
                </Paper>

                <Box sx={{ display: 'flex', width: '100%', maxWidth: 500, justifyContent: 'space-between', position: 'relative', my: 2 }}>
                  {/* Left Path */}
                  <Box sx={{ display: 'flex', flexDirection: 'column', alignItems: 'center', flex: 1 }}>
                    <Typography variant="caption" sx={{ color: '#10b981', fontWeight: 700, mb: 1 }}>SAFE</Typography>
                    <ArrowDownward color="success" />
                    <Paper sx={{ mt: 1, p: 2, bgcolor: '#1e293b', border: '1px solid rgba(16, 185, 129, 0.3)', minWidth: 180, textAlign: 'center' }}>
                      <Typography sx={{ fontWeight: 600 }}>rPPG Analysis</Typography>
                    </Paper>
                  </Box>

                  {/* Horizontal connector mock */}
                  <Box sx={{ position: 'absolute', top: 20, left: '25%', right: '25%', borderTop: '2px solid rgba(255,255,255,0.1)', zIndex: -1 }} />

                  {/* Right Path */}
                  <Box sx={{ display: 'flex', flexDirection: 'column', alignItems: 'center', flex: 1 }}>
                    <Typography variant="caption" sx={{ color: '#ef4444', fontWeight: 700, mb: 1 }}>SUSPICIOUS</Typography>
                    <ArrowDownward color="error" />
                    <Paper sx={{ mt: 1, p: 2, bgcolor: '#1e293b', border: '1px solid rgba(239, 68, 68, 0.3)', minWidth: 180, textAlign: 'center' }}>
                      <Typography sx={{ fontWeight: 600 }}>Secondary Verification</Typography>
                    </Paper>
                  </Box>
                </Box>

                <Box sx={{ display: 'flex', width: '100%', maxWidth: 500, justifyContent: 'center', position: 'relative', mt: 2 }}>
                  {/* Arrows joining */}
                  <Box sx={{ display: 'flex', justifyContent: 'space-around', width: '100%', mb: 1 }}>
                    <ArrowDownward sx={{ color: 'rgba(255,255,255,0.3)' }} />
                    <ArrowDownward sx={{ color: 'rgba(255,255,255,0.3)' }} />
                  </Box>
                </Box>

                <Paper sx={{ p: 2, bgcolor: '#1e293b', border: '1px solid rgba(255,255,255,0.1)', minWidth: 200, textAlign: 'center' }}>
                  <Typography sx={{ fontWeight: 700, letterSpacing: '1px' }}>FINAL DECISION</Typography>
                </Paper>

              </Box>

            </CardContent>
          </Card>
        </Grid>
      </Grid>
    </Box>
  );
};

export default FrameworkPage;
