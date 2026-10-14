import React from 'react';
import { Box, Card, CardContent, Grid, Step, StepLabel, Stepper, Typography } from '@mui/material';

const MethodologyPage: React.FC = () => (
  <Box>
    <Typography variant="h4" gutterBottom>
      Methodology
    </Typography>
    <Card><CardContent><Typography variant="h6" gutterBottom>Controlled evaluation protocol</Typography><Typography color="text.secondary">Each indexed video is evaluated with explicit ground-truth labels while device and lighting conditions are varied independently.</Typography><Stepper orientation="vertical" sx={{ mt: 3 }}>{['Index and validate REAL/FAKE source videos', 'Apply the selected device and lighting conditions', 'Extract rPPG features and produce a liveness score', 'Compare the prediction with ground truth', 'Aggregate accuracy, FAR, FRR, and statistical tests'].map((step) => <Step active key={step}><StepLabel>{step}</StepLabel></Step>)}</Stepper></CardContent></Card>
    <Grid container spacing={3} sx={{ mt: 0.5 }}><Grid item xs={12} md={4}><Card><CardContent><Typography variant="h6">Primary metrics</Typography><Typography sx={{ mt: 1 }}>Accuracy, precision, recall, and F1 summarize classification performance.</Typography></CardContent></Card></Grid><Grid item xs={12} md={4}><Card><CardContent><Typography variant="h6">Security metrics</Typography><Typography sx={{ mt: 1 }}>FAR measures attacks accepted as live; FRR measures genuine samples rejected.</Typography></CardContent></Card></Grid><Grid item xs={12} md={4}><Card><CardContent><Typography variant="h6">Comparisons</Typography><Typography sx={{ mt: 1 }}>ANOVA and regression quantify the effect of device and lighting conditions.</Typography></CardContent></Card></Grid></Grid>
  </Box>
);

export default MethodologyPage;
