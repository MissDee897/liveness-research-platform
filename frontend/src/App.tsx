import React, { useState } from 'react';
import { BrowserRouter as Router, Routes, Route, Link, useLocation } from 'react-router-dom';
import { createTheme, ThemeProvider } from '@mui/material/styles';
import {
  Box,
  Button,
  Chip,
  CssBaseline,
  IconButton,
  Typography,
} from '@mui/material';

import MenuIcon from '@mui/icons-material/Menu';
import DashboardIcon from '@mui/icons-material/Dashboard';
import VideoFileIcon from '@mui/icons-material/VideoFile';
import ScienceIcon from '@mui/icons-material/Science';
import LightbulbIcon from '@mui/icons-material/Lightbulb';
import DevicesIcon from '@mui/icons-material/Devices';
import BugReportIcon from '@mui/icons-material/BugReport';
import AnalyticsIcon from '@mui/icons-material/Analytics';
import AssessmentIcon from '@mui/icons-material/Assessment';
import SecurityIcon from '@mui/icons-material/Security';
import SearchIcon from '@mui/icons-material/Search';
import NotificationsNoneIcon from '@mui/icons-material/NotificationsNone';
import SettingsIcon from '@mui/icons-material/Settings';
import ArrowForwardIosIcon from '@mui/icons-material/ArrowForwardIos';

import DashboardPage from './pages/Dashboard';
import DatasetLabPage from './pages/DatasetLab';
import ExperimentsPage from './pages/Experiments';
import LightingSimulationPage from './pages/LightingSimulation';
import DeviceSimulationPage from './pages/DeviceSimulation';
import AttackSimulationPage from './pages/AttackSimulation';
import LivenessDetectionPage from './pages/LivenessDetection';
import ResultsPage from './pages/Results';
import FrameworkPage from './pages/Framework';
import { ExperimentProvider, useExperiment } from './context/ExperimentContext';

const theme = createTheme({
  palette: {
    mode: 'dark',
    primary: { main: '#4a9eff', light: '#7bb8ff', dark: '#2a7edf' },
    success: { main: '#6bcb77', light: '#8ad597', dark: '#5aba66' },
    error: { main: '#ff6b6b', light: '#ff9a9a', dark: '#ee5a5a' },
    warning: { main: '#ffd93d', light: '#ffe57c', dark: '#eec82c' },
    info: { main: '#64b5f6', light: '#9fd1ff', dark: '#4ea0ea' },
    background: { default: '#0a0a0f', paper: '#14141f' },
    text: { primary: '#ffffff', secondary: '#8888aa', disabled: '#555566' },
    divider: '#1f1f2e',
  },
  typography: {
    fontFamily: 'Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif',
    h1: { fontSize: '2rem', fontWeight: 700, letterSpacing: '-0.02em' },
    h2: { fontSize: '1.5rem', fontWeight: 600, letterSpacing: '-0.01em' },
    h3: { fontSize: '1.25rem', fontWeight: 600 },
    h4: { fontSize: '1.125rem', fontWeight: 600 },
    body1: { fontSize: '1rem', lineHeight: 1.6 },
    body2: { fontSize: '0.875rem', lineHeight: 1.6 },
    caption: { fontSize: '0.75rem', lineHeight: 1.5 },
  },
  shape: { borderRadius: 12 },
  components: {
    MuiCssBaseline: {
      styleOverrides: {
        body: {
          background: 'radial-gradient(circle at top left, rgba(74, 158, 255, 0.12), transparent 30%), radial-gradient(circle at bottom right, rgba(107, 203, 119, 0.08), transparent 26%), #0a0a0f',
          color: '#ffffff',
        },
        '*': {
          boxSizing: 'border-box',
        },
        a: {
          color: 'inherit',
          textDecoration: 'none',
        },
      },
    },
    MuiButton: {
      styleOverrides: {
        root: {
          borderRadius: 10,
          textTransform: 'none',
          fontWeight: 600,
          letterSpacing: '-0.01em',
          boxShadow: 'none',
          transition: 'all 180ms cubic-bezier(0.4, 0, 0.2, 1)',
          '&:hover': { boxShadow: 'none' },
          '&:active': { transform: 'scale(0.98)' },
        },
        containedPrimary: {
          background: 'linear-gradient(135deg, #4a9eff 0%, #6bcb77 100%)',
          color: '#ffffff',
        },
      },
    },
    MuiCard: {
      styleOverrides: {
        root: {
          background: 'linear-gradient(180deg, rgba(20, 20, 31, 0.96), rgba(10, 10, 15, 0.96))',
          border: '1px solid #2a2a3a',
          borderRadius: 16,
          boxShadow: '0 8px 24px rgba(0, 0, 0, 0.28)',
        },
      },
    },
    MuiChip: {
      styleOverrides: {
        root: {
          borderRadius: 999,
          fontWeight: 600,
          letterSpacing: '0.02em',
        },
      },
    },
    MuiInputBase: {
      styleOverrides: {
        root: {
          borderRadius: 10,
          backgroundColor: 'rgba(255, 255, 255, 0.02)',
          border: '1px solid #2a2a3a',
          color: '#ffffff',
          transition: 'all 180ms ease',
          '&.Mui-focused': {
            borderColor: '#4a9eff',
            boxShadow: '0 0 0 3px rgba(74, 158, 255, 0.14)',
          },
        },
      },
    },
  },
});

const menuItems = [
  { text: 'Dashboard', icon: <DashboardIcon />, path: '/' },
  { text: 'Dataset Laboratory', icon: <VideoFileIcon />, path: '/dataset' },
  { text: 'Experiment Setup', icon: <ScienceIcon />, path: '/experiments' },
  { text: 'Lighting Simulation', icon: <LightbulbIcon />, path: '/lighting-simulation' },
  { text: 'Device Simulation', icon: <DevicesIcon />, path: '/device-simulation' },
  { text: 'Attack Simulation', icon: <BugReportIcon />, path: '/attack-simulation' },
  { text: 'rPPG Analysis', icon: <AnalyticsIcon />, path: '/liveness' },
  { text: 'Results', icon: <AssessmentIcon />, path: '/results' },
  { text: 'Framework', icon: <SecurityIcon />, path: '/framework' },
];

const routeLabels: Record<string, string> = {
  '/': 'Dashboard',
  '/dataset': 'Dataset',
  '/experiments': 'Experiments',
  '/lighting-simulation': 'Lighting Simulation',
  '/device-simulation': 'Device Simulation',
  '/attack-simulation': 'Attack Simulation',
  '/liveness': 'Liveness Detection',
  '/results': 'Results',
  '/framework': 'Security Framework',
};

function AppContent() {
  const [drawerOpen, setDrawerOpen] = useState(true);
  const location = useLocation();
  const { state } = useExperiment();

  const toggleDrawer = () => setDrawerOpen((prev) => !prev);
  const currentTitle = routeLabels[location.pathname] ?? 'Overview';

  return (
    <Box className="app-shell">
      <aside className={`sidebar ${drawerOpen ? 'open' : 'collapsed'}`}>
        <div className="sidebar-header">
          <div className="brand">
            <div className="brand-mark">
              <AnalyticsIcon fontSize="small" />
            </div>
            {drawerOpen && (
              <div className="brand-copy">
                <span className="brand-name">Liveness Lab</span>
                <span className="brand-tag">Research</span>
              </div>
            )}
          </div>
          <IconButton size="small" onClick={toggleDrawer} className="icon-button" aria-label="Toggle menu">
            <MenuIcon fontSize="small" />
          </IconButton>
        </div>

        <nav className="sidebar-nav" aria-label="Main navigation">
          {menuItems.map((item) => {
            const isActive = location.pathname === item.path;
            return (
              <Link
                key={item.text}
                to={item.path}
                className={`nav-item ${isActive ? 'active' : ''}`}
                aria-current={isActive ? 'page' : undefined}
              >
                <span className="nav-item-icon">{item.icon}</span>
                {drawerOpen && <span className="nav-item-label">{item.text}</span>}
              </Link>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div className="profile-card">
            <div className="avatar">LL</div>
            {drawerOpen && (
              <div className="profile-meta">
                <strong>Research Ops</strong>
                <span>Local System</span>
              </div>
            )}
          </div>
        </div>
      </aside>

      <div className="main-panel">
        <header className="topbar">
          <div className="topbar-left">
            <IconButton size="small" onClick={toggleDrawer} className="icon-button" aria-label="Toggle sidebar">
              <MenuIcon fontSize="small" />
            </IconButton>
            <div className="page-title-wrap">
              <span className="topbar-title">Overview</span>
              <span className="breadcrumb">
                <ArrowForwardIosIcon fontSize="inherit" />
                {currentTitle}
              </span>
            </div>
          </div>

          <div className="topbar-right">
            <div className="search-box" role="search">
              <SearchIcon fontSize="small" />
              <input aria-label="Search the application" placeholder="Search dashboard" />
              <span className="kbd">⌘K</span>
            </div>
            <button className="icon-button" type="button" aria-label="Notifications">
              <NotificationsNoneIcon fontSize="small" />
            </button>
            <button className="icon-button" type="button" aria-label="Settings">
              <SettingsIcon fontSize="small" />
            </button>
            <div className="status-pill">
              <span className="status-dot" />
              Local Sys
            </div>
            {state.experimentId && (
              <Chip
                label={`EXPERIMENT ${state.experimentId}`}
                color="primary"
                variant="outlined"
                sx={{ height: 30, borderRadius: 999, fontSize: 11, fontWeight: 700 }}
              />
            )}
          </div>
        </header>

        <main className="content-area">
          <div className="content-container">
            <Routes>
              <Route path="/" element={<DashboardPage />} />
              <Route path="/dataset" element={<DatasetLabPage />} />
              <Route path="/experiments" element={<ExperimentsPage />} />
              <Route path="/lighting-simulation" element={<LightingSimulationPage />} />
              <Route path="/device-simulation" element={<DeviceSimulationPage />} />
              <Route path="/attack-simulation" element={<AttackSimulationPage />} />
              <Route path="/liveness" element={<LivenessDetectionPage />} />
              <Route path="/results" element={<ResultsPage />} />
              <Route path="/framework" element={<FrameworkPage />} />
            </Routes>
          </div>
        </main>
      </div>
    </Box>
  );
}

function App() {
  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <ExperimentProvider>
        <Router>
          <AppContent />
        </Router>
      </ExperimentProvider>
    </ThemeProvider>
  );
}

export default App;