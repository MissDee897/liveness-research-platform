/**
 * API Service - Backend communication
 * Academic Research Prototype - Not for Production Use
 */

import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5001/api';
const API_ORIGIN = new URL(API_BASE_URL).origin;

export const mediaUrl = (path: string) => `${API_BASE_URL}/media?path=${encodeURIComponent(path)}`;
export const absoluteMediaUrl = (url: string) => new URL(url, `${API_ORIGIN}/`).toString();

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 300000, // 5 minutes for video processing
  headers: {
    'Content-Type': 'application/json',
  },
});

// Add response interceptor for error handling
api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response) {
      console.error('API Error:', error.response.data);
    } else if (error.request) {
      console.error('No response from server');
    } else {
      console.error('Request error:', error.message);
    }
    return Promise.reject(error);
  }
);

// API endpoints
export const datasetAPI = {
  scan: (data: { original_path: string; manipulated_path: string }) =>
    api.post('/dataset/scan', data),
  rescan: () => api.post('/dataset/rescan', {}),
  info: () => api.get('/dataset/info'),
  status: () => api.get('/dataset/status'),
  videos: (params?: { class?: string; page?: number; per_page?: number }) =>
    api.get('/dataset/videos', { params }),
  metadata: (videoId: string) => api.get(`/dataset/video/${videoId}/metadata`),
  inspect: (data: { video_id: string }) => api.post('/dataset/inspect', data),
};


export const deviceAPI = {
  profiles: () => api.get('/device/profiles'),
  process: (data: { video_path: string; profile: string; custom_params?: any }) =>
    api.post('/device/process', data),
};

export const lightingAPI = {
  profiles: () => api.get('/lighting/profiles'),
  process: (data: { video_path?: string; video_id?: string; profile?: string; lighting_condition?: string; custom_params?: any }) =>
    api.post('/simulate/lighting', data),
};

export const livenessAPI = {
  detect: (data: { video_path: string; config?: any }) =>
    api.post('/liveness/detect', data),
  status: () => api.get('/liveness/status'),
};

export const experimentsAPI = {
  configurations: () => api.get('/experiments/configurations'),
  run: (data: { config: any }) => api.post('/experiments/run', data),
  status: (experimentId: string) => api.get(`/experiments/${experimentId}/status`),
  pause: (experimentId: string) => api.post(`/experiments/${experimentId}/pause`),
  resume: (experimentId: string) => api.post(`/experiments/${experimentId}/resume`),
  cancel: (experimentId: string) => api.post(`/experiments/${experimentId}/cancel`),
  clear: () => api.delete('/experiments/clear'),
  results: (params?: { experiment_id?: string; device?: string; lighting?: string; class?: string; created_after?: string; created_before?: string }) =>
    api.get('/experiments/results', { params }),
};

export const analysisAPI = {
  accuracy: (data: { results: any[] }) => api.post('/analysis/accuracy', data),
  far: (data: { results: any[] }) => api.post('/analysis/far', data),
  frr: (data: { results: any[] }) => api.post('/analysis/frr', data),
  anova: (data: { results: any[]; variable: string }) => api.post('/analysis/anova', data),
  confusionMatrix: (data: { results: any[] }) => api.post('/analysis/confusion-matrix', data),
};

export const logsAPI = {
  get: (params?: { experiment_id?: string }) => api.get('/logs', { params }),
  add: (data: any) => api.post('/logs', data),
};

export const exportAPI = {
  csv: (data: { type: string; data: any[] }) => api.post('/export/csv', data, {
    responseType: 'blob',
  }),
};

export const systemAPI = {
  status: () => api.get('/system/status'),
  health: () => api.get('/health'),
  dashboard: () => api.get('/dashboard'),
  statistics: () => api.get('/statistics'),
  security: () => api.get('/security'),
  methodology: () => api.get('/methodology'),
  architecture: () => api.get('/architecture'),
  report: () => api.get('/report'),
  expertFeedback: (data?: any) => data ? api.post('/expert-feedback', data) : api.get('/expert-feedback'),
};