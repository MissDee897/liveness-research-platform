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
  scan: (data: { original_path?: string; manipulated_path?: string; force?: boolean }) =>
    api.post('/dataset/scan', data),
  rescan: (options?: { dry_run?: boolean; force?: boolean }) =>
    api.post('/dataset/rescan', options || {}),
  info: () => api.get('/dataset/info'),
  status: () => api.get('/dataset/status'),
  verifyFiles: () => api.get('/dataset/verify-files'),
  videos: (params?: { class?: string; page?: number; per_page?: number; search?: string }) =>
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

export const liveCameraAPI = {
  devices: () => api.get('/live-camera-devices'),
  start: (data: {
    capture_mode: 'virtual_camera_injection';
    device_name: string;
    dataset_video_id: string;
    attack_type: string;
    detector_config_name: string;
    duration_seconds: number;
    max_frames: number;
  }) => api.post('/live-camera-tests', data),
  status: (testId: string) => api.get(`/live-camera-tests/${testId}`),
};

export const experimentsAPI = {
  list: () => api.get('/experiments'),
  configurations: () => api.get('/experiments/configurations'),
  previewSelection: (config: {
    class: 'REAL' | 'FAKE' | 'BOTH';
    dataset: 'research_dataset' | 'genuine_dataset' | 'ai_dataset';
    max_videos: number;
    random_seed: number;
    balance_mode: 'balanced' | 'natural';
    manipulation_types: string[];
  }) => api.post('/experiments/preview-selection', { config }),
  run: (data: { config: any }) => api.post('/experiments/run', data),
  status: (experimentId: string) => api.get(`/experiments/${experimentId}/status`),
  review: (experimentId: string, data: { decision: 'approved' | 'rejected'; reviewer: string; reason: string }) =>
    api.post(`/experiments/${experimentId}/review`, data),
  pause: (experimentId: string) => api.post(`/experiments/${experimentId}/pause`),
  resume: (experimentId: string) => api.post(`/experiments/${experimentId}/resume`),
  cancel: (experimentId: string) => api.post(`/experiments/${experimentId}/cancel`),
  clear: () => api.delete('/experiments/clear'),
  results: (params?: { experiment_id?: string; device?: string; lighting?: string; class?: string; created_after?: string; created_before?: string }) =>
    api.get('/experiments/results', { params }),
};

export interface ExperimentBatchDesign {
  dataset: 'research_dataset' | 'genuine_dataset' | 'ai_dataset';
  class: 'REAL' | 'FAKE' | 'BOTH';
  max_videos: number;
  random_seed: number;
  balance_mode: 'balanced' | 'natural';
  manipulation_types: string[];
  device_profiles: string[];
  lighting_conditions: string[];
  detector_configurations: string[];
}

export const experimentBatchesAPI = {
  preview: (design: ExperimentBatchDesign) =>
    api.post('/experiment-batches/preview', { design }),
  create: (design: ExperimentBatchDesign) =>
    api.post('/experiment-batches', { design }),
  list: () => api.get('/experiment-batches'),
  status: (batchId: string) => api.get(`/experiment-batches/${batchId}`),
  cancel: (batchId: string) => api.post(`/experiment-batches/${batchId}/cancel`),
  analysis: (batchId: string) => api.get(`/experiment-batches/${batchId}/analysis`),
};

export interface FrameworkAssumptions {
  virtual_camera_detection_rate: number;
  virtual_camera_false_positive_rate: number;
  step_up_attack_stop_rate: number;
}

export const frameworkAPI = {
  evidence: () => api.get('/framework/evidence'),
  whatIf: (data: {
    experiment_id?: string;
    batch_id?: string;
    assumptions: FrameworkAssumptions;
  }) => api.post('/framework/what-if', data),
};

export const analysisAPI = {
  accuracy: (data: { experiment_id: string }) => api.post('/analysis/accuracy', data),
  far: (data: { experiment_id: string }) => api.post('/analysis/far', data),
  frr: (data: { experiment_id: string }) => api.post('/analysis/frr', data),
  anova: (data: { experiment_id: string; variable: string }) => api.post('/analysis/anova', data),
  tukeyHsd: (data: { experiment_id: string; variable: string }) => api.post('/analysis/tukey-hsd', data),
  confusionMatrix: (data: { experiment_id: string }) => api.post('/analysis/confusion-matrix', data),
};

export const logsAPI = {
  get: (params?: { experiment_id?: string }) => api.get('/logs', { params }),
  add: (data: any) => api.post('/logs', data),
};

export const exportAPI = {
  csv: (data: { type: string; data: any[] }) => api.post('/export/csv', data, {
    responseType: 'blob',
  }),
  experiment: (experimentId: string, format: 'csv' | 'json') =>
    api.get(`/export/experiments/${encodeURIComponent(experimentId)}/${format}`, {
      responseType: 'blob',
    }),
  batch: (batchId: string, format: 'csv' | 'json') =>
    api.get(`/export/batches/${encodeURIComponent(batchId)}/${format}`, {
      responseType: 'blob',
    }),
};

export const objectivesAPI = {
  evidence: () => api.get('/objectives/evidence'),
};

export const systemAPI = {
  status: () => api.get('/system/status'),
  health: () => api.get('/health'),
  dashboard: () => api.get('/dashboard'),
  statistics: (experimentId: string) => api.get('/statistics', { params: { experiment_id: experimentId } }),
  security: () => api.get('/security'),
  methodology: () => api.get('/methodology'),
  architecture: () => api.get('/architecture'),
  report: () => api.get('/report'),
  expertFeedback: (data?: any) => data ? api.post('/expert-feedback', data) : api.get('/expert-feedback'),
};