import React, { createContext, useState, useContext, ReactNode } from 'react';

export interface ExperimentState {
  experimentId: string | null;
  dataset: string;
  videoType: string;
  deviceProfile: string;
  resolution: number;
  frameRate: number;
  compression: number;
  sensorNoise: number;
  lightingCondition: string;
  brightness: number;
  environmentalNoise: number;
  attackType: string;
  injectionSource: string;
  status: string;
  selectedVideo: {
    video_id: string;
    filename: string;
    path: string;
    class: string;
    duration?: number;
    resolution?: string;
  } | null;
  result: any | null;
  confidence: number | null;
}

interface ExperimentContextType {
  state: ExperimentState;
  updateState: (updates: Partial<ExperimentState>) => void;
  startNewExperiment: () => void;
}

const defaultState: ExperimentState = {
  experimentId: null,
  dataset: 'research_dataset',
  videoType: 'both',
  deviceProfile: 'low',
  resolution: 40,
  frameRate: 30,
  compression: 80,
  sensorNoise: 60,
  lightingCondition: 'moderate',
  brightness: 50,
  environmentalNoise: 30,
  attackType: 'video_injection',
  injectionSource: 'obs',
  status: 'IDLE'
  ,selectedVideo: null,
  result: null,
  confidence: null
};

const ExperimentContext = createContext<ExperimentContextType | undefined>(undefined);

export const ExperimentProvider: React.FC<{ children: ReactNode }> = ({ children }) => {
  const [state, setState] = useState<ExperimentState>(() => {
    try {
      const saved = window.localStorage.getItem('livenesslab-experiment');
      return saved ? { ...defaultState, ...JSON.parse(saved) } : defaultState;
    } catch {
      return defaultState;
    }
  });

  const updateState = (updates: Partial<ExperimentState>) => {
    setState((prev) => {
      const next = { ...prev, ...updates };
      window.localStorage.setItem('livenesslab-experiment', JSON.stringify(next));
      return next;
    });
  };

  const startNewExperiment = () => {
    const newId = `EXP-${new Date().getFullYear()}-${String(Math.floor(Math.random() * 1000)).padStart(3, '0')}`;
    setState({ ...defaultState, experimentId: newId, status: 'READY' });
    window.localStorage.setItem('livenesslab-experiment', JSON.stringify({ ...defaultState, experimentId: newId, status: 'READY' }));
  };

  return (
    <ExperimentContext.Provider value={{ state, updateState, startNewExperiment }}>
      {children}
    </ExperimentContext.Provider>
  );
};

export const useExperiment = () => {
  const context = useContext(ExperimentContext);
  if (context === undefined) {
    throw new Error('useExperiment must be used within an ExperimentProvider');
  }
  return context;
};
