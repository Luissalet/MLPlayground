/**
 * Global UI state. Kept minimal — most data comes from the backend on demand.
 */
import { create } from "zustand";
import type { DatasetSummary } from "./api";

export type Screen = "data" | "pipeline" | "model" | "predict" | "project";

interface AppState {
  sidecarPort: number | null;
  sidecarReady: boolean;
  setSidecar(port: number): void;

  screen: Screen;
  setScreen(s: Screen): void;

  datasets: DatasetSummary[];
  setDatasets(d: DatasetSummary[]): void;

  activeDatasetId: string | null;
  setActiveDataset(id: string | null): void;

  activeModelId: string | null;
  setActiveModel(id: string | null): void;
}

export const useApp = create<AppState>((set) => ({
  sidecarPort: null,
  sidecarReady: false,
  setSidecar: (port) => set({ sidecarPort: port, sidecarReady: true }),

  screen: "data",
  setScreen: (s) => set({ screen: s }),

  datasets: [],
  setDatasets: (d) => set({ datasets: d }),

  activeDatasetId: null,
  setActiveDataset: (id) => set({ activeDatasetId: id }),

  activeModelId: null,
  setActiveModel: (id) => set({ activeModelId: id }),
}));
