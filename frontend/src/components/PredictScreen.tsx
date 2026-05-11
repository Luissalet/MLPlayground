import { useEffect, useState } from "react";
import { Target } from "lucide-react";
import { modelApi } from "../lib/api";
import { useApp } from "../lib/store";

interface ModelDetail {
  id: string;
  backend: string;
  display_name: string;
  features: string[];
  target: string;
  hyperparameters: Record<string, any>;
  result: any;
}

export function PredictScreen() {
  const { activeModelId, setActiveModel } = useApp();
  const [models, setModels] = useState<any[]>([]);
  const [detail, setDetail] = useState<ModelDetail | null>(null);
  const [inputs, setInputs] = useState<Record<string, string>>({});
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [predicting, setPredicting] = useState(false);

  useEffect(() => {
    modelApi.list().then((r: any) => setModels(r.models));
  }, []);

  useEffect(() => {
    if (!activeModelId) {
      setDetail(null);
      return;
    }
    modelApi.detail(activeModelId).then((d: any) => {
      setDetail(d);
      const empty: Record<string, string> = {};
      for (const f of d.features) empty[f] = "";
      setInputs(empty);
    });
  }, [activeModelId]);

  async function predict() {
    if (!detail) return;
    setPredicting(true);
    setError(null);
    try {
      const row: Record<string, number> = {};
      for (const [k, v] of Object.entries(inputs)) {
        const n = parseFloat(v);
        if (Number.isNaN(n)) throw new Error(`Invalid number for "${k}"`);
        row[k] = n;
      }
      const r = await modelApi.predict({ model_id: detail.id, rows: [row] });
      setResult(r);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setPredicting(false);
    }
  }

  return (
    <div className="flex h-full">
      <div className="flex w-80 flex-col overflow-y-auto border-r border-border bg-bg-elevated p-5">
        <h2 className="text-sm font-semibold text-white">Predict</h2>

        <label className="mt-3 block text-[11px] font-medium uppercase tracking-wide text-gray-500">
          Model
        </label>
        <select
          value={activeModelId ?? ""}
          onChange={(e) => setActiveModel(e.target.value || null)}
          className="mt-1 w-full rounded border border-border bg-bg px-2 py-1.5 text-xs"
        >
          <option value="">— select —</option>
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.display_name} → {m.target}
            </option>
          ))}
        </select>

        {detail && (
          <div className="mt-5 space-y-2">
            <div className="text-[11px] font-medium uppercase tracking-wide text-gray-500">
              Input features
            </div>
            {detail.features.map((f) => (
              <div key={f}>
                <label className="block text-[11px] text-gray-400 font-mono">{f}</label>
                <input
                  type="number"
                  value={inputs[f] ?? ""}
                  onChange={(e) => setInputs({ ...inputs, [f]: e.target.value })}
                  className="w-full rounded border border-border bg-bg px-2 py-1.5 text-xs"
                />
              </div>
            ))}
            <button
              onClick={predict}
              disabled={predicting}
              className="mt-4 flex w-full items-center justify-center gap-2 rounded bg-accent px-4 py-2 text-sm font-medium text-white hover:bg-accent-hover disabled:opacity-40"
            >
              <Target size={14} />
              {predicting ? "Predicting…" : "Predict"}
            </button>
          </div>
        )}

        {error && (
          <div className="mt-3 rounded border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
            {error}
          </div>
        )}
      </div>

      <div className="flex-1 p-6">
        {result ? (
          <div className="rounded-lg border border-border bg-bg-elevated p-6">
            <div className="text-[11px] uppercase tracking-wide text-gray-500">
              Prediction ({detail?.target})
            </div>
            <div className="mt-2 font-mono text-3xl text-white">
              {Number(result.predictions[0]).toFixed(4)}
            </div>
            {result.uncertainty && (
              <div className="mt-2 text-xs text-gray-400">
                ± {Number(result.uncertainty[0]).toFixed(4)} (1σ)
              </div>
            )}
          </div>
        ) : (
          <div className="text-sm text-gray-500">
            Select a model and fill in feature values to predict.
          </div>
        )}
      </div>
    </div>
  );
}
