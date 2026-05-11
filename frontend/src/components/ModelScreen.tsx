import { useEffect, useState } from "react";
import { Sparkles, Trash2 } from "lucide-react";
import { useApp } from "../lib/store";
import { modelApi } from "../lib/api";
import clsx from "clsx";

interface BackendSpec {
  name: string;
  display_name: string;
  description: string;
  hyperparameter_schema: Record<string, any>;
}

interface TrainedModelRow {
  id: string;
  backend: string;
  display_name: string;
  features: string[];
  target: string;
  metrics: Record<string, number>;
  hyperparameters: Record<string, any>;
  created_at: number;
  notes: string;
}

export function ModelScreen() {
  const { datasets, activeDatasetId, setActiveDataset } = useApp();
  const [backends, setBackends] = useState<BackendSpec[]>([]);
  const [chosenBackend, setChosenBackend] = useState<string>("linear");
  const [features, setFeatures] = useState<string[]>([]);
  const [target, setTarget] = useState<string | null>(null);
  const [hyper, setHyper] = useState<Record<string, any>>({});
  const [testSize, setTestSize] = useState(0.2);
  const [randomState, setRandomState] = useState(42);
  const [notes, setNotes] = useState("");
  const [training, setTraining] = useState(false);
  const [lastResult, setLastResult] = useState<any>(null);
  const [models, setModels] = useState<TrainedModelRow[]>([]);
  const [error, setError] = useState<string | null>(null);

  const activeDs = datasets.find((d) => d.id === activeDatasetId);

  useEffect(() => {
    modelApi.backends().then((r: any) => {
      setBackends(r.backends);
      // Seed hyperparameters with defaults from the schema
      const initial = r.backends.find((b: BackendSpec) => b.name === chosenBackend);
      if (initial) setHyper(defaultsFor(initial));
    });
    refreshModels();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const spec = backends.find((b) => b.name === chosenBackend);
    if (spec) setHyper(defaultsFor(spec));
  }, [chosenBackend, backends]);

  async function refreshModels() {
    const r = await modelApi.list();
    setModels((r as any).models);
  }

  async function handleTrain() {
    if (!activeDatasetId || !target || features.length === 0) return;
    setTraining(true);
    setError(null);
    try {
      const r = await modelApi.train({
        dataset_id: activeDatasetId,
        backend: chosenBackend,
        features,
        target,
        hyperparameters: hyper,
        test_size: testSize,
        random_state: randomState,
        notes,
      });
      setLastResult(r);
      await refreshModels();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setTraining(false);
    }
  }

  async function handleDelete(id: string) {
    await modelApi.delete(id);
    await refreshModels();
  }

  const currentBackend = backends.find((b) => b.name === chosenBackend);

  return (
    <div className="flex h-full">
      {/* Config column */}
      <div className="flex w-96 flex-col overflow-y-auto border-r border-border bg-bg-elevated p-5">
        <h2 className="text-sm font-semibold text-white">Train model</h2>

        {/* Dataset picker */}
        <Field label="Dataset">
          <select
            value={activeDatasetId ?? ""}
            onChange={(e) => setActiveDataset(e.target.value || null)}
            className="w-full rounded border border-border bg-bg px-2 py-1.5 text-xs text-gray-200"
          >
            <option value="">— select —</option>
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}
              </option>
            ))}
          </select>
        </Field>

        {/* Target */}
        <Field label="Target (y)">
          <select
            value={target ?? ""}
            onChange={(e) => setTarget(e.target.value || null)}
            disabled={!activeDs}
            className="w-full rounded border border-border bg-bg px-2 py-1.5 text-xs text-gray-200 disabled:opacity-50"
          >
            <option value="">— select —</option>
            {activeDs?.columns.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </Field>

        {/* Features */}
        <Field label={`Features (X) — ${features.length} selected`}>
          <div className="max-h-48 overflow-y-auto rounded border border-border bg-bg p-2">
            {activeDs?.columns
              .filter((c) => c !== target)
              .map((c) => (
                <label
                  key={c}
                  className="flex cursor-pointer items-center gap-2 rounded px-1 py-0.5 text-xs text-gray-300 hover:bg-bg-subtle"
                >
                  <input
                    type="checkbox"
                    checked={features.includes(c)}
                    onChange={(e) =>
                      setFeatures(
                        e.target.checked ? [...features, c] : features.filter((f) => f !== c),
                      )
                    }
                  />
                  <span className="font-mono">{c}</span>
                </label>
              ))}
          </div>
        </Field>

        {/* Backend */}
        <Field label="Model family">
          <select
            value={chosenBackend}
            onChange={(e) => setChosenBackend(e.target.value)}
            className="w-full rounded border border-border bg-bg px-2 py-1.5 text-xs text-gray-200"
          >
            {backends.map((b) => (
              <option key={b.name} value={b.name}>
                {b.display_name}
              </option>
            ))}
          </select>
          {currentBackend && (
            <div className="mt-1 text-[11px] text-gray-500">{currentBackend.description}</div>
          )}
        </Field>

        {/* Hyperparameters */}
        {currentBackend && (
          <div className="mt-2">
            <div className="mb-1 text-xs font-medium uppercase tracking-wide text-gray-500">
              Hyperparameters
            </div>
            {Object.entries(currentBackend.hyperparameter_schema).map(([key, schema]) => (
              <HyperParam
                key={key}
                name={key}
                schema={schema as any}
                value={hyper[key]}
                onChange={(v) => setHyper({ ...hyper, [key]: v })}
              />
            ))}
          </div>
        )}

        <Field label="Test size">
          <input
            type="number"
            min={0.05}
            max={0.5}
            step={0.05}
            value={testSize}
            onChange={(e) => setTestSize(parseFloat(e.target.value))}
            className="w-full rounded border border-border bg-bg px-2 py-1.5 text-xs"
          />
        </Field>

        <Field label="Random seed">
          <input
            type="number"
            value={randomState}
            onChange={(e) => setRandomState(parseInt(e.target.value))}
            className="w-full rounded border border-border bg-bg px-2 py-1.5 text-xs"
          />
        </Field>

        <Field label="Notes (optional)">
          <input
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="e.g. baseline run"
            className="w-full rounded border border-border bg-bg px-2 py-1.5 text-xs"
          />
        </Field>

        <button
          onClick={handleTrain}
          disabled={training || !activeDatasetId || !target || features.length === 0}
          className="mt-4 flex items-center justify-center gap-2 rounded bg-accent px-4 py-2 text-sm font-medium text-white transition hover:bg-accent-hover disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Sparkles size={14} />
          {training ? "Training…" : "Train"}
        </button>

        {error && (
          <div className="mt-3 rounded border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
            {error}
          </div>
        )}
      </div>

      {/* Results */}
      <div className="flex-1 overflow-y-auto p-6">
        {lastResult && (
          <section className="mb-6 rounded-lg border border-border bg-bg-elevated p-5">
            <h3 className="mb-3 text-sm font-semibold text-white">Latest training</h3>
            <div className="grid grid-cols-4 gap-4">
              {Object.entries(lastResult.result.metrics).map(([k, v]) => (
                <Metric key={k} label={k} value={v as number} />
              ))}
            </div>
            {lastResult.result.feature_importance && (
              <FeatureImportance fi={lastResult.result.feature_importance} />
            )}
          </section>
        )}

        <section className="rounded-lg border border-border bg-bg-elevated">
          <div className="border-b border-border px-5 py-3">
            <h3 className="text-sm font-semibold text-white">Trained models</h3>
          </div>
          {models.length === 0 ? (
            <div className="px-5 py-8 text-center text-xs text-gray-500">
              No trained models yet.
            </div>
          ) : (
            <table className="min-w-full text-xs">
              <thead className="text-left text-gray-500">
                <tr>
                  <th className="px-4 py-2 font-medium">Model</th>
                  <th className="px-4 py-2 font-medium">Target</th>
                  <th className="px-4 py-2 font-medium">R²</th>
                  <th className="px-4 py-2 font-medium">RMSE</th>
                  <th className="px-4 py-2 font-medium">MAE</th>
                  <th className="px-4 py-2 font-medium">Notes</th>
                  <th className="px-4 py-2"></th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.id} className="border-t border-border/50 text-gray-300">
                    <td className="px-4 py-2">{m.display_name}</td>
                    <td className="px-4 py-2 font-mono">{m.target}</td>
                    <td className="px-4 py-2 font-mono">{fmtMetric(m.metrics.r2)}</td>
                    <td className="px-4 py-2 font-mono">{fmtMetric(m.metrics.rmse)}</td>
                    <td className="px-4 py-2 font-mono">{fmtMetric(m.metrics.mae)}</td>
                    <td className="px-4 py-2 text-gray-500">{m.notes || "—"}</td>
                    <td className="px-4 py-2">
                      <button
                        onClick={() => handleDelete(m.id)}
                        className="rounded p-1 text-gray-500 hover:bg-red-500/20 hover:text-red-400"
                      >
                        <Trash2 size={12} />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      </div>
    </div>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="mt-3">
      <label className="mb-1 block text-[11px] font-medium uppercase tracking-wide text-gray-500">
        {label}
      </label>
      {children}
    </div>
  );
}

function HyperParam({
  name,
  schema,
  value,
  onChange,
}: {
  name: string;
  schema: { type: string; default: any; choices?: any[]; min?: number; max?: number };
  value: any;
  onChange: (v: any) => void;
}) {
  const v = value ?? schema.default;
  return (
    <div className="mt-2">
      <label className="mb-0.5 block text-[11px] text-gray-400">{name}</label>
      {schema.choices ? (
        <select
          value={v}
          onChange={(e) => onChange(e.target.value)}
          className="w-full rounded border border-border bg-bg px-2 py-1 text-xs"
        >
          {schema.choices.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
      ) : schema.type === "boolean" ? (
        <input
          type="checkbox"
          checked={!!v}
          onChange={(e) => onChange(e.target.checked)}
        />
      ) : (
        <input
          type={schema.type === "int" || schema.type === "float" ? "number" : "text"}
          value={v ?? ""}
          step={schema.type === "float" ? 0.001 : 1}
          min={schema.min}
          max={schema.max}
          onChange={(e) => {
            const raw = e.target.value;
            if (schema.type === "int") onChange(raw === "" ? null : parseInt(raw));
            else if (schema.type === "float") onChange(raw === "" ? null : parseFloat(raw));
            else onChange(raw);
          }}
          className="w-full rounded border border-border bg-bg px-2 py-1 text-xs"
        />
      )}
    </div>
  );
}

function Metric({ label, value }: { label: string; value: number }) {
  return (
    <div className="rounded border border-border bg-bg p-3">
      <div className="text-[11px] uppercase tracking-wide text-gray-500">{label}</div>
      <div className="mt-1 font-mono text-lg text-white">{fmtMetric(value)}</div>
    </div>
  );
}

function FeatureImportance({ fi }: { fi: Record<string, number> }) {
  const entries = Object.entries(fi).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const max = Math.max(...entries.map(([, v]) => Math.abs(v)));
  return (
    <div className="mt-4">
      <div className="mb-2 text-[11px] font-medium uppercase tracking-wide text-gray-500">
        Feature importance
      </div>
      <div className="space-y-1">
        {entries.map(([k, v]) => (
          <div key={k} className="flex items-center gap-2 text-xs">
            <div className="w-32 truncate font-mono text-gray-400">{k}</div>
            <div className="flex-1 bg-bg-subtle">
              <div
                className={clsx("h-4", v >= 0 ? "bg-accent" : "bg-red-400")}
                style={{ width: `${(Math.abs(v) / max) * 100}%` }}
              />
            </div>
            <div className="w-16 text-right font-mono text-gray-500">{v.toFixed(3)}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

function fmtMetric(v: number | undefined | null): string {
  if (v == null || Number.isNaN(v)) return "—";
  if (Math.abs(v) >= 1000) return v.toFixed(1);
  return v.toFixed(4);
}

function defaultsFor(spec: BackendSpec): Record<string, any> {
  const out: Record<string, any> = {};
  for (const [k, s] of Object.entries(spec.hyperparameter_schema)) {
    out[k] = (s as any).default;
  }
  return out;
}
