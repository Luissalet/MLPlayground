import { useState } from "react";
import { useApp } from "../lib/store";
import { pipelineApi } from "../lib/api";
import { Plus, Play, Trash2 } from "lucide-react";

type NodeType =
  | "source"
  | "impute"
  | "normalize"
  | "one_hot"
  | "drop_columns"
  | "filter_rows"
  | "remove_outliers"
  | "rename_columns"
  | "math_column"
  | "output";

interface NodeDraft {
  id: string;
  type: NodeType;
  config: Record<string, any>;
}

const NODE_TYPES: { type: NodeType; label: string; defaults: Record<string, any> }[] = [
  { type: "source", label: "Source", defaults: {} },
  { type: "impute", label: "Impute missing", defaults: { imputeMethod: "mean", imputeColumns: [] } },
  { type: "normalize", label: "Normalize", defaults: { normMethod: "z-score", normColumns: [] } },
  { type: "one_hot", label: "One-hot encode", defaults: { oneHotColumns: [] } },
  { type: "drop_columns", label: "Drop columns", defaults: { dropColumns: [] } },
  {
    type: "filter_rows",
    label: "Filter rows",
    defaults: { filterColumn: "", filterOp: ">", filterValue: "" },
  },
  {
    type: "remove_outliers",
    label: "Remove outliers",
    defaults: { outlierMethod: "iqr", outlierColumns: [], outlierThreshold: 1.5 },
  },
  {
    type: "rename_columns",
    label: "Rename columns",
    defaults: { renameMap: {} },
  },
  {
    type: "math_column",
    label: "New math column",
    defaults: { mathNewName: "", mathExpression: "" },
  },
  { type: "output", label: "Output", defaults: {} },
];

/**
 * Simple linear pipeline builder. The full node-based DAG editor is planned
 * for a later milestone — this MVP version lets the user chain transformations
 * and run them sequentially.
 */
export function PipelineScreen() {
  const { datasets, activeDatasetId, setActiveDataset } = useApp();
  const [nodes, setNodes] = useState<NodeDraft[]>([
    { id: "src", type: "source", config: {} },
    { id: "out", type: "output", config: {} },
  ]);
  const [saveAs, setSaveAs] = useState("");
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const activeDs = datasets.find((d) => d.id === activeDatasetId);

  function addNode(type: NodeType) {
    const spec = NODE_TYPES.find((n) => n.type === type)!;
    const id = `${type}_${Date.now()}`;
    // Insert before "output"
    const outIdx = nodes.findIndex((n) => n.type === "output");
    const newNodes = [...nodes];
    newNodes.splice(outIdx >= 0 ? outIdx : newNodes.length, 0, {
      id,
      type,
      config: { ...spec.defaults },
    });
    setNodes(newNodes);
  }

  function removeNode(id: string) {
    setNodes(nodes.filter((n) => n.id !== id));
  }

  function updateNode(id: string, config: Record<string, any>) {
    setNodes(nodes.map((n) => (n.id === id ? { ...n, config } : n)));
  }

  async function run() {
    if (!activeDatasetId) return;
    setRunning(true);
    setError(null);
    try {
      // Build edges from the linear order
      const edges = nodes.slice(0, -1).map((n, i) => ({
        source: n.id,
        target: nodes[i + 1].id,
      }));
      const r = await pipelineApi.run({
        dataset_id: activeDatasetId,
        nodes,
        edges,
        save_as: saveAs || null,
      });
      setResult(r);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="flex h-full">
      <div className="flex w-96 flex-col overflow-y-auto border-r border-border bg-bg-elevated p-5">
        <h2 className="text-sm font-semibold text-white">Pipeline</h2>

        <label className="mt-3 block text-[11px] font-medium uppercase tracking-wide text-gray-500">
          Dataset
        </label>
        <select
          value={activeDatasetId ?? ""}
          onChange={(e) => setActiveDataset(e.target.value || null)}
          className="mt-1 w-full rounded border border-border bg-bg px-2 py-1.5 text-xs"
        >
          <option value="">— select —</option>
          {datasets.map((d) => (
            <option key={d.id} value={d.id}>
              {d.name}
            </option>
          ))}
        </select>

        <div className="mt-5 space-y-2">
          {nodes.map((n) => (
            <div key={n.id} className="rounded border border-border bg-bg p-3">
              <div className="flex items-center justify-between">
                <div className="text-xs font-medium text-gray-200">
                  {NODE_TYPES.find((t) => t.type === n.type)?.label}
                </div>
                {n.type !== "source" && n.type !== "output" && (
                  <button
                    onClick={() => removeNode(n.id)}
                    className="rounded p-1 text-gray-500 hover:bg-red-500/20 hover:text-red-400"
                  >
                    <Trash2 size={12} />
                  </button>
                )}
              </div>
              {n.type !== "source" && n.type !== "output" && (
                <NodeConfig
                  node={n}
                  columns={activeDs?.columns ?? []}
                  onChange={(c) => updateNode(n.id, c)}
                />
              )}
            </div>
          ))}
        </div>

        <div className="mt-3">
          <label className="mb-1 block text-[11px] font-medium uppercase tracking-wide text-gray-500">
            Add node
          </label>
          <div className="grid grid-cols-2 gap-1">
            {NODE_TYPES.filter(
              (t) => t.type !== "source" && t.type !== "output",
            ).map((t) => (
              <button
                key={t.type}
                onClick={() => addNode(t.type)}
                className="flex items-center justify-start gap-1 rounded border border-border bg-bg px-2 py-1.5 text-[11px] text-gray-300 hover:border-accent hover:text-white"
              >
                <Plus size={10} />
                {t.label}
              </button>
            ))}
          </div>
        </div>

        <label className="mt-5 block text-[11px] font-medium uppercase tracking-wide text-gray-500">
          Save output as (optional)
        </label>
        <input
          value={saveAs}
          onChange={(e) => setSaveAs(e.target.value)}
          placeholder="processed-dataset"
          className="mt-1 w-full rounded border border-border bg-bg px-2 py-1.5 text-xs"
        />

        <button
          onClick={run}
          disabled={running || !activeDatasetId}
          className="mt-4 flex items-center justify-center gap-2 rounded bg-accent px-4 py-2 text-sm font-medium text-white hover:bg-accent-hover disabled:opacity-40"
        >
          <Play size={14} />
          {running ? "Running…" : "Run pipeline"}
        </button>

        {error && (
          <div className="mt-3 rounded border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
            {error}
          </div>
        )}
      </div>

      <div className="flex-1 overflow-auto p-6">
        {result ? <PipelineResult result={result} /> : (
          <div className="text-sm text-gray-500">Configure a pipeline and click Run.</div>
        )}
      </div>
    </div>
  );
}

function NodeConfig({
  node,
  columns,
  onChange,
}: {
  node: NodeDraft;
  columns: string[];
  onChange: (c: Record<string, any>) => void;
}) {
  const cfg = node.config;

  if (node.type === "impute") {
    return (
      <div className="mt-2 space-y-2 text-[11px]">
        <Select
          label="Strategy"
          value={cfg.imputeMethod}
          options={["mean", "median", "mode", "zero", "drop_rows"]}
          onChange={(v) => onChange({ ...cfg, imputeMethod: v })}
        />
        <ColumnMulti
          label="Columns (empty = all numeric)"
          value={cfg.imputeColumns ?? []}
          options={columns}
          onChange={(v) => onChange({ ...cfg, imputeColumns: v })}
        />
      </div>
    );
  }

  if (node.type === "normalize") {
    return (
      <div className="mt-2 space-y-2 text-[11px]">
        <Select
          label="Method"
          value={cfg.normMethod}
          options={["z-score", "min-max"]}
          onChange={(v) => onChange({ ...cfg, normMethod: v })}
        />
        <ColumnMulti
          label="Columns (empty = all numeric)"
          value={cfg.normColumns ?? []}
          options={columns}
          onChange={(v) => onChange({ ...cfg, normColumns: v })}
        />
      </div>
    );
  }

  if (node.type === "one_hot") {
    return (
      <div className="mt-2 space-y-2 text-[11px]">
        <ColumnMulti
          label="Columns to encode"
          value={cfg.oneHotColumns ?? []}
          options={columns}
          onChange={(v) => onChange({ ...cfg, oneHotColumns: v })}
        />
      </div>
    );
  }

  if (node.type === "drop_columns") {
    return (
      <div className="mt-2 space-y-2 text-[11px]">
        <ColumnMulti
          label="Columns to drop"
          value={cfg.dropColumns ?? []}
          options={columns}
          onChange={(v) => onChange({ ...cfg, dropColumns: v })}
        />
      </div>
    );
  }

  if (node.type === "remove_outliers") {
    return (
      <div className="mt-2 space-y-2 text-[11px]">
        <Select
          label="Method"
          value={cfg.outlierMethod}
          options={["iqr", "zscore"]}
          onChange={(v) => onChange({ ...cfg, outlierMethod: v })}
        />
        <NumField
          label="Threshold"
          value={cfg.outlierThreshold}
          step={0.1}
          onChange={(v) => onChange({ ...cfg, outlierThreshold: v })}
        />
        <ColumnMulti
          label="Columns (empty = all numeric)"
          value={cfg.outlierColumns ?? []}
          options={columns}
          onChange={(v) => onChange({ ...cfg, outlierColumns: v })}
        />
      </div>
    );
  }

  if (node.type === "filter_rows") {
    return (
      <div className="mt-2 space-y-2 text-[11px]">
        <Select
          label="Column"
          value={cfg.filterColumn}
          options={["", ...columns]}
          onChange={(v) => onChange({ ...cfg, filterColumn: v })}
        />
        <Select
          label="Operator"
          value={cfg.filterOp}
          options={[">", "<", ">=", "<=", "==", "!=", "not_null"]}
          onChange={(v) => onChange({ ...cfg, filterOp: v })}
        />
        {cfg.filterOp !== "not_null" && (
          <input
            value={cfg.filterValue ?? ""}
            onChange={(e) => onChange({ ...cfg, filterValue: e.target.value })}
            placeholder="value"
            className="w-full rounded border border-border bg-bg-subtle px-2 py-1"
          />
        )}
      </div>
    );
  }

  if (node.type === "math_column") {
    return (
      <div className="mt-2 space-y-2 text-[11px]">
        <input
          value={cfg.mathNewName ?? ""}
          onChange={(e) => onChange({ ...cfg, mathNewName: e.target.value })}
          placeholder="new column name"
          className="w-full rounded border border-border bg-bg-subtle px-2 py-1"
        />
        <input
          value={cfg.mathExpression ?? ""}
          onChange={(e) => onChange({ ...cfg, mathExpression: e.target.value })}
          placeholder="e.g. col('a') / col('b')"
          className="w-full rounded border border-border bg-bg-subtle px-2 py-1 font-mono"
        />
      </div>
    );
  }

  if (node.type === "rename_columns") {
    return (
      <textarea
        value={JSON.stringify(cfg.renameMap ?? {}, null, 2)}
        onChange={(e) => {
          try {
            onChange({ ...cfg, renameMap: JSON.parse(e.target.value) });
          } catch {
            // ignore parse errors while typing
          }
        }}
        rows={4}
        className="mt-2 w-full rounded border border-border bg-bg-subtle px-2 py-1 font-mono text-[10px]"
        placeholder='{"old": "new"}'
      />
    );
  }

  return null;
}

function Select({
  label, value, options, onChange,
}: { label: string; value: string; options: string[]; onChange: (v: string) => void }) {
  return (
    <div>
      <label className="block text-[10px] text-gray-500">{label}</label>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="w-full rounded border border-border bg-bg-subtle px-2 py-1"
      >
        {options.map((o) => (
          <option key={o} value={o}>{o}</option>
        ))}
      </select>
    </div>
  );
}

function NumField({
  label, value, step, onChange,
}: { label: string; value: number; step?: number; onChange: (v: number) => void }) {
  return (
    <div>
      <label className="block text-[10px] text-gray-500">{label}</label>
      <input
        type="number"
        value={value ?? ""}
        step={step}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full rounded border border-border bg-bg-subtle px-2 py-1"
      />
    </div>
  );
}

function ColumnMulti({
  label, value, options, onChange,
}: { label: string; value: string[]; options: string[]; onChange: (v: string[]) => void }) {
  return (
    <div>
      <label className="block text-[10px] text-gray-500">{label}</label>
      <div className="max-h-24 overflow-y-auto rounded border border-border bg-bg-subtle p-1">
        {options.map((c) => (
          <label key={c} className="flex cursor-pointer items-center gap-1 px-1 text-[10px]">
            <input
              type="checkbox"
              checked={value.includes(c)}
              onChange={(e) =>
                onChange(e.target.checked ? [...value, c] : value.filter((x) => x !== c))
              }
            />
            <span className="font-mono text-gray-400">{c}</span>
          </label>
        ))}
      </div>
    </div>
  );
}

function PipelineResult({ result }: { result: any }) {
  if (!result.success) {
    return (
      <div className="rounded border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300">
        Pipeline failed: {result.error}
      </div>
    );
  }
  const preview = result.preview;
  return (
    <div>
      <div className="mb-4 rounded border border-emerald-500/30 bg-emerald-500/10 px-4 py-2 text-sm text-emerald-300">
        Pipeline succeeded — {preview.rows_total} rows
        {result.saved_dataset_id && " · saved to session"}
      </div>
      <div className="overflow-auto rounded-lg border border-border bg-bg-elevated">
        <table className="min-w-full text-xs">
          <thead className="bg-bg-subtle text-left text-gray-400">
            <tr>
              {preview.columns.map((c: string) => (
                <th key={c} className="px-3 py-2 font-medium">{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {preview.rows.map((r: any, i: number) => (
              <tr key={i} className="border-t border-border/50">
                {preview.columns.map((c: string) => (
                  <td key={c} className="px-3 py-1.5 font-mono text-gray-300">
                    {r[c] == null ? <span className="text-gray-700">null</span> : String(r[c])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
