import { useState } from "react";
import { Save, FolderOpen, Eraser } from "lucide-react";
import { save, open } from "@tauri-apps/plugin-dialog";
import { readFile, writeFile } from "@tauri-apps/plugin-fs";
import { useApp } from "../lib/store";
import { projectApi } from "../lib/api";

/**
 * Save / load .mlpx project files. Uses the native OS dialog via Tauri,
 * then streams bytes through the sidecar's /projects/{save,load} endpoints.
 */
export function ProjectScreen() {
  const { sidecarPort, setDatasets, setActiveDataset, setActiveModel } = useApp();
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  async function onSave() {
    if (!sidecarPort) return;
    setBusy(true);
    setMsg(null);
    setErr(null);
    try {
      const path = await save({
        defaultPath: "project.mlpx",
        filters: [{ name: "ML Playground", extensions: ["mlpx"] }],
      });
      if (!path) return;
      const resp = await fetch(
        `http://127.0.0.1:${sidecarPort}/projects/save?filename=${encodeURIComponent(
          (path as string).split(/[\\/]/).pop() ?? "project",
        )}`,
        { method: "POST" },
      );
      const blob = await resp.arrayBuffer();
      await writeFile(path as string, new Uint8Array(blob));
      setMsg(`Saved to ${path}`);
    } catch (e: any) {
      setErr(e.message ?? String(e));
    } finally {
      setBusy(false);
    }
  }

  async function onLoad() {
    if (!sidecarPort) return;
    setBusy(true);
    setMsg(null);
    setErr(null);
    try {
      const picked = await open({
        multiple: false,
        filters: [{ name: "ML Playground", extensions: ["mlpx"] }],
      });
      if (!picked) return;
      const path = picked as string;
      const bytes = await readFile(path);
      const form = new FormData();
      form.append("file", new Blob([bytes]), path.split(/[\\/]/).pop() ?? "project.mlpx");
      const resp = await fetch(`http://127.0.0.1:${sidecarPort}/projects/load`, {
        method: "POST",
        body: form,
      });
      if (!resp.ok) throw new Error(await resp.text());
      const j = await resp.json();
      setMsg(
        `Loaded ${j.loaded_datasets} dataset(s) and ${j.loaded_models} model(s) from ${path}`,
      );
      // Reset selection state; next list fetch will populate
      setActiveDataset(null);
      setActiveModel(null);
      setDatasets([]);
    } catch (e: any) {
      setErr(e.message ?? String(e));
    } finally {
      setBusy(false);
    }
  }

  async function onClear() {
    if (!confirm("Clear all datasets and models from the session?")) return;
    setBusy(true);
    try {
      await projectApi.clear();
      setActiveDataset(null);
      setActiveModel(null);
      setDatasets([]);
      setMsg("Session cleared.");
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex h-full items-start justify-center p-10">
      <div className="w-full max-w-xl space-y-4">
        <h2 className="text-lg font-semibold text-white">Project</h2>
        <p className="text-sm text-gray-400">
          Save your current session to a <code>.mlpx</code> file, or load a previous one.
          Everything stays on your machine.
        </p>

        <div className="grid grid-cols-3 gap-3 pt-3">
          <ActionButton icon={Save} label="Save .mlpx" onClick={onSave} disabled={busy} />
          <ActionButton icon={FolderOpen} label="Load .mlpx" onClick={onLoad} disabled={busy} />
          <ActionButton icon={Eraser} label="Clear session" onClick={onClear} disabled={busy} danger />
        </div>

        {msg && (
          <div className="rounded border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-300">
            {msg}
          </div>
        )}
        {err && (
          <div className="rounded border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
            {err}
          </div>
        )}
      </div>
    </div>
  );
}

function ActionButton({
  icon: Icon,
  label,
  onClick,
  disabled,
  danger,
}: {
  icon: React.ElementType;
  label: string;
  onClick: () => void;
  disabled?: boolean;
  danger?: boolean;
}) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className={
        "flex flex-col items-center gap-2 rounded-lg border px-4 py-6 text-xs transition disabled:opacity-40 " +
        (danger
          ? "border-red-500/30 bg-red-500/5 text-red-300 hover:bg-red-500/10"
          : "border-border bg-bg-elevated text-gray-300 hover:border-accent hover:text-white")
      }
    >
      <Icon size={20} />
      {label}
    </button>
  );
}
