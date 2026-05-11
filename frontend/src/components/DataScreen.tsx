import { useEffect, useState } from "react";
import { Upload, Trash2, RefreshCw, FileText } from "lucide-react";
import clsx from "clsx";
import { useApp } from "../lib/store";
import {
  datasetApi,
  uploadDataset,
  type DatasetSummary,
  type DatasetProfile,
} from "../lib/api";
import { DatasetPreview } from "./DatasetPreview";
import { DatasetProfilePanel } from "./DatasetProfilePanel";

export function DataScreen() {
  const { sidecarPort, datasets, setDatasets, activeDatasetId, setActiveDataset } = useApp();
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [profile, setProfile] = useState<DatasetProfile | null>(null);
  const [profileLoading, setProfileLoading] = useState(false);
  const [tab, setTab] = useState<"preview" | "profile">("preview");

  async function refresh() {
    setError(null);
    try {
      const d = await datasetApi.list();
      setDatasets(d);
      if (!activeDatasetId && d.length > 0) setActiveDataset(d[0].id);
    } catch (e: any) {
      setError(e.message);
    }
  }

  useEffect(() => {
    refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!activeDatasetId) {
      setProfile(null);
      return;
    }
    setProfileLoading(true);
    datasetApi
      .profile(activeDatasetId)
      .then(setProfile)
      .catch((e) => setError(e.message))
      .finally(() => setProfileLoading(false));
  }, [activeDatasetId]);

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file || sidecarPort == null) return;
    setUploading(true);
    setError(null);
    try {
      const ds = await uploadDataset(sidecarPort, file);
      await refresh();
      setActiveDataset(ds.id);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  }

  async function handleDelete(id: string) {
    await datasetApi.delete(id);
    if (activeDatasetId === id) setActiveDataset(null);
    await refresh();
  }

  const active: DatasetSummary | undefined = datasets.find((d) => d.id === activeDatasetId);

  return (
    <div className="flex h-full">
      {/* Dataset list */}
      <div className="flex w-72 flex-col border-r border-border bg-bg-elevated">
        <div className="flex items-center justify-between border-b border-border px-4 py-3">
          <h2 className="text-sm font-semibold">Datasets</h2>
          <button
            onClick={refresh}
            title="Refresh"
            className="rounded p-1 text-gray-400 hover:bg-bg-subtle hover:text-gray-200"
          >
            <RefreshCw size={14} />
          </button>
        </div>

        <label
          className={clsx(
            "m-3 flex cursor-pointer items-center justify-center gap-2 rounded-md border border-dashed px-3 py-4 text-xs transition",
            uploading
              ? "border-accent-muted bg-accent-muted/20 text-gray-300"
              : "border-border hover:border-accent hover:bg-bg-subtle text-gray-400 hover:text-gray-200",
          )}
        >
          <Upload size={14} />
          {uploading ? "Uploading…" : "Upload CSV / Excel / Parquet"}
          <input
            type="file"
            accept=".csv,.tsv,.xlsx,.xls,.parquet"
            className="hidden"
            onChange={handleUpload}
            disabled={uploading}
          />
        </label>

        <div className="flex-1 overflow-y-auto px-2 pb-3">
          {datasets.length === 0 && (
            <div className="px-3 py-6 text-center text-xs text-gray-600">
              No datasets yet. Upload a file to get started.
            </div>
          )}
          {datasets.map((d) => (
            <div
              key={d.id}
              className={clsx(
                "group mb-1 flex items-start gap-2 rounded-md px-3 py-2 text-sm transition",
                activeDatasetId === d.id
                  ? "bg-bg-subtle text-white"
                  : "text-gray-400 hover:bg-bg-subtle hover:text-gray-200",
              )}
            >
              <button
                onClick={() => setActiveDataset(d.id)}
                className="flex min-w-0 flex-1 items-start gap-2 text-left"
              >
                <FileText size={14} className="mt-0.5 flex-shrink-0 text-gray-500" />
                <div className="min-w-0">
                  <div className="truncate text-[13px] font-medium">{d.name}</div>
                  <div className="text-[11px] text-gray-500">
                    {d.rows.toLocaleString()} rows × {d.cols} cols
                    {d.is_processed && " · processed"}
                  </div>
                </div>
              </button>
              <button
                onClick={() => handleDelete(d.id)}
                className="flex-shrink-0 rounded p-1 text-gray-600 opacity-0 transition hover:bg-red-500/20 hover:text-red-400 group-hover:opacity-100"
                title="Delete"
              >
                <Trash2 size={13} />
              </button>
            </div>
          ))}
        </div>

        {error && (
          <div className="m-3 rounded border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
            {error}
          </div>
        )}
      </div>

      {/* Main pane */}
      <div className="flex flex-1 flex-col overflow-hidden">
        {!active ? (
          <div className="flex h-full items-center justify-center text-sm text-gray-500">
            Select or upload a dataset.
          </div>
        ) : (
          <>
            <div className="flex items-center justify-between border-b border-border px-6 py-4">
              <div>
                <h1 className="text-lg font-semibold text-white">{active.name}</h1>
                <div className="mt-0.5 text-xs text-gray-500">
                  {active.rows.toLocaleString()} rows · {active.cols} columns
                  {active.parse_report?.notes && active.parse_report.notes.length > 0 && (
                    <span className="ml-2 text-yellow-400">
                      · {active.parse_report.notes.length} parsing note(s)
                    </span>
                  )}
                </div>
              </div>
              <div className="flex gap-2 text-xs">
                <TabBtn active={tab === "preview"} onClick={() => setTab("preview")}>
                  Preview
                </TabBtn>
                <TabBtn active={tab === "profile"} onClick={() => setTab("profile")}>
                  Profile
                </TabBtn>
              </div>
            </div>
            <div className="flex-1 overflow-auto">
              {tab === "preview" ? (
                <DatasetPreview datasetId={active.id} />
              ) : (
                <DatasetProfilePanel profile={profile} loading={profileLoading} />
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

function TabBtn({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      onClick={onClick}
      className={clsx(
        "rounded px-3 py-1.5 transition",
        active
          ? "bg-accent text-white"
          : "bg-bg-subtle text-gray-400 hover:text-gray-200",
      )}
    >
      {children}
    </button>
  );
}
