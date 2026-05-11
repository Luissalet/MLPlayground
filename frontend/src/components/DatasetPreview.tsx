import { useEffect, useState } from "react";
import { datasetApi } from "../lib/api";

interface PreviewData {
  total_rows: number;
  columns: string[];
  rows: Record<string, any>[];
}

export function DatasetPreview({ datasetId }: { datasetId: string }) {
  const [data, setData] = useState<PreviewData | null>(null);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(false);
  const LIMIT = 100;

  useEffect(() => {
    setOffset(0);
  }, [datasetId]);

  useEffect(() => {
    setLoading(true);
    datasetApi
      .preview(datasetId, offset, LIMIT)
      .then((d: any) => setData(d))
      .finally(() => setLoading(false));
  }, [datasetId, offset]);

  if (loading && !data) {
    return <div className="p-6 text-sm text-gray-500">Loading preview…</div>;
  }
  if (!data) return null;

  const total = data.total_rows;
  const canPrev = offset > 0;
  const canNext = offset + LIMIT < total;

  return (
    <div className="flex h-full flex-col">
      <div className="flex-1 overflow-auto">
        <table className="min-w-full text-xs">
          <thead className="sticky top-0 bg-bg-elevated">
            <tr>
              <th className="border-b border-border px-3 py-2 text-left font-medium text-gray-500">
                #
              </th>
              {data.columns.map((c) => (
                <th
                  key={c}
                  className="whitespace-nowrap border-b border-border px-3 py-2 text-left font-medium text-gray-300"
                >
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.rows.map((row, i) => (
              <tr key={i} className="border-b border-border/50 hover:bg-bg-subtle/40">
                <td className="px-3 py-1.5 text-gray-600">{offset + i + 1}</td>
                {data.columns.map((c) => (
                  <td
                    key={c}
                    className="whitespace-nowrap px-3 py-1.5 font-mono text-gray-300"
                  >
                    {row[c] === null || row[c] === undefined ? (
                      <span className="text-gray-700">null</span>
                    ) : (
                      String(row[c])
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="flex items-center justify-between border-t border-border bg-bg-elevated px-4 py-2 text-xs text-gray-400">
        <div>
          Rows {offset + 1}–{Math.min(offset + LIMIT, total)} of {total.toLocaleString()}
        </div>
        <div className="flex gap-2">
          <button
            disabled={!canPrev}
            onClick={() => setOffset(Math.max(0, offset - LIMIT))}
            className="rounded bg-bg-subtle px-3 py-1 disabled:opacity-30 hover:bg-border"
          >
            Previous
          </button>
          <button
            disabled={!canNext}
            onClick={() => setOffset(offset + LIMIT)}
            className="rounded bg-bg-subtle px-3 py-1 disabled:opacity-30 hover:bg-border"
          >
            Next
          </button>
        </div>
      </div>
    </div>
  );
}
