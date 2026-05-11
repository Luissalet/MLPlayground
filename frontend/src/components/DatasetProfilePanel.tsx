import type { DatasetProfile } from "../lib/api";
import clsx from "clsx";

export function DatasetProfilePanel({
  profile,
  loading,
}: {
  profile: DatasetProfile | null;
  loading: boolean;
}) {
  if (loading) return <div className="p-6 text-sm text-gray-500">Profiling…</div>;
  if (!profile) return null;

  const score = profile.quality.overall_score;
  const grade = gradeFromScore(score);
  const gradeColor =
    grade === "A"
      ? "text-emerald-400"
      : grade === "B"
        ? "text-teal-400"
        : grade === "C"
          ? "text-yellow-400"
          : grade === "D"
            ? "text-orange-400"
            : "text-red-400";

  return (
    <div className="space-y-6 p-6">
      {/* Quality card */}
      <section className="rounded-lg border border-border bg-bg-elevated p-5">
        <div className="flex items-baseline justify-between">
          <h3 className="text-sm font-semibold text-white">Data quality</h3>
          <div>
            <span className={clsx("text-3xl font-bold", gradeColor)}>{grade}</span>
            <span className="ml-2 text-sm text-gray-500">{score.toFixed(1)}/100</span>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-4 gap-3 text-xs">
          <QualityDim label="Completeness" value={profile.quality.completeness} />
          <QualityDim label="Uniqueness" value={profile.quality.uniqueness} />
          <QualityDim label="Consistency" value={profile.quality.consistency} />
          <QualityDim label="Balance" value={profile.quality.balancedness} />
        </div>

        {profile.quality.issues.length > 0 && (
          <div className="mt-4">
            <div className="text-[11px] font-medium uppercase tracking-wide text-gray-500">
              Issues
            </div>
            <ul className="mt-1 space-y-1 text-xs text-yellow-400">
              {profile.quality.issues.map((s, idx) => (
                <li key={idx}>• {s}</li>
              ))}
            </ul>
          </div>
        )}
        {profile.quality.recommendations.length > 0 && (
          <div className="mt-3">
            <div className="text-[11px] font-medium uppercase tracking-wide text-gray-500">
              Recommendations
            </div>
            <ul className="mt-1 space-y-1 text-xs text-emerald-400">
              {profile.quality.recommendations.map((s, idx) => (
                <li key={idx}>• {s}</li>
              ))}
            </ul>
          </div>
        )}
      </section>

      {/* Column stats */}
      <section className="rounded-lg border border-border bg-bg-elevated">
        <div className="border-b border-border px-5 py-3">
          <h3 className="text-sm font-semibold text-white">Columns</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full text-xs">
            <thead>
              <tr className="text-left text-gray-500">
                <th className="px-4 py-2 font-medium">Name</th>
                <th className="px-4 py-2 font-medium">Type</th>
                <th className="px-4 py-2 font-medium">Missing</th>
                <th className="px-4 py-2 font-medium">Unique</th>
                <th className="px-4 py-2 font-medium">Mean</th>
                <th className="px-4 py-2 font-medium">Std</th>
                <th className="px-4 py-2 font-medium">Min</th>
                <th className="px-4 py-2 font-medium">Max</th>
                <th className="px-4 py-2 font-medium">Skew</th>
              </tr>
            </thead>
            <tbody>
              {profile.stats.map((s) => (
                <tr key={s.name} className="border-t border-border/50 text-gray-300">
                  <td className="px-4 py-2 font-mono">{s.name}</td>
                  <td className="px-4 py-2 text-gray-500">{s.type}</td>
                  <td
                    className={clsx(
                      "px-4 py-2",
                      s.null_percentage > 10 && "text-yellow-400",
                    )}
                  >
                    {s.null_count} ({s.null_percentage.toFixed(1)}%)
                  </td>
                  <td className="px-4 py-2">{s.unique_values}</td>
                  <td className="px-4 py-2 font-mono text-gray-400">{fmt(s.mean)}</td>
                  <td className="px-4 py-2 font-mono text-gray-400">{fmt(s.std)}</td>
                  <td className="px-4 py-2 font-mono text-gray-400">{fmt(s.min)}</td>
                  <td className="px-4 py-2 font-mono text-gray-400">{fmt(s.max)}</td>
                  <td className="px-4 py-2 font-mono text-gray-400">{fmt(s.skewness)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Nulls + suggestions */}
      {profile.nulls.length > 0 && (
        <section className="rounded-lg border border-border bg-bg-elevated p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">Missing-value analysis</h3>
          <ul className="space-y-2 text-xs">
            {profile.nulls.map((n) => (
              <li key={n.column} className="text-gray-400">
                <span className="font-mono text-gray-200">{n.column}</span> —{" "}
                <span className="text-yellow-400">{n.mechanism}</span> —{" "}
                {n.null_count} missing ({n.null_percentage.toFixed(1)}%). Try:{" "}
                <span className="text-accent">{n.suggested_imputation.join(", ")}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {profile.normalization.length > 0 && (
        <section className="rounded-lg border border-border bg-bg-elevated p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">
            Suggested normalizations
          </h3>
          <ul className="space-y-2 text-xs">
            {profile.normalization.map((s) => (
              <li key={s.column} className="text-gray-400">
                <span className="font-mono text-gray-200">{s.column}</span> →{" "}
                <span className="text-accent">{s.suggested_method}</span> — {s.reason}
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

function QualityDim({ label, value }: { label: string; value: number }) {
  return (
    <div className="rounded border border-border bg-bg p-2">
      <div className="text-[10px] uppercase tracking-wide text-gray-500">{label}</div>
      <div className="mt-0.5 font-mono text-sm text-white">{value.toFixed(0)}</div>
    </div>
  );
}

function gradeFromScore(score: number): "A" | "B" | "C" | "D" | "F" {
  if (score >= 90) return "A";
  if (score >= 80) return "B";
  if (score >= 65) return "C";
  if (score >= 50) return "D";
  return "F";
}

function fmt(v: number | undefined | null): string {
  if (v == null || Number.isNaN(v)) return "—";
  if (Math.abs(v) >= 1e6 || (Math.abs(v) < 0.01 && v !== 0)) return v.toExponential(2);
  return Number(v).toFixed(3);
}
