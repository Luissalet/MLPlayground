import { Database, GitBranch, Sparkles, Target, FolderOpen } from "lucide-react";
import { useApp, type Screen } from "../lib/store";
import clsx from "clsx";

const nav: Array<{ id: Screen; label: string; icon: React.ElementType; desc: string }> = [
  { id: "data", label: "Data", icon: Database, desc: "Upload and explore datasets" },
  { id: "pipeline", label: "Pipeline", icon: GitBranch, desc: "Clean and transform" },
  { id: "model", label: "Train", icon: Sparkles, desc: "Fit regression models" },
  { id: "predict", label: "Predict", icon: Target, desc: "Use a trained model" },
  { id: "project", label: "Project", icon: FolderOpen, desc: "Save / load .mlpx" },
];

export function Sidebar() {
  const { screen, setScreen } = useApp();

  return (
    <aside className="flex w-60 flex-shrink-0 flex-col border-r border-border bg-bg-elevated">
      <div className="border-b border-border px-5 py-4">
        <div className="text-sm font-semibold tracking-tight text-white">ML Playground</div>
        <div className="text-[11px] text-gray-500">v0.1.0 · local</div>
      </div>
      <nav className="flex flex-1 flex-col gap-1 p-3">
        {nav.map(({ id, label, icon: Icon, desc }) => (
          <button
            key={id}
            onClick={() => setScreen(id)}
            className={clsx(
              "group flex items-start gap-3 rounded-md px-3 py-2 text-left transition",
              screen === id
                ? "bg-bg-subtle text-white"
                : "text-gray-400 hover:bg-bg-subtle hover:text-gray-200",
            )}
          >
            <Icon
              size={18}
              className={clsx(
                "mt-0.5",
                screen === id ? "text-accent" : "text-gray-500 group-hover:text-gray-300",
              )}
            />
            <div>
              <div className="text-sm font-medium">{label}</div>
              <div className="text-[11px] text-gray-500">{desc}</div>
            </div>
          </button>
        ))}
      </nav>
      <div className="border-t border-border p-4 text-[11px] text-gray-500">
        Data stays on your machine.
      </div>
    </aside>
  );
}
