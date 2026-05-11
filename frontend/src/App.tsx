import { useEffect } from "react";
import { Sidebar } from "./components/Sidebar";
import { DataScreen } from "./components/DataScreen";
import { PipelineScreen } from "./components/PipelineScreen";
import { ModelScreen } from "./components/ModelScreen";
import { PredictScreen } from "./components/PredictScreen";
import { ProjectScreen } from "./components/ProjectScreen";
import { SidecarBoot } from "./components/SidecarBoot";
import { useApp } from "./lib/store";
import { onSidecarReady, sidecarStatus } from "./lib/api";

export default function App() {
  const { screen, sidecarReady, setSidecar } = useApp();

  useEffect(() => {
    // Poll once on mount in case the sidecar was already up before the
    // frontend subscribed to the event.
    sidecarStatus().then((s) => {
      if (s.ready && s.port != null) setSidecar(s.port);
    });
    const unlisten = onSidecarReady((port) => setSidecar(port));
    return () => {
      unlisten.then((fn) => fn());
    };
  }, [setSidecar]);

  if (!sidecarReady) {
    return <SidecarBoot />;
  }

  return (
    <div className="flex h-screen w-screen bg-bg text-gray-100">
      <Sidebar />
      <main className="flex-1 overflow-hidden">
        {screen === "data" && <DataScreen />}
        {screen === "pipeline" && <PipelineScreen />}
        {screen === "model" && <ModelScreen />}
        {screen === "predict" && <PredictScreen />}
        {screen === "project" && <ProjectScreen />}
      </main>
    </div>
  );
}
