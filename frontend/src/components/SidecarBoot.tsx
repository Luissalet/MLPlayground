export function SidecarBoot() {
  return (
    <div className="flex h-screen w-screen items-center justify-center bg-bg text-gray-100">
      <div className="flex flex-col items-center gap-4">
        <div className="h-10 w-10 animate-spin rounded-full border-2 border-accent border-t-transparent" />
        <div className="text-sm text-gray-400">Starting analysis engine…</div>
        <div className="text-xs text-gray-600">
          (first launch can take a few seconds)
        </div>
      </div>
    </div>
  );
}
