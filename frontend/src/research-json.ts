import { isDesktopHost, saveJsonFile } from "./desktop-host";

export async function downloadResearchJson(name: string, data: unknown): Promise<void> {
  if (isDesktopHost()) {
    await saveJsonFile(name, data);
    return;
  }
  const blob = new Blob([JSON.stringify(data, null, 2) + "\n"], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = name;
    anchor.click();
  } finally {
    URL.revokeObjectURL(url);
  }
}
