import { importMainFile } from "./app";
import { printReport } from "./render/report-session";
import {
  exportCurrentPagePdf,
  isDesktopHost,
  openJsonFile,
  printCurrentPage,
} from "./desktop-host";
import {
  importOralFile,
  initializeOralAdenomaPanel,
} from "./oral-adenoma";
import { initializePairedGnn } from "./paired-gnn";
import { initializeOralAxis } from "./oral-axis";
import { errorMessage, requiredElement } from "./dom";


function initializeDesktopFeatures(): void {
  if (!isDesktopHost()) {
    return;
  }

  const mainFileInput = requiredElement<HTMLInputElement>("json-file-input");
  mainFileInput.addEventListener(
    "click",
    (event) => {
      event.preventDefault();
      void importMainFile(async () => (await openJsonFile()).content);
    },
    { capture: true },
  );

  const oralFileInput = document.getElementById("oral-adenoma-file");
  oralFileInput?.addEventListener(
    "click",
    (event) => {
      event.preventDefault();
      void importOralFile(async () => (await openJsonFile()).content);
    },
    { capture: true },
  );

  document.addEventListener("click", (event) => {
    const button = event.target;
    if (!(button instanceof HTMLButtonElement) || button.disabled) return;
    if (button.id !== "desktop-export-pdf" && button.id !== "desktop-print") return;
    void printReport(button.id === "desktop-export-pdf" ? exportCurrentPagePdf : printCurrentPage)
      .catch((error: unknown) => window.alert(errorMessage(error)));
  });
}


window.addEventListener("DOMContentLoaded", () => {
  initializeOralAxis();
  initializeOralAdenomaPanel();
  initializePairedGnn();
  initializeDesktopFeatures();
});
