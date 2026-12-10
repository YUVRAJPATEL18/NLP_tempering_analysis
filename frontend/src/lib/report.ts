import type { PredictResponse } from "../types";

/**
 * Concise, self-contained report. It never embeds the source document, its page image
 * or the model heatmap.
 */
export function reportToMarkdown(result: PredictResponse): string {
  const lines: string[] = [];
  lines.push("# Document local-edit screening report");
  lines.push("");
  lines.push(`Generated: ${result.generated_at}`);
  lines.push(`Request: ${result.request_id}`);
  lines.push("");
  lines.push("## Model");
  lines.push(`- Checkpoint: ${result.model.checkpoint_filename}`);
  lines.push(`- SHA-256: ${result.model.checkpoint_sha256}`);
  lines.push(`- Architecture: ${result.model.architecture}`);
  lines.push(`- Trained epoch: ${result.model.epoch ?? "not recorded"}`);
  lines.push(
    `- Tiling: ${result.model.crop_side} px white-padded tiles, stride ${result.model.infer_stride}, top ${result.model.top_pixels} pixels`,
  );
  lines.push(
    `- Saved threshold: ${result.model.page_threshold} (${result.model.threshold_source ?? "unknown source"})`,
  );
  lines.push("- Page score = highest tile score. Scores are uncalibrated model scores, not probabilities.");
  lines.push("");
  lines.push("## Document");
  lines.push(`- Type: ${result.document.kind}`);
  lines.push(`- Pages: ${result.document.page_count}`);
  lines.push(`- Analyzed pages: ${result.document.analyzed_pages.join(", ")}`);
  if (result.document.render_dpi) {
    lines.push(`- PDF render DPI: ${result.document.render_dpi}`);
  }
  lines.push(`- Source document retained on server: ${result.document.source_persisted ? "yes" : "no"}`);
  lines.push("");
  lines.push("## Results");
  for (const page of result.pages) {
    lines.push("");
    lines.push(`### Page ${page.page_number}`);
    lines.push(`- Page score: ${page.score.toFixed(6)} (${(page.score * 100).toFixed(2)}%)`);
    lines.push(`- Threshold: ${page.threshold} (${(page.threshold * 100).toFixed(4)}%)`);
    lines.push(`- Result: ${page.headline}`);
    lines.push(`- Tiles scored: ${page.tiles_evaluated}`);
    lines.push(`- Label: ${page.label}`);
    if (page.candidate_tiles.length === 0) {
      lines.push("- Candidate tiles above threshold: none");
    } else {
      lines.push("- Candidate tiles above threshold (coarse crop boxes, not masks):");
      for (const box of page.candidate_tiles) {
        lines.push(
          `  - #${box.rank}: x=${box.x}, y=${box.y}, w=${box.width}, h=${box.height}, score=${box.score.toFixed(6)}`,
        );
      }
    }
  }
  lines.push("");
  lines.push("## Warnings");
  for (const warning of result.warnings) {
    lines.push(`- ${warning}`);
  }
  lines.push("");
  lines.push("## Scope and limits");
  lines.push(result.disclaimer);
  lines.push("");
  lines.push("## Privacy");
  lines.push(result.privacy);
  lines.push("");
  return lines.join("\n");
}

export function downloadMarkdownReport(result: PredictResponse): void {
  const text = reportToMarkdown(result);
  const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  const stamp = result.generated_at.replace(/[:.]/g, "-");
  link.href = url;
  link.download = `screening-report-${stamp}.md`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
