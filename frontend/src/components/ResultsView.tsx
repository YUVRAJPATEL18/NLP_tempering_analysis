import { useEffect, useMemo, useRef, useState } from "react";
import type { PageResult, PredictResponse, RankedTile } from "../types";
import { downloadMarkdownReport } from "../lib/report";
import DocumentViewer from "./DocumentViewer";
import ScorePanel from "./ScorePanel";

type Props = {
  result: PredictResponse;
  comparison?: PredictResponse;
  onNewAnalysis: () => void;
};

export default function ResultsView({ result, comparison, onNewAnalysis }: Props) {
  const [activePage, setActivePage] = useState(result.pages[0]?.page_number ?? 1);
  const [focus, setFocus] = useState<RankedTile | null>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    setActivePage(result.pages[0]?.page_number ?? 1);
    setFocus(null);
  }, [result.request_id, result.pages]);

  useEffect(() => {
    headingRef.current?.focus();
  }, [result.request_id]);

  const page: PageResult | undefined = useMemo(
    () => result.pages.find((candidate) => candidate.page_number === activePage) ?? result.pages[0],
    [result.pages, activePage],
  );

  if (!page) {
    return (
      <div className="panel" role="alert">
        <h2>No page results</h2>
        <p>The response did not contain any analyzed pages.</p>
      </div>
    );
  }

  const other = comparison?.pages.find(p => p.page_number === page.page_number);
  const aboveCount = result.pages.filter((candidate) => candidate.above_threshold).length;

  return (
    <div className="stack">
      <section className="panel">
        <div className="panel-head">
          <div>
            <h1 id="results-heading" ref={headingRef} tabIndex={-1} className="h1-focus">
              {comparison ? "Side-by-side results" : "Screening results"}
            </h1>
            <p className="muted">
              {result.document.kind === "pdf" ? "PDF" : "Image"} · {result.document.page_count}{" "}
              {result.document.page_count === 1 ? "page" : "pages"} · {result.pages.length} analyzed ·{" "}
              {comparison ? "Two independent scores per page" : page.score_basis === "selected_region" ? "Selected region only" : aboveCount === 0
                ? "no page was flagged"
                : `${aboveCount} ${aboveCount === 1 ? "page" : "pages"} flagged for review`}
            </p>
          </div>
          <div className="actions-inline">
            <button type="button" className="btn btn-quiet" onClick={() => downloadMarkdownReport(result)}>
              {comparison ? "U-Net report" : "Download report (.md)"}
            </button>
            {comparison && <button type="button" className="btn btn-quiet" onClick={() => downloadMarkdownReport(comparison)}>TruFor report</button>}
            <button type="button" className="btn btn-quiet" onClick={onNewAnalysis}>
              Screen another document
            </button>
          </div>
        </div>

        {[...result.warnings, ...(comparison?.warnings ?? [])].filter(w => /^(Quick|Fast) scan/.test(w)).map(w => <p key={w}>{w}</p>)}
        {comparison ? <p>Compare the highlighted areas. The scores measure different signals and should never be averaged. TruFor by Guillaro et al., CVPR 2023.</p> :
        <div className="summary-strip">
          <p>
            <strong>Model:</strong> {result.model.checkpoint_filename} · epoch {result.model.epoch ?? "—"} · check line{" "}
            {String(Number(result.model.page_threshold.toFixed(6)))} · files kept on server:{" "}
            {result.document.source_persisted ? "yes" : "no"}
          </p>
          <p className="muted small">
            Request {result.request_id.slice(0, 8)} · {new Date(result.generated_at).toLocaleString()}
          </p>
        </div>}

        {result.pages.length > 1 && (
          <nav className="page-tabs" aria-label="Analyzed pages">
            {result.pages.map((candidate) => (
              <button
                key={candidate.page_number}
                type="button"
                className={`page-tab${candidate.page_number === page.page_number ? " page-tab-active" : ""}`}
                aria-current={candidate.page_number === page.page_number ? "page" : undefined}
                onClick={() => {
                  setActivePage(candidate.page_number);
                  setFocus(null);
                }}
              >
                Page {candidate.page_number}
                <span className={`dot ${candidate.above_threshold ? "dot-attention" : "dot-neutral"}`} aria-hidden="true" />
                <span className="visually-hidden">
                  {candidate.above_threshold ? "flagged for review" : "not flagged"}
                </span>
              </button>
            ))}
          </nav>
        )}
      </section>

      {other ? <div className="comparison-grid">
        {[page, other].map((item, index) => (
          <section className="stack" key={index}>
            <div className="panel">
              <h2>{index ? "TruFor" : "U-Net"} · Page {item.page_number}</h2>
              <p className="muted">{index ? "General manipulation · 0.5 display guide" : "AI inpainting · trained threshold"}</p>
              <strong className="compare-value">{item.score.toFixed(8)}</strong>
              <p>{item.headline}</p>
            </div>
            <DocumentViewer page={item} focus={null} />
            <ScorePanel page={item} />
          </section>
        ))}
      </div> : <div className="results-grid">
        <DocumentViewer page={page} focus={focus} />

        <div className="stack">
          <ScorePanel page={page} />

          <section className="panel" aria-labelledby="tiles-heading">
            <h2 id="tiles-heading">Marked areas</h2>
            {page.candidate_tiles.length === 0 ? (
              <p className="muted">
                                  No area reached the review threshold on this page. You can still show the highest scoring areas with
                  the viewer control above.
              </p>
            ) : (
              <>
                <p className="muted small">
                  Areas that scored at or above the review threshold. Select one to move the page there.
                </p>
                <ol className="window-list">
                  {page.candidate_tiles.map((tile) => (
                    <li key={`${tile.x}-${tile.y}-${tile.rank}`}>
                      <button
                        type="button"
                        className="window-button"
                        onClick={() => setFocus({ ...tile, above_threshold: true })}
                      >
                        <span className="window-rank">#{tile.rank}</span>
                        <span className="window-coords">
                          x {tile.x}–{tile.x + tile.width}, y {tile.y}–{tile.y + tile.height}
                        </span>
                        <span className="window-score">{tile.score.toFixed(3)}</span>
                      </button>
                    </li>
                  ))}
                </ol>
              </>
            )}

            <details className="details">
              <summary>All highest scoring areas on this page</summary>
              <ol className="window-list">
                {page.ranked_tiles.map((tile) => (
                  <li key={`ranked-${tile.x}-${tile.y}-${tile.rank}`}>
                    <button type="button" className="window-button" onClick={() => setFocus(tile)}>
                      <span className="window-rank">#{tile.rank}</span>
                      <span className="window-coords">
                        x {tile.x}, y {tile.y} · {tile.width}×{tile.height}
                      </span>
                      <span className={`window-score ${tile.above_threshold ? "score-strong" : ""}`}>
                        {tile.score.toFixed(3)}
                      </span>
                    </button>
                  </li>
                ))}
              </ol>
            </details>

            <p className="field-note">
              Each area is a {page.crop_side} × {page.crop_side} pixel crop from the screening grid. The heatmap shows
              where the model reacted. It is not a traced edit.
            </p>
          </section>
        </div>
      </div>}

      <section className="panel" aria-labelledby="warnings-heading">
        <h2 id="warnings-heading">Warnings and scope</h2>
        <ul className="warn-list">
          {Array.from(new Set([...result.warnings, ...(comparison?.warnings ?? [])])).map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
        <div className="disclaimer" role="note">
          <p>{result.disclaimer}</p>
        </div>
      </section>
    </div>
  );
}
