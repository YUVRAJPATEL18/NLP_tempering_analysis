import { useId } from "react";
import type { PageResult } from "../types";

type Props = {
  page: PageResult;
};

function thresholdSourceLabel(source?: string | null): string {
  if (!source || source === "threshold") {
    return "set when the model was trained";
  }
  if (source === "MODEL_PAGE_THRESHOLD") {
    return "set in this server's settings";
  }
  return source;
}

export default function ScorePanel({ page }: Props) {
  const headingId = useId();
  const scorePercent = Math.min(100, Math.max(0, page.score * 100));
  const thresholdPercent = Math.min(100, Math.max(0, page.threshold * 100));
  const scoreText = String(page.score);
  const thresholdText = String(page.threshold);
  const margin = page.score - page.threshold;

  return (
    <section
      className={`score-card ${page.above_threshold ? "score-card-above" : "score-card-below"}`}
      aria-labelledby={headingId}
    >
      <div className="score-head">
        <h2 id={headingId}>Screening result</h2>
        <span className={`pill ${page.above_threshold ? "pill-attention" : "pill-neutral"}`}>
          {page.above_threshold ? "Above the check line" : "Below the check line"}
        </span>
      </div>

      {page.score_basis === "selected_region" && <p><strong>Partial scan</strong> · Only the outlined area was screened. Run full detail before drawing conclusions.</p>}
      <p className="score-headline">{page.headline}</p>

      <div className="meter" aria-hidden="true">
        <div className="meter-fill" style={{ width: `${scorePercent}%` }} />
        <div className="meter-threshold" style={{ left: `${thresholdPercent}%` }} />
      </div>
      <p className="meter-legend">
        <span>No sign</span>
        <span>Strong sign</span>
      </p>
      <p className="score-compare">
        The bar shows how strongly the model reacted to this page. The thin line is the check line.
      </p>

      <div className="score-actions">
        <h3>What this means</h3>
        <ul>
          {page.top_pixels > 0 ? (
            <>
              <li>The model looks at the page in small areas. Each area gets a score from 0 to 1.</li>
              <li>
                The page keeps the highest area score. When that score reaches the check line, a person should look.
              </li>
            </>
          ) : (
            <>
              <li>The model looks at the whole page once. It gives the page a score from 0 to 1.</li>
              <li>A higher score means a stronger sign of manipulation. At or above the check line, a person should look.</li>
            </>
          )}
          <li>A high score is a warning, not proof. Only a person, or the issuer, can confirm an edit.</li>
        </ul>

        <h3>What to do next</h3>
        <ul>
          <li>Compare this page with the copy you get from the issuer.</li>
          <li>Look at the marked areas in the preview.</li>
          <li>Do not accept or reject the document on this score alone.</li>
        </ul>
      </div>

      <details className="details">
        <summary>Technical details</summary>
        <dl className="detail-list">
          <div>
            <dt>Page score</dt>
            <dd>{scoreText}</dd>
          </div>
          <div>
            <dt>Check line</dt>
            <dd>{thresholdText}</dd>
          </div>
          <div>
            <dt>Decision</dt>
            <dd>{page.above_threshold ? "Above" : "Below"} the check line</dd>
          </div>
          <div>
            <dt>Margin</dt>
            <dd>{margin >= 0 ? "+" : ""}{margin.toExponential(2)}</dd>
          </div>
          <div>
            <dt>Areas checked</dt>
            <dd>{page.tiles_evaluated}</dd>
          </div>
        </dl>
        {page.top_pixels > 0 ? (
          <p className="field-note">
            A score runs from 0 to 1. The check line is {thresholdSourceLabel(page.threshold_source)} and sits very close
            to 1, so only small differences decide the result. Each area is {page.crop_side} × {page.crop_side} pixels, and
            its score is the mean of its {page.top_pixels} highest pixel values. The page score is the highest area score.
            The score is not a probability that the page was edited.
          </p>
        ) : (
          <p className="field-note">
            This page was scored by TruFor as one image, after scaling down when it was larger than the server limit. The
            area scores are the mean of the TruFor map inside each {page.crop_side} × {page.crop_side} window. A score runs
            from 0 to 1. The score is not a probability that the page was edited.
          </p>
        )}
      </details>
    </section>
  );
}
