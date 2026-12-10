import type { Benchmarks, ModelInfo, ModelsResponse } from "../types";

type Props = {
  info: ModelInfo | null;
  benchmarks: Benchmarks | null;
  models: ModelsResponse | null;
  error: string | null;
};

function readable(value: unknown): string {
  if (typeof value === "number") {
    return String(Number(value.toFixed(6)));
  }
  if (Array.isArray(value)) {
    return value.map((entry) => readable(entry)).join(", ");
  }
  if (value && typeof value === "object") {
    return Object.entries(value as Record<string, unknown>)
      .map(([key, entry]) => `${key.replace(/_/g, " ")}: ${readable(entry)}`)
      .join(" · ");
  }
  if (value === null || value === undefined) {
    return "not applicable";
  }
  return String(value);
}

export default function ModelView({ info, benchmarks, models, error }: Props) {
  const trufor = models?.models.find((entry) => entry.id === "trufor") ?? null;
  if (error) {
    return (
      <div className="panel" role="alert">
        <h2>Model information unavailable</h2>
        <p>{error}</p>
      </div>
    );
  }
  if (!info) {
    return (
      <div className="panel">
        <p className="muted">Loading model information…</p>
      </div>
    );
  }

  return (
    <div className="stack">
      <section className="panel" aria-labelledby="model-heading">
        <h1 id="model-heading" className="h1-focus">
          Model and performance
        </h1>
        <p className="muted">{info.task_scope}</p>

        <dl className="facts">
          <div>
            <dt>Checkpoint</dt>
            <dd>
              <code>{info.checkpoint_filename}</code>
            </dd>
          </div>
          <div>
            <dt>SHA-256</dt>
            <dd>
              <code title={info.checkpoint_sha256}>{info.checkpoint_sha256.slice(0, 16)}…</code>
            </dd>
          </div>
          <div>
            <dt>Architecture</dt>
            <dd>{info.architecture}</dd>
          </div>
          <div>
            <dt>Trained epoch</dt>
            <dd>{info.epoch ?? "not recorded"}</dd>
          </div>
          <div>
            <dt>Saved threshold</dt>
            <dd>
              {info.page_threshold}{" "}
              <span className="muted small">
                ({info.threshold_source === "MODEL_PAGE_THRESHOLD" ? "environment override" : "saved in checkpoint"})
              </span>
            </dd>
          </div>
          <div>
            <dt>Tiling</dt>
            <dd>
              {info.crop_side} px crop · stride {info.infer_stride} · top {info.top_pixels} pixels
            </dd>
          </div>
          <div>
            <dt>Parameters</dt>
            <dd>{info.parameter_count.toLocaleString()}</dd>
          </div>
          <div>
            <dt>Checkpoint size</dt>
            <dd>{(info.checkpoint_size_bytes / (1024 * 1024)).toFixed(1)} MB</dd>
          </div>
          <div>
            <dt>Score type</dt>
            <dd>Model score, uncalibrated</dd>
          </div>
        </dl>

        <div className={`alert ${info.parity.reference_found ? "alert-info" : "alert-warn"}`}>
          <p className="alert-title">Inference reference</p>
          <p>{info.parity.message}</p>
          <p className="small">
            The reference file was derived from the training script after training. It contains no training loop and no
            augmentation code.
          </p>
        </div>
      </section>

      <div className="two-col">
        <section className="panel" aria-labelledby="method-heading">
          <h2 id="method-heading">How a page is scored</h2>
          <ol className="steps">
            <li>Decode the page in memory, or rasterize the PDF page locally at the server DPI.</li>
            <li>
              Slide a {info.crop_side} px square crop at stride {info.infer_stride} px. The last row and column are aligned
              to the page edge; crops that cross the border are padded with white.
            </li>
            <li>
              Pass RGB values in [0, 1] to the network. The model applies ImageNet normalization and adds a high-pass
              residual channel itself, so the backend does not normalize again.
            </li>
            <li>
              Each crop returns a one-channel logit map at full crop resolution. Sigmoid converts it to pixel scores, and
              the tile score is the mean of the top {info.top_pixels} pixel probabilities.
            </li>
            <li>
              The page score is the highest tile score. It is compared with the saved threshold of {info.page_threshold}.
            </li>
          </ol>
          <dl className="facts facts-compact">
            {Object.entries(info.tiling).map(([key, value]) => (
              <div key={key}>
                <dt>{key.replace(/_/g, " ")}</dt>
                <dd>{readable(value)}</dd>
              </div>
            ))}
          </dl>
          <p className="field-note">{String(info.tiling.localization)}</p>
        </section>

        <section className="panel" aria-labelledby="data-heading">
          <h2 id="data-heading">Dataset and provenance</h2>
          <dl className="facts facts-compact">
            <div>
              <dt>Dataset</dt>
              <dd>{benchmarks?.dataset?.name ?? "Not supplied in metrics.json"}</dd>
            </div>
            <div>
              <dt>Licence / attribution</dt>
              <dd>{benchmarks?.dataset?.license ?? "Not supplied in metrics.json"}</dd>
            </div>
            <div>
              <dt>Evaluation split</dt>
              <dd>Grouped split of the AIForge-Doc v2 TrainingSet (validation and holdout)</dd>
            </div>
            <div>
              <dt>Metrics file</dt>
              <dd>
                {benchmarks?.metrics_file.available
                  ? `${benchmarks.metrics_file.filename} (${((benchmarks.metrics_file.size_bytes ?? 0) / 1024).toFixed(1)} KB)`
                  : "Not present"}
              </dd>
            </div>
            <div>
              <dt>Predictions file</dt>
              <dd>{benchmarks?.predictions_file.available ? benchmarks.predictions_file.filename : "Not present"}</dd>
            </div>
            <div>
              <dt>History file</dt>
              <dd>{benchmarks?.history_file?.available ? benchmarks.history_file.filename : "Not present"}</dd>
            </div>
          </dl>
          <p className="field-note">
            Metrics are read from the JSON file on the server, never hard-coded. Numbers are withheld when the file names a
            different checkpoint.
          </p>
        </section>
      </div>

      <section className="panel" aria-labelledby="metrics-heading">
        <h2 id="metrics-heading">Reported metrics</h2>
        <div className="alert alert-warn">
          <p className="alert-title">Internal grouped split, not an external test</p>
          <p>{benchmarks?.evaluation_note ?? "Metrics are loaded from the training run's JSON file."}</p>
        </div>

        {!benchmarks && <p className="muted">Loading metrics…</p>}

        {benchmarks && benchmarks.status === "missing" && (
          <div className="alert alert-warn">
            <p className="alert-title">No metrics file</p>
            <p>{benchmarks.message ?? "Place the metrics.json from the training run on the server."}</p>
            <p className="small">
              Expected path: <code>BENCHMARK_METRICS_PATH</code> (default <code>artifacts/benchmarks/metrics.json</code>).
            </p>
          </div>
        )}

        {benchmarks && benchmarks.status === "invalid" && (
          <div className="alert alert-error">
            <p>{benchmarks.message ?? "The metrics file could not be parsed."}</p>
          </div>
        )}

        {benchmarks && benchmarks.status === "stale" && (
          <div className="alert alert-error">
            <p className="alert-title">Metrics withheld</p>
            <p>{benchmarks.message}</p>
            <p className="small">
              Served checkpoint SHA-256 starts with <code>{benchmarks.served_checkpoint?.sha256.slice(0, 12)}</code>.
              Metrics file refers to <code>{benchmarks.claimed_checkpoint?.sha256?.slice(0, 12) ?? "unknown"}</code>.
            </p>
          </div>
        )}

        {benchmarks && benchmarks.status === "unverified_provenance" && (
          <div className="alert alert-warn">
            <p className="alert-title">Provenance unverified</p>
            <p>{benchmarks.message}</p>
          </div>
        )}

        {benchmarks && benchmarks.sections.length > 0 && (
          <div className="metrics-grid">
            {benchmarks.sections.map((section) => (
              <div key={section.id} className="metrics-card">
                <h3>{section.title}</h3>
                <table className="metrics-table">
                  <caption className="visually-hidden">{section.title} metrics</caption>
                  <tbody>
                    {section.metrics.map((metric) => (
                      <tr key={metric.key}>
                        <th scope="row">{metric.label}</th>
                        <td>{metric.display}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="panel" aria-labelledby="baseline-heading">
        <h2 id="baseline-heading">TruFor research baseline</h2>
        <p>
          TruFor is a separate forensic network (RGB plus Noiseprint++) with its own preprocessing. It is used only when
          you select it, and its score is reported on its own.
        </p>
        <dl className="facts facts-compact">
          <div>
            <dt>Status</dt>
            <dd>
              {trufor?.available ? "Installed and ready" : "Not installed on this server"}
              {trufor && !trufor.available && trufor.reason ? ` — ${trufor.reason}` : ""}
            </dd>
          </div>
          <div>
            <dt>Score line</dt>
            <dd>
              {trufor?.score_threshold ?? 0.5}{" "}
              <span className="muted small">
                ({trufor?.score_threshold_note ?? "display line only, not a validated operating point"})
              </span>
            </dd>
          </div>
          <div>
            <dt>Input</dt>
            <dd>
              Whole page, scaled to at most {trufor?.max_side ?? 1280} px on the long side. No tiling.
            </dd>
          </div>
          <div>
            <dt>Licence</dt>
            <dd>Informational and nonprofit research use only — check before any commercial use.</dd>
          </div>
          <div>
            <dt>Official code</dt>
            <dd>
              <a href="https://github.com/grip-unina/TruFor" rel="noreferrer noopener" target="_blank">
                github.com/grip-unina/TruFor
              </a>
            </dd>
          </div>
          <div>
            <dt>Reported comparison</dt>
            <dd>
              Zero-shot TruFor AUC 0.599 on AIForge-Doc v2, as reported in the dataset paper. This is not a result measured
              here, and it is not an expected accuracy gain.
            </dd>
          </div>
          <div>
            <dt>Score fusion</dt>
            <dd>None. Scores are never averaged or ensembled by default.</dd>
          </div>
        </dl>
      </section>

      <section className="panel" aria-labelledby="limits-heading">
        <h2 id="limits-heading">Limitations</h2>
        <ul className="warn-list">
          {info.limitations.map((limitation) => (
            <li key={limitation}>{limitation}</li>
          ))}
        </ul>
        <div className="disclaimer" role="note">
          <p>
            This model only screens for patterns associated with AI-inpainted local edits. It cannot verify the issuer,
            prove authenticity, determine intent, or rule out other kinds of tampering. Human review and trusted
            issuer/signature checks are required.
          </p>
        </div>
      </section>
    </div>
  );
}
