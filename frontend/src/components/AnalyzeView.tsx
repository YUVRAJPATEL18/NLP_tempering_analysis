import { useEffect, useId, useRef, useState } from "react";
import { ApiError, inspectDocument, predict } from "../lib/api";
import type { Health, InspectResponse, ModelsResponse, PredictResponse } from "../types";

type Props = {
  health: Health;
  models: ModelsResponse | null;
  onResult: (result: PredictResponse, comparison?: PredictResponse) => void;
  hasResult: boolean;
  onShowResults: () => void;
};

const ACCEPTED = ".png,.jpg,.jpeg,.pdf";
const EXTENSIONS = ["png", "jpg", "jpeg", "pdf"];

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(0)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function AnalyzeView({ health, models, onResult, hasResult, onShowResults }: Props) {
  const inputId = useId();
  const [file, setFile] = useState<File | null>(null);
  const [fast, setFast] = useState(true);
  const [stage, setStage] = useState("");
  const [modelId, setModelId] = useState("unet");
  const [inspect, setInspect] = useState<InspectResponse | null>(null);
  const [selected, setSelected] = useState<number[]>([]);
  const [error, setError] = useState<ApiError | { message: string; hint?: string } | null>(null);
  const [busy, setBusy] = useState<"idle" | "inspecting" | "screening">("idle");
  const [dragActive, setDragActive] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const timer = useRef<number | null>(null);
  const requestRef = useRef(0);

  const limits = inspect?.limits;
  const maxPages = limits?.max_pages_per_request ?? 5;
  const ready = health.ready;
  const trufor = models?.models.find((entry) => entry.id === "trufor") ?? null;
  const truforReady = Boolean(trufor?.available);
  const canScreen = ready || truforReady;

  useEffect(() => {
    if (!ready && truforReady) {
      setModelId("trufor");
    }
  }, [ready, truforReady]);

  useEffect(() => {
    if (busy !== "screening") {
      if (timer.current) {
        window.clearInterval(timer.current);
        timer.current = null;
      }
      setElapsed(0);
      return;
    }
    const started = Date.now();
    timer.current = window.setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 500);
    return () => {
      if (timer.current) {
        window.clearInterval(timer.current);
        timer.current = null;
      }
    };
  }, [busy]);

  async function acceptFile(next: File | null) {
    setError(null);
    setInspect(null);
    setSelected([]);
    setFile(null);
    if (!next) {
      return;
    }
    const extension = next.name.split(".").pop()?.toLowerCase() ?? "";
    if (!EXTENSIONS.includes(extension)) {
      setError({ message: "Unsupported file type. Choose a PNG, JPG, JPEG, or PDF file." });
      return;
    }
    if (health.limits && next.size > health.limits.max_upload_mb * 1024 * 1024) {
      setError({
        message: `That file is ${formatBytes(next.size)}, above the ${health.limits.max_upload_mb} MB limit.`,
        hint: "Reduce the resolution or split the document.",
      });
      return;
    }
    setFile(next);
    setBusy("inspecting");
    try {
      const info = await inspectDocument(next);
      setInspect(info);
      const initial = info.pages.slice(0, info.limits.max_pages_per_request).map((page) => page.page_number);
      setSelected(initial);
      if (info.page_count > info.limits.max_pages_per_request) {
        setError({
          message: `This document has ${info.page_count} pages. Up to ${info.limits.max_pages_per_request} pages can be screened per request.`,
          hint: "Select the pages to screen, or analyze the document in several requests.",
        });
      }
    } catch (caught) {
      if (caught instanceof ApiError) {
        setError({ message: caught.message, hint: caught.hint ?? undefined });
      } else {
        setError({ message: "The file could not be inspected." });
      }
      setFile(null);
    } finally {
      setBusy("idle");
    }
  }

  function togglePage(pageNumber: number) {
    setSelected((current) => {
      if (current.includes(pageNumber)) {
        return current.filter((value) => value !== pageNumber);
      }
      if (current.length >= maxPages) {
        return current;
      }
      return [...current, pageNumber].sort((a, b) => a - b);
    });
  }

  async function runScreening() {
    if (!file || selected.length === 0 || busy !== "idle") {
      return;
    }
    setError(null);
    setBusy("screening");
    const requestId = ++requestRef.current;
    try {
      const compare = modelId === "side_by_side";
      setStage(compare ? "1 of 2 · U-Net" : modelId === "unet" ? "U-Net" : "TruFor");
      const result = await predict(file, selected, compare ? "unet" : modelId, undefined, fast);
      if (requestId !== requestRef.current) return;
      if (compare) setStage("2 of 2 · TruFor");
      const other = compare ? await predict(file, selected, "trufor", undefined, fast) : undefined;
      if (requestId !== requestRef.current) {
        return;
      }
      onResult(result, other);
    } catch (caught) {
      if (requestId !== requestRef.current) {
        return;
      }
      if (caught instanceof ApiError) {
        setError({ message: caught.message, hint: caught.hint ?? undefined });
      } else {
        setError({ message: "Screening failed." });
      }
    } finally {
      if (requestId === requestRef.current) {
        setBusy("idle");
      }
    }
  }

  function onDrop(event: React.DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    setDragActive(false);
    const dropped = event.dataTransfer.files?.[0] ?? null;
    void acceptFile(dropped);
  }

  return (
    <div className="stack">
      <section className="panel" aria-labelledby="upload-heading">
        <div className="panel-head">
          <div>
            <h2 id="upload-heading">Analyze a document page</h2>
            <p className="muted">
              Screen one page image or selected pages of a PDF for patterns linked to AI-inpainted local edits.
            </p>
          </div>
          {hasResult && (
            <button type="button" className="btn btn-quiet" onClick={onShowResults}>
              View last result
            </button>
          )}
        </div>

        <label
          htmlFor={inputId}
          className={`dropzone${dragActive ? " dropzone-active" : ""}${!canScreen ? " dropzone-disabled" : ""}`}
          onDragOver={(event) => {
            event.preventDefault();
            if (canScreen && busy === "idle") {
              setDragActive(true);
            }
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={canScreen && busy === "idle" ? onDrop : (event) => event.preventDefault()}
        >
          <span className="dropzone-title">Drop a file here, or browse</span>
          <span className="muted">
            PNG, JPG, JPEG, PDF
            {health.limits ? ` · up to ${health.limits.max_upload_mb} MB · up to ${health.limits.max_pdf_pages} PDF pages` : ""}
          </span>
          <input
            id={inputId}
            type="file"
            accept={ACCEPTED}
            disabled={!canScreen || busy !== "idle"}
            className="visually-hidden"
            onChange={(event) => {
              void acceptFile(event.target.files?.[0] ?? null);
              event.target.value = "";
            }}
          />
        </label>
                  {!canScreen && <p className="field-note">Screening is disabled until a model is configured.</p>}

        <div aria-live="polite" className="status-region">
          {busy === "inspecting" && <p className="status-line">Reading the document structure…</p>}
          {busy === "screening" && (
            <div>
              <p className="status-line">
                {stage} · Screening {selected.length === 1 ? "1 page" : `${selected.length} pages`} on the server… {elapsed > 0 ? `${elapsed}s` : ""}
              </p>
              <div className="progress" role="progressbar" aria-label="Screening in progress">
                <div className="progress-bar" />
              </div>
            </div>
          )}
        </div>

        {error && (
          <div className="alert alert-error" role="alert">
            <p>{error.message}</p>
            {"hint" in error && error.hint && <p className="alert-hint">{error.hint}</p>}
          </div>
        )}
      </section>

      {file && inspect && (
        <section className="panel" aria-labelledby="selection-heading">
          <div className="panel-head">
            <div>
              <h2 id="selection-heading">Selected file</h2>
              <p className="muted">
                {file.name} · {formatBytes(file.size)} · {inspect.kind === "pdf" ? `${inspect.page_count} page PDF` : "single image"}
              </p>
            </div>
            <button
              type="button"
              className="btn btn-quiet"
              onClick={() => {
                setFile(null);
                setInspect(null);
                setSelected([]);
                setError(null);
              }}
            >
              Remove
            </button>
          </div>

          {inspect.kind === "pdf" && inspect.page_count > 1 ? (
            <fieldset className="fieldset">
              <legend>
                Pages to screen ({selected.length} of {inspect.page_count} selected, maximum {maxPages} per request)
              </legend>
              <div className="page-grid">
                {inspect.pages.map((page) => {
                  const checked = selected.includes(page.page_number);
                  const disabled = !checked && selected.length >= maxPages;
                  return (
                    <label key={page.page_number} className={`page-chip${disabled ? " page-chip-disabled" : ""}`}>
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={disabled}
                        onChange={() => togglePage(page.page_number)}
                      />
                      <span>Page {page.page_number}</span>
                      <span className="page-meta">
                        {page.width}×{page.height}
                      </span>
                    </label>
                  );
                })}
              </div>
              <p className="field-note">
                PDF pages are rasterized locally at {inspect.render_dpi ?? 200} DPI by the server. Higher DPI gives more detail
                and takes longer.
              </p>
            </fieldset>
          ) : (
            <p className="field-note">
              Original image size is {inspect.pages[0]?.width}×{inspect.pages[0]?.height} pixels.
            </p>
          )}

          <fieldset className="fieldset" disabled={busy !== "idle"}>
            <legend>Model</legend>
            <div className="model-options">
              <label className="model-option">
                <input
                  type="radio"
                  name="model"
                  value="unet"
                  checked={modelId === "unet"}
                  onChange={() => setModelId("unet")}
                />
                <span>
                  <strong>U-Net</strong>
                  <span className="muted small">
                    ResNet-34 encoder · AI-inpainted edits · trained on AIForge-Doc v2
                  </span>
                </span>
              </label>
              <label className={`model-option${truforReady ? "" : " model-option-disabled"}`}>
                <input
                  type="radio"
                  name="model"
                  value="trufor"
                  disabled={!truforReady}
                  checked={modelId === "trufor"}
                  onChange={() => setModelId("trufor")}
                />
                <span>
                  <strong>TruFor (research baseline)</strong>
                  <span className="muted small">
                    {truforReady
                      ? "Official model · general forgery signal · nonprofit research licence"
                      : "Not installed on this server. It needs TRUFOR_CODE_PATH and TRUFOR_WEIGHTS_PATH."}
                  </span>
                </span>
              </label>
              <label className={`model-option${ready && truforReady ? "" : " model-option-disabled"}`}>
                <input type="radio" name="model" value="side_by_side" disabled={!ready || !truforReady}
                  checked={modelId === "side_by_side"} onChange={() => setModelId("side_by_side")} />
                <span>
                  <strong>Side-by-side</strong>
                  <span className="muted small">
                    Compare U-Net and TruFor on the same pages. Runs in two steps with separate heatmaps.
                  </span>
                </span>
              </label>
            </div>
            <label className="quick-option">
              <input type="checkbox" checked={fast} onChange={e => setFast(e.target.checked)} />
              <span><strong>Fast scan</strong> · {modelId !== "trufor" && "U-Net checks one selected 256 × 256 region at original resolution. "}
              {modelId !== "unet" && "TruFor checks a 160 px overview. "}
              This can miss edits. Uncheck for full detail.</span>
            </label>
            {modelId !== "unet" && (
              <p className="field-note">TruFor processes up to {fast ? 160 : trufor?.max_side ?? 1280} px on the long edge.
              Its 0.5 line is a visual guide. Guillaro et al., CVPR 2023 · informational and nonprofit use only.</p>
            )}
          </fieldset>

          <div className="actions">
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void runScreening()}
              disabled={!canScreen || busy !== "idle" || selected.length === 0}
            >
              Run screening
            </button>
            <span className="muted">Scores are uncalibrated model scores. A human must review every result.</span>
          </div>
        </section>
      )}

      <section className="panel panel-muted" aria-labelledby="privacy-heading">
        <h2 id="privacy-heading">Privacy</h2>
        <p>
          Documents are uploaded to this server, processed locally, and not retained or logged. The web framework may
          buffer an upload in a temporary file while the request is parsed; that buffer is closed when the request ends.
          The server keeps no copy after the response; this browser keeps the result only until you reload. Page previews
          travel inside the response so you can inspect them without a stored file. Page heatmaps are model output and are
          not stored. PDF rendering happens on this server with PyMuPDF, not with a third-party API.
        </p>
        <p className="muted">
          Do not screen documents you are not allowed to process. This tool gives no legal or compliance assurance.
        </p>
      </section>
    </div>
  );
}
