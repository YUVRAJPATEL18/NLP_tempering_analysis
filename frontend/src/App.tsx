import { useEffect, useState } from "react";
import AnalyzeView from "./components/AnalyzeView";
import ModelView from "./components/ModelView";
import ResultsView from "./components/ResultsView";
import SetupBanner from "./components/SetupBanner";
import { ApiError, getBenchmarks, getHealth, getModelInfo, getModels } from "./lib/api";
import type { Benchmarks, Health, ModelInfo, ModelsResponse, PredictResponse } from "./types";

type Tab = "analyze" | "results" | "model";

const TABS: { id: Tab; label: string }[] = [
  { id: "analyze", label: "Analyze" },
  { id: "results", label: "Results" },
  { id: "model", label: "Model & performance" },
];

function messageOf(caught: unknown, fallback: string): string {
  if (caught instanceof ApiError) {
    return caught.hint ? `${caught.message} ${caught.hint}` : caught.message;
  }
  return fallback;
}

export default function App() {
  const [tab, setTab] = useState<Tab>("analyze");
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);
  const [benchmarks, setBenchmarks] = useState<Benchmarks | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [comparison, setComparison] = useState<PredictResponse>();
  const [result, setResult] = useState<PredictResponse | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const status = await getHealth();
        if (cancelled) {
          return;
        }
        setHealth(status);
        try {
          const available = await getModels();
          if (!cancelled) {
            setModels(available);
          }
        } catch {
          // The model selector falls back to the U-Net only.
        }
        if (!status.ready) {
          return;
        }
        try {
          const model = await getModelInfo();
          if (!cancelled) {
            setInfo(model);
          }
        } catch (caught) {
          if (!cancelled) {
            setInfoError(messageOf(caught, "Model information is unavailable."));
          }
        }
        try {
          const bench = await getBenchmarks();
          if (!cancelled) {
            setBenchmarks(bench);
          }
        } catch (caught) {
          if (!cancelled) {
            setBenchmarks(null);
            setInfoError((current) => current ?? messageOf(caught, "Benchmarks are unavailable."));
          }
        }
      } catch (caught) {
        if (!cancelled) {
          setHealthError(messageOf(caught, "The screening server could not be reached."));
        }
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const ready = health?.ready ?? false;

  function showTab(next: Tab) {
    setTab(next);
    window.scrollTo({ top: 0 });
  }

  function handleResult(next: PredictResponse, other?: PredictResponse) {
    setComparison(other);
    setResult(next);
    showTab("results");
  }

  return (
    <div className="app">
      <a className="skip-link" href="#main">
        Skip to main content
      </a>

      <header className="app-header">
        <div className="header-inner">
          <div className="brand">
            <span className="brand-mark" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="1.7">
                <rect x="4" y="2.5" width="16" height="19" rx="2.5" />
                <path d="M8 8h8M8 12h8M8 16h5" strokeLinecap="round" />
                <rect x="11.5" y="14.5" width="6" height="5" strokeDasharray="2 1.6" />
              </svg>
            </span>
            <div>
              <p className="brand-title">Document Alteration Screening</p>
              <p className="brand-sub">AI-inpainted local-edit screening · human review required</p>
            </div>
          </div>

          <div className="header-status">
            <span className={`pill ${ready ? "pill-ready" : "pill-neutral"}`}>
              {health === null && !healthError ? "Checking model…" : null}
              {healthError ? "Server unreachable" : null}
              {health?.ready ? `Model loaded · ${health.checkpoint_filename}` : null}
              {health && !health.ready ? "Model not configured" : null}
            </span>
          </div>
        </div>

        <nav className="tabs" aria-label="Sections">
          <div className="tabs-inner" role="tablist" aria-label="Sections">
            {TABS.map((entry) => {
              const disabled = entry.id === "results" && !result;
              return (
                <button
                  key={entry.id}
                  type="button"
                  role="tab"
                  id={`tab-${entry.id}`}
                  aria-selected={tab === entry.id}
                  aria-controls={`panel-${entry.id}`}
                  aria-disabled={disabled}
                  className={`tab${tab === entry.id ? " tab-active" : ""}${disabled ? " tab-disabled" : ""}`}
                  onClick={() => {
                    if (!disabled) {
                      showTab(entry.id);
                    }
                  }}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      if (!disabled) {
                        showTab(entry.id);
                      }
                    }
                  }}
                >
                  {entry.label}
                  {entry.id === "results" && result && result.pages.some((page) => page.above_threshold) && (
                    <span className="tab-count" aria-hidden="true">
                      {result.pages.filter((page) => page.above_threshold).length}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </nav>
      </header>

      <main id="main" className="main">
        {healthError && (
          <div className="banner banner-error" role="alert">
            <h2>Cannot reach the screening server</h2>
            <p>{healthError}</p>
            <p className="banner-hint">
              Start the API with <code>uvicorn app.main:app --reload --port 8000</code> from the{" "}
              <code>backend</code> directory, then reload this page.
            </p>
          </div>
        )}

        {health && !health.ready && <SetupBanner error={health.setup_error ?? null} />}

        <div role="tabpanel" id="panel-analyze" aria-labelledby="tab-analyze" hidden={tab !== "analyze"}>
          {health && (
            <AnalyzeView
              health={health}
              models={models}
              hasResult={Boolean(result)}
              onShowResults={() => showTab("results")}
              onResult={handleResult}
            />
          )}
          {!health && !healthError && <p className="muted">Checking the model configuration…</p>}
        </div>

        <div role="tabpanel" id="panel-results" aria-labelledby="tab-results" hidden={tab !== "results"}>
          {result ? (
            <ResultsView result={result} comparison={comparison} onNewAnalysis={() => showTab("analyze")} />
          ) : (
            <section className="panel empty-state">
              <h2>No results yet</h2>
              <p className="muted">Screen a document page to see per-page scores and candidate windows here.</p>
              <button type="button" className="btn btn-primary" onClick={() => showTab("analyze")}>
                Go to Analyze
              </button>
            </section>
          )}
        </div>

        <div role="tabpanel" id="panel-model" aria-labelledby="tab-model" hidden={tab !== "model"}>
          <ModelView info={info} benchmarks={benchmarks} models={models} error={infoError} />
        </div>
      </main>

      <footer className="app-footer">
        <div className="footer-inner">
          <p>
            This model only screens for patterns associated with AI-inpainted local edits. It cannot verify the issuer,
            prove authenticity, determine intent, or rule out other kinds of tampering. Human review and trusted
            issuer/signature checks are required.
          </p>
          <p className="muted small">
            Scores are uncalibrated model outputs. Candidate tiles are coarse, and the heatmap is model output, not a
            verified edit mask.
            {health ? ` API ${health.version}.` : ""}
          </p>
        </div>
      </footer>
    </div>
  );
}
