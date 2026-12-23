export type SetupError = {
  code: string;
  message: string;
  hint?: string | null;
};

export type Health = {
  status: "ok" | "model_not_configured" | "model_error";
  ready: boolean;
  version: string;
  checkpoint_filename?: string | null;
  page_threshold?: number | null;
  setup_error?: SetupError | null;
  limits?: {
    max_upload_mb: number;
    max_pdf_pages: number;
    max_pages_per_request: number;
    max_page_pixels: number;
    max_tiles_per_page: number;
  };
};

export type InspectResponse = {
  kind: "image" | "pdf";
  page_count: number;
  pages: { page_number: number; width: number; height: number }[];
  render_dpi: number | null;
  limits: {
    max_upload_mb: number;
    max_pdf_pages: number;
    max_pages_per_request: number;
    max_page_pixels: number;
  };
  privacy: string;
};

export type TileBox = {
  x: number;
  y: number;
  width: number;
  height: number;
  score: number;
  rank: number;
};

export type RankedTile = TileBox & { above_threshold: boolean };

export type Preview = {
  mime_type: string;
  width: number;
  height: number;
  scale: number;
  data_base64: string;
};

export type Heatmap = {
  mime_type: string;
  width: number;
  height: number;
  page_width: number;
  page_height: number;
  model_scale: number;
  data_base64: string;
  note: string;
};

export type PageResult = {
  score_basis?: string;
  page_number: number;
  width: number;
  height: number;
  render_dpi: number | null;
  tiles_evaluated: number;
  crop_side: number;
  infer_stride: number;
  top_pixels: number;
  score: number;
  score_kind: "model_score";
  score_is_calibrated_probability: boolean;
  threshold: number;
  threshold_source?: string | null;
  above_threshold: boolean;
  label: "review_recommended" | "no_strong_signal" | "score_unavailable";
  model_input?: { width: number; height: number; resized: boolean };
  headline: string;
  top_tile_scores: number[];
  candidate_tiles: TileBox[];
  ranked_tiles: RankedTile[];
  heatmap: Heatmap;
  preview: Preview;
};

export type PredictResponse = {
  request_id: string;
  generated_at: string;
  model: {
    checkpoint_filename: string;
    checkpoint_sha256: string;
    architecture: string;
    task: string;
    crop_side: number;
    infer_stride: number;
    top_pixels: number;
    page_threshold: number;
    threshold_source?: string | null;
    epoch: number | null;
    val_metrics: Record<string, unknown>;
    score_kind: string;
    score_is_calibrated_probability: boolean;
    metadata_sources: Record<string, string>;
    metadata_notes: string[];
    scoring_rule?: string;
  };
  document: {
    kind: "image" | "pdf";
    page_count: number;
    analyzed_pages: number[];
    render_dpi: number | null;
    source_persisted: boolean;
  };
  pages: PageResult[];
  warnings: string[];
  disclaimer: string;
  privacy: string;
};

export type ModelInfo = {
  checkpoint_filename: string;
  checkpoint_sha256: string;
  architecture: string;
  task: string;
  crop_side: number;
  infer_stride: number;
  top_pixels: number;
  page_threshold: number;
  threshold_source?: string | null;
  epoch: number | null;
  val_metrics: Record<string, unknown>;
  preprocessing: Record<string, unknown>;
  tiling: Record<string, unknown>;
  metadata_sources: Record<string, string>;
  metadata_notes: string[];
  parameter_count: number;
  checkpoint_size_bytes: number;
  task_scope: string;
  score_kind: string;
  score_is_calibrated_probability: boolean;
  limitations: string[];
  parity: {
    architecture: string;
    reference_file: string | null;
    reference_found: boolean;
    assumptions: string[];
    message: string;
  };
};

export type BenchmarkSection = {
  id: string;
  title: string;
  metrics: { key: string; label: string; value: number | boolean; display: string }[];
};

export type ModelEntry = {
  id: string;
  name: string;
  available: boolean;
  status: string;
  reason?: string;
  missing?: string[];
  architecture?: string | null;
  default?: boolean;
  licence?: string;
  score_threshold?: number;
  score_threshold_note?: string;
  max_side?: number;
  repository?: string;
  reported_zero_shot_auc?: number;
  reported_on?: string;
  fusion?: string;
};

export type ModelsResponse = {
  models: ModelEntry[];
  fusion: { available: boolean; message: string };
};

export type Benchmarks = {
  status: "verified" | "stale" | "missing" | "invalid" | "unverified_provenance" | "no_model";
  message?: string;
  metrics_file: { available: boolean; filename?: string; size_bytes?: number; sha256?: string };
  predictions_file: { available: boolean; filename?: string; size_bytes?: number; sha256?: string };
  history_file?: { available: boolean; filename?: string; size_bytes?: number };
  sections: BenchmarkSection[];
  dataset?: {
    name?: string | null;
    version?: string | null;
    license?: string | null;
    source?: string | null;
    notes?: string | null;
  };
  has_test_section?: boolean;
  evaluation_note: string;
  served_checkpoint?: { filename: string; sha256: string };
  claimed_checkpoint?: { filename?: string | null; sha256?: string | null };
};
