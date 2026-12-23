import type { Benchmarks, Health, InspectResponse, ModelInfo, ModelsResponse, PredictResponse } from "../types";

const API_BASE = "/api";

export class ApiError extends Error {
  code: string;
  hint?: string | null;
  status: number;

  constructor(code: string, message: string, hint: string | null | undefined, status: number) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.hint = hint;
    this.status = status;
  }
}

async function toApiError(response: Response): Promise<ApiError> {
  let code = `http_${response.status}`;
  let message = "The server could not complete the request.";
  let hint: string | null = null;
  try {
    const body = await response.json();
    if (body?.error) {
      code = body.error.code ?? code;
      message = body.error.message ?? message;
      hint = body.error.hint ?? null;
    }
  } catch {
    // Keep the generic message when the body is not JSON.
  }
  return new ApiError(code, message, hint, response.status);
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new ApiError(
      "network_error",
      "The screening server could not be reached.",
      "Start the API server and try again.",
      0,
    );
  }
  if (!response.ok) {
    throw await toApiError(response);
  }
  return (await response.json()) as T;
}

export function getHealth(): Promise<Health> {
  return requestJson<Health>("/health");
}

export function getModelInfo(): Promise<ModelInfo> {
  return requestJson<ModelInfo>("/model-info");
}

export function getModels(): Promise<ModelsResponse> {
  return requestJson<ModelsResponse>("/models");
}

export function getBenchmarks(): Promise<Benchmarks> {
  return requestJson<Benchmarks>("/benchmarks");
}

function fileForm(file: File): FormData {
  const form = new FormData();
  form.append("file", file, file.name);
  return form;
}

export function inspectDocument(file: File): Promise<InspectResponse> {
  return requestJson<InspectResponse>("/inspect", { method: "POST", body: fileForm(file) });
}

export function predict(file: File, pages: number[], model: string = "unet", dpi?: number, quick = false): Promise<PredictResponse> {
  const form = fileForm(file);
  form.append("pages", pages.length ? pages.join(",") : "all");
  form.append("model", model);
  if (quick) form.append("quick", "true");
  if (dpi) {
    form.append("dpi", String(dpi));
  }
  return requestJson<PredictResponse>("/predict", { method: "POST", body: form });
}
