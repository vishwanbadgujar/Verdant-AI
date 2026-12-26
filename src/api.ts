import type { Plant, Journey, Scan } from "./store";

export const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, "") ||
  "http://127.0.0.1:8000";

export type TopKPrediction = {
  rank: number;
  class_name: string;
  plant_name: string;
  disease_name: string;
  probability: number;
  confidence_percent: number;
};

export type PredictionStatus = "out_of_distribution" | "uncertain" | "above_threshold";

export type OodStatus = "out_of_distribution" | "in_distribution" | "unavailable";

export type OodInfo = {
  available: boolean;
  status: OodStatus;
  is_ood: boolean | null;
  method: string;
  score: number | null;
  threshold: number | null;
  calibration_operating_point: string;
  supported_crops: string[];
  error: string | null;
};

export type UncertaintyInfo = {
  status: PredictionStatus;
  is_uncertain: boolean;
  threshold: number;
  threshold_type: string;
  note: string;
};

export type ImageQualityInfo = {
  valid: boolean;
  width: number;
  height: number;
  blur_score: number;
  quality_warning: boolean;
};

export type ModelInfo = {
  arch: string;
  num_classes: number;
  device: string;
};

export type CareSource = {
  institution: string;
  title: string;
  domain: string;
  url: string;
  jurisdiction: "india" | "international" | string;
  evidence_scope: string;
  verified_date: string;
};

export type CareGuidanceAvailable = {
  available: true;
  status: "available";
  reason: null;
  kb_version: string;
  schema_version: string;
  geographic_context: string;
  last_reviewed: string;
  class_name: string;
  plant_name: string;
  disease_name: string;
  is_healthy: boolean;
  category: "fungal" | "oomycete" | "bacterial" | "viral" | "pest" | "healthy" | string;
  pathogen_or_agent: string | null;
  contagious_spread_risk: "none" | "low" | "moderate" | "high" | string;
  escalation_level: "routine" | "prompt" | "urgent" | string;
  summary: string;
  visual_check_notes: string[];
  immediate_inspection: string[];
  cultural_practices: string[];
  prevention: string[];
  escalation_guidance: string[];
  non_chemical_notes: string[];
  regional_note: string;
  visual_tracking_note: string;
  sources: CareSource[];
  disclaimer: string;
};

export type CareGuidanceWithheld = {
  available: false;
  status: "not_eligible" | "unavailable" | string;
  reason: string | null;
  kb_version: string | null;
  message: string;
  disclaimer: string;
};

export type CareGuidance = CareGuidanceAvailable | CareGuidanceWithheld;

export type PredictionResponse = {
  message: string;
  filename: string | null;
  prediction_status?: PredictionStatus;
  diagnosis_available?: boolean;
  supported_crops?: string[];
  predicted_class: string | null;
  plant_name: string | null;
  disease_name: string | null;
  is_healthy: boolean | null;
  confidence_percent: number | null;
  top_k: TopKPrediction[];
  uncertainty: UncertaintyInfo;
  ood?: OodInfo;
  care_guidance?: CareGuidance;
  image_quality: ImageQualityInfo;
  inference_time_ms: number;
  model: ModelInfo;
};

export class ApiError extends Error {
  status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export async function predictPlantDisease(
  file: File,
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);

  let res: Response;
  try {
    res = await fetch(`${baseUrl}/api/scan/predict`, {
      method: "POST",
      body: formData,
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(
      "Could not reach the Verdant AI backend. Make sure the FastAPI server is running and try again.",
    );
  }

  if (!res.ok) {
    let detail = `Prediction failed (${res.status}).`;
    try {
      const payload = (await res.json()) as { detail?: unknown };
      if (typeof payload?.detail === "string" && payload.detail.trim()) {
        detail = payload.detail;
      }
    } catch {
      // Keep fallback message when response body is not JSON.
    }
    throw new ApiError(detail, res.status);
  }

  return res.json() as Promise<PredictionResponse>;
}

// Legacy client helper retained for future backend route integration.
export function createClient(base: string) {
  async function request<T>(path: string, body?: FormData | Plant): Promise<T> {
    const res = await fetch(
      `${base}/api/${path}`,
      body
        ? {
            method: "POST",
            ...(body instanceof FormData
              ? { body }
              : { body: JSON.stringify(body), headers: { "Content-Type": "application/json" } }),
          }
        : {},
    );
    if (!res.ok) throw Error(`Request failed (${res.status})`);
    return res.json();
  }
  return {
    scan: (data: FormData) => request<Scan>("scan", data),
    plants: () => request<Plant[]>("plants"),
    addPlant: (plant: Plant) => request<Plant>("plants", plant),
    recovery: () => request<Journey[]>("recovery"),
    followUp: (data: FormData) => request<Journey>("recovery/follow-up", data),
    history: () => request<Scan[]>("history"),
  };
}
