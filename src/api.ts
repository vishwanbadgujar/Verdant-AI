import type { Plant, Journey, Scan } from "./store";

export const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, "") ||
  "http://127.0.0.1:8000";

export function resolveApiUrl(path: string, baseUrl: string = API_BASE_URL): string {
  if (/^https?:\/\//i.test(path)) return path;
  const normalizedBase = baseUrl.replace(/\/+$/, "");
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${normalizedBase}${normalizedPath}`;
}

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

export type GeminiCertainty = "high" | "medium" | "low";

export type GeminiAssessmentStatus = "assessed" | "non_plant" | "poor_quality" | "inconclusive";

export type UncertaintyInfo = {
  status: PredictionStatus | string;
  is_uncertain: boolean;
  certainty?: GeminiCertainty;
  threshold: number | null;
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
  provider?: string;
  model_id?: string;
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
  provider?: "gemini_vision" | string;
  assessment_status?: GeminiAssessmentStatus | string;
  prediction_status?: PredictionStatus;
  diagnosis_available?: boolean;
  supported_crops?: string[];
  is_plant_leaf?: boolean;
  predicted_class: string | null;
  matched_kb_class?: string | null;
  plant_name: string | null;
  possible_species?: string | null;
  crop_type?: string | null;
  visible_symptoms?: string[];
  possible_condition?: string | null;
  disease_name: string | null;
  is_healthy: boolean | null;
  certainty?: GeminiCertainty;
  explanation?: string;
  image_quality_sufficient?: boolean;
  quality_issues?: string[];
  inconclusive?: boolean;
  retake_guidance?: string | null;
  treatment_text_blocked?: boolean;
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
      credentials: "include",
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

// --- Phase 3C-1: Typed Recovery, Plants, Visual Metrics & Health API client ---

export type HealthResponse = {
  status: string;
  service: string;
  provider: string;
  gemini_configured: boolean;
  gemini_model: string | null;
  gemini_error: string | null;
  scanner_ready: boolean;
  kb_loaded: boolean;
  kb_version: string | null;
  kb_error: string | null;
  db_ready: boolean;
  db_error: string | null;
};

export type VisualMetricsStatus = "ok" | "unreliable" | "unavailable";

export type VisualMetrics = {
  available: boolean;
  status: VisualMetricsStatus | string;
  reason: string | null;
  warnings: string[];
  leaf_mask_coverage: number | null;
  green_tissue_ratio: number | null;
  discolored_area_pct: number | null;
  lesion_region_count: number | null;
  mean_brightness: number | null;
  blur_score: number | null;
  shadow_ratio_in_mask: number | null;
  unclassified_ratio_in_mask: number | null;
  method_version: string;
  disclaimer?: string;
};

export type ProgressionStatus =
  | "baseline_only"
  | "visual_improvement_observed"
  | "visual_deterioration_observed"
  | "inconclusive"
  | "not_eligible";

export type ProgressionDeltas = {
  discolored_area_pct: number | null;
  green_tissue_ratio: number | null;
  lesion_region_count: number | null;
  leaf_mask_coverage: number | null;
  mean_brightness: number | null;
  blur_score: number | null;
  blur_ratio: number | null;
};

export type ComparisonComparability = {
  comparable: boolean;
  blocking_reasons: string[];
  quality_warnings: string[];
  checks: Record<string, boolean | null>;
  threshold_type: string;
  thresholds: Record<string, number>;
};

export type ProgressionContinuity = {
  user_attestation: "baseline" | "user_confirmed_same_leaf" | "different_leaf_or_view" | "unverified" | string;
  automated_check: {
    available: boolean;
    status: "no_major_mismatch_detected" | "likely_different_view" | "unavailable" | string;
    identity_proven: false;
    reason: string | null;
    mismatch_reasons?: string[];
    metrics: {
      aspect_ratio_ratio: number;
      solidity_delta: number;
      hu_distance: number;
    } | null;
    method_version: string;
    note: string;
  } | null;
  identity_proven: boolean;
  note: string;
};

export type ProgressionComparison = {
  status: ProgressionStatus | string;
  baseline_metrics: Omit<VisualMetrics, "disclaimer"> | null;
  followup_metrics: Omit<VisualMetrics, "disclaimer"> | null;
  deltas: ProgressionDeltas | null;
  comparability: ComparisonComparability;
  warnings: string[];
  method_version: string;
  disclaimer: string;
  continuity?: ProgressionContinuity;
  diagnosis_changed?: boolean;
  diagnosis_context?: {
    baseline_class: string;
    followup_class: string;
  };
};

export type BackendPlant = {
  id: string;
  name: string;
  species: string | null;
  location: string | null;
  notes: string;
  cover_scan_id: string | null;
  cover_image_url: string | null;
  last_scanned_at: string | null;
  created_at: string;
  updated_at: string;
};

export type BackendPlantCreateInput = {
  name: string;
  species?: string | null;
  location?: string | null;
  notes?: string;
};

export type BackendPlantUpdateInput = {
  name?: string | null;
  species?: string | null;
  location?: string | null;
  notes?: string | null;
};

export type BackendScanOod = {
  available: boolean;
  status: "in_distribution" | "unavailable" | string;
  is_ood: boolean | null;
  score: number | null;
  threshold: number | null;
  method: string | null;
  calibration_operating_point: string | null;
};

export type BackendCareGuidanceSummary = {
  available: boolean;
  status: string;
  reason: string | null;
  kb_version: string | null;
};

export type BackendScanAnalysis = {
  provider: "gemini_vision" | string;
  assessment_status?: GeminiAssessmentStatus | string | null;
  is_plant_leaf?: boolean | null;
  possible_species?: string | null;
  crop_type?: string | null;
  visible_symptoms?: string[];
  possible_condition?: string | null;
  matched_kb_class?: string | null;
  certainty?: GeminiCertainty | null;
  explanation?: string | null;
  image_quality_sufficient?: boolean | null;
  quality_issues?: string[];
  inconclusive?: boolean | null;
  retake_guidance?: string | null;
  treatment_text_blocked?: boolean;
};

export type BackendScan = {
  id: string;
  plant_id: string | null;
  image_url: string;
  image_mime_type: string;
  image_size_bytes: number;
  image_width: number;
  image_height: number;
  image_sha256: string;
  prediction_status: "above_threshold" | "uncertain" | string;
  diagnosis_available: boolean;
  predicted_class: string | null;
  plant_name: string | null;
  disease_name: string | null;
  is_healthy: boolean | null;
  confidence_percent: number | null;
  top_k: TopKPrediction[];
  uncertainty: UncertaintyInfo;
  ood: BackendScanOod;
  care_guidance_summary: BackendCareGuidanceSummary;
  visual_metrics: VisualMetrics;
  visual_metrics_version: string;
  image_quality: ImageQualityInfo;
  model: ModelInfo;
  inference_time_ms: number;
  analysis?: BackendScanAnalysis | null;
  captured_at: string;
  created_at: string;
};

export type JourneyStatus = "active" | "completed";
export type ObservationRole = "baseline" | "follow_up";
export type ObservationEligibilityStatus =
  | "eligible"
  | "unverified_uncertain"
  | "unverified_ood_unavailable";

export type BackendJourney = {
  id: string;
  plant_id: string;
  baseline_scan_id: string;
  baseline_crop: string;
  baseline_class: string;
  baseline_disease: string;
  status: JourneyStatus | string;
  latest_status: ProgressionStatus | string;
  latest_comparison: ProgressionComparison | null;
  started_at: string;
  completed_at: string | null;
  updated_at: string;
};

export type BackendJourneyObservation = {
  id: string;
  journey_id: string;
  scan_id: string;
  role: ObservationRole | string;
  eligibility_status: ObservationEligibilityStatus | string;
  note: string;
  comparison_vs_baseline: ProgressionComparison;
  comparison_vs_previous: ProgressionComparison | null;
  observed_at: string;
  created_at: string;
};

export type BackendJourneyObservationWithScan = BackendJourneyObservation & {
  scan: BackendScan;
};

export type BackendCareNote = {
  id: string;
  journey_id: string;
  note: string;
  created_at: string;
};

export type BackendPlantListResponse = {
  count: number;
  plants: BackendPlant[];
};

export type BackendPlantDetailResponse = {
  plant: BackendPlant;
  scans: BackendScan[];
  journeys: BackendJourney[];
};

export type BackendPlantDeleteResponse = {
  deleted: boolean;
  plant_id: string;
  retained_scans: number;
  removed_journeys: number;
};

export type BackendJourneyListResponse = {
  count: number;
  journeys: BackendJourney[];
};

export type BackendJourneyDetailResponse = {
  journey: BackendJourney;
  plant: BackendPlant | null;
  observations: BackendJourneyObservationWithScan[];
  care_notes: BackendCareNote[];
  latest_comparison: ProgressionComparison | null;
};

export type StartJourneyResponse = {
  journey: BackendJourney;
  baseline_observation: BackendJourneyObservation;
  scan: BackendScan;
  comparison: ProgressionComparison;
  care_guidance: CareGuidance;
};

export type FollowUpResponse = {
  journey: BackendJourney;
  observation: BackendJourneyObservation;
  scan: BackendScan;
  comparison_vs_baseline: ProgressionComparison;
  comparison_vs_previous: ProgressionComparison | null;
  care_guidance: CareGuidance;
};

export type DeleteCareNoteResponse = {
  deleted: boolean;
  note_id: string;
};

export type IdempotentResult<T> = {
  data: T;
  replayed: boolean;
};

export type RecoveryMultipartInput = {
  file: File;
  note?: string;
  capturedAt?: string;
  sameLeafConfirmed?: boolean;
  idempotencyKey?: string;
};

async function apiRequestWithResponse<T>(
  path: string,
  options: {
    method?: string;
    jsonBody?: unknown;
    formData?: FormData;
    headers?: Record<string, string>;
    signal?: AbortSignal;
    baseUrl?: string;
  } = {},
): Promise<{ data: T; response: Response }> {
  const { method = "GET", jsonBody, formData, headers = {}, signal, baseUrl = API_BASE_URL } = options;
  const reqHeaders: Record<string, string> = { ...headers };
  let body: BodyInit | undefined;

  if (formData !== undefined) {
    // Do NOT set Content-Type manually so the browser sets the multipart boundary.
    body = formData;
  } else if (jsonBody !== undefined) {
    reqHeaders["Content-Type"] = "application/json";
    body = JSON.stringify(jsonBody);
  }

  let res: Response;
  try {
    res = await fetch(resolveApiUrl(path, baseUrl), {
      method,
      headers: reqHeaders,
      body,
      credentials: "include",
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(
      "Could not reach the Verdant AI backend. Make sure the FastAPI server is running and try again.",
    );
  }

  if (!res.ok) {
    let detail = `Request failed (${res.status}).`;
    try {
      const payload = (await res.json()) as { detail?: unknown };
      if (typeof payload?.detail === "string" && payload.detail.trim()) {
        detail = payload.detail;
      }
    } catch {
      // Preserve fallback message when error body is empty or non-JSON.
    }
    throw new ApiError(detail, res.status);
  }

  try {
    const data = (await res.json()) as T;
    return { data, response: res };
  } catch {
    throw new ApiError(`Invalid JSON response from server (${res.status}).`, res.status);
  }
}

export async function getHealth(
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<HealthResponse> {
  const { data } = await apiRequestWithResponse<HealthResponse>("/health", { baseUrl, signal });
  return data;
}

// --- Google Sign-In & Server Session Auth Helpers ---

export type AuthUser = {
  id: string;
  email: string;
  name: string;
  picture: string | null;
};

export type AuthConfigResponse = {
  google_enabled: boolean;
  google_client_id: string | null;
};

export type AuthSessionResponse = {
  authenticated: boolean;
  user: AuthUser;
  expires_at?: string;
};

export async function getAuthConfig(
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<AuthConfigResponse> {
  const { data } = await apiRequestWithResponse<AuthConfigResponse>("/api/auth/config", {
    baseUrl,
    signal,
  });
  return data;
}

export async function getCurrentUser(
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<AuthUser | null> {
  try {
    const { data } = await apiRequestWithResponse<AuthSessionResponse>("/api/auth/me", {
      baseUrl,
      signal,
    });
    return data.authenticated && data.user ? data.user : null;
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      return null;
    }
    throw err;
  }
}

export async function signInWithGoogle(
  credential: string,
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<AuthUser> {
  const { data } = await apiRequestWithResponse<AuthSessionResponse>("/api/auth/google", {
    method: "POST",
    jsonBody: { credential },
    baseUrl,
    signal,
  });
  if (!data.authenticated || !data.user) {
    throw new ApiError("Google sign-in failed to establish a session.", 401);
  }
  return data.user;
}

export async function logoutSession(
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<void> {
  await apiRequestWithResponse<{ authenticated: boolean; logged_out: boolean }>(
    "/api/auth/logout",
    {
      method: "POST",
      baseUrl,
      signal,
    },
  );
}

export async function listPlants(
  params: { limit?: number; offset?: number } = {},
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<BackendPlantListResponse> {
  const query = new URLSearchParams();
  if (params.limit !== undefined) query.set("limit", String(params.limit));
  if (params.offset !== undefined) query.set("offset", String(params.offset));
  const qs = query.toString();
  const { data } = await apiRequestWithResponse<BackendPlantListResponse>(
    `/api/plants${qs ? `?${qs}` : ""}`,
    { baseUrl, signal },
  );
  return data;
}

export async function getPlantDetail(
  plantId: string,
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<BackendPlantDetailResponse> {
  const { data } = await apiRequestWithResponse<BackendPlantDetailResponse>(
    `/api/plants/${encodeURIComponent(plantId)}`,
    { baseUrl, signal },
  );
  return data;
}

export async function createPlant(
  input: BackendPlantCreateInput,
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<BackendPlant> {
  const { data } = await apiRequestWithResponse<BackendPlant>("/api/plants", {
    method: "POST",
    jsonBody: input,
    baseUrl,
    signal,
  });
  return data;
}

export async function updatePlant(
  plantId: string,
  input: BackendPlantUpdateInput,
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<BackendPlant> {
  const { data } = await apiRequestWithResponse<BackendPlant>(
    `/api/plants/${encodeURIComponent(plantId)}`,
    {
      method: "PATCH",
      jsonBody: input,
      baseUrl,
      signal,
    },
  );
  return data;
}

export async function deletePlant(
  plantId: string,
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<BackendPlantDeleteResponse> {
  const { data } = await apiRequestWithResponse<BackendPlantDeleteResponse>(
    `/api/plants/${encodeURIComponent(plantId)}`,
    {
      method: "DELETE",
      baseUrl,
      signal,
    },
  );
  return data;
}

export async function listJourneys(
  params: { plantId?: string; status?: JourneyStatus } = {},
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<BackendJourneyListResponse> {
  const query = new URLSearchParams();
  if (params.plantId) query.set("plant_id", params.plantId);
  if (params.status) query.set("status", params.status);
  const qs = query.toString();
  const { data } = await apiRequestWithResponse<BackendJourneyListResponse>(
    `/api/journeys${qs ? `?${qs}` : ""}`,
    { baseUrl, signal },
  );
  return data;
}

export async function getJourneyDetail(
  journeyId: string,
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<BackendJourneyDetailResponse> {
  const { data } = await apiRequestWithResponse<BackendJourneyDetailResponse>(
    `/api/journeys/${encodeURIComponent(journeyId)}`,
    { baseUrl, signal },
  );
  return data;
}

export async function startRecoveryJourney(
  input: RecoveryMultipartInput & { plantId: string },
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<IdempotentResult<StartJourneyResponse>> {
  const formData = new FormData();
  formData.append("file", input.file);
  formData.append("plant_id", input.plantId);
  if (input.note !== undefined) formData.append("note", input.note);
  if (input.capturedAt) formData.append("captured_at", input.capturedAt);

  const headers: Record<string, string> = {};
  if (input.idempotencyKey?.trim()) {
    headers["Idempotency-Key"] = input.idempotencyKey.trim();
  }

  const { data, response } = await apiRequestWithResponse<StartJourneyResponse>("/api/journeys", {
    method: "POST",
    formData,
    headers,
    baseUrl,
    signal,
  });
  return {
    data,
    replayed: response.headers.get("X-Idempotency-Replayed")?.toLowerCase() === "true",
  };
}

export async function uploadJourneyFollowUp(
  journeyId: string,
  input: RecoveryMultipartInput,
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<IdempotentResult<FollowUpResponse>> {
  const formData = new FormData();
  formData.append("file", input.file);
  if (input.note !== undefined) formData.append("note", input.note);
  if (input.capturedAt) formData.append("captured_at", input.capturedAt);
  if (input.sameLeafConfirmed !== undefined) {
    formData.append("same_leaf_confirmed", String(input.sameLeafConfirmed));
  }

  const headers: Record<string, string> = {};
  if (input.idempotencyKey?.trim()) {
    headers["Idempotency-Key"] = input.idempotencyKey.trim();
  }

  const { data, response } = await apiRequestWithResponse<FollowUpResponse>(
    `/api/journeys/${encodeURIComponent(journeyId)}/follow-ups`,
    {
      method: "POST",
      formData,
      headers,
      baseUrl,
      signal,
    },
  );
  return {
    data,
    replayed: response.headers.get("X-Idempotency-Replayed")?.toLowerCase() === "true",
  };
}

export async function addJourneyCareNote(
  journeyId: string,
  note: string,
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<BackendCareNote> {
  const { data } = await apiRequestWithResponse<BackendCareNote>(
    `/api/journeys/${encodeURIComponent(journeyId)}/notes`,
    {
      method: "POST",
      jsonBody: { note },
      baseUrl,
      signal,
    },
  );
  return data;
}

export async function deleteJourneyCareNote(
  journeyId: string,
  noteId: string,
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<DeleteCareNoteResponse> {
  const { data } = await apiRequestWithResponse<DeleteCareNoteResponse>(
    `/api/journeys/${encodeURIComponent(journeyId)}/notes/${encodeURIComponent(noteId)}`,
    {
      method: "DELETE",
      baseUrl,
      signal,
    },
  );
  return data;
}

export async function updateJourneyStatus(
  journeyId: string,
  status: JourneyStatus,
  baseUrl: string = API_BASE_URL,
  signal?: AbortSignal,
): Promise<BackendJourney> {
  const { data } = await apiRequestWithResponse<BackendJourney>(
    `/api/journeys/${encodeURIComponent(journeyId)}/status`,
    {
      method: "PATCH",
      jsonBody: { status },
      baseUrl,
      signal,
    },
  );
  return data;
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
