import { useState, useEffect, useRef } from "react";
import {
  ScanLine,
  Camera,
  UploadCloud,
  HeartPulse,
  Check,
  Plus,
  TriangleAlert,
  Sprout,
  RotateCcw,
  ExternalLink,
  ShieldAlert,
  BookOpen,
} from "lucide-react";
import { toast } from "sonner";
import { useApp, today, go, uid, photo, disclaimer, type Scan } from "./store";
import {
  ApiError,
  listPlants,
  predictPlantDisease,
  startRecoveryJourney,
  type BackendPlant,
  type CareGuidanceAvailable,
  type CareSource,
  type OodInfo,
  type PredictionResponse,
} from "./api";
import { Head, Upload, Demo, Badge, Empty } from "./UI";
import { BackendPlantForm, PlantForm } from "./Plants";

const DEFAULT_SUPPORTED_CROPS = ["Tomato", "Potato", "Bell Pepper"];
const BACKEND_PLANT_PREFIX = "api:";

const scanningMessages = [
  "Preparing image",
  "Analyzing photo with Gemini Vision",
  "Checking verified care guidance",
];

// Preserves the last uploaded File across hash navigation (#scanner <-> #report/:id)
// so Retry on the OOD report route can re-submit the exact uploaded image.
let lastUploadedFile: File | null = null;
let lastUploadedPreview = "";
// Maps transient scan IDs to their exact original uploaded File in tab memory only.
// Bounded to prevent unbounded memory growth; never reconstructs a File from base64 localStorage.
export const MAX_CACHED_SCAN_FILES = 5;
const scanFiles = new Map<string, File>();
const pendingScanSubmissions = new Set<string>();
// Preserves idempotency keys across hash-navigation remounts (<Shell key={hash} />).
// Strictly in-memory (never persisted to localStorage or sessionStorage).
const MAX_PENDING_INTENTS = 50;
const pendingSubmissionIntents = new Map<string, string>();

export type ScanSubmissionSnapshot = {
  pending: boolean;
  error: JourneySubmissionError | null;
  succeededJourneyId: string | null;
};

type ScanSubmissionListener = (snapshot: ScanSubmissionSnapshot) => void;

const DEFAULT_SUBMISSION_SNAPSHOT: ScanSubmissionSnapshot = {
  pending: false,
  error: null,
  succeededJourneyId: null,
};

export function createScanSubmissionStore(
  pendingSet: Set<string> = new Set(),
  maxEntries: number = MAX_PENDING_INTENTS,
) {
  const states = new Map<string, ScanSubmissionSnapshot>();
  const listeners = new Map<string, Set<ScanSubmissionListener>>();

  function getSnapshot(scanId: string): ScanSubmissionSnapshot {
    return states.get(scanId) ?? DEFAULT_SUBMISSION_SNAPSHOT;
  }

  function emit(scanId: string, snapshot: ScanSubmissionSnapshot): void {
    if (states.has(scanId)) states.delete(scanId);
    states.set(scanId, snapshot);
    if (states.size > maxEntries) {
      for (const key of states.keys()) {
        if (states.size <= maxEntries) break;
        if (pendingSet.has(key) || key === scanId) continue;
        states.delete(key);
      }
    }
    if (snapshot.pending) {
      pendingSet.add(scanId);
    } else {
      pendingSet.delete(scanId);
    }
    const active = listeners.get(scanId);
    if (active) {
      for (const listener of active) {
        listener(snapshot);
      }
    }
  }

  function subscribe(scanId: string, listener: ScanSubmissionListener): () => void {
    let active = listeners.get(scanId);
    if (!active) {
      active = new Set();
      listeners.set(scanId, active);
    }
    active.add(listener);
    listener(getSnapshot(scanId));
    return () => {
      const current = listeners.get(scanId);
      if (!current) return;
      current.delete(listener);
      if (current.size === 0) listeners.delete(scanId);
    };
  }

  function begin(scanId: string): boolean {
    if (pendingSet.has(scanId)) return false;
    emit(scanId, { pending: true, error: null, succeededJourneyId: null });
    return true;
  }

  function succeed(scanId: string, journeyId: string): void {
    emit(scanId, { pending: false, error: null, succeededJourneyId: journeyId });
  }

  function fail(scanId: string, error: JourneySubmissionError): void {
    emit(scanId, { pending: false, error, succeededJourneyId: null });
  }

  function clearError(scanId: string): void {
    if (pendingSet.has(scanId)) return;
    const current = getSnapshot(scanId);
    if (current.error !== null) {
      emit(scanId, { ...current, error: null });
    }
  }

  return {
    getSnapshot,
    subscribe,
    begin,
    succeed,
    fail,
    clearError,
    isPending: (scanId: string) => pendingSet.has(scanId),
    listenerCount: (scanId: string) => listeners.get(scanId)?.size ?? 0,
  };
}

const scanSubmissionStore = createScanSubmissionStore(pendingScanSubmissions);

export function cacheScanFile(
  scanId: string,
  file: File,
  cache: Map<string, File> = scanFiles,
  pending: Set<string> = pendingScanSubmissions,
  maxEntries: number = MAX_CACHED_SCAN_FILES,
): void {
  if (cache.has(scanId)) {
    cache.delete(scanId);
  }
  cache.set(scanId, file);
  if (cache.size <= maxEntries) return;
  for (const key of cache.keys()) {
    if (cache.size <= maxEntries) break;
    if (pending.has(key) || key === scanId) continue;
    cache.delete(key);
  }
}

export function deleteScanFile(
  scanId: string,
  cache: Map<string, File> = scanFiles,
  pending: Set<string> = pendingScanSubmissions,
): boolean {
  if (pending.has(scanId)) return false;
  return cache.delete(scanId);
}

export type RecoveryEligibilityReason =
  | "legacy_scan"
  | "out_of_distribution"
  | "ood_unavailable"
  | "diagnosis_unavailable"
  | "uncertain_prediction"
  | "healthy_prediction"
  | "unsupported_crop"
  | "missing_file";

export type RecoveryEligibility =
  | { eligible: true; reason: null }
  | { eligible: false; reason: RecoveryEligibilityReason };

export type JourneySubmissionError = {
  kind:
    | "idempotency_conflict"
    | "duplicate_or_conflict"
    | "validation_or_eligibility"
    | "unavailable"
    | "network_or_unknown";
  title: string;
  message: string;
  status?: number;
  retryable: boolean;
  resetIdempotencyKey: boolean;
};

export function getRecoveryBaselineEligibility(
  scan: Scan,
  originalFile: File | null,
): RecoveryEligibility {
  if (!scan.isRealPrediction) {
    return { eligible: false, reason: "legacy_scan" };
  }
  if (isOodScan(scan)) {
    return { eligible: false, reason: "out_of_distribution" };
  }
  if (scan.provider === "gemini_vision") {
    if (
      scan.assessmentStatus !== "assessed" ||
      scan.isPlantLeaf !== true ||
      scan.imageQualitySufficient === false
    ) {
      return { eligible: false, reason: "uncertain_prediction" };
    }
    if (
      scan.inconclusive === true ||
      scan.diagnosisAvailable !== true ||
      scan.predictionStatus !== "above_threshold" ||
      (scan.certainty !== "high" && scan.certainty !== "medium")
    ) {
      return { eligible: false, reason: "uncertain_prediction" };
    }
    if (scan.isHealthy === true) {
      return { eligible: false, reason: "healthy_prediction" };
    }
    if (scan.isHealthy !== false) {
      return { eligible: false, reason: "diagnosis_unavailable" };
    }
    const kbClass = (scan.matchedKbClass || scan.predictedClass || "").trim();
    if (!kbClass || kbClass.toLowerCase().endsWith("___healthy")) {
      return { eligible: false, reason: "unsupported_crop" };
    }
    if (!(originalFile instanceof File) || originalFile.size <= 0) {
      return { eligible: false, reason: "missing_file" };
    }
    return { eligible: true, reason: null };
  }
  if (
    scan.ood?.available !== true ||
    scan.ood?.status !== "in_distribution" ||
    scan.ood?.is_ood !== false
  ) {
    return { eligible: false, reason: "ood_unavailable" };
  }
  if (scan.diagnosisAvailable !== true) {
    return { eligible: false, reason: "diagnosis_unavailable" };
  }
  if (
    scan.predictionStatus !== "above_threshold" ||
    scan.uncertainty?.is_uncertain !== false ||
    scan.uncertainty?.status !== "above_threshold"
  ) {
    return { eligible: false, reason: "uncertain_prediction" };
  }
  const predictedClass = (scan.predictedClass || "").trim().toLowerCase();
  if (!predictedClass) {
    return { eligible: false, reason: "diagnosis_unavailable" };
  }
  if (scan.isHealthy === true || predictedClass.endsWith("___healthy")) {
    return { eligible: false, reason: "healthy_prediction" };
  }
  if (scan.isHealthy !== false) {
    return { eligible: false, reason: "diagnosis_unavailable" };
  }
  if (!(originalFile instanceof File) || originalFile.size <= 0) {
    return { eligible: false, reason: "missing_file" };
  }
  return { eligible: true, reason: null };
}

export function buildSubmissionIntentSignature(
  scanId: string,
  plantId: string,
  note: string,
): string {
  return JSON.stringify([scanId, plantId.trim(), note.trim()]);
}

export function getOrCreateSubmissionIntentKey(
  signature: string,
  intents: Map<string, string> = pendingSubmissionIntents,
  generateKey: () => string = () => crypto.randomUUID(),
  maxEntries: number = MAX_PENDING_INTENTS,
): string {
  const existing = intents.get(signature);
  if (existing) return existing;
  const key = generateKey();
  intents.set(signature, key);
  if (intents.size > maxEntries) {
    const oldest = intents.keys().next().value;
    if (oldest !== undefined && oldest !== signature) intents.delete(oldest);
  }
  return key;
}

export function clearSubmissionIntentKey(
  signature: string,
  intents: Map<string, string> = pendingSubmissionIntents,
): void {
  intents.delete(signature);
}

export function classifyStartJourneyError(err: unknown): JourneySubmissionError {
  if (err instanceof ApiError) {
    if (err.status === 409) {
      if (/idempotency/i.test(err.message)) {
        return {
          kind: "idempotency_conflict",
          title: "Idempotency conflict",
          message: err.message,
          status: 409,
          retryable: true,
          resetIdempotencyKey: true,
        };
      }
      return {
        kind: "duplicate_or_conflict",
        title: "Duplicate image or conflict",
        message: err.message,
        status: 409,
        retryable: false,
        resetIdempotencyKey: false,
      };
    }
    if (err.status === 422) {
      return {
        kind: "validation_or_eligibility",
        title: "Image or baseline rejected",
        message: err.message,
        status: 422,
        retryable: false,
        resetIdempotencyKey: true,
      };
    }
    if (err.status === 400) {
      return {
        kind: "validation_or_eligibility",
        title: "Invalid recovery request",
        message: err.message,
        status: 400,
        retryable: false,
        resetIdempotencyKey: true,
      };
    }
    if (err.status === 503) {
      return {
        kind: "unavailable",
        title: "Recovery service unavailable",
        message: err.message,
        status: 503,
        retryable: true,
        resetIdempotencyKey: false,
      };
    }
    return {
      kind: "network_or_unknown",
      title: "Could not start recovery journey",
      message: err.message,
      status: err.status,
      retryable: true,
      resetIdempotencyKey: false,
    };
  }
  return {
    kind: "network_or_unknown",
    title: "Could not start recovery journey",
    message: "Unexpected error while creating the recovery journey. Please try again.",
    retryable: true,
    resetIdempotencyKey: false,
  };
}

function getBackendPlantId(value: string): string {
  return value.startsWith(BACKEND_PLANT_PREFIX) ? value.slice(BACKEND_PLANT_PREFIX.length) : "";
}

export function isOodResponse(result: PredictionResponse): boolean {
  if (result.provider === "gemini_vision") {
    return result.is_plant_leaf === false || result.assessment_status === "non_plant";
  }
  return (
    result.prediction_status === "out_of_distribution" ||
    result.uncertainty?.status === "out_of_distribution" ||
    result.ood?.status === "out_of_distribution" ||
    result.ood?.is_ood === true ||
    result.diagnosis_available === false
  );
}

export function isOodScan(scan: Scan): boolean {
  if (scan.provider === "gemini_vision") {
    return scan.isPlantLeaf === false || scan.assessmentStatus === "non_plant";
  }
  if (
    scan.predictionStatus === "out_of_distribution" ||
    scan.uncertainty?.status === "out_of_distribution" ||
    scan.ood?.status === "out_of_distribution" ||
    scan.ood?.is_ood === true
  ) {
    return true;
  }
  if (!scan.isRealPrediction) return false;
  if (scan.diagnosisAvailable === false) return true;
  // Handle stale pre-Step-3 drafts where null OOD diagnosis fields were formatted as "Uncertain (null)".
  return (
    scan.predictedClass == null &&
    scan.diseaseName == null &&
    scan.condition.trim().toLowerCase() === "uncertain (null)"
  );
}

export function isSafeExternalUrl(url: unknown): url is string {
  if (typeof url !== "string" || !url.trim()) return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" && Boolean(parsed.hostname);
  } catch {
    return false;
  }
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function isValidStringList(value: unknown): value is string[] {
  return Array.isArray(value) && value.length > 0 && value.every(isNonEmptyString);
}

function isValidCareSource(value: unknown): value is CareSource {
  if (!value || typeof value !== "object") return false;
  const s = value as Record<string, unknown>;
  return (
    isNonEmptyString(s.institution) &&
    isNonEmptyString(s.title) &&
    isNonEmptyString(s.domain) &&
    isSafeExternalUrl(s.url) &&
    isNonEmptyString(s.jurisdiction) &&
    isNonEmptyString(s.evidence_scope) &&
    isNonEmptyString(s.verified_date)
  );
}

export function isEligibleCareGuidance(
  scan: Scan,
): scan is Scan & { careGuidance: CareGuidanceAvailable } {
  if (!scan.isRealPrediction || isOodScan(scan)) return false;
  if (scan.provider === "gemini_vision") {
    if (
      scan.assessmentStatus !== "assessed" ||
      scan.diagnosisAvailable !== true ||
      scan.predictionStatus !== "above_threshold" ||
      scan.inconclusive === true ||
      scan.imageQualitySufficient === false ||
      (scan.certainty !== "high" && scan.certainty !== "medium")
    ) {
      return false;
    }
  } else {
    if (scan.diagnosisAvailable === false) return false;
    if (scan.predictionStatus !== "above_threshold") return false;
    if (scan.ood?.available !== true) return false;
    if (scan.ood?.status !== "in_distribution" || scan.ood?.is_ood !== false) return false;
    if (scan.uncertainty?.is_uncertain !== false) return false;
    if (scan.uncertainty?.status !== "above_threshold") return false;
  }

  const cg = scan.careGuidance as unknown;
  if (!cg || typeof cg !== "object") return false;
  const r = cg as Record<string, unknown>;
  if (r.available !== true || r.status !== "available") return false;
  if (
    !isNonEmptyString(r.class_name) ||
    !isNonEmptyString(r.plant_name) ||
    !isNonEmptyString(r.disease_name) ||
    !isNonEmptyString(r.summary) ||
    !isNonEmptyString(r.disclaimer) ||
    !isNonEmptyString(r.regional_note) ||
    !isNonEmptyString(r.visual_tracking_note) ||
    !isNonEmptyString(r.kb_version) ||
    !isNonEmptyString(r.last_reviewed)
  ) {
    return false;
  }
  if (scan.predictedClass && r.class_name !== scan.predictedClass) return false;
  if (
    !isValidStringList(r.visual_check_notes) ||
    !isValidStringList(r.immediate_inspection) ||
    !isValidStringList(r.cultural_practices) ||
    !isValidStringList(r.prevention) ||
    !isValidStringList(r.escalation_guidance) ||
    !isValidStringList(r.non_chemical_notes)
  ) {
    return false;
  }
  return Array.isArray(r.sources) && r.sources.length > 0 && r.sources.every(isValidCareSource);
}

function getWithheldCareFallback(scan: Scan): {
  title: string;
  message: string;
  disclaimerText: string;
} {
  const cg = scan.careGuidance as unknown;
  const raw = cg && typeof cg === "object" ? (cg as Record<string, unknown>) : null;
  const safeDisclaimer =
    raw && isNonEmptyString(raw.disclaimer) ? raw.disclaimer : disclaimer;

  if (scan.provider === "gemini_vision") {
    if (raw && raw.available === false && isNonEmptyString(raw.message)) {
      const reasonTitle =
        raw.reason === "no_verified_kb_entry"
          ? "No verified care guidance available"
          : raw.reason === "poor_image_quality"
            ? "Guidance withheld · Image quality insufficient"
            : raw.reason === "inconclusive_prediction"
              ? "Guidance withheld · Assessment inconclusive"
              : raw.reason === "knowledge_base_unavailable"
                ? "Care guidance currently unavailable"
                : "Care guidance unavailable";
      return {
        title: reasonTitle,
        message: raw.message,
        disclaimerText: safeDisclaimer,
      };
    }
    return {
      title: "No verified care guidance available",
      message:
        "Specific verified care guidance is unavailable for this plant or condition. VERDANT AI only displays curated care guidance backed by verified agricultural extension sources and never allows AI-generated chemical or treatment prescriptions.",
      disclaimerText: safeDisclaimer,
    };
  }

  if (
    scan.ood?.available === false ||
    scan.ood?.status === "unavailable" ||
    (scan.predictionStatus as string) === "unavailable"
  ) {
    return {
      title: "Guidance withheld · OOD screening unavailable",
      message:
        raw && raw.available === false && isNonEmptyString(raw.message)
          ? raw.message
          : "Disease-specific care guidance is withheld because unsupported-plant (OOD) screening was unavailable. Verify the crop manually before acting.",
      disclaimerText: safeDisclaimer,
    };
  }

  if (
    scan.predictionStatus === "uncertain" ||
    scan.uncertainty?.is_uncertain === true
  ) {
    return {
      title: "Guidance withheld · Uncertain prediction",
      message:
        raw && raw.available === false && isNonEmptyString(raw.message)
          ? raw.message
          : "Disease-specific care guidance is withheld because model confidence is below the provisional engineering threshold. Retake a sharp, well-lit leaf photo or consult a specialist.",
      disclaimerText: safeDisclaimer,
    };
  }

  if (raw && raw.available === false && isNonEmptyString(raw.message)) {
    return {
      title:
        raw.reason === "knowledge_base_unavailable"
          ? "Care guidance currently unavailable"
          : "Care guidance unavailable",
      message: raw.message,
      disclaimerText: safeDisclaimer,
    };
  }

  return {
    title: "Care guidance unavailable",
    message:
      "Disease-specific care guidance is unavailable for this report. Inspect the plant closely in natural lighting and consult a qualified agronomist, Krishi Vigyan Kendra (KVK), or local agricultural extension service.",
    disclaimerText: safeDisclaimer,
  };
}

function GuidanceList({ items }: { items: string[] }) {
  return (
    <ul className="stack" style={{ gap: 8, marginTop: 10, paddingLeft: 18, listStyle: "disc" }}>
      {items.map((item, idx) => (
        <li key={idx} style={{ fontSize: 14, lineHeight: 1.55 }}>
          {item}
        </li>
      ))}
    </ul>
  );
}

function CareGuidanceSection({ scan }: { scan: Scan }) {
  if (isEligibleCareGuidance(scan)) {
    const cg = scan.careGuidance;
    const healthyEntry = Boolean(cg.is_healthy || cg.category === "healthy");
    const escalationClass =
      cg.escalation_level === "urgent"
        ? "s2"
        : cg.escalation_level === "prompt"
          ? "s1"
          : "";
    const categoryLabel =
      cg.category.charAt(0).toUpperCase() + cg.category.slice(1);
    const escalationLabel =
      cg.escalation_level === "urgent"
        ? "Urgent verification"
        : cg.escalation_level === "prompt"
          ? "Prompt attention"
          : "Routine monitoring";

    return (
      <section className="panel blockspace stack" id="care">
        <div className="stack" style={{ gap: 10 }}>
          <div className="row wrap">
            <span className={"badge " + (healthyEntry ? "" : "s3")}>
              {healthyEntry ? "Healthy plant care" : categoryLabel}
            </span>
            <span className={"badge " + escalationClass}>{escalationLabel}</span>
            {!healthyEntry && cg.contagious_spread_risk !== "none" && (
              <span className="badge s3">Spread risk: {cg.contagious_spread_risk}</span>
            )}
          </div>
          <h2>
            {healthyEntry
              ? `${cg.plant_name} · Routine care & monitoring`
              : `${cg.plant_name} · ${cg.disease_name} care & prevention`}
          </h2>
          <p>{cg.summary}</p>
          {!healthyEntry && cg.pathogen_or_agent && (
            <small>Causal agent / pest context: {cg.pathogen_or_agent}</small>
          )}
        </div>

        <div className="cards">
          <div className="inset">
            <h3>{healthyEntry ? "Routine visual checks" : "Symptoms & visual checks"}</h3>
            <GuidanceList items={cg.visual_check_notes} />
          </div>
          <div className="inset">
            <h3>Immediate inspection</h3>
            <GuidanceList items={cg.immediate_inspection} />
          </div>
          <div className="inset">
            <h3>{healthyEntry ? "Routine care" : "Care recommendations"}</h3>
            <GuidanceList items={cg.cultural_practices} />
          </div>
        </div>

        <div className="split" style={{ gap: 18 }}>
          <div className="inset">
            <h3>Prevention</h3>
            <GuidanceList items={cg.prevention} />
          </div>
          <div className="inset">
            <h3>{healthyEntry ? "When to rescan" : "Escalation & verification"}</h3>
            <GuidanceList items={cg.escalation_guidance} />
          </div>
        </div>

        <div className="notice row" role="note" style={{ marginBottom: 0, alignItems: "flex-start" }}>
          <ShieldAlert size={18} style={{ marginTop: 2 }} />
          <div className="stack" style={{ gap: 6 }}>
            <strong>Chemical safety & advisory disclaimer</strong>
            <span>{cg.disclaimer}</span>
            {cg.non_chemical_notes.map((note, idx) => (
              <small key={idx} style={{ color: "inherit" }}>
                {note}
              </small>
            ))}
          </div>
        </div>

        <div className="split" style={{ gap: 18 }}>
          <small>
            <strong>Regional context:</strong> {cg.regional_note}
          </small>
          <small>
            <strong>Visual tracking note:</strong> {cg.visual_tracking_note}
          </small>
        </div>

        <div className="inset stack" style={{ gap: 12 }}>
          <div className="row" style={{ gap: 8 }}>
            <BookOpen size={17} />
            <h3>Sources</h3>
          </div>
          <div className="stack" style={{ gap: 10 }}>
            {cg.sources.map((src, idx) => (
              <div key={`${src.url}-${idx}`} className="stack" style={{ gap: 2 }}>
                <div className="row wrap" style={{ gap: 8 }}>
                  <a
                    href={src.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="link"
                  >
                    {src.institution} — {src.title}
                    <ExternalLink size={14} />
                  </a>
                  <span className={"badge " + (src.jurisdiction === "india" ? "" : "s3")}>
                    {src.jurisdiction === "india" ? "India" : "International"}
                  </span>
                </div>
                <small>
                  Scope: {src.evidence_scope} · Verified {src.verified_date}
                </small>
              </div>
            ))}
          </div>
          <small>
            Knowledge base {cg.kb_version} · Reviewed {cg.last_reviewed} · {cg.geographic_context}
          </small>
        </div>
      </section>
    );
  }

  const fallback = getWithheldCareFallback(scan);
  return (
    <section className="panel blockspace stack" id="care">
      <h2>Next steps & guidance</h2>
      <div className="inset">
        <h3>{fallback.title}</h3>
        <p>{fallback.message}</p>
      </div>
      <div className="notice row" role="note" style={{ marginBottom: 0, alignItems: "flex-start" }}>
        <ShieldAlert size={18} style={{ marginTop: 2 }} />
        <span>{fallback.disclaimerText}</span>
      </div>
    </section>
  );
}

export function buildScanFromResponse(
  result: PredictionResponse,
  options: { id: string; pid: string; plantNameFallback?: string; image: string; date: string },
): Scan {
  const isGemini = result.provider === "gemini_vision";
  const oodDetected = isOodResponse(result);
  const supportedCrops =
    result.supported_crops || result.ood?.supported_crops || DEFAULT_SUPPORTED_CROPS;

  if (isGemini) {
    if (oodDetected) {
      return {
        id: options.id,
        pid: "",
        name: "Non-plant image",
        image: options.image,
        date: options.date,
        condition: "Not recognized as a plant leaf",
        confidence: 0,
        score: -1,
        isRealPrediction: true,
        provider: "gemini_vision",
        assessmentStatus: result.assessment_status || "non_plant",
        isPlantLeaf: false,
        predictionStatus: "out_of_distribution",
        diagnosisAvailable: false,
        explanation: result.explanation,
        retakeGuidance: result.retake_guidance ?? null,
        qualityIssues: result.quality_issues || [],
        uncertainty: result.uncertainty,
        careGuidance: result.care_guidance,
        imageQuality: result.image_quality,
        inferenceTimeMs: result.inference_time_ms,
        model: result.model,
      };
    }

    const plantLabel = result.plant_name || result.crop_type || "Unidentified plant";
    const condLabel =
      result.assessment_status === "poor_quality"
        ? "Image quality insufficient"
        : result.assessment_status === "inconclusive" || result.inconclusive
          ? "Inconclusive assessment"
          : result.is_healthy === true
            ? "Healthy"
            : result.disease_name || result.possible_condition || "Assessment available";
    const conditionText =
      result.assessment_status === "assessed"
        ? `${plantLabel} · ${condLabel}`
        : condLabel;

    return {
      id: options.id,
      pid: options.pid,
      name: options.plantNameFallback || plantLabel,
      image: options.image,
      date: options.date,
      condition: conditionText,
      confidence: 0,
      score: -1,
      isRealPrediction: true,
      provider: "gemini_vision",
      assessmentStatus: result.assessment_status,
      isPlantLeaf: result.is_plant_leaf,
      predictionStatus: result.prediction_status ?? "uncertain",
      diagnosisAvailable: result.diagnosis_available ?? false,
      predictedClass: result.predicted_class ?? undefined,
      matchedKbClass: result.matched_kb_class ?? null,
      plantName: result.plant_name ?? undefined,
      possibleSpecies: result.possible_species ?? null,
      cropType: result.crop_type ?? null,
      visibleSymptoms: result.visible_symptoms || [],
      possibleCondition: result.possible_condition ?? null,
      diseaseName: condLabel,
      isHealthy: result.is_healthy ?? undefined,
      certainty: result.certainty,
      explanation: result.explanation,
      imageQualitySufficient: result.image_quality_sufficient,
      qualityIssues: result.quality_issues || [],
      inconclusive: result.inconclusive,
      retakeGuidance: result.retake_guidance ?? null,
      treatmentTextBlocked: result.treatment_text_blocked,
      topK: [],
      uncertainty: result.uncertainty,
      careGuidance: result.care_guidance,
      imageQuality: result.image_quality,
      inferenceTimeMs: result.inference_time_ms,
      model: result.model,
    };
  }

  if (oodDetected) {
    return {
      id: options.id,
      pid: "",
      name: "Unsupported image",
      image: options.image,
      date: options.date,
      condition: "Unsupported plant or unrecognized image",
      confidence: 0,
      score: -1,
      isRealPrediction: true,
      predictionStatus: "out_of_distribution",
      diagnosisAvailable: false,
      supportedCrops,
      topK: [],
      uncertainty: result.uncertainty,
      ood: result.ood,
      imageQuality: result.image_quality,
      inferenceTimeMs: result.inference_time_ms,
      model: result.model,
    };
  }

  const plantLabel = result.plant_name || "Unknown Plant";
  const diseaseLabel = result.disease_name || "Unknown Condition";
  const status = result.prediction_status ?? (result.uncertainty?.status as Scan["predictionStatus"]);
  const isUncertain = status === "uncertain" || Boolean(result.uncertainty?.is_uncertain);
  const conditionLabel = isUncertain
    ? `Uncertain (${diseaseLabel})`
    : `${plantLabel} · ${diseaseLabel}`;

  return {
    id: options.id,
    pid: options.pid,
    name: options.plantNameFallback || plantLabel,
    image: options.image,
    date: options.date,
    condition: conditionLabel,
    confidence: result.confidence_percent ?? 0,
    // Never map model softmax confidence onto a plant-health / severity score.
    score: -1,
    isRealPrediction: true,
    predictionStatus: status || (isUncertain ? "uncertain" : "above_threshold"),
    diagnosisAvailable: result.diagnosis_available ?? true,
    supportedCrops,
    predictedClass: result.predicted_class ?? undefined,
    plantName: plantLabel,
    diseaseName: diseaseLabel,
    isHealthy: result.is_healthy ?? undefined,
    topK: result.top_k,
    uncertainty: result.uncertainty,
    ood: result.ood,
    careGuidance: result.care_guidance,
    imageQuality: result.image_quality,
    inferenceTimeMs: result.inference_time_ms,
    model: result.model,
  };
}

function mimeFromPath(path: string): string {
  const lower = path.toLowerCase();
  if (lower.endsWith(".png")) return "image/png";
  if (lower.endsWith(".webp")) return "image/webp";
  return "image/jpeg";
}

function OodRejectedCard({
  image,
  isGemini = false,
  explanation,
  retakeGuidance,
  supportedCrops,
  ood,
  imageQuality,
  note,
  inferenceTimeMs,
  retrying = false,
  errorMessage,
  onRetry,
  onReset,
}: {
  image: string;
  isGemini?: boolean;
  explanation?: string;
  retakeGuidance?: string | null;
  supportedCrops: string[];
  ood?: OodInfo;
  imageQuality?: Scan["imageQuality"];
  note?: string;
  inferenceTimeMs?: number;
  retrying?: boolean;
  errorMessage?: string | null;
  onRetry?: () => void;
  onReset: () => void;
}) {
  const crops = supportedCrops.length ? supportedCrops : DEFAULT_SUPPORTED_CROPS;
  return (
    <div className="split panel" role="alert">
      <img className="feature" src={image} alt="Uploaded image not recognized as a plant leaf" />
      <div className="stack">
        <span className="badge s1">
          <TriangleAlert size={14} />
          {isGemini ? "Not a plant leaf" : "Outside supported crops"}
        </span>
        <h2>
          {isGemini
            ? "No plant leaf detected in this image"
            : "Unsupported plant or unrecognized image"}
        </h2>
        <p>
          {isGemini
            ? explanation ||
              "No plant diagnosis was generated because the uploaded photo does not appear to show a plant leaf or foliage."
            : "No disease diagnosis was generated. Verdant AI currently supports leaf analysis only for:"}
        </p>
        {!isGemini && (
          <div className="row wrap" aria-label="Supported crops">
            {crops.map((crop) => (
              <span className="badge" key={crop}>
                <Sprout size={14} />
                {crop}
              </span>
            ))}
          </div>
        )}
        <div className="inset">
          <h3>What to try next</h3>
          <p>
            {isGemini
              ? retakeGuidance ||
                "Please upload a clear, well-lit close-up photo of a plant leaf or foliage."
              : "Please upload a clear, well-lit image of a single leaf from a Tomato, Potato, or Bell Pepper plant."}
          </p>
        </div>
        {errorMessage && (
          <div className="notice" role="alert">
            <strong>Retry failed · </strong>
            {errorMessage}
          </div>
        )}
        {imageQuality?.quality_warning && (
          <div className="notice" role="status">
            <strong>Image quality warning · </strong>
            This photo may be blurry (blur score: {imageQuality.blur_score}).
          </div>
        )}
        {note && <small>{note}</small>}
        {ood && (
          <small>
            Screening: {ood.method} · score {ood.score ?? "—"} (threshold {ood.threshold ?? "—"},{" "}
            {ood.calibration_operating_point})
            {inferenceTimeMs !== undefined ? ` · ${inferenceTimeMs} ms` : ""}
          </small>
        )}
        {isGemini && inferenceTimeMs !== undefined && (
          <small>Analyzed via Gemini Vision · {Math.round(inferenceTimeMs)} ms</small>
        )}
        <div className="row wrap">
          {onRetry && (
            <button type="button" className="btn secondary" disabled={retrying} onClick={onRetry}>
              <RotateCcw />
              {retrying ? "Retrying…" : "Try again"}
            </button>
          )}
          <button type="button" className="btn" onClick={onReset}>
            <UploadCloud />
            Upload another image
          </button>
        </div>
      </div>
    </div>
  );
}

export default function Scanner() {
  const { db, id, route, setDraft, draft } = useApp(),
    [pid, select] = useState(id),
    [backendPlants, setBackendPlants] = useState<BackendPlant[]>([]),
    [backendPlantsLoading, setBackendPlantsLoading] = useState(false),
    [backendPlantsError, setBackendPlantsError] = useState<string | null>(null),
    [backendPlantsReloadKey, setBackendPlantsReloadKey] = useState(0),
    [creatingBackendPlant, setCreatingBackendPlant] = useState(false),
    [image, set] = useState(""),
    [selectedFile, setSelectedFile] = useState<File | null>(null),
    [fileName, setFileName] = useState(""),
    [analyzing, setAnalyzing] = useState(false),
    [msgIdx, setMsgIdx] = useState(0),
    [error, setError] = useState<{ message: string; status?: number } | null>(null),
    [drag, over] = useState(false);
  const selectedBackendId = getBackendPlantId(pid);
  const backendPlant = selectedBackendId
    ? backendPlants.find((p) => p.id === selectedBackendId)
    : undefined;
  const plant = selectedBackendId ? undefined : db.plants.find((p) => p.id === pid);

  useEffect(() => {
    if (route === "report") return;
    const ctrl = new AbortController();
    setBackendPlantsLoading(true);
    setBackendPlantsError(null);
    listPlants({}, undefined, ctrl.signal)
      .then((res) => {
        setBackendPlants(res.plants);
        setBackendPlantsLoading(false);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setBackendPlantsLoading(false);
        setBackendPlants([]);
        setBackendPlantsError(
          err instanceof ApiError
            ? err.message
            : "Could not load saved backend plants.",
        );
      });
    return () => ctrl.abort();
  }, [route, backendPlantsReloadKey]);

  useEffect(() => {
    if (!analyzing) return;
    setMsgIdx(0);
    const interval = setInterval(() => {
      setMsgIdx((prev) => (prev + 1 < scanningMessages.length ? prev + 1 : prev));
    }, 650);
    return () => clearInterval(interval);
  }, [analyzing]);

  if (route === "report") {
    const s = db.scans.find((x) => x.id === id) || (draft?.id === id ? draft : null);
    return s ? (
      <Report scan={s} />
    ) : (
      <Empty>
        Unsaved report unavailable. <a href="#scanner">Start a new scan</a>
      </Empty>
    );
  }

  function pick(url: string, f: File | null, label = "") {
    set(url);
    setSelectedFile(f);
    setFileName(label || f?.name || "");
    lastUploadedFile = f;
    lastUploadedPreview = url;
    setError(null);
    setAnalyzing(false);
  }

  async function pickSample(samplePath: string, sampleLabel: string) {
    try {
      setError(null);
      const res = await fetch(samplePath);
      if (!res.ok) throw new Error("Sample image could not be loaded.");
      const blob = await res.blob();
      const file = new File([blob], samplePath.split("/").pop() || "sample.webp", {
        type: blob.type || mimeFromPath(samplePath),
      });
      const preview = await photo(file);
      pick(preview || samplePath, file, sampleLabel);
    } catch {
      setError({ message: "Unable to load sample image. Please upload a photo from your device." });
    }
  }

  async function analyze() {
    if (!selectedFile) {
      setError({ message: "Please select or capture a plant image before analyzing." });
      return;
    }
    setError(null);
    setAnalyzing(true);
    try {
      const result = await predictPlantDisease(selectedFile);
      const scanId = "VA-" + uid();
      const scan = buildScanFromResponse(result, {
        id: scanId,
        pid: selectedBackendId ? pid : plant?.id || "",
        plantNameFallback: backendPlant?.name || plant?.name,
        image,
        date: today(),
      });
      lastUploadedFile = selectedFile;
      lastUploadedPreview = image;
      cacheScanFile(scanId, selectedFile);
      // OOD results stay in transient draft memory only (never saved to db.scans/plants/journeys).
      setDraft(scan);
      setAnalyzing(false);
      go("report/" + scan.id);
    } catch (err) {
      setAnalyzing(false);
      if (err instanceof ApiError) {
        setError({ message: err.message, status: err.status });
      } else {
        setError({ message: "Unexpected error while analyzing the image. Please try again." });
      }
    }
  }

  return (
    <div className="narrow">
      <Head
        title="Let's understand what your plant is telling you."
        sub="Upload any clear plant leaf photo for Gemini Vision visual assessment and symptom inspection."
      />
      <section className="panel stack">
        {analyzing ? (
          <>
            <div className="scanning">
              <img src={image} alt="Scan preview" />
            </div>
            <h2>{scanningMessages[msgIdx]}…</h2>
            <progress value={msgIdx + 1} max={scanningMessages.length} />
          </>
        ) : (
          <>
            {error && (
              <div className="notice row" role="alert">
                <TriangleAlert />
                <div className="stack" style={{ gap: 6 }}>
                  <strong>
                    {error.status === 429
                      ? "Gemini quota exceeded"
                      : error.status === 503
                        ? "Gemini scanner unavailable"
                        : error.status === 504
                          ? "Analysis timed out"
                          : error.status === 502
                            ? "AI provider error"
                            : error.status === 400
                              ? "Image validation failed"
                              : "Analysis failed"}
                  </strong>
                  <span>{error.message}</span>
                </div>
              </div>
            )}
            <div
              className={"drop " + (drag ? "drag" : "")}
              onDragOver={(e) => {
                e.preventDefault();
                over(true);
              }}
              onDragLeave={() => over(false)}
              onDrop={async (e) => {
                e.preventDefault();
                over(false);
                const f = e.dataTransfer.files[0];
                if (!f) return;
                const url = await photo(f);
                if (url) pick(url, f, f.name);
              }}
            >
              {image ? (
                <>
                  <img src={image} alt="Selected plant" />
                  <strong>{fileName}</strong>
                </>
              ) : (
                <>
                  <UploadCloud size={48} />
                  <h2>Drop your plant photo here</h2>
                  <p>JPEG, PNG or WebP · Up to 10 MB · Powered by Gemini Vision</p>
                </>
              )}
              <div className="row wrap">
                <Upload
                  onPhoto={(u, f) => pick(u, f, f.name)}
                  label={image ? "Replace image" : "Upload image"}
                />
                {image ? (
                  <button type="button" onClick={() => pick("", null)}>
                    Remove
                  </button>
                ) : (
                  <Upload
                    camera
                    label={
                      <>
                        <Camera />
                        Camera
                      </>
                    }
                    onPhoto={(u, f) => pick(u, f, f.name)}
                  />
                )}
              </div>
            </div>
            <div className="stack" style={{ gap: 8 }}>
              <div className="between wrap" style={{ gap: 8 }}>
                <label htmlFor="scanner-plant-select" style={{ margin: 0 }}>
                  Plant profile (for persistent recovery)
                </label>
                <button
                  type="button"
                  className="btn secondary"
                  onClick={() => setCreatingBackendPlant(true)}
                >
                  <Plus size={15} />
                  New saved plant
                </button>
              </div>
              <select
                id="scanner-plant-select"
                value={pid}
                disabled={backendPlantsLoading}
                onChange={(e) => select(e.target.value)}
              >
                <option value="">
                  {backendPlantsLoading
                    ? "Loading saved plants…"
                    : "Unlinked scan (identify plant first)"}
                </option>
                {backendPlants.length > 0 && (
                  <optgroup label="Saved plants (persistent recovery)">
                    {backendPlants.map((p) => (
                      <option
                        key={`${BACKEND_PLANT_PREFIX}${p.id}`}
                        value={`${BACKEND_PLANT_PREFIX}${p.id}`}
                      >
                        {p.name}
                        {p.species ? ` · ${p.species}` : ""}
                      </option>
                    ))}
                  </optgroup>
                )}
                {db.plants.length > 0 && (
                  <optgroup label="Browser-local sample plants (no persistent recovery)">
                    {db.plants.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name} (local only)
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
              {backendPlantsError && (
                <div className="row wrap" style={{ gap: 8 }} role="status">
                  <small>
                    Saved backend plants unavailable ({backendPlantsError}). You can still scan and
                    link or create a saved plant afterward.
                  </small>
                  <button
                    type="button"
                    className="link"
                    onClick={() => setBackendPlantsReloadKey((k) => k + 1)}
                  >
                    <RotateCcw size={13} />
                    Retry
                  </button>
                </div>
              )}
              {!backendPlantsLoading && !backendPlantsError && backendPlants.length === 0 && !pid && (
                <small role="status">
                  No saved backend plants yet. Click <strong>New saved plant</strong> to create one
                  for persistent recovery tracking.
                </small>
              )}
              {plant && (
                <small role="status">
                  <strong>{plant.name}</strong> is a browser-local sample plant and cannot start
                  persistent backend recovery. Select or create a saved plant above.
                </small>
              )}
            </div>
            {image ? (
              <div className="row wrap">
                <button type="button" className="btn" onClick={analyze}>
                  <ScanLine />
                  {error ? "Try again" : "Analyze Plant Health"}
                </button>
              </div>
            ) : (
              <div className="row wrap">
                Try a sample:
                {["Affected", "Healthy"].map((n, i) => (
                  <button
                    type="button"
                    key={n}
                    onClick={() => pickSample(`/leaf${i * 2}.webp`, n + " leaf")}
                  >
                    <img className="thumb" src={`/leaf${i * 2}.webp`} alt={`${n} leaf sample`} />
                    {n}
                  </button>
                ))}
              </div>
            )}
          </>
        )}
      </section>
      {creatingBackendPlant && (
        <BackendPlantForm
          close={() => setCreatingBackendPlant(false)}
          onSaved={(saved) => {
            setBackendPlants((prev) =>
              prev.some((p) => p.id === saved.id) ? prev : [saved, ...prev],
            );
            setBackendPlantsError(null);
            select(`${BACKEND_PLANT_PREFIX}${saved.id}`);
            setCreatingBackendPlant(false);
          }}
        />
      )}
    </div>
  );
}

function Report({ scan: s }: { scan: Scan }) {
  const { db, update, setDraft } = useApp(),
    [add, open] = useState(false),
    [retrying, setRetrying] = useState(false),
    [retryError, setRetryError] = useState<string | null>(null),
    [backendPlants, setBackendPlants] = useState<BackendPlant[]>([]),
    [plantsLoading, setPlantsLoading] = useState(false),
    [plantsError, setPlantsError] = useState<string | null>(null),
    [plantsReloadKey, setPlantsReloadKey] = useState(0),
    [creatingBackendPlant, setCreatingBackendPlant] = useState(false),
    [selectedBackendPlantId, setSelectedBackendPlantId] = useState(() =>
      getBackendPlantId(s.pid),
    ),
    [journeyNote, setJourneyNote] = useState(""),
    [startingJourney, setStartingJourney] = useState(
      () => scanSubmissionStore.getSnapshot(s.id).pending,
    ),
    [journeyError, setJourneyError] = useState<JourneySubmissionError | null>(
      () => scanSubmissionStore.getSnapshot(s.id).error,
    ),
    submittingRef = useRef(false),
    saved = db.scans.some((x) => x.id === s.id),
    linkedBackendPlantId = getBackendPlantId(s.pid),
    plant = linkedBackendPlantId ? undefined : db.plants.find((p) => p.id === s.pid),
    existing =
      !s.isRealPrediction && s.pid
        ? db.journeys.find((j) => j.pid === s.pid && !j.done)
        : undefined,
    isReal = Boolean(s.isRealPrediction),
    isGemini = s.provider === "gemini_vision",
    // Non-plant / OOD ALWAYS takes strict rendering priority over uncertain and normal diagnosis states.
    isOod = isOodScan(s),
    isOodUnavailable =
      isReal &&
      !isGemini &&
      !isOod &&
      (s.ood?.available === false ||
        s.ood?.status === "unavailable" ||
        (s.predictionStatus as string) === "unavailable"),
    isPoorQuality = isGemini && !isOod && s.assessmentStatus === "poor_quality",
    isUncertain =
      isReal &&
      !isOod &&
      (isGemini
        ? s.assessmentStatus === "inconclusive" ||
          s.inconclusive === true ||
          s.certainty === "low" ||
          s.predictionStatus === "uncertain"
        : s.predictionStatus === "uncertain" || Boolean(s.uncertainty?.is_uncertain)),
    originalFile = scanFiles.get(s.id) ?? null,
    recoveryEligibility = getRecoveryBaselineEligibility(s, originalFile),
    healthy = s.score >= 80,
    blight = s.condition === "Early Blight",
    spot = blight || s.condition === "Leaf spot";

  useEffect(() => {
    if (!recoveryEligibility.eligible) return;
    const ctrl = new AbortController();
    setPlantsLoading(true);
    setPlantsError(null);
    listPlants({}, undefined, ctrl.signal)
      .then((res) => {
        setBackendPlants(res.plants);
        setPlantsLoading(false);
        setSelectedBackendPlantId((current) =>
          current && res.plants.some((p) => p.id === current) ? current : "",
        );
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setPlantsLoading(false);
        setBackendPlants([]);
        setPlantsError(
          err instanceof ApiError
            ? err.message
            : "Could not load saved backend plants.",
        );
      });
    return () => ctrl.abort();
  }, [recoveryEligibility.eligible, plantsReloadKey]);

  useEffect(() => {
    let navigated = false;
    return scanSubmissionStore.subscribe(s.id, (snapshot) => {
      setStartingJourney(snapshot.pending);
      setJourneyError(snapshot.error);
      if (snapshot.succeededJourneyId && !navigated) {
        navigated = true;
        go("journey/api:" + snapshot.succeededJourneyId);
      }
    });
  }, [s.id]);

  async function retryOodScan() {
    if (!lastUploadedFile) {
      go("scanner");
      return;
    }
    setRetryError(null);
    setRetrying(true);
    try {
      const result = await predictPlantDisease(lastUploadedFile);
      const nextId = "VA-" + uid();
      const nextScan = buildScanFromResponse(result, {
        id: nextId,
        pid: "",
        image: lastUploadedPreview || s.image,
        date: today(),
      });
      cacheScanFile(nextId, lastUploadedFile);
      setDraft(nextScan);
      setRetrying(false);
      go("report/" + nextScan.id);
    } catch (err) {
      setRetrying(false);
      setRetryError(
        err instanceof ApiError
          ? err.message
          : "Unexpected error while retrying the image. Please try again.",
      );
    }
  }

  async function handleStartRecovery() {
    if (submittingRef.current || scanSubmissionStore.isPending(s.id)) return;
    if (!recoveryEligibility.eligible || !originalFile) return;
    const trimmedPlantId = selectedBackendPlantId.trim();
    if (!trimmedPlantId) {
      setJourneyError({
        kind: "validation_or_eligibility",
        title: "Plant profile required",
        message:
          "Select or create a real backend plant profile before starting a persistent recovery journey.",
        retryable: false,
        resetIdempotencyKey: false,
      });
      return;
    }

    const signature = buildSubmissionIntentSignature(s.id, trimmedPlantId, journeyNote);
    const idempotencyKey = getOrCreateSubmissionIntentKey(signature);

    if (!scanSubmissionStore.begin(s.id)) return;
    submittingRef.current = true;

    try {
      const result = await startRecoveryJourney({
        file: originalFile,
        plantId: trimmedPlantId,
        note: journeyNote.trim(),
        idempotencyKey,
      });
      clearSubmissionIntentKey(signature);
      const journeyId = result.data.journey.id;
      scanSubmissionStore.succeed(s.id, journeyId);
      deleteScanFile(s.id);
      if (result.replayed) {
        toast.info("Existing recovery journey opened (replayed request).");
      } else {
        toast.success("Recovery journey created.");
      }
      if (location.hash === "#report/" + s.id) {
        go("journey/api:" + journeyId);
      }
    } catch (err) {
      const classified = classifyStartJourneyError(err);
      if (classified.resetIdempotencyKey) {
        clearSubmissionIntentKey(signature);
      }
      scanSubmissionStore.fail(s.id, classified);
    } finally {
      submittingRef.current = false;
    }
  }

  // Dedicated unsupported-plant report view: NO save, NO add plant, NO recovery tracking,
  // NO disease diagnosis, NO confidence bar, NO top-3 predictions, NO treatment cards.
  if (isOod) {
    return (
      <div className="narrow">
        <Head
          title="Screening Result"
          parent={["AI Scanner", "scanner"]}
          sub={`${s.date} · ${s.id}`}
        />
        <OodRejectedCard
          image={s.image}
          isGemini={isGemini}
          explanation={s.explanation}
          retakeGuidance={s.retakeGuidance}
          supportedCrops={s.supportedCrops || s.ood?.supported_crops || DEFAULT_SUPPORTED_CROPS}
          ood={s.ood}
          imageQuality={s.imageQuality}
          note={s.uncertainty?.note}
          inferenceTimeMs={s.inferenceTimeMs}
          retrying={retrying}
          errorMessage={retryError}
          onRetry={lastUploadedFile ? retryOodScan : () => go("scanner")}
          onReset={() => {
            lastUploadedFile = null;
            lastUploadedPreview = "";
            deleteScanFile(s.id);
            go("scanner");
          }}
        />
      </div>
    );
  }

  function save() {
    if (isOod) return;
    update(
      {
        scans: saved ? db.scans : [s, ...db.scans],
        plants: db.plants.map((p) => {
          if (p.id !== s.pid || saved) return p;
          // Preserve existing plant health score on real predictions because
          // backend inference returns classification confidence, not severity.
          return isReal ? { ...p, scanned: s.date } : { ...p, score: s.score, scanned: s.date };
        }),
        read: false,
      },
      "Scan saved",
    );
  }

  return (
    <>
      <Head
        title="Plant Health Report"
        parent={["Diagnosis History", "history"]}
        sub={`${s.name} · ${s.date} · ${s.id}`}
      >
        <a href="#scanner" className="btn secondary">
          Scan another plant
        </a>
        <button disabled={saved} className="btn" onClick={() => save()}>
          {saved ? (
            <>
              <Check />
              Saved
            </>
          ) : (
            "Save scan"
          )}
        </button>
      </Head>
      {!isReal && <Demo />}
      {isOodUnavailable && (
        <div className="notice row" role="alert">
          <TriangleAlert />
          <div className="stack" style={{ gap: 4 }}>
            <strong>Unsupported-plant protection unavailable</strong>
            <span>
              This image was <strong>not</strong> screened for unsupported plant species or
              unrelated objects. Do not assume it belongs to a supported crop (Tomato, Potato, or
              Bell Pepper).
              {s.ood?.error ? ` (${s.ood.error})` : ""}
            </span>
          </div>
        </div>
      )}
      <div className="split panel">
        <img className="feature" src={s.image} alt={s.name} />
        <div className="stack">
          {isGemini ? (
            <div className="row wrap" style={{ gap: 8 }}>
              <span
                className={
                  "badge " +
                  (isPoorQuality
                    ? "s2"
                    : isUncertain
                      ? "s1"
                      : s.isHealthy
                        ? ""
                        : "s3")
                }
              >
                {isPoorQuality
                  ? "Image quality insufficient"
                  : isUncertain
                    ? "Inconclusive"
                    : s.isHealthy
                      ? "Healthy foliage"
                      : "Gemini Vision assessment"}
              </span>
              {s.certainty && (
                <span
                  className={
                    "badge " +
                    (s.certainty === "high"
                      ? ""
                      : s.certainty === "medium"
                        ? "s3"
                        : "s1")
                  }
                >
                  Certainty: {s.certainty.charAt(0).toUpperCase() + s.certainty.slice(1)}
                </span>
              )}
            </div>
          ) : isReal ? (
            <span className={"badge " + (isUncertain ? "s1" : "s3")}>
              {isUncertain ? "Uncertain prediction" : "AI classification"}
            </span>
          ) : (
            <Badge score={s.score} />
          )}
          <h1>
            {isGemini
              ? isPoorQuality
                ? "Clearer leaf photo needed"
                : isUncertain
                  ? "Assessment inconclusive"
                  : s.possibleCondition || s.diseaseName || "Assessment available"
              : isReal
                ? s.diseaseName || s.condition
                : s.condition}
          </h1>
          {isGemini ? (
            <>
              <p>
                <strong>{s.plantName || s.cropType || "Unidentified plant"}</strong>
                {s.possibleSpecies ? ` · ${s.possibleSpecies}` : ""}
                {s.cropType && s.cropType !== s.plantName ? ` · ${s.cropType}` : ""}
                {s.inferenceTimeMs !== undefined ? ` · ${Math.round(s.inferenceTimeMs)} ms` : ""}
              </p>
              {s.explanation && (
                <div className="inset stack" style={{ gap: 6 }}>
                  <h3>Visual explanation</h3>
                  <p>{s.explanation}</p>
                </div>
              )}
              {(isPoorQuality || isUncertain) && (
                <div className="notice" role="status">
                  <strong>
                    {isPoorQuality
                      ? "Image quality insufficient · "
                      : "Inconclusive · not a confirmed diagnosis. "}
                  </strong>
                  {s.retakeGuidance ||
                    "Upload a sharp, well-lit leaf photograph showing visible details clearly, or consult a qualified plant specialist."}
                </div>
              )}
              {s.qualityIssues && s.qualityIssues.length > 0 && (
                <div className="inset">
                  <h3>Detected image quality issues</h3>
                  <GuidanceList items={s.qualityIssues} />
                </div>
              )}
              {s.visibleSymptoms && s.visibleSymptoms.length > 0 && (
                <div className="inset">
                  <h3>Visible symptoms</h3>
                  <GuidanceList items={s.visibleSymptoms} />
                </div>
              )}
              {s.imageQuality?.quality_warning && (
                <div className="notice" role="status">
                  <strong>Image quality warning · </strong>
                  This photo may be blurry (blur score: {s.imageQuality.blur_score}). Results may
                  be less reliable.
                </div>
              )}
              {s.uncertainty?.note && <small>{s.uncertainty.note}</small>}
              {isEligibleCareGuidance(s) && (
                <button
                  type="button"
                  className="link"
                  onClick={() =>
                    document.getElementById("care")?.scrollIntoView({ behavior: "smooth" })
                  }
                >
                  {s.careGuidance.is_healthy || s.careGuidance.category === "healthy"
                    ? "View verified routine care guidance ↓"
                    : "View verified care & prevention guidance ↓"}
                </button>
              )}
              {s.model && (
                <small>
                  Engine: {s.model.arch}
                  {s.matchedKbClass ? ` · Verified KB match: ${s.matchedKbClass}` : " · No verified KB match"}
                </small>
              )}
            </>
          ) : isReal ? (
            <>
              <p>
                <strong>{s.plantName}</strong> · {s.confidence}% model confidence
                {s.inferenceTimeMs !== undefined ? ` · ${s.inferenceTimeMs} ms` : ""}
              </p>
              <progress max="100" value={s.confidence} />
              {isUncertain && (
                <div className="notice" role="status">
                  <strong>Uncertain prediction · not a confirmed diagnosis. </strong>
                  {isOodUnavailable
                    ? "Out-of-distribution screening did not run, and "
                    : "The image passed crop screening, but "}
                  top model confidence ({s.confidence}%) is below the provisional engineering
                  threshold ({Math.round((s.uncertainty?.threshold ?? 0.7) * 100)}%). Try a sharp,
                  well-lit photo with a single leaf filling the frame.
                </div>
              )}
              {s.imageQuality?.quality_warning && (
                <div className="notice" role="status">
                  <strong>Image quality warning · </strong>
                  This photo may be blurry (blur score: {s.imageQuality.blur_score}). Results may
                  be less reliable.
                </div>
              )}
              {s.uncertainty?.note && <small>{s.uncertainty.note}</small>}
              {s.topK && s.topK.length > 0 && (
                <div className="stack" style={{ gap: 10 }}>
                  <h3>Top 3 predictions</h3>
                  {s.topK.map((item) => (
                    <div key={item.class_name}>
                      <div className="between">
                        <span>
                          {item.rank}. {item.plant_name} · {item.disease_name}
                        </span>
                        <strong>{item.confidence_percent.toFixed(2)}%</strong>
                      </div>
                      <progress max="100" value={item.confidence_percent} />
                    </div>
                  ))}
                </div>
              )}
              {isEligibleCareGuidance(s) && (
                <button
                  type="button"
                  className="link"
                  onClick={() =>
                    document.getElementById("care")?.scrollIntoView({ behavior: "smooth" })
                  }
                >
                  {s.careGuidance.is_healthy || s.careGuidance.category === "healthy"
                    ? "View routine care guidance ↓"
                    : "View care & prevention guidance ↓"}
                </button>
              )}
              {s.ood?.available && (
                <small>
                  OOD screening: {s.ood.status} ({s.ood.method}, score {s.ood.score ?? "—"},
                  threshold {s.ood.threshold ?? "—"}, {s.ood.calibration_operating_point})
                </small>
              )}
              {s.model && (
                <small>
                  Model: {s.model.arch} · {s.model.num_classes} classes · {s.model.device} · Class:{" "}
                  {s.predictedClass}
                </small>
              )}
            </>
          ) : (
            <>
              <p>
                {s.confidence}% sample confidence ·{" "}
                {healthy ? "No visible damage" : s.score < 50 ? "High severity" : "Moderate severity"}
              </p>
              <progress max="100" value={s.confidence} />
              <h3>Visual symptom analysis</h3>
              <p>
                {healthy
                  ? "Even coloration with no apparent lesions."
                  : spot
                    ? "Brown lesions, yellowing around affected areas and irregular discoloration."
                    : s.condition === "Dry tips"
                      ? "Browning along leaf tips and edges."
                      : "Drooping foliage and loss of firmness."}{" "}
                Sample affected area: {healthy ? "0" : s.score < 50 ? "28" : "12"}%.
              </p>
              <button
                className="link"
                onClick={() => document.getElementById("care")?.scrollIntoView({ behavior: "smooth" })}
              >
                View treatment recommendations ↓
              </button>
            </>
          )}
          {!isReal && !plant && !linkedBackendPlantId && (
            <div className="stack" style={{ gap: 4 }}>
              <button className="btn secondary" onClick={() => open(true)}>
                <Plus />
                Add plant to My Plants (local sample only)
              </button>
              <small>
                Creates a browser-local sample record only — does not create a backend plant
                profile for recovery tracking.
              </small>
            </div>
          )}
          {recoveryEligibility.eligible ? (
            <div className="inset stack" style={{ gap: 10 }}>
              <div className="between wrap" style={{ gap: 8 }}>
                <div className="row" style={{ gap: 8 }}>
                  <HeartPulse size={17} />
                  <h3>Start persistent recovery tracking</h3>
                </div>
                <button
                  type="button"
                  className="btn secondary"
                  disabled={startingJourney}
                  onClick={() => setCreatingBackendPlant(true)}
                >
                  <Plus size={15} />
                  New saved plant
                </button>
              </div>
              {plant && (
                <small role="status">
                  <strong>{plant.name}</strong> is a browser-local sample plant and cannot start
                  persistent backend recovery. Select or create a saved backend plant below.
                </small>
              )}
              <label>
                Backend plant profile
                <select
                  value={selectedBackendPlantId}
                  disabled={plantsLoading || startingJourney}
                  onChange={(e) => {
                    setSelectedBackendPlantId(e.target.value);
                    scanSubmissionStore.clearError(s.id);
                    setJourneyError(null);
                  }}
                >
                  <option value="">
                    {plantsLoading
                      ? "Loading saved backend plants…"
                      : "Select a saved backend plant"}
                  </option>
                  {backendPlants.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                      {p.species ? ` · ${p.species}` : ""}
                    </option>
                  ))}
                </select>
              </label>
              {plantsError && (
                <div className="notice row" role="alert">
                  <TriangleAlert size={16} />
                  <div className="stack" style={{ gap: 4 }}>
                    <span>Could not load backend plants: {plantsError}</span>
                    <button
                      type="button"
                      className="link"
                      onClick={() => setPlantsReloadKey((k) => k + 1)}
                    >
                      <RotateCcw size={14} />
                      Retry loading plants
                    </button>
                  </div>
                </div>
              )}
              {!plantsLoading && !plantsError && !selectedBackendPlantId && (
                <small role="status">
                  {backendPlants.length === 0
                    ? "No saved backend plant profiles exist yet. Click New saved plant above to create one."
                    : "Select a saved backend plant above — or click New saved plant — to start recovery."}
                </small>
              )}
              <label>
                Baseline note (optional)
                <input
                  type="text"
                  placeholder="Optional observation about the affected leaf"
                  value={journeyNote}
                  disabled={startingJourney}
                  onChange={(e) => {
                    setJourneyNote(e.target.value);
                    scanSubmissionStore.clearError(s.id);
                    setJourneyError(null);
                  }}
                />
              </label>
              {journeyError && (
                <div className="notice row" role="alert">
                  <TriangleAlert size={16} />
                  <div className="stack" style={{ gap: 4 }}>
                    <strong>
                      {journeyError.title}
                      {journeyError.status ? ` (HTTP ${journeyError.status})` : ""}
                    </strong>
                    <span>{journeyError.message}</span>
                  </div>
                </div>
              )}
              <button
                type="button"
                className="btn"
                disabled={
                  startingJourney ||
                  plantsLoading ||
                  Boolean(plantsError) ||
                  !selectedBackendPlantId
                }
                onClick={handleStartRecovery}
              >
                <HeartPulse />
                {startingJourney
                  ? "Starting recovery journey…"
                  : journeyError?.retryable
                    ? "Retry starting recovery"
                    : "Start recovery tracking"}
              </button>
            </div>
          ) : existing ? (
            <a className="btn" href={"#journey/" + existing.id}>
              <HeartPulse />
              View recovery journey
            </a>
          ) : (
            <div className="inset stack" style={{ gap: 6 }} role="status">
              <small>
                {recoveryEligibility.reason === "missing_file"
                  ? "Original uploaded image file is no longer available in this tab. Upload the photo again in the AI Scanner to start a persistent recovery journey."
                      : recoveryEligibility.reason === "healthy_prediction"
                        ? "Healthy predictions cannot start a disease-specific recovery journey."
                        : recoveryEligibility.reason === "unsupported_crop"
                          ? "Persistent disease-specific recovery journeys currently require a verified Tomato, Potato, or Bell Pepper disease class."
                          : recoveryEligibility.reason === "uncertain_prediction"
                            ? "Recovery tracking is unavailable for inconclusive or low-certainty assessments. Retake a clear, well-lit leaf photo and scan again."
                            : recoveryEligibility.reason === "ood_unavailable"
                              ? "Recovery tracking is unavailable because unsupported-plant (OOD) screening did not run for this scan."
                              : recoveryEligibility.reason === "legacy_scan"
                                ? "Demo/legacy scans cannot start a real persistent recovery journey. Run a new scan in the AI Scanner."
                                : "Recovery tracking is unavailable because a complete supported diagnosis is missing."}
              </small>
              {recoveryEligibility.reason === "missing_file" && (
                <a className="link" href="#scanner">
                  Upload photo again
                </a>
              )}
            </div>
          )}
        </div>
      </div>
      {!isReal && spot && s.image === "/leaf0.webp" && (
        <div className="split panel blockspace">
          {["Original", "Illustrative affected regions"].map((n, i) => (
            <div key={n}>
              <h3>{n}</h3>
              <div className={"analysis " + (i ? "highlight" : "")}>
                <img src={s.image} alt={n} />
              </div>
            </div>
          ))}
        </div>
      )}
      {isReal ? (
        <CareGuidanceSection scan={s} />
      ) : (
        <section className="panel blockspace stack" id="care">
          <h2>{s.condition} · Care recommendations</h2>
          <p>
            {blight
              ? "Early blight is a fungal disease of tomatoes, favored by warm, wet conditions and splashing water."
              : healthy
                ? "No obvious stress in this scenario. Continue monitoring new growth."
                : spot
                  ? "Leaf spots may result from fungal or bacterial infections, particularly in damp, crowded conditions."
                  : "Water stress, heat or damaged roots can affect moisture uptake."}
          </p>
          <div className="cards">
            {[
              [
                "Immediate actions",
                "Inspect both sides of leaves. Isolate if contagion is suspected. Remove badly affected material only when appropriate.",
              ],
              [
                "Care adjustments",
                "Check soil moisture before watering. Improve airflow and confirm appropriate light exposure.",
              ],
              [
                "Treatment & prevention",
                blight
                  ? "Mulch to reduce soil splash, rotate tomatoes and avoid overhead watering. Ask a local extension specialist about fungicides labeled for tomato early blight. Follow protective equipment and harvest interval instructions."
                  : spot
                    ? "Keep leaves dry, sanitize tools and confirm the cause with an expert before applying any product."
                    : "Check drainage and adjust watering gradually. Avoid unnecessary pesticides.",
              ],
            ].map(([title, text]) => (
              <div className="inset" key={title}>
                <h3>{title}</h3>
                <p>{text}</p>
              </div>
            ))}
          </div>
          <small>{disclaimer}</small>
        </section>
      )}
      {add && <PlantForm scan={s} close={() => open(false)} />}
      {creatingBackendPlant && (
        <BackendPlantForm
          close={() => setCreatingBackendPlant(false)}
          onSaved={(saved) => {
            setBackendPlants((prev) =>
              prev.some((p) => p.id === saved.id) ? prev : [saved, ...prev],
            );
            setPlantsError(null);
            setSelectedBackendPlantId(saved.id);
            scanSubmissionStore.clearError(s.id);
            setJourneyError(null);
            setCreatingBackendPlant(false);
          }}
        />
      )}
    </>
  );
}
