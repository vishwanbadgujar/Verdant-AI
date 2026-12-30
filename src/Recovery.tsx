import { useState, useEffect, useRef, useCallback } from "react";
import {
  ArrowRight,
  ArrowLeftRight,
  Plus,
  ScanLine,
  HeartPulse,
  RefreshCw,
  TriangleAlert,
  Trash2,
  ExternalLink,
  ShieldAlert,
  BookOpen,
} from "lucide-react";
import { toast } from "sonner";
import {
  AreaChart,
  Area,
  ResponsiveContainer,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import { useApp, type Journey, date, today, relative, statuses, status } from "./store";
import {
  ApiError,
  listJourneys,
  getJourneyDetail,
  uploadJourneyFollowUp,
  addJourneyCareNote,
  deleteJourneyCareNote,
  updateJourneyStatus,
  resolveApiUrl,
  type BackendJourney,
  type BackendJourneyDetailResponse,
  type BackendJourneyObservationWithScan,
  type CareGuidance,
  type CareGuidanceAvailable,
  type CareSource,
  type ProgressionComparison,
  type VisualMetrics,
} from "./api";
import { Head, Demo, Modal, Upload, Empty, Section } from "./UI";

export const API_JOURNEY_PREFIX = "api:";

export function parseApiJourneyId(routeId: string): string | null {
  if (!routeId.startsWith(API_JOURNEY_PREFIX)) return null;
  const trimmed = routeId.slice(API_JOURNEY_PREFIX.length).trim();
  return trimmed ? trimmed : null;
}

export function formatApiJourneyRouteId(journeyId: string): string {
  return `${API_JOURNEY_PREFIX}${journeyId}`;
}

export type ProgressionDisplay = {
  label: string;
  badgeClass: string;
  description: string;
};

export function getProgressionDisplay(progStatus: string): ProgressionDisplay {
  switch (progStatus) {
    case "baseline_only":
      return {
        label: "Baseline recorded",
        badgeClass: "s3",
        description:
          "Baseline image and measurements are saved. Upload a follow-up scan to compare visible changes.",
      };
    case "visual_improvement_observed":
      return {
        label: "Visual improvement observed",
        badgeClass: "",
        description:
          "Visible image metrics improved between photographs. This describes image measurements only and does not prove biological recovery or cure.",
      };
    case "visual_deterioration_observed":
      return {
        label: "Visual deterioration observed",
        badgeClass: "s1",
        description:
          "Visible image metrics worsened between photographs. Inspect the plant closely and consult a qualified specialist.",
      };
    case "not_eligible":
      return {
        label: "Not eligible",
        badgeClass: "s2",
        description:
          "Automated visual comparison was blocked by eligibility or out-of-distribution screening rules.",
      };
    case "inconclusive":
    default:
      return {
        label: "Inconclusive",
        badgeClass: "s3",
        description:
          "Automated visual comparison could not determine a reliable change. Do not interpret this as improvement or deterioration.",
      };
  }
}

export function getObservationEligibilityLabel(eligibilityStatus: string): {
  label: string;
  badgeClass: string;
} {
  switch (eligibilityStatus) {
    case "eligible":
      return { label: "Eligible assessment", badgeClass: "" };
    case "unverified_uncertain":
      return { label: "Unverified · inconclusive", badgeClass: "s1" };
    case "unverified_ood_unavailable":
      return { label: "Unverified · OOD unavailable", badgeClass: "s1" };
    default:
      return { label: eligibilityStatus || "Unverified", badgeClass: "s2" };
  }
}

function formatIsoDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso;
  return parsed.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

function formatIsoDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso;
  return parsed.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export type FollowUpSubmissionError = {
  kind:
    | "idempotency_conflict"
    | "duplicate_or_conflict"
    | "ood_or_validation"
    | "unavailable"
    | "network_or_unknown";
  title: string;
  message: string;
  status?: number;
  retryable: boolean;
  resetIdempotencyKey: boolean;
};

export function classifyFollowUpError(err: unknown): FollowUpSubmissionError {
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
        title: "Duplicate photo or journey conflict",
        message: err.message,
        status: 409,
        retryable: false,
        resetIdempotencyKey: false,
      };
    }
    if (err.status === 422) {
      return {
        kind: "ood_or_validation",
        title: "Follow-up image rejected",
        message: err.message,
        status: 422,
        retryable: false,
        resetIdempotencyKey: true,
      };
    }
    if (err.status === 400) {
      return {
        kind: "ood_or_validation",
        title: "Invalid follow-up request",
        message: err.message,
        status: 400,
        retryable: false,
        resetIdempotencyKey: true,
      };
    }
    if (err.status === 429) {
      return {
        kind: "unavailable",
        title: "Gemini quota exceeded",
        message: err.message,
        status: 429,
        retryable: true,
        resetIdempotencyKey: false,
      };
    }
    if (err.status === 504) {
      return {
        kind: "unavailable",
        title: "Gemini request timed out",
        message: err.message,
        status: 504,
        retryable: true,
        resetIdempotencyKey: false,
      };
    }
    if (err.status === 502) {
      return {
        kind: "unavailable",
        title: "Gemini provider error",
        message: err.message,
        status: 502,
        retryable: true,
        resetIdempotencyKey: false,
      };
    }
    if (err.status === 503) {
      return {
        kind: "unavailable",
        title: "Recovery or AI service unavailable",
        message: err.message,
        status: 503,
        retryable: true,
        resetIdempotencyKey: false,
      };
    }
    return {
      kind: "network_or_unknown",
      title: "Could not upload follow-up",
      message: err.message,
      status: err.status,
      retryable: true,
      resetIdempotencyKey: false,
    };
  }
  return {
    kind: "network_or_unknown",
    title: "Could not upload follow-up",
    message: "Unexpected error while uploading the follow-up scan. Please try again.",
    retryable: true,
    resetIdempotencyKey: false,
  };
}

// Strictly in-memory follow-up idempotency cache (no localStorage/sessionStorage).
const MAX_FOLLOWUP_INTENTS = 50;
const followUpIntents = new Map<string, string>();
const pendingFollowUps = new Set<string>();

export type FollowUpCareGuidanceEntry = {
  observationId: string;
  eligibilityStatus: string;
  diagnosisChanged: boolean;
  careGuidance: CareGuidance;
};

export type FollowUpSubmissionSnapshot = {
  pending: boolean;
  error: FollowUpSubmissionError | null;
  completedCount: number;
  latestCareGuidance: FollowUpCareGuidanceEntry | null;
};

type FollowUpSubmissionListener = (snapshot: FollowUpSubmissionSnapshot) => void;

const DEFAULT_FOLLOWUP_SNAPSHOT: FollowUpSubmissionSnapshot = {
  pending: false,
  error: null,
  completedCount: 0,
  latestCareGuidance: null,
};

export function createFollowUpSubmissionStore(
  pendingSet: Set<string> = new Set(),
  maxEntries: number = MAX_FOLLOWUP_INTENTS,
) {
  const states = new Map<string, FollowUpSubmissionSnapshot>();
  const listeners = new Map<string, Set<FollowUpSubmissionListener>>();

  function getSnapshot(journeyId: string): FollowUpSubmissionSnapshot {
    return states.get(journeyId) ?? DEFAULT_FOLLOWUP_SNAPSHOT;
  }

  function emit(journeyId: string, snapshot: FollowUpSubmissionSnapshot): void {
    if (states.has(journeyId)) states.delete(journeyId);
    states.set(journeyId, snapshot);
    if (states.size > maxEntries) {
      for (const key of states.keys()) {
        if (states.size <= maxEntries) break;
        if (pendingSet.has(key) || key === journeyId) continue;
        states.delete(key);
      }
    }
    if (snapshot.pending) {
      pendingSet.add(journeyId);
    } else {
      pendingSet.delete(journeyId);
    }
    const active = listeners.get(journeyId);
    if (active) {
      for (const listener of active) {
        listener(snapshot);
      }
    }
  }

  function subscribe(journeyId: string, listener: FollowUpSubmissionListener): () => void {
    let active = listeners.get(journeyId);
    if (!active) {
      active = new Set();
      listeners.set(journeyId, active);
    }
    active.add(listener);
    listener(getSnapshot(journeyId));
    return () => {
      const current = listeners.get(journeyId);
      if (!current) return;
      current.delete(listener);
      if (current.size === 0) listeners.delete(journeyId);
    };
  }

  function begin(journeyId: string): boolean {
    if (pendingSet.has(journeyId)) return false;
    const prev = getSnapshot(journeyId);
    emit(journeyId, { ...prev, pending: true, error: null });
    return true;
  }

  function succeed(
    journeyId: string,
    latestCareGuidance: FollowUpCareGuidanceEntry | null,
  ): void {
    const prev = getSnapshot(journeyId);
    emit(journeyId, {
      pending: false,
      error: null,
      completedCount: prev.completedCount + 1,
      latestCareGuidance,
    });
  }

  function fail(journeyId: string, error: FollowUpSubmissionError): void {
    const prev = getSnapshot(journeyId);
    emit(journeyId, { ...prev, pending: false, error });
  }

  function clearError(journeyId: string): void {
    if (pendingSet.has(journeyId)) return;
    const prev = getSnapshot(journeyId);
    if (prev.error !== null) {
      emit(journeyId, { ...prev, error: null });
    }
  }

  return {
    getSnapshot,
    subscribe,
    begin,
    succeed,
    fail,
    clearError,
    isPending: (journeyId: string) => pendingSet.has(journeyId),
    listenerCount: (journeyId: string) => listeners.get(journeyId)?.size ?? 0,
    stateCount: () => states.size,
  };
}

const followUpSubmissionStore = createFollowUpSubmissionStore(pendingFollowUps);

export function buildFollowUpIntentSignature(
  journeyId: string,
  file: Pick<File, "name" | "size" | "lastModified" | "type">,
  note: string,
  sameLeafConfirmed: boolean = false,
): string {
  return JSON.stringify([
    journeyId,
    file.name,
    file.size,
    file.lastModified,
    file.type,
    note.trim(),
    Boolean(sameLeafConfirmed),
  ]);
}

export function getOrCreateFollowUpIntentKey(
  signature: string,
  intents: Map<string, string> = followUpIntents,
  generateKey: () => string = () => crypto.randomUUID(),
  maxEntries: number = MAX_FOLLOWUP_INTENTS,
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

export function clearFollowUpIntentKey(
  signature: string,
  intents: Map<string, string> = followUpIntents,
): void {
  intents.delete(signature);
}

function isSafeHttpsUrl(url: unknown): url is string {
  if (typeof url !== "string" || !url.trim()) return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" && Boolean(parsed.hostname);
  } catch {
    return false;
  }
}

export function isDisplayableFollowUpCareGuidance(
  cg: CareGuidance | null | undefined,
  eligibilityStatus: string,
  diagnosisChanged: boolean,
): cg is CareGuidanceAvailable {
  if (eligibilityStatus !== "eligible" || diagnosisChanged) return false;
  if (!cg || cg.available !== true || cg.status !== "available") return false;
  const r = cg as unknown as Record<string, unknown>;
  if (
    typeof r.summary !== "string" ||
    !r.summary.trim() ||
    typeof r.disclaimer !== "string" ||
    !r.disclaimer.trim()
  ) {
    return false;
  }
  const sources = r.sources as CareSource[] | undefined;
  return (
    Array.isArray(sources) &&
    sources.length > 0 &&
    sources.every((s) => isSafeHttpsUrl(s?.url) && typeof s.title === "string")
  );
}

const delta = (j: Journey) => j.entries.at(-1)!.score - j.entries[0].score;
const demoState = (j: Journey) =>
  j.done ? "Completed" : delta(j) > 0 ? "Improving" : delta(j) < 0 ? "Inspect again" : "Monitoring";

function backendCardImage(j: BackendJourney): string {
  return resolveApiUrl(`/api/recovery/images/${encodeURIComponent(j.baseline_scan_id)}`);
}

export default function Recovery() {
  const { db, route, id } = useApp(),
    [filter, set] = useState("All"),
    [apiJourneys, setApiJourneys] = useState<BackendJourney[]>([]),
    [apiLoading, setApiLoading] = useState(true),
    [apiError, setApiError] = useState<string | null>(null),
    [reloadKey, setReloadKey] = useState(0);

  const apiJourneyId = route === "journey" ? parseApiJourneyId(id) : null;

  useEffect(() => {
    if (route === "journey") return;
    const ctrl = new AbortController();
    setApiLoading(true);
    setApiError(null);
    listJourneys({}, undefined, ctrl.signal)
      .then((res) => {
        setApiJourneys(res.journeys);
        setApiLoading(false);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setApiJourneys([]);
        setApiLoading(false);
        setApiError(
          err instanceof ApiError
            ? err.message
            : "Could not load saved recovery journeys from the backend.",
        );
      });
    return () => ctrl.abort();
  }, [route, reloadKey]);

  if (route === "journey") {
    if (apiJourneyId) {
      return <RealJourneyDetail journeyId={apiJourneyId} />;
    }
    const journey = db.journeys.find((j) => j.id === id);
    return journey ? (
      <DemoDetail j={journey} />
    ) : (
      <Empty>
        <a href="#recovery">Back to Recovery Center</a>
      </Empty>
    );
  }

  const demoList = db.journeys.filter(
    (j) => filter === "All" || (filter === "Monitoring" ? !j.done : demoState(j) === filter),
  );
  const realList = apiJourneys.filter((j) => {
    if (filter === "All") return true;
    if (filter === "Monitoring") return j.status === "active";
    if (filter === "Completed") return j.status === "completed";
    if (filter === "Improving") return j.latest_status === "visual_improvement_observed";
    if (filter === "Inspect again") return j.latest_status === "visual_deterioration_observed";
    return true;
  });

  const realActiveCount = apiJourneys.filter((j) => j.status === "active").length;
  const realCompletedCount = apiJourneys.filter((j) => j.status === "completed").length;
  const realImprovingCount = apiJourneys.filter(
    (j) => j.latest_status === "visual_improvement_observed",
  ).length;
  const realWorseningCount = apiJourneys.filter(
    (j) => j.latest_status === "visual_deterioration_observed",
  ).length;

  return (
    <>
      <Head title="Recovery Center" sub="Recovery isn't a moment. It's a journey.">
        <button
          type="button"
          className="btn secondary"
          disabled={apiLoading}
          onClick={() => setReloadKey((k) => k + 1)}
        >
          <RefreshCw size={16} />
          {apiLoading ? "Refreshing…" : "Refresh"}
        </button>
        <a className="btn" href="#scanner">
          <ScanLine />
          New scan
        </a>
      </Head>
      <div className="banner">
        <HeartPulse size={36} />
        <h2>Saved recovery overview</h2>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          {[
            ["Monitoring", realActiveCount],
            ["Completed", realCompletedCount],
            ["Improving", realImprovingCount],
            ["Inspect again", realWorseningCount],
          ].map(([n, count]) => (
            <button
              className={filter === n ? "selected" : ""}
              key={String(n)}
              onClick={() => set(n === filter ? "All" : String(n))}
            >
              <b>{apiError || apiLoading ? "—" : count}</b>
              {n}
            </button>
          ))}
        </div>
      </div>

      <Section title={filter === "All" ? "Saved recovery journeys" : `Saved · ${filter}`}>
        {filter !== "All" && <button onClick={() => set("All")}>Show all</button>}
      </Section>

      {apiError ? (
        <div className="panel stack" role="alert">
          <div className="row" style={{ gap: 10 }}>
            <TriangleAlert size={18} />
            <strong>Could not load saved recovery journeys</strong>
          </div>
          <p>{apiError}</p>
          <div className="row wrap">
            <button
              type="button"
              className="btn secondary"
              onClick={() => setReloadKey((k) => k + 1)}
            >
              <RefreshCw size={16} />
              Retry loading journeys
            </button>
          </div>
        </div>
      ) : apiLoading ? (
        <div className="panel" role="status">
          <p>Loading saved recovery journeys…</p>
        </div>
      ) : realList.length > 0 ? (
        <div className="cards">
          {realList.map((j) => {
            const prog = getProgressionDisplay(j.latest_status);
            return (
              <a
                className="panel journey"
                href={"#journey/" + formatApiJourneyRouteId(j.id)}
                key={j.id}
              >
                <img
                  className="feature"
                  src={backendCardImage(j)}
                  crossOrigin="use-credentials"
                  alt={`${j.baseline_crop} · ${j.baseline_disease}`}
                />
                <div className="row wrap" style={{ gap: 6 }}>
                  <span className="badge">Saved</span>
                  <span className={"badge " + prog.badgeClass}>{prog.label}</span>
                </div>
                <h2>{j.baseline_crop}</h2>
                <p>{j.baseline_disease}</p>
                <small>
                  {j.status === "completed" ? "Completed" : "Active"} · Started{" "}
                  {formatIsoDate(j.started_at)} · Updated {formatIsoDate(j.updated_at)}
                </small>
                <span className="link">
                  View journey <ArrowRight />
                </span>
              </a>
            );
          })}
        </div>
      ) : (
        <Empty>
          {apiJourneys.length === 0
            ? "No saved recovery journeys yet. Start one from an eligible disease scan in the AI Scanner."
            : "No saved recovery journeys match this filter."}
        </Empty>
      )}

      <div className="blockspace">
        <Demo />
        <Section title={filter === "All" ? "Demo journeys (local storage)" : `Demo · ${filter}`}>
          {filter !== "All" && <button onClick={() => set("All")}>Show all</button>}
        </Section>
        <div className="cards">
          {demoList.map((j) => {
            const last = j.entries.at(-1)!;
            return (
              <a className="panel journey" href={"#journey/" + j.id} key={j.id}>
                <img className="feature" src={last.image} alt={j.name} />
                <div className="between">
                  <h2>{j.name}</h2>
                  <span className="badge s3">Demo</span>
                </div>
                <p>
                  {j.condition} → {statuses[status(last.score)]} ({last.score}/100)
                </p>
                <progress value={last.score} max="100" />
                <small>
                  {demoState(j)} · Updated {relative(last.date)}
                </small>
                <span className="link">
                  View demo journey <ArrowRight />
                </span>
              </a>
            );
          })}
        </div>
        {!demoList.length && <Empty>No demo journeys match this filter.</Empty>}
      </div>
    </>
  );
}

function VisualMetricsGrid({ metrics }: { metrics: VisualMetrics }) {
  if (!metrics.available || metrics.status !== "ok") {
    return (
      <div className="inset stack" style={{ gap: 6 }}>
        <strong>Visual metrics unavailable ({metrics.status})</strong>
        <small>
          Reason: {metrics.reason || "insufficient_image_quality"}. No visual leaf measurements were
          fabricated.
        </small>
        {metrics.warnings?.length > 0 && (
          <small>Warnings: {metrics.warnings.join(", ")}</small>
        )}
        <small>Method: {metrics.method_version || "—"}</small>
      </div>
    );
  }

  return (
    <div className="stack" style={{ gap: 10 }}>
      <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
        <div className="inset">
          <small>Leaf coverage</small>
          <strong>
            {metrics.leaf_mask_coverage !== null
              ? `${(metrics.leaf_mask_coverage * 100).toFixed(1)}%`
              : "—"}
          </strong>
        </div>
        <div className="inset">
          <small>Green tissue ratio</small>
          <strong>
            {metrics.green_tissue_ratio !== null
              ? `${(metrics.green_tissue_ratio * 100).toFixed(1)}%`
              : "—"}
          </strong>
        </div>
        <div className="inset">
          <small>Discolored area</small>
          <strong>
            {metrics.discolored_area_pct !== null
              ? `${metrics.discolored_area_pct.toFixed(2)}%`
              : "—"}
          </strong>
        </div>
        <div className="inset">
          <small>Lesion regions</small>
          <strong>{metrics.lesion_region_count ?? "—"}</strong>
        </div>
        <div className="inset">
          <small>Mean brightness</small>
          <strong>{metrics.mean_brightness !== null ? metrics.mean_brightness.toFixed(1) : "—"}</strong>
        </div>
        <div className="inset">
          <small>Blur score</small>
          <strong>{metrics.blur_score !== null ? metrics.blur_score.toFixed(1) : "—"}</strong>
        </div>
      </div>
      {metrics.warnings?.length > 0 && (
        <small>Image warnings: {metrics.warnings.join(", ")}</small>
      )}
      <small>
        Method: {metrics.method_version}
        {metrics.disclaimer ? ` · ${metrics.disclaimer}` : ""}
      </small>
    </div>
  );
}

function ComparisonSummary({ comparison }: { comparison: ProgressionComparison }) {
  const disp = getProgressionDisplay(comparison.status);
  const deltas = comparison.deltas;
  const diagChanged = Boolean(comparison.diagnosis_changed);

  return (
    <div className="stack" style={{ gap: 12 }}>
      <div className="row wrap" style={{ gap: 8 }}>
        <span className={"badge " + disp.badgeClass}>{disp.label}</span>
        {comparison.comparability?.comparable === false && (
          <span className="badge s3">Not comparable</span>
        )}
        {diagChanged && <span className="badge s1">Diagnosis changed</span>}
      </div>
      <p>{disp.description}</p>
      {diagChanged && comparison.diagnosis_context && (
        <div className="notice row" role="alert">
          <TriangleAlert size={16} />
          <span>
            Follow-up classification ({comparison.diagnosis_context.followup_class}) differed from
            the immutable baseline ({comparison.diagnosis_context.baseline_class}). Comparison is
            forced to <strong>inconclusive</strong> and care guidance is withheld.
          </span>
        </div>
      )}
      {comparison.continuity && comparison.continuity.user_attestation !== "baseline" && (
        <small role="status">
          Leaf continuity:{" "}
          {comparison.continuity.automated_check?.status === "likely_different_view"
            ? "Possible different leaf or view detected — comparison forced to inconclusive."
            : comparison.continuity.user_attestation === "user_confirmed_same_leaf"
              ? "User confirmed same leaf (not automatically proven by computer vision)."
              : comparison.continuity.user_attestation === "different_leaf_or_view"
                ? "Marked as a different leaf or view — comparison forced to inconclusive."
                : "Unverified same-leaf continuity — comparison forced to inconclusive."}
        </small>
      )}
      {deltas && (
        <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
          <div className="inset">
            <small>Δ Discolored area</small>
            <strong>
              {deltas.discolored_area_pct !== null
                ? `${deltas.discolored_area_pct > 0 ? "+" : ""}${deltas.discolored_area_pct.toFixed(2)} pp`
                : "—"}
            </strong>
          </div>
          <div className="inset">
            <small>Δ Green tissue ratio</small>
            <strong>
              {deltas.green_tissue_ratio !== null
                ? `${deltas.green_tissue_ratio > 0 ? "+" : ""}${(deltas.green_tissue_ratio * 100).toFixed(2)} pp`
                : "—"}
            </strong>
          </div>
          <div className="inset">
            <small>Δ Lesion regions</small>
            <strong>
              {deltas.lesion_region_count !== null
                ? `${deltas.lesion_region_count > 0 ? "+" : ""}${deltas.lesion_region_count}`
                : "—"}
            </strong>
          </div>
          <div className="inset">
            <small>Δ Leaf coverage</small>
            <strong>
              {deltas.leaf_mask_coverage !== null
                ? `${deltas.leaf_mask_coverage > 0 ? "+" : ""}${(deltas.leaf_mask_coverage * 100).toFixed(2)} pp`
                : "—"}
            </strong>
          </div>
          <div className="inset">
            <small>Δ Brightness</small>
            <strong>
              {deltas.mean_brightness !== null
                ? `${deltas.mean_brightness > 0 ? "+" : ""}${deltas.mean_brightness.toFixed(1)}`
                : "—"}
            </strong>
          </div>
          <div className="inset">
            <small>Blur ratio</small>
            <strong>{deltas.blur_ratio !== null ? `${deltas.blur_ratio.toFixed(2)}×` : "—"}</strong>
          </div>
        </div>
      )}
      {comparison.comparability?.blocking_reasons?.length > 0 && (
        <small>
          Blocking reasons: {comparison.comparability.blocking_reasons.join(", ")}
        </small>
      )}
      {comparison.warnings?.length > 0 && (
        <small>Warnings: {comparison.warnings.join(", ")}</small>
      )}
      <small>{comparison.disclaimer}</small>
    </div>
  );
}

function RealJourneyDetail({ journeyId }: { journeyId: string }) {
  const [detail, setDetail] = useState<BackendJourneyDetailResponse | null>(null),
    [loading, setLoading] = useState(true),
    [loadError, setLoadError] = useState<string | null>(null),
    [reloadKey, setReloadKey] = useState(0),
    [side, toggleSide] = useState(false),
    [pos, move] = useState(50),
    [modal, setModal] = useState<"" | "followup" | "note">(""),
    [followUpFile, setFollowUpFile] = useState<File | null>(null),
    [followUpPreview, setFollowUpPreview] = useState(""),
    [followUpNote, setFollowUpNote] = useState(""),
    [sameLeafConfirmed, setSameLeafConfirmed] = useState(false),
    [followUpBusy, setFollowUpBusy] = useState(
      () => followUpSubmissionStore.getSnapshot(journeyId).pending,
    ),
    [followUpError, setFollowUpError] = useState<FollowUpSubmissionError | null>(
      () => followUpSubmissionStore.getSnapshot(journeyId).error,
    ),
    [sessionCareGuidance, setSessionCareGuidance] = useState<FollowUpCareGuidanceEntry | null>(
      () => followUpSubmissionStore.getSnapshot(journeyId).latestCareGuidance,
    ),
    [noteText, setNoteText] = useState(""),
    [noteBusy, setNoteBusy] = useState(false),
    [noteError, setNoteError] = useState<string | null>(null),
    [deletingNoteId, setDeletingNoteId] = useState<string | null>(null),
    [statusBusy, setStatusBusy] = useState(false),
    [mutationError, setMutationError] = useState<string | null>(null),
    submittingFollowUpRef = useRef(false);

  const loadJourney = useCallback(
    (signal?: AbortSignal) => {
      setLoading(true);
      setLoadError(null);
      getJourneyDetail(journeyId, undefined, signal)
        .then((res) => {
          setDetail(res);
          setLoading(false);
        })
        .catch((err) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setLoading(false);
          setLoadError(
            err instanceof ApiError
              ? err.message
              : "Could not load this recovery journey from the backend.",
          );
        });
    },
    [journeyId],
  );

  useEffect(() => {
    const ctrl = new AbortController();
    loadJourney(ctrl.signal);
    return () => ctrl.abort();
  }, [loadJourney, reloadKey]);

  useEffect(() => {
    let lastSeenCompleted = followUpSubmissionStore.getSnapshot(journeyId).completedCount;
    return followUpSubmissionStore.subscribe(journeyId, (snapshot) => {
      setFollowUpBusy(snapshot.pending);
      setFollowUpError(snapshot.error);
      if (snapshot.latestCareGuidance) {
        setSessionCareGuidance(snapshot.latestCareGuidance);
      }
      if (snapshot.completedCount > lastSeenCompleted) {
        lastSeenCompleted = snapshot.completedCount;
        setModal((current) => (current === "followup" ? "" : current));
        setFollowUpFile(null);
        setFollowUpPreview("");
        setFollowUpNote("");
        setSameLeafConfirmed(false);
        setReloadKey((k) => k + 1);
      }
    });
  }, [journeyId]);

  function closeModal() {
    setModal("");
    setFollowUpFile(null);
    setFollowUpPreview("");
    setFollowUpNote("");
    setSameLeafConfirmed(false);
    followUpSubmissionStore.clearError(journeyId);
    setFollowUpError(null);
    setNoteText("");
    setNoteError(null);
  }

  async function handleSubmitFollowUp(e: React.FormEvent) {
    e.preventDefault();
    if (submittingFollowUpRef.current || followUpSubmissionStore.isPending(journeyId)) return;
    if (!followUpFile) {
      setFollowUpError({
        kind: "ood_or_validation",
        title: "Image required",
        message: "Please select a JPEG, PNG, or WebP leaf photo before uploading.",
        retryable: false,
        resetIdempotencyKey: false,
      });
      return;
    }

    const signature = buildFollowUpIntentSignature(
      journeyId,
      followUpFile,
      followUpNote,
      sameLeafConfirmed,
    );
    const idempotencyKey = getOrCreateFollowUpIntentKey(signature);

    if (!followUpSubmissionStore.begin(journeyId)) return;
    submittingFollowUpRef.current = true;

    try {
      const result = await uploadJourneyFollowUp(journeyId, {
        file: followUpFile,
        note: followUpNote.trim(),
        sameLeafConfirmed: sameLeafConfirmed ? true : undefined,
        idempotencyKey,
      });
      clearFollowUpIntentKey(signature);
      followUpSubmissionStore.succeed(journeyId, {
        observationId: result.data.observation.id,
        eligibilityStatus: result.data.observation.eligibility_status,
        diagnosisChanged: Boolean(result.data.comparison_vs_baseline?.diagnosis_changed),
        careGuidance: result.data.care_guidance,
      });
      if (result.replayed) {
        toast.info("Existing follow-up observation returned (replayed request).");
      } else {
        toast.success("Follow-up scan recorded.");
      }
    } catch (err) {
      const classified = classifyFollowUpError(err);
      if (classified.resetIdempotencyKey) {
        clearFollowUpIntentKey(signature);
      }
      followUpSubmissionStore.fail(journeyId, classified);
    } finally {
      submittingFollowUpRef.current = false;
    }
  }

  async function handleAddNote(e: React.FormEvent) {
    e.preventDefault();
    const cleaned = noteText.trim();
    if (!cleaned) {
      setNoteError("Care note must not be empty.");
      return;
    }
    setNoteBusy(true);
    setNoteError(null);
    try {
      await addJourneyCareNote(journeyId, cleaned);
      toast.success("Care note added.");
      closeModal();
      setReloadKey((k) => k + 1);
    } catch (err) {
      setNoteError(
        err instanceof ApiError ? err.message : "Could not save care note. Please try again.",
      );
    } finally {
      setNoteBusy(false);
    }
  }

  async function handleDeleteNote(noteId: string) {
    setDeletingNoteId(noteId);
    setMutationError(null);
    try {
      await deleteJourneyCareNote(journeyId, noteId);
      toast.success("Care note deleted.");
      setReloadKey((k) => k + 1);
    } catch (err) {
      setMutationError(
        err instanceof ApiError ? err.message : "Could not delete care note. Please try again.",
      );
    } finally {
      setDeletingNoteId(null);
    }
  }

  async function handleToggleStatus() {
    if (!detail) return;
    const nextStatus = detail.journey.status === "completed" ? "active" : "completed";
    setStatusBusy(true);
    setMutationError(null);
    try {
      await updateJourneyStatus(journeyId, nextStatus);
      toast.success(
        nextStatus === "completed" ? "Journey marked complete." : "Journey resumed.",
      );
      setReloadKey((k) => k + 1);
    } catch (err) {
      setMutationError(
        err instanceof ApiError
          ? err.message
          : "Could not update journey status. Please try again.",
      );
    } finally {
      setStatusBusy(false);
    }
  }

  if (loading && !detail) {
    return (
      <>
        <Head title="Recovery Journey" parent={["Recovery Center", "recovery"]} />
        <div className="panel" role="status">
          <p>Loading saved recovery journey…</p>
        </div>
      </>
    );
  }

  if (loadError && !detail) {
    return (
      <>
        <Head title="Recovery Journey" parent={["Recovery Center", "recovery"]} />
        <div className="panel stack" role="alert">
          <div className="row" style={{ gap: 10 }}>
            <TriangleAlert size={18} />
            <strong>Could not load saved recovery journey</strong>
          </div>
          <p>{loadError}</p>
          <div className="row wrap">
            <button
              type="button"
              className="btn secondary"
              onClick={() => setReloadKey((k) => k + 1)}
            >
              <RefreshCw size={16} />
              Retry
            </button>
            <a className="btn" href="#recovery">
              Back to Recovery Center
            </a>
          </div>
        </div>
      </>
    );
  }

  if (!detail) {
    return (
      <Empty>
        Recovery journey unavailable. <a href="#recovery">Back to Recovery Center</a>
      </Empty>
    );
  }

  const { journey, plant, observations, care_notes, latest_comparison } = detail;
  const baselineObs: BackendJourneyObservationWithScan | undefined =
    observations.find((o) => o.role === "baseline") || observations[0];
  const latestObs: BackendJourneyObservationWithScan | undefined =
    observations.length > 0 ? observations[observations.length - 1] : undefined;
  const hasFollowUp = Boolean(baselineObs && latestObs && latestObs.id !== baselineObs.id);
  const activeComparison = latest_comparison ?? baselineObs?.comparison_vs_baseline ?? null;
  const progDisplay = getProgressionDisplay(activeComparison?.status ?? journey.latest_status);
  const isCompleted = journey.status === "completed";

  return (
    <>
      <Head
        title={plant?.name || `${journey.baseline_crop} Journey`}
        sub={`${journey.baseline_crop} · ${journey.baseline_disease} · ${isCompleted ? "Completed" : "Active"} · ${progDisplay.label}`}
        parent={["Recovery Center", "recovery"]}
      >
        <button
          type="button"
          className="btn secondary"
          disabled={loading}
          onClick={() => setReloadKey((k) => k + 1)}
        >
          <RefreshCw size={16} />
          {loading ? "Refreshing…" : "Refresh"}
        </button>
        {!isCompleted && (
          <>
            <button type="button" className="btn secondary" onClick={() => setModal("note")}>
              Log care
            </button>
            <button type="button" className="btn" onClick={() => setModal("followup")}>
              <ScanLine />
              Add follow-up scan
            </button>
          </>
        )}
      </Head>

      {(loadError || mutationError) && (
        <div className="notice row" role="alert">
          <TriangleAlert size={16} />
          <div className="stack" style={{ gap: 4 }}>
            <span>{loadError || mutationError}</span>
            {loadError && (
              <button
                type="button"
                className="link"
                onClick={() => setReloadKey((k) => k + 1)}
              >
                Retry refresh
              </button>
            )}
          </div>
        </div>
      )}

      <div className="split">
        <section className="panel">
          <Section title="Visual comparison">
            {hasFollowUp && (
              <button className="link" onClick={() => toggleSide(!side)}>
                <ArrowLeftRight />
                {side ? "Slider" : "Side by side"}
              </button>
            )}
          </Section>
          {baselineObs ? (
            hasFollowUp && latestObs ? (
              <>
                <div className={"compare " + (side ? "side" : "")}>
                  <img
                    src={resolveApiUrl(baselineObs.scan.image_url)}
                    crossOrigin="use-credentials"
                    alt="Baseline scan"
                  />
                  <img
                    src={resolveApiUrl(latestObs.scan.image_url)}
                    crossOrigin="use-credentials"
                    alt="Latest follow-up scan"
                    style={side ? {} : { clipPath: `inset(0 0 0 ${pos}%)` }}
                  />
                  {!side && (
                    <>
                      <span style={{ left: pos + "%" }}>
                        <ArrowLeftRight />
                      </span>
                      <input
                        type="range"
                        aria-label="Compare baseline and latest images"
                        value={pos}
                        onChange={(e) => move(+e.target.value)}
                      />
                    </>
                  )}
                </div>
                <div className="between mt-3">
                  <small>Baseline · {formatIsoDate(baselineObs.observed_at)}</small>
                  <small>Latest · {formatIsoDate(latestObs.observed_at)}</small>
                </div>
              </>
            ) : (
              <>
                <img
                  className="feature"
                  src={resolveApiUrl(baselineObs.scan.image_url)}
                  crossOrigin="use-credentials"
                  alt="Baseline scan"
                />
                <small>
                  Baseline recorded {formatIsoDate(baselineObs.observed_at)} · Add a follow-up scan
                  to compare two photographs.
                </small>
              </>
            )
          ) : (
            <Empty>Baseline image unavailable.</Empty>
          )}
        </section>

        <section className="panel stack">
          <h2>Comparison status</h2>
          {activeComparison ? (
            <ComparisonSummary comparison={activeComparison} />
          ) : (
            <p>Comparison data is not available.</p>
          )}
          {plant && (
            <small>
              Plant: {plant.name}
              {plant.species ? ` · ${plant.species}` : ""}
              {plant.location ? ` · ${plant.location}` : ""}
            </small>
          )}
          <small>
            Immutable baseline class: {journey.baseline_class} · Started{" "}
            {formatIsoDate(journey.started_at)}
            {journey.completed_at ? ` · Completed ${formatIsoDate(journey.completed_at)}` : ""}
          </small>
        </section>
      </div>

      {baselineObs && (
        <section className="panel blockspace stack">
          <h2>Baseline diagnosis & visual metrics</h2>
          <div className="row wrap" style={{ gap: 8 }}>
            <span className="badge">Baseline (immutable)</span>
            <span className="badge s3">{baselineObs.scan.prediction_status}</span>
            {baselineObs.scan.ood?.available && (
              <span className="badge">{baselineObs.scan.ood.status}</span>
            )}
          </div>
          <p>
            <strong>{baselineObs.scan.plant_name} · {baselineObs.scan.disease_name}</strong>
            {baselineObs.scan.analysis?.certainty
              ? ` · ${baselineObs.scan.analysis.certainty} certainty`
              : baselineObs.scan.confidence_percent !== null
                ? ` · ${baselineObs.scan.confidence_percent}% model confidence`
                : ""}
            {baselineObs.scan.model?.arch ? ` · ${baselineObs.scan.model.arch}` : ""}
          </p>
          <VisualMetricsGrid metrics={baselineObs.scan.visual_metrics} />
          <small>
            Care guidance status at baseline:{" "}
            {baselineObs.scan.care_guidance_summary?.available
              ? `available (${baselineObs.scan.care_guidance_summary.kb_version || "kb"})`
              : `withheld (${baselineObs.scan.care_guidance_summary?.reason || baselineObs.scan.care_guidance_summary?.status || "unavailable"})`}
          </small>
        </section>
      )}

      {sessionCareGuidance && (
        <section className="panel blockspace stack">
          <h2>Latest follow-up care guidance</h2>
          {isDisplayableFollowUpCareGuidance(
            sessionCareGuidance.careGuidance,
            sessionCareGuidance.eligibilityStatus,
            sessionCareGuidance.diagnosisChanged,
          ) ? (
            <>
              <p>{sessionCareGuidance.careGuidance.summary}</p>
              <div className="notice row" role="note" style={{ marginBottom: 0 }}>
                <ShieldAlert size={16} />
                <span>{sessionCareGuidance.careGuidance.disclaimer}</span>
              </div>
              <div className="stack" style={{ gap: 6 }}>
                <div className="row" style={{ gap: 6 }}>
                  <BookOpen size={15} />
                  <strong>Sources</strong>
                </div>
                {sessionCareGuidance.careGuidance.sources.map((src, idx) => (
                  <a
                    key={`${src.url}-${idx}`}
                    href={src.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="link"
                  >
                    {src.institution} — {src.title}
                    <ExternalLink size={14} />
                  </a>
                ))}
              </div>
            </>
          ) : (
            <div className="inset stack" style={{ gap: 4 }}>
              <strong>Care guidance withheld</strong>
              <small>
                {sessionCareGuidance.careGuidance.available === false
                  ? sessionCareGuidance.careGuidance.message
                  : "Care guidance was not available for the latest follow-up observation."}
              </small>
            </div>
          )}
        </section>
      )}

      <section className="panel blockspace stack">
        <Section title={`Observation timeline (${observations.length})`}>
          <button
            type="button"
            className="link"
            disabled={statusBusy}
            onClick={handleToggleStatus}
          >
            {statusBusy ? "Updating…" : isCompleted ? "Resume journey" : "Mark complete"}
          </button>
        </Section>
        {observations.map((obs) => {
          const elig = getObservationEligibilityLabel(obs.eligibility_status);
          const comp = getProgressionDisplay(obs.comparison_vs_baseline.status);
          const diagChanged = Boolean(obs.comparison_vs_baseline.diagnosis_changed);
          return (
            <div className="inset stack" key={obs.id} style={{ gap: 8 }}>
              <div className="row wrap" style={{ gap: 12, alignItems: "flex-start" }}>
                <img
                  src={resolveApiUrl(obs.scan.image_url)}
                  crossOrigin="use-credentials"
                  className="thumb"
                  alt={obs.role === "baseline" ? "Baseline leaf photo" : "Follow-up leaf photo"}
                />
                <div className="stack" style={{ gap: 4, flex: 1 }}>
                  <div className="row wrap" style={{ gap: 6 }}>
                    <span className={"badge " + (obs.role === "baseline" ? "" : "s3")}>
                      {obs.role === "baseline" ? "Baseline (immutable)" : "Follow-up"}
                    </span>
                    <span className={"badge " + elig.badgeClass}>{elig.label}</span>
                    <span className={"badge " + comp.badgeClass}>{comp.label}</span>
                    {diagChanged && <span className="badge s1">Diagnosis changed</span>}
                  </div>
                  <h3>
                    {obs.scan.plant_name || "Unknown"} ·{" "}
                    {obs.scan.disease_name || obs.scan.prediction_status}
                    {obs.scan.analysis?.certainty
                      ? ` (${obs.scan.analysis.certainty} certainty)`
                      : obs.scan.confidence_percent !== null
                        ? ` (${obs.scan.confidence_percent}% confidence)`
                        : ""}
                  </h3>
                  <small>
                    Observed {formatIsoDateTime(obs.observed_at)} · Care guidance:{" "}
                    {obs.scan.care_guidance_summary?.available
                      ? "available"
                      : `withheld (${obs.scan.care_guidance_summary?.reason || obs.scan.care_guidance_summary?.status || "unavailable"})`}
                  </small>
                  {obs.note && <p>{obs.note}</p>}
                  {obs.scan.visual_metrics.available && obs.scan.visual_metrics.status === "ok" ? (
                    <small>
                      Metrics: green{" "}
                      {obs.scan.visual_metrics.green_tissue_ratio !== null
                        ? `${(obs.scan.visual_metrics.green_tissue_ratio * 100).toFixed(1)}%`
                        : "—"}{" "}
                      · discolored{" "}
                      {obs.scan.visual_metrics.discolored_area_pct !== null
                        ? `${obs.scan.visual_metrics.discolored_area_pct.toFixed(2)}%`
                        : "—"}{" "}
                      · lesions {obs.scan.visual_metrics.lesion_region_count ?? "—"}
                    </small>
                  ) : (
                    <small>
                      Visual metrics unavailable ({obs.scan.visual_metrics.reason || obs.scan.visual_metrics.status})
                    </small>
                  )}
                </div>
              </div>
            </div>
          );
        })}
      </section>

      <section className="panel blockspace stack">
        <Section title={`Care notes (${care_notes.length})`}>
          {!isCompleted && (
            <button type="button" className="link" onClick={() => setModal("note")}>
              <Plus size={15} />
              Add note
            </button>
          )}
        </Section>
        {care_notes.length === 0 ? (
          <small>No care notes recorded yet.</small>
        ) : (
          care_notes.map((n) => (
            <div className="between record" key={n.id}>
              <div>
                <p>{n.note}</p>
                <small>{formatIsoDateTime(n.created_at)}</small>
              </div>
              <button
                type="button"
                className="btn secondary"
                disabled={deletingNoteId === n.id}
                onClick={() => handleDeleteNote(n.id)}
                aria-label="Delete care note"
              >
                <Trash2 size={14} />
                {deletingNoteId === n.id ? "Deleting…" : "Delete"}
              </button>
            </div>
          ))
        )}
      </section>

      {modal === "followup" && (
        <Modal title="Add follow-up scan" close={closeModal}>
          <form onSubmit={handleSubmitFollowUp}>
            {followUpPreview && (
              <img className="feature" src={followUpPreview} alt="Follow-up preview" />
            )}
            <Upload
              onPhoto={(url, file) => {
                setFollowUpPreview(url);
                setFollowUpFile(file);
                followUpSubmissionStore.clearError(journeyId);
                setFollowUpError(null);
              }}
              label={followUpFile ? "Replace photo" : "Select leaf photo"}
            />
            <small>
              Non-plant photos are rejected and never saved. Inconclusive or poor-quality photos may
              be stored as unverified and inconclusive without care guidance. Diagnosis changes
              remain inconclusive.
            </small>
            <label className="row" style={{ alignItems: "flex-start", gap: 8, fontWeight: 500 }}>
              <input
                type="checkbox"
                checked={sameLeafConfirmed}
                disabled={followUpBusy}
                onChange={(e) => {
                  setSameLeafConfirmed(e.target.checked);
                  followUpSubmissionStore.clearError(journeyId);
                  setFollowUpError(null);
                }}
              />
              <span>
                This photo shows the same physical leaf/region as the baseline scan
                <small style={{ fontWeight: 400, marginTop: 2 }}>
                  Automated analysis cannot prove physical leaf identity from photos alone.
                  Leaving this unchecked records the comparison as inconclusive.
                </small>
              </span>
            </label>
            <label>
              Observation note (optional)
              <textarea
                value={followUpNote}
                disabled={followUpBusy}
                onChange={(e) => {
                  setFollowUpNote(e.target.value);
                  followUpSubmissionStore.clearError(journeyId);
                  setFollowUpError(null);
                }}
              />
            </label>
            {followUpError && (
              <div className="notice row" role="alert">
                <TriangleAlert size={16} />
                <div className="stack" style={{ gap: 4 }}>
                  <strong>
                    {followUpError.title}
                    {followUpError.status ? ` (HTTP ${followUpError.status})` : ""}
                  </strong>
                  <span>{followUpError.message}</span>
                </div>
              </div>
            )}
            <button
              type="submit"
              className="btn"
              disabled={followUpBusy || !followUpFile}
            >
              <ScanLine size={16} />
              {followUpBusy
                ? "Uploading & analyzing…"
                : followUpError?.retryable
                  ? "Retry upload"
                  : "Upload follow-up scan"}
            </button>
          </form>
        </Modal>
      )}

      {modal === "note" && (
        <Modal title="Log care note" close={closeModal}>
          <form onSubmit={handleAddNote}>
            <label>
              Care note
              <textarea
                required
                value={noteText}
                disabled={noteBusy}
                onChange={(e) => {
                  setNoteText(e.target.value);
                  setNoteError(null);
                }}
              />
            </label>
            {noteError && (
              <div className="notice row" role="alert">
                <TriangleAlert size={16} />
                <span>{noteError}</span>
              </div>
            )}
            <button type="submit" className="btn" disabled={noteBusy || !noteText.trim()}>
              {noteBusy ? "Saving…" : "Save care note"}
            </button>
          </form>
        </Modal>
      )}
    </>
  );
}

function DemoDetail({ j }: { j: Journey }) {
  const { db, update } = useApp(),
    [side, toggle] = useState(false),
    [pos, move] = useState(50),
    [modal, show] = useState(""),
    [image, set] = useState(""),
    [note, text] = useState("");
  const first = j.entries[0],
    last = j.entries.at(-1)!,
    diff = delta(j),
    [score, rate] = useState(last.score);
  function close() {
    show("");
    set("");
    text("");
  }
  function save(next: Journey, follow = false) {
    const latest = next.entries.at(-1)!;
    update(
      {
        journeys: db.journeys.map((x) => (x.id === j.id ? next : x)),
        ...(follow
          ? {
              plants: db.plants.map((p) =>
                p.id === j.pid ? { ...p, score: latest.score, scanned: today() } : p,
              ),
              read: false,
            }
          : {}),
      },
      "Journey updated",
    );
    close();
  }
  return (
    <>
      <Head
        title={j.name}
        sub={`${j.condition} · ${demoState(j)}`}
        parent={["Recovery Center", "recovery"]}
      >
        {!j.done && (
          <>
            <button className="btn secondary" onClick={() => show("Log care")}>
              Log care
            </button>
            <button className="btn" onClick={() => show("Add follow-up scan")}>
              <ScanLine />
              Add follow-up scan
            </button>
          </>
        )}
      </Head>
      <Demo />
      <div className="split">
        <section className="panel">
          <Section title="Visual comparison">
            <button className="link" onClick={() => toggle(!side)}>
              <ArrowLeftRight />
              {side ? "Slider" : "Side by side"}
            </button>
          </Section>
          <div className={"compare " + (side ? "side" : "")}>
            <img src={first.image} alt="Initial scan" />
            <img
              src={last.image}
              alt="Latest scan"
              style={side ? {} : { clipPath: `inset(0 0 0 ${pos}%)` }}
            />
            {!side && (
              <>
                <span style={{ left: pos + "%" }}>
                  <ArrowLeftRight />
                </span>
                <input
                  type="range"
                  aria-label="Compare images"
                  value={pos}
                  onChange={(e) => move(+e.target.value)}
                />
              </>
            )}
          </div>
          <div className="between mt-3">
            <small>Initial · {date(first.date)}</small>
            <small>Latest · {date(last.date)}</small>
          </div>
        </section>
        <section className="panel stack">
          <h2>Visual condition</h2>
          <div className="row">
            <h1>{last.score}/100</h1>
            <strong>
              {diff > 0 ? "+" : ""}
              {diff} points
            </strong>
          </div>
          <ResponsiveContainer width="100%" height={228}>
            <AreaChart data={j.entries.map((e) => ({ ...e, label: date(e.date) }))}>
              <defs>
                <linearGradient id="area" x2="0" y2="1">
                  <stop stopColor="#21865a" stopOpacity=".45" />
                  <stop offset="1" stopColor="#21865a" stopOpacity="0" />
                </linearGradient>
              </defs>
              <CartesianGrid vertical={false} strokeDasharray="4 5" />
              <XAxis dataKey="label" fontSize={12} />
              <YAxis width={30} fontSize={12} domain={[0, 100]} />
              <Tooltip contentStyle={{ color: "#123d2b" }} />
              <Area
                type="monotone"
                stroke="#21865a"
                strokeWidth={3}
                fill="url(#area)"
                dataKey="score"
                dot={{ r: 5 }}
              />
            </AreaChart>
          </ResponsiveContainer>
        </section>
      </div>
      <section className="inset blockspace">
        <h2>Recovery insights</h2>
        <p>
          {diff > 0
            ? "The latest visual score suggests less visible damage than at the first scan."
            : diff < 0
              ? "The latest score is lower. Inspect new growth and review your care plan."
              : "Add another scan to track changes."}{" "}
          These illustrative scores and visible changes do not independently prove biological
          recovery.
        </p>
      </section>
      <section className="panel">
        <Section title="Journey timeline">
          <button className="link" onClick={() => save({ ...j, done: !j.done })}>
            {j.done ? "Resume journey" : "Mark complete"}
          </button>
        </Section>
        {j.entries.map((e, i) => (
          <div className="row record" key={i}>
            <img src={e.image} className="thumb" />
            <div>
              <h3>
                Day {1 + Math.round((Date.parse(e.date) - Date.parse(first.date)) / 86400000)} ·{" "}
                {date(e.date)}
              </h3>
              <p>{e.note}</p>
            </div>
            <strong className="ml-auto">{e.score}/100</strong>
          </div>
        ))}
      </section>
      {modal && (
        <Modal title={modal} close={close}>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              save(
                {
                  ...j,
                  entries: [
                    ...j.entries,
                    {
                      date: today(),
                      score: image ? score : last.score,
                      image: image || last.image,
                      note: note || "Follow-up scan",
                    },
                  ],
                },
                !!image,
              );
            }}
          >
            {modal !== "Log care" && (
              <>
                {image && <img className="feature" src={image} />}
                <Upload onPhoto={set} />
                <label>
                  Illustrative condition score · {score}/100
                  <input type="range" value={score} onChange={(e) => rate(+e.target.value)} />
                </label>
                <small>Choose a demo score. Photos are not analyzed.</small>
              </>
            )}
            <label>
              Care notes
              <textarea
                required={modal === "Log care"}
                value={note}
                onChange={(e) => text(e.target.value)}
              />
            </label>
            <button className="btn" disabled={modal !== "Log care" && !image}>
              Add entry
            </button>
          </form>
        </Modal>
      )}
    </>
  );
}
