import { useCallback, useEffect, useRef, useState } from "react";
import { RefreshCw, TriangleAlert, CircleCheck, CircleX, LoaderCircle } from "lucide-react";
import { getHealth, type HealthResponse } from "../api";

export type OverallHealthStatus = "loading" | "healthy" | "degraded" | "unavailable";

export type HealthComponentItem = {
  id: "gemini" | "scanner" | "kb" | "db";
  label: string;
  field: "gemini_configured" | "scanner_ready" | "kb_loaded" | "db_ready";
  available: boolean | null;
  detail: string | null;
  error: string | null;
};

export type EvaluatedHealth = {
  status: OverallHealthStatus;
  shortLabel: string;
  summary: string;
  components: HealthComponentItem[];
  unavailableNames: string[];
};

export const HEALTH_REFRESH_INTERVAL_MS = 30_000;
export const HEALTH_REQUEST_TIMEOUT_MS = 5_000;

export function evaluateHealth(
  data: HealthResponse | null,
  error: string | null,
  initialLoading: boolean,
): EvaluatedHealth {
  if (initialLoading && data === null && error === null) {
    return {
      status: "loading",
      shortLabel: "Checking",
      summary: "Checking FastAPI backend and Gemini Vision scanner status…",
      components: [
        { id: "gemini", label: "Gemini Vision AI", field: "gemini_configured", available: null, detail: null, error: null },
        { id: "scanner", label: "Scanner readiness", field: "scanner_ready", available: null, detail: null, error: null },
        { id: "kb", label: "Plant care knowledge base", field: "kb_loaded", available: null, detail: null, error: null },
        { id: "db", label: "SQLite recovery database", field: "db_ready", available: null, detail: null, error: null },
      ],
      unavailableNames: [],
    };
  }

  if (error !== null || data === null) {
    return {
      status: "unavailable",
      shortLabel: "Offline",
      summary: error || "Backend could not be reached. AI scanning and recovery persistence are unavailable.",
      components: [
        { id: "gemini", label: "Gemini Vision AI", field: "gemini_configured", available: null, detail: null, error: "Backend unreachable" },
        { id: "scanner", label: "Scanner readiness", field: "scanner_ready", available: null, detail: null, error: "Backend unreachable" },
        { id: "kb", label: "Plant care knowledge base", field: "kb_loaded", available: null, detail: null, error: "Backend unreachable" },
        { id: "db", label: "SQLite recovery database", field: "db_ready", available: null, detail: null, error: "Backend unreachable" },
      ],
      unavailableNames: [],
    };
  }

  const geminiDetails = data.gemini_model ? `Model: ${data.gemini_model}` : null;
  const kbDetails = data.kb_version ? `Version ${data.kb_version}` : null;

  const components: HealthComponentItem[] = [
    {
      id: "gemini",
      label: "Gemini Vision AI",
      field: "gemini_configured",
      available: data.gemini_configured === true,
      detail: geminiDetails,
      error:
        data.gemini_configured === true
          ? null
          : data.gemini_error || "GEMINI_API_KEY is not configured in the backend environment.",
    },
    {
      id: "scanner",
      label: "Scanner readiness",
      field: "scanner_ready",
      available: data.scanner_ready === true,
      detail:
        data.scanner_ready === true
          ? "Gemini Vision + Care KB ready"
          : "Requires Gemini API key and Care KB",
      error:
        data.scanner_ready === true
          ? null
          : data.gemini_configured !== true
            ? "Gemini Vision API key not configured."
            : "Care knowledge base unavailable.",
    },
    {
      id: "kb",
      label: "Plant care knowledge base",
      field: "kb_loaded",
      available: data.kb_loaded === true,
      detail: kbDetails,
      error: data.kb_loaded === true ? null : data.kb_error || "Knowledge base not loaded.",
    },
    {
      id: "db",
      label: "SQLite recovery database",
      field: "db_ready",
      available: data.db_ready === true,
      detail: data.db_ready === true ? "Local SQLite initialized" : null,
      error: data.db_ready === true ? null : data.db_error || "Recovery database not ready.",
    },
  ];

  const unavailableNames = components.filter((c) => c.available !== true).map((c) => c.label);

  if (unavailableNames.length === 0) {
    return {
      status: "healthy",
      shortLabel: "AI Ready",
      summary: "Gemini Vision scanner, care knowledge base, and recovery database are operational.",
      components,
      unavailableNames,
    };
  }

  return {
    status: "degraded",
    shortLabel: data.gemini_configured === false ? "Key Missing" : "Degraded",
    summary: `Backend responded, but ${unavailableNames.length} component${unavailableNames.length === 1 ? " is" : "s are"} unavailable: ${unavailableNames.join(", ")}.`,
    components,
    unavailableNames,
  };
}

export type BackendHealthState = {
  evaluated: EvaluatedHealth;
  refreshing: boolean;
  lastChecked: Date | null;
  refresh: () => void;
};

export function useBackendHealth(
  intervalMs: number = HEALTH_REFRESH_INTERVAL_MS,
  timeoutMs: number = HEALTH_REQUEST_TIMEOUT_MS,
): BackendHealthState {
  const [data, setData] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [initialLoading, setInitialLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [lastChecked, setLastChecked] = useState<Date | null>(null);

  const mountedRef = useRef(true);
  const inFlightRef = useRef(false);
  const abortRef = useRef<AbortController | null>(null);
  const timeoutRef = useRef<number | null>(null);

  const checkHealth = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    const controller = new AbortController();
    abortRef.current = controller;
    let timedOut = false;

    timeoutRef.current = window.setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, timeoutMs);

    if (mountedRef.current) setRefreshing(true);

    try {
      const response = await getHealth(undefined, controller.signal);
      if (!mountedRef.current) return;
      setData(response);
      setError(null);
      setLastChecked(new Date());
    } catch (err) {
      if (!mountedRef.current) return;
      if (controller.signal.aborted && !timedOut) return;
      setData(null);
      setError(
        timedOut
          ? `Health check timed out after ${Math.round(timeoutMs / 1000)}s.`
          : err instanceof Error
            ? err.message
            : "Backend health check failed.",
      );
      setLastChecked(new Date());
    } finally {
      if (timeoutRef.current !== null) {
        window.clearTimeout(timeoutRef.current);
        timeoutRef.current = null;
      }
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      inFlightRef.current = false;
      if (mountedRef.current) {
        setInitialLoading(false);
        setRefreshing(false);
      }
    }
  }, [timeoutMs]);

  useEffect(() => {
    mountedRef.current = true;
    void checkHealth();
    const timer = window.setInterval(() => {
      void checkHealth();
    }, intervalMs);

    return () => {
      mountedRef.current = false;
      window.clearInterval(timer);
      if (timeoutRef.current !== null) {
        window.clearTimeout(timeoutRef.current);
        timeoutRef.current = null;
      }
      abortRef.current?.abort();
      abortRef.current = null;
      inFlightRef.current = false;
    };
  }, [checkHealth, intervalMs]);

  return {
    evaluated: evaluateHealth(data, error, initialLoading),
    refreshing,
    lastChecked,
    refresh: () => {
      void checkHealth();
    },
  };
}

export function SystemHealthButton({
  health,
  onClick,
}: {
  health: BackendHealthState;
  onClick: () => void;
}) {
  const { status, shortLabel } = health.evaluated;
  const labelText =
    status === "healthy"
      ? "Healthy"
      : status === "degraded"
        ? "Degraded"
        : status === "unavailable"
          ? "Backend unavailable"
          : "Checking status";

  return (
    <button
      type="button"
      className={`health-pill ${status}`}
      onClick={onClick}
      aria-haspopup="dialog"
      aria-label={`System status: ${labelText}. Click for details.`}
      title={`System status: ${labelText}`}
    >
      <i className="health-dot" aria-hidden="true" />
      <b className="health-label">{shortLabel}</b>
    </button>
  );
}

export function SystemHealthPanel({ health }: { health: BackendHealthState }) {
  const { evaluated, refreshing, lastChecked, refresh } = health;
  const StatusIcon =
    evaluated.status === "healthy"
      ? CircleCheck
      : evaluated.status === "degraded"
        ? TriangleAlert
        : evaluated.status === "unavailable"
          ? CircleX
          : LoaderCircle;

  return (
    <div className="stack health-panel">
      <div className={`health-summary ${evaluated.status}`} role="status" aria-live="polite">
        <StatusIcon size={18} aria-hidden="true" />
        <div>
          <strong>
            {evaluated.status === "healthy"
              ? "All systems operational"
              : evaluated.status === "degraded"
                ? "System degraded"
                : evaluated.status === "unavailable"
                  ? "Backend unavailable"
                  : "Checking backend status"}
          </strong>
          <p>{evaluated.summary}</p>
        </div>
      </div>

      <div className="health-list">
        {evaluated.components.map((item) => {
          const itemState =
            item.available === true
              ? "ok"
              : item.available === false
                ? "down"
                : "unknown";
          const itemText =
            item.available === true
              ? "Operational"
              : item.available === false
                ? "Unavailable"
                : "Unknown";
          return (
            <div key={item.id} className="health-item">
              <div className="between" style={{ gap: 10 }}>
                <strong>{item.label}</strong>
                <em className={`health-state ${itemState}`}>{itemText}</em>
              </div>
              {item.detail && <small className="health-meta">{item.detail}</small>}
              {item.error && <small className="health-error">{item.error}</small>}
            </div>
          );
        })}
      </div>

      <div className="between wrap health-footer">
        <small>
          {lastChecked
            ? `Last checked ${lastChecked.toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" })}`
            : "Waiting for initial check"}{" "}
          · Auto-refreshes every 30s
        </small>
        <button type="button" className="btn secondary" onClick={refresh} disabled={refreshing}>
          <RefreshCw size={14} className={refreshing ? "animate-spin" : ""} aria-hidden="true" />
          {refreshing ? "Checking…" : "Refresh"}
        </button>
      </div>
    </div>
  );
}
