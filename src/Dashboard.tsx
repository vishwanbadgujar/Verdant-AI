import {
  Sun,
  ScanLine,
  Sprout,
  HeartPulse,
  CheckCircle2,
  TriangleAlert,
  RefreshCw,
  ArrowRight,
  Leaf,
} from "lucide-react";
import { useState, useEffect } from "react";
import { PieChart, Pie, Cell } from "recharts";
import { animate } from "framer-motion";
import { useApp } from "./store";
import {
  ApiError,
  listJourneys,
  listPlants,
  listScans,
  resolveApiUrl,
  type BackendJourney,
  type BackendPlant,
  type BackendScan,
} from "./api";
import { Empty, Head, SafeImage, Section } from "./UI";
import { formatApiPlantRouteId, getScanVerificationBadge } from "./Plants";
import { Tasks } from "./Calendar";

function Count({ n }: { n: number | null }) {
  const [v, set] = useState<number>(n ?? 0);
  useEffect(() => {
    if (n === null) return;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      set(n);
      return;
    }
    const a = animate(0, n, { duration: 0.45, onUpdate: (i) => set(Math.round(i)) });
    return () => a.stop();
  }, [n]);
  return <b>{n === null ? "—" : v}</b>;
}

const lines = [
  "M0 31 Q7 32 14 24 T28 22 T42 16 T56 14 T70 10 T86 3",
  "M0 32 Q6 29 12 24 T24 26 T42 20 T55 18 T68 11 T86 4",
  "M0 28 Q7 28 15 18 T30 19 T44 18 T60 15 T74 11 T86 8",
  "M0 30 Q6 32 14 25 T30 23 T45 18 T60 14 T74 9 T86 2",
];

export function Metrics({ items }: { items: [string, number | null, string][] }) {
  return (
    <div className="metrics">
      {items.map(([label, n, path], i) => {
        const Icon = [Sprout, HeartPulse, CheckCircle2, ScanLine][i] ?? ScanLine;
        return (
          <a key={label} href={"#" + path} className={"panel metric m" + i}>
            <span className="icon">
              <Icon />
            </span>
            <div>
              <span>{label}</span>
              <Count n={n} />
            </div>
            <svg className="spark" viewBox="0 0 87 40" aria-hidden="true">
              <defs>
                <linearGradient id={"fade" + i} x2="0" y2="1">
                  <stop stopColor="currentColor" stopOpacity=".24" />
                  <stop offset="1" stopColor="currentColor" stopOpacity="0" />
                </linearGradient>
              </defs>
              <path d={lines[i] + " V40 H0 Z"} fill={`url(#fade${i})`} />
              <path d={lines[i]} stroke="currentColor" fill="none" strokeWidth="2.2" />
            </svg>
          </a>
        );
      })}
    </div>
  );
}

function formatIsoDate(iso: string | null): string {
  if (!iso) return "Not scanned yet";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 10);
  return d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

function getProgressionMeta(status: string): { label: string; color: string; badgeClass: string } {
  switch (status) {
    case "visual_improvement_observed":
      return { label: "Visual improvement", color: "#21865A", badgeClass: "" };
    case "visual_deterioration_observed":
      return { label: "Visual deterioration", color: "#EB7768", badgeClass: "s1" };
    case "inconclusive":
      return { label: "Inconclusive", color: "#F3B64F", badgeClass: "s2" };
    case "not_eligible":
      return { label: "Not eligible", color: "#9aa59e", badgeClass: "s3" };
    case "baseline_only":
    default:
      return { label: "Baseline recorded", color: "#6b9080", badgeClass: "s3" };
  }
}

function errorMessage(err: unknown, fallback: string): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error && err.message) return err.message;
  return fallback;
}

export default function Dashboard() {
  const { authUser } = useApp();

  const [plants, setPlants] = useState<BackendPlant[]>([]);
  const [plantsLoading, setPlantsLoading] = useState(true);
  const [plantsError, setPlantsError] = useState<string | null>(null);

  const [journeys, setJourneys] = useState<BackendJourney[]>([]);
  const [journeysLoading, setJourneysLoading] = useState(true);
  const [journeysError, setJourneysError] = useState<string | null>(null);

  const [recentScans, setRecentScans] = useState<BackendScan[]>([]);
  const [totalScans, setTotalScans] = useState<number>(0);
  const [scansLoading, setScansLoading] = useState(true);
  const [scansError, setScansError] = useState<string | null>(null);

  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    const ctrl = new AbortController();

    setPlantsLoading(true);
    setPlantsError(null);
    listPlants({ limit: 50 }, undefined, ctrl.signal)
      .then((res) => {
        if (ctrl.signal.aborted) return;
        setPlants(res.plants);
        setPlantsLoading(false);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setPlants([]);
        setPlantsError(errorMessage(err, "Could not load your saved plants."));
        setPlantsLoading(false);
      });

    setScansLoading(true);
    setScansError(null);
    listScans({ limit: 10 }, undefined, ctrl.signal)
      .then((res) => {
        if (ctrl.signal.aborted) return;
        setRecentScans(res.scans);
        setTotalScans(res.total);
        setScansLoading(false);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setRecentScans([]);
        setTotalScans(0);
        setScansError(errorMessage(err, "Could not load your saved scans."));
        setScansLoading(false);
      });

    setJourneysLoading(true);
    setJourneysError(null);
    listJourneys({}, undefined, ctrl.signal)
      .then((res) => {
        if (ctrl.signal.aborted) return;
        setJourneys(res.journeys);
        setJourneysLoading(false);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setJourneys([]);
        setJourneysError(errorMessage(err, "Could not load your recovery journeys."));
        setJourneysLoading(false);
      });

    return () => ctrl.abort();
  }, [reloadKey, authUser?.id]);

  const savedPlantsCount = !plantsLoading && !plantsError ? plants.length : null;
  const activeJourneysCount =
    !journeysLoading && !journeysError
      ? journeys.filter((j) => j.status === "active").length
      : null;
  const completedJourneysCount =
    !journeysLoading && !journeysError
      ? journeys.filter((j) => j.status === "completed").length
      : null;
  const persistedScansCount = !scansLoading && !scansError ? totalScans : null;

  const progressionBuckets = [
    "visual_improvement_observed",
    "baseline_only",
    "inconclusive",
    "visual_deterioration_observed",
    "not_eligible",
  ].map((key) => {
    const meta = getProgressionMeta(key);
    return {
      key,
      name: meta.label,
      color: meta.color,
      value: journeys.filter((j) => j.latest_status === key).length,
    };
  });
  const nonZeroBuckets = progressionBuckets.filter((b) => b.value > 0);
  const totalJourneys = journeys.length;

  const hasBackendError = Boolean(plantsError || journeysError || scansError);
  const isFirstUseEmpty =
    !plantsLoading &&
    !journeysLoading &&
    !scansLoading &&
    !hasBackendError &&
    plants.length === 0 &&
    journeys.length === 0 &&
    totalScans === 0;

  const firstName = authUser?.name?.trim().split(/\s+/)[0] || "";

  return (
    <>
      <Head
        title={
          <>
            {firstName ? `Welcome, ${firstName}.` : "Welcome to Verdant AI."}{" "}
            <Sun className="sun" />
          </>
        }
        sub="Your personal plant profiles, saved scans, and recovery journeys."
      >
        <div className="row wrap" style={{ gap: 8 }}>
          {hasBackendError && (
            <button
              type="button"
              className="btn secondary"
              onClick={() => setReloadKey((k) => k + 1)}
            >
              <RefreshCw size={15} />
              Retry
            </button>
          )}
          <a className="btn" href="#scanner">
            <ScanLine />
            Scan a leaf
          </a>
        </div>
      </Head>

      <Metrics
        items={[
          ["Saved Plants", savedPlantsCount, "plants"],
          ["Active Journeys", activeJourneysCount, "recovery"],
          ["Completed Journeys", completedJourneysCount, "recovery"],
          ["Saved Scans", persistedScansCount, "history"],
        ]}
      />

      {isFirstUseEmpty && (
        <div
          className="panel row wrap"
          style={{ justifyContent: "space-between", gap: 12, marginBottom: 20 }}
        >
          <div className="stack" style={{ gap: 4 }}>
            <strong>Your workspace is ready</strong>
            <small>
              Add your first plant profile or scan a leaf to begin tracking symptoms and visual
              recovery over time.
            </small>
          </div>
          <div className="row wrap" style={{ gap: 8 }}>
            <a className="btn secondary" href="#plants">
              <Sprout size={15} />
              Add your first plant
            </a>
            <a className="btn" href="#scanner">
              <ScanLine size={15} />
              Scan a leaf
            </a>
          </div>
        </div>
      )}

      <div className="dash">
        <div className="stack">
          <section>
            <Section title="Saved Plants" to="plants" />
            {plantsError ? (
              <div className="panel stack" role="alert">
                <div className="row" style={{ gap: 8 }}>
                  <TriangleAlert size={18} />
                  <strong>Could not load saved plants</strong>
                </div>
                <small>{plantsError}</small>
                <button
                  type="button"
                  className="btn secondary self-start"
                  onClick={() => setReloadKey((k) => k + 1)}
                >
                  <RefreshCw size={14} />
                  Retry
                </button>
              </div>
            ) : plantsLoading ? (
              <div className="panel" role="status">
                <small>Loading your plants…</small>
              </div>
            ) : plants.length === 0 ? (
              <Empty>
                No plants yet.{" "}
                <a className="link" href="#plants">
                  Add your first plant
                </a>
              </Empty>
            ) : (
              <div className="cards">
                {plants.slice(0, 3).map((p) => (
                  <a
                    key={p.id}
                    href={"#plant/" + formatApiPlantRouteId(p.id)}
                    className="panel plant"
                  >
                    <div className="shot">
                      {p.cover_image_url ? (
                        <SafeImage
                          src={resolveApiUrl(p.cover_image_url)}
                          crossOrigin="use-credentials"
                          loading="lazy"
                          alt={p.name}
                          fallbackLabel="Image unavailable"
                          style={{ width: "100%", height: "100%" }}
                        />
                      ) : (
                        <div className="row" style={{ height: "100%", justifyContent: "center" }}>
                          <Leaf size={28} />
                        </div>
                      )}
                      <span className="badge">Saved</span>
                    </div>
                    <div className="info">
                      <h3>{p.name}</h3>
                      <p className="italic">{p.species || "Species not specified"}</p>
                      <small>
                        {p.last_scanned_at
                          ? `Last scanned ${formatIsoDate(p.last_scanned_at)}`
                          : "No saved scans yet"}
                      </small>
                    </div>
                  </a>
                ))}
              </div>
            )}
          </section>

          <section className="panel">
            <Section title="Recent Saved Scans" to="history" />
            {scansError ? (
              <div className="stack" role="alert" style={{ gap: 8 }}>
                <div className="row" style={{ gap: 8 }}>
                  <TriangleAlert size={16} />
                  <small>{scansError}</small>
                </div>
                <button
                  type="button"
                  className="btn secondary self-start"
                  onClick={() => setReloadKey((k) => k + 1)}
                >
                  <RefreshCw size={14} />
                  Retry
                </button>
              </div>
            ) : scansLoading ? (
              <small role="status">Loading your saved scans…</small>
            ) : recentScans.length === 0 ? (
              <Empty>
                No saved scans yet.{" "}
                <a className="link" href="#scanner">
                  Scan a leaf
                </a>{" "}
                and start a recovery journey to save scan history.
              </Empty>
            ) : (
              <div className="stack" style={{ gap: 10 }}>
                {recentScans.slice(0, 4).map((scan) => {
                  const badge = getScanVerificationBadge(scan);
                  const plantLabel = scan.linked_plant_name || scan.plant_name || "Unlinked scan";
                  const diagnosisLabel = scan.diagnosis_available
                    ? `${scan.plant_name ?? "Plant"} · ${scan.disease_name ?? "Assessed"}`
                    : "Inconclusive / unverified screening";
                  const targetHref = scan.plant_id
                    ? "#plant/" + formatApiPlantRouteId(scan.plant_id)
                    : "#history";
                  return (
                    <a
                      key={scan.id}
                      href={targetHref}
                      className="between record"
                      style={{ gap: 12 }}
                    >
                      <div className="row" style={{ gap: 10, minWidth: 0 }}>
                        <SafeImage
                          className="thumb"
                          src={resolveApiUrl(scan.image_url)}
                          crossOrigin="use-credentials"
                          loading="lazy"
                          alt={diagnosisLabel}
                          fallbackLabel="Image unavailable"
                        />
                        <div className="stack" style={{ gap: 2, minWidth: 0 }}>
                          <strong>{plantLabel}</strong>
                          <small>{diagnosisLabel}</small>
                          <small>
                            {formatIsoDate(scan.captured_at || scan.created_at)}
                            {scan.analysis?.certainty
                              ? ` · ${scan.analysis.certainty} certainty`
                              : scan.diagnosis_available &&
                                  typeof scan.confidence_percent === "number"
                                ? ` · ${scan.confidence_percent.toFixed(1)}% confidence`
                                : ""}
                          </small>
                        </div>
                      </div>
                      <span className={"badge " + badge.badgeClass}>{badge.label}</span>
                    </a>
                  );
                })}
              </div>
            )}
          </section>
        </div>

        <div className="stack">
          <section className="panel health">
            <Section title="Recovery Overview" to="recovery" />
            {journeysError ? (
              <div className="stack" role="alert" style={{ gap: 8 }}>
                <div className="row" style={{ gap: 8 }}>
                  <TriangleAlert size={16} />
                  <small>{journeysError}</small>
                </div>
                <button
                  type="button"
                  className="btn secondary self-start"
                  onClick={() => setReloadKey((k) => k + 1)}
                >
                  <RefreshCw size={14} />
                  Retry
                </button>
              </div>
            ) : journeysLoading ? (
              <small role="status">Loading recovery journeys…</small>
            ) : totalJourneys === 0 ? (
              <Empty>
                No recovery journeys yet.{" "}
                <a className="link" href="#scanner">
                  Scan a leaf
                </a>
              </Empty>
            ) : (
              <>
                <div className="chart" style={{ width: 184, height: 184 }}>
                  <PieChart width={184} height={184}>
                    <Pie
                      data={nonZeroBuckets}
                      dataKey="value"
                      cx={92}
                      cy={92}
                      startAngle={90}
                      endAngle={-270}
                      outerRadius={87}
                      innerRadius={67}
                      paddingAngle={2}
                      cornerRadius={4}
                      stroke="none"
                      isAnimationActive={false}
                    >
                      {nonZeroBuckets.map((d) => (
                        <Cell key={d.key} fill={d.color} />
                      ))}
                    </Pie>
                  </PieChart>
                  <div>
                    <b>{totalJourneys}</b>
                    <small>Journeys</small>
                  </div>
                </div>
                {nonZeroBuckets.map((d) => (
                  <a key={d.key} className="row legend" href="#recovery">
                    <i style={{ background: d.color }} />
                    {d.name}
                    <strong>{d.value}</strong>
                    <small>{Math.round((100 * d.value) / totalJourneys)}%</small>
                  </a>
                ))}
                <div className="stack" style={{ gap: 8, marginTop: 14 }}>
                  {journeys.slice(0, 4).map((j) => {
                    const meta = getProgressionMeta(j.latest_status);
                    return (
                      <a
                        key={j.id}
                        href={"#journey/api:" + j.id}
                        className="between record"
                        style={{ gap: 8 }}
                      >
                        <div className="stack" style={{ gap: 2 }}>
                          <strong>
                            {j.baseline_crop} · {j.baseline_disease}
                          </strong>
                          <small>
                            {j.status === "completed" ? "Completed" : "Active"} ·{" "}
                            {meta.label} · Updated {formatIsoDate(j.updated_at)}
                          </small>
                        </div>
                        <ArrowRight size={15} />
                      </a>
                    );
                  })}
                </div>
              </>
            )}
          </section>

          <section className="panel">
            <Section title="Care Reminders" to="calendar" />
            <small style={{ color: "var(--muted)", display: "block", marginBottom: 8 }}>
              Optional reminders saved for your account in this browser.
            </small>
            <Tasks limit={4} plants={plants} />
          </section>
        </div>
      </div>
    </>
  );
}
