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
  getPlantDetail,
  listJourneys,
  listPlants,
  resolveApiUrl,
  type BackendJourney,
  type BackendPlant,
  type BackendScan,
} from "./api";
import { Empty, Head, Section } from "./UI";
import { formatApiPlantRouteId, getScanVerificationBadge } from "./Plants";
import { Tasks } from "./Calendar";

const MAX_PLANT_DETAIL_FETCHES = 10;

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

type PersistedScanItem = {
  scan: BackendScan;
  plantId: string;
  plantName: string;
};

export default function Dashboard() {
  const {
    db: { profile, plants: localPlants, scans: localScans },
  } = useApp();

  const [plants, setPlants] = useState<BackendPlant[]>([]);
  const [plantsLoading, setPlantsLoading] = useState(true);
  const [plantsError, setPlantsError] = useState<string | null>(null);

  const [journeys, setJourneys] = useState<BackendJourney[]>([]);
  const [journeysLoading, setJourneysLoading] = useState(true);
  const [journeysError, setJourneysError] = useState<string | null>(null);

  const [recentScans, setRecentScans] = useState<PersistedScanItem[]>([]);
  const [scansLoading, setScansLoading] = useState(true);
  const [scansError, setScansError] = useState<string | null>(null);
  const [scansTruncated, setScansTruncated] = useState(false);

  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    const ctrl = new AbortController();

    setPlantsLoading(true);
    setPlantsError(null);
    setScansLoading(true);
    setScansError(null);
    setScansTruncated(false);

    listPlants({ limit: 50 }, undefined, ctrl.signal)
      .then(async (res) => {
        if (ctrl.signal.aborted) return;
        setPlants(res.plants);
        setPlantsLoading(false);

        const scannedPlants = res.plants.filter((p) => Boolean(p.last_scanned_at));
        const subset = scannedPlants.slice(0, MAX_PLANT_DETAIL_FETCHES);
        setScansTruncated(scannedPlants.length > MAX_PLANT_DETAIL_FETCHES);

        if (subset.length === 0) {
          setRecentScans([]);
          setScansLoading(false);
          return;
        }

        const results = await Promise.allSettled(
          subset.map((p) => getPlantDetail(p.id, undefined, ctrl.signal)),
        );
        if (ctrl.signal.aborted) return;

        const seen = new Set<string>();
        const collected: PersistedScanItem[] = [];
        let failures = 0;

        for (const r of results) {
          if (r.status === "fulfilled") {
            const pName = r.value.plant.name;
            const pId = r.value.plant.id;
            for (const scan of r.value.scans) {
              if (seen.has(scan.id)) continue;
              seen.add(scan.id);
              collected.push({ scan, plantId: pId, plantName: pName });
            }
          } else {
            failures++;
          }
        }

        collected.sort((a, b) => {
          const ta = Date.parse(a.scan.captured_at || a.scan.created_at) || 0;
          const tb = Date.parse(b.scan.captured_at || b.scan.created_at) || 0;
          return tb - ta;
        });

        setRecentScans(collected);
        if (failures > 0 && collected.length === 0) {
          setScansError("Could not load scan history for saved plants.");
        } else if (failures > 0) {
          setScansError(`Some plant scan histories could not be loaded (${failures} failed).`);
        }
        setScansLoading(false);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        const msg = errorMessage(err, "Could not load saved backend plants.");
        setPlants([]);
        setPlantsError(msg);
        setPlantsLoading(false);
        setRecentScans([]);
        setScansError(msg);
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
        setJourneysError(errorMessage(err, "Could not load saved recovery journeys."));
        setJourneysLoading(false);
      });

    return () => ctrl.abort();
  }, [reloadKey]);

  const savedPlantsCount = !plantsLoading && !plantsError ? plants.length : null;
  const activeJourneysCount =
    !journeysLoading && !journeysError
      ? journeys.filter((j) => j.status === "active").length
      : null;
  const completedJourneysCount =
    !journeysLoading && !journeysError
      ? journeys.filter((j) => j.status === "completed").length
      : null;
  const persistedScansCount =
    !scansLoading && !plantsError && (!scansError || recentScans.length > 0)
      ? recentScans.length
      : null;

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

  const hasBackendError = Boolean(plantsError || journeysError);
  const isFirstUseEmpty =
    !plantsLoading &&
    !journeysLoading &&
    !plantsError &&
    !journeysError &&
    plants.length === 0 &&
    journeys.length === 0;

  return (
    <>
      <Head
        title={
          <>
            Good morning, {profile.name.split(" ")[0]}. <Sun className="sun" />
          </>
        }
        sub="Live overview of your saved plants, backend scans, and recovery journeys."
      >
        <div className="row wrap" style={{ gap: 8 }}>
          {hasBackendError && (
            <button
              type="button"
              className="btn secondary"
              onClick={() => setReloadKey((k) => k + 1)}
            >
              <RefreshCw size={15} />
              Retry backend
            </button>
          )}
          <a className="btn" href="#scanner">
            <ScanLine />
            Scan Plant
          </a>
        </div>
      </Head>

      <Metrics
        items={[
          ["Saved Plants", savedPlantsCount, "plants"],
          ["Active Journeys", activeJourneysCount, "recovery"],
          ["Completed Journeys", completedJourneysCount, "recovery"],
          ["Linked Scans", persistedScansCount, "plants"],
        ]}
      />

      {isFirstUseEmpty && (
        <div className="panel row wrap" style={{ justifyContent: "space-between", gap: 12, marginBottom: 20 }}>
          <div className="stack" style={{ gap: 4 }}>
            <strong>Welcome to VERDANT AI</strong>
            <small>
              No saved plants or recovery journeys exist in the backend database yet. Create a
              plant profile or scan a Tomato, Potato, or Bell Pepper leaf to begin.
            </small>
          </div>
          <div className="row wrap" style={{ gap: 8 }}>
            <a className="btn secondary" href="#plants">
              <Sprout size={15} />
              Add saved plant
            </a>
            <a className="btn" href="#scanner">
              <ScanLine size={15} />
              Open AI Scanner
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
                <small>Loading saved backend plants…</small>
              </div>
            ) : plants.length === 0 ? (
              <Empty>
                No saved backend plants yet.{" "}
                <a className="link" href="#plants">
                  Create your first plant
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
                        <img src={resolveApiUrl(p.cover_image_url)} crossOrigin="use-credentials" alt={p.name} />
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
                          : "No linked scans yet"}
                      </small>
                    </div>
                  </a>
                ))}
              </div>
            )}
          </section>

          <section className="panel">
            <Section title="Recent Persisted Scans" to="plants" />
            {scansError && recentScans.length === 0 ? (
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
              <small role="status">Loading persisted plant scans…</small>
            ) : recentScans.length === 0 ? (
              <Empty>
                No persisted plant-linked scans yet. Run an eligible scan in{" "}
                <a className="link" href="#scanner">
                  AI Scanner
                </a>{" "}
                and start a recovery journey to save scan history.
              </Empty>
            ) : (
              <div className="stack" style={{ gap: 10 }}>
                {scansError && (
                  <small role="status" style={{ color: "var(--muted)" }}>
                    {scansError}
                  </small>
                )}
                {recentScans.slice(0, 4).map(({ scan, plantId, plantName }) => {
                  const badge = getScanVerificationBadge(scan);
                  const diagnosisLabel = scan.diagnosis_available
                    ? `${scan.plant_name ?? "Plant"} · ${scan.disease_name ?? "Classified"}`
                    : "Uncertain / unverified screening";
                  return (
                    <a
                      key={scan.id}
                      href={"#plant/" + formatApiPlantRouteId(plantId)}
                      className="between record"
                      style={{ gap: 12 }}
                    >
                      <div className="row" style={{ gap: 10, minWidth: 0 }}>
                        <img
                          className="thumb"
                          src={resolveApiUrl(scan.image_url)}
                          crossOrigin="use-credentials"
                          alt={diagnosisLabel}
                        />
                        <div className="stack" style={{ gap: 2, minWidth: 0 }}>
                          <strong>{plantName}</strong>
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
                <small style={{ color: "var(--muted)" }}>
                  Shows persisted scans linked to saved plants
                  {scansTruncated ? ` (first ${MAX_PLANT_DETAIL_FETCHES} scanned plants)` : ""}.
                  Standalone unlinked scans are not exposed by a global backend list endpoint.
                </small>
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
                No recovery journeys saved yet.{" "}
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
              Browser-local only — not synced with the backend SQLite database.
            </small>
            <Tasks limit={4} />
          </section>
        </div>
      </div>

      {(localPlants.length > 0 || localScans.length > 0) && (
        <small style={{ color: "var(--muted)", display: "block", marginTop: 16 }}>
          Browser-local sample data ({localPlants.length} plants, {localScans.length} scans in this
          browser) is excluded from all backend counts above.
        </small>
      )}
    </>
  );
}
