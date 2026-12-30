import Input from "./components/ui/input";
import { useState, useEffect, useCallback } from "react";
import {
  Plus,
  LayoutGrid,
  List,
  ArrowUpRight,
  ScanLine,
  Pencil,
  Trash2,
  HeartPulse,
  RefreshCw,
  TriangleAlert,
  Leaf,
} from "lucide-react";
import { toast } from "sonner";
import { useApp, go } from "./store";
import {
  ApiError,
  listPlants,
  listScans,
  createPlant,
  getPlantDetail,
  updatePlant,
  deletePlant,
  resolveApiUrl,
  type BackendPlant,
  type BackendPlantCreateInput,
  type BackendPlantDetailResponse,
  type BackendPlantUpdateInput,
  type BackendScan,
} from "./api";
import { Head, Section, Modal, Empty, SafeImage } from "./UI";

export const API_PLANT_PREFIX = "api:";

export function getScanVerificationBadge(scan: BackendScan): {
  label: string;
  badgeClass: string;
} {
  if (scan.analysis?.provider === "gemini_vision") {
    const a = scan.analysis;
    if (a.is_plant_leaf === false || a.assessment_status === "non_plant") {
      return { label: "Non-plant", badgeClass: "s2" };
    }
    if (a.image_quality_sufficient === false || a.assessment_status === "poor_quality") {
      return { label: "Poor quality", badgeClass: "s2" };
    }
    if (
      a.inconclusive === true ||
      a.assessment_status === "inconclusive" ||
      a.certainty === "low"
    ) {
      return { label: "Inconclusive", badgeClass: "s1" };
    }
    if (a.assessment_status === "assessed" && scan.diagnosis_available === true) {
      const certLabel = a.certainty
        ? a.certainty.charAt(0).toUpperCase() + a.certainty.slice(1)
        : "Assessed";
      return { label: `Gemini · ${certLabel}`, badgeClass: a.certainty === "high" ? "" : "s3" };
    }
    return { label: "Unverified", badgeClass: "s3" };
  }
  if (
    scan.ood?.status === "out_of_distribution" ||
    scan.ood?.is_ood === true ||
    scan.prediction_status === "out_of_distribution"
  ) {
    return { label: "Out of distribution", badgeClass: "s2" };
  }
  if (
    scan.ood?.available !== true ||
    scan.ood?.status !== "in_distribution" ||
    scan.ood?.is_ood !== false
  ) {
    return { label: "OOD unavailable", badgeClass: "s3" };
  }
  if (scan.diagnosis_available !== true) {
    return { label: "Unverified", badgeClass: "s3" };
  }
  if (
    scan.prediction_status === "uncertain" ||
    scan.uncertainty?.is_uncertain === true ||
    scan.uncertainty?.status === "uncertain"
  ) {
    return { label: "Uncertain", badgeClass: "s1" };
  }
  if (
    scan.prediction_status === "above_threshold" &&
    scan.uncertainty?.is_uncertain === false &&
    scan.uncertainty?.status === "above_threshold"
  ) {
    return { label: "Verified", badgeClass: "" };
  }
  return { label: "Unverified", badgeClass: "s3" };
}

export function parseApiPlantId(routeId: string): string | null {
  if (!routeId.startsWith(API_PLANT_PREFIX)) return null;
  const trimmed = routeId.slice(API_PLANT_PREFIX.length).trim();
  return trimmed ? trimmed : null;
}

export function formatApiPlantRouteId(plantId: string): string {
  return `${API_PLANT_PREFIX}${plantId}`;
}

export function normalizePlantCreatePayload(input: {
  name: string;
  species?: string;
  location?: string;
  notes?: string;
}): BackendPlantCreateInput | null {
  const name = input.name.trim();
  if (!name) return null;
  const species = input.species?.trim() || null;
  const location = input.location?.trim() || null;
  const notes = input.notes?.trim() ?? "";
  return { name, species, location, notes };
}

export function normalizePlantUpdatePayload(input: {
  name: string;
  species?: string;
  location?: string;
  notes?: string;
}): BackendPlantUpdateInput | null {
  return normalizePlantCreatePayload(input);
}

export function filterBackendPlants(plants: BackendPlant[], query: string): BackendPlant[] {
  const q = query.trim().toLowerCase();
  if (!q) return plants;
  return plants.filter((p) =>
    [p.name, p.species ?? "", p.location ?? "", p.notes ?? ""]
      .join(" ")
      .toLowerCase()
      .includes(q),
  );
}

export function classifyPlantError(err: unknown): {
  message: string;
  status?: number;
  retryable: boolean;
} {
  if (err instanceof ApiError) {
    if (err.status === 400 || err.status === 422) {
      return { message: err.message, status: err.status, retryable: false };
    }
    if (err.status === 404) {
      return { message: err.message, status: 404, retryable: false };
    }
    return { message: err.message, status: err.status, retryable: true };
  }
  return {
    message: "Unexpected error communicating with the Verdant AI backend. Please try again.",
    retryable: true,
  };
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

function BackendPlantCards({ plants, list = false }: { plants: BackendPlant[]; list?: boolean }) {
  return (
    <div className={list ? "stack" : "cards"}>
      {plants.map((p) => (
        <a
          key={p.id}
          href={"#plant/" + formatApiPlantRouteId(p.id)}
          className={"plant panel " + (list ? "list" : "")}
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
              <div
                style={{
                  width: "100%",
                  height: "100%",
                  minHeight: 160,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  background: "var(--wash)",
                  color: "var(--muted)",
                }}
              >
                <Leaf size={36} />
              </div>
            )}
            <span className="badge">Saved</span>
          </div>
          <div className="info">
            <div className="between">
              <h3>{p.name}</h3>
              <ArrowUpRight />
            </div>
            <p className="italic">{p.species || "Species not specified"}</p>
            <div className="between score">
              <small>{p.location || "No location"}</small>
              <small>
                {p.last_scanned_at
                  ? `Scanned ${formatIsoDate(p.last_scanned_at)}`
                  : "No scans yet"}
              </small>
            </div>
          </div>
        </a>
      ))}
    </div>
  );
}

export function BackendPlantForm({
  plant,
  close,
  onSaved,
}: {
  plant?: BackendPlant;
  close: () => void;
  onSaved: (saved: BackendPlant) => void;
}) {
  const [name, setName] = useState(plant?.name ?? "");
  const [species, setSpecies] = useState(plant?.species ?? "");
  const [location, setLocation] = useState(plant?.location ?? "");
  const [notes, setNotes] = useState(plant?.notes ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<{ message: string; status?: number } | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const payload = normalizePlantCreatePayload({ name, species, location, notes });
    if (!payload) {
      setError({ message: "Plant name must not be empty." });
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const saved = plant
        ? await updatePlant(plant.id, payload)
        : await createPlant(payload);
      toast.success(plant ? "Plant profile updated." : "Plant profile created.");
      onSaved(saved);
    } catch (err) {
      const classified = classifyPlantError(err);
      setError({ message: classified.message, status: classified.status });
      setBusy(false);
    }
  }

  return (
    <Modal title={plant ? "Edit saved plant" : "Add plant profile"} close={close}>
      <form onSubmit={handleSubmit}>
        <label>
          Plant name
          <Input
            required
            placeholder="e.g. Patio Tomato"
            disabled={busy}
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
        </label>
        <label>
          Species (optional)
          <Input
            placeholder="e.g. Solanum lycopersicum"
            disabled={busy}
            value={species}
            onChange={(e) => setSpecies(e.target.value)}
          />
        </label>
        <label>
          Location (optional)
          <Input
            placeholder="e.g. Balcony, greenhouse"
            disabled={busy}
            value={location}
            onChange={(e) => setLocation(e.target.value)}
          />
        </label>
        <label>
          Notes (optional)
          <Input
            placeholder="Observations or care reminders"
            disabled={busy}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
          />
        </label>
        {error && (
          <div className="notice row" role="alert">
            <TriangleAlert size={16} />
            <span>
              {error.message}
              {error.status ? ` (HTTP ${error.status})` : ""}
            </span>
          </div>
        )}
        <button type="submit" className="btn" disabled={busy || !name.trim()}>
          {busy ? (plant ? "Saving…" : "Creating…") : plant ? "Save changes" : "Create plant"}
        </button>
      </form>
    </Modal>
  );
}

function RealPlantDetail({ plantId }: { plantId: string }) {
  const [detail, setDetail] = useState<BackendPlantDetailResponse | null>(null),
    [loading, setLoading] = useState(true),
    [loadError, setLoadError] = useState<string | null>(null),
    [reloadKey, setReloadKey] = useState(0),
    [modal, setModal] = useState<"" | "edit" | "delete">(""),
    [pic, setPic] = useState(""),
    [deleting, setDeleting] = useState(false),
    [deleteError, setDeleteError] = useState<string | null>(null);

  const loadPlant = useCallback(
    (signal?: AbortSignal) => {
      setLoading(true);
      setLoadError(null);
      getPlantDetail(plantId, undefined, signal)
        .then((res) => {
          setDetail(res);
          setLoading(false);
        })
        .catch((err) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setLoading(false);
          setLoadError(classifyPlantError(err).message);
        });
    },
    [plantId],
  );

  useEffect(() => {
    const ctrl = new AbortController();
    loadPlant(ctrl.signal);
    return () => ctrl.abort();
  }, [loadPlant, reloadKey]);

  async function handleDelete() {
    setDeleting(true);
    setDeleteError(null);
    try {
      const res = await deletePlant(plantId);
      toast.success(
        `Plant deleted (${res.removed_journeys} journey${res.removed_journeys === 1 ? "" : "s"} removed, ${res.retained_scans} scan${res.retained_scans === 1 ? "" : "s"} retained in Diagnosis History).`,
      );
      go("plants");
    } catch (err) {
      setDeleteError(classifyPlantError(err).message);
      setDeleting(false);
    }
  }

  if (loading && !detail) {
    return (
      <>
        <Head title="Plant Profile" parent={["My Plants", "plants"]} />
        <div className="panel" role="status">
          <p>Loading saved plant profile…</p>
        </div>
      </>
    );
  }

  if (loadError && !detail) {
    return (
      <>
        <Head title="Plant Profile" parent={["My Plants", "plants"]} />
        <div className="panel stack" role="alert">
          <div className="row" style={{ gap: 10 }}>
            <TriangleAlert size={18} />
            <strong>Could not load saved plant profile</strong>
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
            <a className="btn" href="#plants">
              Return to My Plants
            </a>
          </div>
        </div>
      </>
    );
  }

  if (!detail) {
    return (
      <Empty>
        <a href="#plants">Return to My Plants</a>
      </Empty>
    );
  }

  const { plant, scans, journeys } = detail;
  const coverUrl = plant.cover_image_url ? resolveApiUrl(plant.cover_image_url) : "";
  const activePhoto = pic || coverUrl;

  return (
    <>
      <Head
        title={plant.name}
        sub={plant.species || "Saved plant profile"}
        parent={["My Plants", "plants"]}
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
        <button type="button" className="btn secondary" onClick={() => setModal("edit")}>
          <Pencil />
          Edit
        </button>
        <a className="btn" href={"#scanner/" + formatApiPlantRouteId(plant.id)}>
          <ScanLine />
          Scan Plant
        </a>
      </Head>

      {loadError && (
        <div className="notice row" role="alert">
          <TriangleAlert size={16} />
          <span>{loadError}</span>
        </div>
      )}

      <div className="split">
        <section className="panel">
          {activePhoto ? (
            <SafeImage
              className="feature"
              src={activePhoto}
              crossOrigin="use-credentials"
              alt={plant.name}
              fallbackLabel="Image unavailable"
            />
          ) : (
            <div
              className="feature"
              style={{
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                gap: 8,
                background: "var(--wash)",
                color: "var(--muted)",
                minHeight: 220,
              }}
            >
              <Leaf size={36} />
              <small>No scans yet — upload a leaf photo via Scan Plant.</small>
            </div>
          )}
          {scans.length > 0 && (
            <div className="row wrap mt-3">
              {scans.map((scan) => {
                const url = resolveApiUrl(scan.image_url);
                return (
                  <button key={`scan-${scan.id}`} type="button" onClick={() => setPic(url)}>
                    <SafeImage
                      className="thumb"
                      alt="Plant scan photo"
                      src={url}
                      crossOrigin="use-credentials"
                      loading="lazy"
                      fallbackLabel="Image unavailable"
                    />
                  </button>
                );
              })}
            </div>
          )}
        </section>

        <section className="panel stack">
          <div className="between">
            <h2>Saved plant profile</h2>
            <span className="badge">Saved</span>
          </div>
          <p>
            {plant.location ? `${plant.location} · ` : ""}Added {formatIsoDate(plant.created_at)}
            {plant.last_scanned_at ? ` · Last scanned ${formatIsoDate(plant.last_scanned_at)}` : ""}
          </p>
          <h3>Notes</h3>
          <p>{plant.notes || "Edit this plant to add growing notes."}</p>
          <h3>Recovery journeys ({journeys.length})</h3>
          {journeys.length === 0 ? (
            <small>No recovery journeys started for this plant yet.</small>
          ) : (
            journeys.map((j) => (
              <a className="link" href={"#journey/api:" + j.id} key={j.id}>
                <HeartPulse size={15} />
                {j.baseline_crop} · {j.baseline_disease} ·{" "}
                {j.status === "completed" ? "Completed" : "Active"}
                <ArrowUpRight size={15} />
              </a>
            ))
          )}
          <button
            type="button"
            className="danger self-start"
            onClick={() => {
              setDeleteError(null);
              setModal("delete");
            }}
          >
            <Trash2 />
            Delete plant
          </button>
        </section>
      </div>

      <section className="panel blockspace stack">
        <Section title={`Scan history (${scans.length})`} />
        {scans.length === 0 ? (
          <Empty>
            No scans linked to this plant yet.{" "}
            <a href={"#scanner/" + formatApiPlantRouteId(plant.id)}>Scan a leaf</a>
          </Empty>
        ) : (
          scans.map((scan) => {
            const verification = getScanVerificationBadge(scan);
            return (
              <div className="row record" key={scan.id} style={{ gap: 12 }}>
                <SafeImage
                  src={resolveApiUrl(scan.image_url)}
                  crossOrigin="use-credentials"
                  loading="lazy"
                  className="thumb"
                  alt={scan.disease_name || scan.prediction_status}
                  fallbackLabel="Image unavailable"
                />
                <div className="stack" style={{ gap: 2, flex: 1 }}>
                  <strong>
                    {scan.plant_name || "Unknown"} · {scan.disease_name || scan.prediction_status}
                  </strong>
                  <small>
                    {formatIsoDateTime(scan.captured_at)} ·{" "}
                    {scan.analysis?.certainty
                      ? `${scan.analysis.certainty} certainty · `
                      : scan.confidence_percent !== null
                        ? `${scan.confidence_percent}% model confidence · `
                        : ""}
                    {scan.prediction_status}
                    {scan.analysis?.provider === "gemini_vision"
                      ? " · Gemini Vision"
                      : scan.ood?.available
                        ? ` · OOD: ${scan.ood.status}`
                        : " · OOD unavailable"}
                  </small>
                </div>
                <span className={"badge " + verification.badgeClass}>{verification.label}</span>
              </div>
            );
          })
        )}
      </section>

      {modal === "edit" && (
        <BackendPlantForm
          plant={plant}
          close={() => setModal("")}
          onSaved={() => {
            setModal("");
            setReloadKey((k) => k + 1);
          }}
        />
      )}

      {modal === "delete" && (
        <Modal title="Delete saved plant?" close={() => setModal("")}>
          <p>
            Remove <strong>{plant.name}</strong>? Associated recovery journeys and care notes will
            be permanently deleted, while historical scans will be retained in your Diagnosis
            History without a plant link.
          </p>
          {deleteError && (
            <div className="notice row" role="alert">
              <TriangleAlert size={16} />
              <span>{deleteError}</span>
            </div>
          )}
          <div className="row wrap mt-5">
            <button
              type="button"
              className="btn secondary"
              disabled={deleting}
              onClick={() => setModal("")}
            >
              Cancel
            </button>
            <button type="button" className="btn" disabled={deleting} onClick={handleDelete}>
              {deleting ? "Deleting…" : "Confirm deletion"}
            </button>
          </div>
        </Modal>
      )}
    </>
  );
}

function DiagnosisHistoryView() {
  const [scans, setScans] = useState<BackendScan[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [q, setQ] = useState("");
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    listScans({ limit: 100 }, undefined, ctrl.signal)
      .then((res) => {
        if (ctrl.signal.aborted) return;
        setScans(res.scans);
        setTotal(res.total);
        setLoading(false);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setScans([]);
        setTotal(0);
        setError(classifyPlantError(err).message);
        setLoading(false);
      });
    return () => ctrl.abort();
  }, [reloadKey]);

  const filtered = scans.filter((s) => {
    if (!q.trim()) return true;
    const hay = [
      s.linked_plant_name ?? "",
      s.plant_name ?? "",
      s.disease_name ?? "",
      s.prediction_status ?? "",
    ]
      .join(" ")
      .toLowerCase();
    return hay.includes(q.trim().toLowerCase());
  });

  return (
    <>
      <Head
        title="Diagnosis History"
        sub={
          loading || error
            ? "Your saved backend scan history."
            : `${total} total saved scan${total === 1 ? "" : "s"} in your account.`
        }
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
        <a className="btn" href="#scanner">
          <ScanLine />
          Scan a leaf
        </a>
      </Head>

      <div className="filters">
        <Input
          type="search"
          placeholder="Search your scans..."
          value={q}
          onChange={(e) => setQ(e.target.value)}
        />
      </div>

      {error ? (
        <div className="panel stack" role="alert">
          <div className="row" style={{ gap: 10 }}>
            <TriangleAlert size={18} />
            <strong>Could not load diagnosis history</strong>
          </div>
          <p>{error}</p>
          <button
            type="button"
            className="btn secondary self-start"
            onClick={() => setReloadKey((k) => k + 1)}
          >
            <RefreshCw size={16} />
            Retry
          </button>
        </div>
      ) : loading ? (
        <div className="panel" role="status">
          <p>Loading your diagnosis history…</p>
        </div>
      ) : filtered.length === 0 ? (
        <Empty>
          {scans.length === 0 ? (
            <>
              No saved scans yet. Run a scan in{" "}
              <a className="link" href="#scanner">
                AI Scanner
              </a>{" "}
              and start a recovery journey to record scan history.
            </>
          ) : (
            "No scans match your search."
          )}
        </Empty>
      ) : (
        <div className="panel stack" style={{ gap: 10 }}>
          {filtered.map((scan) => {
            const verification = getScanVerificationBadge(scan);
            const titleLabel = scan.linked_plant_name
              ? scan.linked_plant_name
              : scan.plant_name || "Unlinked scan";
            const conditionLabel = scan.diagnosis_available
              ? `${scan.plant_name || "Plant"} · ${scan.disease_name || "Assessed"}`
              : "Inconclusive / unverified screening";
            const content = (
              <>
                <SafeImage
                  src={resolveApiUrl(scan.image_url)}
                  crossOrigin="use-credentials"
                  loading="lazy"
                  className="thumb"
                  alt={conditionLabel}
                  fallbackLabel="Image unavailable"
                />
                <div className="stack" style={{ gap: 2, flex: 1, minWidth: 0 }}>
                  <strong>{titleLabel}</strong>
                  <small>
                    {conditionLabel} · {formatIsoDateTime(scan.captured_at || scan.created_at)}
                    {scan.analysis?.certainty
                      ? ` · ${scan.analysis.certainty} certainty`
                      : scan.diagnosis_available && typeof scan.confidence_percent === "number"
                        ? ` · ${scan.confidence_percent.toFixed(1)}% confidence`
                        : ""}
                    {!scan.plant_id ? " · Unlinked (plant deleted or unassigned)" : ""}
                  </small>
                </div>
                <span className={"badge " + verification.badgeClass}>{verification.label}</span>
              </>
            );
            return scan.plant_id ? (
              <a
                key={scan.id}
                href={"#plant/" + formatApiPlantRouteId(scan.plant_id)}
                className="row record"
                style={{ gap: 12 }}
              >
                {content}
              </a>
            ) : (
              <div key={scan.id} className="row record" style={{ gap: 12 }}>
                {content}
              </div>
            );
          })}
          {total > scans.length && (
            <small>
              Showing latest {scans.length} of {total} scans.
            </small>
          )}
        </div>
      )}
    </>
  );
}

export default function Plants() {
  const { route, id } = useApp(),
    [q, search] = useState(""),
    [sort, sortBy] = useState("Default"),
    [list, toggle] = useState(false),
    [modal, setModal] = useState<"" | "add-backend">(""),
    [apiPlants, setApiPlants] = useState<BackendPlant[]>([]),
    [apiLoading, setApiLoading] = useState(true),
    [apiError, setApiError] = useState<string | null>(null),
    [reloadKey, setReloadKey] = useState(0);

  const apiPlantId = route === "plant" ? parseApiPlantId(id) : null;

  useEffect(() => {
    if (route !== "plants") return;
    const ctrl = new AbortController();
    setApiLoading(true);
    setApiError(null);
    listPlants({ limit: 100 }, undefined, ctrl.signal)
      .then((res) => {
        setApiPlants(res.plants);
        setApiLoading(false);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setApiPlants([]);
        setApiLoading(false);
        setApiError(classifyPlantError(err).message);
      });
    return () => ctrl.abort();
  }, [route, reloadKey]);

  if (route === "history") {
    return <DiagnosisHistoryView />;
  }

  if (route === "plant") {
    if (apiPlantId) {
      return <RealPlantDetail plantId={apiPlantId} />;
    }
    return (
      <Empty>
        Plant profile not found. <a href="#plants">Return to My Plants</a>
      </Empty>
    );
  }

  const realPlants = [...filterBackendPlants(apiPlants, q)];
  if (sort === "Recent scans") {
    realPlants.sort((a, b) => (b.last_scanned_at || "").localeCompare(a.last_scanned_at || ""));
  }
  if (sort === "Name") {
    realPlants.sort((a, b) => a.name.localeCompare(b.name));
  }

  return (
    <>
      <Head title="My Plants" sub="Manage your saved plant profiles and scan histories.">
        <button
          type="button"
          className="btn secondary"
          disabled={apiLoading}
          onClick={() => setReloadKey((k) => k + 1)}
        >
          <RefreshCw size={16} />
          {apiLoading ? "Refreshing…" : "Refresh"}
        </button>
        <button type="button" className="btn" onClick={() => setModal("add-backend")}>
          <Plus />
          Add Plant
        </button>
      </Head>

      <div className="filters">
        <Input
          type="search"
          placeholder="Search your plants..."
          value={q}
          onChange={(e) => search(e.target.value)}
        />
        <select aria-label="Sort" value={sort} onChange={(e) => sortBy(e.target.value)}>
          <option>Default</option>
          <option>Recent scans</option>
          <option>Name</option>
        </select>
        <div className="row">
          <button aria-label="Grid" aria-pressed={!list} onClick={() => toggle(false)}>
            <LayoutGrid />
          </button>
          <button aria-label="List" aria-pressed={list} onClick={() => toggle(true)}>
            <List />
          </button>
        </div>
      </div>

      <Section title={`Saved plants (${apiLoading || apiError ? "—" : realPlants.length})`} />
      {apiError ? (
        <div className="panel stack" role="alert">
          <div className="row" style={{ gap: 10 }}>
            <TriangleAlert size={18} />
            <strong>Could not load saved plants</strong>
          </div>
          <p>{apiError}</p>
          <button
            type="button"
            className="btn secondary self-start"
            onClick={() => setReloadKey((k) => k + 1)}
          >
            <RefreshCw size={16} />
            Retry loading plants
          </button>
        </div>
      ) : apiLoading ? (
        <div className="panel" role="status">
          <p>Loading your plants…</p>
        </div>
      ) : realPlants.length > 0 ? (
        <BackendPlantCards plants={realPlants} list={list} />
      ) : (
        <Empty>
          {apiPlants.length === 0 ? (
            <>
              No plants in your workspace yet. Click <strong>Add Plant</strong> above to add your
              first plant.
            </>
          ) : (
            "No saved plants match your search."
          )}
        </Empty>
      )}

      {modal === "add-backend" && (
        <BackendPlantForm
          close={() => setModal("")}
          onSaved={() => {
            setModal("");
            setReloadKey((k) => k + 1);
          }}
        />
      )}
    </>
  );
}
