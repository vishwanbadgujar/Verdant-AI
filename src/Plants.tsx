import Input from "./components/ui/input";
import { useState, useEffect, useRef, useCallback } from "react";
import {
  Plus,
  LayoutGrid,
  List,
  ArrowUpRight,
  ChevronRight,
  ScanLine,
  Pencil,
  Trash2,
  HeartPulse,
  RefreshCw,
  TriangleAlert,
  Leaf,
} from "lucide-react";
import { toast } from "sonner";
import { type Plant, type Scan, useApp, go, relative, today, status, uid, date } from "./store";
import {
  ApiError,
  listPlants,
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
import { Head, Section, Modal, Upload, Filter, Badge, Empty, Demo } from "./UI";
import { Tasks } from "./Calendar";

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
    if (a.inconclusive === true || a.assessment_status === "inconclusive" || a.certainty === "low") {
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

export function Cards({
  plants,
  mini = false,
  list = false,
  showDemoBadge = false,
}: {
  plants: Plant[];
  mini?: boolean;
  list?: boolean;
  showDemoBadge?: boolean;
}) {
  const { db } = useApp();
  return plants.length ? (
    <div className={list ? "stack" : "cards"}>
      {plants.map((p) => {
        const t = db.tasks
          .filter((t) => t.pid === p.id && !t.done)
          .sort((a, b) => a.date.localeCompare(b.date))[0];
        return (
          <a key={p.id} href={"#plant/" + p.id} className={"plant panel " + (list ? "list" : "")}>
            <div className="shot">
              <img src={p.image} alt={p.name} />
              {showDemoBadge ? <span className="badge s3">Demo</span> : <Badge score={p.score} />}
            </div>
            <div className="info">
              <div className="between">
                <h3>{p.name}</h3>
                <ArrowUpRight />
              </div>
              <p className="italic">{p.species}</p>
              <div className="between score">
                <strong>
                  <HeartPulse />
                  {p.score < 0 ? "—" : p.score + "%"}
                </strong>
                <small>
                  {p.scanned
                    ? `Scanned ${relative(p.scanned).replace(/Today|Yesterday/, (s) => s.toLowerCase())}`
                    : "No scans"}
                </small>
              </div>
              {!mini && (
                <small>Next care: {t ? relative(t.date) + " · " + t.type : "Not scheduled"}</small>
              )}
            </div>
          </a>
        );
      })}
    </div>
  ) : (
    <Empty>No demo plants match your filters.</Empty>
  );
}

function BackendPlantCards({
  plants,
  list = false,
}: {
  plants: BackendPlant[];
  list?: boolean;
}) {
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
              <img src={resolveApiUrl(p.cover_image_url)} crossOrigin="use-credentials" alt={p.name} />
            ) : (
              <div
                style={{
                  width: "100%",
                  height: list ? "100%" : "180px",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  background: "var(--wash)",
                  color: "var(--muted)",
                }}
              >
                <Leaf size={32} />
              </div>
            )}
            <span className="badge">Saved</span>
          </div>
          <div className="info">
            <div className="between">
              <h3>{p.name}</h3>
              <ArrowUpRight />
            </div>
            <p className="italic">{p.species || "Species not set"}</p>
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
  const [name, setName] = useState(plant?.name ?? ""),
    [species, setSpecies] = useState(plant?.species ?? ""),
    [location, setLocation] = useState(plant?.location ?? ""),
    [notes, setNotes] = useState(plant?.notes ?? ""),
    [busy, setBusy] = useState(false),
    [error, setError] = useState<{ message: string; status?: number } | null>(null),
    submittingRef = useRef(false);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (submittingRef.current) return;
    const payload = plant
      ? normalizePlantUpdatePayload({ name, species, location, notes })
      : normalizePlantCreatePayload({ name, species, location, notes });
    if (!payload) {
      setError({ message: "Plant name must not be empty." });
      return;
    }

    submittingRef.current = true;
    setBusy(true);
    setError(null);
    try {
      const saved = plant
        ? await updatePlant(plant.id, payload)
        : await createPlant(payload as BackendPlantCreateInput);
      toast.success(plant ? "Plant profile updated." : "Plant profile created.");
      onSaved(saved);
    } catch (err) {
      const classified = classifyPlantError(err);
      setError({ message: classified.message, status: classified.status });
    } finally {
      submittingRef.current = false;
      setBusy(false);
    }
  }

  return (
    <Modal title={plant ? "Edit saved plant" : "Add plant (backend)"} close={close}>
      <form onSubmit={handleSubmit}>
        <small>
          Saved to the Verdant AI backend for scanning and persistent recovery tracking.
        </small>
        <label>
          Plant name
          <Input
            required
            pattern=".*\S.*"
            placeholder="e.g. Patio Tomato #1"
            disabled={busy}
            value={name}
            onChange={(e) => {
              setName(e.target.value);
              setError(null);
            }}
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

export function Records({ scans, mini = false }: { scans: Scan[]; mini?: boolean }) {
  return scans.length ? (
    <div className={"records " + (mini ? "mini" : "")}>
      <div className="tr">
        <span>Plant</span>
        <span>Condition</span>
        <span>Date</span>
        {!mini && <span>Confidence</span>}
        <span>Status</span>
        <span />
      </div>
      {scans.map((s) => (
        <a href={"#report/" + s.id} key={s.id} className="tr" title="View report">
          <strong className="row">
            <img src={s.image} alt="" />
            {s.name}
          </strong>
          <span>{s.condition}</span>
          <span>{relative(s.date)}</span>
          {!mini && <span>{s.confidence}%</span>}
          <Badge score={s.score} />
          <ChevronRight />
        </a>
      ))}
    </div>
  ) : (
    <Empty>No scans found.</Empty>
  );
}

export function PlantForm({
  plant,
  close,
  scan,
}: {
  plant?: Plant;
  close: () => void;
  scan?: Scan;
}) {
  const { db, update, setDraft } = useApp();
  const [p, set] = useState<Plant>(
    plant || {
      id: uid(),
      name: scan?.name || "",
      species: scan?.name === "Tomato Plant" ? "Solanum lycopersicum" : "",
      location: "",
      notes: "",
      image: scan?.image || "",
      added: today(),
      score: scan?.score ?? -1,
      scanned: scan?.date || "",
    },
  );
  return (
    <Modal title={plant ? "Edit demo plant" : "Add local demo plant"} close={close}>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const next = { ...p, name: p.name.trim(), image: p.image || "/leaf2.webp" };
          const relink = <T extends { pid: string; name: string }>(s: T) =>
            s.pid === p.id ? { ...s, name: next.name } : s;
          const linked = scan ? { ...scan, pid: p.id, name: next.name } : undefined;
          update(
            {
              plants: plant
                ? db.plants.map((x) => (x.id === p.id ? next : x))
                : [next, ...db.plants],
              journeys: db.journeys.map(relink),
              scans: linked
                ? [linked, ...db.scans.filter((s) => s.id !== linked.id)]
                : db.scans.map(relink),
            },
            plant ? "Plant updated" : "Plant added",
          );
          if (linked) setDraft(linked);
          close();
          if (!plant && !scan) go("plant/" + p.id);
        }}
      >
        <div className="row">
          {p.image && <img className="thumb" src={p.image} />}
          <Upload onPhoto={(image) => set({ ...p, image })} />
        </div>
        {(["name", "species", "location", "added", "notes"] as const).map((k, i) => (
          <label key={k}>
            {["Plant name", "Species", "Location", "Date added", "Personal notes"][i]}
            <Input
              required={i === 0 || i === 3}
              pattern={i === 0 ? ".*\\S.*" : undefined}
              type={i === 3 ? "date" : "text"}
              max={today()}
              value={p[k]}
              onChange={(e) => set({ ...p, [k]: e.target.value })}
            />
          </label>
        ))}
        <button className="btn">{plant ? "Save changes" : "Add plant"}</button>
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
        `Plant deleted (${res.removed_journeys} journey${res.removed_journeys === 1 ? "" : "s"} removed, ${res.retained_scans} scan${res.retained_scans === 1 ? "" : "s"} retained).`,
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
        sub={plant.species || "Saved backend plant profile"}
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
            <img className="feature" src={activePhoto} crossOrigin="use-credentials" alt={plant.name} />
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
                    <img className="thumb" alt="Plant scan photo" src={url} crossOrigin="use-credentials" />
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
          <h3>Personal notes</h3>
          <p>{plant.notes || "Edit your plant to add notes."}</p>
          <h3>Recovery journeys ({journeys.length})</h3>
          {journeys.map((j) => (
            <a className="link" href={"#journey/api:" + j.id} key={j.id}>
              {j.baseline_crop} · {j.baseline_disease} ·{" "}
              {j.status === "completed" ? "Completed" : "Active"} ({j.latest_status}){" "}
              <ArrowUpRight />
            </a>
          ))}
          {!journeys.length && (
            <p>No recovery journeys yet. Scan an eligible affected leaf to start one.</p>
          )}
          <button
            type="button"
            className="danger"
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
          <small>No scans recorded for this plant yet.</small>
        ) : (
          scans.map((scan) => {
            const verification = getScanVerificationBadge(scan);
            return (
              <div className="inset row wrap" key={scan.id} style={{ gap: 12 }}>
                <img
                  src={resolveApiUrl(scan.image_url)}
                  crossOrigin="use-credentials"
                  className="thumb"
                  alt={scan.disease_name || scan.prediction_status}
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
        <Modal title="Delete saved plant?" close={() => !deleting && setModal("")}>
          <p>
            Delete <strong>{plant.name}</strong> from the backend database? Its recovery journeys
            and care notes will be removed, while historical scans will be retained as unlinked
            records.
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

export default function Plants() {
  const { db, route, id, update } = useApp(),
    [q, search] = useState(""),
    [filter, setFilter] = useState(route === "plants" ? id : ""),
    [list, toggle] = useState(false),
    [sort, sortBy] = useState("Default"),
    [modal, show] = useState(""),
    [from, start] = useState(""),
    [to, end] = useState(""),
    [pic, view] = useState(""),
    [apiPlants, setApiPlants] = useState<BackendPlant[]>([]),
    [apiLoading, setApiLoading] = useState(true),
    [apiError, setApiError] = useState<string | null>(null),
    [reloadKey, setReloadKey] = useState(0);

  const apiPlantId = route === "plant" ? parseApiPlantId(id) : null;

  useEffect(() => {
    if (route === "history" || route === "plant") return;
    const ctrl = new AbortController();
    setApiLoading(true);
    setApiError(null);
    listPlants({}, undefined, ctrl.signal)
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

  const match = (text: string, score: number) =>
    text.toLowerCase().includes(q.toLowerCase()) && (!filter || status(score) === +filter);
  const filters = (
    <>
      <Input
        type="search"
        placeholder={route === "history" ? "Search scans..." : "Search plants..."}
        value={q}
        onChange={(e) => search(e.target.value)}
      />
      <Filter value={filter} set={setFilter} />
    </>
  );

  if (route === "history") {
    const healthy = db.scans.filter((s) => s.score >= 80).length;
    const issues = db.scans.filter((s) => s.score >= 0 && s.score < 80).length;
    return (
      <>
        <Head
          title="Diagnosis History"
          sub={`${db.scans.length} total scans  ·  ${healthy} healthy results  ·  ${issues} potential issues  ·  ${db.scans.filter((s) => s.date >= today(-6)).length} this week`}
        >
          <a className="btn" href="#scanner">
            <ScanLine />
            Scan Plant
          </a>
        </Head>
        <Demo />
        <div className="filters">
          {filters}
          <label>
            From
            <Input
              type="date"
              value={from}
              max={to || today()}
              onChange={(e) => start(e.target.value)}
            />
          </label>
          <label>
            To
            <Input type="date" min={from} value={to} onChange={(e) => end(e.target.value)} />
          </label>
        </div>
        <div className="panel">
          <Records
            scans={db.scans.filter(
              (s) =>
                match(s.name + s.condition, s.score) && s.date >= from && (!to || s.date <= to),
            )}
          />
        </div>
      </>
    );
  }

  if (route === "plant") {
    if (apiPlantId) {
      return <RealPlantDetail plantId={apiPlantId} />;
    }
    const p = db.plants.find((x) => x.id === id);
    if (!p)
      return (
        <Empty>
          <a href="#plants">Return to My Plants</a>
        </Empty>
      );
    const scans = db.scans.filter((s) => s.pid === id),
      journeys = db.journeys.filter((j) => j.pid === id);
    return (
      <>
        <Head title={p.name} sub={p.species} parent={["My Plants", "plants"]}>
          <button className="btn secondary" onClick={() => show("edit")}>
            <Pencil />
            Edit
          </button>
          <a className="btn" href={"#scanner/" + id}>
            <ScanLine />
            Scan Plant
          </a>
        </Head>
        <Demo />
        <div className="split">
          <section className="panel">
            <img className="feature" src={pic || p.image} alt={p.name} />
            <div className="row wrap mt-3">
              {Array.from(
                new Set([
                  p.image,
                  ...scans.map((s) => s.image),
                  ...journeys.flatMap((j) => j.entries.map((e) => e.image)),
                ]),
              ).map((src, idx) => {
                const matchedScan = scans.find((s) => s.image === src);
                const galleryKey =
                  src === p.image
                    ? `plant-${p.id}`
                    : matchedScan
                      ? `scan-${matchedScan.id}`
                      : `gallery-${p.id}-${idx}`;
                return (
                  <button key={galleryKey} onClick={() => view(src)}>
                    <img className="thumb" alt="Gallery photo" src={src} />
                  </button>
                );
              })}
            </div>
          </section>
          <section className="panel stack">
            <div className="between">
              <h2>Health {p.score >= 0 ? p.score + "%" : ""}</h2>
              <Badge score={p.score} />
            </div>
            <p>
              {p.location} · Added {date(p.added)}
            </p>
            <h3>Personal notes</h3>
            <p>{p.notes || "Edit your plant to add notes."}</p>
            <h3>Recovery journeys</h3>
            {journeys.map((j) => (
              <a className="link" href={"#journey/" + j.id} key={j.id}>
                {j.condition} · {j.done ? "Completed" : "Monitoring"} <ArrowUpRight />
              </a>
            ))}
            {!journeys.length && <p>Start tracking from a scan report.</p>}
            <button className="danger" onClick={() => show("delete")}>
              <Trash2 />
              Delete plant
            </button>
          </section>
        </div>
        <section className="panel blockspace">
          <Section title="Care schedule" to={"calendar/" + id} label="Add task" />
          <Tasks pid={id} />
        </section>
        <section className="panel">
          <Section title="Scan history" />
          <Records scans={scans} />
        </section>
        {modal === "edit" && (
          <PlantForm
            plant={p}
            close={() => {
              show("");
              view("");
            }}
          />
        )}
        {modal === "delete" && (
          <Modal title="Delete demo plant?" close={() => show("")}>
            <p>Remove {p.name}, its reminders and journeys? Saved reports will stay in History.</p>
            <button
              className="btn mt-5"
              onClick={() => {
                update(
                  {
                    plants: db.plants.filter((x) => x.id !== id),
                    tasks: db.tasks.filter((t) => t.pid !== id),
                    journeys: db.journeys.filter((j) => j.pid !== id),
                    scans: db.scans.map((s) => (s.pid === id ? { ...s, pid: "" } : s)),
                  },
                  "Plant removed",
                );
                go("plants");
              }}
            >
              Confirm deletion
            </button>
          </Modal>
        )}
      </>
    );
  }

  const demoPlants = db.plants.filter((p) => match(p.name + p.species, p.score));
  const realPlants = [...filterBackendPlants(apiPlants, q)];
  if (sort === "Recent scans") {
    demoPlants.sort((a, b) => b.scanned.localeCompare(a.scanned));
    realPlants.sort((a, b) => (b.last_scanned_at || "").localeCompare(a.last_scanned_at || ""));
  }
  if (sort === "Name") {
    demoPlants.sort((a, b) => a.name.localeCompare(b.name));
    realPlants.sort((a, b) => a.name.localeCompare(b.name));
  }

  return (
    <>
      <Head title="My Green Space" sub="Every plant has a story. Keep track of yours.">
        <button
          type="button"
          className="btn secondary"
          disabled={apiLoading}
          onClick={() => setReloadKey((k) => k + 1)}
        >
          <RefreshCw size={16} />
          {apiLoading ? "Refreshing…" : "Refresh"}
        </button>
        <button type="button" className="btn" onClick={() => show("add-backend")}>
          <Plus />
          Add Plant
        </button>
      </Head>
      <div className="filters">
        {filters}
        <select aria-label="Sort" onChange={(e) => sortBy(e.target.value)}>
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
          <div className="row wrap">
            <button
              type="button"
              className="btn secondary"
              onClick={() => setReloadKey((k) => k + 1)}
            >
              <RefreshCw size={16} />
              Retry loading plants
            </button>
          </div>
        </div>
      ) : apiLoading ? (
        <div className="panel" role="status">
          <p>Loading saved plants…</p>
        </div>
      ) : realPlants.length > 0 ? (
        <BackendPlantCards plants={realPlants} list={list} />
      ) : (
        <Empty>
          {apiPlants.length === 0
            ? "No saved backend plants yet. Click Add Plant to create one for scanning and recovery tracking."
            : "No saved backend plants match your search."}
        </Empty>
      )}

      <div className="blockspace">
        <Demo />
        <Section title={`Demo plants (local storage · ${demoPlants.length})`} />
        <Cards plants={demoPlants} list={list} showDemoBadge />
      </div>

      {modal === "add-backend" && (
        <BackendPlantForm
          close={() => show("")}
          onSaved={() => {
            show("");
            setReloadKey((k) => k + 1);
          }}
        />
      )}
    </>
  );
}
