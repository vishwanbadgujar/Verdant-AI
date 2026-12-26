import { useState, useEffect } from "react";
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
import { useApp, today, go, uid, photo, disclaimer, type Scan } from "./store";
import {
  ApiError,
  predictPlantDisease,
  type CareGuidanceAvailable,
  type CareSource,
  type OodInfo,
  type PredictionResponse,
} from "./api";
import { Head, Upload, Demo, Badge, Empty } from "./UI";
import { PlantForm } from "./Plants";

const DEFAULT_SUPPORTED_CROPS = ["Tomato", "Potato", "Bell Pepper"];

const scanningMessages = [
  "Preparing image",
  "Running EfficientNet-B0 inference",
  "Screening crop distribution",
];

// Preserves the last uploaded File across hash navigation (#scanner <-> #report/:id)
// so Retry on the OOD report route can re-submit the exact uploaded image.
let lastUploadedFile: File | null = null;
let lastUploadedPreview = "";

export function isOodResponse(result: PredictionResponse): boolean {
  return (
    result.prediction_status === "out_of_distribution" ||
    result.uncertainty?.status === "out_of_distribution" ||
    result.ood?.status === "out_of_distribution" ||
    result.ood?.is_ood === true ||
    result.diagnosis_available === false
  );
}

export function isOodScan(scan: Scan): boolean {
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
  if (scan.diagnosisAvailable === false) return false;
  if (scan.predictionStatus !== "above_threshold") return false;
  if (scan.ood?.available !== true) return false;
  if (scan.ood?.status !== "in_distribution" || scan.ood?.is_ood !== false) return false;
  if (scan.uncertainty?.is_uncertain !== false) return false;
  if (scan.uncertainty?.status !== "above_threshold") return false;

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
  const oodDetected = isOodResponse(result);
  const supportedCrops =
    result.supported_crops || result.ood?.supported_crops || DEFAULT_SUPPORTED_CROPS;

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
  const status = result.prediction_status ?? result.uncertainty?.status;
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
      <img className="feature" src={image} alt="Uploaded image not recognized as a supported crop" />
      <div className="stack">
        <span className="badge s1">
          <TriangleAlert size={14} />
          Outside supported crops
        </span>
        <h2>Unsupported plant or unrecognized image</h2>
        <p>
          No disease diagnosis was generated. Verdant AI currently supports leaf analysis only for:
        </p>
        <div className="row wrap" aria-label="Supported crops">
          {crops.map((crop) => (
            <span className="badge" key={crop}>
              <Sprout size={14} />
              {crop}
            </span>
          ))}
        </div>
        <div className="inset">
          <h3>What to try next</h3>
          <p>
            Please upload a clear, well-lit image of a single leaf from a Tomato, Potato, or Bell
            Pepper plant.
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
    [image, set] = useState(""),
    [selectedFile, setSelectedFile] = useState<File | null>(null),
    [fileName, setFileName] = useState(""),
    [analyzing, setAnalyzing] = useState(false),
    [msgIdx, setMsgIdx] = useState(0),
    [error, setError] = useState<{ message: string; status?: number } | null>(null),
    [drag, over] = useState(false);
  const plant = db.plants.find((p) => p.id === pid);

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
      const scan = buildScanFromResponse(result, {
        id: "VA-" + uid(),
        pid: plant?.id || "",
        plantNameFallback: plant?.name,
        image,
        date: today(),
      });
      lastUploadedFile = selectedFile;
      lastUploadedPreview = image;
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
        sub="Upload a clear leaf photo of a Tomato, Potato, or Bell Pepper plant for AI-assisted screening."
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
                    {error.status === 503
                      ? "Model unavailable"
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
                  <p>JPEG, PNG or WebP · Up to 10 MB · Tomato, Potato & Bell Pepper</p>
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
            <label>
              Plant
              <select value={pid} onChange={(e) => select(e.target.value)}>
                <option value="">Unlinked scan (identify plant)</option>
                {db.plants.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </label>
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
    </div>
  );
}

function Report({ scan: s }: { scan: Scan }) {
  const { db, update, setDraft } = useApp(),
    [add, open] = useState(false),
    [retrying, setRetrying] = useState(false),
    [retryError, setRetryError] = useState<string | null>(null),
    saved = db.scans.some((x) => x.id === s.id),
    plant = db.plants.find((p) => p.id === s.pid),
    existing = s.pid ? db.journeys.find((j) => j.pid === s.pid && !j.done) : undefined,
    isReal = Boolean(s.isRealPrediction),
    // OOD ALWAYS takes strict rendering priority over uncertain and normal diagnosis states.
    isOod = isOodScan(s),
    isOodUnavailable =
      isReal &&
      !isOod &&
      (s.ood?.available === false ||
        s.ood?.status === "unavailable" ||
        (s.predictionStatus as string) === "unavailable"),
    isUncertain =
      isReal &&
      !isOod &&
      (s.predictionStatus === "uncertain" || Boolean(s.uncertainty?.is_uncertain)),
    healthy = s.score >= 80,
    blight = s.condition === "Early Blight",
    spot = blight || s.condition === "Leaf spot";

  async function retryOodScan() {
    if (!lastUploadedFile) {
      go("scanner");
      return;
    }
    setRetryError(null);
    setRetrying(true);
    try {
      const result = await predictPlantDisease(lastUploadedFile);
      const nextScan = buildScanFromResponse(result, {
        id: "VA-" + uid(),
        pid: "",
        image: lastUploadedPreview || s.image,
        date: today(),
      });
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
            go("scanner");
          }}
        />
      </div>
    );
  }

  function save(track = false) {
    if (isOod) return;
    const j = {
      id: uid(),
      pid: s.pid,
      name: s.name,
      condition: s.condition,
      done: false,
      entries: [{ date: s.date, image: s.image, score: s.score, note: "Initial scan" }],
    };
    update(
      {
        scans: saved ? db.scans : [s, ...db.scans],
        plants: db.plants.map((p) => {
          if (p.id !== s.pid || saved) return p;
          // Preserve existing plant health score on real predictions because
          // backend inference returns classification confidence, not severity.
          return isReal ? { ...p, scanned: s.date } : { ...p, score: s.score, scanned: s.date };
        }),
        journeys: !track || existing ? db.journeys : [j, ...db.journeys],
        read: false,
      },
      track ? "Recovery journey opened" : "Scan saved",
    );
    if (track) go("journey/" + (existing || j).id);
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
          {isReal ? (
            <span className={"badge " + (isUncertain ? "s1" : "s3")}>
              {isUncertain ? "Uncertain prediction" : "AI classification"}
            </span>
          ) : (
            <Badge score={s.score} />
          )}
          <h1>{isReal ? s.diseaseName || s.condition : s.condition}</h1>
          {isReal ? (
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
          {!plant && (
            <button className="btn secondary" onClick={() => open(true)}>
              <Plus />
              Add plant to My Plants
            </button>
          )}
          <button className="btn" onClick={() => save(true)}>
            <HeartPulse />
            {existing ? "View recovery journey" : "Start recovery tracking"}
          </button>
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
    </>
  );
}
