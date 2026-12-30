import { createContext, useContext } from "react";
import { toast } from "sonner";
import type {
  AuthUser,
  CareGuidance,
  GeminiAssessmentStatus,
  GeminiCertainty,
  ImageQualityInfo,
  ModelInfo,
  OodInfo,
  PredictionStatus,
  TopKPrediction,
  UncertaintyInfo,
} from "./api";

export const today = (offset = 0, base = new Date()) => {
  const d = new Date(base);
  d.setDate(d.getDate() + offset);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
};

export const date = (s: string) =>
  new Date(s + "T12:00").toLocaleDateString("en-US", { month: "short", day: "numeric" });

export const relative = (s: string) =>
  s === today() ? "Today" : s === today(-1) ? "Yesterday" : date(s);

export const uid = () => crypto.randomUUID().slice(0, 8);

export type Scan = {
  id: string;
  pid: string;
  name: string;
  image: string;
  date: string;
  condition: string;
  confidence: number;
  score: number;
  isRealPrediction?: boolean;
  provider?: string;
  assessmentStatus?: GeminiAssessmentStatus | string;
  isPlantLeaf?: boolean;
  predictionStatus?: PredictionStatus;
  diagnosisAvailable?: boolean;
  supportedCrops?: string[];
  predictedClass?: string;
  matchedKbClass?: string | null;
  plantName?: string;
  possibleSpecies?: string | null;
  cropType?: string | null;
  visibleSymptoms?: string[];
  possibleCondition?: string | null;
  diseaseName?: string;
  isHealthy?: boolean;
  certainty?: GeminiCertainty;
  explanation?: string;
  imageQualitySufficient?: boolean;
  qualityIssues?: string[];
  inconclusive?: boolean;
  retakeGuidance?: string | null;
  treatmentTextBlocked?: boolean;
  topK?: TopKPrediction[];
  uncertainty?: UncertaintyInfo;
  ood?: OodInfo;
  careGuidance?: CareGuidance;
  imageQuality?: ImageQualityInfo;
  inferenceTimeMs?: number;
  model?: ModelInfo;
};

export type Task = {
  id: string;
  pid: string;
  name: string;
  date: string;
  type: string;
  done: boolean;
  time: string;
};

export type UserPreferences = {
  location: string;
  units: string;
  language: string;
  zone: string;
  dark: boolean;
  compact: boolean;
  care: boolean;
  recovery: boolean;
  scan: boolean;
};

export type Data = {
  tasks: Task[];
  profile: UserPreferences;
  collapsed: boolean;
  read: boolean;
};

export const statuses = ["Healthy", "Needs Attention", "Critical", "Unscanned"];
export const status = (n: number) => (n < 0 ? 3 : n >= 80 ? 0 : n >= 50 ? 1 : 2);

export function emptyUserState(): Data {
  return {
    tasks: [],
    profile: {
      location: "",
      units: "Metric",
      language: "English (US)",
      zone: Intl.DateTimeFormat().resolvedOptions().timeZone,
      dark: false,
      compact: false,
      care: true,
      recovery: true,
      scan: true,
    },
    collapsed: false,
    read: true,
  };
}

const PREFS_KEY_PREFIX = "verdant-prefs:";

export function prefsKeyForUser(userId: string): string {
  return `${PREFS_KEY_PREFIX}${encodeURIComponent(userId)}`;
}

/**
 * Load only UI preferences and user-created browser reminders scoped to the
 * signed-in Google user ID. Never loads demo data, auth tokens, or backend
 * plant/scan/journey records from localStorage.
 */
export function loadUserState(userId: string | null): Data {
  const defaults = emptyUserState();
  if (!userId) return defaults;
  try {
    const raw = localStorage.getItem(prefsKeyForUser(userId));
    if (!raw) return defaults;
    const parsed = JSON.parse(raw) as Partial<Data>;
    const tasks = Array.isArray(parsed.tasks)
      ? parsed.tasks.filter(
          (t): t is Task =>
            Boolean(t) &&
            typeof t.id === "string" &&
            typeof t.name === "string" &&
            typeof t.date === "string" &&
            typeof t.time === "string" &&
            typeof t.type === "string" &&
            typeof t.done === "boolean" &&
            typeof t.pid === "string",
        )
      : [];
    const p: Partial<UserPreferences> =
      parsed.profile && typeof parsed.profile === "object" ? parsed.profile : {};
    return {
      tasks,
      profile: {
        location: typeof p.location === "string" ? p.location : defaults.profile.location,
        units: typeof p.units === "string" ? p.units : defaults.profile.units,
        language: typeof p.language === "string" ? p.language : defaults.profile.language,
        zone: typeof p.zone === "string" ? p.zone : defaults.profile.zone,
        dark: typeof p.dark === "boolean" ? p.dark : defaults.profile.dark,
        compact: typeof p.compact === "boolean" ? p.compact : defaults.profile.compact,
        care: typeof p.care === "boolean" ? p.care : defaults.profile.care,
        recovery: typeof p.recovery === "boolean" ? p.recovery : defaults.profile.recovery,
        scan: typeof p.scan === "boolean" ? p.scan : defaults.profile.scan,
      },
      collapsed: typeof parsed.collapsed === "boolean" ? parsed.collapsed : false,
      read: typeof parsed.read === "boolean" ? parsed.read : true,
    };
  } catch {
    return defaults;
  }
}

export function saveUserState(userId: string, data: Data): void {
  localStorage.setItem(prefsKeyForUser(userId), JSON.stringify(data));
}

export const go = (route: string) => {
  location.hash = route;
};

export const Context = createContext<{
  db: Data;
  update: (patch: Partial<Data>, message?: string) => void;
  route: string;
  id: string;
  draft?: Scan;
  setDraft: (s: Scan | undefined) => void;
  authUser: AuthUser | null;
  authLoading: boolean;
  setAuthUser: (u: AuthUser | null) => void;
  logout: () => Promise<void>;
  consumePostLoginRoute: () => string;
  rememberPostLoginRoute: (hash: string) => void;
}>(null!);

export const useApp = () => useContext(Context);

export const disclaimer =
  "Verdant AI provides AI-assisted visual plant-health assessments. Results are indicative and should not replace expert agricultural or horticultural advice.";

export async function photo(file?: File) {
  if (!file) return;
  try {
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type) || file.size > 10485760)
      throw Error();
    const b = await createImageBitmap(file);
    const canvas = document.createElement("canvas"),
      scale = Math.min(1, 820 / Math.max(b.width, b.height));
    canvas.width = b.width * scale;
    canvas.height = b.height * scale;
    canvas.getContext("2d")!.drawImage(b, 0, 0, canvas.width, canvas.height);
    b.close();
    return canvas.toDataURL("image/jpeg", 0.77);
  } catch {
    toast.error("Choose a valid JPEG, PNG or WebP image up to 10 MB.");
  }
}
