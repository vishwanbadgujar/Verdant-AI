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
export type Plant = {
  id: string;
  name: string;
  species: string;
  image: string;
  location: string;
  added: string;
  notes: string;
  score: number;
  scanned: string;
};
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
export type Entry = { date: string; image: string; score: number; note: string };
export type Journey = {
  id: string;
  pid: string;
  name: string;
  condition: string;
  entries: Entry[];
  done: boolean;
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
export const statuses = ["Healthy", "Needs Attention", "Critical", "Unscanned"];
export const status = (n: number) => (n < 0 ? 3 : n >= 80 ? 0 : n >= 50 ? 1 : 2);
export function seed() {
  const plants: Plant[] = [
    "Monstera Deliciosa",
    "Snake Plant",
    "Peace Lily",
    "Tomato Plant",
    "Money Plant",
    "Aloe Vera",
    "Fiddle Leaf Fig",
    "Boston Fern",
    "Rubber Plant",
    "Basil",
    "Spider Plant",
    "Calathea",
  ].map((name, i) => ({
    id: String(i),
    name,
    image: `/p${i}.webp`,
    species: [
      "Monstera deliciosa",
      "Dracaena trifasciata",
      "Spathiphyllum wallisii",
      "Solanum lycopersicum",
      "Epipremnum aureum",
      "Aloe barbadensis",
      "Ficus lyrata",
      "Nephrolepis exaltata",
      "Ficus elastica",
      "Ocimum basilicum",
      "Chlorophytum comosum",
      "Goeppertia orbifolia",
    ][i],
    score: [96, 92, 68, 72, 95, 89, 93, 62, 97, 38, 90, 87][i],
    scanned: today(-[0, 2, 1, 0, 3, 4, 4, 5, 6, 7, 8, 9][i]),
    location: i % 2 ? "Balcony" : "Living room",
    notes: "",
    added: today(-45 - i),
  }));
  const scans: Scan[] = Array.from({ length: 24 }, (_, i) => {
    const p = plants[i % 12],
      old = i >= 12;
    return {
      pid: p.id,
      id: `VA-${3204 - i}`,
      name: p.name,
      image: i === 15 ? "/leaf0.webp" : p.image,
      date: old ? today(-10 - (i % 12)) : p.scanned,
      condition:
        (
          { 2: "Leaf spot", 3: "Early Blight", 7: "Dry tips", 9: "Leaf wilt" } as Record<
            number,
            string
          >
        )[i % 12] || "Healthy",
      confidence: 97 - (i % 7),
      score: old ? p.score - 8 : p.score,
    };
  }).sort((a, b) => b.date.localeCompare(a.date));
  const tasks: Task[] = [
    "Water Monstera",
    "Check Peace Lily leaves",
    "Review Tomato Plant recovery",
    "Inspect Snake Plant soil",
    "Water Aloe Vera",
    "Scan Boston Fern",
    "Water Money Plant",
  ].map((name, i) => ({
    name,
    id: String(i),
    pid: String([0, 2, 3, 1, 5, 7, 4][i]),
    type: [
      "Watering",
      "Inspection",
      "Follow-up",
      "Inspection",
      "Watering",
      "Follow-up",
      "Watering",
    ][i],
    date: today([0, 0, 1, 2, 3, 5, 8][i]),
    time: ["09:00", "14:00", "10:00", "11:00", "08:00", "09:30", "08:30"][i],
    done: false,
  }));
  const journeys: Journey[] = [3, 2, 9, 1].map((n, i) => {
    const p = plants[n];
    return {
      id: p.id,
      pid: p.id,
      name: p.name,
      condition: n === 1 ? "Dry tips" : scans.find((s) => s.pid === p.id)!.condition,
      done: i === 3,
      entries: [i === 2 ? 55 : 35, 48, 56, p.score].map((score, k) => ({
        date: today(k * 2 - 6, new Date(p.scanned + "T12:00")),
        score,
        image: n === 3 ? (k < 2 ? "/leaf0.webp" : "/leaf1.webp") : p.image,
        note: ["Initial scan", "Care plan started", "Follow-up scan", "Latest comparison"][k],
      })),
    };
  });
  return {
    plants,
    scans,
    tasks,
    journeys,
    profile: {
      name: "Alex Morgan",
      email: "alex@example.com",
      image: "/avatar.jpg",
      location: "Portland, OR",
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
    read: false,
  };
}
export type Data = ReturnType<typeof seed>;
export const key = "verdant-v1";
export function load(): Data {
  try {
    return JSON.parse(localStorage.getItem(key) || "null") || seed();
  } catch {
    return seed();
  }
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
  setDraft: (s: Scan) => void;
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
