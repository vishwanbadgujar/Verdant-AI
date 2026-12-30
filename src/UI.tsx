import * as Dialog from "@radix-ui/react-dialog";
import { X, ChevronRight, ArrowRight, Leaf, Sprout } from "lucide-react";
import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type HTMLAttributeReferrerPolicy,
  type ReactNode,
} from "react";
import { useApp, status, statuses, photo } from "./store";
export function Brand() {
  return (
    <a className="brand" href="#home" title="Verdant AI home">
      <svg width="35" height="37" viewBox="0 0 36 38" fill="currentColor">
        <path d="M16 34C3 31 0 20 2 10c8 2 13 6 14 14L7 17l9 12z" />
        <path d="M19 33C14 14 20 7 34 2c2 16-2 27-13 30l8-20-10 15z" />
      </svg>
      <span>
        VERDANT <em>AI</em>
      </span>
    </a>
  );
}
export function Head({
  title,
  sub,
  children,
  parent,
}: {
  title: ReactNode;
  sub?: string;
  children?: ReactNode;
  parent?: [string, string];
}) {
  return (
    <>
      {parent && (
        <div className="row crumb">
          <a href="#dashboard">Dashboard</a>
          <ChevronRight />
          <a href={"#" + parent[1]}>{parent[0]}</a>
        </div>
      )}
      <div className="between pagehead">
        <div>
          <h1>{title}</h1>
          <p>{sub}</p>
        </div>
        <div className="row wrap">{children}</div>
      </div>
    </>
  );
}
export function Section({
  title,
  to,
  children,
  label = "View all",
}: {
  title: string;
  to?: string;
  children?: ReactNode;
  label?: string;
}) {
  return (
    <div className="between section">
      <h2>{title}</h2>
      {to ? (
        <a className="link" href={"#" + to}>
          {label}
          <ArrowRight />
        </a>
      ) : (
        children
      )}
    </div>
  );
}
export function Badge({ score }: { score: number }) {
  return <span className={"badge s" + status(score)}>{statuses[status(score)]}</span>;
}
export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="empty">
      <Leaf />
      {children}
    </div>
  );
}

/**
 * Reliable image component preserving layout classes/styles while showing a
 * subtle loading placeholder and a Leaf/Sprout fallback on load failure.
 * Keeps DOM structure flat when rendering <img> so existing CSS selectors
 * (.shot img, .compare img, .record img, .avatar) remain intact.
 */
export function SafeImage({
  src,
  alt = "",
  className = "",
  style,
  crossOrigin,
  referrerPolicy,
  loading,
  fallbackIcon = "leaf",
  fallbackLabel,
  iconSize,
}: {
  src?: string | null;
  alt?: string;
  className?: string;
  style?: CSSProperties;
  crossOrigin?: "anonymous" | "use-credentials" | "";
  referrerPolicy?: HTMLAttributeReferrerPolicy;
  loading?: "lazy" | "eager";
  fallbackIcon?: "leaf" | "sprout";
  fallbackLabel?: string;
  iconSize?: number;
}) {
  const cleanSrc = typeof src === "string" && src.trim() ? src.trim() : "";
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [state, setState] = useState<"loading" | "loaded" | "error">(
    cleanSrc ? "loading" : "error",
  );

  useEffect(() => {
    if (!cleanSrc) {
      setState("error");
      return;
    }
    const el = imgRef.current;
    if (el && el.complete) {
      setState(el.naturalWidth > 0 ? "loaded" : "error");
      return;
    }
    setState("loading");
  }, [cleanSrc]);

  if (!cleanSrc || state === "error") {
    const FallbackIcon = fallbackIcon === "sprout" ? Sprout : Leaf;
    const isThumb = className.includes("thumb") || className.includes("avatar");
    const size = iconSize ?? (isThumb ? 18 : 30);
    return (
      <span
        className={`${className} safe-img-fallback`.trim()}
        style={style}
        role="img"
        aria-label={alt || fallbackLabel || "Image unavailable"}
        title={fallbackLabel || alt || "Image unavailable"}
      >
        <FallbackIcon size={size} aria-hidden="true" />
        {fallbackLabel && !isThumb && <small>{fallbackLabel}</small>}
      </span>
    );
  }

  return (
    <img
      ref={imgRef}
      src={cleanSrc}
      alt={alt}
      className={`${className}${state === "loading" ? " safe-img-loading" : ""}`.trim()}
      style={style}
      crossOrigin={crossOrigin}
      referrerPolicy={referrerPolicy}
      loading={loading}
      decoding="async"
      onLoad={() => setState("loaded")}
      onError={() => setState("error")}
    />
  );
}
export function Modal({
  title,
  close,
  children,
}: {
  title: string;
  close: () => void;
  children: ReactNode;
}) {
  return (
    <Dialog.Root open onOpenChange={(v) => !v && close()}>
      <Dialog.Portal container={document.querySelector("#root>div")}>
        <Dialog.Overlay className="overlay" />
        <Dialog.Content aria-describedby={undefined} className="modal panel">
          <div className="between section">
            <Dialog.Title>{title}</Dialog.Title>
            <Dialog.Close aria-label="Close">
              <X />
            </Dialog.Close>
          </div>
          {children}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
export function Upload({
  onPhoto,
  label = "Upload image",
  camera = false,
}: {
  onPhoto: (url: string, file: File) => void;
  label?: ReactNode;
  camera?: boolean;
}) {
  return (
    <label className="btn secondary upload">
      {label}
      <input
        type="file"
        accept="image/jpeg,image/png,image/webp"
        capture={camera ? "environment" : undefined}
        onChange={async (e) => {
          const file = e.target.files?.[0];
          e.target.value = "";
          const url = await photo(file);
          if (url && file) onPhoto(url, file);
        }}
      />
    </label>
  );
}
export function Filter({ value, set }: { value: string; set: (s: string) => void }) {
  return (
    <select aria-label="Filter health status" value={value} onChange={(e) => set(e.target.value)}>
      <option value="">All statuses</option>
      {statuses.map((s, i) => (
        <option key={s} value={i}>
          {s}
        </option>
      ))}
    </select>
  );
}
export function Demo() {
  return <div className="notice">Demonstration data · Simulated results, not an AI diagnosis.</div>;
}
