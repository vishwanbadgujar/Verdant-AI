import Input from "./components/ui/input";
import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { ArrowRight, ScanLine, LoaderCircle, TriangleAlert } from "lucide-react";
import { useApp, go } from "./store";
import { ApiError, getAuthConfig, signInWithGoogle } from "./api";
import { Brand, Modal } from "./UI";

declare global {
  interface Window {
    google?: {
      accounts?: {
        id?: {
          initialize: (options: {
            client_id: string;
            callback: (response: { credential?: string }) => void;
            ux_mode?: "popup" | "redirect";
            auto_select?: boolean;
          }) => void;
          renderButton: (
            parent: HTMLElement,
            options: {
              theme?: "outline" | "filled_blue" | "filled_black";
              size?: "large" | "medium" | "small";
              text?: "signin_with" | "signup_with" | "continue_with" | "signin";
              shape?: "rectangular" | "pill" | "circle" | "square";
              width?: number;
            },
          ) => void;
        };
      };
    };
  }
}

const GIS_SCRIPT_SRC = "https://accounts.google.com/gsi/client";
let gisLoadPromise: Promise<void> | null = null;

function loadGoogleIdentityScript(): Promise<void> {
  if (window.google?.accounts?.id) return Promise.resolve();
  if (gisLoadPromise) return gisLoadPromise;
  gisLoadPromise = new Promise<void>((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>(`script[src="${GIS_SCRIPT_SRC}"]`);
    if (existing) {
      existing.addEventListener("load", () => resolve(), { once: true });
      existing.addEventListener("error", () => {
        gisLoadPromise = null;
        reject(new Error("Could not load Google Sign-In script."));
      }, { once: true });
      return;
    }
    const script = document.createElement("script");
    script.src = GIS_SCRIPT_SRC;
    script.async = true;
    script.defer = true;
    script.onload = () => resolve();
    script.onerror = () => {
      gisLoadPromise = null;
      reject(new Error("Could not load Google Sign-In script."));
    };
    document.head.appendChild(script);
  });
  return gisLoadPromise;
}

function GoogleSignInControl({
  mode,
  onSignedIn,
}: {
  mode: "signin" | "signup";
  onSignedIn: () => void;
}) {
  const { setAuthUser } = useApp();
  const buttonRef = useRef<HTMLDivElement | null>(null);
  const [clientId, setClientId] = useState<string>(
    () => (import.meta.env.VITE_GOOGLE_CLIENT_ID as string | undefined)?.trim() || "",
  );
  const [loadingConfig, setLoadingConfig] = useState<boolean>(!clientId);
  const [signingIn, setSigningIn] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (clientId) {
      setLoadingConfig(false);
      return;
    }
    const ctrl = new AbortController();
    getAuthConfig(undefined, ctrl.signal)
      .then((cfg) => {
        if (ctrl.signal.aborted) return;
        if (cfg.google_enabled && cfg.google_client_id) {
          setClientId(cfg.google_client_id);
        } else {
          setError("Google Sign-In is not configured on the backend (GOOGLE_CLIENT_ID missing).");
        }
        setLoadingConfig(false);
      })
      .catch((err) => {
        if (ctrl.signal.aborted) return;
        setError(
          err instanceof ApiError
            ? err.message
            : "Could not reach the authentication server. Please try again.",
        );
        setLoadingConfig(false);
      });
    return () => ctrl.abort();
  }, [clientId]);

  useEffect(() => {
    if (!clientId) return;
    let cancelled = false;
    setError(null);

    loadGoogleIdentityScript()
      .then(() => {
        if (cancelled) return;
        const gsi = window.google?.accounts?.id;
        const container = buttonRef.current;
        if (!gsi || !container) {
          setError("Google Sign-In failed to initialize. Refresh the page and try again.");
          return;
        }
        container.innerHTML = "";
        gsi.initialize({
          client_id: clientId,
          ux_mode: "popup",
          auto_select: false,
          callback: async (response) => {
            const credential = response?.credential?.trim();
            if (!credential) {
              setError("Google did not return a sign-in token. Please try again.");
              return;
            }
            setError(null);
            setSigningIn(true);
            try {
              const user = await signInWithGoogle(credential);
              setAuthUser(user);
              toast.success(`Signed in as ${user.name}`);
              onSignedIn();
            } catch (err) {
              setError(
                err instanceof ApiError
                  ? err.message
                  : "Google sign-in verification failed. Please try again.",
              );
            } finally {
              setSigningIn(false);
            }
          },
        });
        gsi.renderButton(container, {
          theme: "outline",
          size: "large",
          text: mode === "signup" ? "signup_with" : "continue_with",
          shape: "rectangular",
          width: 300,
        });
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Could not load Google Sign-In.");
      });

    return () => {
      cancelled = true;
    };
  }, [clientId, mode, onSignedIn, setAuthUser]);

  return (
    <div className="stack" style={{ gap: 10 }}>
      {loadingConfig && (
        <div className="row" role="status" style={{ gap: 8 }}>
          <LoaderCircle size={16} className="animate-spin" />
          <small>Loading Google Sign-In…</small>
        </div>
      )}
      {signingIn && (
        <div className="row" role="status" style={{ gap: 8 }}>
          <LoaderCircle size={16} className="animate-spin" />
          <small>Verifying Google sign-in with backend…</small>
        </div>
      )}
      <div
        ref={buttonRef}
        style={{
          minHeight: 44,
          display: "flex",
          justifyContent: "center",
          opacity: signingIn ? 0.6 : 1,
          pointerEvents: signingIn ? "none" : "auto",
        }}
      />
      {error && (
        <div className="notice row" role="alert" style={{ marginBottom: 0 }}>
          <TriangleAlert size={16} />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}

export default function Public() {
  const { route, authUser, authLoading, consumePostLoginRoute, rememberPostLoginRoute } = useApp();
  const [terms, open] = useState(false);
  const login = route === "login";
  const forgot = route === "forgot";

  useEffect(() => {
    if (!authLoading && authUser && (login || route === "register")) {
      go(consumePostLoginRoute());
    }
  }, [authLoading, authUser, login, route, consumePostLoginRoute]);

  function openProtected(target: string) {
    if (authUser) {
      go(target);
      return;
    }
    rememberPostLoginRoute(target);
    go("login");
  }

  if (route === "home")
    return (
      <div className="public">
        <div className="between">
          <Brand />
          <div className="row">
            {authUser ? (
              <a className="btn" href="#dashboard">
                Open Dashboard <ArrowRight />
              </a>
            ) : (
              <>
                <a href="#login">Sign in</a>
                <a className="btn" href="#login">
                  Get started
                </a>
              </>
            )}
          </div>
        </div>
        <div className="hero split">
          <div>
            <h1>Every Plant Deserves a Healthier Future.</h1>
            <p>
              Upload any clear plant leaf photo for Gemini Vision visual symptom assessment, review
              verified agricultural care guidance where available, and track visual recovery over
              time.
            </p>
            <div className="row wrap">
              <button type="button" className="btn" onClick={() => openProtected("scanner")}>
                Analyze Your Plant <ArrowRight />
              </button>
              <button
                type="button"
                className="btn secondary"
                onClick={() => openProtected("dashboard")}
              >
                Explore Platform
              </button>
            </div>
          </div>
          <div className="visual">
            <img src="/leaf2.webp" alt="Tomato leaf" />
            <div>
              <ScanLine />
              Any plant leaf photo<small>Gemini Vision · Verified Care KB</small>
            </div>
          </div>
        </div>
        <section className="blockspace">
          <h1>Plant intelligence you can check.</h1>
          <p>See the signs behind each assessment and follow changes over time.</p>
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4 mt-8">
            {["Scan", "Diagnose", "Recover", "Monitor"].map((n, i) => (
              <div className="panel" key={n}>
                <h2>
                  0{i + 1} — {n}
                </h2>
                <p>
                  {
                    [
                      "Upload a clear photograph of any plant leaf (JPEG, PNG, or WebP, up to 10 MB).",
                      "Run Gemini Vision visual inspection with strict JSON validation, quality checks, and qualitative certainty.",
                      "Review server-gated care guidance grounded in verified agricultural sources when a verified entry matches.",
                      "Save plant profiles, log follow-up leaf photos, and compare visual progression metrics over time.",
                    ][i]
                  }
                </p>
              </div>
            ))}
          </div>
        </section>
        {[
          "AI plant diagnostics",
          "Plant Recovery Intelligence",
          "A health history for every plant",
        ].map((n, i) => (
          <section key={n} className="split showcase">
            <img src={["/leaf0.webp", "/leaf1.webp", "/p0.webp"][i]} alt="Plant preview" />
            <div>
              <h1>{n}</h1>
              <p>
                {
                  [
                    "Assess visible leaf symptoms across plant species using Gemini Vision with qualitative certainty (high, medium, or low). Non-plant, poor-quality, and ambiguous images fail closed instead of forcing a diagnosis.",
                    "Attach eligible disease scans to saved plant profiles, add care notes, and compare same-leaf follow-up photos with conservative OpenCV visual metrics.",
                    "Manage saved plant profiles, review scan verification status, and keep follow-up reminders organized.",
                  ][i]
                }
              </p>
              <button
                type="button"
                className="link"
                onClick={() => openProtected(["scanner", "recovery", "plants"][i])}
              >
                {["Open AI Scanner", "Open Recovery Center", "Open My Plants"][i]} <ArrowRight />
              </button>
            </div>
          </section>
        ))}
        <section className="banner">
          <h1>Built for smarter, more transparent plant health screening.</h1>
          <p style={{ marginBottom: 12 }}>
            VERDANT AI uses AI-powered visual analysis to help identify potential plant health
            issues, communicate uncertainty, and guide users towards informed next steps.
          </p>
          <p>
            Detailed, curated care guidance is currently available for Tomato, Potato, and Bell
            Pepper, with clear indications when a diagnosis requires further inspection.
          </p>
          <button
            type="button"
            className="btn secondary"
            onClick={() => openProtected("scanner")}
          >
            Open AI Scanner
          </button>
        </section>
        <footer className="between wrap">
          <Brand />
          <a href="#help">Help & Support</a>
          <a href={authUser ? "#dashboard" : "#login"}>
            {authUser ? "Dashboard" : "Sign in"}
          </a>
          © Verdant AI · Plant Intelligence &amp; Recovery
        </footer>
      </div>
    );

  return (
    <div className="auth">
      <img src="/leaf2.webp" alt="" />
      <form
        onSubmit={(e) => {
          e.preventDefault();
          toast("Password sign-in is not enabled. Please continue with Google.");
        }}
      >
        <Brand />
        <h1>{login ? "Sign in to Verdant AI" : forgot ? "Reset password" : "Create your account"}</h1>
        <small>
          {forgot
            ? "Accounts use Google Sign-In. Manage password recovery through your Google Account."
            : "Sign in securely with your Google account. Each account has isolated plants, scans, and recovery journeys."}
        </small>

        {!forgot && (
          <GoogleSignInControl
            mode={login ? "signin" : "signup"}
            onSignedIn={() => go(consumePostLoginRoute())}
          />
        )}

        {!forgot && (
          <>
            <div className="inset stack" style={{ gap: 6 }}>
              <small>Email &amp; password sign-in is disabled to prevent unverified access.</small>
              <Input type="email" placeholder="Email (Google Sign-In only)" disabled />
            </div>
            <button className="link" type="button" onClick={() => open(true)}>
              Privacy &amp; terms notice
            </button>
          </>
        )}

        <div className="between wrap" style={{ gap: 8 }}>
          <a className="link" href={login ? "#register" : "#login"}>
            {login ? "Create account" : "Back to sign in"}
          </a>
          <a className="link" href="#home">
            Back to home
          </a>
        </div>
      </form>
      {terms && (
        <Modal title="Privacy & workspace notice" close={() => open(false)}>
          Authentication uses Google Identity Services verified on the Verdant AI backend with an
          HttpOnly session cookie. Uploaded leaf images are sent to the Google Gemini Developer API
          for visual assessment (store=False). Curated care guidance covers 15 verified Tomato,
          Potato, and Bell Pepper classes only. Plant profiles and recovery journeys are isolated per
          signed-in user account.
        </Modal>
      )}
    </div>
  );
}
