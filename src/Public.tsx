import Input from "./components/ui/input";
import { useState } from "react";
import { toast } from "sonner";
import { Eye, EyeOff, ArrowRight, ScanLine } from "lucide-react";
import { useApp, go } from "./store";
import { Brand, Modal } from "./UI";
export default function Public() {
  const { route, db, update } = useApp(),
    [visible, show] = useState(false),
    [sent, set] = useState(false),
    [terms, open] = useState(false),
    login = route === "login",
    forgot = route === "forgot";
  if (route === "home")
    return (
      <div className="public">
        <div className="between">
          <Brand />
          <div className="row">
            <a href="#login">Sign in</a>
            <a className="btn" href="#dashboard">
              Get started
            </a>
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
              <a className="btn" href="#scanner">
                Analyze Your Plant <ArrowRight />
              </a>
              <a href="#dashboard" className="btn secondary">
                Explore Platform
              </a>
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
              <a href={["#scanner", "#recovery", "#plants"][i]} className="link">
                {["Open AI Scanner", "Open Recovery Center", "Open My Plants"][i]} <ArrowRight />
              </a>
            </div>
          </section>
        ))}
        <section className="banner">
          <h1>Built for transparent, grounded plant screening.</h1>
          <p>
            VERDANT AI focuses on Tomato, Potato, and Bell Pepper leaves and clearly flags when an
            image is unsupported, uncertain, or needs in-person expert inspection.
          </p>
          <a href="#scanner" className="btn secondary">
            Open AI Scanner
          </a>
        </section>
        <footer className="between wrap">
          <Brand />
          <a href="#help">Help & Support</a>
          <a href="#login">Sign in</a>© Verdant AI · Plant Intelligence &amp; Recovery
        </footer>
      </div>
    );
  return (
    <div className="auth">
      <img src="/leaf2.webp" alt="" />
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const data = new FormData(e.currentTarget);
          if (forgot) return set(true);
          if (!login && data.get("password") !== data.get("confirm"))
            return toast.error("Passwords do not match");
          if (!login || data.get("remember"))
            update({
              profile: {
                ...db.profile,
                name: String(data.get("name") || db.profile.name),
                email: String(data.get("email")),
              },
            });
          go("dashboard");
        }}
      >
        <Brand />
        <h1>{login ? "Welcome back" : forgot ? "Reset password" : "Create account"}</h1>
        <small>Local demo only. Use sample credentials, not a real password.</small>
        {sent ? (
          <p>
            Reset preview complete. In a connected account, a reset link would arrive by email. No
            email was sent.
          </p>
        ) : (
          <>
            {forgot && <p>Enter the email associated with your account.</p>}
            {!login && !forgot && (
              <label>
                Full name
                <Input name="name" required pattern=".*\S.*" />
              </label>
            )}
            <label>
              Email
              <Input name="email" required type="email" />
            </label>
            {!forgot && (
              <>
                <label>
                  Password
                  <div className="row">
                    <Input
                      required
                      minLength={8}
                      placeholder="At least 8 characters"
                      type={visible ? "text" : "password"}
                      name="password"
                    />
                    <button
                      aria-label="Show or hide password"
                      type="button"
                      onClick={() => show(!visible)}
                    >
                      {visible ? <EyeOff /> : <Eye />}
                    </button>
                  </div>
                </label>
                {login ? (
                  <div className="between">
                    <label className="row">
                      <input type="checkbox" name="remember" />
                      Remember me
                    </label>
                    <a href="#forgot">Forgot password?</a>
                  </div>
                ) : (
                  <>
                    <label>
                      Confirm password
                      <Input required type={visible ? "text" : "password"} name="confirm" />
                    </label>
                    <label className="row">
                      <Input required type="checkbox" />I accept the{" "}
                      <button className="link" type="button" onClick={() => open(true)}>
                        terms and conditions
                      </button>
                    </label>
                  </>
                )}
              </>
            )}
            <button className="btn">
              {login ? "Sign in" : forgot ? "Send reset instructions" : "Create account"}
            </button>
            {login && (
              <button
                className="btn secondary"
                type="button"
                onClick={() => toast("Google sign-in is unavailable in demo mode.")}
              >
                Continue with Google
              </button>
            )}
          </>
        )}
        <a className="link" href={login ? "#register" : "#login"}>
          {login ? "Create account" : "Back to sign in"}
        </a>
      </form>
      {terms && (
        <Modal title="Local workspace notice" close={() => open(false)}>
          Profile and sign-in forms are local previews only and do not create a secure cloud
          account. Plant disease screening runs on the local FastAPI backend (EfficientNet-B0 with
          Relative Mahalanobis OOD screening) for 15 classes across Tomato, Potato, and Bell Pepper.
          Recovery journeys persist in local SQLite storage.
        </Modal>
      )}
    </div>
  );
}
