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
            <a className="btn" href="#register">
              Get started
            </a>
          </div>
        </div>
        <div className="hero split">
          <div>
            <h1>Every Plant Deserves a Healthier Future.</h1>
            <p>
              Meet your intelligent plant companion. Detect diseases, understand plant health, and
              guide every plant towards recovery with the power of AI.
            </p>
            <div className="row wrap">
              <a className="btn" href="#register">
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
              Healthy · 96%<small>Demo analysis</small>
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
                      "Upload a photograph of your plant.",
                      "Explore visible symptoms and potential problems.",
                      "Get personalized plant-care recommendations.",
                      "Track changes and monitor recovery over time.",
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
                    "Explore visual disease analysis, from discolored tissue to possible environmental causes.",
                    "Compare scans side by side. Follow a care plan, record actions and review visual scores over time.",
                    "See recent scans, health scores and care reminders together.",
                  ][i]
                }
              </p>
              <a href={["#scanner", "#journey/3", "#plants"][i]} className="link">
                Explore demo <ArrowRight />
              </a>
            </div>
          </section>
        ))}
        <section className="banner">
          <h1>Care for what’s already growing.</h1>
          <p>
            Thoughtful watering and timely intervention can reduce plant waste and unnecessary
            treatments.
          </p>
          <a href="#register" className="btn secondary">
            Create account
          </a>
        </section>
        <footer className="between wrap">
          <Brand />
          <a href="#help">Help & Support</a>
          <a href="#login">Sign in</a>© Verdant AI · Demo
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
        <Modal title="Demo terms" close={() => open(false)}>
          Data is stored on this device only. Use sample data. The demo does not perform AI
          diagnosis or create a secure account.
        </Modal>
      )}
    </div>
  );
}
