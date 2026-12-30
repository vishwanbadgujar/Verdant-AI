import Input from "./components/ui/input";
import { useState } from "react";
import { LogOut, Sprout } from "lucide-react";
import { useApp, disclaimer } from "./store";
import { Head, Empty, SafeImage } from "./UI";

const faq = [
  [
    "How do I scan plants?",
    "Sign in with Google, open AI Scanner, upload a well-lit JPEG, PNG, or WebP leaf photo under 10 MB, optionally link a saved plant profile, and run analysis. Images are analyzed by Gemini Vision on the backend; non-plant and low-quality photos are safely rejected or flagged.",
  ],
  [
    "Understanding diagnosis reports",
    "Gemini Vision reports qualitative certainty (High, Medium, or Low) instead of invented confidence percentages. Care guidance is shown only when a verified entry exists in the curated agricultural knowledge base — Gemini is never allowed to invent chemical prescriptions or dosages. Inspect your plant in person before acting.",
  ],
  [
    "Recovery tracking guide",
    "Start a persistent recovery journey from an eligible disease scan linked to a saved plant profile. Log care notes and add follow-up photos of the same leaf under similar lighting and framing to inspect conservative OpenCV visual metrics.",
  ],
  [
    "Where is my data stored?",
    "Your saved plants, scans, recovery journeys, care notes, and uploaded leaf images are stored on the backend server isolated to your Google account. UI preferences and optional calendar reminders stay in your browser scoped to your signed-in account.",
  ],
  [
    "How do I change a reminder?",
    "Select the date in Care Calendar and click the task name to edit or delete it.",
  ],
];

export default function Account() {
  const { route, db, update, authUser, logout } = useApp(),
    [p, set] = useState(db.profile),
    [q, search] = useState(""),
    [sent, send] = useState(false);

  if (route === "help") {
    const list = faq.filter((a) => a.join(" ").toLowerCase().includes(q.toLowerCase()));
    return (
      <>
        <Head title="Help & Support" sub="Guides for your green space" />
        <div className="split">
          <section className="panel">
            <Input
              type="search"
              placeholder="Search FAQs"
              onChange={(e) => search(e.target.value)}
            />
            {list.map(([n, a]) => (
              <details key={n}>
                <summary>{n}</summary>
                <p>{a}</p>
              </details>
            ))}
            {!list.length && <Empty>No matching guides</Empty>}
          </section>
          <form
            className="panel"
            onSubmit={(e) => {
              e.preventDefault();
              send(true);
            }}
          >
            <h2>Contact support</h2>
            <label>
              Email
              <Input type="email" required defaultValue={authUser?.email || ""} />
            </label>
            <label>
              Message
              <textarea required rows={5} />
            </label>
            <button className="btn">Preview submission</button>
            {sent && (
              <p role="status">
                Form validated. Email delivery is not connected on this deployment.
              </p>
            )}
          </form>
        </div>
        <p className="notice">{disclaimer}</p>
      </>
    );
  }

  return (
    <>
      <Head
        title="Settings"
        sub="Manage your Google account session and workspace preferences."
      />
      <form
        onSubmit={(e) => {
          e.preventDefault();
          update({ profile: p }, "Preferences saved");
        }}
      >
        <div className="split">
          <section className="panel stack">
            <h2>Google Account</h2>
            <div className="row" style={{ gap: 12 }}>
              {authUser?.picture ? (
                <SafeImage
                  className="avatar"
                  src={authUser.picture}
                  alt={authUser.name}
                  referrerPolicy="no-referrer"
                  fallbackIcon="sprout"
                />
              ) : (
                <span className="icon">
                  <Sprout size={20} />
                </span>
              )}
              <div className="stack" style={{ gap: 2 }}>
                <strong>{authUser?.name || "Signed-in User"}</strong>
                <small>{authUser?.email || ""}</small>
              </div>
            </div>
            <label>
              Location (optional)
              <Input
                type="text"
                placeholder="City, region or growing zone"
                value={p.location}
                onChange={(e) => set({ ...p, location: e.target.value })}
              />
            </label>
            <small>
              Name, email, and profile picture are managed directly by your Google Account.
            </small>
          </section>
          <section className="panel stack">
            <h2>Preferences</h2>
            {(["units", "language", "zone"] as const).map((k, i) => (
              <label key={k}>
                {["Units", "Language", "Time zone"][i]}
                <select value={p[k]} onChange={(e) => set({ ...p, [k]: e.target.value })}>
                  {[
                    ["Metric", "Imperial"],
                    ["English (US)", "English (UK)"],
                    Array.from(new Set([p.zone, "UTC", ...Intl.supportedValuesOf("timeZone")])),
                  ][i].map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              </label>
            ))}
            <small>Regional preferences are saved per account in this browser.</small>
          </section>
          {[
            ["care", "recovery", "scan"],
            ["dark", "compact"],
          ].map((keys, i) => (
            <section className="panel stack" key={i}>
              <h2>{i ? "Appearance" : "Notifications"}</h2>
              {keys.map((k, n) => (
                <label className="between" key={k}>
                  {
                    (i
                      ? ["Dark forest theme", "Compact spacing"]
                      : ["Plant-care reminders", "Recovery updates", "Scan notifications"]
                    )[n]
                  }
                  <input
                    type="checkbox"
                    checked={Boolean(p[k as keyof typeof p])}
                    onChange={(e) => {
                      const next = { ...p, [k]: e.target.checked };
                      set(next);
                      if (i) update({ profile: { ...db.profile, [k]: e.target.checked } });
                    }}
                  />
                </label>
              ))}
            </section>
          ))}
        </div>
        <button className="btn self-start">Save changes</button>
      </form>
      <div className="panel stack blockspace">
        <h2>Session &amp; data isolation</h2>
        <p>
          Signed in as <strong>{authUser?.email || "your Google account"}</strong>. Your plants,
          scans, and recovery journeys are stored securely on the backend isolated to your account.
        </p>
        <div className="row wrap">
          <button type="button" className="btn secondary" onClick={() => void logout()}>
            <LogOut size={16} />
            Sign out
          </button>
        </div>
      </div>
    </>
  );
}
