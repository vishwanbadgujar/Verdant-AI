import Input from "./components/ui/input";
import { useState } from "react";
import { toast } from "sonner";
import { useApp, disclaimer, seed } from "./store";
import { Head, Modal, Upload, Empty } from "./UI";
const faq = [
  [
    "How do I scan plants?",
    "Open AI Scanner. Choose a well-lit JPEG, PNG or WebP under 10 MB, select a plant and demo scenario, then analyze. Save the report to keep it in History.",
  ],
  [
    "Understanding diagnosis reports",
    "Confidence describes model certainty, not severity. All scores here are illustrative. Check your plant in person before treating.",
  ],
  [
    "Recovery tracking guide",
    "Start tracking from a report. Log care, then add a follow-up photo using similar lighting and framing. Move the slider to compare photos.",
  ],
  [
    "Where are my photos stored?",
    "Demo records are stored only in this browser. Clearing site data removes them. Use Settings to export a backup.",
  ],
  [
    "How do I change a reminder?",
    "Select the date in Care Calendar and click the task name to edit or delete it.",
  ],
];
export default function Account() {
  const { route, db, update } = useApp(),
    [p, set] = useState(db.profile),
    [modal, open] = useState(""),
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
              <Input type="email" required defaultValue={p.email} />
            </label>
            <label>
              Message
              <textarea required rows={5} />
            </label>
            <button className="btn">Preview submission</button>
            {sent && (
              <p role="status">Form validated. Support delivery is unavailable in this demo.</p>
            )}
          </form>
        </div>
        <p className="notice">{disclaimer}</p>
      </>
    );
  }
  return (
    <>
      <Head title="Settings" sub="Manage your local demo profile and preferences." />
      <form
        onSubmit={(e) => {
          e.preventDefault();
          update({ profile: p }, "Preferences saved");
        }}
      >
        <div className="split">
          <section className="panel stack">
            <h2>Profile</h2>
            <div className="row">
              <img className="avatar" src={p.image} />
              <Upload label="Change photo" onPhoto={(image) => set({ ...p, image })} />
            </div>
            {(["name", "email", "location"] as const).map((k) => (
              <label className="capitalize" key={k}>
                {k}
                <Input
                  required={k !== "location"}
                  type={k === "email" ? "email" : "text"}
                  value={p[k]}
                  onChange={(e) => set({ ...p, [k]: e.target.value })}
                />
              </label>
            ))}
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
            <small>Regional preferences are saved for future use.</small>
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
        <h2>Privacy & security</h2>
        <p>Personal account · {db.profile.email} · Browser storage only</p>
        <div className="row wrap">
          <button onClick={() => open("Change password")}>Change password</button>
          <a
            className="link"
            download="verdant.json"
            href={"data:application/json;charset=utf-8," + encodeURIComponent(JSON.stringify(db))}
          >
            Export data
          </a>
          <button className="danger" onClick={() => open("Reset demo data")}>
            Reset demo data
          </button>
        </div>
      </div>
      {modal && (
        <Modal title={modal} close={() => open("")}>
          {modal === "Change password" ? (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                const data = new FormData(e.currentTarget);
                if (data.get("password") !== data.get("confirm"))
                  return toast.error("Passwords do not match");
                open("");
                toast("Validated only. No password stored.");
              }}
            >
              <small>Demo only. Do not enter real passwords.</small>
              {["Current password", "New password", "Confirm password"].map((n, i) => (
                <label key={n}>
                  {n}
                  <Input
                    type="password"
                    required
                    minLength={8}
                    name={["current", "password", "confirm"][i]}
                  />
                </label>
              ))}
              <button className="btn">Validate change</button>
            </form>
          ) : (
            <>
              <p>Replace all local changes and photos with sample records?</p>
              <button
                className="btn mt-4"
                onClick={() => {
                  const data = seed();
                  set(data.profile);
                  update(data, "Demo restored");
                  open("");
                }}
              >
                Reset all data
              </button>
            </>
          )}
        </Modal>
      )}
    </>
  );
}
