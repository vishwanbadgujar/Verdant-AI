import { useState } from "react";
import { ArrowRight, ArrowLeftRight, Plus, ScanLine, TrendingUp, HeartPulse } from "lucide-react";
import {
  AreaChart,
  Area,
  ResponsiveContainer,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import { useApp, type Journey, date, today, relative, statuses, status, uid } from "./store";
import { Head, Demo, Modal, Upload, Empty, Section } from "./UI";
const delta = (j: Journey) => j.entries.at(-1)!.score - j.entries[0].score;
const state = (j: Journey) =>
  j.done ? "Completed" : delta(j) > 0 ? "Improving" : delta(j) < 0 ? "Inspect again" : "Monitoring";
export default function Recovery() {
  const { db, route, id } = useApp(),
    [filter, set] = useState("All");
  if (route === "journey") {
    const journey = db.journeys.find((j) => j.id === id);
    return journey ? (
      <Detail j={journey} />
    ) : (
      <Empty>
        <a href="#recovery">Back to Recovery Center</a>
      </Empty>
    );
  }
  const list = db.journeys.filter(
    (j) => filter === "All" || (filter === "Monitoring" ? !j.done : state(j) === filter),
  );
  return (
    <>
      <Head title="Recovery Center" sub="Recovery isn't a moment. It's a journey.">
        <a className="btn" href="#history">
          <Plus />
          Start from a report
        </a>
      </Head>
      <div className="banner">
        <HeartPulse size={36} />
        <h2>Recovery overview</h2>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          {["Monitoring", "Completed", "Improving", "Inspect again"].map((n) => (
            <button
              className={filter === n ? "selected" : ""}
              key={n}
              onClick={() => set(n === filter ? "All" : n)}
            >
              <b>
                {db.journeys.filter((j) => (n === "Monitoring" ? !j.done : state(j) === n)).length}
              </b>
              {n}
            </button>
          ))}
        </div>
      </div>
      <Demo />
      <Section title={filter === "All" ? "Recovery journeys" : filter}>
        {filter !== "All" && <button onClick={() => set("All")}>Show all</button>}
      </Section>
      <div className="cards">
        {list.map((j) => {
          const last = j.entries.at(-1)!;
          return (
            <a className="panel journey" href={"#journey/" + j.id} key={j.id}>
              <img className="feature" src={last.image} alt={j.name} />
              <div className="between">
                <h2>{j.name}</h2>
                <strong>{last.score}/100</strong>
              </div>
              <p>
                {j.condition} → {statuses[status(last.score)]}
              </p>
              <progress value={last.score} max="100" />
              <small>
                {state(j)} · Updated {relative(last.date)}
              </small>
              <span className="link">
                View journey <ArrowRight />
              </span>
            </a>
          );
        })}
      </div>
      {!list.length && <Empty>Start tracking a plant from a diagnosis report.</Empty>}
    </>
  );
}
function Detail({ j }: { j: Journey }) {
  const { db, update } = useApp(),
    [side, toggle] = useState(false),
    [pos, move] = useState(50),
    [modal, show] = useState(""),
    [image, set] = useState(""),
    [note, text] = useState("");
  const first = j.entries[0],
    last = j.entries.at(-1)!,
    diff = delta(j),
    [score, rate] = useState(last.score);
  function close() {
    show("");
    set("");
    text("");
  }
  function save(next: Journey, follow = false) {
    const latest = next.entries.at(-1)!;
    update(
      {
        journeys: db.journeys.map((x) => (x.id === j.id ? next : x)),
        ...(follow
          ? {
              plants: db.plants.map((p) =>
                p.id === j.pid ? { ...p, score: latest.score, scanned: today() } : p,
              ),
              read: false,
            }
          : {}),
      },
      "Journey updated",
    );
    close();
  }
  return (
    <>
      <Head
        title={j.name}
        sub={`${j.condition} · ${state(j)}`}
        parent={["Recovery Center", "recovery"]}
      >
        {!j.done && (
          <>
            <button className="btn secondary" onClick={() => show("Log care")}>
              Log care
            </button>
            <button className="btn" onClick={() => show("Add follow-up scan")}>
              <ScanLine />
              Add follow-up scan
            </button>
          </>
        )}
      </Head>
      <Demo />
      <div className="split">
        <section className="panel">
          <Section title="Visual comparison">
            <button className="link" onClick={() => toggle(!side)}>
              <ArrowLeftRight />
              {side ? "Slider" : "Side by side"}
            </button>
          </Section>
          <div className={"compare " + (side ? "side" : "")}>
            <img src={first.image} alt="Initial scan" />
            <img
              src={last.image}
              alt="Latest scan"
              style={side ? {} : { clipPath: `inset(0 0 0 ${pos}%)` }}
            />
            {!side && (
              <>
                <span style={{ left: pos + "%" }}>
                  <ArrowLeftRight />
                </span>
                <input
                  type="range"
                  aria-label="Compare images"
                  value={pos}
                  onChange={(e) => move(+e.target.value)}
                />
              </>
            )}
          </div>
          <div className="between mt-3">
            <small>Initial · {date(first.date)}</small>
            <small>Latest · {date(last.date)}</small>
          </div>
        </section>
        <section className="panel stack">
          <h2>Visual condition</h2>
          <div className="row">
            <h1>{last.score}/100</h1>
            <strong>
              {diff > 0 ? "+" : ""}
              {diff} points
            </strong>
          </div>
          <ResponsiveContainer width="100%" height={228}>
            <AreaChart data={j.entries.map((e) => ({ ...e, label: date(e.date) }))}>
              <defs>
                <linearGradient id="area" x2="0" y2="1">
                  <stop stopColor="#21865a" stopOpacity=".45" />
                  <stop offset="1" stopColor="#21865a" stopOpacity="0" />
                </linearGradient>
              </defs>
              <CartesianGrid vertical={false} strokeDasharray="4 5" />
              <XAxis dataKey="label" fontSize={12} />
              <YAxis width={30} fontSize={12} domain={[0, 100]} />
              <Tooltip contentStyle={{ color: "#123d2b" }} />
              <Area
                type="monotone"
                stroke="#21865a"
                strokeWidth={3}
                fill="url(#area)"
                dataKey="score"
                dot={{ r: 5 }}
              />
            </AreaChart>
          </ResponsiveContainer>
        </section>
      </div>
      <section className="inset blockspace">
        <h2>Recovery insights</h2>
        <p>
          {diff > 0
            ? "The latest visual score suggests less visible damage than at the first scan."
            : diff < 0
              ? "The latest score is lower. Inspect new growth and review your care plan."
              : "Add another scan to track changes."}{" "}
          These illustrative scores and visible changes do not independently prove biological
          recovery.
        </p>
      </section>
      <section className="panel">
        <Section title="Journey timeline">
          <button className="link" onClick={() => save({ ...j, done: !j.done })}>
            {j.done ? "Resume journey" : "Mark complete"}
          </button>
        </Section>
        {j.entries.map((e, i) => (
          <div className="row record" key={i}>
            <img src={e.image} className="thumb" />
            <div>
              <h3>
                Day {1 + Math.round((Date.parse(e.date) - Date.parse(first.date)) / 86400000)} ·{" "}
                {date(e.date)}
              </h3>
              <p>{e.note}</p>
            </div>
            <strong className="ml-auto">{e.score}/100</strong>
          </div>
        ))}
      </section>
      {modal && (
        <Modal title={modal} close={close}>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              save(
                {
                  ...j,
                  entries: [
                    ...j.entries,
                    {
                      date: today(),
                      score: image ? score : last.score,
                      image: image || last.image,
                      note: note || "Follow-up scan",
                    },
                  ],
                },
                !!image,
              );
            }}
          >
            {modal !== "Log care" && (
              <>
                {image && <img className="feature" src={image} />}
                <Upload onPhoto={set} />
                <label>
                  Illustrative condition score · {score}/100
                  <input type="range" value={score} onChange={(e) => rate(+e.target.value)} />
                </label>
                <small>Choose a demo score. Photos are not analyzed.</small>
              </>
            )}
            <label>
              Care notes
              <textarea
                required={modal === "Log care"}
                value={note}
                onChange={(e) => text(e.target.value)}
              />
            </label>
            <button className="btn" disabled={modal !== "Log care" && !image}>
              Add entry
            </button>
          </form>
        </Modal>
      )}
    </>
  );
}
