import Input from "./components/ui/input";
import { useState } from "react";
import {
  Plus,
  LayoutGrid,
  List,
  ArrowUpRight,
  ChevronRight,
  ScanLine,
  Pencil,
  Trash2,
  HeartPulse,
} from "lucide-react";
import { type Plant, type Scan, useApp, go, relative, today, status, uid, date } from "./store";
import { Head, Section, Modal, Upload, Filter, Badge, Empty, Demo } from "./UI";
import { Tasks } from "./Calendar";
export function Cards({
  plants,
  mini = false,
  list = false,
}: {
  plants: Plant[];
  mini?: boolean;
  list?: boolean;
}) {
  const { db } = useApp();
  return plants.length ? (
    <div className={list ? "stack" : "cards"}>
      {plants.map((p) => {
        const t = db.tasks
          .filter((t) => t.pid === p.id && !t.done)
          .sort((a, b) => a.date.localeCompare(b.date))[0];
        return (
          <a key={p.id} href={"#plant/" + p.id} className={"plant panel " + (list ? "list" : "")}>
            <div className="shot">
              <img src={p.image} alt={p.name} />
              <Badge score={p.score} />
            </div>
            <div className="info">
              <div className="between">
                <h3>{p.name}</h3>
                <ArrowUpRight />
              </div>
              <p className="italic">{p.species}</p>
              <div className="between score">
                <strong>
                  <HeartPulse />
                  {p.score < 0 ? "—" : p.score + "%"}
                </strong>
                <small>
                  {p.scanned
                    ? `Scanned ${relative(p.scanned).replace(/Today|Yesterday/, (s) => s.toLowerCase())}`
                    : "No scans"}
                </small>
              </div>
              {!mini && (
                <small>Next care: {t ? relative(t.date) + " · " + t.type : "Not scheduled"}</small>
              )}
            </div>
          </a>
        );
      })}
    </div>
  ) : (
    <Empty>No plants here yet. Add a plant or change your filters.</Empty>
  );
}
export function Records({ scans, mini = false }: { scans: Scan[]; mini?: boolean }) {
  return scans.length ? (
    <div className={"records " + (mini ? "mini" : "")}>
      <div className="tr">
        <span>Plant</span>
        <span>Condition</span>
        <span>Date</span>
        {!mini && <span>Confidence</span>}
        <span>Status</span>
        <span />
      </div>
      {scans.map((s) => (
        <a href={"#report/" + s.id} key={s.id} className="tr" title="View report">
          <strong className="row">
            <img src={s.image} alt="" />
            {s.name}
          </strong>
          <span>{s.condition}</span>
          <span>{relative(s.date)}</span>
          {!mini && <span>{s.confidence}%</span>}
          <Badge score={s.score} />
          <ChevronRight />
        </a>
      ))}
    </div>
  ) : (
    <Empty>No scans found.</Empty>
  );
}
export function PlantForm({
  plant,
  close,
  scan,
}: {
  plant?: Plant;
  close: () => void;
  scan?: Scan;
}) {
  const { db, update, setDraft } = useApp();
  const [p, set] = useState<Plant>(
    plant || {
      id: uid(),
      name: scan?.name || "",
      species: scan?.name === "Tomato Plant" ? "Solanum lycopersicum" : "",
      location: "",
      notes: "",
      image: scan?.image || "",
      added: today(),
      score: scan?.score ?? -1,
      scanned: scan?.date || "",
    },
  );
  return (
    <Modal title={plant ? "Edit plant" : "Add plant"} close={close}>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const next = { ...p, name: p.name.trim(), image: p.image || "/leaf2.webp" };
          const relink = <T extends { pid: string; name: string }>(s: T) =>
            s.pid === p.id ? { ...s, name: next.name } : s;
          const linked = scan ? { ...scan, pid: p.id, name: next.name } : undefined;
          update(
            {
              plants: plant
                ? db.plants.map((x) => (x.id === p.id ? next : x))
                : [next, ...db.plants],
              journeys: db.journeys.map(relink),
              scans: linked
                ? [linked, ...db.scans.filter((s) => s.id !== linked.id)]
                : db.scans.map(relink),
            },
            plant ? "Plant updated" : "Plant added",
          );
          if (linked) setDraft(linked);
          close();
          if (!plant && !scan) go("plant/" + p.id);
        }}
      >
        <div className="row">
          {p.image && <img className="thumb" src={p.image} />}
          <Upload onPhoto={(image) => set({ ...p, image })} />
        </div>
        {(["name", "species", "location", "added", "notes"] as const).map((k, i) => (
          <label key={k}>
            {["Plant name", "Species", "Location", "Date added", "Personal notes"][i]}
            <Input
              required={i === 0 || i === 3}
              pattern={i === 0 ? ".*\\S.*" : undefined}
              type={i === 3 ? "date" : "text"}
              max={today()}
              value={p[k]}
              onChange={(e) => set({ ...p, [k]: e.target.value })}
            />
          </label>
        ))}
        <button className="btn">{plant ? "Save changes" : "Add plant"}</button>
      </form>
    </Modal>
  );
}
export default function Plants() {
  const { db, route, id, update } = useApp(),
    [q, search] = useState(""),
    [filter, setFilter] = useState(route === "plants" ? id : ""),
    [list, toggle] = useState(false),
    [sort, sortBy] = useState("Default"),
    [modal, show] = useState(""),
    [from, start] = useState(""),
    [to, end] = useState(""),
    [pic, view] = useState("");
  const match = (text: string, score: number) =>
    text.toLowerCase().includes(q.toLowerCase()) && (!filter || status(score) === +filter);
  const filters = (
    <>
      <Input
        type="search"
        placeholder={route === "history" ? "Search scans..." : "Search plants..."}
        value={q}
        onChange={(e) => search(e.target.value)}
      />
      <Filter value={filter} set={setFilter} />
    </>
  );
  if (route === "history") {
    const healthy = db.scans.filter((s) => s.score >= 80).length;
    return (
      <>
        <Head
          title="Diagnosis History"
          sub={`${db.scans.length} total scans  ·  ${healthy} healthy results  ·  ${db.scans.length - healthy} potential issues  ·  ${db.scans.filter((s) => s.date >= today(-6)).length} this week`}
        >
          <a className="btn" href="#scanner">
            <ScanLine />
            Scan Plant
          </a>
        </Head>
        <Demo />
        <div className="filters">
          {filters}
          <label>
            From
            <Input
              type="date"
              value={from}
              max={to || today()}
              onChange={(e) => start(e.target.value)}
            />
          </label>
          <label>
            To
            <Input type="date" min={from} value={to} onChange={(e) => end(e.target.value)} />
          </label>
        </div>
        <div className="panel">
          <Records
            scans={db.scans.filter(
              (s) =>
                match(s.name + s.condition, s.score) && s.date >= from && (!to || s.date <= to),
            )}
          />
        </div>
      </>
    );
  }
  const p = db.plants.find((x) => x.id === id);
  if (route === "plant") {
    if (!p)
      return (
        <Empty>
          <a href="#plants">Return to My Plants</a>
        </Empty>
      );
    const scans = db.scans.filter((s) => s.pid === id),
      journeys = db.journeys.filter((j) => j.pid === id);
    return (
      <>
        <Head title={p.name} sub={p.species} parent={["My Plants", "plants"]}>
          <button className="btn secondary" onClick={() => show("edit")}>
            <Pencil />
            Edit
          </button>
          <a className="btn" href={"#scanner/" + id}>
            <ScanLine />
            Scan Plant
          </a>
        </Head>
        <div className="split">
          <section className="panel">
            <img className="feature" src={pic || p.image} alt={p.name} />
            <div className="row wrap mt-3">
              {Array.from(
                new Set([
                  p.image,
                  ...scans.map((s) => s.image),
                  ...journeys.flatMap((j) => j.entries.map((e) => e.image)),
                ]),
              ).map((src) => (
                <button key={src.slice(-40)} onClick={() => view(src)}>
                  <img className="thumb" alt="Gallery photo" src={src} />
                </button>
              ))}
            </div>
          </section>
          <section className="panel stack">
            <div className="between">
              <h2>Health {p.score >= 0 ? p.score + "%" : ""}</h2>
              <Badge score={p.score} />
            </div>
            <p>
              {p.location} · Added {date(p.added)}
            </p>
            <h3>Personal notes</h3>
            <p>{p.notes || "Edit your plant to add notes."}</p>
            <h3>Recovery journeys</h3>
            {journeys.map((j) => (
              <a className="link" href={"#journey/" + j.id} key={j.id}>
                {j.condition} · {j.done ? "Completed" : "Monitoring"} <ArrowUpRight />
              </a>
            ))}
            {!journeys.length && <p>Start tracking from a scan report.</p>}
            <button className="danger" onClick={() => show("delete")}>
              <Trash2 />
              Delete plant
            </button>
          </section>
        </div>
        <section className="panel blockspace">
          <Section title="Care schedule" to={"calendar/" + id} label="Add task" />
          <Tasks pid={id} />
        </section>
        <section className="panel">
          <Section title="Scan history" />
          <Records scans={scans} />
        </section>
        {modal === "edit" && (
          <PlantForm
            plant={p}
            close={() => {
              show("");
              view("");
            }}
          />
        )}
        {modal === "delete" && (
          <Modal title="Delete plant?" close={() => show("")}>
            <p>Remove {p.name}, its reminders and journeys? Saved reports will stay in History.</p>
            <button
              className="btn mt-5"
              onClick={() => {
                update(
                  {
                    plants: db.plants.filter((x) => x.id !== id),
                    tasks: db.tasks.filter((t) => t.pid !== id),
                    journeys: db.journeys.filter((j) => j.pid !== id),
                    scans: db.scans.map((s) => (s.pid === id ? { ...s, pid: "" } : s)),
                  },
                  "Plant removed",
                );
                go("plants");
              }}
            >
              Confirm deletion
            </button>
          </Modal>
        )}
      </>
    );
  }
  const plants = db.plants.filter((p) => match(p.name + p.species, p.score));
  if (sort === "Recent scans") plants.sort((a, b) => b.scanned.localeCompare(a.scanned));
  if (sort === "Name") plants.sort((a, b) => a.name.localeCompare(b.name));
  return (
    <>
      <Head title="My Green Space" sub="Every plant has a story. Keep track of yours.">
        <button className="btn" onClick={() => show("add")}>
          <Plus />
          Add Plant
        </button>
      </Head>
      <div className="filters">
        {filters}
        <select aria-label="Sort" onChange={(e) => sortBy(e.target.value)}>
          <option>Default</option>
          <option>Recent scans</option>
          <option>Name</option>
        </select>
        <div className="row">
          <button aria-label="Grid" aria-pressed={!list} onClick={() => toggle(false)}>
            <LayoutGrid />
          </button>
          <button aria-label="List" aria-pressed={list} onClick={() => toggle(true)}>
            <List />
          </button>
        </div>
      </div>
      <Cards plants={plants} list={list} />
      {modal && <PlantForm close={() => show("")} />}
    </>
  );
}
