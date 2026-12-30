import Input from "./components/ui/input";
import { useEffect, useState } from "react";
import { Droplets, ScanLine, Search, Plus, ChevronLeft, ChevronRight, Check } from "lucide-react";
import { useApp, today, relative, date, type Task, uid } from "./store";
import { listPlants, type BackendPlant } from "./api";
import { Head, Section, Modal, Empty } from "./UI";

const types = ["Watering", "Inspection", "Follow-up"];
const sorted = (tasks: Task[]) =>
  [...tasks].sort((a, b) => (a.date + a.time).localeCompare(b.date + b.time));

function Edit({
  task,
  plants,
  close,
}: {
  task: Task;
  plants: BackendPlant[];
  close: () => void;
}) {
  const { db, update } = useApp(),
    [t, set] = useState(task),
    exists = db.tasks.some((x) => x.id === t.id);

  function save(remove = false) {
    update(
      {
        tasks: remove
          ? db.tasks.filter((x) => x.id !== t.id)
          : exists
            ? db.tasks.map((x) => (x.id === t.id ? t : x))
            : [...db.tasks, t],
        read: false,
      },
      remove ? "Reminder removed" : "Reminder saved",
    );
    close();
  }

  return (
    <Modal title={exists ? "Edit reminder" : "Add care task"} close={close}>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          save();
        }}
      >
        <label>
          Task
          <Input required value={t.name} onChange={(e) => set({ ...t, name: e.target.value })} />
        </label>
        <label>
          Plant
          <select value={t.pid} onChange={(e) => set({ ...t, pid: e.target.value })}>
            <option value="">All plants</option>
            {plants.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Type
          <select value={t.type} onChange={(e) => set({ ...t, type: e.target.value })}>
            {types.map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
        </label>
        <div className="split">
          <label>
            Date
            <Input
              type="date"
              required
              value={t.date}
              onChange={(e) => set({ ...t, date: e.target.value })}
            />
          </label>
          <label>
            Time
            <Input
              type="time"
              required
              value={t.time}
              onChange={(e) => set({ ...t, time: e.target.value })}
            />
          </label>
        </div>
        <button className="btn">Save task</button>
        {exists && (
          <button type="button" className="danger" onClick={() => save(true)}>
            Delete reminder
          </button>
        )}
      </form>
    </Modal>
  );
}

export function Tasks({
  limit,
  pid,
  day,
  upcoming = false,
  plants = [],
}: {
  limit?: number;
  pid?: string;
  day?: string;
  upcoming?: boolean;
  plants?: BackendPlant[];
}) {
  const { db, update } = useApp(),
    [edit, set] = useState<Task>();
  const list = sorted(db.tasks)
    .filter(
      (t) =>
        (!pid || t.pid === pid) &&
        (!day || t.date === day) &&
        (!upcoming || (t.date >= today() && !t.done)) &&
        (!limit || !t.done),
    )
    .slice(0, limit);
  return (
    <>
      {list.length ? (
        list.map((t) => {
          const i = Math.max(0, types.indexOf(t.type)),
            Icon = [Droplets, Search, ScanLine][i];
          return (
            <div key={t.id} className={"row task t" + i}>
              <span className="icon">
                <Icon />
              </span>
              <button className={"taskname " + (t.done ? "done" : "")} onClick={() => set(t)}>
                <strong>{t.name}</strong>
                <small>
                  {relative(t.date)} ·{" "}
                  {new Date(t.date + "T" + t.time).toLocaleTimeString("en-US", {
                    hour: "numeric",
                    minute: "2-digit",
                  })}
                </small>
              </button>
              <button
                className="check"
                aria-label={"Complete " + t.name}
                aria-pressed={t.done}
                onClick={() =>
                  update(
                    { tasks: db.tasks.map((x) => (x.id === t.id ? { ...t, done: !t.done } : x)) },
                    t.done ? "Task restored" : "Care task complete",
                  )
                }
              >
                {t.done && <Check />}
              </button>
            </div>
          );
        })
      ) : (
        <Empty>No reminders scheduled yet.</Empty>
      )}
      {edit && <Edit task={edit} plants={plants} close={() => set(undefined)} />}
    </>
  );
}

export default function Calendar() {
  const { db, id } = useApp(),
    [day, pick] = useState(today()),
    [mode, choose] = useState("Month"),
    [open, show] = useState(!!id),
    [plants, setPlants] = useState<BackendPlant[]>([]);

  useEffect(() => {
    const ctrl = new AbortController();
    listPlants({ limit: 100 }, undefined, ctrl.signal)
      .then((res) => {
        if (!ctrl.signal.aborted) setPlants(res.plants);
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setPlants([]);
      });
    return () => ctrl.abort();
  }, []);

  const base = new Date(day + "T12:00"),
    month = mode === "Month",
    start = new Date(base);
  if (month) start.setDate(1);
  start.setDate(start.getDate() - start.getDay());
  function shift(n: number) {
    if (month) {
      base.setDate(1);
      base.setMonth(base.getMonth() + n);
      pick(today(0, base));
    } else pick(today(n * (mode === "Week" ? 7 : 1), base));
  }

  return (
    <>
      <Head title="Care Calendar" sub="Plan watering, inspections and follow-up scans.">
        <button className="btn" onClick={() => show(true)}>
          <Plus />
          Add task
        </button>
      </Head>
      <section className="panel">
        <div className="between wrap section">
          <div className="row">
            <button aria-label="Previous" onClick={() => shift(-1)}>
              <ChevronLeft />
            </button>
            <h2>{base.toLocaleDateString("en-US", { month: "long", year: "numeric" })}</h2>
            <button aria-label="Next" onClick={() => shift(1)}>
              <ChevronRight />
            </button>
          </div>
          <div className="row">
            <button onClick={() => pick(today())}>Today</button>
            <select aria-label="View" value={mode} onChange={(e) => choose(e.target.value)}>
              <option>Month</option>
              <option>Week</option>
              <option>Day</option>
            </select>
          </div>
        </div>
        {mode !== "Day" && (
          <>
            <div className="cal">
              {["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"].map((d) => (
                <small key={d}>{d}</small>
              ))}
              {Array.from({ length: month ? 42 : 7 }, (_, i) => {
                const d = today(i, start);
                return (
                  <button
                    key={d}
                    aria-pressed={day === d}
                    className={
                      d === today()
                        ? "now"
                        : month && d.slice(5, 7) !== day.slice(5, 7)
                          ? "dim"
                          : ""
                    }
                    onClick={() => pick(d)}
                  >
                    {Number(d.slice(-2))}
                    <span>
                      {db.tasks
                        .filter((t) => t.date === d)
                        .map((t) => (
                          <i
                            className={"t" + Math.max(0, types.indexOf(t.type)) + (t.done ? " done" : "")}
                            key={t.id}
                          >
                            {t.name}
                          </i>
                        ))}
                    </span>
                  </button>
                );
              })}
            </div>
            <div className="row wrap mt-4">
              {types.map((n, i) => (
                <small key={n} className={"tag t" + i}>
                  {n}
                </small>
              ))}
            </div>
          </>
        )}
      </section>
      <div className="split blockspace">
        <section className="panel">
          <h2>{date(day)} · Daily agenda</h2>
          <Tasks day={day} plants={plants} />
        </section>
        <section className="panel">
          <h2>Upcoming tasks</h2>
          <Tasks upcoming plants={plants} />
        </section>
      </div>
      {open && (
        <Edit
          plants={plants}
          close={() => show(false)}
          task={{
            id: uid(),
            name: "",
            type: "Watering",
            date: day,
            time: "09:00",
            done: false,
            pid: id,
          }}
        />
      )}
    </>
  );
}
