import {
  Sun,
  ScanLine,
  Sprout,
  HeartPulse,
  TriangleAlert,
  ArrowUpRight,
  Leaf,
  ChevronDown,
} from "lucide-react";
import { useState, useEffect } from "react";
import { PieChart, Pie, Cell } from "recharts";
import { animate } from "framer-motion";
import { useApp, status, statuses, today } from "./store";
import { Head, Section } from "./UI";
import { Cards, Records } from "./Plants";
import { Tasks } from "./Calendar";
function Count({ n }: { n: number }) {
  const [v, set] = useState(n);
  useEffect(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const a = animate(0, n, { duration: 0.55, onUpdate: (i) => set(Math.round(i)) });
    return () => a.stop();
  }, [n]);
  return <b>{v}</b>;
}
const lines = [
  "M0 31 Q7 32 14 24 T28 22 T42 16 T56 14 T70 10 T86 3",
  "M0 32 Q6 29 12 24 T24 26 T42 20 T55 18 T68 11 T86 4",
  "M0 28 Q7 28 15 18 T30 19 T44 18 T60 15 T74 11 T86 8",
  "M0 30 Q6 32 14 25 T30 23 T45 18 T60 14 T74 9 T86 2",
];
export function Metrics({ items }: { items: [string, number, string][] }) {
  return (
    <div className="metrics">
      {items.map(([label, n, path], i) => {
        const Icon = [Sprout, HeartPulse, TriangleAlert, ScanLine][i];
        return (
          <a key={label} href={"#" + path} className={"panel metric m" + i}>
            <span className="icon">
              <Icon />
            </span>
            <div>
              <span>{label}</span>
              <Count n={n} />
            </div>
            <svg className="spark" viewBox="0 0 87 40">
              <defs>
                <linearGradient id={"fade" + i} x2="0" y2="1">
                  <stop stopColor="currentColor" stopOpacity=".24" />
                  <stop offset="1" stopColor="currentColor" stopOpacity="0" />
                </linearGradient>
              </defs>
              <path d={lines[i] + " V40 H0 Z"} fill={`url(#fade${i})`} />
              <path d={lines[i]} stroke="currentColor" fill="none" strokeWidth="2.2" />
            </svg>
          </a>
        );
      })}
    </div>
  );
}
export default function Dashboard() {
  const {
      db: { plants, scans, profile },
    } = useApp(),
    [days, period] = useState(0);
  const distribution = (d: number) =>
    statuses.map((name, i) => ({
      name,
      value: plants.filter((p) => (!d || p.scanned >= today(1 - d)) && status(p.score) === i)
        .length,
      color: ["#21865A", "#F3B64F", "#EB7768", "#acb7b0"][i],
    }));
  const counts = distribution(0),
    data = distribution(days).filter((v, i) => i !== 3 || v.value),
    sum = data.reduce((s, d) => s + d.value, 0);
  return (
    <>
      <Head
        title={
          <>
            Good morning, {profile.name.split(" ")[0]}. <Sun className="sun" />
          </>
        }
        sub="Here's what's happening in your green space today."
      >
        <a className="btn" href="#scanner">
          <ScanLine />
          Scan Plant
        </a>
      </Head>
      <Metrics
        items={[
          ["Total Plants", plants.length, "plants"],
          ["Healthy Plants", counts[0].value, "plants/0"],
          ["Needs Attention", counts[1].value, "plants/1"],
          ["Scans Completed", scans.length, "history"],
        ]}
      />
      <div className="dash">
        <div className="stack">
          <section>
            <Section title="My Plants" to="plants" />
            <Cards plants={plants.slice(0, 3)} mini />
          </section>
          <section className="panel">
            <Section title="Recent AI Scans" to="history" />
            <Records scans={scans.slice(0, 4)} mini />
          </section>
        </div>
        <div className="stack">
          <section className="panel health">
            <Section title="Plant Health">
              <select
                value={days}
                aria-label="Scan period"
                onChange={(e) => period(+e.target.value)}
              >
                <option value="0">All time</option>
                <option value="7">7 days</option>
                <option value="30">30 days</option>
              </select>
            </Section>
            <div className="chart">
              <PieChart width={184} height={184}>
                <Pie
                  data={data.filter((d) => d.value)}
                  dataKey="value"
                  startAngle={90}
                  endAngle={-270}
                  outerRadius={87}
                  innerRadius={67}
                  paddingAngle={2}
                  cornerRadius={4}
                  stroke="none"
                  animationDuration={650}
                >
                  {data
                    .filter((d) => d.value)
                    .map((d) => (
                      <Cell key={d.name} fill={d.color} />
                    ))}
                </Pie>
              </PieChart>
              <div>
                <b>{sum}</b>
                <small>Total Plants</small>
              </div>
            </div>
            {data.map((d, i) => (
              <a key={i} className="row legend" href={"#plants/" + i}>
                <i style={{ background: d.color }} />
                {d.name}
                <strong>{d.value}</strong>
                <small>{sum ? Math.round((100 * d.value) / sum) : 0}%</small>
              </a>
            ))}
          </section>
          <section className="panel">
            <Section title="Care Reminders" to="calendar" />
            <Tasks limit={4} />
          </section>
        </div>
      </div>
    </>
  );
}
