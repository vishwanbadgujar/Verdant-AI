import Input from "./components/ui/input";
import Skeleton from "./components/ui/skeleton";
import {
  SystemHealthButton,
  SystemHealthPanel,
  useBackendHealth,
  type BackendHealthState,
} from "./components/SystemHealth";
import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { motion, MotionConfig } from "framer-motion";
import {
  LayoutDashboard,
  ScanLine,
  Sprout,
  History,
  HeartPulse,
  CalendarDays,
  Settings,
  CircleHelp,
  PanelLeftClose,
  PanelLeftOpen,
  Sun,
  Moon,
  Search,
  Bell,
  ChevronDown,
  Menu,
  LogOut,
  X,
} from "lucide-react";
import { Toaster, toast } from "sonner";
import {
  Context,
  useApp,
  emptyUserState,
  loadUserState,
  saveUserState,
  go,
  type Scan,
  type Data,
  relative,
} from "./store";
import {
  getCurrentUser,
  listJourneys,
  listPlants,
  listScans,
  logoutSession,
  type AuthUser,
  type BackendJourney,
  type BackendPlant,
  type BackendScan,
} from "./api";
import { Brand, Empty, Modal, SafeImage } from "./UI";
import Dashboard from "./Dashboard";
import Plants, { formatApiPlantRouteId } from "./Plants";
import Scanner, { resetScannerMemory } from "./Scanner";
import Recovery, { formatApiJourneyRouteId, resetRecoveryMemory } from "./Recovery";
import Calendar from "./Calendar";

const Account = lazy(() => import("./Account"));
const Public = lazy(() => import("./Public"));

const links = [
  ["Overview", "dashboard", "Dashboard", LayoutDashboard],
  ["Plant Intelligence", "scanner", "AI Scanner", ScanLine],
  ["", "plants", "My Plants", Sprout],
  ["", "history", "Diagnosis History", History],
  ["Plant Recovery", "recovery", "Recovery Center", HeartPulse],
  ["", "calendar", "Care Calendar", CalendarDays],
  ["Account", "settings", "Settings", Settings],
  ["", "help", "Help & Support", CircleHelp],
] as const;

function Loading() {
  return (
    <div className="stack p-6" role="status" aria-label="Loading page">
      <Skeleton className="h-10 w-2/3" />
      <Skeleton className="h-28" />
      <Skeleton className="h-72" />
    </div>
  );
}

function Shell({ health }: { health: BackendHealthState }) {
  const { db, update, route, authUser, logout } = useApp(),
    p = db.profile;
  const [drawer, open] = useState(false),
    [animateDrawer, setAnimateDrawer] = useState(false),
    [popup, show] = useState(""),
    [q, set] = useState("");
  const [searchPlants, setSearchPlants] = useState<BackendPlant[]>([]);
  const [searchJourneys, setSearchJourneys] = useState<BackendJourney[]>([]);
  const [searchScans, setSearchScans] = useState<BackendScan[]>([]);

  function setDrawerOpen(next: boolean, animate = true) {
    setAnimateDrawer(animate);
    open(next);
  }

  useEffect(() => {
    function shortcut(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key === "k") {
        e.preventDefault();
        show("Search");
      }
      if (e.key === "Escape") setDrawerOpen(false, true);
    }
    const mq = window.matchMedia("(max-width: 1000px)");
    function handleBreakpoint() {
      // Snap drawer closed without sweeping transition across viewport resizes.
      setDrawerOpen(false, false);
    }
    document.addEventListener("keydown", shortcut);
    mq.addEventListener("change", handleBreakpoint);
    return () => {
      document.removeEventListener("keydown", shortcut);
      mq.removeEventListener("change", handleBreakpoint);
    };
  }, []);

  useEffect(() => {
    if (popup !== "Search" && popup !== "Notifications") return;
    const ctrl = new AbortController();
    Promise.allSettled([
      listPlants({ limit: 50 }, undefined, ctrl.signal),
      listJourneys({}, undefined, ctrl.signal),
      listScans({ limit: 20 }, undefined, ctrl.signal),
    ]).then(([pRes, jRes, sRes]) => {
      if (ctrl.signal.aborted) return;
      setSearchPlants(pRes.status === "fulfilled" ? pRes.value.plants : []);
      setSearchJourneys(jRes.status === "fulfilled" ? jRes.value.journeys : []);
      setSearchScans(sRes.status === "fulfilled" ? sRes.value.scans : []);
    });
    return () => ctrl.abort();
  }, [popup, authUser?.id]);

  const active =
    route === "report"
      ? "history"
      : route === "journey"
        ? "recovery"
        : route === "plant"
          ? "plants"
          : route;

  const notifications: [string, string, string][] = [
    ...(p.care
      ? db.tasks
          .filter((t) => !t.done)
          .slice(0, 3)
          .map((t): [string, string, string] => [t.name, relative(t.date), "calendar"])
      : []),
    ...(p.scan && searchScans.length > 0
      ? [
          [
            searchScans[0].linked_plant_name || searchScans[0].plant_name || "Saved scan",
            searchScans[0].disease_name || searchScans[0].prediction_status,
            searchScans[0].plant_id
              ? "plant/" + formatApiPlantRouteId(searchScans[0].plant_id)
              : "history",
          ] as [string, string, string],
        ]
      : []),
    ...(p.recovery
      ? searchJourneys
          .filter((j) => j.status === "active")
          .slice(0, 2)
          .map(
            (j): [string, string, string] => [
              `${j.baseline_crop} · ${j.baseline_disease}`,
              "Recovery in progress",
              "journey/" + formatApiJourneyRouteId(j.id),
            ],
          )
      : []),
  ];

  const results: [string, string, string][] =
    popup === "Search"
      ? [
          ...searchPlants.map(
            (t): [string, string, string] => [
              t.name,
              t.species || "Saved plant",
              "plant/" + formatApiPlantRouteId(t.id),
            ],
          ),
          ...searchJourneys.map(
            (j): [string, string, string] => [
              `${j.baseline_crop} · ${j.baseline_disease}`,
              j.status === "completed" ? "Completed journey" : "Active journey",
              "journey/" + formatApiJourneyRouteId(j.id),
            ],
          ),
          ...searchScans.map(
            (s): [string, string, string] => [
              s.linked_plant_name || s.plant_name || "Saved scan",
              s.disease_name || s.prediction_status,
              s.plant_id ? "plant/" + formatApiPlantRouteId(s.plant_id) : "history",
            ],
          ),
          ...links.map((l): [string, string, string] => [l[2], l[0], l[1]]),
        ].filter((a) => a.join(" ").toLowerCase().includes(q.toLowerCase()))
      : notifications;

  const displayName = authUser?.name || "Signed-in User";
  const displayEmail = authUser?.email || "";
  const displayAvatar = authUser?.picture || "";
  const profile = (
    <>
      {displayAvatar ? (
        <SafeImage
          className="avatar"
          src={displayAvatar}
          alt=""
          referrerPolicy="no-referrer"
          fallbackIcon="sprout"
        />
      ) : (
        <span className="icon">
          <Sprout size={18} />
        </span>
      )}
      <span>
        <strong>{displayName}</strong>
        <small>{displayEmail}</small>
      </span>
    </>
  );

  return (
    <div
      className={
        "shell " +
        (db.collapsed ? "collapsed " : "") +
        (drawer ? "opened " : "") +
        (animateDrawer ? "drawer-animated" : "")
      }
      onClick={(e) => {
        if ((e.target as Element).closest("a")) {
          setDrawerOpen(false, true);
          show("");
        }
      }}
    >
      {drawer && (
        <button
          aria-label="Close menu"
          className="overlay mobile"
          onClick={() => setDrawerOpen(false, true)}
        />
      )}
      <aside>
        <div className="between">
          <Brand />
          <button
            className="mobile"
            aria-label="Close sidebar"
            onClick={() => setDrawerOpen(false, true)}
          >
            <X />
          </button>
        </div>
        <nav>
          {links.map(([group, path, label, Icon]) => (
            <div key={path}>
              {group && <h5>{group}</h5>}
              <a
                title={label}
                href={"#" + path}
                aria-current={path === active ? "page" : undefined}
              >
                <Icon />
                <span>{label}</span>
              </a>
            </div>
          ))}
        </nav>
        <div className="bottom">
          <div className="theme">
            {[Sun, Moon].map((Icon, i) => (
              <button
                key={i}
                title={i ? "Dark" : "Light"}
                className={+p.dark === i ? "chosen" : ""}
                onClick={() => update({ profile: { ...p, dark: !!i } })}
              >
                <Icon />
                <span>{i ? "Dark" : "Light"}</span>
              </button>
            ))}
          </div>
          <a href="#settings" className="row profile">
            {profile}
          </a>
          <button
            className="collapse"
            onClick={() => update({ collapsed: !db.collapsed })}
            title="Toggle sidebar"
          >
            {db.collapsed ? (
              <PanelLeftOpen />
            ) : (
              <>
                <PanelLeftClose />
                Collapse sidebar
              </>
            )}
          </button>
        </div>
      </aside>
      <div className="workspace">
        <header>
          <button
            aria-label="Open menu"
            className="mobile"
            onClick={() => setDrawerOpen(true, true)}
          >
            <Menu />
          </button>
          <button
            className="search"
            onClick={() => {
              set("");
              show("Search");
            }}
          >
            <Search />
            <span>Search plants, scans...</span>
            <kbd>⌘ K</kbd>
          </button>
          <div className="row tools">
            <SystemHealthButton health={health} onClick={() => show("System Status")} />
            <span className="row">
              <CalendarDays />
              {new Date().toLocaleDateString("en-US", {
                weekday: "short",
                month: "short",
                day: "numeric",
                year: "numeric",
              })}
            </span>
            <button
              title="Notifications"
              className="bell"
              onClick={() => {
                show("Notifications");
                update({ read: true });
              }}
            >
              <Bell />
              {!db.read && notifications.length > 0 && <i />}
            </button>
            <button aria-label="Account" onClick={() => show("Account")}>
              {displayAvatar ? (
                <SafeImage
                  className="avatar"
                  src={displayAvatar}
                  alt=""
                  referrerPolicy="no-referrer"
                  fallbackIcon="sprout"
                />
              ) : (
                <span className="icon">
                  <Sprout size={18} />
                </span>
              )}
              <ChevronDown size={15} />
            </button>
          </div>
        </header>
        {popup && (
          <Modal title={popup} close={() => show("")}>
            {popup === "System Status" ? (
              <SystemHealthPanel health={health} />
            ) : popup === "Account" ? (
              <div className="stack">
                <div className="row">{profile}</div>
                <a href="#settings">
                  <Settings />
                  Account settings
                </a>
                <a href="#home">
                  <Sprout />
                  Home page
                </a>
                <button
                  type="button"
                  className="btn secondary"
                  onClick={() => {
                    show("");
                    void logout();
                  }}
                >
                  <LogOut />
                  Sign out
                </button>
              </div>
            ) : (
              <>
                {popup === "Search" && (
                  <Input
                    autoFocus
                    placeholder="Search your plants, scans and pages"
                    value={q}
                    onChange={(e) => set(e.target.value)}
                  />
                )}
                {!results.length && (
                  <Empty>{popup === "Search" ? "No matching records" : "No notifications"}</Empty>
                )}
                {results.map(([name, desc, path], idx) => (
                  <a key={`${path}-${name}-${idx}`} href={"#" + path} className="between record">
                    {name}
                    <small>{desc}</small>
                  </a>
                ))}
              </>
            )}
          </Modal>
        )}
        <motion.main
          key={`${authUser?.id || "anon"}:${location.hash}`}
          initial={{ opacity: 0.4, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.2 }}
        >
          <Suspense fallback={<Loading />}>
            {route === "dashboard" ? (
              <Dashboard />
            ) : ["plants", "plant", "history"].includes(route) ? (
              <Plants />
            ) : ["scanner", "report"].includes(route) ? (
              <Scanner />
            ) : ["recovery", "journey"].includes(route) ? (
              <Recovery />
            ) : route === "calendar" ? (
              <Calendar />
            ) : (
              <Account />
            )}
          </Suspense>
          <footer>
            Verdant AI · Plant Intelligence &amp; Recovery · <a href="#home">Home</a>
          </footer>
        </motion.main>
      </div>
    </div>
  );
}

const PUBLIC_ROUTES = new Set(["home", "login", "register", "forgot", "help"]);

export default function App() {
  const [db, setDb] = useState<Data>(emptyUserState),
    [hash, nav] = useState(location.hash),
    [draft, setDraft] = useState<Scan | undefined>(undefined),
    [authUser, setAuthUserState] = useState<AuthUser | null>(null),
    [authLoading, setAuthLoading] = useState(true);
  const pendingRouteRef = useRef<string>("dashboard");
  const activeUserIdRef = useRef<string | null>(null);
  const health = useBackendHealth();
  const [route = "home", id = ""] = hash.slice(1).split("/").filter(Boolean);
  const isPublic = PUBLIC_ROUTES.has(route);

  function setAuthUser(nextUser: AuthUser | null) {
    const nextId = nextUser?.id ?? null;
    if (activeUserIdRef.current !== nextId) {
      resetScannerMemory();
      resetRecoveryMemory();
      setDraft(undefined);
      activeUserIdRef.current = nextId;
      setDb(loadUserState(nextId));
    }
    setAuthUserState(nextUser);
  }

  function rememberPostLoginRoute(targetHash: string) {
    const clean = targetHash.replace(/^#/, "").trim();
    const firstSeg = clean.split("/").filter(Boolean)[0] || "";
    if (clean && !PUBLIC_ROUTES.has(firstSeg)) {
      pendingRouteRef.current = clean;
    }
  }

  function consumePostLoginRoute(): string {
    const next = pendingRouteRef.current || "dashboard";
    pendingRouteRef.current = "dashboard";
    return next;
  }

  async function logout() {
    try {
      await logoutSession();
    } catch {
      // Clear local session view even if server session was already invalidated.
    }
    setAuthUser(null);
    pendingRouteRef.current = "dashboard";
    toast.success("Signed out.");
    go("home");
  }

  useEffect(() => {
    const change = () => {
      nav(location.hash);
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", change);
    return () => window.removeEventListener("hashchange", change);
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    getCurrentUser(undefined, ctrl.signal)
      .then((user) => {
        if (ctrl.signal.aborted) return;
        setAuthUser(user);
        setAuthLoading(false);
      })
      .catch(() => {
        if (ctrl.signal.aborted) return;
        setAuthUser(null);
        setAuthLoading(false);
      });
    return () => ctrl.abort();
  }, []);

  useEffect(() => {
    if (authLoading) return;
    if (!authUser && !isPublic) {
      rememberPostLoginRoute(hash);
      go("login");
    }
  }, [authLoading, authUser, isPublic, hash]);

  function update(patch: Partial<Data>, message?: string) {
    const next = { ...db, ...patch };
    setDb(next);
    const uid = authUser?.id;
    if (!uid) return;
    try {
      saveUserState(uid, next);
      if (message) toast.success(message);
    } catch {
      toast.error("Browser storage unavailable or full. Changes are temporary.");
    }
  }

  return (
    <MotionConfig reducedMotion="user">
      <Context.Provider
        value={{
          db,
          update,
          route,
          id,
          draft,
          setDraft,
          authUser,
          authLoading,
          setAuthUser,
          logout,
          consumePostLoginRoute,
          rememberPostLoginRoute,
        }}
      >
        <div className={(db.profile.dark ? "dark " : "") + (db.profile.compact ? "compact" : "")}>
          <Toaster richColors position="top-center" />
          {["home", "login", "register", "forgot"].includes(route) ? (
            <Suspense fallback={<Loading />}>
              <Public key={route} />
            </Suspense>
          ) : authLoading || (!authUser && !isPublic) ? (
            <Loading />
          ) : route === "help" && !authUser ? (
            <div className="public">
              <div className="between">
                <Brand />
                <div className="row">
                  <a href="#home">Home</a>
                  <a className="btn" href="#login">
                    Sign in
                  </a>
                </div>
              </div>
              <Suspense fallback={<Loading />}>
                <Account />
              </Suspense>
            </div>
          ) : (
            <Shell key={`${authUser?.id || "anon"}:${hash}`} health={health} />
          )}
        </div>
      </Context.Provider>
    </MotionConfig>
  );
}
