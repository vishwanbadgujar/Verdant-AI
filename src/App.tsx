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
import { Context, useApp, load, key, go, type Scan, type Data, relative } from "./store";
import { getCurrentUser, logoutSession, type AuthUser } from "./api";
import { Brand, Empty, Modal } from "./UI";
import Dashboard from "./Dashboard";
import Plants from "./Plants";
const Scanner = lazy(() => import("./Scanner"));
const Recovery = lazy(() => import("./Recovery"));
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
  const active =
    route === "report"
      ? "history"
      : route === "journey"
        ? "recovery"
        : route === "plant"
          ? "plants"
          : route;
  const notifications = [
    ...(p.care
      ? db.tasks
          .filter((t) => !t.done)
          .slice(0, 3)
          .map((t) => [t.name, relative(t.date), "calendar"])
      : []),
    ...(p.scan && db.scans.length
      ? [[db.scans[0].name, "Report available", "report/" + db.scans[0].id]]
      : []),
    ...(p.recovery
      ? db.journeys
          .filter((j) => !j.done)
          .slice(0, 1)
          .map((j) => [j.name, "Recovery in progress", "journey/" + j.id])
      : []),
  ];
  const results =
    popup === "Search"
      ? [
          ...db.plants.map((t) => [t.name, t.species, "plant/" + t.id]),
          ...links.map((l) => [l[2], l[0], l[1]]),
          ...db.scans.map((s) => [s.name, s.condition + " · " + s.date, "report/" + s.id]),
        ].filter((a) => a.join(" ").toLowerCase().includes(q.toLowerCase()))
      : notifications;
  const displayName = authUser?.name || p.name;
  const displayEmail = authUser?.email || "Signed in";
  const displayAvatar = authUser?.picture || p.image;
  const profile = (
    <>
      <img className="avatar" src={displayAvatar} alt="" referrerPolicy="no-referrer" />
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
              <img className="avatar" src={displayAvatar} alt="" referrerPolicy="no-referrer" />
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
                    placeholder="Search plants, scans and pages"
                    value={q}
                    onChange={(e) => set(e.target.value)}
                  />
                )}
                {!results.length && (
                  <Empty>{popup === "Search" ? "No results" : "No notifications"}</Empty>
                )}
                {results.map(([name, desc, path]) => (
                  <a key={path + name} href={"#" + path} className="between record">
                    {name}
                    <small>{desc}</small>
                  </a>
                ))}
              </>
            )}
          </Modal>
        )}
        <motion.main
          key={location.hash}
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
            Verdant AI · Plant Intelligence &amp; Recovery · <a href="#home">Landing page</a>
          </footer>
        </motion.main>
      </div>
    </div>
  );
}
const PUBLIC_ROUTES = new Set(["home", "login", "register", "forgot", "help"]);

export default function App() {
  const [db, set] = useState(load),
    [hash, nav] = useState(location.hash),
    [draft, setDraft] = useState<Scan>(),
    [authUser, setAuthUser] = useState<AuthUser | null>(null),
    [authLoading, setAuthLoading] = useState(true);
  const pendingRouteRef = useRef<string>("dashboard");
  const health = useBackendHealth();
  const [route = "home", id = ""] = hash.slice(1).split("/").filter(Boolean);
  const isPublic = PUBLIC_ROUTES.has(route);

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
      // Clear local auth view state even if server session is already gone.
    }
    setAuthUser(null);
    pendingRouteRef.current = "dashboard";
    toast.success("Signed out.");
    go("home");
  }

  useEffect(() => {
    try {
      if (!localStorage.getItem(key)) localStorage.setItem(key, JSON.stringify(db));
    } catch {
      toast.warning("Browser storage unavailable. Changes are temporary.");
    }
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
    set(next);
    try {
      localStorage.setItem(key, JSON.stringify(next));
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
            <Shell key={hash} health={health} />
          )}
        </div>
      </Context.Provider>
    </MotionConfig>
  );
}
