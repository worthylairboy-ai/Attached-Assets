import React, { useState, useEffect, Component, type ReactNode } from "react";
import { ClerkProvider, SignIn, SignUp, Show, useClerk, useUser } from "@clerk/react";
import { publishableKeyFromHost } from "@clerk/react/internal";
import { dark } from "@clerk/themes";
import { Switch, Route, useLocation, Router as WouterRouter, Redirect } from "wouter";
import UniverseSimulation from "@/components/UniverseSimulation";

const clerkPubKey = publishableKeyFromHost(
  window.location.hostname,
  import.meta.env.VITE_CLERK_PUBLISHABLE_KEY,
);

const clerkProxyUrl = import.meta.env.VITE_CLERK_PROXY_URL;
const basePath = import.meta.env.BASE_URL.replace(/\/$/, "");
const INVITE_CODE = (import.meta.env.VITE_INVITE_CODE as string | undefined) ?? "";

// Detect Clerk JS load failures (unhandled promise rejection) and flip a flag
// so the app can fall back gracefully without crashing.
let clerkLoadFailed = false;
window.addEventListener("unhandledrejection", (e) => {
  const msg = e?.reason?.message ?? "";
  if (msg.includes("failed_to_load_clerk")) {
    clerkLoadFailed = true;
    e.preventDefault(); // suppress Vite HMR overlay
  }
});

function stripBase(path: string): string {
  return basePath && path.startsWith(basePath)
    ? path.slice(basePath.length) || "/"
    : path;
}

const clerkAppearance = {
  baseTheme: dark,
  cssLayerName: "clerk",
  options: {
    logoPlacement: "inside" as const,
    logoLinkUrl: basePath || "/",
    logoImageUrl: `${window.location.origin}${basePath}/logo.svg`,
  },
  variables: {
    colorPrimary: "#a855f7",
    colorForeground: "#e2e8f0",
    colorMutedForeground: "#94a3b8",
    colorDanger: "#f87171",
    colorBackground: "#0f0f1a",
    colorInput: "#1e1e2e",
    colorInputForeground: "#e2e8f0",
    colorNeutral: "#334155",
    fontFamily: "'JetBrains Mono', 'Fira Code', monospace",
    borderRadius: "0.5rem",
  },
  elements: {
    rootBox: "w-full flex justify-center",
    cardBox: "bg-[#0f0f1a] border border-purple-900/40 rounded-xl w-[440px] max-w-full overflow-hidden shadow-2xl shadow-purple-950/50",
    card: "!shadow-none !border-0 !bg-transparent !rounded-none",
    footer: "!shadow-none !border-0 !bg-transparent !rounded-none",
    headerTitle: "text-purple-100 font-mono",
    headerSubtitle: "text-slate-400 font-mono text-sm",
    socialButtonsBlockButtonText: "text-slate-300",
    formFieldLabel: "text-slate-400 font-mono text-xs",
    footerActionLink: "text-purple-400 hover:text-purple-300",
    footerActionText: "text-slate-500",
    dividerText: "text-slate-600",
    identityPreviewEditButton: "text-purple-400",
    formFieldSuccessText: "text-emerald-400",
    alertText: "text-slate-300",
    logoBox: "mb-2",
    logoImage: "h-8 w-auto",
    socialButtonsBlockButton: "border-purple-900/50 hover:border-purple-600 bg-[#1e1e2e]",
    formButtonPrimary: "bg-purple-700 hover:bg-purple-600 font-mono",
    formFieldInput: "bg-[#1e1e2e] border-purple-900/40 text-slate-200 font-mono",
    footerAction: "bg-transparent",
    dividerLine: "bg-purple-900/30",
    alert: "bg-[#1e1e2e] border-purple-900/40",
    otpCodeFieldInput: "bg-[#1e1e2e] border-purple-900/40 text-slate-200",
    formFieldRow: "gap-2",
    main: "gap-4",
  },
};

// ── pages ──────────────────────────────────────────────────

function SignInPage() {
  return (
    <div className="flex min-h-screen items-center justify-center bg-[#0a0a12] px-4">
      <div className="w-full max-w-md">
        <div className="text-center mb-8">
          <div className="text-2xl font-mono text-purple-300 tracking-wider mb-1">⬡ YUNABI</div>
          <div className="text-xs font-mono text-slate-600 tracking-widest uppercase">Discovery Engine</div>
        </div>
        <SignIn routing="path" path={`${basePath}/sign-in`} signUpUrl={`${basePath}/sign-up`} />
      </div>
    </div>
  );
}

function SignUpPage() {
  const [code, setCode] = useState("");
  const [codeAccepted, setCodeAccepted] = useState(!INVITE_CODE);
  const [codeErr, setCodeErr] = useState("");

  if (!codeAccepted) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#0a0a12] px-4">
        <div className="font-mono text-center w-full max-w-xs">
          <div className="text-2xl text-purple-300 tracking-wider mb-1">⬡ YUNABI</div>
          <div className="text-xs text-slate-600 tracking-widest uppercase mb-8">Invite Required</div>
          <p className="text-slate-500 text-xs mb-5 leading-relaxed">
            This instance requires an invite code to create an account.
          </p>
          <input
            value={code}
            onChange={e => { setCode(e.target.value); setCodeErr(""); }}
            onKeyDown={e => {
              if (e.key === "Enter") {
                if (code === INVITE_CODE) setCodeAccepted(true);
                else setCodeErr("Invalid invite code.");
              }
            }}
            placeholder="enter invite code"
            className="bg-[#1e1e2e] border border-purple-900/40 text-slate-200 text-xs px-3 py-2 rounded-lg font-mono w-full text-center outline-none focus:border-purple-500 mb-2"
          />
          {codeErr && <div className="text-red-400 text-xs mb-2">{codeErr}</div>}
          <button
            onClick={() => {
              if (code === INVITE_CODE) setCodeAccepted(true);
              else setCodeErr("Invalid invite code.");
            }}
            className="w-full px-4 py-2 bg-purple-700 hover:bg-purple-600 text-white text-xs rounded-lg font-mono transition-all mb-4"
          >
            Continue →
          </button>
          <a href={basePath || "/"} className="text-slate-600 text-xs hover:text-slate-400">
            ← Back
          </a>
        </div>
      </div>
    );
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#0a0a12] px-4">
      <div className="w-full max-w-md">
        <div className="text-center mb-8">
          <div className="text-2xl font-mono text-purple-300 tracking-wider mb-1">⬡ YUNABI</div>
          <div className="text-xs font-mono text-slate-600 tracking-widest uppercase">Discovery Engine</div>
        </div>
        <SignUp routing="path" path={`${basePath}/sign-up`} signInUrl={`${basePath}/sign-in`} />
      </div>
    </div>
  );
}

function LandingPage() {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-[#0a0a12] px-4 text-center">
      <div className="mb-2 text-5xl font-mono font-bold text-purple-300 tracking-widest">⬡ YUNABI</div>
      <div className="mb-6 text-sm font-mono text-slate-500 tracking-widest uppercase">Discovery Engine · 16³ Cellular Automaton</div>
      <p className="mb-10 max-w-md text-slate-400 text-sm leading-relaxed font-mono">
        A self-evolving 3D lattice with genetic physics, replicating agents,
        invariant law detection, and a live LLM observer.
        Sign in to access your universe.
      </p>
      <div className="flex gap-4">
        <a
          href={`${basePath}/sign-in`}
          className="px-6 py-2.5 bg-purple-800 hover:bg-purple-700 text-white font-mono text-sm rounded-lg border border-purple-600 transition-all"
        >
          Sign In
        </a>
        <a
          href={`${basePath}/sign-up`}
          className="px-6 py-2.5 bg-transparent hover:bg-purple-950/40 text-purple-300 font-mono text-sm rounded-lg border border-purple-800/50 transition-all"
        >
          Create Account
        </a>
      </div>
      <div className="mt-16 text-[10px] font-mono text-slate-700 tracking-widest">
        UNIVERSE · AGENT · LAW · OBSERVER
      </div>
    </div>
  );
}

function HomeRedirect() {
  return (
    <>
      <Show when="signed-in"><Redirect to="/universe" /></Show>
      <Show when="signed-out"><LandingPage /></Show>
    </>
  );
}

function UniversePage() {
  return (
    <>
      <Show when="signed-in"><UniverseSimulation /></Show>
      <Show when="signed-out"><Redirect to="/" /></Show>
    </>
  );
}

// ── admin ──────────────────────────────────────────────────

function AdminStatCard({ label, link }: { label: string; link: string }) {
  const [data, setData] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    fetch(link, { credentials: "include" }).then(r => r.json()).then(setData).catch(() => {});
  }, [link]);

  return (
    <div className="p-4 border border-purple-900/30 rounded-lg bg-purple-950/10">
      <div className="text-xs text-purple-400 uppercase tracking-wider mb-3">{label}</div>
      {data ? (
        <div className="space-y-1">
          {Object.entries(data).map(([k, v]) => (
            <div key={k} className="flex justify-between text-xs">
              <span className="text-slate-500">{k}</span>
              <span className="text-slate-300">
                {typeof v === "number" ? (Number.isInteger(v) ? v : Number(v).toFixed(3)) : String(v)}
              </span>
            </div>
          ))}
        </div>
      ) : (
        <div className="text-xs text-slate-700">Loading…</div>
      )}
    </div>
  );
}

interface UserRecord {
  id: string;
  email: string;
  firstName: string | null;
  lastName: string | null;
  role: string | null;
  createdAt: number;
}

function UserManagementPanel() {
  const [users, setUsers] = useState<UserRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [msg, setMsg] = useState("");

  const load = () => {
    setLoading(true);
    fetch("/api/admin/users", { credentials: "include" })
      .then(r => r.json())
      .then(d => { setUsers(d.users ?? []); setLoading(false); })
      .catch(() => setLoading(false));
  };

  useEffect(() => { load(); }, []);

  const setRole = async (userId: string, role: string | null) => {
    setMsg("");
    const r = await fetch(`/api/admin/users/${userId}/role`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "include",
      body: JSON.stringify({ role }),
    });
    const d = await r.json();
    setMsg(r.ok ? (d.message ?? "Updated") : (d.error ?? "Failed"));
    if (r.ok) load();
  };

  return (
    <div className="p-4 border border-purple-900/30 rounded-lg bg-purple-950/10">
      <div className="text-xs text-purple-400 uppercase tracking-wider mb-3 flex items-center justify-between">
        <span>Users</span>
        <button onClick={load} className="text-[10px] text-slate-600 hover:text-slate-400 transition-colors">
          ↺ Refresh
        </button>
      </div>
      {loading ? (
        <div className="text-xs text-slate-700 py-2">Loading users…</div>
      ) : users.length === 0 ? (
        <div className="text-xs text-slate-700 py-2">No users found.</div>
      ) : (
        <div className="space-y-1.5">
          {users.map(u => (
            <div key={u.id} className="flex items-center justify-between text-xs border border-slate-800/60 rounded px-2.5 py-1.5 bg-slate-900/30">
              <div className="min-w-0">
                <div className="text-slate-300 truncate">{u.email}</div>
                <div className="text-slate-600 text-[10px]">
                  {u.role === "admin" ? "⬡ admin" : "user"}
                  {u.firstName ? ` · ${u.firstName}` : ""}
                </div>
              </div>
              {u.role === "admin" ? (
                <button
                  onClick={() => setRole(u.id, null)}
                  className="ml-2 shrink-0 text-[10px] px-2 py-0.5 border border-red-900/40 text-red-400 hover:border-red-500 rounded transition-all"
                >
                  Revoke
                </button>
              ) : (
                <button
                  onClick={() => setRole(u.id, "admin")}
                  className="ml-2 shrink-0 text-[10px] px-2 py-0.5 border border-amber-900/40 text-amber-400 hover:border-amber-500 rounded transition-all"
                >
                  Make Admin
                </button>
              )}
            </div>
          ))}
        </div>
      )}
      {msg && (
        <div className="text-[10px] text-purple-300 mt-2 border border-purple-900/30 rounded px-2 py-1 bg-purple-950/20">
          {msg}
        </div>
      )}
    </div>
  );
}

function AdminDashboard() {
  const { user } = useUser();
  const { signOut } = useClerk();

  return (
    <div className="min-h-screen bg-[#0a0a12] p-6 font-mono">
      <div className="max-w-5xl mx-auto">
        <div className="flex items-center justify-between mb-8">
          <div>
            <div className="text-2xl text-purple-300 tracking-wider">⬡ Admin Panel</div>
            <div className="text-xs text-slate-600 mt-1">Yunabi Discovery Engine</div>
          </div>
          <div className="flex items-center gap-4">
            <div className="text-xs text-slate-500 hidden sm:block">{user?.primaryEmailAddress?.emailAddress}</div>
            <a
              href={`${basePath}/universe`}
              className="text-xs px-3 py-1.5 border border-purple-900/40 text-purple-400 hover:border-purple-500 rounded transition-all"
            >
              → Universe
            </a>
            <button
              onClick={() => signOut()}
              className="text-xs px-3 py-1.5 border border-slate-800 text-slate-400 hover:border-slate-600 rounded transition-all"
            >
              Sign Out
            </button>
          </div>
        </div>

        {/* Stats row */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mb-4">
          <AdminStatCard label="Training Dataset" link="/api/observations/stats" />
          <div className="p-4 border border-purple-900/30 rounded-lg bg-purple-950/10">
            <div className="text-xs text-purple-400 uppercase tracking-wider mb-3">Export & Inspect</div>
            <div className="flex flex-col gap-2">
              <a
                href="/api/observations/export?format=jsonl"
                target="_blank"
                className="text-xs px-3 py-1.5 border border-fuchsia-900/40 text-fuchsia-300 hover:border-fuchsia-500 rounded transition-all text-center"
              >
                ↓ Export JSONL (fine-tune)
              </a>
              <a
                href="/api/observations/export?format=csv"
                target="_blank"
                className="text-xs px-3 py-1.5 border border-emerald-900/40 text-emerald-300 hover:border-emerald-500 rounded transition-all text-center"
              >
                ↓ Export CSV (analysis)
              </a>
              <a
                href="/api/observations/by-universe"
                target="_blank"
                className="text-xs px-3 py-1.5 border border-slate-800 text-slate-400 hover:border-slate-600 rounded transition-all text-center"
              >
                Per-Universe Summary →
              </a>
              <a
                href="/api/observations"
                target="_blank"
                className="text-xs px-3 py-1.5 border border-slate-800 text-slate-400 hover:border-slate-600 rounded transition-all text-center"
              >
                Browse Raw Observations →
              </a>
            </div>
          </div>
        </div>

        {/* User management */}
        <UserManagementPanel />
      </div>
    </div>
  );
}

function AdminPage() {
  const { user, isLoaded } = useUser();
  if (!isLoaded) return null;
  const isAdmin = user?.publicMetadata?.role === "admin";

  return (
    <>
      <Show when="signed-in">
        {isAdmin ? <AdminDashboard /> : (
          <div className="flex min-h-screen items-center justify-center bg-[#0a0a12]">
            <div className="text-center font-mono">
              <div className="text-red-400 text-lg mb-2">Access Denied</div>
              <div className="text-slate-500 text-sm">Admin privileges required.</div>
              <a href={basePath || "/"} className="text-purple-400 text-sm mt-4 block hover:text-purple-300">← Return home</a>
            </div>
          </div>
        )}
      </Show>
      <Show when="signed-out"><Redirect to="/" /></Show>
    </>
  );
}

// ── nav overlay ─────────────────────────────────────────────

function UserNav() {
  const { user, isLoaded } = useUser();
  const { signOut } = useClerk();
  const isAdmin = user?.publicMetadata?.role === "admin";
  const [claiming, setClaiming] = useState(false);
  const [claimMsg, setClaimMsg] = useState("");

  async function claimAdmin() {
    setClaiming(true);
    setClaimMsg("");
    try {
      const res = await fetch("/api/admin/claim", { method: "POST", credentials: "include" });
      const data = await res.json();
      if (res.ok) {
        setClaimMsg("Done! Sign out and back in to activate admin.");
      } else {
        setClaimMsg(data.error ?? "Failed");
      }
    } catch {
      setClaimMsg("Request failed");
    } finally {
      setClaiming(false);
    }
  }

  if (!isLoaded || !user) return null;

  return (
    <div className="absolute top-3 right-3 z-50 flex flex-col items-end gap-1 font-mono">
      <div className="flex items-center gap-2">
        {isAdmin && (
          <a
            href={`${basePath}/admin`}
            className="text-[10px] px-2 py-1 border border-amber-900/40 text-amber-400 hover:border-amber-500 rounded transition-all"
          >
            Admin
          </a>
        )}
        {!isAdmin && (
          <button
            onClick={claimAdmin}
            disabled={claiming}
            className="text-[10px] px-2 py-1 border border-purple-900/40 text-purple-400 hover:border-purple-500 rounded transition-all disabled:opacity-50"
          >
            {claiming ? "…" : "Claim Admin"}
          </button>
        )}
        <div className="text-[10px] text-slate-600 hidden sm:block">{user.primaryEmailAddress?.emailAddress}</div>
        <button
          onClick={() => signOut()}
          className="text-[10px] px-2 py-1 border border-purple-900/40 text-purple-400 hover:border-purple-500 rounded transition-all"
        >
          Sign Out
        </button>
      </div>
      {claimMsg && (
        <div className="text-[10px] text-purple-300 bg-purple-950/80 border border-purple-900/40 rounded px-2 py-1 max-w-[220px] text-right">
          {claimMsg}
        </div>
      )}
    </div>
  );
}

// ── error boundary for Clerk load failures ─────────────────

class ClerkErrorBoundary extends Component<
  { children: ReactNode; fallback: ReactNode },
  { hasError: boolean }
> {
  constructor(props: { children: ReactNode; fallback: ReactNode }) {
    super(props);
    this.state = { hasError: false };
  }
  static getDerivedStateFromError() { return { hasError: true }; }
  render() {
    if (this.state.hasError) return this.props.fallback;
    return this.props.children;
  }
}

// ── router + provider ───────────────────────────────────────

function ClerkProviderWithRoutes() {
  const [, setLocation] = useLocation();

  return (
    <ClerkProvider
      publishableKey={clerkPubKey!}
      proxyUrl={clerkProxyUrl}
      appearance={clerkAppearance}
      signInUrl={`${basePath}/sign-in`}
      signUpUrl={`${basePath}/sign-up`}
      localization={{
        signIn: { start: { title: "Welcome back", subtitle: "Sign in to your universe" } },
        signUp: { start: { title: "Create account", subtitle: "Join the Discovery Engine" } },
      }}
      routerPush={(to) => setLocation(stripBase(to))}
      routerReplace={(to) => setLocation(stripBase(to), { replace: true })}
    >
      <UserNav />
      <Switch>
        <Route path="/" component={HomeRedirect} />
        <Route path="/universe" component={UniversePage} />
        <Route path="/sign-in/*?" component={SignInPage} />
        <Route path="/sign-up/*?" component={SignUpPage} />
        <Route path="/admin" component={AdminPage} />
      </Switch>
    </ClerkProvider>
  );
}

// In the Replit dev preview, Clerk v6 tries to load assets from
// clerk.<replit-dev-domain> which the sandbox can't resolve.
// Fall back to showing the simulation directly without auth gate.
function DevFallback() {
  return (
    <div className="relative">
      <div className="absolute top-3 right-3 z-50 font-mono">
        <span className="text-[9px] px-2 py-1 bg-amber-950/60 border border-amber-800/40 text-amber-500 rounded">
          Auth available in production
        </span>
      </div>
      <UniverseSimulation />
    </div>
  );
}

export default function App() {
  const [clerkFailed, setClerkFailed] = useState(clerkLoadFailed);

  useEffect(() => {
    // Poll the flag — it gets set by the unhandledrejection listener
    if (clerkLoadFailed && !clerkFailed) setClerkFailed(true);
    const id = setInterval(() => {
      if (clerkLoadFailed) { setClerkFailed(true); clearInterval(id); }
    }, 500);
    return () => clearInterval(id);
  }, [clerkFailed]);

  if (clerkFailed) return <DevFallback />;

  return (
    <WouterRouter base={basePath}>
      <ClerkErrorBoundary fallback={<DevFallback />}>
        <ClerkProviderWithRoutes />
      </ClerkErrorBoundary>
    </WouterRouter>
  );
}
