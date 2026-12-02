import React, { useEffect, useState } from 'react';
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Activity,
  BookOpen,
  Compass,
  History,
  Info,
  Languages,
  LayoutDashboard,
  LogIn,
  LogOut,
  Menu,
  Mic,
  Settings,
  ShieldAlert,
  Sparkles,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react';
import { AuroraBackground, ShinyText } from '../components/reactbits';
import { useAuth } from '../context/AuthContext';
import { useOnlineStatus } from '../hooks/useOfflinePhrasebook';
import { translationApi } from '../services/api';

const NAV_ITEMS = [
  { label: 'Overview', to: '/dashboard', icon: LayoutDashboard },
  { label: 'AI Translator', to: '/translator', icon: Languages },
  { label: 'Voice Translator', to: '/voice', icon: Mic },
  { label: 'Travel Phrasebook', to: '/phrasebook', icon: BookOpen },
  { label: 'Emergency SOS', to: '/emergency', icon: ShieldAlert },
  { label: 'History & Saved', to: '/history', icon: History },
  { label: 'Model Analytics', to: '/analytics', icon: Activity },
  { label: 'Settings', to: '/settings', icon: Settings },
];

export const AppLayout: React.FC = () => {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const isOnline = useOnlineStatus();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [backendStatus, setBackendStatus] = useState<'checking' | 'online' | 'offline'>('checking');
  const [storageLabel, setStorageLabel] = useState<string>('Checking...');
  const [isPersistentDb, setIsPersistentDb] = useState<boolean>(false);

  useEffect(() => {
    const savedTheme = localStorage.getItem('safarsetu_theme');
    if (savedTheme === 'contrast') {
      document.documentElement.classList.add('theme-contrast');
    } else {
      document.documentElement.classList.remove('theme-contrast');
    }
  }, []);

  useEffect(() => {
    let active = true;
    translationApi
      .getHealth()
      .then((res) => {
        if (active) {
          setBackendStatus('online');
          setStorageLabel(res.database?.storage_label || res.database_mode);
          setIsPersistentDb(Boolean(res.database?.is_persistent));
        }
      })
      .catch(() => {
        if (active) {
          setBackendStatus('offline');
          setStorageLabel('Unavailable');
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const handleLogout = async () => {
    await logout();
    navigate('/auth');
  };

  const activeNav = NAV_ITEMS.find((item) => location.pathname.startsWith(item.to));

  const SidebarContent = (
    <div className="flex flex-col h-full">
      <Link
        to="/"
        onClick={() => setMobileOpen(false)}
        className="flex items-center gap-3 px-4 py-5 border-b border-white/10 group"
      >
        <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-[#EF4444] via-[#DC2626] to-[#F87171] flex items-center justify-center shadow-glow transition-transform group-hover:scale-105">
          <Compass className="w-5 h-5 text-white" />
        </div>
        <div>
          <span className="font-display font-bold text-lg tracking-tight text-white block leading-none">
            SafarSetu
          </span>
          <span className="text-[11px] font-mono text-[#F87171] mt-1 block">
            Neural Travel AI
          </span>
        </div>
      </Link>

      <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
        <div className="px-3 pb-1.5 text-[10px] font-mono uppercase tracking-widest text-[#71717A]">
          Workspace
        </div>
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isEmergency = item.to === '/emergency';
          const isActive = location.pathname.startsWith(item.to);
          return (
            <NavLink
              key={item.to}
              to={item.to}
              onClick={() => setMobileOpen(false)}
              className={`relative flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors ${
                isActive
                  ? 'text-white'
                  : isEmergency
                  ? 'text-red-300 hover:bg-red-500/10 hover:text-red-200'
                  : 'text-[#9CA3AF] hover:text-white hover:bg-white/[0.04]'
              }`}
            >
              {isActive && (
                <motion.div
                  layoutId="safar-sidebar-pill"
                  transition={{ type: 'spring', stiffness: 380, damping: 32 }}
                  className={`absolute inset-0 rounded-xl border ${
                    isEmergency
                      ? 'bg-red-500/15 border-red-500/40'
                      : 'bg-gradient-to-r from-[#EF4444]/20 via-[#DC2626]/15 to-[#F87171]/10 border-[#EF4444]/40 shadow-glow'
                  }`}
                />
              )}
              <Icon className="relative z-10 w-4 h-4 shrink-0" />
              <span className="relative z-10">{item.label}</span>
            </NavLink>
          );
        })}

        <div className="pt-4 mt-4 border-t border-white/10">
          <NavLink
            to="/about"
            onClick={() => setMobileOpen(false)}
            className={({ isActive }) =>
              `flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors ${
                isActive
                  ? 'bg-white/10 text-white'
                  : 'text-[#9CA3AF] hover:text-white hover:bg-white/[0.04]'
              }`
            }
          >
            <Info className="w-4 h-4" />
            <span>Architecture & About</span>
          </NavLink>
        </div>
      </nav>

      {/* Telemetry Box */}
      <div className="p-4 border-t border-white/10">
        <div className="rounded-xl bg-[#090A0D]/85 border border-white/10 p-3.5 text-xs space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[#9CA3AF]">API Engine</span>
            <span
              className={`inline-flex items-center gap-1.5 font-medium ${
                backendStatus === 'online'
                  ? 'text-[#22C55E]'
                  : backendStatus === 'offline'
                  ? 'text-[#EF4444]'
                  : 'text-[#9CA3AF]'
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  backendStatus === 'online'
                    ? 'bg-[#22C55E] animate-pulse'
                    : backendStatus === 'offline'
                    ? 'bg-[#EF4444]'
                    : 'bg-slate-400 animate-pulse'
                }`}
              />
              {backendStatus === 'online' ? 'Online' : backendStatus === 'offline' ? 'Offline' : 'Checking'}
            </span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="text-[#9CA3AF]">Storage</span>
            <span
              title={storageLabel}
              className={`font-medium truncate max-w-[130px] ${
                backendStatus === 'offline'
                  ? 'text-[#9CA3AF]'
                  : isPersistentDb
                  ? 'text-[#22C55E]'
                  : 'text-amber-300'
              }`}
            >
              {backendStatus === 'online'
                ? isPersistentDb
                  ? 'MongoDB Atlas/Local'
                  : 'Dev Mock Storage'
                : storageLabel}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[#9CA3AF]">Network</span>
            <span className="inline-flex items-center gap-1 text-[#D1D5DB]">
              {isOnline ? (
                <Wifi className="w-3.5 h-3.5 text-[#F87171]" />
              ) : (
                <WifiOff className="w-3.5 h-3.5 text-amber-400" />
              )}
              {isOnline ? 'Connected' : 'Offline Cache'}
            </span>
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#090A0D] text-[#F9FAFB] flex relative">
      <AuroraBackground subtle />

      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 bg-[#101216]/90 backdrop-blur-2xl border-r border-white/10 z-30">
        {SidebarContent}
      </aside>

      {/* Mobile Drawer */}
      <AnimatePresence>
        {mobileOpen && (
          <>
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setMobileOpen(false)}
              className="fixed inset-0 bg-black/70 backdrop-blur-sm z-40 lg:hidden"
            />
            <motion.aside
              initial={{ x: -280 }}
              animate={{ x: 0 }}
              exit={{ x: -280 }}
              transition={{ type: 'spring', damping: 28, stiffness: 280 }}
              className="fixed inset-y-0 left-0 w-72 bg-[#101216] border-r border-white/10 z-50 lg:hidden"
            >
              <button
                type="button"
                aria-label="Close navigation"
                onClick={() => setMobileOpen(false)}
                className="absolute top-4 right-4 p-2 rounded-lg text-[#9CA3AF] hover:text-white hover:bg-white/10"
              >
                <X className="w-5 h-5" />
              </button>
              {SidebarContent}
            </motion.aside>
          </>
        )}
      </AnimatePresence>

      {/* Main Content Area */}
      <div className="relative z-10 flex-1 lg:pl-64 flex flex-col min-w-0">
        <header className="sticky top-0 z-20 h-16 bg-[#090A0D]/75 backdrop-blur-2xl border-b border-white/10 px-4 sm:px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation"
              onClick={() => setMobileOpen(true)}
              className="lg:hidden p-2 rounded-xl border border-white/10 bg-[#17191F] text-[#F9FAFB]"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-xs truncate">
              <Sparkles className="w-3.5 h-3.5 text-[#F87171] shrink-0" />
              <span className="font-medium text-white hidden sm:inline">
                {activeNav?.label || 'SafarSetu'}
              </span>
              <span className="text-[#52525B] hidden sm:inline">/</span>
              <ShinyText
                text="Seq2Seq Bahdanau & Luong NMT"
                className="text-xs font-mono hidden md:inline"
              />
            </div>
          </div>

          <div className="flex items-center gap-2.5 sm:gap-3 shrink-0">
            <Link
              to="/emergency"
              className="inline-flex items-center gap-1.5 rounded-xl bg-red-500/15 border border-red-500/40 px-3 py-1.5 text-xs font-semibold text-red-200 hover:bg-red-500/25 transition-colors"
            >
              <ShieldAlert className="w-3.5 h-3.5 text-red-400" />
              <span>SOS</span>
            </Link>

            {user ? (
              <div className="flex items-center gap-2.5">
                <div className="hidden sm:flex items-center gap-2.5 rounded-xl border border-white/10 bg-[#17191F]/80 px-3 py-1">
                  <div className="w-6 h-6 rounded-full bg-gradient-to-br from-[#EF4444] to-[#F87171] flex items-center justify-center text-[11px] font-bold text-white uppercase">
                    {user.username.slice(0, 1)}
                  </div>
                  <div className="text-left leading-tight">
                    <div className="text-xs font-semibold text-white">{user.username}</div>
                    <div className="text-[10px] text-[#9CA3AF] max-w-[140px] truncate">{user.email}</div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={handleLogout}
                  className="btn-secondary !py-1.5 !px-3 text-xs"
                >
                  <LogOut className="w-3.5 h-3.5" />
                  <span className="hidden sm:inline">Logout</span>
                </button>
              </div>
            ) : (
              <Link to="/auth" className="btn-primary !py-1.5 !px-3.5 text-xs">
                <LogIn className="w-3.5 h-3.5" />
                Sign In
              </Link>
            )}
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto">
          <Outlet />
        </main>
      </div>
    </div>
  );
};
