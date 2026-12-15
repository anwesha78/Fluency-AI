"use client";

import { useEffect, useState } from "react";

const LINKS = [
  ["Samples", "#samples"],
  ["How it works", "#how"],
  ["Demo", "#demo"],
  ["Results", "#results"],
  ["Privacy", "#privacy"],
] as const;

export function Logo({ className = "" }: { className?: string }) {
  // Three uneven bars resolving into one smooth stroke: stutter → fluent.
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <rect width="32" height="32" rx="9" className="fill-accent" />
      <g className="fill-on-accent">
        <rect x="7" y="12" width="2.6" height="8" rx="1.3" />
        <rect x="11.2" y="9" width="2.6" height="14" rx="1.3" />
        <rect x="15.4" y="12" width="2.6" height="8" rx="1.3" />
      </g>
      <path d="M19.5 16c1.6-5 3.2-5 4.8 0s3.2 5 4.8 0" className="stroke-on-accent" strokeWidth="2.4" fill="none" strokeLinecap="round" />
    </svg>
  );
}

export function ThemeToggle() {
  const [dark, setDark] = useState<boolean | null>(null);
  useEffect(() => setDark(document.documentElement.classList.contains("dark")), []);
  const flip = () => {
    const d = !document.documentElement.classList.contains("dark");
    document.documentElement.classList.toggle("dark", d);
    localStorage.setItem("theme", d ? "dark" : "light");
    setDark(d);
  };
  return (
    <button
      type="button"
      onClick={flip}
      aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
      className="grid h-9 w-9 place-items-center rounded-full border border-line text-muted transition hover:text-fg"
    >
      <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        {dark ? (
          <>
            <circle cx="12" cy="12" r="4" />
            <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
          </>
        ) : (
          <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" />
        )}
      </svg>
    </button>
  );
}

export function Nav() {
  return (
    <header className="sticky top-0 z-40 border-b border-line/60 bg-bg/80 backdrop-blur">
      <nav aria-label="Main" className="mx-auto flex h-16 max-w-6xl items-center justify-between px-5">
        <a href="#top" className="flex items-center gap-2.5 font-display text-lg font-semibold tracking-tight">
          <Logo className="h-7 w-7" />
          Fluency AI
        </a>
        <ul className="hidden items-center gap-7 text-sm text-muted md:flex">
          {LINKS.map(([t, h]) => (
            <li key={h}>
              <a href={h} className="transition hover:text-fg">
                {t}
              </a>
            </li>
          ))}
        </ul>
        <div className="flex items-center gap-2">
          <ThemeToggle />
          <a
            href="#demo"
            className="hidden rounded-full bg-fg px-4 py-2 text-sm font-medium text-bg transition hover:opacity-90 sm:inline-block"
          >
            Try the demo
          </a>
        </div>
      </nav>
    </header>
  );
}
