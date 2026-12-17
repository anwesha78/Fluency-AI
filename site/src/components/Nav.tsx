"use client";

import { useEffect, useState } from "react";

const LINKS = [
  ["Samples", "#samples"],
  ["How it works", "#how"],
  ["Demo", "#demo"],
  ["Research", "#results"],
  ["Privacy", "#privacy"],
] as const;

export function Wordmark() {
  return (
    <span className="serif text-[25px] leading-none tracking-[-0.01em]">
      Fluency <span className="italic text-accent">AI</span>
    </span>
  );
}

function ThemeToggle() {
  const [dark, setDark] = useState(false);
  useEffect(() => setDark(document.documentElement.classList.contains("dark")), []);
  const flip = () => {
    const d = !dark;
    document.documentElement.classList.toggle("dark", d);
    localStorage.setItem("theme", d ? "dark" : "light");
    setDark(d);
  };
  return (
    <button
      type="button"
      onClick={flip}
      aria-pressed={dark}
      aria-label="Dark mode"
      className="grid h-10 w-10 place-items-center rounded-full border border-line text-muted transition-colors hover:text-fg"
    >
      <svg viewBox="0 0 24 24" className="h-[17px] w-[17px]" fill="none" stroke="currentColor" strokeWidth="1.4" aria-hidden="true">
        {dark ? (
          <>
            <circle cx="12" cy="12" r="4" />
            <path d="M12 2.5v2M12 19.5v2M4.6 4.6l1.4 1.4M18 18l1.4 1.4M2.5 12h2M19.5 12h2M4.6 19.4L6 18M18 6l1.4-1.4" />
          </>
        ) : (
          <path d="M20.5 13.2A8.5 8.5 0 1 1 10.8 3.5a6.6 6.6 0 0 0 9.7 9.7z" />
        )}
      </svg>
    </button>
  );
}

export function Nav() {
  const [open, setOpen] = useState(false);
  return (
    <header className="sticky top-0 z-40 border-b border-line/70 bg-bg/90 backdrop-blur-md">
      <nav aria-label="Main" className="mx-auto flex h-[72px] max-w-6xl items-center justify-between px-6">
        <a href="#top" aria-label="Fluency AI, back to top">
          <Wordmark />
        </a>
        <ul className="hidden items-center gap-9 text-[14px] text-muted md:flex">
          {LINKS.map(([t, h]) => (
            <li key={h}>
              <a href={h} className="transition-colors hover:text-fg">
                {t}
              </a>
            </li>
          ))}
        </ul>
        <div className="flex items-center gap-2.5">
          <ThemeToggle />
          <a href="#demo" className="hidden rounded-full border border-line px-4 py-2 text-[14px] transition-colors hover:border-fg/40 sm:inline-block">
            Try the demo
          </a>
          <button
            type="button"
            className="grid h-10 w-10 place-items-center rounded-full border border-line md:hidden"
            aria-expanded={open}
            aria-controls="mobile-menu"
            aria-label="Menu"
            onClick={() => setOpen(!open)}
          >
            <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
              {open ? <path d="M6 6l12 12M18 6L6 18" /> : <path d="M4 8h16M4 16h16" />}
            </svg>
          </button>
        </div>
      </nav>
      {open && (
        <ul id="mobile-menu" className="border-t border-line px-6 py-3 md:hidden">
          {LINKS.map(([t, h]) => (
            <li key={h}>
              <a href={h} onClick={() => setOpen(false)} className="block py-3 text-[16px]">
                {t}
              </a>
            </li>
          ))}
        </ul>
      )}
    </header>
  );
}
