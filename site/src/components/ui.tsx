"use client";

import { motion, useReducedMotion } from "framer-motion";

/** Gentle fade-in when scrolled into view. No movement; nothing at all with reduced motion. */
export function Reveal({ children, delay = 0, className = "" }: { children: React.ReactNode; delay?: number; className?: string }) {
  const reduce = useReducedMotion();
  if (reduce) return <div className={className}>{children}</div>;
  return (
    <motion.div
      className={className}
      initial={{ opacity: 0 }}
      whileInView={{ opacity: 1 }}
      viewport={{ once: true, margin: "-60px" }}
      transition={{ duration: 0.9, delay, ease: "easeOut" }}
    >
      {children}
    </motion.div>
  );
}

export function SectionHead({ id, kicker, title, children }: { id: string; kicker: string; title: React.ReactNode; children?: React.ReactNode }) {
  return (
    <Reveal className="mx-auto max-w-3xl text-center">
      <p className="text-[13px] uppercase tracking-[0.18em] text-muted">{kicker}</p>
      <h2 id={`${id}-title`} className="serif mt-5 text-[42px] leading-[1.05] tracking-[-0.01em] sm:text-[56px]">
        {title}
      </h2>
      {children && <div className="mx-auto mt-6 max-w-2xl text-[17px] leading-[1.7] text-muted">{children}</div>}
    </Reveal>
  );
}

export function Card({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return <div className={`min-w-0 rounded-[22px] border border-line bg-surface shadow-soft ${className}`}>{children}</div>;
}
