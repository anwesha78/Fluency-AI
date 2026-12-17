"use client";

import { motion, useReducedMotion } from "framer-motion";

/** Gentle fade-in only. Nothing moves for visitors who prefer reduced motion. */
export function Fade({ children, delay = 0, className = "" }: { children: React.ReactNode; delay?: number; className?: string }) {
  const reduce = useReducedMotion();
  if (reduce) return <div className={className}>{children}</div>;
  return (
    <motion.div className={className} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 1.1, delay, ease: "easeOut" }}>
      {children}
    </motion.div>
  );
}
