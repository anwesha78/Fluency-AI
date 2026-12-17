import { Fraunces, Instrument_Serif, Inter } from "next/font/google";

const instrument = Instrument_Serif({ subsets: ["latin"], weight: "400", style: ["normal", "italic"], variable: "--font-instrument" });
const fraunces = Fraunces({ subsets: ["latin"], style: ["normal", "italic"], axes: ["SOFT", "opsz"], variable: "--font-fraunces" });
const inter = Inter({ subsets: ["latin"], variable: "--font-inter" });

// Preview-only route for choosing a hero direction. Always light, independent of the site theme.
export default function VariantsLayout({ children }: { children: React.ReactNode }) {
  return (
    <div
      className={`${instrument.variable} ${fraunces.variable} ${inter.variable} min-h-screen antialiased`}
      style={{ fontFamily: "var(--font-inter), system-ui, sans-serif", colorScheme: "light" }}
    >
      {children}
    </div>
  );
}
