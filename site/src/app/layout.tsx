import type { Metadata, Viewport } from "next";
import { Instrument_Serif, Inter } from "next/font/google";
import "./globals.css";

const serif = Instrument_Serif({ subsets: ["latin"], weight: "400", style: ["normal", "italic"], variable: "--font-serif", display: "swap" });
const body = Inter({ subsets: ["latin"], variable: "--font-body", display: "swap" });

const SITE = process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000";
const description =
  "Fluency AI finds stuttering in a recording, corrects the words and speaks them again fluently in the speaker's own voice. A final-year B.Tech project with open results.";

export const metadata: Metadata = {
  metadataBase: new URL(SITE),
  title: "Fluency AI: speak freely, sound like yourself",
  description,
  openGraph: {
    title: "Fluency AI: speak freely, sound like yourself",
    description,
    images: [{ url: "/og.png", width: 1200, height: 630, alt: "Fluency AI: speak freely, sound like yourself" }],
    type: "website",
  },
  twitter: { card: "summary_large_image", images: ["/og.png"] },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#faf9f6" },
    { media: "(prefers-color-scheme: dark)", color: "#12161c" },
  ],
};

// Light by default. Dark only if the visitor chose it on this site before.
const themeScript = `try{document.documentElement.classList.toggle('dark',localStorage.getItem('theme')==='dark')}catch(e){}`;

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" suppressHydrationWarning className={`${serif.variable} ${body.variable}`}>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body>{children}</body>
    </html>
  );
}
