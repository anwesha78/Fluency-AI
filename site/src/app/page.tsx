import { Demo } from "@/components/Demo";
import { Footer } from "@/components/Footer";
import { Hero } from "@/components/Hero";
import { HowItWorks } from "@/components/HowItWorks";
import { Nav } from "@/components/Nav";
import { Privacy } from "@/components/Privacy";
import { Results } from "@/components/Results";
import { Samples } from "@/components/Samples";

export default function Home() {
  return (
    <>
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-surface focus:px-4 focus:py-2"
      >
        Skip to content
      </a>
      <Nav />
      <main id="main">
        <Hero />
        <Samples />
        <HowItWorks />
        <Demo />
        <Results />
        <Privacy />
      </main>
      <Footer />
    </>
  );
}
