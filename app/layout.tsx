import type { Metadata } from "next";
import { IBM_Plex_Mono, IBM_Plex_Sans_KR } from "next/font/google";
import "./globals.css";

// Self-hosted at build time by next/font, so the desktop app needs no network for fonts.
const plexSans = IBM_Plex_Sans_KR({
  variable: "--font-app-sans",
  weight: ["400", "500", "600", "700"],
  subsets: ["latin"],
  preload: false,
});

const plexMono = IBM_Plex_Mono({
  variable: "--font-app-mono",
  weight: ["400", "500"],
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Passaggio — Audio to MIDI Workspace",
  description:
    "An audio-to-MIDI workspace for transcription, stem separation, MIDI editing, and performance preparation.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${plexSans.variable} ${plexMono.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
