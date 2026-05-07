import type { Metadata } from "next";

import "./globals.css";

export const metadata: Metadata = {
  title: "BrainEncoder-0",
  description: "Local synthetic research dashboard for BrainEncoder-0"
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
