import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Manga Việt — Dịch truyện tranh",
  description: "Dịch manga, manhwa, manhua và comic sang tiếng Việt bằng Gemini.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="vi">
      <body>{children}</body>
    </html>
  );
}
