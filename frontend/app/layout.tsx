
import type { Metadata } from "next";
import { Inter, Plus_Jakarta_Sans } from "next/font/google";
import SiteHeader from "@/components/SiteHeader";
import SiteFooter from "@/components/SiteFooter";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  variable: "--font-jakarta",
  display: "swap",
});

export const metadata: Metadata = {
  metadataBase: new URL(
    process.env.NEXT_PUBLIC_SITE_URL || "http://localhost:3000"
  ),

  title: "G - Care | Klasifikasi Citra Endoskopi",
  description:
    "Platform klasifikasi citra endoskopi GERD dan Normal menggunakan EfficientNetB5 dengan visualisasi Grad-CAM.",

  openGraph: {
    title: "G - Care | AI Endoscopy Analysis",
    description:
      "Analisis citra endoskopi berbasis AI dengan EfficientNetB5 dan visualisasi Grad-CAM.",
    siteName: "G - Care",
    images: [
      {
        url: "/logo-dark.png",
        width: 1200,
        height: 630,
        alt: "G - Care",
      },
    ],
    locale: "id_ID",
    type: "website",
  },

  twitter: {
    card: "summary_large_image",
    title: "G - Care | AI Endoscopy Analysis",
    description:
      "Analisis citra endoskopi berbasis AI.",
    images: ["/logo-dark.png"],
  },
};

// Terapkan tema tersimpan sebelum render supaya layar tidak berkedip.
const themeScript = `try{var t=localStorage.getItem("gerd.theme");if(t)document.documentElement.dataset.theme=t}catch(e){}`;

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html
      lang="id"
      className={`${inter.variable} ${jakarta.variable}`}
      suppressHydrationWarning
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body>
        <SiteHeader />
        <main>{children}</main>
        <SiteFooter />
      </body>
    </html>
  );
}
