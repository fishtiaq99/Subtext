import "./globals.css";

export const metadata = {
  title: "Subtext",
  description: "Screenshot-based chat analysis and personalised reply coach",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
