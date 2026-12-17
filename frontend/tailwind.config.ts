import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        ink: "#191817",
        paper: "#f7f5f0",
        accent: "#ed684c",
      },
      fontFamily: { sans: ["Arial", "sans-serif"] },
    },
  },
  plugins: [],
};

export default config;
