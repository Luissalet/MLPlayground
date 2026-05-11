/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        // Neutral palette for a clean research-tool aesthetic
        bg: {
          DEFAULT: "#0B0D10",
          elevated: "#131620",
          subtle: "#1A1E2B",
        },
        border: {
          DEFAULT: "#262B3A",
          strong: "#353B4D",
        },
        accent: {
          DEFAULT: "#6366F1", // indigo
          hover: "#4F46E5",
          muted: "#3730A3",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "Menlo", "monospace"],
      },
    },
  },
  plugins: [],
};
