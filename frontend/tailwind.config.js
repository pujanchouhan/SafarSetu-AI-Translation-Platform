/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        bg: {
          primary: '#090A0D',
          secondary: '#111318',
          card: '#181B22',
        },
        accent: {
          crimson: '#EF4444',
          scarlet: '#DC2626',
          silver: '#D1D5DB',
        },
        text: {
          primary: '#F9FAFB',
          secondary: '#9CA3AF',
        },
        status: {
          success: '#22C55E',
          danger: '#EF4444',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        display: ['Plus Jakarta Sans', 'Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
      boxShadow: {
        glow: '0 0 24px -4px rgba(239, 68, 68, 0.35)',
        'glow-crimson': '0 0 24px -4px rgba(220, 38, 38, 0.32)',
      },
    },
  },
  plugins: [],
};
