import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

const API = process.env.UCIP_API_URL ?? 'http://127.0.0.1:8000'

export default defineConfig({
  base: '/',
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: { '/api': { target: API, changeOrigin: false } },
  },
  preview: {
    port: 4173,
    proxy: { '/api': { target: API, changeOrigin: false } },
  },
  build: {
    outDir: 'dist',
    chunkSizeWarningLimit: 5000,
    rollupOptions: {
      output: {
        manualChunks(id: string) {
          if (id.includes('plotly.js-dist-min')) return 'plotly'
          if (id.includes('node_modules/cytoscape')) return 'cytoscape'
          if (id.includes('node_modules/katex')) return 'katex'
          if (id.includes('@xyflow')) return 'xyflow'
          return undefined
        },
      },
    },
  },
})
