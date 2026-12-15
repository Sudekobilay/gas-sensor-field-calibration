import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The dashboard calls the read-only FastAPI service under /api (see README).
// The same proxy is used by `npm run dev` and `npm run preview`.
const proxy = { '/api': 'http://127.0.0.1:8000' };

export default defineConfig({ plugins: [react()], server: { proxy }, preview: { proxy } });
