# TelcoChurn Intelligence — Frontend

React 19 + TypeScript + Vite + Tailwind CSS v4 web interface for the TelcoChurn Intelligence platform.

## Scripts

```powershell
npm run dev      # Start Vite development server (http://localhost:5173)
npm run lint     # Run Oxlint static analysis
npm run test     # Run Vitest + React Testing Library unit suite
npm run build    # Type-check with TypeScript and build production bundle
```

## Configuration

Copy `.env.example` to `.env` to override `VITE_API_BASE_URL` during local development (defaults to `http://127.0.0.1:8000` when unset). In containerized deployments, `VITE_API_BASE_URL=""` routes `/health` and `/api/*` requests through the same-origin Nginx reverse proxy.
