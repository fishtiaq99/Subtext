# Deployment runbook

| Part | Service | Settings |
|---|---|---|
| Database | Supabase (free) | Run `backend/sql/schema.sql` once in the SQL editor. Use the **transaction pooler** URI as `DATABASE_URL`. |
| Backend | Render web service, Docker (free) | Blueprint `render.yaml` or New > Web Service > repo, Root Directory `backend`, Runtime Docker. Env: `GEMINI_API_KEY`, `DATABASE_URL`, `GEMINI_MODEL=gemini-3.5-flash-lite`, `ALLOWED_ORIGINS=https://<app>.vercel.app`. Health check `/health`. |
| Frontend | Vercel (free) | Import repo, Root Directory `frontend`, env `NEXT_PUBLIC_API_URL=https://<api>.onrender.com`. |
| CI/CD | GitHub Actions | Tests, frontend build and docker build on every push/PR; on `main`, calls `RENDER_DEPLOY_HOOK` (GitHub secret). Vercel deploys on push. |

Free Render services sleep after 15 minutes idle: open `https://<api>.onrender.com/health` a minute before a demo.
Logs: Render > service > Logs (one JSON line per model call). Metrics: `GET /api/stats`.
Rollback: Render > Deploys > redeploy a previous commit; Vercel > Deployments > Promote.
