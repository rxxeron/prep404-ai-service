# Prep404 AI Tutor & Question Variant Generator Service (`prep404-ai-service`)

Standalone Prep404 microservice running on port `4044` behind `prep404-gateway` (`:4040`).

## Local Development
```bash
cp .env.example .env
npm install
npm run dev
```

## Production Build & Docker
```bash
npm run build
docker build -t prep404-ai-service:latest .
```

## Health Check
`GET http://localhost:4044/health`
