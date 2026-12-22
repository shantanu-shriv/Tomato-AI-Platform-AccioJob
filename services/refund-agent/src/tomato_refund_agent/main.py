from fastapi import FastAPI

app = FastAPI(title="Tomato Refund Agent", version="0.1.0")


@app.get("/health")
async def health():
    return {"status": "ok", "service": "refund-agent"}
