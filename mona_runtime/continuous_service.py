"""Isolated continuous replay service; never selected by the default entry point."""

import json
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse

from mona_runtime.assets import sha256
from mona_runtime.persistent_tts import PersistentSapiTTS
from mona_runtime.service import create_app


def create_continuous_app(root: Path, engine_override: object | None = None,
                          tts_factory=PersistentSapiTTS):
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest["protected"].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Frozen continuous replay asset changed: {name}")
    latest = manifest["protocol"].get("speech_policy") == "latest"
    app = create_app(Path(manifest["candidate"]), root / "audio", engine_override, tts_factory,
                     latest_speech_only=latest)
    web = Path(__file__).parent / "web"

    @app.get("/continuous")
    async def console() -> HTMLResponse:
        html = (web / "index.html").read_text(encoding="utf-8")
        policy = '<script src="/latest-speech.js"></script>' if latest else ''
        return HTMLResponse(html.replace("</body>", policy + '<script src="/continuous-client.js"></script></body>'))

    @app.get("/latest-speech.js")
    async def speech_policy() -> FileResponse:
        return FileResponse(web / "latest-speech.js", media_type="text/javascript")

    @app.get("/continuous-client.js")
    async def client() -> FileResponse:
        return FileResponse(web / "continuous-client.js", media_type="text/javascript")

    @app.get("/e2e-audio-worklet.js")
    async def worklet() -> FileResponse:
        return FileResponse(web / "e2e-audio-worklet.js", media_type="text/javascript")

    @app.get("/continuous-config")
    async def config() -> dict:
        return {"protocol": manifest["protocol"], "records": len(manifest["records"]),
                "token": manifest["token"]}

    @app.get("/continuous-fixture/{index}")
    async def fixture(index: int) -> FileResponse:
        if not 0 <= index < len(manifest["records"]):
            raise HTTPException(404, "Unknown recording")
        record = manifest["records"][index]
        path = Path(record["fixture"])
        if sha256(path) != record["fixture_sha256"]:
            raise HTTPException(409, "Frozen fixture changed")
        return FileResponse(path, media_type="application/json")

    async def preserve(request: Request, path: Path) -> dict:
        if (request.headers.get("origin") != f"http://{request.headers.get('host')}"
                or request.headers.get("x-e2e-token") != manifest["token"]):
            raise HTTPException(403, "Same-origin diagnostic token required")
        body = await request.body()
        if len(body) > 2000000:
            raise HTTPException(413, "Observation too large")
        value = json.loads(body)
        if not isinstance(value, dict) or "samples" in value or "reference" in value:
            raise HTTPException(400, "Measurements only")
        try:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(value, stream)
        except FileExistsError:
            raise HTTPException(409, "Preserve existing measurement")
        return {"saved": True}

    @app.post("/continuous-observation/{index}")
    async def observation(index: int, request: Request) -> dict:
        if not 0 <= index < manifest["protocol"]["maximum_records"]:
            raise HTTPException(400, "Observation outside bounded run")
        return await preserve(request, root / "observations" / f"{index:04d}.json")

    @app.post("/continuous-summary")
    async def summary(request: Request) -> dict:
        return await preserve(request, root / "run.json")

    return app
