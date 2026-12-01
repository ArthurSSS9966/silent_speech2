"""Opt-in loopback diagnostic routes around the unchanged inference/TTS service."""

import json
import os
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse

from mona_runtime.assets import sha256
from mona_runtime.service import create_app


def create_e2e_app(root: Path):
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    bundle = Path(manifest["candidate"])
    if sha256(bundle) != manifest["candidate_sha256"]:
        raise ValueError("Candidate changed after E2E preparation")
    os.environ["MONA_FIXTURE"] = str(root / "fixtures/00.json")
    app = create_app(bundle, root / "audio")
    web = Path(__file__).parent / "web"

    @app.get("/e2e")
    async def console() -> HTMLResponse:
        html = (web / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(html.replace("</body>", '<script src="/e2e-client.js"></script></body>'))

    @app.get("/e2e-client.js")
    async def client() -> FileResponse:
        return FileResponse(web / "e2e-client.js", media_type="text/javascript")

    @app.get("/e2e-audio-worklet.js")
    async def worklet() -> FileResponse:
        return FileResponse(web / "e2e-audio-worklet.js", media_type="text/javascript")

    @app.get("/e2e-config")
    async def config() -> dict:
        return dict(records=len(manifest["records"]), token=manifest["token"],
                    protocol=manifest["protocol"], model_sha256=manifest["candidate_sha256"])

    @app.get("/e2e-fixture/{index}")
    async def fixture(index: int) -> FileResponse:
        if not 0 <= index < len(manifest["records"]):
            raise HTTPException(404, "Unknown diagnostic recording")
        path = root / "fixtures" / f"{index:02d}.json"
        if sha256(path) != manifest["records"][index]["fixture_sha256"]:
            raise HTTPException(409, "Diagnostic input changed")
        return FileResponse(path, media_type="application/json")

    @app.post("/e2e-observation/{index}")
    async def observation(index: int, request: Request) -> dict:
        origin = request.headers.get("origin")
        if (origin != f"http://{request.headers.get('host')}"
                or request.headers.get("x-e2e-token") != manifest["token"]):
            raise HTTPException(403, "Same-origin diagnostic token required")
        if not 0 <= index < len(manifest["records"]):
            raise HTTPException(404, "Unknown recording")
        body = await request.body()
        if len(body) > 2000000:
            raise HTTPException(413, "Observation too large")
        value = json.loads(body)
        if value.get("recording_index") != index or "samples" in value or "reference" in value:
            raise HTTPException(400, "Measurement-only observation required")
        path = root / "observations" / f"{index:02d}.json"
        try:
            with path.open("x", encoding="utf-8") as file:
                json.dump(value, file)
        except FileExistsError:
            raise HTTPException(409, "Preserve existing observation")
        return dict(saved=True)

    return app


app = create_e2e_app(Path(os.environ.get("MONA_E2E_ROOT", "prepared/browser-e2e-20261026-v1")))
