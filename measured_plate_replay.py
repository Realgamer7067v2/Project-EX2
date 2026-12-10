"""Schema and bounded same-origin serving for the measured plate replay."""

import hashlib
from pathlib import Path
import re
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field


BASE_COMMIT = "c2116cc40f09345b02ebf9cebe43a983119c1e37"
CASE_SPECS = {"recovery": (31051, "mixed"), "severe": (58043, "severe")}
METHODS = {"first7": 7, "offline_all": 36}
MAX_PNG_BYTES = 48 * 1024
PNG_HEADER = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00\x01\x22\x00\x00\x00\x52"


def asset_ids(case):
    return [f"{case}-raw-{index:02d}" for index in range(36)]


class Method(BaseModel):
    asset: str
    ocr: str = Field(max_length=18)
    indices: list[int] = Field(max_length=36)


class ReplayCase(BaseModel):
    seed: int
    condition: Literal["mixed", "severe"]
    truth: str = Field(pattern=r"^[A-Z0-9]{6}$")
    verdict: Literal["review_only", "unreadable"]
    accepted_id: None = None
    raw_crops: list[str] = Field(min_length=36, max_length=36)
    methods: dict[Literal["first7", "offline_all"], Method]


class ModelEvidence(BaseModel):
    engine: Literal["FastPlateOCR"]
    version: Literal["1.1.0"]
    onnxruntime_version: str = Field(max_length=30)
    model: Literal["cct-s-v2-global-model"]
    providers: list[Literal["CPUExecutionProvider"]] = Field(min_length=1, max_length=1)
    sha256: dict[str, str]


class Manifest(BaseModel):
    schema_version: Literal[1]
    fixture: Literal["plate_long_burst_demo"]
    backend_commit: Literal[BASE_COMMIT]
    supported_cases_searched: Literal[9]
    supported_improvements: int = Field(ge=1, le=9)
    ocr: ModelEvidence
    cases: dict[Literal["recovery", "severe"], ReplayCase]
    images: dict[str, str]


def read_bounded(root, filename, limit):
    file = root / filename
    if file.is_symlink() or not file.is_file():
        raise ValueError("Missing or indirect replay asset.")
    with file.open("rb") as source:
        content = source.read(limit + 1)
    if len(content) > limit:
        raise ValueError("Replay asset exceeds its size limit.")
    return content


def load_replay(root):
    # The artifact paths are generated from a fixed case/method list. The
    # manifest can attest to those files but cannot name additional paths.
    from plate_long_burst_demo import CCT_HASHES

    manifest = Manifest.model_validate_json(read_bounded(root, "manifest.json", 32 * 1024))
    if manifest.ocr.sha256 != CCT_HASHES or set(manifest.cases) != set(CASE_SPECS):
        raise ValueError("Unexpected replay provenance.")
    ids = set()
    for key, (seed, condition) in CASE_SPECS.items():
        case = manifest.cases[key]
        if ((case.seed, case.condition) != (seed, condition) or case.raw_crops != asset_ids(key)
                or set(case.methods) != set(METHODS)):
            raise ValueError("Unexpected replay case.")
        ids.update(case.raw_crops)
        for method, count in METHODS.items():
            entry = case.methods[method]
            if (entry.asset != f"{key}-{method}" or entry.indices != list(range(count))
                    or re.fullmatch(r"[A-Z0-9]*", entry.ocr) is None):
                raise ValueError("Unexpected replay method.")
            ids.add(entry.asset)
        if key == "recovery" and (case.verdict != "review_only"
                or case.methods["first7"].ocr == case.truth or case.methods["offline_all"].ocr != case.truth):
            raise ValueError("Recovery case does not match its verdict.")
        if key == "severe" and case.verdict != "unreadable":
            raise ValueError("Severe control must remain unreadable.")

    if ids != set(manifest.images):
        raise ValueError("Unexpected replay image list.")
    images = {}
    for asset in ids:
        data = read_bounded(root, f"{asset}.png", MAX_PNG_BYTES)
        if not data.startswith(PNG_HEADER) or hashlib.sha256(data).hexdigest() != manifest.images[asset]:
            raise ValueError("Replay image failed verification.")
        images[asset] = data
    return manifest.model_dump(), images


def install_replay(app, root, web, *, replay_only=False):
    try:
        manifest, images = load_replay(root)
    except (OSError, ValueError):
        manifest, images = None, {}

    headers = {
        "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'"
    }

    @app.get("/measured-plate-replay")
    def replay_page():
        page = web / "measured-replay.html"
        if replay_only:
            html = page.read_text(encoding="utf-8")
            return HTMLResponse(html.replace('<a href="/">← Vision Workbench</a>', ''), headers=headers)
        return FileResponse(page, headers=headers)

    if replay_only:
        app.add_api_route("/", replay_page, methods=["GET"])

        @app.get("/assets/{name}")
        def replay_static(name: str):
            if name not in {"measured-replay.js", "measured-replay.css"}:
                raise HTTPException(404, "Replay asset unavailable.")
            return FileResponse(web / name)

    @app.get("/api/measured-replay")
    def replay_manifest():
        if manifest is None:
            return JSONResponse({"detail": "Measured replay unavailable. Generate a valid bundle and restart Workbench."},
                                status_code=503)
        return manifest

    @app.get("/api/measured-replay/image/{asset}")
    def replay_image(asset: str):
        if asset not in images:
            raise HTTPException(404, "Replay image unavailable.")
        return Response(images[asset], media_type="image/png")
