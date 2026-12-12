import shutil
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from fastapi.params import Form

from watchfiles.cli import resolve_path

from src.types.disease_types import DiseaseType
from src.api.schemas import IngestJobResponse
from src.api.jobs import IngestJob
from src.api.dependecies import get_container
from src.container import Container
from src.utils.helpers import get_logger

ingest_router = APIRouter(prefix="/ingest", tags=["ingest"])

MAX_MB = 200
MAX_FILE_SIZE_BYTES = MAX_MB * 1024 * 1024


log = get_logger("api")


def _run_ingest(container: Container,collection_name:str, job: IngestJob, paths: list[Path]):
    """Runs in the background after the response has been sent."""
    log.info(f"paths ----- {paths}")
    job.status = "RUNNING"
    try:
        docs = container.get_dataloader.load_pdfs(paths)
        if not docs:
            raise ValueError("No readable text found (scanned PDF?)")
        result = container.ingestion_service.ingest_request(collection_name,docs)
        job.chunks, job.status = result, "SUCCESS"
    except Exception as e:
        job.status, job.error = "failed", str(e)
        log.exception(f"Job {job.id} failed")

def _to_response(job: IngestJob) -> IngestJobResponse:
    return IngestJobResponse(job_id=job.id, status=job.status, files=job.files,
                             chunks=job.chunks, error=job.error)


@ingest_router.post("/upload", tags=["upload"])
def upload_pdfs(
        background: BackgroundTasks,
        disease_type: Annotated[DiseaseType, Form(description="Select the disease category")],
        files: list[UploadFile] = File(...,description="Upload one of more files"),
        container: Container = Depends(get_container),
):
    collection_name = disease_type.value
    upload_dir = resolve_path(container.cfg["types"]["dir"]) / "upload"
    upload_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"Uploading {len(files)} files")
    saved: list[Path] = []
    for file in files:
        # --- validate ---
        if not file.filename or not file.filename.lower().endswith((".pdf", ".PDF")):
            raise HTTPException(status_code=400, detail="Invalid file type")
        if file.content_type not in ("application/pdf", "application/octet-stream"):
            raise HTTPException(400, f"'{file.filename}' has type {file.content_type}")

        destination = upload_dir / Path(file.filename).name
        with open(destination, "wb") as out:
            shutil.copyfileobj(file.file, out)
        log.info(f"Uploaded {len(saved)} files size: {destination.stat().st_size}")
        if destination.stat().st_size > MAX_FILE_SIZE_BYTES:
            destination.unlink()
            raise HTTPException(413, f"'{file.filename}' is larger than {MAX_MB} MB")

        saved.append(destination)

        # --- queue background work, respond immediately ---
    job = container.jobs.create_job([p.name for p in saved])
    background.add_task(_run_ingest,container,collection_name, job, saved)
    return  _to_response(job)

@ingest_router.post("/jobs/{job_id}", tags=["jobs"])
def job_status(job_id:str,container: Container = Depends(get_container)):
    job = container.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return  _to_response(job)

@ingest_router.post("", response_model=IngestJobResponse, status_code=202)
def ingest_data_folder(background: BackgroundTasks,
                       container: Container = Depends(get_container)):
    """Re-ingest every PDF already in types/."""
    paths = sorted(resolve_path(container.cfg["types"]["dir"]).glob("**/*.pdf"))
    job = container.jobs.create_job([p.name for p in paths])
    background.add_task(_run_ingest, container, job, paths)
    return _to_response(job)