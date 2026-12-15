from pydantic import BaseModel, Field


class InvalidImage(BaseModel):
    id: int = Field(..., title="Id")  # noqa: A003
    error: str = Field(..., title="Error")
    reason: str | None = Field(None, title="Reason")


class EstimationResponse(BaseModel):
    job_cost: float = Field(..., title="Job Cost")
    credits_before_job: float = Field(..., title="Credits Before Job")
    credits_after_job: float = Field(..., title="Credits After Job")
    invalid_images: list[InvalidImage] | None = Field(None, title="Invalid Images")


class SubmissionResponse(BaseModel):
    ticket_id: str = Field(..., title="Ticket Id")
    job_cost: float | None = Field(None, title="Job Cost")
    credits_before_job: float | None = Field(None, title="Credits Before Job")
    credits_after_job: float | None = Field(None, title="Credits After Job")


class ImageOutput(BaseModel):
    image_id: int = Field(..., title="Image Id")
    repository_id: int | None = Field(None, title="Repository Id")
    status: str = Field(..., title="Status")  # Assuming 'status' uses a fixed set of string values
    model: str | None = Field(None, title="Model")
    patch_size: int | None = Field(None, title="Patch Size")
    grid_rows: int | None = Field(None, title="Grid Rows")
    grid_cols: int | None = Field(None, title="Grid Cols")
    pad_height: int | None = Field(None, title="Pad Height")
    pad_width: int | None = Field(None, title="Pad Width")
    mpp: float | None = Field(None, title="Mpp")
    embeddings_url: str | None = Field(None, title="Embeddings Url")
    error_message: str | None = Field(None, title="Error Message")


class ThumbnailImageOutput(BaseModel):
    image_id: int = Field(..., title="Image Id")
    repository_id: int | None = Field(None, title="Repository Id")
    status: str = Field(..., title="Status")  # Assuming 'status' uses a fixed set of string values
    thumb_url: str | None = Field(None, title="Thumbnail Url")
    thumb_mpp: float | None = Field(None, title="Thumbnail Mpp")
    error_message: str | None = Field(None, title="Error Message")


class StatusResponse(BaseModel):
    status: str = Field(..., title="Status")
    progress: float | None = Field(None, title="Progress")
    finished: int | None = Field(None, title="Finished")
    failed: int | None = Field(None, title="Failed")
    queued: int | None = Field(None, title="Queued")
    processing: int | None = Field(None, title="Processing")


class JobOutput(BaseModel):
    images: list[ImageOutput] | None = Field(None, title="Images")


class ThumbnailsJobOutput(BaseModel):
    thumbnails: list[ThumbnailImageOutput] | None = Field(None, title="Thumbnail Images")


class ModelInfo(BaseModel):
    model: str = Field(..., title="Model")
    display_name: str = Field(..., title="Display Name")
    patch_size: int = Field(..., title="Patch Size")
    embedding_dimension: int = Field(..., title="Embedding Dimension")
    license: str | None = Field(None, title="License")  # noqa: A003
    license_url: str | None = Field(None, title="License Url")
    huggingface_url: str | None = Field(None, title="Huggingface Url")
    paper_url: str | None = Field(None, title="Paper Url")
    notes: str | None = Field(None, title="Notes")


class ModelsListResponse(BaseModel):
    models: list[ModelInfo] = Field(..., title="Models")


class Pagination(BaseModel):
    total_items: int | None = Field(None, title="Total Items")


class ImageEmbeddingsPage(BaseModel):
    data: list[ImageOutput] = Field(..., title="Data")
    pagination: Pagination = Field(..., title="Pagination")


class StatusSummaryInvalidInput(BaseModel):
    input: int = Field(..., title="Input")  # noqa: A003
    reason: str = Field(..., title="Reason")


class StatusSummaryExclusionReasons(BaseModel):
    no_mpp: int = Field(0, title="No Mpp")
    mpp_too_low: int = Field(0, title="Mpp Too Low")


class StatusSummaryExclusions(BaseModel):
    total: int = Field(..., title="Total")
    reasons: StatusSummaryExclusionReasons = Field(..., title="Reasons")


class StatusSummaryResponse(BaseModel):
    model: str = Field(..., title="Model")
    mpp: float = Field(..., title="Mpp")
    requested_images: int = Field(..., title="Requested Images")
    eligible_images: int = Field(..., title="Eligible Images")
    available: int = Field(..., title="Available")
    in_progress: int = Field(..., title="In Progress")
    missing: int = Field(..., title="Missing")
    failed: int = Field(..., title="Failed")
    invalid_inputs: list[StatusSummaryInvalidInput] = Field(default_factory=list, title="Invalid Inputs")
    excluded: StatusSummaryExclusions = Field(..., title="Excluded")


class JobListItem(BaseModel):
    ticket_id: str = Field(..., title="Ticket Id")
    mpp: float = Field(..., title="Mpp")
    model: str = Field(..., title="Model")
    number_of_slides: int = Field(..., title="Number Of Slides")
    status: str = Field(..., title="Status")
