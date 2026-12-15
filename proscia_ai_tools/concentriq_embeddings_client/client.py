import base64
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from proscia_ai_tools.concentriq_embeddings_client.models import (
    EstimationResponse,
    ImageEmbeddingsPage,
    JobListItem,
    JobOutput,
    ModelsListResponse,
    StatusResponse,
    StatusSummaryResponse,
    SubmissionResponse,
    ThumbnailsJobOutput,
)

API_KEY_HEADER_NAME = "concentriq-api-key"  # pragma: allowlist secret

# Job statuses, as reported by the status endpoint.
ACTIVE_JOB_STATUSES = {"queued", "processing"}
COMPLETED_JOB_STATUSES = {"completed", "completed with errors"}
# Statuses after which nothing more will happen to the job.
TERMINAL_JOB_STATUSES = COMPLETED_JOB_STATUSES | {"failed", "expired"}


def poll_deadline(timeout: float | None) -> float | None:
    """Return the monotonic time at which polling should give up, or None to wait indefinitely."""
    return None if timeout is None else time.monotonic() + timeout


def check_poll_deadline(deadline: float | None, ticket: str, status: str, timeout: float | None) -> None:
    """Raise ``TimeoutError`` if a deadline from ``poll_deadline`` has passed."""
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError(f"Job {ticket} still {status} after {timeout} seconds")  # noqa: TRY003


def _error_message(data: object) -> str:
    """Pull a readable message out of an error body.

    The service returns ``{"detail": "..."}``, ``{"detail": {"message": "..."}}`` or, for request
    validation errors, ``{"detail": [{"loc": [...], "msg": "..."}]}``.
    """
    if isinstance(data, dict):
        for key in ("message", "error", "detail"):
            if data.get(key):
                return _error_message(data[key])
        return str(data)
    if isinstance(data, list):
        return "; ".join(item.get("msg", str(item)) if isinstance(item, dict) else str(item) for item in data)
    return str(data)


class DetailedHTTPError(requests.exceptions.HTTPError):
    """Custom HTTP error class to provide detailed error messages."""

    def __init__(self, response: requests.Response):
        self.response = response
        self.status_code = response.status_code

        try:
            self.message = _error_message(response.json())
        except ValueError:
            self.message = response.text.strip()

        super().__init__(f"{self.status_code} Error: {self.message}", response=response)


class JobNotFinishedError(DetailedHTTPError):
    """Raised when results are requested before every image in the job has finished or failed (HTTP 409)."""


class ConcentriqEmbeddingsClient:
    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        api_version: str = "v1",
        *,
        email: str | None = None,
        password: str | None = None,
        api_key: str | None = None,
    ):
        """Client for the Concentriq Embeddings service.

        Provide exactly one of the following auth methods:
          - ``token``: A JWT bearer token (from ``/api/v3/auth/token``).
          - ``email`` + ``password``: Basic auth credentials.
          - ``api_key``: A Concentriq API key.

        Args:
            base_url: The base URL of the embeddings service.
            token: JWT bearer token.
            api_version: The embeddings API version.
            email: Email for basic auth.
            password: Password for basic auth.
            api_key: Concentriq API key.
        """
        self.base_url = base_url
        self.api_version = api_version
        self.session = requests.Session()
        # GET requests are retried with backoff on rate limiting (429) and gateway errors; when the retries run
        # out, requests raises ``requests.exceptions.RetryError``. urllib3 never retries POST by default, which
        # matters here: credits are taken when a job is submitted, so a retried submit could charge twice.
        # The free POSTs (estimate, status summary) are not retried either.
        retries = Retry(total=5, backoff_factor=1, status_forcelist=[429, 502, 503, 504])
        self.session.mount("http://", HTTPAdapter(max_retries=retries))
        self.session.mount("https://", HTTPAdapter(max_retries=retries))

        has_basic = email is not None and password is not None
        has_token = token is not None
        has_api_key = api_key is not None
        provided = sum([has_basic, has_token, has_api_key])
        if provided != 1:
            raise ValueError("Provide exactly one auth method: token, email+password, or api_key.")  # noqa: TRY003

        if has_token:
            self.session.headers.update({"Authorization": f"Bearer {token}"})
        elif has_basic:
            encoded = base64.b64encode(f"{email}:{password}".encode()).decode()
            self.session.headers.update({"Authorization": f"Basic {encoded}"})
        elif has_api_key:
            self.session.headers.update({API_KEY_HEADER_NAME: api_key})

    def _url(self, path: str, thumbnails: bool = False) -> str:
        maybe_thumbnails = "/thumbnails" if thumbnails else ""
        return f"{self.base_url}/embeddings/{self.api_version}{maybe_thumbnails}/{path}"

    def _request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        response: requests.Response = getattr(self.session, method)(url, **kwargs)
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as e:
            if response.status_code == 409:
                raise JobNotFinishedError(response) from e
            raise DetailedHTTPError(response) from e
        return response

    def submit_job(self, data: dict, thumbnails: bool = False) -> SubmissionResponse:
        """Method to submit a job to the embeddings service.
        Optionally submit a job to get thumbnails.

        Credits are taken from the account's balance when the job is submitted. Only images that pass the
        service's checks are charged for; an image that then fails during processing is not refunded.
        Images that fail the checks (for example, a requested ``mpp`` finer than the slide's scanned
        resolution) are recorded in the job as failed, at no cost; call ``estimate_job_cost`` first to see
        them in ``invalid_images``.

        Args:
            data (Dict): The input data
            thumbnails (bool): Whether to get thumbnails or not (default is embeddings)
        Returns:
            SubmissionResponse: The response object

        Example (embeddings):
            data = {
                "input_type": "image_ids",
                "input": [1,2,3],
                "model": "facebook/dinov2-base",
                "mpp": 1.0
            }
            response = client.submit_job(data)
        """
        response = self._request("post", self._url("submit-job/", thumbnails), json=data)
        return SubmissionResponse(**response.json())

    def roi_selection(self, data: dict) -> SubmissionResponse:
        """Request embeddings for specific regions of interest of a slide

        Args:
            data (Dict): The input data
        Returns:
            SubmissionResponse: The response object

        Example (embeddings):
        data = {
        "image_id": 1,
        "regions": [
            {
            "height": 512,
            "width": 512,
            "x": 0,
            "y": 0
            },
            {
            "height": 512,
            "width": 512,
            "x": 512,
            "y": 0
            }
        ],
        "mpp": 0.5,
        "model": "facebook/dinov2-base"
        }
            response = client.roi_selection(data)
        """
        response = self._request("post", self._url("roi-selection/"), json=data)
        return SubmissionResponse(**response.json())

    def estimate_job_cost(self, data: dict) -> EstimationResponse:
        """Method to estimate a job cost. Nothing is charged.

        The response lists ``invalid_images``: images that would fail if submitted, with the reason
        (for example ``mpp_too_low`` or ``no_mpp``).

        Args:
            data (Dict): The input data
        Returns:
            EstimationResponse: The response object

        Example:
            data = {
                "input_type": "image_ids",
                "input": [1,2,3],
                "model": "facebook/dinov2-base",
                "mpp": 1.0
            }
            response = client.estimate_job_cost(data)
        """
        response = self._request("post", self._url("estimate-job/"), json=data)
        return EstimationResponse(**response.json())

    def status_summary(self, data: dict) -> StatusSummaryResponse:
        """Report how many of the given images already have embeddings for a model and mpp.

        Takes the same body as ``submit_job``. Nothing is charged.

        Args:
            data (Dict): The input data
        Returns:
            StatusSummaryResponse: Counts of available, in-progress, missing, failed and excluded images
        """
        response = self._request("post", self._url("status-summary/"), json=data)
        return StatusSummaryResponse(**response.json())

    def list_models(self) -> ModelsListResponse:
        """Method to list the foundation models available for creating embeddings in this deployment.

        Returns:
            ModelsListResponse: The response object
        """
        response = self._request("get", self._url("models/"))
        return ModelsListResponse(**response.json())

    def list_jobs(self) -> list[JobListItem]:
        """List the jobs submitted by the authenticated user, newest first.

        Returns:
            list[JobListItem]: The jobs
        """
        response = self._request("get", self._url("list_jobs/"))
        return [JobListItem(**job) for job in response.json()]

    def get_image_embeddings(
        self,
        image_id: int,
        model: str | list[str] | None = None,
        mpp: float | list[float] | None = None,
        status: str | list[str] | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> ImageEmbeddingsPage:
        """Get the embeddings that exist for one image across all jobs, newest first.

        Args:
            image_id (int): The Concentriq image ID
            model: Filter by one or more model names
            mpp: Filter by one or more mpp values
            status: Filter by one or more image statuses (queued, processing, finished, failed)
            offset (int): The offset for pagination
            limit (int): The page size (at most 100)

        Returns:
            ImageEmbeddingsPage: One page of results and the total count
        """
        params = {"image_id": image_id, "model": model, "mpp": mpp, "status": status, "offset": offset, "limit": limit}
        response = self._request(
            "get", self._url("embeddings"), params={k: v for k, v in params.items() if v is not None}
        )
        return ImageEmbeddingsPage(**response.json())

    def get_job_status(self, ticket: str, thumbnails: bool = False) -> StatusResponse:
        """Method to get the status of a job.

        Args:
            ticket (str): The job ticket
            thumbnails (bool): Whether to get the status of a thumbnail job or not (default is embeddings)

        Returns:
            StatusResponse: The response object
        """
        response = self._request("get", self._url(f"status/{ticket}/", thumbnails))
        return StatusResponse(**response.json())

    def fetch_results(self, ticket: str, offset: int = 0, limit: int = 100, thumbnails: bool = False) -> JobOutput:
        """Method to fetch results of a job.

        The service returns results only once every image in the job has finished or failed; before then
        this raises ``JobNotFinishedError``. Each ``embeddings_url`` is a presigned link that expires one
        hour after it is issued, so download promptly or fetch the results again for fresh links. Failed
        images carry the reason in ``error_message``.

        Args:
            ticket (str): The job ticket
            offset (int): The offset for pagination
            limit (int): The page size (at most 1000)

        Returns:
            JobOutput: The response object

        """
        url = self._url(f"results/{ticket}/", thumbnails) + f"?offset={offset}&limit={limit}"
        response = self._request("get", url)
        if thumbnails:
            return ThumbnailsJobOutput(**response.json())
        else:
            return JobOutput(**response.json())

    def poll_for_completion_and_fetch_results(
        self, ticket: str, check_interval: int = 5, timeout: float | None = None
    ) -> JobOutput:
        """Polls job status and fetches results once the job has finished.

        Args:
            ticket (str): The job ticket
            check_interval (int): The interval in seconds between status checks
            timeout (float, optional): Give up after this many seconds and raise ``TimeoutError``.
                Defaults to waiting indefinitely.

        Returns:
            JobOutput: The response object. Empty if the job expired (its results were already deleted).
        """
        deadline = poll_deadline(timeout)
        while True:
            status = self.get_job_status(ticket)
            if status.status in TERMINAL_JOB_STATUSES:
                break
            check_poll_deadline(deadline, ticket, status.status, timeout)
            time.sleep(check_interval)  # Wait before the next status check

        if status.status == "expired":
            return JobOutput(images=[])

        # Fetch all results
        all_results = []
        offset = 0
        limit = 1000
        while True:
            results = self.fetch_results(ticket, offset, limit)
            all_results.extend(results.images or [])
            if len(results.images or []) < limit:
                break
            offset += limit

        return JobOutput(images=all_results)
