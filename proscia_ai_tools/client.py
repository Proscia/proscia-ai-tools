import json
import os
import time
from functools import wraps

import imageio
import numpy as np
import requests
from requests.auth import HTTPBasicAuth
from requests.models import HTTPError
from safetensors import safe_open

from proscia_ai_tools.concentriq_embeddings_client.client import (
    ACTIVE_JOB_STATUSES,
    COMPLETED_JOB_STATUSES,
    ConcentriqEmbeddingsClient,
    check_poll_deadline,
    poll_deadline,
)
from proscia_ai_tools.concentriq_embeddings_client.models import EstimationResponse, InvalidImage

DEFAULT_MODEL = "facebook/dinov2-base"


class GetException(Exception):
    """Exception raised when get request fails."""

    def __init__(self, message):
        self.message = message
        super().__init__(self.message)


class InvalidImagesError(ValueError):
    """Raised before submitting when the service reports that some images cannot be processed.

    Reasons: ``mpp_too_low`` (the requested ``mpp`` is finer than the slide's scanned resolution),
    ``no_mpp`` (the slide has no resolution recorded) and ``unresolved`` (the image does not exist or
    is not shared with this user). The service would record these images as failed, at no cost, and
    process the rest; raising here stops a job that would only partly succeed. ``invalid_images``
    holds the details.
    """

    def __init__(self, invalid_images: list[InvalidImage]):
        self.invalid_images = invalid_images
        shown = "; ".join(f"image {img.id}: {img.error.rstrip('.')}" for img in invalid_images[:10])
        more = f" (and {len(invalid_images) - 10} more)" if len(invalid_images) > 10 else ""
        reasons = {img.reason for img in invalid_images}
        steps = []
        if reasons & {"mpp_too_low", "no_mpp"}:
            steps.append("choose a coarser mpp or leave out slides with no recorded mpp")
        if "unresolved" in reasons:
            steps.append("check that the image IDs exist and are shared with this user")
        steps.append("or pass check=False to process the other images (these would be recorded as failed)")
        super().__init__(
            f"{len(invalid_images)} image(s) cannot be processed: {shown}{more}. To continue, {'; '.join(steps)}."
        )


def _report_failed(images: list[dict]) -> None:
    """Print the images that failed, with the service's reason, so a partly failed job is not silent."""
    for image in images:
        if image.get("status") == "failed":
            print(f"Image {image.get('image_id')} failed: {image.get('error_message') or 'no reason given'}")


class ClientWrapper:
    """
    A wrapper around the Concentriq Embeddings client.

    Provide exactly one of the following auth methods:
      - ``email`` + ``password``: Basic auth credentials (exchanged for a JWT).
      - ``token``: A pre-obtained JWT bearer token.
      - ``api_key``: A Concentriq API key.

    Parameters
    ----------
    url : str
        The URL of the Concentriq Embeddings endpoint.
    email : str, optional
        The email address to use for basic authentication.
    password : str, optional
        The password to use for basic authentication.
    cache_dir : str, optional
        The directory to use for caching results. Defaults to ``./data``.
    device : int, optional
        The PyTorch device index. Defaults to 0.
    api_version : str, optional
        The embeddings API version. Defaults to ``v1``.
    token : str, optional
        A pre-obtained JWT bearer token.
    api_key : str, optional
        A Concentriq API key.
    """

    def __init__(
        self,
        url: str,
        email: str | None = None,
        password: str | None = None,
        cache_dir="./data",
        device: int = 0,
        api_version="v1",
        *,
        token: str | None = None,
        api_key: str | None = None,
    ):
        self.cache_dir = cache_dir
        self.device = device
        self.base_url = url
        self.email = email
        self.password = password
        self.api_version = api_version
        self._token = token
        self._api_key = api_key

        has_basic = email is not None and password is not None
        has_token = token is not None
        has_api_key = api_key is not None
        provided = sum([has_basic, has_token, has_api_key])
        if provided != 1:
            raise ValueError("Provide exactly one auth method: email+password, token, or api_key.")  # noqa: TRY003

        if has_basic:
            self._auth_method = "basic"
        elif has_token:
            self._auth_method = "jwt"
        else:
            self._auth_method = "api_key"

        self._init_client()

    def catch_auth_exceptions(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            try:
                return func(self, *args, **kwargs)
            except HTTPError as e:
                # Only an expired or rejected token is worth a fresh login and one retry. Retrying other
                # errors would, for example, submit a job twice.
                status_code = getattr(e.response, "status_code", None)
                if self._auth_method == "basic" and status_code == 401:
                    self._init_client()
                    return func(self, *args, **kwargs)
                raise

        return wrapper

    def _init_client(self):
        if self._auth_method == "basic":
            self._get_token()
            self.client = ConcentriqEmbeddingsClient(
                base_url=self.base_url, token=self.token, api_version=self.api_version
            )
        elif self._auth_method == "jwt":
            self.token = self._token
            self.client = ConcentriqEmbeddingsClient(
                base_url=self.base_url, token=self._token, api_version=self.api_version
            )
        else:
            self.token = None
            self.client = ConcentriqEmbeddingsClient(
                base_url=self.base_url, api_key=self._api_key, api_version=self.api_version
            )

    def refresh_client_token(self):
        self._init_client()

    def _get_token(self) -> None:
        url = f"{self.base_url}/api/v3/auth/token"
        payload = {}
        response = requests.request(
            "POST", url, auth=HTTPBasicAuth(username=self.email, password=self.password), data=payload, timeout=60
        )
        response.raise_for_status()
        token = response.json().get("token")
        if not token:
            raise ValueError(f"Login to {url} succeeded but returned no token")  # noqa: TRY003
        self.token = token

    @catch_auth_exceptions
    def _submit_job(self, data: dict, thumbnails: bool = False) -> str:
        """
        Submits a job to the Concentriq Embeddings (or thumbnails) endpoint.

        Parameters
        ----------
        data (dict): The data to submit.
        thumbnails (bool, optional): Whether to submit a job to request thumbnails instead of embeddings. Defaults to False.

        Returns
        -------
        str: The ticket ID of the submitted job."""
        submit_job_response = self.client.submit_job(data, thumbnails=thumbnails)
        return submit_job_response.ticket_id

    @catch_auth_exceptions
    def _estimate(self, data: dict) -> EstimationResponse:
        return self.client.estimate_job_cost(data)

    def estimate_images(self, ids: list[int], mpp: float = 1, model: str = DEFAULT_MODEL) -> EstimationResponse:
        """
        Estimates the credit cost of embedding a list of images, without submitting anything.

        Parameters
        ----------
        ids (List[int]): The list of image IDs.
        mpp (float, optional): The microns per pixel. Defaults to 1.
        model (str, optional): The model to use. Defaults to "facebook/dinov2-base".

        Returns
        -------
        EstimationResponse: The cost, the credits before and after, and any images that would fail.
        """
        return self._estimate({"input_type": "image_ids", "input": ids, "mpp": mpp, "model": model})

    def estimate_repos(self, ids: list[int], mpp: float = 1, model: str = DEFAULT_MODEL) -> EstimationResponse:
        """
        Estimates the credit cost of embedding every image in a list of repositories, without submitting anything.

        Parameters
        ----------
        ids (List[int]): The list of repository IDs.
        mpp (float, optional): The microns per pixel. Defaults to 1.
        model (str, optional): The model to use. Defaults to "facebook/dinov2-base".

        Returns
        -------
        EstimationResponse: The cost, the credits before and after, and any images that would fail.
        """
        return self._estimate({"input_type": "repository_ids", "input": ids, "mpp": mpp, "model": model})

    def _check_then_submit(self, data: dict, check: bool) -> str:
        if check:
            invalid = self._estimate(data).invalid_images
            if invalid:
                raise InvalidImagesError(invalid)
        return self._submit_job(data)

    def embed_images(self, ids: list[int], mpp: float = 1, model: str = DEFAULT_MODEL, check: bool = True) -> str:
        """
        Embeds a list of images.

        ``mpp`` must be equal to or coarser (larger) than each slide's scanned resolution. With
        ``check=True`` the job is estimated first, and ``InvalidImagesError`` is raised instead of
        submitting if any image cannot be processed. Those images would not be charged for, but the
        job would only partly succeed.

        Parameters
        ----------
        ids (List[int]): The list of image IDs.
        mpp (float, optional): The microns per pixel. Defaults to 1.
        model (str, optional): The model to use. Defaults to "facebook/dinov2-base".
        check (bool, optional): Estimate first and refuse to submit if any image cannot be processed. Defaults to True.

        Returns
        -------
        str: The ticket ID of the submitted job.
        """
        data = {"input_type": "image_ids", "input": ids, "mpp": mpp, "model": model}
        return self._check_then_submit(data, check)

    def thumbnail_images(self, ids: list[int]) -> str:
        """
        Submits a job to produce thumbnails of a list of images.

        Parameters
        ----------
        ids (List[int]): The list of image IDs.

        Returns
        -------
        str: The ticket ID of the submitted job.
        """
        data = {"input_type": "image_ids", "input": ids}
        return self._submit_job(data, thumbnails=True)

    def thumbnail_repos(self, ids: list[int]) -> str:
        """
        Submits a job to produce thumbnails of a list of repository ids.

        Parameters
        ----------
        ids (List[int]): The list of repository IDs.

        Returns
        -------
        str: The ticket ID of the submitted job.
        """
        data = {"input_type": "repository_ids", "input": ids}
        return self._submit_job(data, thumbnails=True)

    @catch_auth_exceptions
    def embed_roi(self, image_id: int, regions: list[dict], mpp: float = 1, model: str = DEFAULT_MODEL) -> str:
        """
        Request embeddings for specific regions of interest of a slide.

        Parameters
        ----------
        image_id (int): The image_id of the requested slide.
        regions (List[Dict]): The regions of interest specified as a list of bounding boxes of the following format:
          ```[
                {
                "height": 512,
                "width": 512,
                "x": 0,
                "y": 0
                },
                ...
            ]```
            Where "x" and "y" are the top left corner of the bounding box and "height" and "width" are the dimensions of the bounding box.
            All values are defined at 7mpp resolution to be compatible with the thumbnail endpoint.
        mpp (float, optional): The microns per pixel. Defaults to 1.
        model (str, optional): The model to use. Defaults to "facebook/dinov2-base".

        Returns
        -------
        str: The ticket ID of the submitted job.
        """
        data = {"image_id": image_id, "regions": regions, "mpp": mpp, "model": model}
        return self.client.roi_selection(data).ticket_id

    def embed_repos(self, ids: list[int], mpp: float = 1, model: str = DEFAULT_MODEL, check: bool = True) -> str:
        """
        Embeds a list of repositories.

        ``mpp`` must be equal to or coarser (larger) than each slide's scanned resolution. With
        ``check=True`` the job is estimated first, and ``InvalidImagesError`` is raised instead of
        submitting if any image cannot be processed. Those images would not be charged for, but the
        job would only partly succeed.

        Parameters
        ----------
        ids (List[int]): The list of repository IDs.
        mpp (float, optional): The microns per pixel. Defaults to 1.
        model (str, optional): The model to use. Defaults to "facebook/dinov2-base".
        check (bool, optional): Estimate first and refuse to submit if any image cannot be processed. Defaults to True.

        Returns
        -------
        str: The ticket ID of the submitted job.
        """
        data = {"input_type": "repository_ids", "input": ids, "mpp": mpp, "model": model}
        return self._check_then_submit(data, check)

    @catch_auth_exceptions
    def job_status(self, ticket_id: str, thumbnails: bool = False) -> dict:
        """
        Gets the status of a job submitted to the Concentriq Embeddings endpoint.

        Parameters
        ----------
        ticket_id (str): The ticket ID of the submitted job.
        thumbnails (bool, optional): Whether the job is for thumbnails. Defaults to False.

        Returns
        -------
        Dict: The status of the job.
        """
        status_response = self.client.get_job_status(ticket_id, thumbnails=thumbnails)
        return status_response

    @catch_auth_exceptions
    def list_models(self) -> dict:
        """
        Lists the foundation models available for creating embeddings in this deployment.

        Returns
        -------
        Dict: The list of available models.
        """
        models_response = self.client.list_models()
        return models_response

    @catch_auth_exceptions
    def load_results(
        self,
        ticket_id: str,
        download_embeddings: bool = True,
        load_embeddings: bool = True,
        page_limit: int = 1000,
    ) -> dict:
        """
        Fetches the results of a job from the cache or the Proscia endpoint.
        Optionally loads the embeddings.

        Parameters
        ----------
        ticket_id (str): The ticket ID of the submitted job.
        download_embeddings (bool, optional): Whether to download the embeddings. Defaults to True.
        load_embeddings (bool, optional): Whether to load the embeddings to device. Defaults to True.
        page_limit (int, optional): The number of results to fetch per page. Defaults to 1000.

        Returns
        -------
        dict: The results of the job.
        """
        cache_file = os.path.join(self.cache_dir, f"{ticket_id}.json")
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

        offset = 0
        n_results = page_limit
        accumulated_embeddings = []
        while n_results == page_limit:
            if not os.path.exists(cache_file):
                from_cache = False
                embeddings = self.client.fetch_results(ticket_id, offset=offset, limit=page_limit).model_dump()
            else:
                from_cache = True
                with open(cache_file) as f:
                    embeddings = json.load(f)
            images = embeddings.get("images", [])
            n_results = len(images) if not from_cache else page_limit - 1
            for image in images:
                local_embedding_path = image.get("local_embedding_path", None)
                if download_embeddings:
                    local_embedding_path = self.download_embedding(image.get("embeddings_url", None))
                if load_embeddings and local_embedding_path is not None:
                    embedding = self.load_embedding(local_embedding_path)
                    image.update({"embedding": embedding})

                image.update({"local_embedding_path": local_embedding_path})
            accumulated_embeddings.extend(images)
            offset += page_limit
        embeddings["images"] = accumulated_embeddings
        with open(cache_file, "w") as f:
            # strip out the "thumbnail" key from the json
            cache_embeddings = {}
            cache_embeddings["images"] = [
                {k: v for k, v in t.items() if k != "embedding"} for t in embeddings["images"]
            ]
            json.dump(cache_embeddings, f)
        return embeddings

    def download_embedding(self, embeddings_url: str) -> str:
        """
        Downloads the embeddings to the cache from the Proscia endpoint.
        Only downloads if the embeddings are not already in the cache.

        The URL is a presigned link that expires one hour after the results were fetched. An expired
        link raises ``requests.HTTPError``; fetch the results again for a fresh one.

        Parameters
        ----------
        embeddings_url (str): The URL of the embeddings file.

        Returns
        -------
        str: The path to the downloaded file.
        """
        if embeddings_url is None:
            return None
        fname = os.path.basename(embeddings_url).split("?")[0]
        path = os.path.join(self.cache_dir, fname)
        if not os.path.exists(path):
            res = requests.get(embeddings_url, timeout=600)
            res.raise_for_status()  # never cache an S3 error page as if it were the embeddings file
            with open(path, "wb") as f:
                f.write(res.content)

        return path

    def load_embedding(self, embeddings_path: str) -> dict:
        """
        Loads the embeddings from the cache.

        Parameters
        ----------
        embeddings_path (str): The URL of the embeddings file.

        Returns
        -------
        dict: The embeddings.
        """

        tensors = {}
        with safe_open(embeddings_path, framework="pt", device=self.device) as f:
            tensor_keys = f.keys()
            for k in tensor_keys:
                tensors[k] = f.get_tensor(k)

        return tensors

    def download_thumbnail(self, thumbnail_url: str) -> str:
        """
        Downloads the thumbnail image to local cache if it doesn't yet exist.

        Parameters
        ----------
        thumbnail_url (str): The URL of the thumbnail image.

        Returns
        -------
        str: The path to the thumbnail image.
        """
        if thumbnail_url is None:
            return None
        fname = os.path.basename(thumbnail_url).split("?")[0]
        local_path = os.path.join(self.cache_dir, fname)
        if not os.path.exists(local_path):
            res = requests.get(thumbnail_url, timeout=600)
            res.raise_for_status()  # never cache an S3 error page as if it were the thumbnail
            with open(local_path, "wb") as f:
                f.write(res.content)

        return local_path

    def load_thumbnail(self, local_path: str) -> np.ndarray:
        """
        Loads the thumbnail image from the cache.

        Parameters
        ----------
        local_path (str): path to the thumbnail image.

        Returns
        -------
        np.ndarray: The thumbnail image.
        """
        thumbnail = imageio.v2.imread(local_path)
        return thumbnail

    def _report_failed_job(self, ticket_id: str, page_limit: int, thumbnails: bool = False) -> None:
        """When every image in a job failed, fetch the results anyway so each image's reason is printed."""
        try:
            results = self.client.fetch_results(ticket_id, limit=page_limit, thumbnails=thumbnails).model_dump()
        except requests.RequestException as e:
            print(f"Could not fetch the failure reasons for job {ticket_id}: {e}")
            return
        _report_failed(results.get("thumbnails" if thumbnails else "images") or [])

    def get_embeddings(
        self,
        ticket_id: str,
        download_embeddings: bool = True,
        load_embeddings: bool = True,
        page_limit: int = 1000,
        polling_interval_seconds: int = 300,
        timeout_seconds: float | None = None,
    ) -> dict:
        """
        Gets the embeddings for a job.

        Parameters
        ----------
        ticket_id (str): The ticket ID of the submitted job.
        download_embeddings (bool, optional): Whether to download the embeddings. Defaults to True.
        load_embeddings (bool, optional): Whether to load the embeddings to device. Defaults to True.
        page_limit (int, optional): The number of results to fetch per page. Defaults to 1000.
        polling_interval_seconds (int, optional): The number of seconds to wait between polling for job status. Defaults to 300.
        timeout_seconds (float, optional): Raise ``TimeoutError`` if the job has not finished after this many
            seconds. Defaults to waiting indefinitely.

        Returns
        -------
        dict: The embeddings. Failed images are included with their reason in ``error_message``.
        """
        deadline = poll_deadline(timeout_seconds)
        while True:
            status = None
            if not os.path.exists(os.path.join(self.cache_dir, f"{ticket_id}.json")):
                status = self.job_status(ticket_id)
            if status is None or status.status in COMPLETED_JOB_STATUSES:
                embeddings = self.load_results(
                    ticket_id=ticket_id,
                    download_embeddings=download_embeddings,
                    load_embeddings=load_embeddings,
                    page_limit=page_limit,
                )
                _report_failed(embeddings.get("images", []))
                return embeddings
            elif status.status == "failed":
                print(status)
                self._report_failed_job(ticket_id, page_limit)
                return None
            elif status.status == "expired":
                print(f"Job {ticket_id} expired before completion.")
                print(status)
                return None
            elif status.status in ACTIVE_JOB_STATUSES:
                check_poll_deadline(deadline, ticket_id, status.status, timeout_seconds)
                print(f"Waiting for job {ticket_id} to complete...")
                print(status)
                time.sleep(polling_interval_seconds)
            else:
                print(f"Job {ticket_id} returned unrecognized status '{status.status}'; stopping poll.")
                print(status)
                return None

    @catch_auth_exceptions
    def load_thumbnail_results(
        self,
        ticket_id: str,
        download_thumbnails: bool = True,
        load_thumbnails: bool = True,
        page_limit: int = 1000,
    ):
        """
        Fetches the results of a job from the cache or the Proscia endpoint.
        Optionally loads the thumbnails into memory.

        Parameters
        ----------
        ticket_id (str): The ticket ID of the submitted job.
        download_thumbnails (bool, optional): Whether to download the thumbnails. Defaults to True.
        load_thumbnails (bool, optional): Whether to load the thumbnails to device. Defaults to True.
        page_limit (int, optional): The number of results to fetch per page. Defaults to 1000.

        Returns
        -------
        dict: The results of the job.
        """
        cache_file = os.path.join(self.cache_dir, f"{ticket_id}.json")
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

        offset = 0
        n_results = page_limit
        accumulated_thumbails = []
        while n_results == page_limit:
            if not os.path.exists(cache_file):
                from_cache = False
                thumbnails = self.client.fetch_results(
                    ticket_id, offset=offset, limit=page_limit, thumbnails=True
                ).model_dump()
            else:
                from_cache = True
                with open(cache_file) as f:
                    thumbnails = json.load(f)
            images = thumbnails.get("thumbnails", [])
            n_results = len(images) if not from_cache else page_limit - 1
            for image in images:
                local_thumbnail_path = image.get("local_thumbnail_path", None)
                if download_thumbnails:
                    local_thumbnail_path = self.download_thumbnail(image.get("thumb_url", None))
                if load_thumbnails and local_thumbnail_path is not None:
                    thumbnail = self.load_thumbnail(local_thumbnail_path)
                    image.update({"thumbnail": thumbnail})

                image.update({"local_thumbnail_path": local_thumbnail_path})
            accumulated_thumbails.extend(images)
            offset += page_limit
        thumbnails["thumbnails"] = accumulated_thumbails
        with open(cache_file, "w") as f:
            # strip out the "thumbnail" key from the json
            cache_thumbnails = {}
            cache_thumbnails["thumbnails"] = [
                {k: v for k, v in t.items() if k != "thumbnail"} for t in thumbnails["thumbnails"]
            ]
            json.dump(cache_thumbnails, f)
        return thumbnails

    def get_thumbnails(
        self,
        ticket_id: str,
        download_thumbnails: bool = True,
        load_thumbnails: bool = True,
        page_limit: int = 1000,
        polling_interval_seconds: int = 300,
        timeout_seconds: float | None = None,
    ):
        """
        Gets the thumbnails for a job.

        Parameters
        ----------
        ticket_id (str): The ticket ID of the submitted job.
        download_thumbnails (bool, optional): Whether to download the thumbnails. Defaults to True.
        load_thumbnails (bool, optional): Whether to load the thumbnails to device. Defaults to True.
        page_limit (int, optional): The number of results to fetch per page. Defaults to 1000.
        polling_interval_seconds (int, optional): The number of seconds to wait between polling for job status. Defaults to 300.
        timeout_seconds (float, optional): Raise ``TimeoutError`` if the job has not finished after this many
            seconds. Defaults to waiting indefinitely.

        Returns
        -------
        dict: The thumbnails.
        """
        deadline = poll_deadline(timeout_seconds)
        while True:
            status = None
            if not os.path.exists(os.path.join(self.cache_dir, f"{ticket_id}.json")):
                status = self.job_status(ticket_id, thumbnails=True)
            if status is None or status.status in COMPLETED_JOB_STATUSES:
                if status is not None:
                    print(status)
                thumbnails = self.load_thumbnail_results(
                    ticket_id=ticket_id,
                    download_thumbnails=download_thumbnails,
                    load_thumbnails=load_thumbnails,
                    page_limit=page_limit,
                )
                _report_failed(thumbnails.get("thumbnails", []))
                return thumbnails
            elif status.status == "failed":
                print(status)
                self._report_failed_job(ticket_id, page_limit, thumbnails=True)
                return None
            elif status.status == "expired":
                print(f"Job {ticket_id} expired before completion.")
                print(status)
                return None
            elif status.status in ACTIVE_JOB_STATUSES:
                check_poll_deadline(deadline, ticket_id, status.status, timeout_seconds)
                print(f"Waiting for job {ticket_id} to complete...")
                print(status)
                time.sleep(polling_interval_seconds)
            else:
                print(f"Job {ticket_id} returned unrecognized status '{status.status}'; stopping poll.")
                print(status)
                return None
