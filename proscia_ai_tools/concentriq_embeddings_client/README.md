# Concentriq Embeddings Client

This is a low-level Python client for the Concentriq Embeddings service. It maps one method to each service endpoint. For a higher-level workflow (submit, wait, download and load embeddings), use `ClientWrapper` in `proscia_ai_tools.client`.

## Methods

- `submit_job(data: dict) -> SubmissionResponse`: Submit a job. Credits are taken at submit.
- `estimate_job_cost(data: dict) -> EstimationResponse`: Estimate a job's cost and list images that would fail. Nothing is charged.
- `status_summary(data: dict) -> StatusSummaryResponse`: Count how many images already have embeddings for a model and mpp.
- `get_job_status(ticket: str) -> StatusResponse`: Get a job's status.
- `fetch_results(ticket: str, offset: int = 0, limit: int = 100) -> JobOutput`: Get a page of a finished job's results (`limit` at most 1000). Raises `JobNotFinishedError` until every image has finished or failed.
- `poll_for_completion_and_fetch_results(ticket: str, check_interval: int = 5, timeout: float | None = None) -> JobOutput`: Wait for a job to finish, then fetch all of its results.
- `get_image_embeddings(image_id: int, model=None, mpp=None, status=None) -> ImageEmbeddingsPage`: List the embeddings that exist for one image across all jobs.
- `list_jobs() -> list[JobListItem]`: List your own jobs, newest first.
- `list_models() -> ModelsListResponse`: List the foundation models enabled in this deployment.
- `roi_selection(data: dict) -> SubmissionResponse`: Request embeddings for regions of one slide.

## Things to know

- **mpp is required.** It is the resolution, in microns per pixel, at which patches are cut. It must be equal to or larger than each slide's scanned resolution: asking for 0.25 on a slide scanned at 0.5 fails that image (reason `mpp_too_low`). Run `estimate_job_cost` first and check `invalid_images`.
- **What is charged.** Credits are taken when the job is submitted, for the images that pass the service's checks. Images that fail those checks (`mpp_too_low`, `no_mpp`, or `unresolved` when an image does not exist or is not shared with you) are recorded as failed at no cost. An image that fails later, during processing, is not refunded. A failed image's reason is in `error_message`.
- **Reuse is free.** Submitting an image again with the same model and mpp reuses the stored embeddings at no cost.
- **Download links expire.** Each `embeddings_url` is a presigned link that lasts one hour. Call `fetch_results` again for fresh links.
- **Results are kept for a limited time.** By default the service deletes results 7 days after they were produced. After that the job reports `expired`.
- **Rate limits.** GET requests are retried with backoff on HTTP 429 and gateway errors; when the retries run out you get `requests.exceptions.RetryError`. POST requests are never retried, so a submit cannot be charged twice. That includes the free estimate and status-summary calls, which surface a 429 as `DetailedHTTPError`.

## Example

### Initialize the client

Use exactly one of `token`, `email` + `password`, or `api_key`.

```python
In [1]: import os
   ...: from proscia_ai_tools.concentriq_embeddings_client.client import ConcentriqEmbeddingsClient

In [2]: client = ConcentriqEmbeddingsClient(
   ...:     base_url="https://some.concentriq.proscia.com",
   ...:     api_key=os.environ["CONCENTRIQ_API_KEY"],
   ...: )
```

### Create a payload

```python
In [3]: data = {
   ...:     "input_type": "image_ids",
   ...:     "input": [1, 2, 3],
   ...:     "mpp": 0.5,
   ...:     "model": "facebook/dinov2-base"
   ...: }
```

Or for every image in some repositories:

```python
In [3]: data = {
   ...:     "input_type": "repository_ids",
   ...:     "input": [1918],
   ...:     "mpp": 0.5,
   ...:     "model": "facebook/dinov2-base"
   ...: }
```

### Estimate the cost

```python
In [4]: estimate = client.estimate_job_cost(data)

In [5]: estimate
Out[5]: EstimationResponse(job_cost=100.23, credits_before_job=98582.71, credits_after_job=98482.48, invalid_images=None)
```

### Submit the job

```python
In [6]: submission = client.submit_job(data)

In [7]: submission
Out[7]: SubmissionResponse(ticket_id='cf1c238a-d915-49f7-aa19-32aa115e6cd6', job_cost=100.23, credits_before_job=98582.71, credits_after_job=98482.48)
```

### Monitor progress

```python
In [8]: client.get_job_status(submission.ticket_id)
Out[8]: StatusResponse(status='queued', progress=0.0, finished=0, failed=0, queued=252, processing=0)
```

### Get the results

```python
In [9]: results = client.poll_for_completion_and_fetch_results(submission.ticket_id, timeout=3600)

In [10]: results.images[0]
Out[10]: ImageOutput(image_id=6564, repository_id=None, status='finished', model='facebook/dinov2-base', patch_size=224, grid_rows=12, grid_cols=11, pad_height=118, pad_width=221, mpp=0.5, embeddings_url='https://embeddings-api.s3.amazonaws.com/output/f27a5f50-a298-4761-9dd7-8eafc25bbb90_6564.safetensors?AWSAccessKeyId=AXXXXXXXX', error_message=None)
```

### List available models

```python
In [11]: client.list_models()
Out[11]: ModelsListResponse(models=[ModelInfo(model='facebook/dinov2-base', display_name='DinoV2', patch_size=224, embedding_dimension=768, license='Apache-2.0', license_url='https://choosealicense.com/licenses/apache-2.0/', huggingface_url='https://huggingface.co/facebook/dinov2-base', paper_url='https://arxiv.org/abs/2304.07193', notes=None), ...])
```
