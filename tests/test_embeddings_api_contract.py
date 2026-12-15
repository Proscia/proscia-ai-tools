"""Behaviour against the Concentriq Embeddings API contract: error bodies, 409, terminal statuses,
retries, mpp pre-checks, download failures, and the status-summary, embeddings and list_jobs endpoints."""

import json
import os
from unittest.mock import MagicMock, patch

import pytest
import requests
from test_client import mock_response

from proscia_ai_tools.client import ClientWrapper, InvalidImagesError
from proscia_ai_tools.concentriq_embeddings_client.client import (
    API_KEY_HEADER_NAME,
    ConcentriqEmbeddingsClient,
    DetailedHTTPError,
    JobNotFinishedError,
)
from proscia_ai_tools.concentriq_embeddings_client.models import StatusResponse
from proscia_ai_tools.concentriqlsclient import ConcentriqLSClient

BASE_URL = "https://concentriq-ls.com"


def response(status_code=200, body=None):
    """``mock_response`` from test_client, taking a Python body instead of a JSON string."""
    return mock_response(status_code, json.dumps(body) if body is not None else "")


@pytest.fixture
def client():
    return ConcentriqEmbeddingsClient(base_url=BASE_URL, api_key="key")  # pragma: allowlist secret


@pytest.fixture
def wrapper(tmp_path):
    return ClientWrapper(url=BASE_URL, api_key="key", cache_dir=str(tmp_path))  # pragma: allowlist secret


ESTIMATE_OK = {"job_cost": 1.0, "credits_before_job": 10.0, "credits_after_job": 9.0, "invalid_images": None}


@pytest.mark.parametrize(
    "body, expected",
    [
        ({"detail": "No available budget found."}, "No available budget found."),
        ({"detail": {"message": "Invalid repository ids: [7]"}}, "Invalid repository ids: [7]"),
        ({"detail": [{"loc": ["body", "mpp"], "msg": "Field required"}]}, "Field required"),
        ({"message": "bad key"}, "bad key"),
    ],
)
def test_error_body_shapes_are_readable(body, expected):
    assert DetailedHTTPError(response(400, body)).message == expected


@patch("requests.Session.get")
def test_fetch_results_keeps_error_message(mock_get, client):
    mock_get.return_value = response(
        body={"images": [{"image_id": 1, "status": "failed", "error_message": "Z-stack images are not supported."}]}
    )
    assert client.fetch_results("t").images[0].error_message == "Z-stack images are not supported."


@patch("requests.Session.get")
def test_thumbnail_results_keep_error_message(mock_get, client):
    mock_get.return_value = response(body={"thumbnails": [{"image_id": 1, "status": "failed", "error_message": "x"}]})
    assert client.fetch_results("t", thumbnails=True).thumbnails[0].error_message == "x"


@patch("requests.Session.get")
def test_fetch_results_before_finish_raises_job_not_finished(mock_get, client):
    mock_get.return_value = response(409, {"detail": "Job is not finished"})
    with pytest.raises(JobNotFinishedError, match="Job is not finished"):
        client.fetch_results("t")


@patch.object(ConcentriqEmbeddingsClient, "fetch_results")
@patch.object(ConcentriqEmbeddingsClient, "get_job_status")
def test_poll_stops_on_expired_without_fetching(mock_status, mock_fetch, client):
    mock_status.return_value = StatusResponse(status="expired", progress=0)
    assert client.poll_for_completion_and_fetch_results("t", check_interval=0).images == []
    mock_fetch.assert_not_called()


@patch.object(ConcentriqEmbeddingsClient, "fetch_results")
@patch.object(ConcentriqEmbeddingsClient, "get_job_status")
def test_poll_stops_on_failed_and_returns_reasons(mock_status, mock_fetch, client):
    from proscia_ai_tools.concentriq_embeddings_client.models import JobOutput

    mock_status.return_value = StatusResponse(status="failed", progress=1.0)
    mock_fetch.return_value = JobOutput(images=[{"image_id": 1, "status": "failed", "error_message": "Corrupted"}])
    assert client.poll_for_completion_and_fetch_results("t", check_interval=0).images[0].error_message == "Corrupted"


@patch("proscia_ai_tools.concentriq_embeddings_client.client.time")
@patch.object(ConcentriqEmbeddingsClient, "get_job_status")
def test_poll_timeout(mock_status, mock_time, client):
    mock_status.return_value = StatusResponse(status="processing", progress=0.5)
    mock_time.monotonic.side_effect = [0, 5, 11]
    with pytest.raises(TimeoutError):
        client.poll_for_completion_and_fetch_results("t", check_interval=1, timeout=10)


def test_retries_rate_limits_but_never_post(client):
    retry = client.session.get_adapter("https://x").max_retries
    assert 429 in retry.status_forcelist
    assert "POST" not in retry.allowed_methods


@patch("requests.Session.post")
def test_new_status_summary(mock_post, client):
    body = {
        "model": "m",
        "mpp": 0.5,
        "requested_images": 3,
        "eligible_images": 2,
        "available": 1,
        "in_progress": 0,
        "missing": 1,
        "failed": 0,
        "invalid_inputs": [{"input": 9, "reason": "mpp_too_low"}],
        "excluded": {"total": 1, "reasons": {"no_mpp": 0, "mpp_too_low": 1}},
    }
    mock_post.return_value = response(body=body)
    summary = client.status_summary({"input_type": "image_ids", "input": [1, 2, 9], "mpp": 0.5, "model": "m"})
    assert summary.excluded.reasons.mpp_too_low == 1
    assert mock_post.call_args[0][0] == f"{BASE_URL}/embeddings/v1/status-summary/"


@patch("requests.Session.get")
def test_new_list_jobs(mock_get, client):
    mock_get.return_value = response(
        body=[{"ticket_id": "t", "mpp": 0.5, "model": "m", "number_of_slides": 2, "status": "completed"}]
    )
    assert client.list_jobs()[0].number_of_slides == 2
    assert mock_get.call_args[0][0] == f"{BASE_URL}/embeddings/v1/list_jobs/"


@patch("requests.Session.get")
def test_new_get_image_embeddings(mock_get, client):
    mock_get.return_value = response(
        body={"data": [{"image_id": 5, "status": "finished"}], "pagination": {"total_items": 1}}
    )
    page = client.get_image_embeddings(5, model="m", mpp=[0.5, 1.0])
    assert page.pagination.total_items == 1
    assert mock_get.call_args[0][0] == f"{BASE_URL}/embeddings/v1/embeddings"
    assert mock_get.call_args[1]["params"] == {
        "image_id": 5,
        "model": "m",
        "mpp": [0.5, 1.0],
        "offset": 0,
        "limit": 100,
    }


@patch("requests.Session.post")
def test_embed_images_refuses_when_images_would_fail(mock_post, wrapper):
    mock_post.return_value = response(
        body={
            **ESTIMATE_OK,
            "invalid_images": [{"id": 7, "error": "Requested mpp (0.25) is lower", "reason": "mpp_too_low"}],
        }
    )
    with pytest.raises(InvalidImagesError, match="image 7") as err:
        wrapper.embed_images([7], mpp=0.25)
    assert err.value.invalid_images[0].reason == "mpp_too_low"
    assert "coarser mpp" in str(err.value)
    assert "charged" not in str(err.value)
    assert mock_post.call_count == 1  # estimate only; nothing submitted
    assert mock_post.call_args[0][0].endswith("/estimate-job/")


@patch("requests.Session.post")
def test_unresolved_images_get_access_advice_not_mpp_advice(mock_post, wrapper):
    mock_post.return_value = response(
        body={
            **ESTIMATE_OK,
            "invalid_images": [{"id": 8, "error": "Image not found or not accessible.", "reason": "unresolved"}],
        }
    )
    with pytest.raises(InvalidImagesError) as err:
        wrapper.embed_images([8], mpp=0.5)
    assert "shared with this user" in str(err.value)
    assert "coarser mpp" not in str(err.value)


@patch("requests.Session.post")
def test_embed_images_submits_after_clean_estimate(mock_post, wrapper):
    mock_post.side_effect = [response(body=ESTIMATE_OK), response(body={"ticket_id": "t1"})]
    assert wrapper.embed_images([1], mpp=0.5) == "t1"
    assert mock_post.call_args_list[1][0][0].endswith("/submit-job/")


@patch("requests.Session.post")
def test_embed_repos_check_false_skips_estimate(mock_post, wrapper):
    mock_post.return_value = response(body={"ticket_id": "t2"})
    assert wrapper.embed_repos([3], mpp=0.5, check=False) == "t2"
    assert mock_post.call_count == 1
    assert mock_post.call_args[1]["json"]["input_type"] == "repository_ids"


@patch("requests.Session.post")
def test_estimate_repos(mock_post, wrapper):
    mock_post.return_value = response(body=ESTIMATE_OK)
    assert wrapper.estimate_repos([3], mpp=0.5).job_cost == 1.0
    assert mock_post.call_args[1]["json"] == {
        "input_type": "repository_ids",
        "input": [3],
        "mpp": 0.5,
        "model": "facebook/dinov2-base",
    }


@patch("requests.request")
@patch("requests.Session.post")
def test_basic_auth_retries_only_on_401(mock_post, mock_login, tmp_path):
    mock_login.return_value = MagicMock(json=MagicMock(return_value={"token": "jwt"}))
    wrapper = ClientWrapper(url=BASE_URL, email="a@b.c", password="pw", cache_dir=str(tmp_path))  # noqa: S106

    mock_post.return_value = response(500, {"detail": "boom"})
    with pytest.raises(DetailedHTTPError):
        wrapper.embed_images([1], check=False)
    assert mock_post.call_count == 1  # a server error must not resubmit (and recharge) the job

    mock_post.reset_mock()
    mock_post.side_effect = [response(401, {"message": "expired"}), response(body={"ticket_id": "t"})]
    assert wrapper.embed_images([1], check=False) == "t"
    assert mock_post.call_count == 2


@patch("requests.request")
def test_login_without_token_raises(mock_login, tmp_path):
    mock_login.return_value = MagicMock(json=MagicMock(return_value={}))
    with pytest.raises(ValueError, match="no token"):
        ClientWrapper(url=BASE_URL, email="a@b.c", password="pw", cache_dir=str(tmp_path))  # noqa: S106


@patch("requests.get")
def test_expired_download_link_is_not_cached(mock_get, wrapper):
    mock_get.return_value = response(403, None)
    with pytest.raises(requests.HTTPError):
        wrapper.download_embedding("https://s3.example/output/t_1.safetensors?X-Amz-Signature=x")
    assert not os.path.exists(os.path.join(wrapper.cache_dir, "t_1.safetensors"))


@patch("proscia_ai_tools.concentriq_embeddings_client.client.time")
@patch("requests.Session.get")
def test_get_embeddings_timeout(mock_get, mock_time, wrapper):
    mock_get.return_value = response(body={"status": "processing"})
    mock_time.monotonic.side_effect = [0, 100]
    with pytest.raises(TimeoutError):
        wrapper.get_embeddings("t", timeout_seconds=50)


@patch("requests.Session.get")
def test_fully_failed_job_prints_each_reason(mock_get, wrapper, capsys):
    failed = {"image_id": 4, "status": "failed", "error_message": "Corrupted WSI file"}
    mock_get.side_effect = [response(body={"status": "failed"}), response(body={"images": [failed]})]
    assert wrapper.get_embeddings("t") is None
    assert "Image 4 failed: Corrupted WSI file" in capsys.readouterr().out
    assert "/results/t/" in mock_get.call_args[0][0]


@patch("requests.Session.put")
def test_overlay_upload_sends_no_credentials_to_storage(mock_put):
    ls = ConcentriqLSClient(url=BASE_URL, api_key="key")  # pragma: allowlist secret
    mock_put.return_value = response(200, None)
    ls.upload_overlay("https://s3.example/overlay?sig=x", MagicMock())
    headers = mock_put.call_args[1]["headers"]
    assert headers["Authorization"] is None
    assert headers[API_KEY_HEADER_NAME] is None
