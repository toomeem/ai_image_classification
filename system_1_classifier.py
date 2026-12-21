import random
import time
from pathlib import Path
from pprint import pprint

import requests
from dotenv import load_dotenv

from helper import (
    filename_from_file_path,
    get_api_keys,
    image_path_to_data_url,
    plot_score_diffs,
    save_results,
)

OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"
REQUEST_TIMEOUT = 60
MAX_RETRIES = 4
MAX_RETRY_WAIT = 90.0
FREE_MIN_INTERVAL = 3.1
RETRYABLE_STATUSES = {408, 429, 500, 502, 503, 504}

with open("./prompts/v1.txt", "r") as f:
    PROMPT = f.read().strip()


def _parse_retry_wait(headers):
    for name, is_ms_timestamp in (("Retry-After", False), ("X-RateLimit-Reset", True)):
        raw = headers.get(name)
        if not raw:
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        return max(0.0, val / 1000.0 - time.time()) if is_ms_timestamp else max(0.0, val)
    return None


def _get_error_message(response):
    try:
        data = response.json()
    except ValueError:
        return response.text[:300].strip()
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):
        msg = str(err.get("message") or err)
        meta = err.get("metadata")
        source = meta.get("limit_source") if isinstance(meta, dict) else None
        return f"{msg} [{source}]" if source else msg
    return str(err or data)


def get_model_list(openrouter_api_key):
    response = requests.get(
        "https://openrouter.ai/api/v1/models",
        headers={"Authorization": f"Bearer {openrouter_api_key}"},
        params={
            "output_modalities": "decisions",
            "input_modalities": "image",
        },
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    models = response.json()["data"]
    return [
        Model(m["id"])
        for m in models
        if "image" in m.get("architecture", {}).get("input_modalities", [])
        and "/api/v1/decisions" in m.get("endpoints", [])
        and not m["id"].startswith("~")
    ]


def get_score__openrouter(openrouter_api_key, image_data_url, prompt, model, state=None):
    is_free = model.name.endswith(":free")
    if state is None:
        state = {"last_free_call": None, "free_daily_limit_hit": False}
    if is_free and state["free_daily_limit_hit"]:
        return {"score": None, "error": "Skipped: free daily limit reached", "status_code": 429}

    payload = {
        "model": model.name,
        "state": [prompt, {"type": "image_url", "image_url": {"url": image_data_url}}],
        "questions": {"is_ai_generated": {"type": "noul", "instructions": "Is this image AI generated?"}},
    }
    headers = {"Authorization": f"Bearer {openrouter_api_key}"}

    for attempt in range(MAX_RETRIES + 1):
        if is_free:
            if state["last_free_call"] is not None:
                remaining = FREE_MIN_INTERVAL - (time.monotonic() - state["last_free_call"])
                if remaining > 0:
                    time.sleep(remaining)
            state["last_free_call"] = time.monotonic()

        try:
            response = requests.post(
                OPENROUTER_DECISIONS_URL,
                headers=headers,
                json=payload,
                timeout=REQUEST_TIMEOUT,
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            if attempt == MAX_RETRIES:
                print(f"Error {model.name}: {exc}")
                return {"score": None, "error": str(exc), "status_code": None}
            wait = min(random.uniform(1.0, 2.0) * (2 ** attempt), MAX_RETRY_WAIT)
            print(f"Retrying {model.name} in {wait:.1f}s: {exc}")
            time.sleep(wait)
            continue
        except requests.RequestException as exc:
            print(f"Error {model.name}: {exc}")
            return {"score": None, "error": str(exc), "status_code": None}

        if response.status_code >= 400:
            msg = _get_error_message(response)
            if is_free and response.status_code == 429 and any(
                tok in msg.lower() for tok in ("per-day", "per_day", "per day", "daily")
            ):
                state["free_daily_limit_hit"] = True
                print(f"Free daily limit hit on {model.name}; skipping remaining :free calls: {msg}")
                return {"score": None, "error": msg, "status_code": 429}

            if response.status_code in RETRYABLE_STATUSES and attempt < MAX_RETRIES:
                header_wait = _parse_retry_wait(response.headers)
                if header_wait is not None and header_wait > MAX_RETRY_WAIT:
                    print(f"Error {model.name}: HTTP {response.status_code} wait {header_wait:.0f}s exceeds cap: {msg}")
                    return {"score": None, "error": msg, "status_code": response.status_code}
                wait = max(0.5, header_wait) if header_wait is not None else min(
                    random.uniform(1.0, 2.0) * (2 ** attempt), MAX_RETRY_WAIT
                )
                print(f"Retrying {model.name} in {wait:.1f}s: HTTP {response.status_code} {msg}")
                time.sleep(wait)
                continue

            print(f"Error {model.name}: HTTP {response.status_code} {msg}")
            return {"score": None, "error": msg, "status_code": response.status_code}

        try:
            data = response.json()
            score = data["answers"]["is_ai_generated"]["noul"]
            usage = data.get("usage", {})
            if not isinstance(score, (int, float)) or isinstance(score, bool) or not 0 <= score <= 1:
                raise ValueError("Invalid noul score")
        except (ValueError, KeyError, TypeError):
            print(f"Error {model.name}: unexpected response body")
            return {"score": None, "error": response.text[:300].strip(), "status_code": response.status_code}

        return {
            "score": score,
            "cost": usage.get("cost"),
            "input_tokens": usage.get("input_tokens"),
        }


def get_scores_for_all_models(api_keys, image_data_url, prompt, model_list, state=None):
    if state is None:
        state = {"last_free_call": None, "free_daily_limit_hit": False}
    return {
        model.name: get_score__openrouter(api_keys["openrouter"], image_data_url, prompt, model, state=state)
        for model in model_list
    }


def get_results_for_all_models(api_keys, files, prompt, model_list, limit=None):
    if not model_list:
        raise ValueError("No eligible models selected; refusing to run.")

    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be non-negative or None.")
        files = files[:limit]

    if not files:
        raise ValueError("No image files selected; refusing to run.")

    seen = {}
    duplicates = []
    for file_path in files:
        name = filename_from_file_path(file_path)
        if name in seen:
            duplicates.append((name, seen[name], file_path))
        else:
            seen[name] = file_path
    if duplicates:
        details = ", ".join(
            f"{name} ({first}, {second})" for name, first, second in duplicates
        )
        raise ValueError(f"Duplicate image basenames detected: {details}")

    results = {}
    state = {"last_free_call": None, "free_daily_limit_hit": False}

    for file_path in files:
        image_data_url = image_path_to_data_url(file_path)
        file_name = filename_from_file_path(file_path)
        label = Path(file_path).parent.name

        results[file_name] = {
            "label": label,
            "results": get_scores_for_all_models(api_keys, image_data_url, prompt, model_list, state=state),
        }

    return results


class Model:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"Model({self.name!r})"


if __name__ == "__main__":
    start = time.time()
    load_dotenv()
    api_keys = get_api_keys()

    model_list = get_model_list(api_keys["openrouter"])
    if not model_list:
        raise RuntimeError("No eligible image decision models returned by OpenRouter.")
    # get_results_for_all_models(api_keys, get_list_of_image_files(), PROMPT, model_list)
    results = get_results_for_all_models(api_keys, ["images/ai/ai_image.jpg"], PROMPT, model_list)
    pprint(results)
    # print("\n\nDifferences:")
    # pprint(get_score_diff_dict(results["ai_image.jpg"], results["not_ai_image.jpg"]))
    #
    total_time = time.time() - start
    print(f"\n\nTotal time: {total_time:.2f} seconds")

    save_results(results)
    plot_score_diffs()
