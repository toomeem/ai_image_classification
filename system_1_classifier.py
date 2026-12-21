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

with open("./prompts/v1.txt", "r") as f:
    PROMPT = f.read().strip()


def get_model_list(openrouter_api_key):
    response = requests.get(
        "https://openrouter.ai/api/v1/models",
        headers={"Authorization": f"Bearer {openrouter_api_key}"},
        params={
            "output_modalities": "decisions",
            "input_modalities": "image",
        },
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

def get_score__openrouter(openrouter_api_key, image_data_url, prompt, model):
    response = requests.post(
        "https://openrouter.ai/api/v1/decisions",
        headers={"Authorization": f"Bearer {openrouter_api_key}"},
        json={
            "model": model.name,
            "state": [
                prompt,
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_data_url
                    }
                }
            ],
            "questions": {
                "is_ai_generated": {
                    "type": "noul",
                    "instructions": "Is this image AI generated?",
                }
            },
        }
    )
    data = response.json()
    try:
        score = data["answers"]["is_ai_generated"]["noul"]
        usage = data.get("usage", {})
    except (KeyError, TypeError):
        print(model.name)
        pprint(data)
        exit(1)
    return {
        "score": score,
        "cost": usage.get("cost"),
        "input_tokens": usage.get("input_tokens"),
    }


def get_scores_for_all_models(api_keys, image_data_url, prompt, model_list):
    return {
        model.name: get_score__openrouter(api_keys["openrouter"], image_data_url, prompt, model) for model in model_list
    }


def get_results_for_all_models(api_keys, files, prompt, model_list, limit=None):
    if not model_list:
        raise ValueError("No eligible models selected; refusing to run.")

    # limit=None or limit=-1 runs all files
    if limit is not None and limit >= 0:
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

    for file_path in files:
        image_data_url = image_path_to_data_url(file_path)
        file_name = filename_from_file_path(file_path)
        label = Path(file_path).parent.name

        results[file_name] = {
            "label": label,
            "results": get_scores_for_all_models(api_keys, image_data_url, prompt, model_list),
        }
        time.sleep(1)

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
