import base64
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt


def filename_from_file_path(file_path):
    return Path(file_path).name


def get_list_of_image_files():
    unclassified_dir = Path("./images/unclassified")
    ai_dir = Path("./images/ai")
    not_ai_dir = Path("./images/not_ai")

    files = [f.as_posix() for f in unclassified_dir.iterdir() if f.is_file()]
    files += [f.as_posix() for f in ai_dir.iterdir() if f.is_file()]
    files += [f.as_posix() for f in not_ai_dir.iterdir() if f.is_file()]

    return files


def image_path_to_data_url(file_path):
    with open(file_path, "rb") as image_file:
        encoded_image = base64.b64encode(image_file.read()).decode("utf-8")

    return f"data:{"image/jpeg"};base64,{encoded_image}"


def get_api_keys():
    return {
        "openrouter": os.getenv("OPENROUTER_API_KEY"),
    }


def get_score_diff_dict(dict1, dict2):
    diff_dict = {}
    for key in dict1.keys():
        if key in dict2:
            diff_dict[key] = round(dict1[key] - dict2[key], 2)
    return diff_dict


def save_results(results):
    if (
        not results
        or any(not (e.get("results") if isinstance(e, dict) and "results" in e else e) for e in results.values())
        or not any(_extract_scores(e) for e in results.values())
    ):
        raise ValueError("Refusing to overwrite results/v1.json with empty results.")
    with open("results/v1.json", "w") as f:
        json.dump(results, f, indent=4)


def _extract_scores(entry):
    items = entry["results"] if "results" in entry and isinstance(entry["results"], dict) else entry
    scores = {}
    for model, data in items.items():
        score = data.get("score") if isinstance(data, dict) else data
        if isinstance(score, (int, float)) and not isinstance(score, bool) and 0 <= score <= 1:
            scores[model] = score
    return scores


def plot_score_diffs():
    with open("results/v1.json", "r") as f:
        results = json.load(f)

    if "ai_image.jpg" not in results or "not_ai_image.jpg" not in results:
        print("Skipping score diff plot: both 'ai_image.jpg' and 'not_ai_image.jpg' are required.")
        return

    diffs = get_score_diff_dict(
        _extract_scores(results["ai_image.jpg"]),
        _extract_scores(results["not_ai_image.jpg"]),
    )
    if not diffs:
        Path("diff.png").unlink(missing_ok=True)
        print("Skipping score diff plot: no common scored models found.")
        return
    sorted_diffs = sorted(diffs.items(), key=lambda item: item[1])
    names = [name for name, _ in sorted_diffs]
    values = [value for _, value in sorted_diffs]

    plt.figure(figsize=(10, 9))
    plt.barh(names, values)
    plt.xlabel("Score difference (ai_image - not_ai_image)")
    plt.title("Model performance differences")
    plt.tight_layout()
    plt.savefig("diff.png")
