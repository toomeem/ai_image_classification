import base64
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from openrouter import OpenRouter
from typesafe_sdk import TypeSafeClient


def filename_from_file_path(file_path):
    return file_path.split("/")[-1]


def get_list_of_image_files():
    unclassified_dir = Path("./images/unclassified")
    ai_dir = Path("./images/ai")
    not_ai_dir = Path("./images/not_ai")

    files = ["./images/unclassified" + f.name for f in unclassified_dir.iterdir() if f.is_file()]
    files += ["./images/ai" + f.name for f in ai_dir.iterdir() if f.is_file()]
    files += ["./images/not_ai" + f.name for f in not_ai_dir.iterdir() if f.is_file()]

    return files


def image_path_to_data_url(file_path):
    with open(file_path, "rb") as image_file:
        encoded_image = base64.b64encode(image_file.read()).decode("utf-8")

    return f"data:{"image/jpeg"};base64,{encoded_image}"


def extract_image_data_from_data_url(image_data_url):
    return image_data_url.split("base64,")[1]


def get_clients():
    timeout = 30
    return {
        # "typesafe": TypeSafeClient(api_key=os.getenv("TYPESAFE_API_KEY"), timeout=timeout),
        "openrouter": OpenRouter(api_key=os.getenv("OPENROUTER_API_KEY"))
    }


def get_api_keys():
    return {
        "liquid": os.getenv("LIQUID_API_KEY"),
        "openrouter": os.getenv("OPENROUTER_API_KEY"),
    }


def get_score_diff_dict(dict1, dict2):
    diff_dict = {}
    for key in dict1.keys():
        if key in dict2:
            diff_dict[key] = round(dict1[key] - dict2[key], 2)
    return diff_dict


def save_results(results):
    with open("results/v1.json", "w") as f:
        json.dump(results, f, indent=4)


def plot_score_diffs():
    with open("results/v1.json", "r") as f:
        results = json.load(f)

    diffs = get_score_diff_dict(results["images/ai/ai_image.jpg"], results["images/not_ai/not_ai_image.jpg"])
    sorted_diffs = sorted(diffs.items(), key=lambda item: item[1])
    names = [name for name, _ in sorted_diffs]
    values = [value for _, value in sorted_diffs]

    plt.figure(figsize=(10, 9))
    plt.barh(names, values)
    plt.xlabel("Score difference (ai_image - not_ai_image)")
    plt.title("Model performance differences")
    plt.tight_layout()
    plt.savefig("diff.png")
