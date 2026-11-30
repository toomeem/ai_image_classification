import time
from pprint import pprint

import requests
from dotenv import load_dotenv
from typesafe_sdk import Noul, Image

from helper import image_path_to_data_url, filename_from_file_path, extract_image_data_from_data_url, get_clients, \
    get_api_keys

with open("./prompts/v1.txt", "r") as f:
    PROMPT = f.read().strip()


def get_score__decider_v1_2(perplexity_client, image_data_url, prompt):
    MODEL = "pplx-decider-v1.2"

    # Submit the image and classification question
    response = perplexity_client.decisions.create(
        model=MODEL,
        state=[
            {
                "type": "image_url",
                "image_url": {
                    "url": image_data_url
                },
            }
        ],
        questions={
            "is_ai_generated": {
                "type": "noul",
                "instructions": prompt,
            }
        },
    )

    score = response.answers["is_ai_generated"].noul

    return score


def get_score__d1(liquid_api_key, image_data_url, prompt):
    response = requests.post(
        "https://api.liquid.ai/decisions/v1/systemone",
        headers={"Authorization": f"Bearer {liquid_api_key}"},
        json={
            "model": "d1.2",
            "state": prompt,
            "images": [image_data_url],
            "questions": {
                "is_ai_generated": {
                    "type": "noul",
                    "instructions": "Is this image AI generated?",
                }
            },
        },
    )
    score = response.json()["answers"]["is_ai_generated"]["noul"]
    return score


def get_score__jev(typesafe_client, image_data_url, prompt):
    image = Image.from_base64(extract_image_data_from_data_url(image_data_url))
    with typesafe_client as client:
        response = client.system_one(
            state=f"{prompt}\n\n{image}",
            questions={
                "is_ai_generated": Noul(
                    instructions="Is this image AI generated?",
                ),
            },
            extra_headers={"TypeSafe-Danger-Zone-Images": "true"}
        )
    return response.nouls["is_ai_generated"].noul


def get_score__openrouter(openrouter_api_key, image_data_url, prompt, model):
    response = requests.post(
        "https://openrouter.ai" + model.endpoint,
        headers={"Authorization": f"Bearer {openrouter_api_key}"},
        json={
            "model": model.name,
            # "model": "microsoft/microsoft-decision-1.1",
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
    try:
        score = response.json()["answers"]["is_ai_generated"]["noul"]
    except:
        print(model.name)
        pprint(response.json())
        exit(1)
    return score


def get_scores_for_all_models(api_keys, clients, image_data_url, prompt, model_list):
    return {
        model.name: get_score__openrouter(api_keys["openrouter"], image_data_url, prompt, model) for model in model_list
    }
    # return {
    #     "decider_V1.2": get_score__decider_v1_2(clients["perplexity"], image_data_url, prompt),
    #     "d1": get_score__d1(api_keys["liquid"], image_data_url, prompt),
    #     "jev": get_score__openrouter(api_keys["openrouter"], image_data_url, prompt, "typesafe/jev-1.14"),
    #     "microsoft_decision_1": get_score__openrouter(api_keys["openrouter"], image_data_url, prompt, "microsoft/microsoft-decision-1.1"),
    # }


def get_results_for_all_models(api_keys, clients, files, prompt, model_list):
    results = {}

    for file_path in files:
        image_data_url = image_path_to_data_url(file_path)
        file_name = filename_from_file_path(file_path)

        results[file_name] = get_scores_for_all_models(api_keys, clients, image_data_url, prompt, model_list)

    return results


class Model:
    def __init__(self, name, endpoint="/api/alpha/decisions"):
        self.name = name
        self.endpoint = endpoint


if __name__ == "__main__":
    start = time.time()
    load_dotenv()
    api_keys = get_api_keys()
    clients = get_clients()

    model_list = [
        Model("baseten/bison-1"),
        Model("baseten/elephant-1"),
        Model("baseten/groundhog-1"),
        Model("baseten/joey-1"),
        Model("baseten/mammoth-1"),
        Model("cloudflare/clef"),
        Model("cloudflare/clef-flash"),
        Model("cloudflare/clef-omni"),
        Model("google/gemini-decision-1"),
        Model("heygen/heygen-decision-1"),
        Model("heygen/heygen-decision-1-turbo"),
        Model("liquid/d1.2"),
        Model("liquid/d1.2-ultra"),
        Model("liquid/d1-ultra"),
        Model("microsoft/microsoft-decision-1.1"),
        Model("morph/reflex"),
        Model("nace-ai/drex-max"),
        Model("nace-ai/drex-max-finance"),
        Model("openai/gpt-6-luna-decisions"),
        Model("perplexity/pplx-decider-flash-v1.2"),
        Model("perplexity/pplx-decider-flash-v1.3:free"),
        Model("perplexity/pplx-decider-v1.2"),
        Model("perplexity/pplx-decider-v1.3:free"),
        Model("respan/span-02"),
        Model("scaledown/classify-1"),
        Model("typesafe/jev-1.13"),
        Model("typesafe/jev-1.14"),
    ]
    # get_results_for_all_models(api_keys, clients, get_list_of_image_files(), PROMPT)
    results = get_results_for_all_models(api_keys, clients, ["images/ai/ai_image.jpg"], PROMPT, model_list)
    pprint(results)
    # print("\n\nDifferences:")
    # pprint(get_score_diff_dict(results["ai_image.jpg"], results["not_ai_image.jpg"]))
    #
    total_time = time.time() - start
    print(f"\n\nTotal time: {total_time:.2f} seconds")

    # save_results(results)
    # plot_score_diffs()
