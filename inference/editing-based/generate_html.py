from openai import OpenAI
import time
import json
import os
import base64
import json, ast, re
from tqdm import tqdm
import argparse
import random
import requests
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--benchmark_path", type=str)
parser.add_argument("--model_name", type=str)
parser.add_argument("--start", type=int)
parser.add_argument("--end", type=int)
parser.add_argument("--api_key", type=str)
parser.add_argument("--output_path", type=str)
args = parser.parse_args()

llm_client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key=args.api_key,
)

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

if __name__ == '__main__':
    with open(args.benchmark_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)[args.start:args.end]

    for item in tqdm(dataset):
        source_image = item['source_image']
        index=item['index']
        prompt=item['final_user_instruction']

        base64_image = encode_image_to_base64(source_image)
        data_url = f"data:image/jpeg;base64,{base64_image}"
        try:
            completion = llm_client.chat.completions.create(
                extra_body={},
                model=args.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": data_url
                                }
                            }
                        ]
                    }
                ],
                max_tokens=8192
            )
            data=completion.choices[0].message.content
        except Exception as e:
            print(f"Request failed for index {index}: {e}")
            continue

        html_path = f"{args.output_path}/{index}/{index}.html"
        os.makedirs(os.path.dirname(html_path), exist_ok=True)

        with open(html_path, "w", encoding="utf-8") as f:
            f.write(data)
       

