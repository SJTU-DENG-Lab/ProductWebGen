import re
import base64
from pathlib import Path
import os
from copy import deepcopy
from typing import (
    Any,
    AsyncIterable,
    Callable,
    Dict,
    Generator,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)
import requests
from io import BytesIO
import sys
from PIL import Image
import torch
import random
import numpy as np
import argparse
import json
from tqdm import tqdm
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from utils.handle_html import extract_img_alts
from utils.prompt import NO_HTML_SYSTEM_PROMPT

parser = argparse.ArgumentParser()
parser.add_argument("--benchmark_path", type=str)
parser.add_argument("--start", type=int)
parser.add_argument("--end", type=int)
parser.add_argument("--api_key", type=str)
parser.add_argument("--output_path", type=str)
args = parser.parse_args()

url = "https://openrouter.ai/api/v1/chat/completions"
headers = {
    "Authorization": f"Bearer {args.api_key}",
    "Content-Type": "application/json"
}

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

os.makedirs(args.output_path, exist_ok=True)


with open(args.benchmark_path, 'r', encoding='utf-8') as f:
    cases = json.load(f)[args.start:args.end]

for case in tqdm(cases):
    try:
        pid = case['index']
        source_image = case['source_image']
        visual_content_instruction = case.get('visual_content_instruction', None)
        no_html_prompt=f'''{NO_HTML_SYSTEM_PROMPT} {visual_content_instruction}'''

        message_content = []
        p = Path(args.output_path) / str(pid) / f"{pid}.html"

        base64_image = encode_image_to_base64(source_image)
        data_url = f"data:image/jpeg;base64,{base64_image}"

        message_content.append({
            "type": "text",
            "text": no_html_prompt
        })
        message_content.append({
                                "type": "image_url",
                                "image_url": {
                                    "url": data_url
                                }
                            })
        alts = extract_img_alts(p)

        try:
            cnt=0
            if len(alts)!=4:
                print(f"Warning: img tag num not right for product ID {pid} with img tag num {len(alts)}. Skipping this case.")
                continue
                
            for i, item in enumerate(alts, start=1):
                message_content.append({
                    "type": "text",
                    "text": f"Text description {i}: "+item
                })
                message_content.append({
                    "type": "text",
                    "text": f"Generate an image for Text description {i}. **After generating this single image, stop. Do not generate any more text or images.**"
                })
                payload = {
                    "model": "google/gemini-2.5-flash-image",
                    "messages": [
                        {
                            "role": "user",
                            "content": message_content
                        }
                    ],
                    "modalities": ["image", "text"]
                }

                response = requests.post(url, headers=headers, json=payload)
                result = response.json()
                
                message_content.pop()

                if result.get("choices"):
                    message = result["choices"][0]["message"]
                    if message.get("images"):
                        for j,image in enumerate(message["images"],start=1):
                            if j>1:
                                continue    
                            cnt+=1
                            image_url = image["image_url"]["url"]  # Base64 data URL
                            image_data = image_url.split(",")[1]
                            p_img = Path(args.output_path) / str(pid) / f"{pid}_without_html_{cnt}.jpg"
                            p_img.parent.mkdir(parents=True, exist_ok=True)
                            with open(p_img, "wb") as img_file:
                                img_file.write(base64.b64decode(image_data))
                            print("generate image ",cnt)
                            base64_image = encode_image_to_base64(p_img)
                            data_url = f"data:image/jpeg;base64,{base64_image}"
                            message_content.append({
                                "type": "image_url",
                                "image_url": {
                                    "url": data_url
                                }
                            })
                    else:
                        cnt+=1

        except Exception as e:
            print(f"Error processing product ID {pid}: {e}")
    except Exception as e:
        print(f"Error processing product ID {pid}: {e}")
        continue







