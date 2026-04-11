import re
import base64
from pathlib import Path


from bs4 import BeautifulSoup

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
from PIL import Image
import torch
import random
import numpy as np
import argparse
from pathlib import Path
import json
from tqdm import tqdm
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from utils.handle_html import split_html_to_list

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
        source_image = case['source_image']
        pid=case['index']
        prompt=case['final_user_instruction']

        message_content = []

        p = Path(args.output_path) / str(pid) / f"{pid}.html"
        output_html=p.read_text(encoding="utf-8")
        
        base64_image = encode_image_to_base64(source_image)
        data_url = f"data:image/jpeg;base64,{base64_image}"

        message_content.append({
            "type": "text",
            "text": prompt
        })
        message_content.append({
                                "type": "image_url",
                                "image_url": {
                                    "url": data_url
                                }
                            })
        parts=split_html_to_list(output_html)

        try:
            cnt=0
            message_content.append({
                "type": "text",
                "text": parts[0]
            })
            if len(parts[1:-1])!=4:
                print(f"Warning: Unexpected number of <img> tags ({len(parts[1:-1])}) for product ID {pid}. Skipping this case.")
                continue
            for i, item in enumerate(parts[1:-1], start=1):
                message_content.append({
                    "type": "text",
                    "text": item
                })
                message_content.append({
                    "type": "text",
                    "text": f"Generate an image for the last <img> tag above based on its 'alt' attribute. **Crucially, your entire response must be the generated image. Do not output any HTML, text, or extraneous content.**"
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
                            p_img = Path(args.output_path) / str(pid) / f"{pid}_with_html_{cnt}.jpg"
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







