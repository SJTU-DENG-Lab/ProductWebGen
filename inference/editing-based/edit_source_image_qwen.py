import argparse
import os
import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm

import torch
import sys
from diffusers import QwenImageEditPipeline
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from utils.handle_html import extract_img_alts

parser = argparse.ArgumentParser()
parser.add_argument("--benchmark_path", type=str)
parser.add_argument("--model_path", type=str)
parser.add_argument("--start", type=int)
parser.add_argument("--end", type=int)
parser.add_argument("--output_path", type=str)
args = parser.parse_args()



local_model_path = args.model_path

pipeline = QwenImageEditPipeline.from_pretrained(
    "Qwen/Qwen-Image-Edit",
    cache_dir=local_model_path
)
print("pipeline loaded")
pipeline.to(torch.bfloat16)
pipeline.to("cuda")
pipeline.set_progress_bar_config(disable=None)

os.makedirs(args.output_path, exist_ok=True)
with open(args.benchmark_path, 'r', encoding='utf-8') as f:
    cases = json.load(f)[args.start:args.end]

for case in tqdm(cases, desc='Benchmark'):
    try:
        source_image = case['source_image']
        pid=case['index']
        img = Image.open(source_image).convert('RGB')

        p_html = Path(args.output_path) / str(pid) / f"{pid}.html"
        if not p_html.exists():
            print(f"Warning: HTML file {p_html} does not exist. Skipping this case.")
            continue
        captions = extract_img_alts(p_html)

        if len(captions)!=4:
            print(f"Warning! The expected number of images is 4 but the actual number is {len(captions)}.")
            continue

        for idx, prompt in enumerate(captions, start=1):
            print(prompt)
            
            inputs = {
                "image": img,
                "prompt": prompt,
                "generator": torch.manual_seed(0),
                "true_cfg_scale": 4.0,
                "negative_prompt": " ",
                "num_inference_steps": 50,
            }

            with torch.inference_mode():
                output = pipeline(**inputs)
                output_image = output.images[0]
            p_img = Path(args.output_path) / str(pid) / f"{pid}_edit_{idx}_qwen.jpg"
            p_img.parent.mkdir(parents=True, exist_ok=True)
            output_image.save(p_img)
    except Exception as e:
        print(f"Error processing case {case}: {e}")
        continue




