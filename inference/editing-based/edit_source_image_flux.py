#conda activate benchmark
import argparse
import os
import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm

import torch
from diffusers import FluxKontextPipeline
from diffusers.utils import load_image
import sys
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

pipe = FluxKontextPipeline.from_pretrained("black-forest-labs/FLUX.1-Kontext-dev",cache_dir=local_model_path, torch_dtype=torch.bfloat16)
pipe.to("cuda")

os.makedirs(args.output_path, exist_ok=True)
with open(args.benchmark_path, 'r', encoding='utf-8') as f:
    cases = json.load(f)[args.start:args.end]

for case in tqdm(cases, desc='Benchmark'):
    try:
        source_image = case['source_image']
        pid=case['index']
        input_image = load_image(source_image)

        p_html = Path(args.output_path) / str(pid) / f"{pid}.html"
        if not p_html.exists():
            print(f"Warning: HTML file {p_html} does not exist. Skipping this case.")
            continue
        captions = extract_img_alts(p_html)

        if len(captions)!=4:
            print(f"Warning! The expected number of images is 4 but the actual number is {len(captions)}.")
            continue

        
        for idx, prompt in enumerate(captions, start=1):            
            image = pipe(
                image=input_image,
                prompt=prompt,
                guidance_scale=2.5
            ).images[0]

            p_img = Path(args.output_path) / str(pid) / f"{pid}_edit_{idx}_flux.jpg"
            p_img.parent.mkdir(parents=True, exist_ok=True)
            image.save(p_img)
    except Exception as e:
        print(f"Error processing case {case}: {e}")
        continue




