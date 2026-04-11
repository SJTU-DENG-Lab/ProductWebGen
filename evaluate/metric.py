from openai import OpenAI
import time
import json
import os
import base64
import argparse
from tqdm import tqdm
import random
import shutil
from pathlib import Path
from viescore import VIEScore
from PIL import Image
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from utils.prompt import WCA_PROMPT,WDQ_PROMPT,WIF_PROMPT,character_prompt,angle_prompt,watermark_prompt,background_prompt


parser = argparse.ArgumentParser()
parser.add_argument("--benchmark_path", type=str)
parser.add_argument("--inference_result_path", type=str)
parser.add_argument("--start", type=int)
parser.add_argument("--end", type=int)
parser.add_argument("--api_key", type=str)
parser.add_argument("--output_path", type=str)
args = parser.parse_args()

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key=args.api_key,
)

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def llm_evaluate(prompt, image_paths=None, model="google/gemini-2.5-flash-image"): 
    content = [{"type": "text", "text": prompt}]
    if image_paths:
        for path in image_paths:
            base64_image = encode_image_to_base64(path)
            data_url = f"data:image/jpeg;base64,{base64_image}"
            content.append({
                "type": "image_url",
                "image_url": {"url": data_url}
            })
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            max_tokens=128
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"llm evaluate fails: {e}")
        return None
        
with open(args.benchmark_path, "r", encoding="utf-8") as f:
    dataset = json.load(f)[args.start:args.end]

output_path = Path(args.output_path)
dir_to_create = output_path if output_path.suffix == "" else output_path.parent
dir_to_create.mkdir(parents=True, exist_ok=True)

WCA_result = []
WDQ_result=[]
WIF_result=[]
VCIF_result=[]
IPQ_result=[]

for item in tqdm(dataset):
    index=item["index"]
    webpage_instructions=item["webpage_instructions"]
    html_path=f"{args.inference_result_path}/{index}/{index}.html"
    screenshot=f"{args.inference_result_path}/{index}/{index}_screenshot.jpg"
    source_image=item["source_image"]
    visual_content_instruction_type=item["visual_content_instruction_type"]
    visual_content_instruction=item["visual_content_instruction"]
    if not Path(screenshot).exists():
        print(f"Image path does not exist for index {index}: {screenshot}")
        continue
    
    subdir = os.path.join(args.inference_result_path, str(index))
    jpg_files = sorted([
    os.path.join(subdir, f)
    for f in os.listdir(subdir)
    if f.lower().endswith(".jpg") and "screenshot" not in f.lower()
    ])
    all_image_paths=[source_image]+jpg_files
    
    # WCA
    try:
        print("index",index,"WCA")
        data = llm_evaluate(WCA_PROMPT, [screenshot])
        score=int(data.strip())
        if not (0 <= score <= 10):
            print(f"Skipping invalid score for index {index}: {data}")
            continue
        WCA_result.append({"product_id": index, "score": score})
    except Exception as e:
        print(f"Error processing item {item}: {e}")
        continue

    # WDQ
    try:
        print("index",index,"WDQ")
        data = llm_evaluate(WDQ_PROMPT, [screenshot])
        lst = json.loads(data)
    except json.JSONDecodeError:
        try:
            lst = [int(s.strip()) for s in data.split(',')]
        except (ValueError, AttributeError):
            print(f"Skipping completely invalid data for index {index}: {data}")
            continue
    except Exception as e:
        print(f"Skipping due to unexpected error for index {index}: {e}")
        continue

    if (isinstance(lst, list) and len(lst) == 5 and all(isinstance(n, (int, float)) and 0 <= n <= 10 for n in lst)):
        score=sum(d for d in lst) / len(lst)
        WDQ_result.append({"product_id": index, "score": score})

    #WIF
    print("index",index,"WIF")
    with open(html_path, "r", encoding="utf-8") as f:
        html_code = f.read()
    for instruction in webpage_instructions:
        prompt = WIF_PROMPT.format(instruction=instruction, html_code=html_code)
        try:
            data = llm_evaluate(prompt)
            if data== "yes":
                output = 1
            elif data == "no":
                output = 0
            else:
                print(f"Unexpected output for index {index}: {data}")
                continue
            WIF_result.append({
                "index": index,
                "instruction": instruction,
                "output": output
            })
                    
        except Exception as e:
            print(f"Skipping due to unexpected error for index {index}: {e}")
            continue

    #VCIF
    try:
        print("index",index,"VCIF")
        if visual_content_instruction_type=="model":
            prompt=character_prompt
        elif visual_content_instruction_type=="viewpoint":
            prompt=angle_prompt
        elif visual_content_instruction_type=="watermark":
            prompt=watermark_prompt
        elif visual_content_instruction_type=="background":
            prompt=background_prompt
        else:
            print(f"Skipping index {index} due to unknown global pattern category: {visual_content_instruction_type}")
            continue
        data = llm_evaluate(prompt, all_image_paths)

        score=int(data.strip())
        if not (0 <= score <= 5):
            print(f"Skipping invalid score for index {index}: {data}")
            continue
        score=score*2
        VCIF_result.append({"index": index, "score": score, "visual_content_instruction_type": visual_content_instruction_type,"visual_content_instruction": visual_content_instruction})
    except Exception as e:
        print(f"Skipping due to unexpected error for index {index}: {e}")
        continue

    #IPQ
    try:
        print("index",index,"IPQ")
        vie_score = VIEScore(backbone="gpt4o", key_path=args.api_key, model_name="openai/gpt-4o-2024-11-20")
        for image in jpg_files:    
            img = Image.open(image).convert("RGB")
            quality_score = vie_score.evaluate_PQ(img)
            IPQ_result.append({"image_path":image,"score":quality_score})
    except Exception as e:
        print(f"Skipping due to unexpected error for index {index}: {e}")
        continue


wca_avg_score = sum(d["score"] for d in WCA_result) / len(WCA_result) if WCA_result else 0
WCA_results = {
    "average_score": wca_avg_score,
    "detailed_scores": WCA_result
}
with open(f"{args.output_path}/WCA_result.json", "w", encoding="utf-8") as f:
    json.dump(WCA_results, f, indent=4, ensure_ascii=False)

wdq_avg_score = sum(d["score"] for d in WDQ_result) / len(WDQ_result) if WDQ_result else 0
WDQ_results = {
    "average_score": wdq_avg_score,
    "detailed_scores": WDQ_result
}
with open(f"{args.output_path}/WDQ_result.json", "w", encoding="utf-8") as f:
    json.dump(WDQ_results, f, indent=4, ensure_ascii=False)

if WIF_result:
    total = len(WIF_result)
    correct_count = sum(1 for r in WIF_result if r['output'] == 1)
    accuracy = correct_count / total
WIF_results = {
    "accuracy": accuracy,
    "results": WIF_result
}
with open(f"{args.output_path}/WIF_result.json", "w", encoding="utf-8") as f:
    json.dump(WIF_results, f, indent=4, ensure_ascii=False)

vcif_avg_score = sum(d["score"] for d in VCIF_result) / len(VCIF_result) if VCIF_result else 0
VCIF_results = {
    "average_score": vcif_avg_score,
    "detailed_scores": VCIF_result
}
with open(f"{args.output_path}/VCIF_result.json", "w", encoding="utf-8") as f:
    json.dump(VCIF_results, f, indent=4, ensure_ascii=False)

ipq_result_avg = sum(d["score"] for d in IPQ_result) / len(IPQ_result) if IPQ_result else 0
IPQ_results = {
    "average_score": ipq_result_avg,
    "detailed_scores": IPQ_result
}
with open(f"{args.output_path}/IPQ_result.json", "w", encoding="utf-8") as f:
    json.dump(IPQ_results, f, indent=4, ensure_ascii=False)