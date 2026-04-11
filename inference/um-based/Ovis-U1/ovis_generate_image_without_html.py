import os
import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import argparse
import re
import sys
import torch
from transformers import AutoModelForCausalLM
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from utils.handle_html import extract_img_alts
from utils.prompt import NO_HTML_SYSTEM_PROMPT

parser = argparse.ArgumentParser()
parser.add_argument("--benchmark_path", type=str)
parser.add_argument("--model_path", type=str)
parser.add_argument("--start", type=int)
parser.add_argument("--end", type=int)
parser.add_argument("--output_path", type=str)
args = parser.parse_args()

def build_inputs_for_text(model, text_tokenizer, prompt, pil_image):
    prompt, input_ids, pixel_values, grid_thws = model.preprocess_inputs(
        prompt, [pil_image], return_labels=False, multimodal_type='single_image'
    )
    attention_mask = torch.ne(input_ids, text_tokenizer.pad_token_id)
    input_ids = input_ids.unsqueeze(0).to(device=model.device)
    attention_mask = attention_mask.unsqueeze(0).to(device=model.device)
    if pixel_values is not None:
        pixel_values = pixel_values.to(device=model.device, dtype=torch.bfloat16)
    if grid_thws is not None:
        grid_thws = grid_thws.to(device=model.device)
    return input_ids, pixel_values, attention_mask, grid_thws

def run_text_generation(model, pil_image, prompt):
    text_tokenizer = model.get_text_tokenizer()
    gen_kwargs = dict(
        max_new_tokens=4096,
        do_sample=True,
        eos_token_id=text_tokenizer.eos_token_id,
        pad_token_id=text_tokenizer.pad_token_id,
    )
    prompt = "<image>\n" + prompt
    input_ids, pixel_values, attention_mask, grid_thws = build_inputs_for_text(model, text_tokenizer, prompt, pil_image)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output_ids = model.generate(input_ids, pixel_values=pixel_values, attention_mask=attention_mask, grid_thws=grid_thws, **gen_kwargs)[0]
        gen_text = text_tokenizer.decode(output_ids, skip_special_tokens=True)
    return gen_text

def load_blank_image(width, height):
    return Image.new("RGB", (width, height), (255, 255, 255)).convert('RGB')

def build_inputs_for_edit(model, text_tokenizer, visual_tokenizer, prompt, pil_image_list, target_width, target_height):
    pil_image_list_new= []
    cnt=0
    final_vae_pixel_values = None
    for pil_image in pil_image_list:
        cnt+=1
        if pil_image is not None:
            target_size = (int(target_width), int(target_height))
            pil_image, vae_pixel_values, _ = model.visual_generator.process_image_aspectratio(pil_image, target_size)
            vae_pixel_values = vae_pixel_values.unsqueeze(0).to(device=model.device)
            if cnt==1:
                final_vae_pixel_values = vae_pixel_values.clone()
            width, height = pil_image.width, pil_image.height
            resized_height, resized_width = visual_tokenizer.smart_resize(height, width, max_pixels=visual_tokenizer.image_processor.min_pixels)
            pil_image = pil_image.resize((resized_width, resized_height))
            pil_image_list_new.append(pil_image)
        else:
            vae_pixel_values = None

    prompt, input_ids, pixel_values, grid_thws = model.preprocess_inputs(
        prompt, pil_image_list_new, return_labels=False, multimodal_type='multiple_image'
    )
    attention_mask = torch.ne(input_ids, text_tokenizer.pad_token_id)
    input_ids = input_ids.unsqueeze(0).to(device=model.device)
    attention_mask = attention_mask.unsqueeze(0).to(device=model.device)
    if pixel_values is not None:
        pixel_values = pixel_values.to(device=model.device, dtype=torch.bfloat16)
    if grid_thws is not None:
        grid_thws = grid_thws.to(device=model.device)
    return input_ids, pixel_values, attention_mask, grid_thws, final_vae_pixel_values


def build_inputs_for_edit_uncon(model, text_tokenizer, visual_tokenizer, prompt, pil_image, target_width, target_height):
    if pil_image is not None:
        target_size = (int(target_width), int(target_height))
        pil_image, vae_pixel_values, _ = model.visual_generator.process_image_aspectratio(pil_image, target_size)
        vae_pixel_values = vae_pixel_values.unsqueeze(0).to(device=model.device)
        width, height = pil_image.width, pil_image.height
        resized_height, resized_width = visual_tokenizer.smart_resize(height, width, max_pixels=visual_tokenizer.image_processor.min_pixels)
        pil_image = pil_image.resize((resized_width, resized_height))
    else:
        vae_pixel_values = None

    prompt, input_ids, pixel_values, grid_thws = model.preprocess_inputs(
        prompt, [pil_image], return_labels=False, multimodal_type='single_image'
    )
    attention_mask = torch.ne(input_ids, text_tokenizer.pad_token_id)
    input_ids = input_ids.unsqueeze(0).to(device=model.device)
    attention_mask = attention_mask.unsqueeze(0).to(device=model.device)
    if pixel_values is not None:
        pixel_values = pixel_values.to(device=model.device, dtype=torch.bfloat16)
    if grid_thws is not None:
        grid_thws = grid_thws.to(device=model.device)
    return input_ids, pixel_values, attention_mask, grid_thws, vae_pixel_values


def run_image_edit(model, input_img, prompt, **kwargs):
    text_tokenizer = model.get_text_tokenizer()
    visual_tokenizer = model.get_visual_tokenizer()
    
    width, height = input_img[0].size
    height, width = visual_tokenizer.smart_resize(height, width, factor=32)

    gen_kwargs = {
        'max_new_tokens': 1024, 'use_cache': True,
        'height': height, 'width': width, 'seed': 42,
        **kwargs 
    }

    uncond_image = load_blank_image(width, height)
    uncond_prompt = "<image>\nGenerate an image."
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        input_ids, pixel_values, attention_mask, grid_thws, _ = build_inputs_for_edit_uncon(model, text_tokenizer, visual_tokenizer, uncond_prompt, uncond_image, width, height)
        no_both_cond = model.generate_condition(input_ids, pixel_values=pixel_values, attention_mask=attention_mask, grid_thws=grid_thws, **gen_kwargs)

        input_img_resized_list = [input_img_item.resize((width, height)) for input_img_item in input_img]
        input_ids, pixel_values, attention_mask, grid_thws, _ = build_inputs_for_edit(model, text_tokenizer, visual_tokenizer, uncond_prompt, input_img_resized_list, width, height)
        no_txt_cond = model.generate_condition(input_ids, pixel_values=pixel_values, attention_mask=attention_mask, grid_thws=grid_thws, **gen_kwargs) 

        #prompt = "<image>\n" + prompt.strip()
        input_ids, pixel_values, attention_mask, grid_thws, vae_pixel_values = build_inputs_for_edit(model, text_tokenizer, visual_tokenizer, prompt, input_img_resized_list, width, height)
        cond = model.generate_condition(input_ids, pixel_values=pixel_values, attention_mask=attention_mask, grid_thws=grid_thws, **gen_kwargs)
        #print(vae_pixel_values.shape)
        cond["vae_pixel_values"] = vae_pixel_values
        
        images = model.generate_img(cond=cond, no_both_cond=no_both_cond, no_txt_cond=no_txt_cond, **gen_kwargs)
    
    return images[0] if images else None


def run_benchmark(
    model,
    test_json: str,
    output_dir: str,
    edit_kwargs: dict,
):
    os.makedirs(output_dir, exist_ok=True)
    with open(test_json, 'r', encoding='utf-8') as f:
        cases = json.load(f)[args.start:args.end]

    for case in tqdm(cases, desc=f'Benchmark ({args.start}-{args.end})'):
        try:
            pid = case['index']
            source_image = case['source_image']
            visual_content_instruction = case.get('visual_content_instruction', None)
            img = Image.open(source_image).convert('RGB')
            understanding_prompt = f"""{NO_HTML_SYSTEM_PROMPT} {visual_content_instruction}"""
            prompt="<image>\n"+understanding_prompt.strip()
            image_list= [img]  

            p = Path(output_dir) / str(pid) / f"{pid}.html"
            alts=extract_img_alts(p)            

            if len(alts)!=4:
                print(f"Warning: img tag num not right for product ID {pid} with img tag num {len(alts)}. Skipping this case.")
                continue
            print(f"Running Edit task for {pid}...")
            for i, item in enumerate(alts, start=1):
                prompt +=item.strip()
                out_img = run_image_edit(model, image_list, prompt, **edit_kwargs)

                image_list.append(out_img)
                prompt+="<image>\n"
                
                p_img = Path(output_dir) / str(pid) /f"{pid}_without_html_{i}.jpg"
                p_img.parent.mkdir(parents=True, exist_ok=True)
                if out_img:
                    out_img.save(p_img)
                    print(f"Saved edited image to {p_img}")
                else:
                    print(f"Warning: Image generation failed for caption '{cap}'")
        except Exception as e:
            print(f"Error processing product ID {pid}: {e}")
            continue

if __name__ == '__main__':
    print("Initializing Ovis model...")
    ovis_model, loading_info = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        output_loading_info=True,
        trust_remote_code=True
    )
    print(f'Loading info of Ovis-U1:\n{loading_info}')
    ovis_model = ovis_model.eval().to("cuda")
    print("Ovis model initialized successfully.")

    EDIT_KWARGS = dict(
        steps=50,
        img_cfg=1.5,
        txt_cfg=7.5,
    )

    run_benchmark(
        model=ovis_model,
        test_json=args.benchmark_path,
        output_dir=args.output_path,
        edit_kwargs=EDIT_KWARGS,
    )