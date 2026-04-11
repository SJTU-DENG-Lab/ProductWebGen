import os
import json
import re
from bs4 import BeautifulSoup
from tqdm import tqdm
from playwright.sync_api import sync_playwright
import argparse

def screenshot(html_path, save_path):
    try:
        absolute_path = os.path.abspath(html_path)
        file_url = f"file:///{absolute_path.replace(os.sep, '/')}"
        
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.goto(file_url, timeout=30000)
            page.wait_for_function('''() => {
                const images = Array.from(document.images);
                return images.every(img => img.complete);
            }''', timeout=30000)
            page.screenshot(
                path=save_path,
                full_page=True,
                animations="disabled",  # 禁用动画
                timeout=30000
            )
            browser.close()
    except Exception as e:
        print(f"Failed：{html_path} - {str(e)}")

def process_dataset(json_path, root_dir):
    with open(json_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)[args.start:args.end]

    for case in tqdm(dataset):
        product_id = str(case["index"])
        source_image = case["source_image"]
        subdir = os.path.join(root_dir, product_id)
        html_file = os.path.join(subdir, f"{product_id}.html")

        if not os.path.exists(html_file):
            print(f"skip {product_id}: html file not exist")
            continue
            
        acceptable_counts=[5,4,3]    
        if isinstance(acceptable_counts, int):
            acceptable_counts = [acceptable_counts]
        acceptable_counts = sorted(set(acceptable_counts), reverse=True)

        jpg_files = sorted(
            [os.path.join(subdir, f) for f in os.listdir(subdir) if f.lower().endswith(".jpg")]
        )
        jpg_files=[os.path.abspath(p) for p in jpg_files]
        
        imgs = None
        for cnt in acceptable_counts:
            if len(jpg_files) >= cnt:
                imgs = jpg_files[:cnt]
                break

        if imgs is None:
            print(f"Skipped {product_id}: insufficient number of images (requires one of the acceptable counts: {acceptable_counts})")
            continue

        with open(html_file, "r", encoding="utf-8") as f:
            raw_html = f.read()

        if raw_html.startswith("```"):
            raw_html = raw_html.split("\n", 1)[-1]
        if raw_html.endswith("```"):
            raw_html = raw_html.rsplit("\n", 1)[0]

        soup = BeautifulSoup(raw_html, "html.parser")
        img_tags = soup.find_all("img")

        if not img_tags:
            print(f"skip {product_id}: not find <img> tag")
            continue

        if len(img_tags) < 4 or len(img_tags) > 6:
            print("img_tags err")
            continue

        img_tags[0]["src"] = os.path.abspath(source_image)

        for idx, img_tag in enumerate(img_tags[1:], start=1):
            if idx <= len(imgs):
                img_tag["src"] = imgs[idx - 1]

        with open(html_file, "w", encoding="utf-8") as f:
            f.write(str(soup))

        screenshot_save_path = os.path.join(f"{root_dir}/{product_id}", f"{product_id}_screenshot.jpg")
        screenshot(html_file, screenshot_save_path)

        print(f"finish: {product_id}")



# 示例调用
if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark_path", type=str)
    parser.add_argument("--inference_result_path", type=str)
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()

    process_dataset(args.benchmark_path, args.inference_result_path)
