from bs4 import BeautifulSoup
import re

def split_html_to_list(s):
    parts = []
    img_iter = list(re.finditer(r'<img\b[^>]*>', s, flags=re.IGNORECASE | re.DOTALL))
    prev = 0
    if img_iter:
        for m in img_iter:
            end_pos = m.end()
            parts.append(s[prev:end_pos])
            prev = end_pos
    parts.append(s[prev:])
    return parts

def extract_img_alts(html_path):
    alts = []
    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()

    soup = BeautifulSoup(html, "html.parser")
    img_tags = soup.find_all("img")

    for img in img_tags[1:]:
        alt = img.get("alt", "")
        alts.append(alt)

    return alts