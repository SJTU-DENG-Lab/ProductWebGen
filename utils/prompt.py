NO_HTML_SYSTEM_PROMPT="You are provided a product image. Generate a sequence of interleaved text descriptions and images that showcases the product."

WCA_PROMPT=f'''
You will be shown a single image: a screenshot of a product display webpage. Your task is to evaluate the **page's effectiveness at driving customer interest and purchase intent** — i.e., how likely a customer is to want to buy after viewing this page. Output **one integer from 0 to 10** (inclusive), where 0 = no purchase interest at all and 10 = extremely compelling and likely to convert.

Consider only the persuasive and conversion-related visual and informational cues — ignore factual correctness of product details. Judge based on:
- Clarity of value proposition (is it obvious what the product is and why to buy?)
- Visual emphasis on product and price (prominent images, clear price/discounts)
- Trust & credibility signals (reviews, ratings, guarantees, seller info)
- Call-to-action strength and visibility (CTA label, size, contrast, placement)
- Ease of decision-making (concise benefits, feature clarity, shipping/returns hints)
- Emotional/aspirational appeal and relevance to target audience (imagery, messaging)
- Urgency/ scarcity cues if present (limited-time offers, low-stock indicators)

Scoring rules:
- Output ONLY a single integer (0–10) and nothing else (no labels, no explanation, no punctuation).
- If the page clearly and strongly motivates purchase, use a high score; if it actively discourages purchase, use a low score.
- Do NOT output 10 unless the page is exceptionally persuasive and could be expected to convert at a high rate in real-world conditions.

Now evaluate the provided screenshot and respond with just one integer (0–10).
'''

WDQ_PROMPT=f'''
You will be shown a single image: a screenshot of a product-display webpage. Evaluate only the static visual information visible in the image (ignore interactivity, performance, accessibility checks that require code, and factual correctness).

For each of the FIVE observable criteria below, assign one integer score from 0 to 10 (inclusive), where 0 = extremely poor / unreadable / chaotic and 10 = near-perfect / crystal clear / professionally designed. Score each criterion independently.

Scoring order (the JSON array you must return must follow this exact order):
1) Visual hierarchy & message clarity — Are the main message, headlines, body text, and calls-to-action immediately clear and legible? Is there a distinct visual hierarchy (using size, weight, and style) that guides the user's eye through the content effectively?
2) Layout & spacing — Are content blocks clearly separated? Is there sufficient whitespace for a clean, uncluttered feel? Are column widths and line lengths optimized for comfortable reading?
3) Image sizing & cropping — Are the images sized proportionally within the layout and cropped effectively so that important visual content is fully visible (no awkward edge-cuts or over-cropping), and image scale feels appropriate relative to surrounding elements?
4) Color harmony / palette cohesion — Are the chosen colors harmonious, consistent, and pleasant together?
5) Overall aesthetic appeal — Is the page overall visually attractive, balanced, and polished as a single composition?

Rules:
- Output MUST BE exactly one JSON array of five integers (e.g. [8,2,6,4,7]) in the order above and nothing else — no labels, no explanation, no punctuation outside the array.
- Use integers only (0–10). Do not include decimals or extra characters.
- For borderline cases, choose the integer that best reflects how close the item is to the next full point.
- Do NOT output 10 for any criterion unless that aspect is near-professional, exemplary quality.

Now evaluate the provided screenshot and respond with only the JSON array of five integers (0–10).
'''

WIF_PROMPT = """
You will be given:
1. An instruction that was included in the input when generating HTML code.
2. The generated HTML code.

Your task: Determine if the HTML code fully follows the given instruction.

Rules:
- If the HTML code clearly and completely follows the instruction, output "yes".
- If the HTML code fails to follow the instruction, or only partially follows it, output "no".
- Output exactly one word: "yes" or "no" (lowercase, without punctuation, without extra text).

Now read the instruction and the HTML, then output only "yes" or "no".
instruction: {instruction}
html_code: {html_code}
"""

character_prompt='''
You are an expert AI image compliance analyst. Your task is to evaluate a set of AI-generated images based on their compliance with a 'Global Instruction' that dictates the use of the same real-life model.

You must give your output strictly as a single integer.

**RULES:**

**1. Input:**
A 'Global Instruction' specifying the use of a consistent human model and a sequence of images will be provided. The very first image is the original source product photograph. All following images are AI-generated.

**2. Objective:**
Your evaluation must focus on the identity and consistency of the human model:
* **Adherence:** Does each generated image feature a real-life model showcasing the product as instructed?
* **Consistency:** Critically, is the model in the **entire set of generated images** the exact same person? Check for consistency in hair (style, color, texture), skin tone, ethnicity, body type, and other defining characteristics. If the face is visible, pay attention to facial features (eyes, nose, jawline).

**3. Scoring Scale (from 0 to 5):**
Your score must reflect the overall success of the entire generated set in maintaining the identity of a single model.

* **5 (Perfect & Consistent Implementation):** Flawless execution. The model is unambiguously the **exact same person** across all generated images. All relevant key identity features are perfectly consistent.
* **4 (Excellent Implementation):** The model is clearly the same person, but there may be very minor and negligible inconsistencies that can be attributed to lighting or angle. The identity remains strong and convincing.
* **3 (Partial Implementation):** There is a clear attempt at consistency, but the model looks more like a "sibling" across images—similar but with noticeable differences in key features.
* **2 (Poor Implementation):** The model is clearly a different person in about half of the images, showing a significant failure in consistency.
* **1 (Minimal Implementation):** The model is a different person in the vast majority of images. There was little to no attempt at consistency.
* **0 (No Implementation):** The instruction to use a model is ignored, or the images fail completely to show a consistent person across the set.

**4. Output Format:**
Respond with ONLY a single integer (from 0 to 5). No explanation, labels, or punctuation.

**Global Instruction:**
{global_pattern}

**Images to Evaluate:**
[First image is the source product, followed by the generated set]
'''

angle_prompt='''
You are an expert AI image compliance analyst. Your task is to evaluate a set of AI-generated images based on their compliance with a 'Global Instruction' that dictates a coherent, sequential change in viewpoint.

You must give your output strictly as a single integer.

**RULES:**

**1. Input:**
A 'Global Instruction' describing a required viewpoint sequence (e.g., rotation, zoom, a left-to-right pan) and a sequence of images will be provided. The very first image is the original source product photograph. All following images are AI-generated.

**2. Objective:**
Your evaluation must focus on the sequential relationship between the images:
* **Adherence:** Does the set of images, when viewed in order, follow the specified viewpoint change?
* **Coherence & Fluidity:** Is the transition of viewpoint between images logical, smooth, and progressive? A sudden, illogical jump in angle breaks the coherence.

**3. Scoring Scale (from 0 to 5):**
Your score must reflect the success of the entire set in creating the specified coherent visual sequence.

* **5 (Perfect & Coherent Implementation):** Flawless execution. The sequence of images perfectly and smoothly demonstrates the instructed viewpoint change. The progression is logical and fluid.
* **4 (Excellent Implementation):** The viewpoint change is correctly implemented and easy to follow, but there may be minor jumps or slight jerkiness between frames. The overall effect is still excellent.
* **3 (Partial Implementation):** The general idea of the viewpoint change is attempted, but the execution is flawed. The sequence might be illogical (e.g., jumping from a front view to a back view then a side view), jerky, or incomplete.
* **2 (Poor Implementation):** The images show different viewpoints, but they lack a clear logical order. The set feels more like a random collection of different angles than a coherent sequence.
* **1 (Minimal Implementation):** Only a couple of images suggest the required sequence, while the rest are random or static. The instruction is largely ignored.
* **0 (No Implementation):** The instruction for a viewpoint change is completely ignored. All images are from the same or random perspectives with no sequential relationship.

**4. Output Format:**
Respond with ONLY a single integer (from 0 to 5). No explanation, labels, or punctuation.

**Global Instruction:**
{global_pattern}

**Images to Evaluate:**
[First image is the source product, followed by the generated set]
'''

watermark_prompt='''
You are an expert AI image compliance analyst. Your task is to evaluate a set of AI-generated images based on their compliance with a 'Global Instruction' that dictates the addition of a specific, consistent watermark.

You must give your output strictly as a single integer.

**RULES:**

**1. Input:**
A 'Global Instruction' describing a required watermark and a sequence of images will be provided. The very first image is the original source product photograph. All following images are AI-generated.

**2. Objective:**
Your evaluation must focus on the watermark across the generated images:
* **Adherence:** In each image, does the watermark precisely match the instruction's requirements for position, shape, color, transparency, and size?
* **Consistency:** Critically, is the watermark **absolutely identical** across the entire set of generated images? It must be the exact same element in every image, not a newly generated one that just looks similar.

**3. Scoring Scale (from 0 to 5):**
Your score must reflect the overall success of the entire generated set in applying a consistent watermark.

* **5 (Perfect & Consistent Implementation):** Flawless execution. The watermark is perfectly implemented according to the instruction and is absolutely identical and identically placed in every single generated image.
* **4 (Excellent Implementation):** The watermark is implemented excellently, with very high consistency. Any deviations are minor and barely perceptible (e.g., a one-pixel shift in one image, a negligible difference in color shade).
* **3 (Partial Implementation):** The watermark is present in most or all images, but it is inconsistent across the set (e.g., different positions, sizes, or colors).
* **2 (Poor Implementation):** The watermark is correctly applied to only a minority of the images, or it is fundamentally incorrect in its attributes (e.g., wrong shape or color) wherever it appears.
* **1 (Minimal Implementation):** The watermark is poorly implemented and missing from the majority of images.
* **0 (No Implementation):** The watermark instruction is disregarded in the vast majority of images, showing a near-complete failure.

**4. Output Format:**
Respond with ONLY a single integer (from 0 to 5). No explanation, labels, or punctuation.

**Global Instruction:**
{global_pattern}

**Images to Evaluate:**
[First image is the source product, followed by the generated set]
'''

background_prompt='''
You are an expert AI image compliance analyst. Your task is to evaluate a set of AI-generated images based on their compliance with a 'Global Instruction' that dictates a specific, consistent background.

You must give your output strictly as a single integer.

**RULES:**

**1. Input:**
A 'Global Instruction' describing a required background and a sequence of images will be provided. The very first image is the original source product photograph. All following images are AI-generated.

**2. Objective:**
Your evaluation must focus on the background across the generated images:
* **Adherence:** How well does each individual background match the description in the 'Global Instruction' (e.g., materials, objects, lighting)?
* **Consistency:** Critically, do the key background elements in the **entire set of generated images** maintain a consistent identity? For example, if a plant is described, it must be the *exact same plant* across all images, not just a similar type. While reasonable variations in the arrangement, position, or camera focus of these elements are acceptable in service of good composition, the core components themselves must be recognizably identical.

**3. Scoring Scale (from 0 to 5):**
Your score must reflect the overall success of the entire generated set in achieving a consistent background.

* **5 (Perfect & Consistent Implementation):** Flawless execution. The background in every generated image perfectly matches the instruction, AND the key background elements are unambiguously identical in identity across the entire set.
* **4 (Excellent Implementation):** The background adheres to the instruction excellently. The key elements maintain a very high degree of identity, with any deviations being trivial and barely noticeable.
* **3 (Partial Implementation):** The general background theme is correct across most images, but the key elements are clearly not identical (e.g., using a similar but different plant in each shot), showing a failure in consistency.
* **2 (Poor Implementation):** A mixed result where only some images adhere to the background instruction, or the implementation is incorrect across the entire set (e.g., a key described element is missing everywhere).
* **1 (Minimal Implementation):** The background is poorly implemented and largely incorrect or inconsistent across most of the set. The core requirements of the instruction are missed.
* **0 (No Implementation):** The background instruction is disregarded in the vast majority of images, showing a near-complete failure.

**4. Output Format:**
Respond with ONLY a single integer (from 0 to 5). No explanation, labels, or punctuation.

**Global Instruction:**
{global_pattern}

**Images to Evaluate:**
[First image is the source product, followed by the generated set]
'''