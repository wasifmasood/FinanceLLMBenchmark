# pip install openai datasets tqdm pandas nest_asyncio aiofiles

import os
import asyncio
import nest_asyncio
import pandas as pd
from tqdm.asyncio import tqdm
from datasets import load_dataset
from openai import AsyncOpenAI
import aiofiles
import re
nest_asyncio.apply()

# ================= CONFIG =================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "WueMtmmimu_mYA4cFF02SoOECVAAnzxBbzMXDhc9Hdk!")
MODEL_NAME = "Chaperone-Thinking-LQ-1.0"  # e.g., "chaperone-thinking-lq-1.0"
SUBSET = "CFA-Challenge"                  # choose dataset subset ("cfa", "finqa", etc.)
MAX_EXAMPLES = 90              # limit for testing; set None for all
CONCURRENCY = 10                # number of parallel requests
OUTPUT_FILE = f"fineval_{SUBSET}_results.csv"

# Base OpenAI-compatible client
client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url="http://localhost:8001/v1")
semaphore = asyncio.Semaphore(CONCURRENCY)



# ---------------- Prompt Sections ---------------- #
SYSTEM_PROMPT = """
You are answering CFA/FinEval-style multiple-choice questions (A–D). Exactly one option is correct.
You must reason step-by-step using a *chain of thought* before selecting the final answer. Use deduction, elimination, and ethical reasoning based on CFA Institute Standards of Professional Conduct and financial logic.

RULES:
1. Wrap your reasoning in <think> ... </think>.
2. Return your final answer inside <final> ... </final> using a single letter (A/B/C/D).
3. Include a **Mandatory Verification Step** at the end of <think>:
   - Recheck your reasoning against CFA standards, ethical principles, and factual finance knowledge.
   - If your reasoning conflicts with evidence or ethical guidance, correct it and adjust the answer.
4. Always end with one definitive <final> choice that matches the verified conclusion.
5. Stop reasoning once your verification step is complete.
6. Never repeat the same reasoning sentence twice.
7. If you are certain of the answer, immediately produce the <final> tag and stop.
8. Do not self-correct more than three times.

OUTPUT FORMAT:
<think>
Step-by-step reasoning → evidence check → verification → correction if needed.
</think>
<final>A</final>/<B>/<C>/<D>
(No other text.)
"""


# ================ LOAD DATASET ================
dataset = load_dataset("Salesforce/FinEval", SUBSET)["test"]
if MAX_EXAMPLES:
    dataset = dataset.select(range(MAX_EXAMPLES))
print(f"Loaded {len(dataset)} examples from FinEval subset '{SUBSET}'")



def extract_final_answer(text: str):
    """
    Extracts the model's final answer letter (A–D / Yes / No / Maybe).
    """
    text = text.strip()

    # 1) XML-like <final> tags
    match = re.search(r"<\s*final\s*>\s*([A-Da-d]|Yes|No|Maybe)\s*<\s*/\s*final\s*>", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # 2) Standalone bracketed tags like <A> / <B>
    match = re.search(r"<\s*([A-Da-d]|Yes|No|Maybe)\s*>", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # 3) "Final answer:" fallback
    match = re.search(r"Final answer[:\- ]*([A-Da-d]|Yes|No|Maybe)", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    # 4) Last-token fallback
    tail = text.strip().split()[-1].strip(").:<>/").upper()
    if tail in ["A", "B", "C", "D", "YES", "NO", "MAYBE"]:
        return tail

    else:
        print("unknow entry: ", text)
        raise ValueError("unknow entry: ", text)


        # return None


# ================ MODEL CALL =================
async def eval_single(sample, idx):
    async with semaphore:
        query = sample["query"]
        correct = sample["answer"].strip().upper()

        USER_PROMPT = f"""
Analyze the following CFA ethics or professional standards scenario.
Apply relevant ethical and professional reasoning before selecting the best answer.

{query}

Respond strictly in the following format:

<think>
(detailed reasoning + verification)
</think>
<final>(A/B/C/D)</final>
"""

        try:
            response = await client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_PROMPT},
                ],
                temperature=0.0001,
                max_tokens=8192,
            )
            output = response.choices[0].message.content.strip()
            # print(output)
            pred = extract_final_answer(output)
            print(pred)
            # pred = match.group(1).upper() if match else "ERR"
        except Exception as e:
            print(f"[{idx}] Error: {e}")
            pred = "ERR"
        res = {"idx": idx, "pred": pred, "correct": correct, "raw_output": output}
        # print(res)
        return res

# ================ MAIN EVAL LOOP ================
async def main():
    tasks = [eval_single(sample, i) for i, sample in enumerate(dataset)]
    results = []

    for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Evaluating"):
        res = await f
        results.append(res)

    df = pd.DataFrame(results)
    df = df[df["pred"].isin(["A", "B", "C", "D"])]

    accuracy = (df["pred"] == df["correct"]).mean()
    print(f"\n✅ Model Accuracy on FinEval ({len(df)} valid samples): {accuracy*100:.2f}%")

    await save_results(df)

async def save_results(df):
    async with aiofiles.open(OUTPUT_FILE, "w") as f:
        await f.write(df.to_csv(index=False))
    print(f"📁 Saved detailed reasoning results to {OUTPUT_FILE}")

# ================ ENTRY =================
if __name__ == "__main__":
    asyncio.run(main())