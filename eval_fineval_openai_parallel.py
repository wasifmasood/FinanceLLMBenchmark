# pip install openai datasets tqdm pandas nest_asyncio aiofiles

import os
import asyncio
import nest_asyncio
import pandas as pd
from tqdm.asyncio import tqdm
from datasets import load_dataset
from openai import AsyncOpenAI
import aiofiles
import random

nest_asyncio.apply()

# ================= CONFIG =================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "WueMtmmimu_mYA4cFF02SoOECVAAnzxBbzMXDhc9Hdk!")
MODEL_NAME = "Chaperone-Thinking-LQ-1.0"  # e.g., "chaperone-thinking-lq-1.0"
MAX_EXAMPLES = 2      # None = full dataset
CONCURRENCY = 10        # how many simultaneous API calls
OUTPUT_FILE = "fineval_parallel_results.csv"

client = AsyncOpenAI(api_key="WueMtmmimu_mYA4cFF02SoOECVAAnzxBbzMXDhc9Hdk!", base_url="http://localhost:8001/v1")
semaphore = asyncio.Semaphore(CONCURRENCY)

# ================ LOAD DATASET ================
dataset = load_dataset("Salesforce/FinEval", "CFA-Challenge")["test"]
if MAX_EXAMPLES:
    dataset = dataset.select(range(MAX_EXAMPLES))
print(f"Loaded {len(dataset)} samples from FinEval subset 'finqa'")

# ================ MODEL CALL ================
async def eval_single(sample, idx):
    """Evaluate one FinEval sample."""
    
    print(sample)
    async with semaphore:
        context = sample["context"]
        question = sample["question"]
        options = sample["options"]
        correct = sample["answer"]

        prompt = f"""
You are a financial reasoning expert.
Read the context carefully and answer the multiple-choice question.

Context:
{context}

Question: {question}
Options: {options}

Answer with only one letter (A, B, C, or D).
"""

        try:
            response = await client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are a financial reasoning expert."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=10,
            )
            pred = response.choices[0].message.content.strip().upper()[0]
        except Exception as e:
            pred = "ERR"
            print(f"[{idx}] Error: {e}")

        return {"idx": idx, "pred": pred, "correct": correct}

# ================ MAIN ASYNC LOOP ================
async def main():
    tasks = []
    for idx, sample in enumerate(dataset):
        tasks.append(eval_single(sample, idx))

    # Run tasks concurrently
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
    """Save results asynchronously."""
    async with aiofiles.open(OUTPUT_FILE, "w") as f:
        await f.write(df.to_csv(index=False))
    print(f"📁 Saved results to {OUTPUT_FILE}")

# ================ ENTRY POINT ================
if __name__ == "__main__":
    asyncio.run(main())
