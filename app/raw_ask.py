"""LLM без RAG для сравнения с ask.py"""
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer

LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(LLM_MODEL)
    llm = AutoModelForCausalLM.from_pretrained(LLM_MODEL)
    msgs = [{"role": "user", "content": args.question}]
    inp = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    out = llm.generate(
        input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
        max_new_tokens=200, do_sample=False,
    )
    print(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()