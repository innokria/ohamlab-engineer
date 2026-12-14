
"""Text-only causal LM QLoRA; run from repository root."""

import argparse
import os
from pathlib import Path


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    p.add_argument("--dataset", default="datasets/reviewed_sft.jsonl")
    p.add_argument("--split", default="train")
    p.add_argument("--output", default="outputs/sft")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--resume", default=None)
    p.add_argument("--hub-model", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def normalize(row):
    if row.get("messages"):
        return row["messages"]

    instruction = row.get("instruction", "")
    user_input = row.get("input", "")
    output = row.get("output", "")

    if not instruction or not output:
        raise ValueError("Dataset row must contain instruction and output")

    user_content = instruction
    if user_input:
        user_content += "\n" + user_input

    return [
        {"role": "system", "content": "You are OhamLab Engineer."},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": output},
    ]


def main():
    a = args()

    import torch
    from datasets import load_dataset, Dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )
    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not available. Enable a GPU accelerator in Kaggle."
        )

    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU memory:",
        round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "GiB",
    )

    token = os.environ.get("HF_TOKEN") or None
    kw = dict(token=token, trust_remote_code=a.trust_remote_code)

    print("Loading tokenizer:", a.model)
    tok = AutoTokenizer.from_pretrained(a.model, **kw)

    if not tok.chat_template:
        raise ValueError("Model tokenizer does not have a chat template")

    if not tok.is_fast:
        raise ValueError(
            "This training script requires a fast tokenizer "
            "for reliable assistant-response masking."
        )

    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    tok.padding_side = "right"

    path = Path(a.dataset)

    if path.is_file():
        data = load_dataset(
            "csv" if path.suffix == ".csv" else "json",
            data_files=str(path),
            split="train",
        )
    else:
        data = load_dataset(
            a.dataset,
            split=a.split,
            token=token,
        )

    examples = []
    skipped = 0

    print("Preparing training examples...")

    for index, row in enumerate(data):
        messages = normalize(row)

        if not messages or messages[-1]["role"] != "assistant":
            skipped += 1
            continue

        # Fold system message into the first user message.
        # This supports templates that do not accept system roles.
        if messages[0]["role"] == "system":
            if len(messages) < 2 or messages[1]["role"] != "user":
                raise ValueError(
                    f"Row {index}: system message must be followed by user"
                )

            messages = [
                {
                    "role": "user",
                    "content": (
                        messages[0]["content"]
                        + "\n\n"
                        + messages[1]["content"]
                    ),
                }
            ] + messages[2:]

        # Render both parts as text.
        prompt_text = tok.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
        )

        full_text = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        # Check the actual text boundary, not token IDs.
        if not full_text.startswith(prompt_text):
            raise ValueError(
                f"Row {index}: rendered prompt is not a prefix "
                "of the full conversation. Check the model chat template."
            )

        prompt_chars = len(prompt_text)

        # Tokenize the complete conversation only once.
        encoded = tok(
            full_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )

        input_ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]

        if len(input_ids) > a.max_length:
            skipped += 1
            continue

        # Mask prompt tokens. Train only on assistant response tokens.
        labels = []

        for token_id, (start, end) in zip(input_ids, offsets):
            if start < prompt_chars:
                labels.append(-100)
            else:
                labels.append(token_id)

        # Skip examples with no assistant tokens available for training.
        if not any(label != -100 for label in labels):
            skipped += 1
            continue

        examples.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            }
        )

    print("Usable examples:", len(examples))
    print("Skipped examples:", skipped)
    print("Total dataset rows:", len(data))

    if not examples:
        raise ValueError(
            "No usable examples. Check dataset structure and max-length."
        )

    print("Loading model:", a.model)

    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        **kw,
        device_map={"": 0},
        torch_dtype=dtype,
        attn_implementation="eager",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
    )

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(model)

    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )

    model.print_trainable_parameters()

    def collate(rows):
        n = max(len(r["input_ids"]) for r in rows)

        return {
            "input_ids": torch.tensor([
                r["input_ids"] + [tok.pad_token_id] * (
                    n - len(r["input_ids"])
                )
                for r in rows
            ]),
            "attention_mask": torch.tensor([
                r["attention_mask"] + [0] * (
                    n - len(r["attention_mask"])
                )
                for r in rows
            ]),
            "labels": torch.tensor([
                r["labels"] + [-100] * (
                    n - len(r["labels"])
                )
                for r in rows
            ]),
        }

    os.makedirs(a.output, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=a.output,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=1e-4,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        fp16=dtype == torch.float16,
        bf16=dtype == torch.bfloat16,
        optim="paged_adamw_8bit",
        logging_steps=1,
        save_steps=10,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        train_dataset=Dataset.from_list(examples),
        data_collator=collate,
        args=training_args,
    )

    trainer.train(resume_from_checkpoint=a.resume)

    trainer.save_model(a.output)
    tok.save_pretrained(a.output)

    print("Training output saved to:", a.output)

    if a.hub_model:
        model.push_to_hub(
            a.hub_model,
            token=token,
            private=True,
        )
        tok.push_to_hub(
            a.hub_model,
            token=token,
            private=True,
        )

        print("Uploaded model:", a.hub_model)


if __name__ == "__main__":
    main()
