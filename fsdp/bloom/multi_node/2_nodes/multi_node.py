import os
import torch
from transformers import (
    BloomForCausalLM,
    BloomTokenizerFast,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    TrainerCallback
)
from datasets import load_dataset
import numpy as np
import re
import string
import mlflow
import contextlib
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig

# Config placeholders from environment
MODEL_NAME = os.getenv("MODEL_NAME", "bigscience/bloom-560m")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "default_experiment")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./outputs")
MAX_LENGTH = int(os.getenv("MAX_LENGTH", 512))
TRAIN_SIZE = int(os.getenv("TRAIN_SIZE", 1000))
EVAL_SIZE = int(os.getenv("EVAL_SIZE", 100))
BATCH_SIZE = int(os.getenv("PER_DEVICE_BATCH_SIZE", 1))
GRAD_ACC_STEPS = int(os.getenv("GRAD_ACC_STEPS", 4))
NUM_EPOCHS = int(os.getenv("NUM_EPOCHS", 5))
LR = float(os.getenv("LEARNING_RATE", 5e-5))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", 0.01))
FP16 = os.getenv("FP16", "False") == "True"
BF16 = os.getenv("BF16", "True") == "True"

IS_MAIN = int(os.environ.get("RANK", 0)) == 0  # RANK is set per process by torch.distributed.launch --use_env

mlflow.set_tracking_uri(str(os.getenv("MLFLOW_URI","")))
if IS_MAIN:  # only rank 0 talks to MLflow; parallel set_experiment calls race to create the experiment
    mlflow.set_experiment(str(os.getenv("MLFLOW_EXPERIMENT_NAME","mlflow_experiment")))
run_name = str(os.getenv("MLFLOW_RUN_GROUP","run_group"))

def load_squad():
    """Load and preprocess the SQuAD dataset for generative QA."""
    tokenizer = BloomTokenizerFast.from_pretrained(MODEL_NAME)
    dataset = load_dataset("squad")

    # def preprocess_function(examples):
    #     inputs = [
    #         f"Question: {q} Context: {c} Answer:"
    #         for q, c in zip(examples["question"], examples["context"])
    #     ]
    #     answers = [
    #         a["text"][0] if a["text"] else "No Answer"
    #         for a in examples["answers"]
    #     ]

    #     model_inputs = tokenizer(
    #         inputs, truncation=True, padding="max_length", max_length=512
    #     )
    #     labels = tokenizer(
    #         answers, truncation=True, padding="max_length", max_length=512
    #     )
    #     labels["input_ids"] = [
    #         [(tok if tok != tokenizer.pad_token_id else -100) for tok in lab]
    #         for lab in labels["input_ids"]
    #     ]
    #     model_inputs["labels"] = labels["input_ids"]
    #     return model_inputs
    def preprocess_function(examples):
        prompts = [f"Question: {q} Context: {c} Answer:" for q, c in zip(examples["question"], examples["context"])]
        answers = [" " + (a["text"][0] if a["text"] else "No Answer") + tokenizer.eos_token for a in examples["answers"]]
        p_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(answers, add_special_tokens=False)["input_ids"]
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for p, a in zip(p_ids, a_ids):
            p = p[-(MAX_LENGTH - len(a)):]
            pad = MAX_LENGTH - len(p) - len(a)
            out["input_ids"].append([tokenizer.pad_token_id] * pad + p + a)  # left pad, Bloom default
            out["attention_mask"].append([0] * pad + [1] * (len(p) + len(a)))
            out["labels"].append([-100] * (pad + len(p)) + a)
        return out

    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    return tokenized_dataset, tokenizer


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles, and extra whitespace."""
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(s.split())


def compute_em_and_f1(predicted: str, ground_truth: str):
    """Return Exact-Match and F1 for one prediction/reference pair."""
    pred = normalize_answer(predicted)
    gt = normalize_answer(ground_truth)

    em = int(pred == gt)
    pred_tokens = pred.split()
    gt_tokens = gt.split()
    common = set(pred_tokens) & set(gt_tokens)
    if not common:
        return em, 0.0

    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return em, f1


def evaluate_model(trainer, dataset, tokenizer):
    """Evaluate a model on `dataset` using EM and F1."""
    em_scores, f1_scores = [], []

    for example in dataset:
        # input_ids = torch.tensor([example["input_ids"]]).to(trainer.args.device)
        # attention_mask = torch.tensor(
        #     [example["attention_mask"]]
        # ).to(trainer.args.device)
        start = next(i for i, t in enumerate(example["labels"]) if t != -100)
        input_ids = torch.tensor([example["input_ids"][:start]]).to(trainer.args.device)
        attention_mask = torch.tensor([example["attention_mask"][:start]]).to(trainer.args.device)
        with trainer.model.summon_full_params(module=trainer.model):
            outputs = trainer.model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=50,
                do_sample=False,
            )

        generated_answer = tokenizer.decode(
            outputs[0], skip_special_tokens=True
        ).split("Answer:")[-1].strip()

        reference_answer = tokenizer.decode(
            [tok for tok in example["labels"] if tok != -100],
            skip_special_tokens=True,
        ).strip()

        em, f1 = compute_em_and_f1(generated_answer, reference_answer)
        em_scores.append(em)
        f1_scores.append(f1)

    return {"exact_match": np.mean(em_scores), "f1": np.mean(f1_scores)}

def main():

    ds, tokenizer = load_squad()
    train_ds=ds["train"].shuffle(42).select(range(TRAIN_SIZE))
    eval_ds =ds["validation"].shuffle(42).select(range(EVAL_SIZE))

    model = BloomForCausalLM.from_pretrained(MODEL_NAME)
    data_collator = DataCollatorForSeq2Seq(tokenizer,model=model,label_pad_token_id=-100)

    fsdp_cfg={
        "mixed_precision": {
            "enabled": True,
            "param_dtype": torch.float16,
            "reduce_dtype": torch.float32,
            "buffer_dtype": torch.float16,
        },
        "transformer_layer_cls_to_wrap":["BloomBlock"],
        "backward_prefetch":"backward_post",
        "forward_prefetch":True,
        "sync_module_states":True,
        "state_dict_type": "sharded_state_dict",
        "offload_to_cpu": True,
        }

    training_args=TrainingArguments(
        output_dir=OUTPUT_DIR,
        report_to="mlflow",
        run_name=EXPERIMENT_NAME,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=4,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACC_STEPS,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LR
        ,weight_decay=WEIGHT_DECAY,
        fp16=FP16,
        bf16=BF16,
        fsdp="full_shard",
        fsdp_config=fsdp_cfg,
        push_to_hub=False
    )

    trainer=Trainer(model=model,
                    args=training_args,
                    train_dataset=train_ds,
                    eval_dataset=eval_ds,
                    tokenizer=tokenizer,
                    data_collator=data_collator,)

    run_ctx = mlflow.start_run(run_name=run_name, log_system_metrics=True) if IS_MAIN else contextlib.nullcontext()
    with run_ctx:
        trainer.train()
        metrics=evaluate_model(trainer,eval_ds,tokenizer)
        print("Metrics:",metrics)
        if IS_MAIN:
            mlflow.log_metrics(metrics, step=NUM_EPOCHS-1)

        # model.save_pretrained(f"./{EXPERIMENT_NAME}")
        # tokenizer.save_pretrained(f"./{EXPERIMENT_NAME}")
        # `model` holds only this rank's FSDP shard. Gathering the full weights is a collective,
        # so every rank must enter this block; with rank0_only, only rank 0 receives them (on CPU).
        with FSDP.state_dict_type(trainer.model, StateDictType.FULL_STATE_DICT,
                                  FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
            full_state_dict = trainer.model.state_dict()
        if IS_MAIN:
            final_model = BloomForCausalLM.from_pretrained(MODEL_NAME, state_dict=full_state_dict)
            mlflow.transformers.log_model(
                transformers_model={"model": final_model, "tokenizer": tokenizer},
                name="fsdp-G4N2-bloom-qa-finetuned",
            )
        
        import torch.distributed as dist
        if dist.is_initialized(): dist.destroy_process_group()

if __name__=="__main__": main()
