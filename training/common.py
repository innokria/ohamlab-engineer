import argparse, yaml, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training

def config():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='training/config.yaml')
    with open(parser.parse_args().config) as f: return yaml.safe_load(f)

def load(c):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required')
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(c['model'])
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(c['model'], quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype), device_map={'':0})
    model.config.use_cache = False
    return prepare_model_for_kbit_training(model), tok, dtype

def lora(): return LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules='all-linear',task_type='CAUSAL_LM')
