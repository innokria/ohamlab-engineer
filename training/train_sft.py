"""Text-only causal LM QLoRA; run from repository root."""
import argparse, os, json
from pathlib import Path

def args():
 p=argparse.ArgumentParser(); p.add_argument('--model',default='Qwen/Qwen2.5-Coder-3B-Instruct'); p.add_argument('--dataset',default='datasets/reviewed_sft.jsonl'); p.add_argument('--split',default='train'); p.add_argument('--output',default='outputs/sft'); p.add_argument('--max-length',type=int,default=1024); p.add_argument('--epochs',type=float,default=2); p.add_argument('--max-steps',type=int,default=-1); p.add_argument('--resume',default=None); p.add_argument('--hub-model',default=None); p.add_argument('--trust-remote-code',action='store_true'); return p.parse_args()

def normalize(row):
 if row.get('messages'): return row['messages']
 return [{'role':'system','content':'You are OhamLab Engineer.'},{'role':'user','content':row['instruction']+('\n'+row['input'] if row.get('input') else '')},{'role':'assistant','content':row['output']}]

def main():
 a=args()
 import torch
 from datasets import load_dataset, Dataset
 from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments
 from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
 if not torch.cuda.is_available(): raise RuntimeError('Select a CUDA GPU in Colab Runtime settings')
 print(torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0).total_memory/2**30,'GiB')
 token=os.environ.get('HF_TOKEN') or None
 kw=dict(token=token,trust_remote_code=a.trust_remote_code)
 tok=AutoTokenizer.from_pretrained(a.model,**kw)
 if not tok.chat_template: raise ValueError('Choose an instruction model with a tokenizer chat template')
 if tok.pad_token_id is None: tok.pad_token=tok.eos_token
 tok.padding_side='right'
 path=Path(a.dataset)
 data=load_dataset('csv' if path.suffix=='.csv' else 'json',data_files=str(path),split='train') if path.is_file() else load_dataset(a.dataset,split=a.split,token=token)
 examples=[]
 for row in data:
  messages=normalize(row)
  if messages[-1]['role']!='assistant': raise ValueError('Expected final assistant answer')
  # Some templates (e.g. Gemma) reject system roles; fold into user turn.
  if messages[0]['role']=='system':
   messages=[dict(messages[1],content=messages[0]['content']+'\n\n'+messages[1]['content'])]+messages[2:]
  prefix=tok.apply_chat_template(messages[:-1],tokenize=True,add_generation_prompt=True)
  full=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=False)
  if full[:len(prefix)]!=prefix: raise ValueError('Chat template prefix mismatch; model needs custom formatting')
  if len(full)>a.max_length or len(full)<=len(prefix): continue
  examples.append(dict(input_ids=full,attention_mask=[1]*len(full),labels=[-100]*len(prefix)+full[len(prefix):]))
 if not examples: raise ValueError('No usable examples; check context length')
 print('Usable examples:',len(examples),'of',len(data))
 dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
 model=AutoModelForCausalLM.from_pretrained(a.model,**kw,device_map={'':0},torch_dtype=dtype,attn_implementation='eager',quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype))
 model.config.use_cache=False
 model=prepare_model_for_kbit_training(model)
 model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules='all-linear',task_type='CAUSAL_LM'))
 model.print_trainable_parameters()
 def collate(rows):
  n=max(len(r['input_ids']) for r in rows); return {k:torch.tensor([r[k]+[pad]*(n-len(r[k])) for r in rows]) for k,pad in [('input_ids',tok.pad_token_id),('attention_mask',0),('labels',-100)]}
 trainer=Trainer(model=model,train_dataset=Dataset.from_list(examples),data_collator=collate,args=TrainingArguments(output_dir=a.output,per_device_train_batch_size=1,gradient_accumulation_steps=8,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},learning_rate=1e-4,num_train_epochs=a.epochs,max_steps=a.max_steps,fp16=dtype==torch.float16,bf16=dtype==torch.bfloat16,optim='paged_adamw_8bit',logging_steps=1,save_steps=10,save_total_limit=2,report_to='none',remove_unused_columns=False))
 trainer.train(resume_from_checkpoint=a.resume); trainer.save_model(a.output); tok.save_pretrained(a.output)
 if a.hub_model:
  model.push_to_hub(a.hub_model,token=token,private=True); tok.push_to_hub(a.hub_model,token=token,private=True)
if __name__=='__main__': main()
