from common import config, load
from datasets import load_dataset
from peft import PeftModel
from trl import DPOTrainer, DPOConfig
import torch

def main():
    c=config(); data=load_dataset('json',data_files=c['preference_file'],split='train')
    model,tok,dtype=load(c)
    model=PeftModel.from_pretrained(model,c['sft_output'],adapter_name='policy',is_trainable=True)
    model.load_adapter(c['sft_output'],adapter_name='reference',is_trainable=False)
    model.set_adapter('policy')
    args=DPOConfig(output_dir=c['dpo_output'],model_adapter_name='policy',ref_adapter_name='reference',max_length=c['max_length'],max_prompt_length=c['max_length']//2,learning_rate=5e-6,num_train_epochs=1,per_device_train_batch_size=1,gradient_accumulation_steps=8,bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,report_to='none',seed=c['seed'])
    trainer=DPOTrainer(model=model,args=args,train_dataset=data,processing_class=tok)
    trainer.train(); trainer.save_model(); tok.save_pretrained(c['dpo_output'])
if __name__=='__main__': main()
