from common import config, load, lora
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
import torch

def main():
    c=config(); data=load_dataset('json',data_files=c['train_file'],split='train')
    model,tok,dtype=load(c)
    args=SFTConfig(output_dir=c['sft_output'],max_length=c['max_length'],num_train_epochs=c['epochs'],learning_rate=c['learning_rate'],per_device_train_batch_size=1,gradient_accumulation_steps=8,gradient_checkpointing=True,bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,seed=c['seed'],report_to='none')
    trainer=SFTTrainer(model=model,args=args,train_dataset=data,processing_class=tok,peft_config=lora())
    trainer.train(); trainer.save_model(); tok.save_pretrained(c['sft_output'])
if __name__=='__main__': main()
