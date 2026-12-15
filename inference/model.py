import os
class LocalModel:
    def __init__(self, adapter='rahul7star/ohamlab-engineer-adapter', quantize=True):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from peft import PeftConfig, PeftModel
        self.torch=torch
        token=os.getenv('HF_TOKEN')
        base=PeftConfig.from_pretrained(adapter,token=token).base_model_name_or_path
        self.tokenizer=AutoTokenizer.from_pretrained(base,token=token)
        kw={'token':token,'device_map':'auto'}
        if quantize and torch.cuda.is_available():
            kw['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16)
        self.model=PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base,**kw),adapter,token=token).eval()
    def __call__(self,messages,adapter=True):
        from contextlib import nullcontext
        t=self.tokenizer
        prompt=t.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        x=t(prompt,return_tensors='pt',add_special_tokens=False).to(self.model.get_input_embeddings().weight.device)
        with self.torch.inference_mode(), (nullcontext() if adapter else self.model.disable_adapter()):
            y=self.model.generate(**x,max_new_tokens=768,do_sample=False,pad_token_id=t.eos_token_id)
        return t.decode(y[0,x['input_ids'].shape[1]:],skip_special_tokens=True)
