class MergedModel:
    def __init__(self,name):
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM
        self.torch=torch; self.tokenizer=AutoTokenizer.from_pretrained(name); self.model=AutoModelForCausalLM.from_pretrained(name,device_map='auto',torch_dtype='auto').eval()
    def __call__(self,messages):
        t=self.tokenizer; x=t(t.apply_chat_template(messages,tokenize=False,add_generation_prompt=True),return_tensors='pt',add_special_tokens=False).to(self.model.get_input_embeddings().weight.device)
        with self.torch.inference_mode(): y=self.model.generate(**x,max_new_tokens=768,do_sample=False,pad_token_id=t.eos_token_id)
        return t.decode(y[0,x.input_ids.shape[1]:],skip_special_tokens=True)
