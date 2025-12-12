import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Tokenizer, GPT2Model,  AutoModelForCausalLM, BertTokenizer, GPT2TokenizerFast
from torchvision import models
from transformers import AutoTokenizer, LlamaModel, AutoConfig, BitsAndBytesConfig, AutoModel
from transformers.models.llama.modeling_llama import LlamaModel
import os
from typing import List
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TextEmbedderCholec80(nn.Module):
    """
    Text embedder for Cholec80 dataset using GPT-2 model and various tokenizers.
    """
    def __init__(self, d_out: int = 768, tokenizer_version: str = "btv2", max_length: int = None, pretrained: bool = True):
        super(TextEmbedderCholec80, self).__init__()
        assert isinstance(max_length, int) and max_length > 0
        self.d_out = d_out
        self.tokenizer_version = tokenizer_version
        self.max_length = max_length
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")
        self.text_embedder = GPT2Model.from_pretrained(
            "openai-community/gpt2",
            cache_dir=self.CACHE_DIR,
            local_files_only=True
        )
        self.text_embedder = self.text_embedder.wte.to(device) # word token embeddings. Grabs only that embedding layer (nn.Embedding(50257, 768))

        if self.tokenizer_version == "btv2":
            self.tokenizer = BertTokenizer.from_pretrained('./datasets/bertvocab/v2/bert-Cholec80-VQA/')
        elif self.tokenizer_version == 'gpt2v1':
            self.tokenizer = GPT2Tokenizer.from_pretrained(
                "openai-community/gpt2",
                cache_dir=self.CACHE_DIR,
                local_files_only=True
            )
            self.tokenizer.pad_token = self.tokenizer.eos_token # With GPT-2, the explicit pad_token assignment is necessary for batching to work.

    def forward(self, q: List[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q (list of str): List of input questions.
        Returns:
            text_embeddings (Tensor): Text embeddings of shape (B, L, 768).
            text_attention_mask (Tensor): Attention mask of shape (B, L).
        """
        model_device = next(self.parameters()).device
        questions = []
        for question in q:
            questions.append(question)
        
        texts = self.tokenizer(questions, padding="max_length",max_length= self.max_length, return_tensors="pt")
        texts = {k: (v.to(model_device) if hasattr(v, "to") else v) for k, v in texts.items()} # to bring inputs to device

        text_embeddings = self.text_embedder(texts['input_ids'])
        text_attention_mask = texts['attention_mask']

        return text_embeddings, text_attention_mask

class TextEmbedderEndoVis18(nn.Module):
    """
    Text embedder for EndoVis18 dataset using GPT-2 model and various tokenizers.
    """
    def __init__(self, d_out: int = 768, tokenizer_version: str = "btv2", max_length: int = None, pretrained: bool = True):
        super(TextEmbedderEndoVis18, self).__init__()
        assert isinstance(max_length, int) and max_length > 0
        self.d_out = d_out
        self.tokenizer_version = tokenizer_version
        self.max_length = max_length
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")
        self.text_embedder = GPT2Model.from_pretrained(
            "openai-community/gpt2",
            cache_dir=self.CACHE_DIR,
            local_files_only=True
        )
        self.text_embedder = self.text_embedder.wte.to(device) # word token embeddings. Grabs only that embedding layer (nn.Embedding(50257, 768))

        if self.tokenizer_version == "btv2":
            self.tokenizer = BertTokenizer.from_pretrained('./datasets/bertvocab/v2/bert-EndoVis-18-VQA/')
        elif self.tokenizer_version == 'gpt2v1':
            self.tokenizer = GPT2Tokenizer.from_pretrained(
                "openai-community/gpt2",
                cache_dir=self.CACHE_DIR,
                local_files_only=True
            )
            self.tokenizer.pad_token = self.tokenizer.eos_token # With GPT-2, the explicit pad_token assignment is necessary for batching to work.

    def forward(self, q: List[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q (list of str): List of input questions.
        Returns:
            text_embeddings (Tensor): Text embeddings of shape (B, L, 768).
            text_attention_mask (Tensor): Attention mask of shape (B, L).
        """
        model_device = next(self.parameters()).device
        questions = []
        for question in q:
            questions.append(question)
        
        texts = self.tokenizer(questions, padding="max_length", max_length = self.max_length, return_tensors="pt")
        texts = {k: (v.to(model_device) if hasattr(v, "to") else v) for k, v in texts.items()} # to bring inputs to device

        text_embeddings = self.text_embedder(texts['input_ids'])
        text_attention_mask = texts['attention_mask']

        return text_embeddings, text_attention_mask

class TextEmbedderPsiAva(nn.Module):
    """
    Text embedder for PsiAva dataset using GPT-2 model and various tokenizers.
    """
    def __init__(self, d_out: int = 768, tokenizer_version: str = "btv2", max_length: int = None, pretrained: bool = True):
        super(TextEmbedderPsiAva, self).__init__()
        assert isinstance(max_length, int) and max_length > 0
        self.d_out = d_out
        self.tokenizer_version = tokenizer_version
        self.max_length = max_length
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")
        self.text_embedder = GPT2Model.from_pretrained(
            "openai-community/gpt2",
            cache_dir=self.CACHE_DIR,
            local_files_only=True
        )
        self.text_embedder = self.text_embedder.wte.to(device) # word token embeddings. Grabs only that embedding layer (nn.Embedding(50257, 768))

        if self.tokenizer_version == "btv2":
            self.tokenizer = BertTokenizer.from_pretrained(
                "bert-base-uncased",
                cache_dir=self.CACHE_DIR,
                local_files_only=True
            )
        elif self.tokenizer_version == 'gpt2v1':
            self.tokenizer = GPT2Tokenizer.from_pretrained(
                "openai-community/gpt2",
                cache_dir=self.CACHE_DIR,
                local_files_only=True
            )
            self.tokenizer.pad_token = self.tokenizer.eos_token # With GPT-2, the explicit pad_token assignment is necessary for batching to work.

    def forward(self, q: List[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q (list of str): List of input questions.
        Returns:
            text_embeddings (Tensor): Text embeddings of shape (B, L, 768).
            text_attention_mask (Tensor): Attention mask of shape (B, L).
        """
        model_device = next(self.parameters()).device
        questions = []
        for question in q:
            questions.append(question)
        
        texts = self.tokenizer(questions, padding="max_length",max_length= self.max_length, return_tensors="pt")
        texts = {k: (v.to(model_device) if hasattr(v, "to") else v) for k, v in texts.items()} # to bring inputs to device

        text_embeddings = self.text_embedder(texts['input_ids'])
        text_attention_mask = texts['attention_mask']

        return text_embeddings, text_attention_mask

class TextEmbedderEndoVis18_LLaMA(nn.Module):
    """
    Text embedder for EndoVis18 dataset using LLaMA model and tokenizer.
    """
    def __init__(self, model_name: str = "meta-llama/Meta-Llama-3.1-8B", max_length: int = 128, padding_side: str = "left", load_in_4bit: bool = True, compute_dtype: torch.dtype = torch.bfloat16, add_context: bool = False):
        super(TextEmbedderEndoVis18_LLaMA, self).__init__()
        assert isinstance(max_length, int) and max_length > 0
        assert padding_side in ["left", "right"]

        self.max_length = max_length
        self.load_in_4bit = load_in_4bit
        self.add_context = add_context
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")


        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=self.CACHE_DIR,
            local_files_only=False,
            use_fast=True,
        )
        self.tokenizer.padding_side = padding_side

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or "</s>"
        if self.tokenizer.eos_token is None:
            self.tokenizer.eos_token = self.tokenizer.pad_token

        config = AutoConfig.from_pretrained(
            model_name,
            cache_dir=self.CACHE_DIR,
            local_files_only=False,
        )

        if self.load_in_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
            )
            self.text_embedder = AutoModelForCausalLM.from_pretrained(
                model_name,
                config=config,
                cache_dir=self.CACHE_DIR,
                local_files_only=False,
                quantization_config=bnb_cfg,
                device_map="auto",
                torch_dtype=compute_dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            )
        else:
            self.text_embedder = AutoModelForCausalLM.from_pretrained(
                model_name,
                config=config,
                cache_dir=self.CACHE_DIR,
                local_files_only=False,
                torch_dtype=compute_dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            )

        # niente training qui: freeza
        for p in self.text_embedder.parameters():
            p.requires_grad = False
        self.text_embedder.eval()
        
    @property
    def hidden_size(self):
        return self.text_embedder.config.hidden_size

    def forward(self, q: List[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q (list of str): List of input questions.
        Returns:
            text_embeddings (Tensor): Text embeddings of shape (B, L, 4096).
            text_attention_mask (Tensor): Attention mask of shape (B, L).
        """
        model_device = next(self.parameters()).device
        questions = []
        for question in q:
            questions.append(question)
        enc = self.tokenizer(
            questions,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(model_device)

        input_ids = enc["input_ids"]              # (B, L)
        attn_mask = enc["attention_mask"].long()  # (B, L)

        with torch.no_grad():
            emb = self.text_embedder.get_input_embeddings()(input_ids)  # (B, L, H)

        return emb, attn_mask
    
    def build_prompt(self, question: str, visual_tokens_block: str = "<VISUAL_TOKENS>") -> str:
        if self.add_context:
            SYSTEM_HDR = (
                "[SYSTEM]\n"
                "You are a surgical VQA assistant. Use only the visible evidence from the image.\n"
                "Answer in 1 short, natural sentence, precise and factual.\n\n"
                "Context:\n"
                "- Possible organ: kidney\n"
                "- Possible instruments: bipolar forceps, prograsp forceps, monopolar curved scissors\n"
                "- Possible tool states: Idle, Grasping, Retraction, Tissue Manipulation, Tool Manipulation, "
                "Cutting, Cauterization, Suction, Looping, Suturing, Clipping, Staple, Ultrasound Sensing\n"
                "- Possible positions: left-top, right-top, left-bottom, right-bottom\n\n"
                "Rules:\n"
                "- Respond naturally, not with a label or list of keywords.\n"
                "- Do not mention instruments that are not visible in the image.\n"
                "- Do not put quotation marks around the answer.\n"
            )
        else:
            SYSTEM_HDR = (
                "[SYSTEM]\n"
                "You are a surgical VQA assistant. Use only the visible evidence from the image.\n"
                "Answer in 1 short, natural sentence, precise and factual.\n\n"
                "Rules:\n"
                "- Respond naturally, not with a label or list of keywords.\n"
                "- Do not mention instruments that are not visible in the image.\n"
                "- Do not put quotation marks around the answer.\n"
            )

        q = question.lower()
        if "organ" in q:
            format_rule = "Answer format: a short natural sentence, e.g., The surgery is being performed on the kidney."
        elif "state" in q:
            format_rule = "Answer format: a short sentence describing the current activity of the mentioned tool."
        elif "where" in q:
            format_rule = "Answer format: a short sentence indicating the tool’s location in the scene."
        elif "tools" in q:
            format_rule = ("Answer format: a short sentence that lists only the visible tools, "
                        "e.g., The organ is being operated by the bipolar forceps, prograsp forceps, and monopolar curved scissors.")
        else:
            format_rule = "Answer format: a concise, natural sentence based on the visible content."

        return (
            f"{SYSTEM_HDR}\n"
            f"<IMG_START>\n{visual_tokens_block}\n<IMG_END>\n\n"
            f"[USER]\nQuestion: {question}\n{format_rule}\n[ASSISTANT]\n"
        )
    
    def encode_prompt(self, questions: List[str], prefix: str = "Q: ", suffix: str = "\nA:"):
        """
        Encode a batch of questions into LLaMA embeddings and attention masks.
        Args:
            questions (list of str): List of input questions to be converted into prompt format ("Q: <question>\\nA:").
            prefix (str): Prefix to add before each question.
            suffix (str): Suffix to add after each question.
        Returns:
            emb (Tensor): Tensor of shape (B, L, H) containing LLaMA word embeddings for the encoded prompts.
            attn (Tensor): LongTensor of shape (B, L) representing the attention mask (1 for valid tokens, 0 for padding).
            tok (dict): Dictionary containing the tokenized inputs.
        """
        device = next(self.parameters()).device
        prompts = [self.build_prompt(q, visual_tokens_block="<image_tokens>") for q in questions]
        tok = self.tokenizer(
            prompts, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            emb = self.text_embedder.get_input_embeddings()(tok["input_ids"])
        attn = tok["attention_mask"].long()
        return emb, attn, tok
    
    def encode_prompt_apertus(self, questions: List[str], add_generation_prompt: bool = True):
        """
        Encode a batch of questions into token embeddings and attention masks,
        using the Apertus chat-style template.
        
        Args:
            questions (list[str]): List of input questions (one per sample).
            add_generation_prompt (bool): Whether to append the <|start_header_id|>assistant... prompt.
        
        Returns:
            emb (Tensor): (B, L, H) Apertus word embeddings for the encoded prompts.
            attn (Tensor): (B, L) attention mask.
            tok (dict): Tokenized inputs (ids, masks, etc.)
        """
        device = next(self.parameters()).device

        # format inputs as chat messages
        prompts = []
        for q in questions:
            messages = [{"role": "user", "content": q}]
            chat_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
            prompts.append(chat_text)

        # tokenize all prompts
        tok = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(device)

        with torch.no_grad():
            emb = self.text_embedder.get_input_embeddings()(tok["input_ids"])

        attn = tok["attention_mask"].long()

        return emb, attn, tok

    def encode_answer_inputs(self, answers: List[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode target answer sentences into input/output token sequences for teacher-forced training.
        Args:
            answers (list of str): List of reference answer sentences.
        Returns:
            ans_in_emb (Tensor): Tensor of shape (B, L-1, H) containing LLaMA embeddings for the input answer tokens 
                                (shifted right, used as decoder inputs).
            ans_in_attn (Tensor): LongTensor of shape (B, L-1) representing the attention mask for input tokens 
                                (1 for valid tokens, 0 for padding).
            ans_out_ids (Tensor): LongTensor of shape (B, L-1) containing the target token IDs to predict at each timestep 
                                (input shifted left by one).
        """
        device = next(self.parameters()).device
        eos = self.tokenizer.eos_token
        answers = [a if a.strip().endswith(eos) else a.strip()+eos for a in answers]
        tok = self.tokenizer(
            answers, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt", add_special_tokens=False
        ).to(device)
        input_ids = tok["input_ids"]
        attn = tok["attention_mask"].long()

        print(
            f"[encode_answer_inputs] batch_size={input_ids.size(0)} seq_len={input_ids.size(1)}",
            flush=True,
        )

        # set EOS at the last non-pad position for each sequence
        eos_id = self.tokenizer.eos_token_id
        lengths = attn.sum(dim=1) # number of non-pad tokens per row
        for i in range(input_ids.size(0)):
            L = int(lengths[i].item())
            if L > 0:
                input_ids[i, L-1] = eos_id

        # shift: input = ids[:-1], target = ids[1:]
        ans_in_ids  = input_ids[:, :-1]
        ans_out_ids = input_ids[:,  1:]
        ans_in_attn = attn[:, :-1]
        ans_out_attn = attn[:,  1:]   

        ans_out_ids = torch.where(
            ans_out_attn.bool(),
            ans_out_ids,
            torch.full_like(ans_out_ids, -100)
        )

        with torch.no_grad():
            ans_in_emb = self.text_embedder.get_input_embeddings()(ans_in_ids)

        return ans_in_emb, ans_in_attn, ans_out_ids

class TextEmbedderSurg396k_LLaMA(nn.Module):
    """
    Text embedder for EndoVis18 and Surg-396k dataset using LLaMA model and tokenizer.
    """
    def __init__(self, model_name: str = "meta-llama/Meta-Llama-3.1-8B", max_length: int = 128, padding_side: str = "left", load_in_4bit: bool = True, compute_dtype: torch.dtype = torch.bfloat16, add_context: bool = False):
        super(TextEmbedderSurg396k_LLaMA, self).__init__()
        assert isinstance(max_length, int) and max_length > 0
        assert padding_side in ["left", "right"]

        self.max_length = max_length
        self.load_in_4bit = load_in_4bit
        self.add_context = add_context
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")


        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=self.CACHE_DIR,
            local_files_only=False,
            use_fast=True,
        )
        self.tokenizer.padding_side = padding_side

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or "</s>"
        if self.tokenizer.eos_token is None:
            self.tokenizer.eos_token = self.tokenizer.pad_token

        config = AutoConfig.from_pretrained(
            model_name,
            cache_dir=self.CACHE_DIR,
            local_files_only=False,
        )

        # if '<Image>' not in self.tokenizer.get_vocab():
            # self.tokenizer.add_special_tokens({'additional_special_tokens': ['<Image>']})

        current = torch.cuda.current_device()
        if self.load_in_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
            )
            self.text_embedder = AutoModel.from_pretrained(
                model_name,
                config=config,
                cache_dir=self.CACHE_DIR,
                local_files_only=False,
                quantization_config=bnb_cfg,
                device_map={"": current},
                torch_dtype=compute_dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            )
        else:
            self.text_embedder = AutoModel.from_pretrained(
                model_name,
                config=config,
                cache_dir=self.CACHE_DIR,
                local_files_only=False,
                device_map={"": current},
                torch_dtype=compute_dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            )

        # current_num_tokens = self.text_embedder.get_input_embeddings().num_embeddings
        # if len(self.tokenizer) > current_num_tokens:
            # self.text_embedder.resize_token_embeddings(len(self.tokenizer))
            # print(f"Token embeddings resized from {current_num_tokens} to {len(self.tokenizer)} to include <Image>.")

        for p in self.text_embedder.parameters():
            p.requires_grad = False
        self.text_embedder.eval()
        
    @property
    def hidden_size(self):
        return self.text_embedder.config.hidden_size

    def forward(self, q: List[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q (list of str): List of input questions.
        Returns:
            text_embeddings (Tensor): Text embeddings of shape (B, L, 4096).
            text_attention_mask (Tensor): Attention mask of shape (B, L).
        """
        model_device = next(self.parameters()).device
        questions = []
        for question in q:
            questions.append(question)
        enc = self.tokenizer(
            questions,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(model_device)

        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"].long()

        with torch.no_grad():
            emb = self.text_embedder.get_input_embeddings()(input_ids)

        return emb, attn_mask
    
    def encode_prompt_base(self, questions: List[str], device: str = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
        if device is None:
            device = next(self.parameters()).device
        SYSTEM_MESSAGE = (
            "You are a helpful and detailed surgical VQA assistant. "
            "Your answers must be grounded in the visible content of the following image."
        )

        prompts = []
        for q in questions:
            chat_text = (
                f"Question: {q}\n"
                f"Answer:"
            )
            prompts.append(chat_text)

        tok = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length - 1,
            return_tensors="pt",
            add_special_tokens=False
        ).to(device)

        bos_id = self.tokenizer.bos_token_id
        bos_col = torch.full((tok["input_ids"].size(0), 1), bos_id, device=device)

        tok["input_ids"] = torch.cat([bos_col, tok["input_ids"]], dim=1)
        tok["attention_mask"] = torch.cat([torch.ones_like(bos_col), tok["attention_mask"]], dim=1)

        with torch.no_grad():
            emb = self.text_embedder.get_input_embeddings()(tok["input_ids"])

        attn = tok["attention_mask"].bool()
        return emb, attn, tok
    
    def encode_answer_inputs(self, answers: List[str], device: str = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if device is None:
            device = next(self.parameters()).device

        bos = self.tokenizer.bos_token or "<s>"
        eos = self.tokenizer.eos_token or "</s>"
        answers = [f"{bos} {a.strip()}{'' if a.strip().endswith(eos) else eos}" 
               for a in answers]

        tok = self.tokenizer(
            answers, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt", add_special_tokens=False
        ).to(device)

        input_ids = tok["input_ids"]
        attn      = tok["attention_mask"].to(torch.bool)

        ans_in_ids   = input_ids[:, :-1]
        ans_out_ids  = input_ids[:,  1:]
        ans_in_attn  = attn[:, :-1]
        ans_out_attn = attn[:,  1:]
        ans_out_ids = torch.where(ans_out_attn, ans_out_ids, torch.full_like(ans_out_ids, -100))

        with torch.no_grad():
            ans_in_emb = self.text_embedder.get_input_embeddings()(ans_in_ids)

        return ans_in_emb, ans_in_attn, ans_out_ids
