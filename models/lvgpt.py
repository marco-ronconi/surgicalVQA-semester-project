import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Tokenizer, GPT2Model, GPT2Config, ViTModel, SwinModel, VisualBertConfig, VisualBertModel, BertTokenizer, GPT2LMHeadModel, GPT2TokenizerFast
from torchvision import models
import os
from transformers.utils import logging
logging.set_verbosity_error()

from models.VisualTokenizers import ResNet18Tokenizer, ViTTokenizer, SwinTokenizer, ViTTokenizer_Generation
from models.QuestionsTokenizers import TextEmbedderCholec80, TextEmbedderEndoVis18, TextEmbedderPsiAva
from models.FusionModels import C2GViLBlock
from transformers.modeling_outputs import BaseModelOutput

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class LVGPTClassification(nn.Module):
    """
    LVGPT model for surgical VQA classification tasks.
    """
    def __init__(self, num_class: int = 12, embedding_dim: int = 768, model_version: str = "rs18", model_subversion: str = 'v0', dataset: str = "m18", tokenizer_version: str = "btv2", max_length: int = None, visual_positional_embeddings: str = None):
        """
        Args:
            num_class (int): Number of classes for classification.
            embedding_dim (int): Dimension of the embeddings.
            model_version (str): Model version to determine visual feature extractor.
                - "rs18": ResNet18
                - "vit": ViT
                - "swin": Swin Transformer
            model_subversion (str): Model subversion to determine how the image is processed.
                - For ResNet18:
                    - "v0"/"v1": Treat the image as a single token (global descriptor).
                    - "v2"/"v3": Treat the image as a sequence of tokens (spatial grid/patches).
                - For ViT:
                    - "v0": VisualBERT embedding layer
                    - "v1": NO embedding layer
                - For Swin:
                    - "v0": VisualBERT embedding layer
                    - "v1": NO embedding layer
            dataset (str): Dataset to determine text embedder.
                - "m18": EndoVis18-VQA
                - "c80": Cholec80-VQA
                - "psi": PSI-AVA-VQA
            tokenizer_version (str): Tokenizer version to determine text tokenizer.
                - "btv2": BERT tokenizer version 2
                - "gpt2v1": GPT-2 tokenizer version 1
            visual_positional_embeddings (Tensor, optional): Positional embeddings for visual tokens
                - "zeros": Zero positional embeddings
                - "pos": Like text positional embeddings
        """
        super(LVGPTClassification, self).__init__()
        assert model_version in ["rs18", "vit", "swin"], "Invalid model version"
        assert isinstance(max_length, int), "max_length must be an integer"
        assert dataset in ["m18", "c80", "psi"], "Invalid dataset"
        assert model_subversion in ["v0", "v1", "v2", "v3"], "Invalid model subversion"

        self.model_version = model_version
        self.max_length = max_length
        self.model_subversion = model_subversion
        self.num_class = num_class
        self.embedding_dim = embedding_dim
        self.tokenizer_version = tokenizer_version
        self.dataset = dataset
        self.visual_positional_embeddings = visual_positional_embeddings

        if self.model_version == "rs18":
            self.visual_tokenizer = ResNet18Tokenizer(d_out = self.embedding_dim, model_subversion = self.model_subversion, pretrained = True)
        elif self.model_version == "vit":
            self.visual_tokenizer = ViTTokenizer(d_out = self.embedding_dim, model_subversion = self.model_subversion)
        elif self.model_version == "swin":
            self.visual_tokenizer = SwinTokenizer(d_out = self.embedding_dim, model_subversion = self.model_subversion)

        if self.dataset == "m18":
            self.text_embedder = TextEmbedderEndoVis18(d_out = self.embedding_dim, tokenizer_version = self.tokenizer_version, max_length = self.max_length, pretrained = True)
        elif self.dataset == "c80":
            self.text_embedder = TextEmbedderCholec80(d_out = self.embedding_dim, tokenizer_version = self.tokenizer_version, max_length = self.max_length, pretrained = True)
        elif self.dataset == "psi":
            self.text_embedder = TextEmbedderPsiAva(d_out = self.embedding_dim, tokenizer_version = self.tokenizer_version, max_length = self.max_length, pretrained = True)

        if self.embedding_dim != 768:
            self.embedding_adapter = nn.Linear(self.embedding_dim, 768)
        else:
            self.embedding_adapter = nn.Identity()

        # self.decoder = GPT2Model.from_pretrained('gpt2')
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")
        self.decoder = GPT2Model.from_pretrained(
            "openai-community/gpt2",
            cache_dir=self.CACHE_DIR,
            local_files_only=True
        )
        self.linear_layer = nn.Linear(768, 512)
        # self.LayerNorm = nn.BatchNorm1d(512)
        self.LayerNorm = nn.LayerNorm(512)
        self.Dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(512, self.num_class)


    def forward(self, img: torch.Tensor, question: list) -> torch.Tensor:
        """
        Args:
            img (Tensor): Input image tensor of shape (B, 3, H, W)
            question (list): List of questions (strings) of length B
        Returns:
            Tensor: Logits of shape (B, num_class)
        """
        model_device = next(self.parameters()).device
        visual_embeddings = self.visual_tokenizer(img) # (B, L, 768), with L = 1 if rs18 v0/v1
        visual_embeddings = self.embedding_adapter(visual_embeddings) # (B, L, 768)
        visual_attention_mask = torch.ones(*visual_embeddings.size()[:-1], dtype=torch.long).to(model_device) # (B, L), all ones, all tokens are valid
        # attention mask: 1 indicates valid token, 0 indicates padding token
        visual_token_type_embeddings = torch.ones(*visual_embeddings.size()[:-1], dtype=torch.long).to(model_device) # (B, L)

        if self.visual_positional_embeddings == "zeros":
            img_positional_embeddings = torch.zeros(*visual_embeddings.size()[:-1], dtype=torch.long).to(model_device) # (B, L)
        elif self.visual_positional_embeddings == "pos":
            img_positional_embeddings = torch.arange(0, visual_embeddings.size()[1]).to(model_device) # (L,)
            img_positional_embeddings = img_positional_embeddings.unsqueeze(0).repeat(visual_embeddings.size()[0],1) # (B, L)

        text_embeddings, text_attention_mask = self.text_embedder(question) # (B, N, 768), (B, N) with N = max question length
        text_embeddings = self.embedding_adapter(text_embeddings) # (B, N, 768)
        text_token_type_embeddings = torch.zeros(*text_embeddings.size()[:-1], dtype=torch.long).to(model_device) # (B, N)

        text_positional_embeddings = torch.arange(0, text_embeddings.size()[1]).to(model_device) # (N,)
        text_positional_embeddings = text_positional_embeddings.unsqueeze(0).repeat(text_embeddings.size()[0],1) # (B, N)

        embeddings = torch.cat([text_embeddings, visual_embeddings], dim=1)    # (B, L+N, 768), text tokens first as written in SurgicalGPT paper
        attention_mask = torch.cat([text_attention_mask, visual_attention_mask], dim = 1) # (B, L+N)

        if self.visual_positional_embeddings is not None:
            positional_embeddings = torch.cat([text_positional_embeddings, img_positional_embeddings], dim = 1) # (B, L+N)
            type_embeddings = torch.cat([text_token_type_embeddings, visual_token_type_embeddings], dim = 1) # (B, L+N)
            decoder_outputs = self.decoder(inputs_embeds = embeddings, attention_mask = attention_mask, position_ids = positional_embeddings, token_type_ids = type_embeddings)
        else:
            decoder_outputs = self.decoder(inputs_embeds = embeddings, attention_mask = attention_mask)

        hidden_states = decoder_outputs.last_hidden_state.swapaxes(1,2) # (B, 768, L+N), swap to make pooling on sequence length dimension
        pooled_output = F.adaptive_avg_pool1d(hidden_states, 1).swapaxes(1,2).squeeze(1) # (B, 768), mean pooling
        x = self.linear_layer(pooled_output) # (B, 512)
        x = self.LayerNorm(x) # (B, 512)
        x = self.Dropout(x) # (B, 512)
        logits = self.classifier(x) # (B, num_class)

        return logits