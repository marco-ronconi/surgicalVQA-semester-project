import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
from transformers import ViTFeatureExtractor, AutoFeatureExtractor, BertTokenizer, GPT2Tokenizer
from transformers import ViTImageProcessor, CLIPImageProcessor
from transformers import AutoImageProcessor

class SurgicalGPTEndoVis18Dataset_Generation(Dataset):
    """
    Dataset class for EndoVis18-VQA surgical video dataset for sentence generation tasks.
    """
    def __init__(self, sequences: list, folder_head: str, folder_tail: str, model_version: str = None, transform: transforms.Compose = None):
        """
        Args:
            sequences (list): List of sequences to use.
            folder_head (str): Path to the folder containing the images.
            folder_tail (str): Suffix to be added to image paths.
            model_version (str): Model version to determine feature extractor.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")
        if model_version == "vit":
            self.feature_extractor = ViTImageProcessor.from_pretrained(
                "google/vit-base-patch16-224-in21k",
                cache_dir=self.CACHE_DIR,
                local_files_only=True
            )
            self.transform = None
        elif model_version == "swin":
            self.feature_extractor = AutoImageProcessor.from_pretrained(
                "microsoft/swin-tiny-patch4-window7-224",
                cache_dir=self.CACHE_DIR,
                local_files_only=True,
                use_fast=True
            )
            self.transform = None
        elif model_version == "clip":
            self.feature_extractor = CLIPImageProcessor.from_pretrained(
                "openai/clip-vit-large-patch14-336",
                cache_dir=self.CACHE_DIR,
                local_files_only=True
            )
            self.transform = None
        elif transform is not None:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize((300, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

        self.filenames = []
        for seq in sequences: self.filenames = self.filenames + glob.glob(folder_head + str(seq) + folder_tail)
        
        self.vqas = []
        for file in self.filenames:
            data = open(file, 'r')
            lines = [line.strip("\n") for line in data if line != "\n"]
            data.close()
            for line in lines:
                self.vqas.append([file, line])

    def __len__(self):
        """
        Returns:
            int: Number of samples in the dataset.
        """
        return len(self.vqas)

    def __getitem__(self, idx: int):
        """
        Args:
            idx (int): Index of the sample to retrieve.
        Returns:
            tuple: (img_loc, image, question, answer_sentence, labels)
        """
        loc = self.vqas[idx][0].split("/")
        img_loc = os.path.join(loc[0],loc[1],loc[2], 'left_frames',loc[-1].split('_')[0]+'.png')
        if self.transform:
            img = Image.open(img_loc).convert("RGB")
            img = self.transform(img)
        else:
            img = self.feature_extractor(Image.open(img_loc).convert("RGB"), return_tensors = "pt")
        
        question = self.vqas[idx][1].split("|")[0]
        answer_sentence = self.vqas[idx][1].split("|")[1]

        return img_loc, img, question, answer_sentence
    

    