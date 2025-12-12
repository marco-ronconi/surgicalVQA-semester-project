import os
import glob
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
from transformers import ViTFeatureExtractor, AutoFeatureExtractor, BertTokenizer, GPT2Tokenizer
from transformers import ViTImageProcessor
from transformers import AutoImageProcessor

class SurgicalGPTCholec80Dataset(Dataset):
    """
    Dataset class for Cholec80-VQA surgical video dataset for classification tasks.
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
        elif transform is not None:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize((300, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

        self.labels = ['no', 'calot triangle dissection', 'yes', '1', '2', 'gallbladder dissection', 
                        'clipping cutting', 'gallbladder retraction', '0', 'cleaning coagulation', 
                        'gallbladder packaging', 'preparation', '3']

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
            tuple: (img_loc, image, question, label) where label is the classification label.
        """
        loc = self.vqas[idx][0].split("/")
        '''
        loc[0] = "dataset"
        loc[1] = "Cholec80-VQA"
        loc[2] = "Classification"
        loc[3] = "22"
        loc[-1]= "400_something.txt"
        '''
        img_loc = os.path.join(loc[0],loc[1], 'cropped_image',loc[3],loc[-1].split('_')[0]+'.png')
        if self.transform:
            img = Image.open(img_loc)
            img = self.transform(img)
        else:
            img = self.feature_extractor(Image.open(img_loc), return_tensors = "pt")
        
        question = self.vqas[idx][1].split("|")[0]
        answer = self.vqas[idx][1].split("|")[1]
        label = self.labels.index(str(answer))

        return img_loc, img, question, label


class SurgicalGPTEndoVis18Dataset(Dataset):
    """
    Dataset class for EndoVis18-VQA surgical video dataset for classification tasks.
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
        elif transform is not None:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize((300, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

        self.labels = ['kidney', 'Idle', 'Grasping', 'Retraction', 'Tissue_Manipulation',
                        'Tool_Manipulation', 'Cutting', 'Cauterization', 'Suction', 
                        'Looping', 'Suturing', 'Clipping', 'Staple', 'Ultrasound_Sensing',
                        'left-top', 'right-top', 'left-bottom', 'right-bottom']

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
            tuple: (img_loc, image, question, label) where label is the classification label.
        """
        loc = self.vqas[idx][0].split("/")
        img_loc = os.path.join(loc[0],loc[1],loc[2], 'left_frames',loc[-1].split('_')[0]+'.png')
        if self.transform:
            img = Image.open(img_loc)
            img = self.transform(img)
        else:
            img = self.feature_extractor(Image.open(img_loc), return_tensors = "pt")
        
        question = self.vqas[idx][1].split("|")[0]
        answer = self.vqas[idx][1].split("|")[1]
        label = self.labels.index(str(answer))

        return img_loc, img, question, label

class SurgicalGPTPSIAVADataset(Dataset):
    """
    Dataset class for PSI-AVA-VQA surgical video dataset for classification tasks.
    """
    def __init__(self, sequences: list, model_version: str = None, transform: transforms.Compose = None):
        """
        Args:
            sequences (list): List of data paths to use.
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
        elif transform is not None:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize((300, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

        self.labels =  ["top left", "top right", "bottom left", "bottom right",
                "Complejo_venoso_dorsal", "Control_Pediculos", "Espacio_de_Retzius", "Fascia_Denonvilliers","Id_Cuello_Vesical", 
                "LPAD", "LPAI", "Rec_Cuello_Vesical", "Separacion_Prostata_Uretra", "Tiempo_muerto", "Vesículas_Seminales",
                "Anudar", "Clip_Pediculos", "Corte", "Corte_Prostata", "Corte_Vejiga", "Diseccion_Denon", "Diseccion_Ganglios_Iliacos",
                "Diseccion_Ganglios_Obturadores", "Diseccion_Prevesical", "Diseccion_Prostata", "Diseccion_Seminal", "Empacar_Ganglios",  
                "Empacar_Prostata", "Halar_sutura", "Id_Vena_Arteria_Iliaca", "Pasar_Aguja_Cuello", "Pasar_Aguja_Cvdp", "Pasar_Aguja_Uretra", 
                "Succion","Sujetar_Prostata"]
        
        self.filenames = []
        for seq in sequences: self.filenames += glob.glob(str(seq))
        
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
            tuple: (img_loc, image, question, label) where label is the classification label
        """
        loc = self.vqas[idx][0].split("/")
        frame = self.vqas[idx][1].split("|")[0]

        img_loc = os.path.join(loc[0],loc[1],'keyframes', frame)
        if self.transform:
            img = Image.open(img_loc)
            img = self.transform(img)
        else:
            img = self.feature_extractor(Image.open(img_loc), return_tensors = "pt")
        
        question = self.vqas[idx][1].split("|")[1]
        answer = self.vqas[idx][1].split("|")[2]
        label = self.labels.index(str(answer))

        return img_loc, img, question, label