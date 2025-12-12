import json
import os
from torch.utils.data import Dataset
from PIL import Image
from transformers import CLIPImageProcessor
import torchvision.transforms as transforms


class SurgicalGPTSurg396KDataset_Generation(Dataset):
    """
    Dataset class for 396k-dataset from EndoChat Paper
    """
    def __init__(self, json_files: list, data_root_path: str, max_length: int = 30, model_version: str = 'clip', transform: transforms.Compose = None):
        self.json_files = json_files
        self.CACHE_DIR = os.environ.get("HF_HOME", "/cluster/project/hilliges/mronconi/.cache/hf")
        self.data_root_path = data_root_path
        self.max_length = max_length
        self.model_version = model_version

        if model_version == "clip":
            clip_model = "openai/clip-vit-large-patch14-336"
            self.feature_extractor = CLIPImageProcessor.from_pretrained(clip_model, cache_dir=self.CACHE_DIR, local_files_only=True)
            self.transform = None
        elif transform is not None:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize((300, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            self.feature_extractor = None
        
        # Data Loading
        self.vqas = []
        for file_path in json_files:
            print(f"Loading data from {file_path}...")
            full_json_path = os.path.join(self.data_root_path, file_path) if not os.path.exists(file_path) else file_path
            with open(full_json_path, 'r') as f:
                data_list = json.load(f)
                self.vqas.extend(data_list)
        
        print(f"Loaded a total of {len(self.vqas)} samples.")

    def __len__(self):
        """
        Returns the total number of samples.
        """
        return len(self.vqas)
    
    def _resolve_image_path(self, json_relative_path: str) -> str:
        """
        Resolve the image path from the JSON relative path, handling various path formats.
        """
        cleaned_path = json_relative_path
        
        prefix_to_remove = "mnt1/wgk/LLaMA2-Accessory/"
        cleaned_path = cleaned_path.replace(prefix_to_remove, "")
        
        prefix_to_remove_win = "mnt1\\wgk\\LLaMA2-Accessory\\"
        cleaned_path = cleaned_path.replace(prefix_to_remove_win, "")

        cleaned_path = cleaned_path.replace("accessory/finetune_data/", "")
        cleaned_path = cleaned_path.replace("accessory\\finetune_data\\", "")

        if cleaned_path.startswith("finetune_data/EndoVis-VQLA/"):
            cleaned_path = cleaned_path.replace("finetune_data/EndoVis-VQLA/", "EndoVis_part/")
        elif "EndoVis-17-VQA_extended_final" in cleaned_path or "EndoVis-18-VQA_extended" in cleaned_path:
            cleaned_path = os.path.join("EndoVis_part", cleaned_path)
        elif cleaned_path.startswith("finetune_data/C80/"):
            cleaned_path = cleaned_path.replace("finetune_data/", "")
            
        if ":" in cleaned_path or "\\" in cleaned_path:
            path_segments = cleaned_path.split(os.path.sep) 
            cleaned_path = os.path.join(*path_segments[-3:]) 
            if not cleaned_path.lower().startswith('copesd'):
                cleaned_path = os.path.join('CoPESD', cleaned_path)
            
        cleaned_path = cleaned_path.replace(os.path.join('high_light_images', ''), '')
        cleaned_path = cleaned_path.replace('high_light_images/', '')
        
        if cleaned_path.startswith(os.path.sep):
            cleaned_path = cleaned_path[len(os.path.sep):]
            
        cleaned_path = cleaned_path.replace("//", "/").replace("\\\\", "\\")
        return os.path.join(self.data_root_path, cleaned_path)


    def __getitem__(self, idx: int):
        """
        Get item at index idx.
        """
        item = self.vqas[idx]
        question = item["conversations"][0]["value"]
        answer_sentence = item["conversations"][1]["value"]
        json_img_path = item["image"]
        img_loc = self._resolve_image_path(json_img_path)
        
        try:
            img = Image.open(img_loc).convert("RGB")
        except FileNotFoundError as e:
            print(f"ERROR: Image not found at {img_loc}. Skipping sample {idx}.")
            return self.__getitem__((idx + 1) % len(self))
        
        if self.feature_extractor:
            img = self.feature_extractor(img, return_tensors="pt")
        else:
            img = self.transform(img)

        return img_loc, img, question, answer_sentence