import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.preprocessing import LabelEncoder

class PlantDataset(Dataset):
    def __init__(self, csv_file, transform=None, label_encoder=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        
        if label_encoder is not None:
            self.label_encoder = label_encoder
            self.df['label_idx'] = self.label_encoder.transform(self.df['label'])
        else:
            self.label_encoder = LabelEncoder()
            self.df['label_idx'] = self.label_encoder.fit_transform(self.df['label'])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['path']
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = self.df.iloc[idx]['label_idx']

        if self.transform:
            image = self.transform(image=image)['image']
            
        return image, torch.tensor(label, dtype=torch.long)

# src/data_loader.py - UPDATE get_transforms()
def get_transforms(img_size):
    train_transform = A.Compose([
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.5, 1.0), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2), # Leaves can be oriented any way
        
        # Expert Diversity: Pick one from many distortions
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.ISONoise(p=1.0),
        ], p=0.3),
        
        A.OneOf([
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1.0),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),
        ], p=0.4),

        # Geometric diversity to fight background memorization
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=45, p=0.5),
        
        A.CoarseDropout(
            num_holes_range=(1, 8), 
            hole_height_range=(1, img_size//8), 
            hole_width_range=(1, img_size//8), 
            p=0.3
        ),
        
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    # ... keep val_test_transform as is ...

    val_test_transform = A.Compose([
        A.Resize(height=img_size + 32, width=img_size + 32),
        A.CenterCrop(height=img_size, width=img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return train_transform, val_test_transform