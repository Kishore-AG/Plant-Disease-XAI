import os
import pandas as pd
from sklearn.model_selection import train_test_split
import sys
sys.path.append('src')
from utils import load_config

def create_splits():
    cfg = load_config()
    raw_path = cfg['paths']['raw_data']
    split_path = cfg['paths']['splits']
    os.makedirs(split_path, exist_ok=True)

    data = []
    # Process Train Folder to create Train/Val
    train_dir = os.path.join(raw_path, 'train')
    for class_name in os.listdir(train_dir):
        class_path = os.path.join(train_dir, class_name)
        if os.path.isdir(class_path):
            for img in os.listdir(class_path):
                data.append({'path': os.path.join(class_path, img), 'label': class_name})
    
    df = pd.DataFrame(data)
    train_df, val_df = train_test_split(df, test_size=cfg['data']['val_split_size'], 
                                        stratify=df['label'], random_state=cfg['seed'])

    # Process Test Folder
    test_data = []
    test_dir = os.path.join(raw_path, 'test')
    for class_name in os.listdir(test_dir):
        class_path = os.path.join(test_dir, class_name)
        if os.path.isdir(class_path):
            for img in os.listdir(class_path):
                test_data.append({'path': os.path.join(class_path, img), 'label': class_name})
    test_df = pd.DataFrame(test_data)

    # Save to CSV
    train_df.to_csv(os.path.join(split_path, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(split_path, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(split_path, 'test.csv'), index=False)
    
    print(f"Splits created: Train({len(train_df)}), Val({len(val_df)}), Test({len(test_df)})")

if __name__ == "__main__":
    create_splits()