import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import open_clip 
import torch_directml 
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

# ==========================================
# 1. Configuration & Setup
# ==========================================
def init_environment(seed=42, gpu_idx=1):
    """ตั้งค่า Seed และกำหนด GPU สำหรับ DirectML"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # เช็คว่ามี GPU ถึง index ที่ระบุไหม ถ้าไม่มีให้ใช้ตัว Default
    if torch_directml.device_count() > gpu_idx:
        compute_device = torch_directml.device(gpu_idx)
    else:
        compute_device = torch_directml.device(torch_directml.default_device())
    
    print(f"[*] Initialized System. Using device: {torch_directml.device_name(compute_device.index)}")
    return compute_device

# ==========================================
# 2. Data Preparation Module
# ==========================================
def load_and_merge_data(survey_path, social_path):
    """โหลดข้อมูลจาก CSV และจัดการ Label แบบ Soft Target"""
    survey_df = pd.read_csv(survey_path)
    social_df = pd.read_csv(social_path)

    # จัดการข้อมูลแบบสอบถาม (Questionaire)
    survey_df['target_score'] = survey_df['Num Vote 2'] / (survey_df['Num Vote 1'] + survey_df['Num Vote 2'])
    survey_df['sample_weight'] = survey_df['Num Voter'] / survey_df['Num Voter'].max()

    # จัดการข้อมูลโซเชียล (Instagram) - สลับภาพแบบสุ่ม 50% เพื่อลดความลำเอียงของตำแหน่ง
    swap_mask = np.random.rand(len(social_df)) < 0.5
    social_df.loc[swap_mask, ['Image 1', 'Image 2']] = social_df.loc[swap_mask, ['Image 2', 'Image 1']].values
    
    # ถ้าโดนสลับ ให้เป้าหมายเป็น 0.9 ไม่งั้นเป็น 0.1
    social_df['target_score'] = np.where(swap_mask, 0.9, 0.1)
    social_df['sample_weight'] = 0.5 

    # เลือกเฉพาะคอลัมน์ที่ใช้งานและรวมตาราง
    cols_to_keep = ['Image 1', 'Image 2', 'target_score', 'sample_weight']
    merged_df = pd.concat([survey_df[cols_to_keep], social_df[cols_to_keep]], ignore_index=True)
    return merged_df

class ImagePreferenceDataset(Dataset):
    def __init__(self, dataframe, root_folders, transforms_pipeline=None):
        self.transforms = transforms_pipeline
        self.image_dict = {}
        
        # ค้นหาไฟล์ภาพทั้งหมดในโฟลเดอร์ที่กำหนด
        for folder in root_folders:
            if not os.path.exists(folder): 
                print(f"[!] Warning: Folder not found -> {folder}")
                continue
            for root, _, files in os.walk(folder):
                for file_name in files:
                    if file_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.image_dict[file_name.lower()] = os.path.join(root, file_name)
        
        # คัดกรองเฉพาะแถวที่มีภาพครบทั้ง 2 ภาพ
        valid_data = []
        for _, row in dataframe.iterrows():
            img_a, img_b = str(row['Image 1']).strip().lower(), str(row['Image 2']).strip().lower()
            if img_a in self.image_dict and img_b in self.image_dict:
                valid_data.append({
                    'img_a': self.image_dict[img_a],
                    'img_b': self.image_dict[img_b],
                    'score': row['target_score'],
                    'weight': row['sample_weight']
                })
        self.data_records = valid_data

    def __len__(self): 
        return len(self.data_records)
        
    def __getitem__(self, idx):
        record = self.data_records[idx]
        image_a = Image.open(record['img_a']).convert('RGB')
        image_b = Image.open(record['img_b']).convert('RGB')
        
        if self.transforms:
            image_a = self.transforms(image_a)
            image_b = self.transforms(image_b)
            
        return image_a, image_b, torch.tensor(record['score'], dtype=torch.float32), torch.tensor(record['weight'], dtype=torch.float32)

# ==========================================
# 3. Model Architecture (Siamese Concept)
# ==========================================
class VisionComparatorNet(nn.Module):
    def __init__(self, arch_name):
        super().__init__()
        # Mapping ชื่อโมเดลกับ Pretrained Weights ตัวท็อป
        pretrained_map = {
            'ViT-B-16': 'laion2b_s34b_b88k',
            'convnext_base_w': 'laion2b_s13b_b82k_augreg',
            'ViT-L-14': 'openai',
            'EVA02-B-16': 'eva02'
        }
        weights = pretrained_map.get(arch_name, 'openai')
        self.feature_extractor, _, _ = open_clip.create_model_and_transforms(arch_name, pretrained=weights)
        
        # หาขนาด Output Dimension ของโมเดลแบบไดนามิก
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            embed_dim = self.feature_extractor.encode_image(dummy).shape[1]

        # โครงสร้างส่วนหัวประเมินคะแนน (Scoring Head)
        self.scoring_head = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(), 
            nn.Dropout(0.4),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        features = self.feature_extractor.encode_image(x)
        features = nn.functional.normalize(features, p=2, dim=-1)
        return self.scoring_head(features).squeeze(-1)

    def configure_freezing(self):
        """แช่แข็ง Backbone แต่เปิดให้เทรนแค่ส่วนท้าย 20% และหัว Scorer"""
        for p in self.parameters():
            p.requires_grad = False
        for p in self.scoring_head.parameters():
            p.requires_grad = True
            
        visual_layers = list(self.feature_extractor.visual.parameters())
        layers_to_train = int(len(visual_layers) * 0.2)
        for p in visual_layers[-layers_to_train:]:
            p.requires_grad = True

# ==========================================
# 4. Training Utilities
# ==========================================
def weighted_bce(logits_diff, true_scores, weights):
    """Custom BCE Loss ที่รองรับ Soft Labels และค่าน้ำหนักของแต่ละ Sample"""
    probabilities = torch.sigmoid(logits_diff)
    bce = -(true_scores * torch.log(probabilities + 1e-7) + (1 - true_scores) * torch.log(1 - probabilities + 1e-7))
    return (bce * weights).mean()

def train_one_epoch(model, dataloader, optimizer, device, acc_steps):
    model.train()
    optimizer.zero_grad()
    
    for step, (img1, img2, target, weight) in enumerate(tqdm(dataloader, leave=False)):
        # Data Augmentation (สลับภาพซ้าย-ขวา) แบบ On-the-fly
        if np.random.rand() > 0.5:
            img1, img2, target = img2, img1, 1.0 - target
            
        img1, img2 = img1.to(device), img2.to(device)
        target, weight = target.to(device), weight.to(device)
        
        # คำนวณ Loss ค่อยๆ สะสมไปตาม acc_steps เพื่อรองรับ VRAM ที่จำกัด
        diff_pred = model(img2) - model(img1)
        loss = weighted_bce(diff_pred, target, weight) / acc_steps
        loss.backward()
        
        # อัปเดตเมื่อครบ Batch จำลองที่กำหนด
        if (step + 1) % acc_steps == 0 or (step + 1) == len(dataloader):
            optimizer.step()
            optimizer.zero_grad()

def evaluate(model, dataloader, device):
    model.eval()
    predictions, ground_truths = [], []
    
    with torch.no_grad():
        for img1, img2, target, _ in dataloader:
            img1, img2 = img1.to(device), img2.to(device)
            
            # Test-Time Augmentation (TTA) พลิกภาพแนวนอนเพื่อเพิ่มความแม่นยำ
            diff_normal = model(img2) - model(img1)
            diff_flipped = model(img2.flip(-1)) - model(img1.flip(-1)) 
            ensemble_diff = (diff_normal + diff_flipped) / 2.0
            
            predictions.extend(torch.sigmoid(ensemble_diff).cpu().numpy())
            ground_truths.extend((target >= 0.5).int().numpy())
            
    return roc_auc_score(ground_truths, predictions)

# ==========================================
# 5. Main Execution Script
# ==========================================
if __name__ == '__main__':
    print("="*50)
    print("Starting Aesthetic Ranking Model Training Pipeline")
    print("="*50)

    # 1. กำหนดเส้นทางไฟล์ CSV แบบ Relative Path
    QUESTION_CSV = 'data/data_from_questionaire.csv'
    INTRAGRAM_CSV = 'data/data_from_intragram.csv'
    
    # 2. กำหนดเส้นทางโฟลเดอร์ภาพให้อ่านจากโฟลเดอร์ datasets/
    IMAGE_FOLDERS = [
        'datasets/Questionair Images', 
        'datasets/Intragram Images'
    ]
    
    # สร้างโฟลเดอร์ models/ เตรียมไว้เซฟไฟล์ Weights
    os.makedirs('models', exist_ok=True)

    # เริ่มระบบ
    device = init_environment(seed=42, gpu_idx=1)
    df_master = load_and_merge_data(QUESTION_CSV, INTRAGRAM_CSV)
    all_images = list(set(df_master['Image 1'].str.lower()).union(set(df_master['Image 2'].str.lower())))
    
    print(f"[*] Total unique images prepared: {len(all_images)}")

    # กำหนดค่าพารามิเตอร์สำหรับโมเดลแต่ละตัว (เป้าหมาย Effective Batch Size = 16)
    model_configs = {
        'ViT-B-16':        {'batch': 8, 'acc_steps': 2}, 
        'convnext_base_w': {'batch': 4, 'acc_steps': 4}, 
        'EVA02-B-16':      {'batch': 4, 'acc_steps': 4}, 
        'ViT-L-14':        {'batch': 2, 'acc_steps': 8}  
    }
    
    EPOCHS = 15
    IMG_SIZE = 224
    norm_mean, norm_std = [0.481, 0.457, 0.408], [0.268, 0.261, 0.275]

    # เตรียม Data Augmentation
    train_tfm = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)), 
        transforms.RandomHorizontalFlip(), 
        transforms.ColorJitter(brightness=0.1, contrast=0.1), 
        transforms.ToTensor(), 
        transforms.Normalize(norm_mean, norm_std)
    ])
    val_tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), 
        transforms.ToTensor(), 
        transforms.Normalize(norm_mean, norm_std)
    ])

    for arch_name, config in model_configs.items():
        print(f"\n>>> [{arch_name}] Starting 5-Fold Cross Validation")
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(all_images)):
            val_names = set(np.array(all_images)[val_idx])
            is_val = df_master['Image 1'].str.lower().isin(val_names) | df_master['Image 2'].str.lower().isin(val_names)
            
            train_sub_df = df_master[~is_val].reset_index(drop=True)
            val_sub_df = df_master[is_val].reset_index(drop=True)
            
            # ป้องกัน Error ถ้า Fold นั้นมีคลาสไม่ครบ
            if len(val_sub_df['target_score'].apply(lambda x: 1 if x >= 0.5 else 0).unique()) < 2: 
                continue

            train_loader = DataLoader(ImagePreferenceDataset(train_sub_df, IMAGE_FOLDERS, train_tfm), 
                                      batch_size=config['batch'], shuffle=True)
            val_loader = DataLoader(ImagePreferenceDataset(val_sub_df, IMAGE_FOLDERS, val_tfm), 
                                    batch_size=config['batch'], shuffle=False)

            model = VisionComparatorNet(arch_name).to(device)
            model.configure_freezing()
            
            # แยก Learning Rate ให้ส่วนหลังที่ดึงมาใหม่เรียนรู้เร็วกว่าส่วน Backbone เดิม
            optimizer = optim.AdamW([
                {'params': [p for n, p in model.named_parameters() if p.requires_grad and 'scoring_head' not in n], 'lr': 1e-6},
                {'params': [p for n, p in model.named_parameters() if p.requires_grad and 'scoring_head' in n], 'lr': 1e-4}
            ], weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

            best_score = 0.0
            for epoch in range(EPOCHS):
                train_one_epoch(model, train_loader, optimizer, device, config['acc_steps'])
                scheduler.step()
                
                auc_score = evaluate(model, val_loader, device)
                print(f"    Fold {fold+1}/5 | Epoch {epoch+1:02d}/{EPOCHS} | Valid AUC: {auc_score:.4f}")
                
                # บันทึกโมเดลที่ดีที่สุดของแต่ละ Fold
                if auc_score > best_score:
                    best_score = auc_score
                    save_path = os.path.join('models', f'weights_{arch_name}_f{fold+1}.pt')
                    torch.save(model.state_dict(), save_path)
                    
        print(f"Finished evaluating {arch_name}")
        print("-" * 50)
        
    print("\nAll models trained successfully!")