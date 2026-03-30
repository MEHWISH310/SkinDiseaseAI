import os
import pandas as pd
import shutil

BASE_DIR = "backend/data/HAM10000"
CSV_PATH = os.path.join(BASE_DIR, "HAM10000_metadata.csv")

IMG_DIRS = [
    os.path.join(BASE_DIR, "HAM10000_images_part_1"),
    os.path.join(BASE_DIR, "HAM10000_images_part_2")
]

OUTPUT_DIR = "backend/data/skin_disease"

df = pd.read_csv(CSV_PATH)

label_map = {
    'mel': 'melanoma',
    'nv': 'nevus',
    'bkl': 'keratosis',
    'bcc': 'basal_cell_carcinoma',
    'akiec': 'actinic_keratosis',
    'vasc': 'vascular_lesion',
    'df': 'dermatofibroma'
}

def find_image(img_id):
    for d in IMG_DIRS:
        path = os.path.join(d, img_id + ".jpg")
        if os.path.exists(path):
            return path
    return None

for _, row in df.iterrows():
    img_id = row['image_id']
    label = label_map[row['dx']]
    
    src = find_image(img_id)
    if src is None:
        continue
    
    dst_folder = os.path.join(OUTPUT_DIR, label)
    os.makedirs(dst_folder, exist_ok=True)
    
    dst = os.path.join(dst_folder, img_id + ".jpg")
    shutil.copyfile(src, dst)

print("✅ Dataset ready!")