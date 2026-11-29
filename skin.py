#!/usr/bin/env python
# coding: utf-8

# # Skin Cancer Image Classification
# 
# This notebook loads the skin cancer datasets from the local directories:
# - `Basal Cell Carcinoma`
# - `Dermatofibroma`
# - `Melanoma`

# In[ ]:


import os
import pandas as pd
from PIL import Image

# Base directory where the dataset folders are located
BASE_DIR = r'C:\Users\Hp\OneDrive\Desktop\skincancer'

# Define the class folders
CLASS_DIRS = {
    'Basal Cell Carcinoma': os.path.join(BASE_DIR, 'Basal Cell Carcinoma'),
    'Dermatofibroma': os.path.join(BASE_DIR, 'Dermatofibroma'),
    'Melanoma': os.path.join(BASE_DIR, 'Melanoma'),
}

# Verify each directory exists
for label, path in CLASS_DIRS.items():
    exists = os.path.isdir(path)
    print(f'{label}: {path} -> {"EXISTS" if exists else "MISSING"}')


# In[ ]:


# Build a DataFrame listing every image with its label
records = []

for label, dirpath in CLASS_DIRS.items():
    if not os.path.isdir(dirpath):
        continue
    for fname in os.listdir(dirpath):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.jfif', '.bmp', '.gif')):
            full_path = os.path.join(dirpath, fname)
            records.append({'filename': fname, 'label': label, 'path': full_path})

df = pd.DataFrame(records)
print(f'Total images found: {len(df)}')
print()
print(df['label'].value_counts())
print()
df.head()


# In[ ]:


# Display image dimensions and check for corrupt images
def check_image(path):
    try:
        with Image.open(path) as img:
            return img.size  # (width, height)
    except Exception as e:
        return None

df['size'] = df['path'].apply(check_image)
corrupt = df[df['size'].isna()]

if len(corrupt) > 0:
    print(f'WARNING: {len(corrupt)} corrupt/unreadable images found:')
    print(corrupt[['filename', 'label', 'path']])
else:
    print('All images loaded successfully.')

print()
print('Image size distribution:')
print(df['size'].value_counts())


# ## Summary
# 
# The dataset is now loaded into the `df` DataFrame with columns:
# - `filename` — image file name
# - `label` — diagnosis class (Basal Cell Carcinoma, Dermatofibroma, Melanoma)
# - `path` — full absolute path to the image
# - `size` — (width, height) tuple
