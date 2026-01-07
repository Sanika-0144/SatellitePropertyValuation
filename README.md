## Satellite Imagery-Based Property Valuation

A cutting-edge multimodal machine learning system that predicts property prices by integrating traditional tabular features with satellite imagery analysis using deep learning.

## Project Overview
This project develops an advanced property valuation system that:
- Combines **tabular property data** with **satellite imagery**
- Uses **transfer learning** (ResNet50) for visual feature extraction
- Implements **multiple model architectures** (XGBoost + Deep Neural Networks)
**Final predictions generated using:** Tabular Only XGBoost

### Prerequisites
- Python 3.10+
- Conda or virtualenv
- 10GB+ free disk space (for images)

### Installation
```bash
# Clone the repository
git clone <your-repo-url>
cd SatellitePropertyValuation

# Create conda environment
conda create -n property_valuation python=3.10 -y
conda activate property_valuation

# Install dependencies
pip install -r requirements.txt
```

### Download Data
Place your data files in the appropriate folders:
- `data/raw/train.xlsx` - Training data
- `data/raw/test2.xlsx` - Test data

### Run the Pipeline

Execute notebooks in this order:
```bash
# 1. Initial Data Exploration
jupyter notebook notebooks/01_preprocessing.ipynb

# 2. Download Satellite Images
python 02_data_fetcher.py

# 3. Extract CNN Features
jupyter notebook notebooks/03_image_feature_extraction(CNN).ipynb

# 4. Train XGBoost Models
jupyter notebook notebooks/04_model_training.ipynb
jupyter notebook notebooks/05_Combined_XgBoost_model.ipynb

# 5. Train Multimodal DNN
jupyter notebook notebooks/06_multimodal_model.ipynb


## Methodology

### 1. Data Collection
- **Properties:** 16,209 training, 5,403 test samples
- **Features:** 26 original tabular features
- **Satellite Images:** 21,612 images downloaded via Esri World Imagery API
- **Image Specs:** 512×512 pixels, satellite view

### 2. Feature Engineering
**Tabular Features (26):**
- Original: bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront, view, condition, grade, lat, long, etc.
- Engineered: distance_from_center, property_age, has_renovation
- Target: Log-transformed price (reduces skewness)

**Image Features (2,048):**
- Extracted using **pre-trained ResNet50** CNN
- Transfer learning from ImageNet
- Captures: vegetation, building density, water proximity, neighborhood layout

### 3. Model Development
**Three Model Types Developed:**

1. **Tabular Only XGBoost** (Baseline)
   - Features: 26 tabular features
   - Purpose: Establish baseline performance

2. **Combined XGBoost** (Simple Fusion)
   - Features: 26 tabular + 2,048 image = 2,074 total
   - Method: Concatenate all features → XGBoost

3. **Multimodal Deep Neural Network**
   - Architecture: Early and Late Fusion model
   - Separate processing branches for tabular and image data
   - Advanced feature interaction learning


## Technologies Used

- **Python 3.10**
- **Deep Learning:** PyTorch, torchvision
- **Machine Learning:** XGBoost, scikit-learn
- **Data Processing:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Image Processing:** PIL, OpenCV
- **Geospatial:** geopandas (for coordinate analysis)