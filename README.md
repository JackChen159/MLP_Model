# MLP_Model

### README.md
```markdown
# Machine Learning Model for Liver Injury Prediction
This repository contains an MLP-based liver injury prediction model with a local visual web interface built by Streamlit, for academic reference.

## 📁 File Description
- `mlp_web1.py`: Main script for Streamlit web prediction
- `background_path`: De-identified dataset for model (all sensitive personal information removed)
- `scaler_path`: Data scaler file for feature normalization

## ⚙️ Environment
Python version: **3.12.13**
See the requirement file in this repository for full package dependencies.

## 🚀 Quick Start
1. Download all files to your local machine.
2. Update the file paths in `mlp_web1.py`. Modify the paths pointing to `background_path` and `scaler_path` to match your local directory.
3. Open CMD (Administrator) and run the command below:
```bash
streamlit run [full local path of mlp_web1.py]
