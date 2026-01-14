# Alzheimer's Disease Classification Project

This project is a machine learning-based application for classifying MRI images into four categories of Alzheimer's disease:
- Mild Demented
- Moderate Demented
- Non-Demented
- Very Mild Demented

The project includes a trained TensorFlow model (`alz_model.h5`) and a GUI application built with `tkinter` for image classification.

---

## Folder Structure
```
Alz_project/
│
├── alz_model.h5          # Pre-trained TensorFlow model
├── AlzPrediction.py      # Script for training the model
├── AlzPrediction09.ipynb # Jupyter Notebook for training and analysis
├── requirements.txt      # List of required Python packages
└── working.py            # GUI application for image classification
```

---

## Setup Instructions

### 1. Clone the Repository
Clone the repository to your local machine:
```bash
git clone <repository-url>
cd Alz_project
```

### 2. Create a Virtual Environment
Create and activate a virtual environment:

For **Windows Command Prompt**:
```bash
python -m venv alz
alz\Scripts\activate
```

For **PowerShell**:
```bash
python -m venv alz
.\alz\Scripts\Activate.ps1
```

For **Linux/Mac**:
```bash
python3 -m venv alz
source alz/bin/activate
```

### 3. Install Dependencies
Install the required Python packages:
```bash
pip install -r requirements.txt
```

### 4. Run the GUI Application
To start the image classification GUI, run the following command:
```bash
python working.py
```

### 5. Train the Model (Optional)
If you want to retrain the model, you can use the `AlzPrediction.py` script or the `AlzPrediction09.ipynb` notebook. To train the model:

#### Using Python Script:
```bash
python AlzPrediction.py
```

#### Using Jupyter Notebook:
1. Open the notebook:
   ```bash
   jupyter notebook AlzPrediction09.ipynb
   ```
2. Run the cells to train the model and analyze the results.

---

## Notes
- Ensure that the `alz_model.h5` file is present in the project directory to use the GUI application.
- The dataset for training should be placed in the `Dataset/` folder with subfolders for each class (e.g., `Mild_Demented`, `Moderate_Demented`, etc.).
- The `Brain-Scan-Concept-Animation.gif` file should be placed in the same directory as `working.py` for the background animation to work.

---

## License
This project is licensed under the MIT License.