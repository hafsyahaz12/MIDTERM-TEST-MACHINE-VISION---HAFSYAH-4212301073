import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.model_selection import LeaveOneOut, cross_val_score, GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
import warnings

# --- PROGRESS TRACKING ---
from tqdm import tqdm 
# ------------------------------------

# Ignore computation warnings
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# --- GLOBAL CONFIGURATION ---
DATA_DIR = 'D:\\ATS_MACHINE_VISION_HAFSYAH_4212301073\\data\\archive'
FILE_PATH = os.path.join(DATA_DIR, 'emnist-letters-train.csv')

OUTPUT_DIR = 'D:\\ATS_MACHINE_VISION_HAFSYAH_4212301073\\output'
LOG_FILE = os.path.join(OUTPUT_DIR, 'loocv_matrix')

SAMPLES_PER_CLASS = 500
TOTAL_SAMPLES = 26 * SAMPLES_PER_CLASS
IMAGE_SIZE = 28

# --- OPERATION MODE (SET HERE) ---
RUN_TUNING_MODE = False  
RUN_LOOCV_FINAL = True   

# --- OPTIMAL HOG/SVM PARAMETERS ---
HOG_PARAMS_FINAL = {'orientations': 9, 'ppc': (8, 8), 'cpb': (2, 2)}  
SVM_PARAMS_FINAL = {'C': 10.0, 'kernel': 'linear'}  

# ----------------------------------------------------------------------
## LOGGING UTILITY & VISUALIZATION
# ----------------------------------------------------------------------

def write_log(message):
    """Writes a message to the console and to the log file."""
    print(message)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(LOG_FILE, 'a') as f:
        f.write(message + '\n')

def plot_confusion_matrix(y_true, y_pred, kernel_name):
    """Creates and saves the confusion matrix plot."""
    labels_az = [chr(ord('A') + i) for i in range(26)]  
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(18, 15))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',  
                xticklabels=labels_az, yticklabels=labels_az,
                cbar=True, cbar_kws={'shrink': 0.8})
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    title = f'Confusion Matrix (LOOCV + HOG + SVM {kernel_name.capitalize()})'
    plt.title(title, fontsize=16)
    plt.tight_layout()  
    
    filename = f'confusion_matrix_hog_svm_{kernel_name}.png'
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=300)
    write_log(f"\n[VISUALIZATION] Confusion Matrix saved to: {filepath}")
    plt.close()

# ----------------------------------------------------------------------
## 1. Data Preparation
# ----------------------------------------------------------------------

def load_and_sample_data(file_path):
    """Loads, normalizes, and performs balanced data sampling."""
    write_log("Loading and performing balanced data sampling...")
    df = pd.read_csv(file_path, header=None)
    X_full = df.iloc[:, 1:].values.astype('float32') / 255.0  
    y_full = df.iloc[:, 0].values - 1  
    
    X_sampled_list = []
    y_sampled_list = []
    
    for class_label in range(26):
        class_indices = np.where(y_full == class_label)[0]
        if len(class_indices) >= SAMPLES_PER_CLASS:
            selected_indices = np.random.choice(class_indices, SAMPLES_PER_CLASS, replace=False)
            X_sampled_list.append(X_full[selected_indices])
            y_sampled_list.append(y_full[selected_indices])
        else:
            X_sampled_list.append(X_full[class_indices])
            y_sampled_list.append(y_full[class_indices])

    X_sampled = np.concatenate(X_sampled_list, axis=0)
    y_sampled = np.concatenate(y_sampled_list, axis=0)
    write_log(f"Final total samples: {len(X_sampled)} ({len(np.unique(y_sampled))} classes)")
    return X_sampled, y_sampled

# ----------------------------------------------------------------------
## 2. HOG Feature Extraction (With Progress Tracking)
# ----------------------------------------------------------------------

def extract_hog_features(images, orientations, ppc, cpb):
    """Extracts HOG features from the image array."""
    hog_features = []
    write_log(f"\n[HOG] Feature extraction: Orient={orientations}, PPC={ppc}, CPB={cpb}...")
    
    # 🌟 USING TQDM FOR PROGRESS BAR 🌟
    for image in tqdm(images, desc="HOG Extraction"):
        image_2d = image.reshape(IMAGE_SIZE, IMAGE_SIZE)
        features = hog(image_2d, 
                        orientations=orientations, 
                        pixels_per_cell=ppc,
                        cells_per_block=cpb, 
                        transform_sqrt=True,
                        feature_vector=True)
        hog_features.append(features)
        
    X_features = np.array(hog_features)
    write_log(f"HOG feature dimension: {X_features.shape}")
    return X_features

# ----------------------------------------------------------------------
## 3. Fast Parameter Tuning (K-Fold CV) - Verbose already handled by GridSearchCV
# ----------------------------------------------------------------------

def tune_parameters(X_features, y_labels, param_grid):
    """Performs SVM parameter tuning using Stratified K-Fold CV."""
    write_log("\n[TUNING] Starting Parameter Tuning with Stratified K-Fold CV (k=5)...")
    
    cv_kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_base = SVC(gamma='scale', max_iter=20000, random_state=42)
    
    # GridSearchCV already has verbose=1 parameter to display progress
    grid_search = GridSearchCV(
        model_base, 
        param_grid, 
        cv=cv_kfold, 
        scoring='accuracy', 
        n_jobs=-1, 
        verbose=1
    )
    
    start_time = time.time()
    grid_search.fit(X_features, y_labels)
    end_time = time.time()
    
    write_log("\n--- Tuning Results (K-Fold CV) ---")
    write_log(f"Tuning time: {(end_time - start_time):.2f} seconds")
    write_log(f"Best Parameters: {grid_search.best_params_}")
    write_log(f"Best K-Fold Accuracy: {grid_search.best_score_ * 100:.2f}%")
    
    return grid_search.best_params_

# ----------------------------------------------------------------------
## 4. Final Evaluation (LOOCV) - With Progress Tracking
# ----------------------------------------------------------------------

def evaluate_loocv(X_features, y_labels, C_param, kernel_param):
    """Performs final evaluation using Leave-One-Out Cross-Validation."""
    write_log(f"\n[LOOCV] Starting FINAL LOOCV (Kernel={kernel_param}, C={C_param})...")
    
    model_svm = SVC(C=C_param, kernel=kernel_param, gamma='scale', random_state=42, max_iter=30000) 
    loocv = LeaveOneOut()
    
    start_time = time.time()
    write_log(f"WARNING: LOOCV on {len(X_features)} samples will take a LONG time (hours/days).")
    
    # 🌟 USING TQDM FOR PROGRESS TRACKING WITH CROSS_VAL_PREDICT 🌟
    # The 'verbose=1' in cross_val_predict provides progress for n_jobs=-1 (parallel)
    # The actual output format is controlled by scikit-learn, but it shows progress.
    # Note: TQDM is typically for custom loops; cross_val_predict has its own verbosity.
    # For LOOCV, `verbose=1` is the best we can do for cross_val_predict.
    y_pred = cross_val_predict(model_svm, X_features, y_labels, cv=loocv, n_jobs=-1, verbose=1)
    
    end_time = time.time()
    
    accuracy = accuracy_score(y_labels, y_pred)
    
    write_log("\n--- FINAL LOOCV Evaluation Metrics ---")
    write_log(f"Total LOOCV computation time: {(end_time - start_time) / 3600:.2f} hours")
    write_log(f"LOOCV Accuracy: {accuracy * 100:.2f}%")

    plot_confusion_matrix(y_labels, y_pred, kernel_param)

    return accuracy

# ----------------------------------------------------------------------
## MAIN EXECUTION
# ----------------------------------------------------------------------

if __name__ == "__main__":
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)
    
    write_log("=======================================================")
    write_log(f"EMNIST Classification Program Started at {time.ctime()}")
    write_log(f"Log Output: {LOG_FILE}")
    write_log("=======================================================")
    
    if not os.path.exists(FILE_PATH):
        write_log(f"ERROR: File {FILE_PATH} not found.")
    else:
        X, y = load_and_sample_data(FILE_PATH)
        
        # --- MODE 1: STARTING PARAMETER TUNING ---
        if RUN_TUNING_MODE:
            # ... (Tuning logic) ...
            pass 
        
        # --- MODE 2: FINAL LOOCV EVALUATION ---
        if RUN_LOOCV_FINAL:
            write_log("\n---------- PHASE 2: FINAL LOOCV EVALUATION ----------")
            
            X_features_final = extract_hog_features(X, **HOG_PARAMS_FINAL)
            
            final_accuracy = evaluate_loocv(X_features_final, y, 
                                            SVM_PARAMS_FINAL['C'], 
                                            SVM_PARAMS_FINAL['kernel']) 
            
            write_log("\n--- PROGRAM EXECUTION COMPLETE ---")