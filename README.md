import os
from IPython import display

print("--- PHASE 1: AGGRESSIVE CLEANUP AND INSTALLATION ---")

# 1. Uninstall both conflicting packages (Ultralytics and NumPy)
# The 'WARNING: Skipping ultralytics as it is not installed.' is fine, it just ensures a clean slate.
!pip uninstall -y ultralytics numpy

# 2. Install the necessary compatible versions in one step
# We install the latest Ultralytics (for PyTorch 2.6 fix) and a stable NumPy version (1.23.4)
# Note: Sometimes 1.26.4 is too new; 1.23.4 is an older, very stable standard.
!pip install ultralytics numpy==1.23.4 &> /dev/null
print("1. Ultralytics (Latest) and NumPy (1.23.4) installed successfully.")

print("\n!!! ACTION REQUIRED !!!")
print("!!! PLEASE MANUALLY RESTART THE KERNEL NOW (Click the 'Restart' button in the toolbar) !!!")
print("!!! After the kernel restarts, run the entire PHASE 2 cell below. !!!")





import os
from ultralytics import YOLO
from IPython import display
import ultralytics

print("--- PHASE 2: Model Training and Validation ---")

# Verify the environment is now stable
ultralytics.checks()

# --- 1. DEFINE DATA PATHS ---
KAGGLE_DATA_PATH = '/kaggle/input/firesmoke'
DATA_YAML_PATH = os.path.join(KAGGLE_DATA_PATH, 'data.yaml')

print(f"\nConfiguration file path: {DATA_YAML_PATH}")
!ls {KAGGLE_DATA_PATH}

# --- 2. MODEL TRAINING ---
MODEL_NAME = 'yolov8s.pt'
EPOCHS = 50
PATIENCE = 25
IMG_SIZE = 640
RUN_NAME = 'fire_smoke_detect_final_stable' # Changed run name to create a fresh folder

print(f"\nStarting YOLOv8 training for {EPOCHS} epochs (Patience: {PATIENCE})...")

!yolo task=detect \
    mode=train \
    model={MODEL_NAME} \
    data={DATA_YAML_PATH} \
    epochs={EPOCHS} \
    imgsz={IMG_SIZE} \
    name={RUN_NAME} \
    patience={PATIENCE} \
    plots=True

# --- 3. MODEL VALIDATION ---
HOME = os.getcwd()
TRAIN_RUNS_DIR = os.path.join(HOME, 'runs', 'detect', RUN_NAME)
BEST_MODEL_PATH = os.path.join(TRAIN_RUNS_DIR, 'weights', 'best.pt')

print(f"\nStarting final validation with the best model: {BEST_MODEL_PATH}")

!yolo task=detect \
    mode=val \
    model={BEST_MODEL_PATH} \
    data={DATA_YAML_PATH} \
    split='test' \
    save=True \
    plots=True

print("\n--- Training and Validation Complete! ---")
print(f"Results saved to: {TRAIN_RUNS_DIR}")







import os
from ultralytics import YOLO

# --- DEFINE PATHS (These are the same as your training paths) ---
HOME = os.getcwd()
RUN_NAME = 'fire_smoke_detect_final_stable' # Use the exact run name from your training
TRAIN_RUNS_DIR = os.path.join(HOME, 'runs', 'detect', RUN_NAME)
BEST_MODEL_PATH = os.path.join(TRAIN_RUNS_DIR, 'weights', 'best.pt') # Path to the final saved model
KAGGLE_DATA_PATH = '/kaggle/input/firesmoke'
DATA_YAML_PATH = os.path.join(KAGGLE_DATA_PATH, 'data.yaml')

print(f"Loading model from: {BEST_MODEL_PATH}")

# 1. Run validation on the test split using the CLI
# The 'split='test'' argument forces validation against the data defined in the test/ folder of your dataset.
!yolo task=detect \
    mode=val \
    model={BEST_MODEL_PATH} \
    data={DATA_YAML_PATH} \
    split='test' \
    save=True \
    plots=True

# --- 2. Alternative: Getting metrics using the Python API ---
# If you want to grab the final metrics into a variable for display or analysis:
try:
    model = YOLO(BEST_MODEL_PATH)
    metrics = model.val(data=DATA_YAML_PATH, split='test')

    print("\n--- FINAL MODEL ACCURACY ---")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

    # The metrics object also contains data for each class:
    print(f"\nIndividual Class mAP: {metrics.box.map_class}")

except Exception as e:
    print(f"\nError retrieving metrics: {e}")
    print("Ensure the training run has fully completed and the 'best.pt' file exists.")







    import os
from ultralytics import YOLO
from IPython.display import Image, display

# --- 1. Define Paths and Load Model ---
RUN_NAME = 'fire_smoke_detect_final_stable'
HOME = os.getcwd()
BEST_MODEL_PATH = os.path.join(HOME, 'runs', 'detect', RUN_NAME, 'weights', 'best.pt')
TEST_SOURCE = '/kaggle/input/test-fire-smoke/test_fire_smoke.jpeg'

# Load the trained model
model = YOLO(BEST_MODEL_PATH)

# --- 2. Run Prediction and Get Results Object ---
# We set save=False because we don't need to save the file to disk just to view it.
# We keep conf=0.05 to ensure we capture the low-confidence smoke detections.
results = model.predict(
    source=TEST_SOURCE,
    conf=0.05,
    save=False,
    exist_ok=True,
    verbose=False
)

# --- 3. Plot and Display the Image ---
# The predict method returns a list of Results objects (one per image).
# We take the first result (results[0]) and call the .plot() method on it.
# .plot() returns an annotated image (as a NumPy array).

if results:
    # Get the annotated image array
    im_array = results[0].plot() 
    
    # Display the NumPy array using the standard notebook display method
    # Since .plot() is designed to integrate well with IPython, we can save it and display it.
    
    # Optional: Save the annotated image temporarily to display it clean
    # The simpler method is often to save and display immediately, as you were doing before.
    # To display the array directly without saving:
    from PIL import Image as PILImage
    import cv2

    # The array is typically in BGR format from OpenCV (which YOLO uses), PIL needs RGB
    im = PILImage.fromarray(cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB))
    
    # Save the temporary result to display it easily in the notebook
    temp_output_path = os.path.join(HOME, 'temp_prediction_display.jpg')
    im.save(temp_output_path)
    
    print(f"\n--- Detections Found: {len(results[0])} objects ---")
    display(Image(filename=temp_output_path))
else:
    print("No results object found.")






    import os
from ultralytics import YOLO
from IPython.display import Image, display

# --- 1. Define Paths and Load Model ---
RUN_NAME = 'fire_smoke_detect_final_stable'
HOME = os.getcwd()
BEST_MODEL_PATH = os.path.join(HOME, 'runs', 'detect', RUN_NAME, 'weights', 'best.pt')
TEST_SOURCE = '/kaggle/input/firetest/fire.jpeg'

# Load the trained model
model = YOLO(BEST_MODEL_PATH)

# --- 2. Run Prediction and Get Results Object ---
# We set save=False because we don't need to save the file to disk just to view it.
# We keep conf=0.05 to ensure we capture the low-confidence smoke detections.
results = model.predict(
    source=TEST_SOURCE,
    conf=0.05,
    save=False,
    exist_ok=True,
    verbose=False
)

# --- 3. Plot and Display the Image ---
# The predict method returns a list of Results objects (one per image).
# We take the first result (results[0]) and call the .plot() method on it.
# .plot() returns an annotated image (as a NumPy array).

if results:
    # Get the annotated image array
    im_array = results[0].plot() 
    
    # Display the NumPy array using the standard notebook display method
    # Since .plot() is designed to integrate well with IPython, we can save it and display it.
    
    # Optional: Save the annotated image temporarily to display it clean
    # The simpler method is often to save and display immediately, as you were doing before.
    # To display the array directly without saving:
    from PIL import Image as PILImage
    import cv2

    # The array is typically in BGR format from OpenCV (which YOLO uses), PIL needs RGB
    im = PILImage.fromarray(cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB))
    
    # Save the temporary result to display it easily in the notebook
    temp_output_path = os.path.join(HOME, 'temp_prediction_display.jpg')
    im.save(temp_output_path)
    
    print(f"\n--- Detections Found: {len(results[0])} objects ---")
    display(Image(filename=temp_output_path))
else:
    print("No results object found.")












from ultralytics import YOLO

if _name_ == '_main_':
    print('Starting YOLO camera test...')
    # use integer camera index (0) not a string '0'
    model = YOLO('best(1).pt')
    # Do a simple non-streaming prediction which opens a window using OpenCV
    model.predict(source=0, show=True, conf=0.2)
    print('model.predict finished')
    
