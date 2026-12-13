import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import joblib
from skimage.feature import local_binary_pattern, hog, graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load saved scaler, PCA, model, and LabelEncoder
scaler = joblib.load('scaler.pkl')  # Load the pre-trained StandardScaler
pca = joblib.load('pca.pkl')  # Load the pre-trained PCA model
svm_model = joblib.load('svm_model.pkl')  # Load the trained SVM model
le = joblib.load('label_encoder.pkl')  # Load the trained LabelEncoder

# Function to preprocess the image
def preprocess_image(img_path):
    img = cv2.imread(img_path)  # Read the image from the given path
    if img is None:
        raise ValueError(f"Error loading image at {img_path}. Please check the file path.")

    # Resize and convert to grayscale
    img = cv2.resize(img, (128, 128))  # Resize image to 128x128 pixels
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Convert image to grayscale

    # Apply enhancements
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))  # Create CLAHE object
    enhanced = clahe.apply(gray)  # Apply CLAHE to enhance contrast

    def geometric_mean_filter(img, kernel_size):
        epsilon = 1e-10  # Small value to prevent log(0)
        kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)  # Create kernel
        geometric_mean = np.exp(cv2.filter2D(np.log(img + 1 + epsilon), -1, kernel) / (kernel_size * kernel_size))
        return np.uint8(np.round(geometric_mean))  # Apply geometric mean filter

    filtered = geometric_mean_filter(enhanced, 3)  # Apply the geometric mean filter with kernel size 3
    edges = cv2.Canny(filtered, 100, 200)  # Apply Canny edge detection

    # Extract features
    hist = cv2.calcHist([edges], [0], None, [256], [0, 256]).flatten()  # Calculate histogram
    hist = cv2.normalize(hist, hist).flatten()  # Normalize histogram

    lbp = local_binary_pattern(edges, P=8, R=1, method='uniform')  # Calculate LBP
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 10), range=(0, 9))  # Create LBP histogram
    lbp_hist = lbp_hist.astype("float") / lbp_hist.sum()  # Normalize LBP histogram

    hog_features = hog(edges, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys')  # Calculate HOG features

    glcm = graycomatrix(edges, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)  # Calculate GLCM
    contrast = graycoprops(glcm, 'contrast')[0, 0]  # Extract contrast from GLCM
    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]  # Extract dissimilarity from GLCM
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]  # Extract homogeneity from GLCM
    energy = graycoprops(glcm, 'energy')[0, 0]  # Extract energy from GLCM
    glcm_features = np.array([contrast, dissimilarity, homogeneity, energy])  # Combine GLCM features into a single array

    # Combine features into a single array
    features = np.hstack((hist, lbp_hist, hog_features, glcm_features))

    # Standardize and apply PCA
    features = scaler.transform([features])  # Standardize features using the pre-trained scaler
    features = pca.transform(features)  # Reduce dimensionality using the pre-trained PCA model
    return features

# Function to open file dialog and upload image
def upload_image():
    file_path = filedialog.askopenfilename(title="Select an Image", filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
    if file_path:
        try:
            features = preprocess_image(file_path)  # Preprocess the selected image
            prediction = svm_model.predict(features)  # Predict the label using the SVM model
            vegetable = le.inverse_transform(prediction)[0]  # Decode the prediction
            result_label.config(text=f"Predicted Vegetable: {vegetable}")  # Display the prediction result
            display_image(file_path)  # Display the uploaded image on the GUI
        except ValueError as e:
            messagebox.showerror("Error", str(e))  # Show an error message if there's an issue

# Function to display the uploaded image on the GUI
def display_image(img_path):
    img = Image.open(img_path)  # Open the image
    img = img.resize((300, 300))  # Resize the image for display
    img = ImageTk.PhotoImage(img)  # Convert the image to PhotoImage for Tkinter
    image_label.config(image=img)  # Update the image label with the new image
    image_label.image = img  # Keep a reference to avoid garbage collection

# Initialize Tkinter window
window = tk.Tk()
window.title("Vegetable Recognition")  # Set window title
window.geometry("600x600")  # Set window size (width x height)
window.config(bg="#f0f0f0")  # Set background color

# Add upload button with style
upload_button = tk.Button(window, text="Upload Image", command=upload_image, font=("Helvetica", 14), bg="#4CAF50", fg="white", relief="raised", padx=20, pady=10)
upload_button.pack(pady=20)

# Add label to display result
result_label = tk.Label(window, text="Predicted Vegetable: None", font=("Arial", 16, "bold"), bg="#f0f0f0", fg="#333333")
result_label.pack(pady=20)

# Add label to display image
image_label = tk.Label(window, bg="#f0f0f0")
image_label.pack(pady=20)

# Run the GUI
window.mainloop()
