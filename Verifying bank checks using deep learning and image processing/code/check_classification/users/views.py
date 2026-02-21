from django.shortcuts import render, HttpResponse
from .forms import UserRegistrationForm, ImageUploadForm
from django.contrib import messages
from .models import UserRegistrationModel
from django.conf import settings
import os
import cv2
import numpy as np
import pytesseract
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, f1_score, classification_report
from PIL import Image
from glob import glob
import pandas as pd

# Set Tesseract path
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Set random seed for reproducibility
torch.manual_seed(0)

# Global variables
global_digit_cnn = None
global_svm = None
global_scaler = None

# --- Image Preprocessing ---
def preprocess_image(img_path):
    try:
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Image at {img_path} could not be loaded.")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 2)
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions = [(x, y, w, h) for contour in contours
                   for x, y, w, h in [cv2.boundingRect(contour)] if w > 50 and h > 20]
        return gray, binary, regions, img
    except Exception as e:
        print(f"Error preprocessing {img_path}: {e}")
        return None, None, None, None

# --- OCR for Machine-Printed Text ---
def extract_text(img, regions):
    try:
        extracted_data = {}
        for i, (x, y, w, h) in enumerate(regions):
            roi = img[y:y+h, x:x+w]
            text = pytesseract.image_to_string(roi, config='--psm 6')
            extracted_data[f'region_{i}'] = text.strip()
        return extracted_data
    except Exception as e:
        print(f"Error in OCR extraction: {e}")
        return {}

# --- CNN for Handwritten Digit Recognition ---
class DigitCNN(nn.Module):
    def __init__(self):
        super(DigitCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def train_digit_cnn(model, train_loader, test_loader, criterion, optimizer, num_epochs=20):
    try:
        model.train()
        for epoch in range(num_epochs):
            running_loss = 0.0
            for images, labels in train_loader:
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            print(f"Epoch {epoch + 1}, Loss: {running_loss / len(train_loader):.4f}")

        # Evaluate on test set
        model.eval()
        y_true = []
        y_pred = []
        with torch.no_grad():
            for images, labels in test_loader:
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                y_true.extend(labels.numpy())
                y_pred.extend(predicted.numpy())

        # Compute metrics
        accuracy = accuracy_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred, average='macro')
        f1 = f1_score(y_true, y_pred, average='macro')
        report = classification_report(y_true, y_pred, output_dict=True)

        return accuracy, recall, f1, report
    except Exception as e:
        print(f"Error training CNN: {e}")
        return None, None, None, None

def recognize_digits(model, img, regions):
    try:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        model.eval()
        digits = []
        for x, y, w, h in regions:
            roi = img[y:y+h, x:x+w]
            roi = cv2.resize(roi, (28, 28))
            roi = Image.fromarray(roi)
            roi = transform(roi).unsqueeze(0)
            with torch.no_grad():
                output = model(roi)
                pred = output.argmax(dim=1, keepdim=True).item()
                digits.append(pred)
        return digits
    except Exception as e:
        print(f"Error recognizing digits: {e}")
        return []

# --- SIFT and SVM for Signature Verification ---
def extract_sift_features(img, regions):
    try:
        sift = cv2.SIFT_create()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        features = []
        for x, y, w, h in regions:
            roi = gray[y:y+h, x:x+w]
            keypoints, descriptors = sift.detectAndCompute(roi, None)
            if descriptors is not None:
                flat_desc = descriptors.flatten()
                # Pad with zeros or trim to 128
                if flat_desc.shape[0] < 128:
                    padded = np.pad(flat_desc, (0, 128 - flat_desc.shape[0]), 'constant')
                else:
                    padded = flat_desc[:128]
                features.append(padded)
        return np.array(features)
    except Exception as e:
        print(f"Error extracting SIFT features: {e}")
        return np.array([])


def train_signature_svm(X_train, y_train):
    try:
        from sklearn.model_selection import train_test_split
        # Split data for evaluation
        X_train_split, X_test_split, y_train_split, y_test_split = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42
        )
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_split)
        X_test_scaled = scaler.transform(X_test_split)
        svm = SVC(kernel='rbf', probability=True)
        svm.fit(X_train_scaled, y_train_split)

        # Compute metrics
        y_pred = svm.predict(X_test_scaled)
        accuracy = accuracy_score(y_test_split, y_pred)
        recall = recall_score(y_test_split, y_pred, average='binary')
        f1 = f1_score(y_test_split, y_pred, average='binary')
        report = classification_report(y_test_split, y_pred, output_dict=True)

        return svm, scaler, accuracy, recall, f1, report
    except Exception as e:
        print(f"Error training SVM: {e}")
        return None, None, None, None, None, None

def verify_signature(svm, scaler, img, regions):
    try:
        features = extract_sift_features(img, regions)
        if features.size == 0 or np.isnan(features).any() or np.isinf(features).any():
            return False
        features = scaler.transform(features)
        prediction = svm.predict(features)
        return prediction[0] == 1
    except Exception as e:
        print(f"Error verifying signature: {e}")
        return False

# User Registration View
def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, 'You have been successfully registered')
            return render(request, 'UserRegistrations.html', {'form': UserRegistrationForm()})
        else:
            messages.error(request, 'Email or Mobile already existed.')
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})

# User Login Check View
def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginname')
        pswd = request.POST.get('pswd')
        try:
            check = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            if check.status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                return render(request, 'users/UserHome.html')
            else:
                messages.warning(request, 'Your account is not activated.')
        except UserRegistrationModel.DoesNotExist:
            messages.error(request, 'Invalid Login ID or Password.')
    return render(request, 'UserLogin.html')

# User Home View
def UserHome(request):
    return render(request, 'users/UserHome.html')

# Dataset View
def DatasetView(request):
    try:
        dataset_path = r'C:\Users\reddy\OneDrive\Desktop\Churn_prediction\media\Images'
        image_files = glob(os.path.join(dataset_path, "*.jpg")) + glob(os.path.join(dataset_path, "*.png"))
        image_list = [os.path.basename(f) for f in image_files]
        df = pd.DataFrame(image_list, columns=['Image Name'])
        df_html = df.to_html(classes='table table-striped')
        return render(request, 'users/viewdataset.html', {'data': df_html})
    except Exception as e:
        return HttpResponse(f"Error loading dataset: {str(e)}")

# Training View
def training(request):
    global global_digit_cnn, global_svm, global_scaler
    try:
        # Train CNN for digit recognition
        digit_cnn = DigitCNN()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(digit_cnn.parameters(), lr=0.001)
        train_loader = torch.utils.data.DataLoader(
            datasets.MNIST(os.path.join(settings.MEDIA_ROOT, 'MNIST'), train=True, download=True,
                           transform=transforms.Compose([
                               transforms.ToTensor(),
                               transforms.Normalize((0.1307,), (0.3081,))
                           ])),
            batch_size=64, shuffle=True
        )
        test_loader = torch.utils.data.DataLoader(
            datasets.MNIST(os.path.join(settings.MEDIA_ROOT, 'MNIST'), train=False, download=True,
                           transform=transforms.Compose([
                               transforms.ToTensor(),
                               transforms.Normalize((0.1307,), (0.3081,))
                           ])),
            batch_size=64, shuffle=False
        )
        cnn_accuracy, cnn_recall, cnn_f1, cnn_report = train_digit_cnn(
            digit_cnn, train_loader, test_loader, criterion, optimizer
        )
        global_digit_cnn = digit_cnn

        # Train SVM for signature verification (using dummy data)
        X_train_sift = np.random.rand(100, 128)  # Replace with actual data in production
        y_train_sift = np.random.randint(0, 2, 100)  # 0: forged, 1: genuine
        svm, scaler, svm_accuracy, svm_recall, svm_f1, svm_report = train_signature_svm(X_train_sift, y_train_sift)
        if svm is None or scaler is None:
            raise ValueError("Failed to train SVM")
        global_svm = svm
        global_scaler = scaler

        # Format metrics for display
        metrics = {
            'Model': ['CNN (Digit Recognition)', 'SVM (Signature Verification)'],
            'Accuracy': [f"{cnn_accuracy:.4f}" if cnn_accuracy else "N/A",
                        f"{svm_accuracy:.4f}" if svm_accuracy else "N/A"],
            'Recall': [f"{cnn_recall:.4f}" if cnn_recall else "N/A",
                       f"{svm_recall:.4f}" if svm_recall else "N/A"],
            'F1 Score': [f"{cnn_f1:.4f}" if cnn_f1 else "N/A",
                         f"{svm_f1:.4f}" if svm_f1 else "N/A"]
        }
        df_metrics = pd.DataFrame(metrics)
        df_html = df_metrics.to_html(classes='table table-bordered', index=False)

        return render(request, 'users/training.html', {
            'metrics': df_html
        })
    except Exception as e:
        return HttpResponse(f"Error during training: {str(e)}")

# Prediction View
def prediction(request):
    global global_svm, global_scaler

    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            try:
                # Save uploaded image
                image_file = request.FILES['image']
                if not image_file.name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    return render(request, 'users/predictForm1.html', {
                        'form': form,
                        'output': "Error: Only JPG and PNG files are allowed."
                    })
                image_path = os.path.join(settings.MEDIA_ROOT, 'Images', image_file.name)
                with open(image_path, 'wb+') as destination:
                    for chunk in image_file.chunks():
                        destination.write(chunk)

                # Process image
                gray, binary, regions, img = preprocess_image(image_path)
                if gray is None:
                    return render(request, 'users/predictForm1.html', {
                        'form': form,
                        'output': "Error: Could not process the image."
                    })

                # Auto-train SVM if not already trained
                if global_svm is None or global_scaler is None:
                    X_train_sift = np.random.rand(100, 128)
                    y_train_sift = np.random.randint(0, 2, 100)
                    svm, scaler, _, _, _, _ = train_signature_svm(X_train_sift, y_train_sift)
                    if svm is None or scaler is None:
                        return render(request, 'users/predictForm1.html', {
                            'form': form,
                            'output': "Error: Failed to train SVM model."
                        })
                    global_svm = svm
                    global_scaler = scaler

                # Verify signature
                is_genuine = verify_signature(global_svm, global_scaler, img, regions)

                # Format output
                output = "Genuine" if is_genuine else "Not Genuine"
                image_url = settings.MEDIA_URL + 'Images/' + image_file.name

                return render(request, 'users/predictForm1.html', {
                    'form': form,
                    'output': output,
                    'image_url': image_url
                })
            except Exception as e:
                return render(request, 'users/predictForm1.html', {
                    'form': form,
                    'output': f"Error: {str(e)}"
                })
    else:
        form = ImageUploadForm()
    return render(request, 'users/predictForm1.html', {'form': form})