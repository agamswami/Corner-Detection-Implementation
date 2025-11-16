# Team 8 - Assignment 1: Corner Detection Implementation

## Implementation Overview
This project implements two corner detection algorithms from scratch:
1. **Harris Corner Detector**
2. **Shi-Tomasi Corner Detector**

## Implementation Steps

### 1. Harris Corner Detector
1. **Image Preprocessing**: Convert to grayscale
2. **Gradient Calculation**: Compute Ix and Iy using Sobel filters
3. **Structure Tensor**: Compute Ix², Iy², IxIy
4. **Gaussian Smoothing**: Apply Gaussian filter to structure tensor components
5. **Corner Response Calculation**: Compute R = det(M) - k*trace(M)²
6. **Non-Maximum Suppression**: Find local maxima in response map
7. **Thresholding**: Apply threshold to detect corners

### 2. Shi-Tomasi Corner Detector
1. **Image Preprocessing**: Convert to grayscale
2. **Gradient Calculation**: Compute Ix and Iy using Sobel filters
3. **Structure Tensor**: Compute Ix², Iy², IxIy
4. **Gaussian Smoothing**: Apply Gaussian filter to structure tensor components
5. **Corner Response Calculation**: Compute min(λ1, λ2) where λ1, λ2 are eigenvalues
6. **Non-Maximum Suppression**: Find local maxima in response map
7. **Thresholding**: Apply threshold to detect corners

### 3. Comparison
- Visual comparison of detected corners
- Analysis of corner detection quality
- Overlay visualization on original image

## Dependencies
- OpenCV (for image I/O only)
- NumPy
- Matplotlib

## Usage
```bash
python src/main.py