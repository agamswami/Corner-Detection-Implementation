import numpy as np
import cv2
from harris_corner import gaussian_kernel, convolve2d, sobel_filters

def compute_eigenvalues(Ix2_smooth, Iy2_smooth, Ixy_smooth, i, j):
    """Compute eigenvalues of the structure tensor at position (i, j)"""
    M = np.array([
        [Ix2_smooth[i, j], Ixy_smooth[i, j]],
        [Ixy_smooth[i, j], Iy2_smooth[i, j]]
    ])
    
    # Compute eigenvalues using characteristic equation
    trace_M = M[0, 0] + M[1, 1]
    det_M = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    
    # Solve λ² - trace(M)λ + det(M) = 0
    discriminant = trace_M**2 - 4 * det_M
    
    if discriminant >= 0:
        lambda1 = (trace_M + np.sqrt(discriminant)) / 2
        lambda2 = (trace_M - np.sqrt(discriminant)) / 2
        return min(lambda1, lambda2)  # Shi-Tomasi uses min eigenvalue
    else:
        return 0

def shi_tomasi_corner_detector(image, threshold=0.01, window_size=5):
    """
    Shi-Tomasi Corner Detector implementation
    
    Parameters:
    - image: Input grayscale image
    - threshold: Corner response threshold
    - window_size: Window size for non-maximum suppression
    
    Returns:
    - corners: List of (x, y) corner coordinates
    - response: Corner response map
    """
    
    # Compute gradients
    Ix, Iy = sobel_filters(image)
    
    # Compute products of gradients
    Ix2 = Ix * Ix
    Iy2 = Iy * Iy
    Ixy = Ix * Iy
    
    # Create Gaussian window
    gaussian_window = gaussian_kernel(3, sigma=1.0)
    
    # Smooth the products with Gaussian
    Ix2_smooth = convolve2d(Ix2, gaussian_window)
    Iy2_smooth = convolve2d(Iy2, gaussian_window)
    Ixy_smooth = convolve2d(Ixy, gaussian_window)
    
    # Compute corner response (min eigenvalue)
    height, width = image.shape
    response = np.zeros((height, width))
    
    for i in range(height):
        for j in range(width):
            response[i, j] = compute_eigenvalues(Ix2_smooth, Iy2_smooth, Ixy_smooth, i, j)
    
    # Normalize response
    if response.max() > response.min():
        response = (response - response.min()) / (response.max() - response.min())
    
    # Non-maximum suppression
    corners = []
    offset = window_size // 2
    
    for i in range(offset, height - offset):
        for j in range(offset, width - offset):
            window = response[i-offset:i+offset+1, j-offset:j+offset+1]
            if response[i, j] == np.max(window) and response[i, j] > threshold:
                corners.append((j, i))  # (x, y) format
    
    return corners, response