import numpy as np
import cv2


def gaussian_kernel(size, sigma=1.0):
    """Create a Gaussian kernel"""
    kernel = np.zeros((size, size))
    center = size // 2

    for i in range(size):
        for j in range(size):
            x = i - center
            y = j - center
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))

    return kernel / np.sum(kernel)


def convolve2d(image, kernel):
    """2D convolution implementation"""
    kernel_height, kernel_width = kernel.shape
    pad_height = kernel_height // 2
    pad_width = kernel_width // 2

    # Add padding
    image_padded = np.pad(
        image, ((pad_height, pad_height), (pad_width, pad_width)), mode="constant"
    )

    output = np.zeros_like(image)

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = image_padded[i : i + kernel_height, j : j + kernel_width]
            output[i, j] = np.sum(region * kernel)

    return output


def sobel_filters(image):
    """Compute image gradients using Sobel operators"""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    Ix = convolve2d(image, sobel_x)
    Iy = convolve2d(image, sobel_y)

    return Ix, Iy


def harris_corner_detector(image, k=0.04, threshold=0.01, window_size=5):
    """
    Harris Corner Detector implementation

    Parameters:
    - image: Input grayscale image
    - k: Harris detector free parameter (typically 0.04-0.06)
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

    # Compute corner response
    height, width = image.shape
    response = np.zeros((height, width))

    for i in range(height):
        for j in range(width):
            M = np.array(
                [
                    [Ix2_smooth[i, j], Ixy_smooth[i, j]],
                    [Ixy_smooth[i, j], Iy2_smooth[i, j]],
                ]
            )

            det_M = np.linalg.det(M)
            trace_M = np.trace(M)

            response[i, j] = det_M - k * (trace_M**2)

    # Normalize response
    response = (response - response.min()) / (response.max() - response.min())

    # Non-maximum suppression
    corners = []
    offset = window_size // 2

    for i in range(offset, height - offset):
        for j in range(offset, width - offset):
            window = response[i - offset : i + offset + 1, j - offset : j + offset + 1]
            if response[i, j] == np.max(window) and response[i, j] > threshold:
                corners.append((j, i))  # (x, y) format

    return corners, response
