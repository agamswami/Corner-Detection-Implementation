import cv2
import numpy as np
import matplotlib.pyplot as plt
from harris_corner import harris_corner_detector
from shi_tomasi import shi_tomasi_corner_detector


def load_and_preprocess_image(image_path):
    """Load and preprocess the image"""
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image_rgb, gray.astype(np.float32) / 255.0


def visualize_corners(image, corners, title, output_path):
    """Visualize corners on the original image"""
    plt.figure(figsize=(10, 8))
    plt.imshow(image)

    if corners:
        x_coords = [corner[0] for corner in corners]
        y_coords = [corner[1] for corner in corners]
        plt.scatter(x_coords, y_coords, c="red", s=20, marker="o", alpha=0.7)

    plt.title(title, fontsize=14, fontweight="bold")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def compare_detectors(image, harris_corners, shi_tomasi_corners, output_path):
    """Compare both detectors on the same plot"""
    plt.figure(figsize=(12, 6))

    # Harris corners
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    if harris_corners:
        x_coords = [corner[0] for corner in harris_corners]
        y_coords = [corner[1] for corner in harris_corners]
        plt.scatter(x_coords, y_coords, c="red", s=20, marker="o", alpha=0.7)
    plt.title("Harris Corner Detector", fontsize=12, fontweight="bold")
    plt.axis("off")

    # Shi-Tomasi corners
    plt.subplot(1, 2, 2)
    plt.imshow(image)
    if shi_tomasi_corners:
        x_coords = [corner[0] for corner in shi_tomasi_corners]
        y_coords = [corner[1] for corner in shi_tomasi_corners]
        plt.scatter(x_coords, y_coords, c="blue", s=20, marker="s", alpha=0.7)
    plt.title("Shi-Tomasi Corner Detector", fontsize=12, fontweight="bold")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    # Load image
    image_path = "data\image.jpg"
    image_rgb, gray = load_and_preprocess_image(image_path)

    print("Running Harris Corner Detector...")
    harris_corners, harris_response = harris_corner_detector(
        gray, k=0.04, threshold=0.01
    )

    print("Running Shi-Tomasi Corner Detector...")
    shi_tomasi_corners, shi_tomasi_response = shi_tomasi_corner_detector(
        gray, threshold=0.01
    )

    print(f"Harris corners detected: {len(harris_corners)}")
    print(f"Shi-Tomasi corners detected: {len(shi_tomasi_corners)}")

    # Visualize results
    visualize_corners(
        image_rgb,
        harris_corners,
        "Harris Corner Detector",
        "output\harris_corners.jpg",
    )

    visualize_corners(
        image_rgb,
        shi_tomasi_corners,
        "Shi-Tomasi Corner Detector",
        "output\shi_tomasi_corners.jpg",
    )

    compare_detectors(
        image_rgb, harris_corners, shi_tomasi_corners, "output\comparison.jpg"
    )

    # Print comparison analysis
    print("\n=== Comparison Analysis ===")
    print("Harris Corner Detector:")
    print("- Uses R = det(M) - k*trace(M)²")
    print("- Good for detecting strong corners")
    print("- May detect some edges as corners")

    print("\nShi-Tomasi Corner Detector:")
    print("- Uses min(λ1, λ2) as corner response")
    print("- More selective for true corners")
    print("- Generally produces fewer but more reliable corners")

    print("\nResults saved in 'output/' directory")


if __name__ == "__main__":
    main()
