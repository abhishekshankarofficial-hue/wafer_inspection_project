import os
import cv2
import numpy as np

def generate_sem_dataset(num_images=1000, img_size=96):
    image_dir = "dataset/images"
    mask_dir = "dataset/masks"
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    # 10 Distinct Chip Layout Styles
    design_types = [
        "dense_transistor_grids",
        "spiral_microstructures",
        "cross_hatch_wiring",
        "honeycomb_etched_silicon",
        "radial_circuit_layouts",
        "layered_microchip_architecture",
        "wave_like_wiring",
        "checkerboard_transistors",
        "randomized_microstructures",
        "concentric_ring_circuits"
    ]

    # 5 Distinct Defect Types
    defect_types = [
        "surface_scratch",
        "particle_contamination",
        "micro_crack",
        "missing_transistor",
        "discoloration_spot"
    ]

    print(f"Generating {num_images} ultra-detailed SEM images ({img_size}x{img_size})...")

    # Ensure even distribution across designs and defects for 1000 total images
    for i in range(num_images):
        design_idx = i % len(design_types)
        defect_idx = (i // len(design_types)) % len(defect_types)
        
        design = design_types[design_idx]
        defect = defect_types[defect_idx]

        # Base SEM background with grain/shot noise
        base_intensity = np.random.randint(100, 160)
        img = np.full((img_size, img_size), base_intensity, dtype=np.float32)
        noise = np.random.normal(0, 12, (img_size, img_size))
        img = np.clip(img + noise, 0, 255)

        # Draw 10 distinct microchip layout styles
        if design == "dense_transistor_grids":
            for x in range(0, img_size, 8):
                cv2.line(img, (x, 0), (x, img_size), 220, 1)
            for y in range(0, img_size, 8):
                cv2.line(img, (0, y), (img_size, y), 220, 1)
        elif design == "spiral_microstructures":
            center = (img_size // 2, img_size // 2)
            cv2.ellipse(img, center, (30, 30), 0, 0, 360, 210, 2)
            cv2.ellipse(img, center, (15, 15), 0, 0, 360, 210, 2)
        elif design == "cross_hatch_wiring":
            for d in range(-img_size, img_size, 10):
                cv2.line(img, (d, 0), (d + img_size, img_size), 200, 1)
                cv2.line(img, (d, img_size), (d + img_size, 0), 200, 1)
        elif design == "honeycomb_etched_silicon":
            for y in range(4, img_size, 12):
                for x in range(4, img_size, 14):
                    cv2.circle(img, (x, y), 4, 190, 1)
        elif design == "radial_circuit_layouts":
            center = (img_size // 2, img_size // 2)
            for r in range(10, img_size // 2, 12):
                cv2.circle(img, center, r, 205, 1)
            for angle in range(0, 360, 45):
                rad = np.radians(angle)
                x_end = int(center[0] + (img_size // 2) * np.cos(rad))
                y_end = int(center[1] + (img_size // 2) * np.sin(rad))
                cv2.line(img, center, (x_end, y_end), 205, 1)
        elif design == "layered_microchip_architecture":
            for y in range(10, img_size - 10, 16):
                cv2.rectangle(img, (10, y), (img_size - 10, y + 6), 215, -1)
        elif design == "wave_like_wiring":
            pts = []
            for x in range(0, img_size, 4):
                y = int(img_size / 2 + 15 * np.sin(x / 8.0))
                pts.append((x, y))
            pts = np.array(pts, dtype=np.int32)
            cv2.polylines(img, [pts], False, 225, 2)
        elif design == "checkerboard_transistors":
            block = 8
            for y in range(0, img_size, block * 2):
                for x in range(0, img_size, block * 2):
                    cv2.rectangle(img, (x, y), (x + block, y + block), 210, -1)
                    cv2.rectangle(img, (x + block, y + block), (x + block * 2, y + block * 2), 210, -1)
        elif design == "randomized_microstructures":
            np.random.seed(i)
            for _ in range(15):
                pt1 = (np.random.randint(10, img_size-10), np.random.randint(10, img_size-10))
                pt2 = (pt1[0] + np.random.randint(-15, 15), pt1[1] + np.random.randint(-15, 15))
                cv2.line(img, pt1, pt2, 200, 1)
        elif design == "concentric_ring_circuits":
            center = (img_size // 2, img_size // 2)
            for r in range(8, img_size // 2, 8):
                cv2.circle(img, center, r, 215, 1)

        # Add simulated SEM depth-of-field vignette/gradient
        kernel = cv2.getGaussianKernel(img_size, img_size / 2)
        vignette = kernel * kernel.T
        vignette = vignette / vignette.max()
        img = img * (0.7 + 0.3 * vignette)
        img = np.clip(img, 0, 255).astype(np.uint8)

        # Create Ground Truth Mask (Background = 0, Defect = 255)
        mask = np.zeros((img_size, img_size), dtype=np.uint8)

        # Place exactly one distinct defect per image
        dx = np.random.randint(30, img_size - 30)
        dy = np.random.randint(30, img_size - 30)

        if defect == "surface_scratch":
            cv2.line(img, (dx - 4, dy - 2), (dx + 4, dy + 2), int(img[dy, dx]) + 50, 1)
            cv2.line(mask, (dx - 4, dy - 2), (dx + 4, dy + 2), 255, 1)
        elif defect == "particle_contamination":
            cv2.circle(img, (dx, dy), 2, 40, -1)
            cv2.circle(mask, (dx, dy), 2, 255, -1)
        elif defect == "micro_crack":
            cv2.line(img, (dx, dy), (dx + 5, dy + 4), 30, 1)
            cv2.line(mask, (dx, dy), (dx + 5, dy + 4), 255, 1)
        elif defect == "missing_transistor":
            cv2.rectangle(img, (dx - 2, dy - 2), (dx + 2, dy + 2), int(base_intensity), -1)
            cv2.rectangle(mask, (dx - 2, dy - 2), (dx + 2, dy + 2), 255, -1)
        elif defect == "discoloration_spot":
            cv2.circle(img, (dx, dy), 3, int(img[dy, dx]) + 60, -1)
            cv2.circle(mask, (dx, dy), 3, 255, -1)

        # Save files
        img_name = f"wafer_{i+1:04d}_{design}_{defect}.png"
        mask_name = f"mask_{i+1:04d}_{design}_{defect}.png"

        cv2.imwrite(os.path.join(image_dir, img_name), img)
        cv2.imwrite(os.path.join(mask_dir, mask_name), mask)

    print(f"Successfully generated {num_images} images and masks in 'dataset/' directory!")

if __name__ == "__main__":
    generate_sem_dataset()