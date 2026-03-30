import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image

def add_jitter(image, intensity=5):
    """Simulates limb shaking/instability via random affine shifts."""
    rows, cols, _ = image.shape
    dx = np.random.randint(-intensity, intensity)
    dy = np.random.randint(-intensity, intensity)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, M, (cols, rows))

def add_glitch(image, severity=20):
    """Simulates rendering/collision errors via block displacement."""
    h, w, _ = image.shape
    # Random block selection
    x = np.random.randint(0, w - severity)
    y = np.random.randint(0, h - severity)
    # Shift channels randomly
    if np.random.rand() > 0.5:
        image[y:y+severity, x:x+severity, 0] = 0 # Drop Red channel in block
    else:
        # displace block
        roi = image[y:y+severity, x:x+severity]
        new_x = np.clip(x + np.random.randint(-10, 10), 0, w-severity)
        image[y:y+severity, new_x:new_x+severity] = roi
    return image

def generate_data(base_image_path="sample_frame.png", output_dir="data", count=50):
    if not os.path.exists(base_image_path):
        print(f"Error: {base_image_path} not found.")
        return

    images_dir = os.path.join(output_dir, "test_samples")
    os.makedirs(images_dir, exist_ok=True)
    
    # Load base image
    base_img = cv2.imread(base_image_path)
    base_img = cv2.cvtColor(base_img, cv2.COLOR_BGR2RGB)
    
    data_records = []
    
    print(f"Generating {count} synthetic samples (Noise/Jitter/Glitch)...")
    
    for i in range(count):
        processed_img = base_img.copy()
        distortion_type = np.random.choice(["noise", "jitter", "glitch"])
        severity_score = 0.0 # 0.0 = Perfect, 1.0 = Ruined
        
        if distortion_type == "noise":
            noise_level = np.random.uniform(0, 60)
            noise = np.random.normal(0, noise_level, base_img.shape).astype(np.uint8)
            processed_img = cv2.add(processed_img, noise)
            severity_score = noise_level / 80.0
            
        elif distortion_type == "jitter":
            intensity = np.random.randint(1, 15)
            processed_img = add_jitter(processed_img, intensity)
            severity_score = intensity / 20.0
            
        elif distortion_type == "glitch":
            blocks = np.random.randint(1, 10)
            for _ in range(blocks):
                processed_img = add_glitch(processed_img, severity=np.random.randint(10, 50))
            severity_score = blocks / 12.0

        # Calculate Synthetic MOS (1.0 - severity)
        synthetic_mos = max(0.0, 1.0 - severity_score)
        # Add slight randomness
        synthetic_mos += np.random.uniform(-0.05, 0.05)
        synthetic_mos = np.clip(synthetic_mos, 0.0, 1.0)
        
        filename = f"motion_{i:03d}_{distortion_type}.png"
        save_path = os.path.join(images_dir, filename)
        
        # Save image
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 0]
        try:
            cv2.imwrite(save_path, cv2.cvtColor(processed_img, cv2.COLOR_RGB2BGR), params)
        except:
            # Fallback for weird cv2 issues, usually unnecessary but safe
            Image.fromarray(processed_img).save(save_path)
        
        data_records.append({
            "filename": filename,
            "human_rating": round(synthetic_mos, 4),
            "distortion_type": distortion_type,
            "severity": round(severity_score, 2)
        })
        
    # Save CSV
    df = pd.DataFrame(data_records)
    csv_path = os.path.join(output_dir, "human_labels.csv")
    df.to_csv(csv_path, index=False)
    print(f"✅ Generated {count} diverse samples in {images_dir}")
    print(f"✅ Saved extended labels to {csv_path}")

if __name__ == "__main__":
    generate_data()
