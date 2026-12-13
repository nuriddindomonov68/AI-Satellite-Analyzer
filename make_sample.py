"""Write the synthetic demo scene to data/sample/synthetic_sample.png."""
import cv2

import config
from src import image_processor as ip

config.SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
out = config.SAMPLE_DIR / "synthetic_sample.png"
cv2.imwrite(str(out), cv2.cvtColor(ip.create_sample_image(), cv2.COLOR_RGB2BGR))
print("Wrote", out)
