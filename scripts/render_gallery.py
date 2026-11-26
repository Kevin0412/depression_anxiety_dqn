from pathlib import Path
import os,subprocess
from PIL import Image
os.environ["MPLBACKEND"]="Agg"
out=Path("render-output");out.mkdir(exist_ok=True)
preview=Path("docs/generated");preview.mkdir(parents=True,exist_ok=True)
subprocess.run(["python","analyze_data.py"],check=True)
for name in ["model_comparison.png","combined_learning_curve.png"]:
    Path(name).replace(out/name)
im=Image.open(out/"model_comparison.png");im.thumbnail((1100,1100));im.save(preview/"preview.webp",quality=88)
