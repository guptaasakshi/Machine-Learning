#!/usr/bin/env python3
"""
Neural Style Transfer - Installation Checklist
Run this to verify everything is set up correctly!
"""

import sys
import subprocess

print("""
╔══════════════════════════════════════════════════════════════════════════╗
║         🎨 Neural Style Transfer - Installation Checker 🎨              ║
╚══════════════════════════════════════════════════════════════════════════╝
""")

checks_passed = 0
checks_total = 0

# Check 1: Python version
print("\n1️⃣  Checking Python version...")
checks_total += 1
python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
if sys.version_info >= (3, 8):
    print(f"   ✅ Python {python_version} (OK)")
    checks_passed += 1
else:
    print(f"   ❌ Python {python_version} - Please upgrade to 3.8+")

# Check 2: PyTorch
print("\n2️⃣  Checking PyTorch...")
checks_total += 1
try:
    import torch
    cuda_available = torch.cuda.is_available()
    device_str = "✅ GPU Available (CUDA)" if cuda_available else "⚠️  CPU Only"
    print(f"   ✅ PyTorch {torch.__version__}")
    print(f"   {device_str}")
    checks_passed += 1
except ImportError:
    print("   ❌ PyTorch not installed")
    print("      Run: pip install torch torchvision")

# Check 3: TorchVision
print("\n3️⃣  Checking TorchVision...")
checks_total += 1
try:
    import torchvision
    print(f"   ✅ TorchVision {torchvision.__version__}")
    checks_passed += 1
except ImportError:
    print("   ❌ TorchVision not installed")
    print("      Run: pip install torchvision")

# Check 4: OpenCV
print("\n4️⃣  Checking OpenCV...")
checks_total += 1
try:
    import cv2
    print(f"   ✅ OpenCV {cv2.__version__}")
    checks_passed += 1
except ImportError:
    print("   ❌ OpenCV not installed")
    print("      Run: pip install opencv-python")

# Check 5: Pillow
print("\n5️⃣  Checking Pillow...")
checks_total += 1
try:
    import PIL
    print(f"   ✅ Pillow {PIL.__version__}")
    checks_passed += 1
except ImportError:
    print("   ❌ Pillow not installed")
    print("      Run: pip install Pillow")

# Check 6: Streamlit
print("\n6️⃣  Checking Streamlit...")
checks_total += 1
try:
    import streamlit
    print(f"   ✅ Streamlit {streamlit.__version__}")
    checks_passed += 1
except ImportError:
    print("   ❌ Streamlit not installed")
    print("      Run: pip install streamlit")

# Check 7: NumPy
print("\n7️⃣  Checking NumPy...")
checks_total += 1
try:
    import numpy
    print(f"   ✅ NumPy {numpy.__version__}")
    checks_passed += 1
except ImportError:
    print("   ❌ NumPy not installed")
    print("      Run: pip install numpy")

# Check 8: Files
print("\n8️⃣  Checking project files...")
checks_total += 1
import os
required_files = ['nst_core.py', 'app_streamlit.py', 'requirements.txt', 'README.md']
missing_files = [f for f in required_files if not os.path.exists(f)]

if not missing_files:
    print(f"   ✅ All required files present")
    checks_passed += 1
else:
    print(f"   ❌ Missing files: {', '.join(missing_files)}")

# Summary
print("\n" + "="*70)
print(f"\n📊 RESULTS: {checks_passed}/{checks_total} checks passed\n")

if checks_passed == checks_total:
    print("✅ ✅ ✅ ALL CHECKS PASSED! ✅ ✅ ✅")
    print("\n🚀 Ready to run the app!")
    print("\nCommand:")
    print("   streamlit run app_streamlit.py")
    print("\nThen open: http://localhost:8501")
else:
    print("❌ Some checks failed!")
    print("\n📝 Install missing packages:")
    print("   pip install -r requirements.txt")

print("\n" + "="*70)
