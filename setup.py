from setuptools import setup, find_packages

setup(
    name="ai-image-sorting",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "opencv-python>=4.8.0",
        "Pillow>=10.0.0",
        "piexif>=1.1.3",
        "scikit-learn>=1.3.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "tqdm>=4.65.0",
        "PyYAML>=6.0",
        "open-clip-torch>=2.20.0",
    ],
    entry_points={
        "console_scripts": [
            "ai-image-sort=src.cli:main",
        ],
    },
    python_requires=">=3.9",
)
