from setuptools import setup, find_packages

setup(
    name="project-nova",
    version="1.0.0",
    description="Equitable Credit Scoring Engine for Gig Economy Workers",
    author="Project Nova Team",
    author_email="nova@grab.com",
    packages=find_packages(),
    python_requires=">=3.7",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "matplotlib>=3.4.0",
        "seaborn>=0.11.0",
        "fairlearn>=0.7.0",
        "shap>=0.40.0",
        "xgboost>=1.5.0",
        "lightgbm>=3.3.0",
        "joblib>=1.1.0"
    ],
    extras_require={
        "dev": [
            "pytest>=6.2.0",
            "black>=21.0.0",
            "flake8>=3.9.0",
            "jupyter>=1.0.0"
        ]
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Financial and Insurance Industry",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10"
    ],
)
