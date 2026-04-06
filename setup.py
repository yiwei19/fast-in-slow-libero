from setuptools import find_packages, setup


setup(
    name="fis-libero-bridge",
    version="0.1.0",
    description="Minimal bridge for evaluating Fast-in-Slow on LIBERO",
    packages=find_packages(include=["fis_libero_bridge", "fis_libero_bridge.*"]),
    install_requires=["PyYAML", "numpy", "Pillow", "imageio"],
)

