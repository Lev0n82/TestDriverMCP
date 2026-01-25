from setuptools import setup, find_packages

setup(
    name="testdriver-mcp",
    version="2.0.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "pydantic>=2.0.0",
        "structlog>=23.0.0",
        "pillow>=10.0.0",
        "numpy>=1.24.0",
    ],
)
