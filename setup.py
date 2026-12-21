import sys

import setuptools

# Build Author list
authors = {
    "Kibaek Kim": "kimk@anl.gov",
    "Minseok Ryu": "minseok.ryu@asu.edu",
    "Youngdae Kim": "youngdae@anl.gov",
    "Hieu Hoang": "thoang@anl.gov",
    "Zachary Ross": "zross@anl.gov",
    "Zilinghan Li": "zilinghan.li@anl.gov",
    "Sang-il Yim": "yim@anl.gov",
    "Shourya Bose": "shbose@ucsc.edu",
    "Shilan He": "shilanh2@illinois.edu",
    "Grant Wilkins": "gfw27@cam.ac.uk",
    "Ravi Madduri": "madduri@anl.gov",
}
AUTHOR = ""
for i, (k, v) in enumerate(authors.items()):
    if i > 0:
        AUTHOR += ", "
    AUTHOR += f"{k} <{v}>"

with open("README.md", encoding="utf-8") as fh:
    long_description = fh.read()

if sys.version_info >= (3, 10):
    wandb_version = "wandb"
    globus_sdk_version = "globus-sdk>=4.4.1"
    globus_compute_sdk_version = "globus-compute-sdk>=4.7.0"
    globus_compute_endpoint_version = "globus-compute-endpoint>=4.7.0"
else:
    wandb_version = "wandb==0.22.1"  # Default wandb version for Python >= 3.9
    globus_sdk_version = "globus-sdk"
    globus_compute_sdk_version = "globus-compute-sdk"
    globus_compute_endpoint_version = "globus-compute-endpoint"

setuptools.setup(
    name="appfl",
    version="1.12.0",
    author=AUTHOR,
    description="An open-source package for privacy-preserving federated learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/APPFL/APPFL",
    project_urls={
        "Bug Tracker": "https://github.com/APPFL/APPFL/issues",
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src"),
    include_package_data=True,
    package_data={
        "": ["*.sh"],
    },
    python_requires=">=3.8",
    install_requires=[
        "numpy",
        "torch",
        "grpcio",
        "grpcio-tools",
        "omegaconf",
        globus_sdk_version,
        globus_compute_sdk_version,
        globus_compute_endpoint_version,
        # >=2.6.0: older PyJWT crashes on Keycloak's JWKS response, which
        # includes a non-signing RSA-OAEP encryption key alongside the RS256
        # signing key.
        "PyJWT[crypto]>=2.6.0",
        "requests",
        "boto3",
        "botocore",
        "lz4",
        "zstd",
        "blosc",
        "python-xz",
        "matplotlib",
        "seaborn",
        "piq",
        "scikit-learn",
        wandb_version,
        "colorama",
        "proxystore[all]",
        "ray[default]",
        "pandas",
        "opacus",
    ],
    extras_require={
        "dev": [
            "sphinx",
            "sphinx_rtd_theme",
            "pydata-sphinx-theme",
            "sphinx-design",
            "sphinx-copybutton",
            "sphinx-contributors",
            "myst-parser",
            "nbsphinx",
            "twine",
            "build",
            "black",
            "pytest",
            "pytest-mpi",
            "furo",
        ],
        "examples": [
            "datasets==4.8.5; python_version >= '3.9'",
            "datasets; python_version < '3.9'",
            "opencv-python",
            "pyarrow",
            "fastparquet",
            "tqdm",
            "jupyter",
            "wget",
            "torchvision",
            "tensorboard",
            "Pillow",
        ],
        "monai": ["monai[all]==1.2.0"],
        "lightning": ["lightning>=2.0", "mlflow"],
        "mpi": ["mpi4py"],
        # The ZFP lossy compressor is optional: zfpy wheels are built against
        # the numpy 1.x ABI and fail to import under numpy>=2.0.0. Installing
        # this extra pins numpy accordingly; everything else in APPFL works
        # fine with numpy 2.x.
        "zfp": [
            "zfpy; python_version >= '3.9'",
            "zfpy==1.0.0; python_version < '3.9'",
            "numpy<2.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "appfl-auth=appfl.login_manager.globus.cli:auth",
            "appfl-install-compressor=appfl.compressor.install:install_compressor",
            "appfl-setup-ssl=appfl.comm.grpc.setup_ssl:setup_ssl",
            "appfl-install-skill=appfl.cli.install_skill:main",
            "appfl-mlflow-sync=appfl.cli.mlflow_sync:main",
        ],
    },
)
