import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

description = (
    "Developmental Reinforcement Learning agent based on MIMo, inspired by the original BabyBot initiative"
)

setuptools.setup(
    name="babybotreprise",
    version="0.1.0.dev0",
    author="Marco Gabriele Fedozzi",
    author_email="marco.fedozzi@iit.it",
    description=description,
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://gitlab.iit.it/cognitiveInteraction/babybot-reprise",
    packages=setuptools.find_packages(where='src', exclude=["tests", "tests.*"]),
    package_dir={"": "src"},
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: GNU General Public License v2 (GPLv2)",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.8', 
    install_requires=[]
)