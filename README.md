# DeepLearningGoats

## Setup for A3

Install the project's dependencies with the requirements file, not by installing packages one at a time. From the project folder, run:

    python -m pip install -r requirements.txt

This installs everything the code needs. Note that `wget` is no longer used: dataset downloads now go through Python's built-in `urllib.request`, which ships with Python, so you don't need to install it. If you already have `wget` installed, you can leave it, but the code won't import it.
