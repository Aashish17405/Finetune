from huggingface_hub import HfApi, login
import os

# Configuration
HF_TOKEN = "your_token_here"  # Replace with your Hugging Face token
REPO_ID = "Aashish17405/audio-dataset"      # Updated for audio dataset
CSV_FILE_PATH = "audio_dataset.csv"      # Path to your .csv file
PATH_IN_REPO = "audio_dataset.csv"        # Destination path in the repository
REPO_TYPE = "dataset"                # Type of repository

# Step 1: Log in to Hugging Face
login(token=HF_TOKEN)  # Authenticate using your token

# Step 2: Initialize the Hugging Face API
api = HfApi()

# Step 2.5: Create the repository if it doesn't exist
try:
    api.create_repo(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        token=HF_TOKEN,
        exist_ok=True  # Won't raise an error if repo already exists
    )
    print(f"Repository {REPO_ID} created or already exists")
except Exception as e:
    print(f"Error creating repository: {e}")

# Step 3: Verify the .csv file exists
if not os.path.exists(CSV_FILE_PATH):
    raise FileNotFoundError(f"The file {CSV_FILE_PATH} does not exist.")

# Step 4: Upload the .csv file to the dataset repository
try:
    api.upload_file(
        path_or_fileobj=CSV_FILE_PATH,
        path_in_repo=PATH_IN_REPO,
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        token=HF_TOKEN
    )
    print(f"Successfully uploaded {CSV_FILE_PATH} to {REPO_ID}")
except Exception as e:
    print(f"Error uploading file: {e}")

# Optional Step 5: Add a README.md (if needed)
README_CONTENT = """---
license: mit
task_categories:
- automatic-speech-recognition
language:
- en
tags:
- audio
- speech
- transcription
- asr
size_categories:
- n<1K
---

# Audio Transcription Dataset

This dataset contains audio file paths and their corresponding transcriptions for automatic speech recognition (ASR) tasks.

## Dataset Description

This dataset is structured for audio transcription tasks with two main columns:
- `audio`: Audio file paths (type: audio)
- `transcript`: Text transcriptions (type: text)

## Files

- `audio_dataset.csv`: Main dataset file containing audio paths and transcriptions

## Dataset Structure

```
audio,transcript
audio_file_1.wav,"my name is Rocky."
audio_file_2.wav,"Hello world, this is a test."
audio_file_3.wav,"This is an audio transcription example."
```

## Usage

You can load this dataset using the Hugging Face datasets library:

```python
from datasets import load_dataset

# Load the dataset
dataset = load_dataset("Aashish17405/my-audio-dataset")

# Access the data
print(dataset['train'][0])  # First example
print(dataset['train']['audio'][0])  # Audio file path
print(dataset['train']['transcript'][0])  # Transcription
```

Or with pandas:

```python
import pandas as pd

df = pd.read_csv("audio_dataset.csv")
print(df.head())
```

## Use Cases

- Automatic Speech Recognition (ASR)
- Speech-to-Text model training
- Audio transcription tasks
- Voice recognition systems

## License

This dataset is released under the MIT License.
"""
with open("README.md", "w") as f:
    f.write(README_CONTENT)

try:
    api.upload_file(
        path_or_fileobj="README.md",
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        token=HF_TOKEN
    )
    print("Successfully uploaded README.md")
except Exception as e:
    print(f"Error uploading README: {e}")

# Clean up temporary README file
if os.path.exists("README.md"):
    os.remove("README.md")