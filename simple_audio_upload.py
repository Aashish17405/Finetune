from datasets import Dataset, Audio, DatasetDict
from huggingface_hub import HfApi, login
import numpy as np
import soundfile as sf
import os

# Configuration
HF_TOKEN = os.getenv("HF_TOKEN", "your_huggingface_token_here")  # Use environment variable
REPO_ID = "Aashish17405/audio-dataset"

def create_minimal_audio_dataset():
    """Create minimal working audio dataset"""
    
    print("🎵 Creating audio files...")
    
    # Simple audio data
    sample_rate = 16000
    duration = 1.0  # 1 second
    
    audio_files = []
    transcripts = [
        "my name is Rocky.",
        "Hello world, this is a test.",
        "This is an audio transcription example."
    ]
    
    # Create simple audio files
    for i, transcript in enumerate(transcripts):
        filename = f"sample_{i+1}.wav"
        
        # Simple sine wave
        t = np.linspace(0, duration, int(sample_rate * duration))
        frequency = 440 + (i * 100)
        audio_data = np.sin(2 * np.pi * frequency * t) * 0.3
        
        # Save using soundfile
        sf.write(filename, audio_data, sample_rate)
        audio_files.append(filename)
        print(f"✅ Created {filename}")
    
    # Create dataset
    dataset_dict = {
        "audio": audio_files,
        "transcript": transcripts
    }
    
    print(f"📊 Creating dataset...")
    dataset = Dataset.from_dict(dataset_dict)
    
    # Cast to Audio feature with decode=False to avoid immediate loading
    print(f"🔄 Casting to Audio feature...")
    dataset = dataset.cast_column("audio", Audio(sampling_rate=sample_rate, decode=False))
    
    print(f"✅ Dataset features: {dataset.features}")
    
    return dataset, audio_files

def main():
    """Main upload function"""
    
    # Login
    login(token=HF_TOKEN)
    api = HfApi()
    
    # Ensure repo exists
    try:
        api.create_repo(repo_id=REPO_ID, repo_type="dataset", exist_ok=True)
        print(f"✅ Repository ready: {REPO_ID}")
    except Exception as e:
        print(f"Repository: {e}")
    
    # Create dataset
    dataset, audio_files = create_minimal_audio_dataset()
    
    # Create DatasetDict
    dataset_dict = DatasetDict({"train": dataset})
    
    # Upload to HuggingFace
    print(f"\n📤 Uploading to Hugging Face...")
    try:
        dataset_dict.push_to_hub(
            REPO_ID,
            token=HF_TOKEN,
            commit_message="Audio dataset with Audio feature type"
        )
        print(f"✅ Upload successful!")
    except Exception as e:
        print(f"❌ Upload failed: {e}")
        return
    
    # Create README
    readme = """---
license: mit
task_categories:
- automatic-speech-recognition
language:
- en
tags:
- audio
- speech
size_categories:
- n<1K
dataset_info:
  features:
  - name: audio
    dtype: audio
    sample_rate: 16000
  - name: transcript
    dtype: string
  splits:
  - name: train
    num_examples: 3
---

# Audio Dataset

This dataset contains audio files with proper Audio feature type.

## Usage

```python
from datasets import load_dataset

dataset = load_dataset("Aashish17405/audio-dataset")

# Audio column is now Audio type, not string!
audio_sample = dataset['train'][0]['audio']
print(f"Sampling rate: {audio_sample['sampling_rate']}")
print(f"Audio array: {audio_sample['array'].shape}")
```

✅ **The audio column should display as "Audio" type in the dataset viewer!**
"""
    
    try:
        with open("README.md", "w") as f:
            f.write(readme)
        api.upload_file(
            path_or_fileobj="README.md",
            path_in_repo="README.md",
            repo_id=REPO_ID,
            repo_type="dataset",
            token=HF_TOKEN
        )
        print(f"✅ README uploaded")
    except Exception as e:
        print(f"README: {e}")
    
    # Cleanup
    for file in audio_files + ["README.md"]:
        if os.path.exists(file):
            os.remove(file)
    
    print(f"\n🎯 Dataset URL: https://huggingface.co/datasets/{REPO_ID}")
    print(f"✅ Audio column should now be 'Audio' type!")
    print(f"\n📝 IMPORTANT:")
    print(f"   - There is NO CSV file with Audio type")
    print(f"   - CSV can only store strings (file paths)")
    print(f"   - Your dataset is stored in Arrow format on Hugging Face")
    print(f"   - This IS the correct format for model training!")

if __name__ == "__main__":
    main()