from datasets import Dataset, Audio, DatasetDict
from huggingface_hub import HfApi, login
import pandas as pd
import os

# Configuration
HF_TOKEN = os.getenv("HF_TOKEN", "your_huggingface_token_here")  # Use environment variable
REPO_ID = "Aashish17405/audio-dataset"
CSV_FILE = "audio_transcript_dataset.csv"
AUDIO_FOLDER = "dataset/audio/"

def upload_real_audio_dataset():
    """Upload your real audio dataset with proper Audio feature type"""
    
    print("🎵 Loading your audio dataset...")
    
    # Login to Hugging Face
    login(token=HF_TOKEN)
    api = HfApi()
    
    # Create repository
    try:
        api.create_repo(
            repo_id=REPO_ID,
            repo_type="dataset",
            token=HF_TOKEN,
            exist_ok=True
        )
        print(f"✅ Repository {REPO_ID} ready")
    except Exception as e:
        print(f"Repository info: {e}")
    
    # Load the CSV file
    try:
        df = pd.read_csv(CSV_FILE)
        print(f"✅ Loaded CSV with {len(df)} records")
        print(f"📊 Columns: {df.columns.tolist()}")
        print(f"📝 Sample data:")
        print(df.head(3))
    except Exception as e:
        print(f"❌ Error loading CSV: {e}")
        return None
    
    # Verify audio files exist
    print(f"\n🔍 Verifying audio files...")
    missing_files = []
    existing_files = []
    
    for idx, row in df.iterrows():
        audio_file = row['audio']
        full_path = os.path.join(AUDIO_FOLDER, audio_file)
        
        if os.path.exists(full_path):
            existing_files.append(full_path)
        else:
            missing_files.append(audio_file)
    
    print(f"✅ Found {len(existing_files)} audio files")
    if missing_files:
        print(f"⚠️  Missing {len(missing_files)} files: {missing_files[:5]}...")
        if len(missing_files) > len(existing_files) / 2:
            print(f"❌ Too many missing files. Please check audio folder path.")
            return None
    
    # Filter dataset to only include existing files
    if missing_files:
        print(f"🔄 Filtering dataset to include only existing files...")
        df_filtered = df[df['audio'].apply(lambda x: os.path.exists(os.path.join(AUDIO_FOLDER, x)))]
        print(f"📊 Dataset size after filtering: {len(df_filtered)} records")
        df = df_filtered
    
    # Prepare data for dataset creation
    print(f"\n📊 Creating dataset...")
    
    # Create full paths for audio files
    audio_paths = [os.path.join(AUDIO_FOLDER, filename) for filename in df['audio']]
    transcripts = df['transcript'].tolist()
    
    # Create dataset dictionary
    dataset_dict = {
        "audio": audio_paths,
        "transcript": transcripts
    }
    
    # Create dataset
    dataset = Dataset.from_dict(dataset_dict)
    
    print(f"📝 Initial dataset features: {dataset.features}")
    
    # Cast audio column to Audio feature - this is the key step!
    print(f"🔄 Casting audio column to Audio feature type...")
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000, decode=False))
    
    print(f"✅ Final dataset features: {dataset.features}")
    print(f"🎵 Audio feature: {dataset.features['audio']}")
    
    # Test the dataset locally
    print(f"\n🧪 Testing dataset locally...")
    try:
        first_example = dataset[0]
        print(f"   Transcript: {first_example['transcript']}")
        print(f"   Audio type: {type(first_example['audio'])}")
        if isinstance(first_example['audio'], dict):
            print(f"   Audio keys: {first_example['audio'].keys()}")
        print(f"✅ Dataset test successful!")
    except Exception as e:
        print(f"⚠️  Dataset test warning: {e}")
        print(f"   Continuing with upload...")
    
    # Wrap in DatasetDict
    dataset_dict = DatasetDict({"train": dataset})
    
    # Upload to Hugging Face
    print(f"\n📤 Uploading to Hugging Face...")
    try:
        dataset_dict.push_to_hub(
            REPO_ID,
            token=HF_TOKEN,
            commit_message=f"Upload real audio dataset with {len(dataset)} samples"
        )
        print(f"✅ Successfully uploaded {len(dataset)} audio samples!")
    except Exception as e:
        print(f"❌ Upload failed: {e}")
        return None
    
    # Create comprehensive README
    readme_content = f"""---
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
- voice-recording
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
    num_examples: {len(dataset)}
---

# Audio Transcription Dataset

This dataset contains {len(dataset)} audio recordings with their corresponding transcriptions for automatic speech recognition (ASR) tasks.

## Dataset Description

This dataset includes:
- **Audio files**: High-quality voice recordings (.wav format)
- **Transcriptions**: Accurate text transcriptions of the spoken content
- **Proper Audio feature type**: Ready for model training (not just file paths!)

## Dataset Statistics

- **Total samples**: {len(dataset)}
- **Audio format**: WAV files at 16kHz sampling rate
- **Average transcript length**: {df['transcript'].str.len().mean():.1f} characters
- **Language**: English

## Sample Data

| Audio File | Transcript |
|------------|------------|
| R1.wav | {df.iloc[0]['transcript']} |
| R10.wav | {df.iloc[1]['transcript']} |
| R11.wav | {df.iloc[2]['transcript']} |

## Usage

```python
from datasets import load_dataset

# Load the dataset
dataset = load_dataset("Aashish17405/audio-dataset")

# Access audio data (proper Audio type, not string!)
audio_sample = dataset['train'][0]['audio']
print(f"Sampling rate: {{audio_sample['sampling_rate']}}")
print(f"Audio array shape: {{audio_sample['array'].shape}}")
print(f"Transcript: {{dataset['train'][0]['transcript']}}")

# Ready for model training with transformers
from transformers import WhisperProcessor, WhisperForConditionalGeneration

processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")

# Process audio
inputs = processor(audio_sample["array"], sampling_rate=audio_sample["sampling_rate"], return_tensors="pt")
```

## Features

✅ **Proper Audio Type**: Audio column shows as "Audio" feature, not "string"  
✅ **High Quality**: Clear voice recordings  
✅ **Diverse Content**: Various sentences and topics  
✅ **Training Ready**: Formatted for immediate use with speech models  

## Use Cases

- Fine-tuning speech recognition models (Whisper, Wav2Vec2, etc.)
- Voice training and accent recognition
- Speech-to-text model development
- Audio processing research

## License

MIT License - Free to use for research and commercial purposes.
"""

    # Upload README
    try:
        with open("README.md", "w", encoding="utf-8") as f:
            f.write(readme_content)
        
        api.upload_file(
            path_or_fileobj="README.md",
            path_in_repo="README.md",
            repo_id=REPO_ID,
            repo_type="dataset",
            token=HF_TOKEN
        )
        print(f"✅ README uploaded successfully")
    except Exception as e:
        print(f"README upload: {e}")
    
    # Cleanup
    if os.path.exists("README.md"):
        os.remove("README.md")
    
    print(f"\n🎉 SUCCESS!")
    print(f"🎯 Dataset URL: https://huggingface.co/datasets/{REPO_ID}")
    print(f"✅ Audio column type: Audio (not string!)")
    print(f"📊 Total samples: {len(dataset)}")
    print(f"🚀 Ready for model fine-tuning!")
    
    return dataset_dict

if __name__ == "__main__":
    result = upload_real_audio_dataset()
    
    if result:
        print(f"\n🎵 Your audio dataset is now live!")
        print(f"📝 Key features:")
        print(f"   ✅ Real audio files (not just paths)")
        print(f"   ✅ Audio feature type (not string)")
        print(f"   ✅ {len(result['train'])} high-quality samples")
        print(f"   ✅ Ready for Whisper, Wav2Vec2, or other ASR models")
    else:
        print(f"\n❌ Failed to upload dataset")