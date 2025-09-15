import pandas as pd
import os

def create_proper_audio_csv():
    """Create a properly formatted CSV file with audio and transcript columns"""
    
    print("📊 Reading metadata.csv...")
    
    # Read the metadata.csv file
    try:
        # Read without header since the original doesn't have proper headers
        df = pd.read_csv('metadata.csv', header=None, names=['filename', 'transcript'])
        
        print(f"✅ Loaded {len(df)} rows from metadata.csv")
        print(f"📝 Sample data:")
        print(df.head())
        
        # Clean up the data
        # Remove any leading/trailing whitespace
        df['filename'] = df['filename'].str.strip()
        df['transcript'] = df['transcript'].str.strip()
        
        # Create the proper format with correct column names
        audio_dataset = pd.DataFrame({
            'audio': df['filename'],  # Audio column with filenames
            'transcript': df['transcript']  # Transcript column with text
        })
        
        print(f"\n🎯 Created proper audio dataset:")
        print(f"   - Columns: {audio_dataset.columns.tolist()}")
        print(f"   - Shape: {audio_dataset.shape}")
        print(f"   - Audio column type: {audio_dataset['audio'].dtype}")
        print(f"   - Transcript column type: {audio_dataset['transcript'].dtype}")
        
        # Show sample of the properly formatted data
        print(f"\n📋 Sample of properly formatted data:")
        print(audio_dataset.head(10))
        
        # Save as proper CSV
        output_filename = 'audio_transcript_dataset.csv'
        audio_dataset.to_csv(output_filename, index=False)
        
        print(f"\n✅ Saved as '{output_filename}'")
        print(f"📊 Dataset statistics:")
        print(f"   - Total audio files: {len(audio_dataset)}")
        print(f"   - Unique audio files: {audio_dataset['audio'].nunique()}")
        print(f"   - Average transcript length: {audio_dataset['transcript'].str.len().mean():.1f} characters")
        
        return output_filename, audio_dataset
        
    except Exception as e:
        print(f"❌ Error processing metadata.csv: {e}")
        return None, None

def verify_audio_files_path():
    """Check if audio files exist in expected locations"""
    
    print(f"\n🔍 Checking for audio files...")
    
    # Check common audio file locations
    possible_paths = [
        'dataset/audio/',
        'audio/',
        'dataset/',
        './'
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            files = [f for f in os.listdir(path) if f.endswith('.wav')]
            if files:
                print(f"✅ Found {len(files)} .wav files in '{path}'")
                print(f"   Sample files: {files[:5]}")
                return path
            else:
                print(f"📁 Directory '{path}' exists but no .wav files found")
        else:
            print(f"📁 Directory '{path}' not found")
    
    print(f"⚠️  No audio files found in expected locations")
    print(f"💡 You'll need to ensure audio files are accessible when uploading to Hugging Face")
    return None

if __name__ == "__main__":
    # Create the proper CSV
    csv_file, dataset = create_proper_audio_csv()
    
    if csv_file:
        print(f"\n🎉 SUCCESS!")
        print(f"✅ Created proper CSV file: {csv_file}")
        print(f"📋 Format:")
        print(f"   - Column 1: 'audio' (contains audio filenames)")
        print(f"   - Column 2: 'transcript' (contains text transcriptions)")
        
        # Check for audio files
        audio_path = verify_audio_files_path()
        
        print(f"\n📝 Next steps:")
        print(f"1. Use '{csv_file}' for your dataset")
        if audio_path:
            print(f"2. Audio files are in '{audio_path}'")
        else:
            print(f"2. Ensure audio files (.wav) are in 'dataset/audio/' folder")
        print(f"3. Upload both CSV and audio files to create proper Audio dataset")
        
    else:
        print(f"\n❌ Failed to create proper CSV file")