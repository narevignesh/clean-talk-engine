# Standalone Clean Talk Engine (Feature 2) Backend

Welcome to the **Standalone Clean Talk Engine** API! This codebase is a 100% local, offline-compatible AI microservice designed to clean spoken dialogue in video tracks. It detects and removes **filler words, repeated stutters, false starts, and dead air (silences)**, and stitches the remaining "keep" frames together losslessly using FFmpeg to produce a highly polished, jump-cut edited video.

This service runs entirely on your local machine using state-of-the-art open-source speech models, requiring zero cloud API costs.

---

## 🛠️ Technology Stack & AI Models

The backend is built with the following core components:
1. **FastAPI**: A high-performance web framework for Python to expose REST endpoints.
2. **Faster-Whisper (`base` model)**: Re-implementation of OpenAI's Whisper model using CTranslate2, yielding fast, word-level audio transcriptions and millisecond-accurate timestamps.
3. **Pyannote Speaker Diarization 3.1**: Identifies who spoke when in the audio timeline to support false start excision across individual speaker turns.
4. **Silero VAD (Voice Activity Detection)**: A robust, low-latency neural network that detects active voice frames to identify silent intervals / dead air.
5. **FFmpeg & FFProbe**: Handles lossless video/audio segment slicing and concatenations.

---

## 📂 Codebase Folder Structure

The application follows a clean service-oriented architecture:
```text
clean_talk_backend/
├── requirements.txt            # Python dependencies (excluding MeloTTS/OpenVoice)
├── README.md                   # Setup & API flow execution guide (this file)
└── app/
    ├── __init__.py
    ├── config.py               # Settings, hardware detection (CUDA/CPU), and Windows patches
    ├── main.py                 # FastAPI app initialization and route registration
    ├── routes/                 # FastAPI REST Endpoints
    │   ├── __init__.py
    │   ├── upload.py           # Handles raw video file upload
    │   ├── transcript.py       # Handles Whisper + Pyannote timeline generation
    │   └── clean_talk.py       # Scans text/VAD gaps, slices & losslessly stitches keeps
    ├── services/               # Underlying AI model and processing services
    │   ├── __init__.py
    │   ├── ffmpeg_service.py   # FFmpeg commands (extract audio, slice, concatenate)
    │   ├── whisper_service.py  # local Faster-Whisper wrapper
    │   ├── pyannote_service.py # local Pyannote.audio diarization wrapper
    │   └── silero_service.py   # local Silero-VAD wrapper
    └── utils/
        ├── __init__.py
        ├── memory.py           # Garbage collection & CUDA VRAM cache manager
        └── reference_extractor.py # Pyannote reference audio segment extractor
```

---

## 🚀 Installation & Environment Setup

### Step 1: Install System Prerequisites
Ensure that **Python 3.10.x** and **FFmpeg** are installed on your machine.

#### A. Installing FFmpeg on Windows (Recommended)
You can install FFmpeg easily using the built-in Windows Package Manager (`winget`) or manually:

* **Method A: Automatic via winget (Fastest)**:
  Open a PowerShell terminal and run:
  ```powershell
  winget install Gyan.FFmpeg
  ```
  *Note: Restart your terminal/command prompt after installation for the changes to take effect.*

* **Method B: Manual Installation**:
  1. Download the latest Git Full release build ZIP from [Gyan.dev FFmpeg Builds](https://www.gyan.dev/ffmpeg/builds/ffmpeg-git-full.7z) (or Gyan.dev homepage).
  2. Extract the contents and rename the folder to `ffmpeg` (e.g., store it at `C:\ffmpeg`).
  3. In the Windows Search Bar, search for **"Edit the system environment variables"** and open it.
  4. Click **"Environment Variables..."** at the bottom.
  5. Select the **`Path`** variable under User variables (or System variables) and click **"Edit..."**.
  6. Click **"New"** and paste the path to your FFmpeg bin folder:
     ```text
     C:\ffmpeg\bin
     ```
  7. Click **OK** on all windows to save the changes.

#### B. Verify Prerequisites
Open a new terminal window and verify both Python and FFmpeg are accessible:
```bash
python --version
ffmpeg -version
```

### Step 2: Initialize Virtual Environment
Navigate to the directory, create a virtual environment, and install dependencies:
```powershell
# Navigate into the clean talk engine folder
cd clean_talk_backend

# Create a local Python virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows Powershell:
.\venv\Scripts\Activate.ps1
# On Windows Command Prompt (CMD):
.\venv\Scripts\activate.bat
# On Linux/macOS:
source venv/bin/activate

# Install all required dependencies
pip install -r requirements.txt
```

### Step 3: Setup Environment Variables (`.env`)

To configure environment settings (such as Hugging Face access for Pyannote speaker diarization):

1. **Copy the example environment file**:
   In the root of the `clean_talk_backend` directory, duplicate/rename `.env.example` to `.env`:
   ```powershell
   copy .env.example .env
   ```
2. **Accept Pyannote Model Terms**:
   Pyannote requires you to accept their terms on Hugging Face before using the models locally:
   - Log in or sign up at [Hugging Face](https://huggingface.co).
   - Visit the following two model repositories and click **"Accept"** / **"Agree to terms"** at the top of each page:
     * [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
     * [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
3. **Generate User Access Token**:
   - Go to your Hugging Face settings under **Access Tokens** (Settings -> Access Tokens).
   - Create a new token with `read` permission.
4. **Configure the `.env` file**:
   - Open the `.env` file in a text editor and replace `your_huggingface_token_here` with your actual token:
     ```env
     HF_TOKEN=hf_yourActualTokenHere
     ```

*(Note: If no HF_TOKEN is configured, the pipeline will log a warning and fallback to single-speaker processing using `SPEAKER_00` as the default speaker label, which still allows filler words, stutters, and dead air to be fully cleaned.)*

---

## 💻 Running the Backend

Start the FastAPI server using Uvicorn:
```powershell
# In Powershell, set current directory to Python path
$env:PYTHONPATH="."

# Run on port 8001
uvicorn app.main:app --reload --port 8001
```

Once started, the backend API documentation will be available at:
👉 **http://localhost:8001/docs**

### 🌐 Testing Interactively with Swagger UI

FastAPI provides an interactive Swagger UI out of the box. You can test the entire pipeline in your browser without writing any code or command-line requests:

1. Open your web browser and navigate to: [http://localhost:8001/docs](http://localhost:8001/docs)
2. **Step 1: Upload Video (`POST /upload`)**
   - Click to expand the `POST /upload` endpoint.
   - Click the **"Try it out"** button on the right.
   - In the `file` parameter field, click **"Choose File"** (or **"Browse..."**) and select an MP4 video file from your local storage.
   - Click the blue **"Execute"** button.
   - Scroll down to the **Server response (Code 200)** section. Copy the generated `video_id` value (e.g. `"8b9c4d2f1e6a"`).
3. **Step 2: Generate Transcript (`POST /transcript/{video_id}`)**
   - Scroll down and click to expand the `POST /transcript/{video_id}` endpoint.
   - Click **"Try it out"**.
   - Paste the `video_id` you copied in Step 1 into the `video_id` path parameter field.
   - Click **"Execute"**.
   - The response body will display the detailed word-level timestamps and speaker labels.
4. **Step 3: Run Clean Talk Processing (`POST /clean-talk/process`)**
   - Scroll down and click to expand the `POST /clean-talk/process` endpoint.
   - Click **"Try it out"**.
   - In the **Request body** text area, update the JSON object with your copied `video_id`:
     ```json
     {
       "video_id": "YOUR_COPIED_VIDEO_ID_HERE"
     }
     ```
   - Click **"Execute"**.
   - The response body will return the path to the cleaned video: `"video_path": "outputs/YOUR_VIDEO_ID_cleaned.mp4"`.
   - The final video can be found in the `outputs/` folder in the `clean_talk_backend` directory.

---


## 🔄 End-to-End API Execution Flow & Reference

The backend functions as a stateful pipeline. Call the endpoints in order:

```mermaid
graph TD
    User([User Video File]) --> Upload["1. POST /upload (multipart/form-data)"]
    Upload --> |Returns video_id| Transcribe["2. POST /transcript/{video_id} (Path Variable)"]
    Transcribe --> |Generates word timeline| Clean["3. POST /clean-talk/process (application/json)"]
    Clean --> |Slices and stitches keeps| CleanedVideo([Cleaned Output Video])
```

---

### 1. Upload Video (`POST /upload`)
Uploads a raw video file to the server. The server stores the file and extracts the audio track.

* **Content-Type**: `multipart/form-data`
* **Request Parameters**:
  * `file`: `UploadFile` (Required). Accepted formats: `.mp4`, `.avi`, `.mov`, `.mkv`.
* **cURL Command**:
  ```bash
  curl -X POST "http://localhost:8001/upload" \
       -H "accept: application/json" \
       -H "Content-Type: multipart/form-data" \
       -F "file=@/path/to/your/video.mp4"
  ```
* **Success Response (`200 OK` - `application/json`)**:
  * `video_id` (str): A unique 12-character hexadecimal identifier generated for the upload session.
  * `filename` (str): Original name of the uploaded file.
  * `video_path` (str): Absolute file path to the saved original video.
  * `audio_path` (str): Absolute file path to the extracted 22050Hz PCM WAV audio track.
  ```json
  {
    "video_id": "8b9c4d2f1e6a",
    "filename": "interview_session_1.mp4",
    "video_path": "temp/8b9c4d2f1e6a/original_video.mp4",
    "audio_path": "temp/8b9c4d2f1e6a/original_audio.wav"
  }
  ```
* **Error Responses**:
  * **`400 Bad Request`**: File extension not supported.
    ```json
    { "detail": "Unsupported video format. Allowed formats: mp4, avi, mov, mkv." }
    ```
  * **`500 Internal Server Error`**: FFmpeg audio extraction failed.
    ```json
    { "detail": "Upload failed: FFmpeg audio extraction error: ..." }
    ```

---

### 2. Transcribe & Align Speaker Timelines (`POST /transcript/{video_id}`)
Processes the extracted audio track using Whisper and Pyannote to generate speaker-aligned, word-level timestamps.

* **Content-Type**: `application/json`
* **Path Parameters**:
  * `video_id` (str, Required): The 12-char hex session ID returned in Step 1.
* **cURL Command**:
  ```bash
  curl -X POST "http://localhost:8001/transcript/8b9c4d2f1e6a" \
       -H "accept: application/json"
  ```
* **Success Response (`200 OK` - `application/json`)**:
  * `words` (list): Array of aligned word objects.
    * `id` (int): 1-indexed sequential word position.
    * `text` (str): Normalized string transcription of the word.
    * `start` (float): Start timestamp in seconds from the beginning of the video.
    * `end` (float): End timestamp in seconds.
    * `speaker` (str): Identified speaker ID (e.g. `SPEAKER_00`, `SPEAKER_01`).
  ```json
  {
    "words": [
      {
        "id": 1,
        "text": "Hello",
        "start": 0.125,
        "end": 0.450,
        "speaker": "SPEAKER_00"
      },
      {
        "id": 2,
        "text": "everyone,",
        "start": 0.480,
        "end": 0.820,
        "speaker": "SPEAKER_00"
      },
      {
        "id": 3,
        "text": "um,",
        "start": 0.850,
        "end": 1.250,
        "speaker": "SPEAKER_00"
      },
      {
        "id": 4,
        "text": "welcome.",
        "start": 1.400,
        "end": 1.950,
        "speaker": "SPEAKER_00"
      }
    ]
  }
  ```
* **Error Responses**:
  * **`404 Not Found`**: Workspace folder for this `video_id` doesn't exist.
    ```json
    { "detail": "Video folder for ID 8b9c4d2f1e6a not found." }
    ```
  * **`500 Internal Server Error`**: Speech-to-text or Diarization model execution failed.
    ```json
    { "detail": "Transcription failed: model weights could not be loaded." }
    ```

---

### 3. Run Clean Talk Processing (`POST /clean-talk/process`)
Invokes VAD (Voice Activity Detection) and filters the transcript to remove stutters, false starts, fillers, and silences, re-stitching the kept clips losslessly.

* **Content-Type**: `application/json`
* **Request Body Schema**:
  * `video_id` (str, Required): The 12-char hex session ID.
* **cURL Command**:
  ```bash
  curl -X POST "http://localhost:8001/clean-talk/process" \
       -H "accept: application/json" \
       -H "Content-Type: application/json" \
       -d '{"video_id": "8b9c4d2f1e6a"}'
  ```
* **Success Response (`200 OK` - `application/json`)**:
  * `video_path` (str): Relative path to the rendered, stutter-free output MP4.
  ```json
  {
    "video_path": "outputs/8b9c4d2f1e6a_cleaned.mp4"
  }
  ```
* **Error Responses**:
  * **`404 Not Found`**: Workspace folder or original video/audio track is missing.
    ```json
    { "detail": "Video workspace directory not found." }
    ```
  * **`400 Bad Request`**: `/transcript` was not run beforehand (`transcript.json` is missing).
    ```json
    { "detail": "Transcript missing. Please generate it first." }
    ```
  * **`500 Internal Server Error`**: FFmpeg slicing or lossless concatenation failed.
    ```json
    { "detail": "Clean Talk failed: FFmpeg merge error." }
    ```

---

## 🔍 Heuristics & Excision Criteria

During **Step 3 (Clean Talk)**, the engine processes four types of dialogue distractions:
1. **Filler Words**: Removes words matching `um`, `uh`, `like`, and phrases like `you know` from the word list.
2. **Repeated Stutters**: Detects consecutive duplicate words where the silence between them is `< 0.5s` (e.g. *"the... the... project"*), removing the first instance.
3. **False Starts**: Identifies speaker turns starting with 1-2 words followed immediately by a long silence (`> 0.7s`) and excises them.
4. **Dead Air (Silences)**: Runs Silero VAD over the full audio track. Any pause/gap between active speech segments exceeding `0.5s` is considered dead air and is fully cut.

All selected removal intervals are merged, and the remaining timeline segments (keeps) are extracted frame-accurately with FFmpeg, losslessly merged, and compiled. Intermediate slices are automatically cleaned up on completion.

